//! Serverless GPU container provisioner and queue-driven auto-scaler via official `modal`
//! (`ml-exp agent modal ls | up | down | autoscale`).
//!
//! Lets users submit unmodified PyTorch / JAX training commands (`ml-exp submit my-run
//! --executor modal-h100 --gpus 2 -- torchrun ...`) onto Modal's sub-5-second cold-start,
//! per-second-billed Serverless GPUs (`T4`, `L4`, `A10G`, `L40S`, `A100`, `A100-80GB`,
//! `H100`, `H200`, `B200`) with zero `@app.function` decorators in user training code.
use crate::presentation::fmt_table;
use crate::{
    Client, agent_token,
    rented::{self, Fleet},
};
use ml_exp_core::cloud::agent::ProvisionerHeartbeatRequest;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

mod containers;
pub use containers::{ModalAutoscaleOptions, ModalUpOptions, autoscale, up};

pub const DEFAULT_MODAL_WORK_ROOT: &str = "/tmp/ml-exp";
pub const MODAL_INSTALL_HINT: &str = "The official `modal` CLI was not found on PATH.\nInstall and authenticate it via:\n  uv tool install modal && modal setup\n  # or: pip install modal && modal token new";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModalGpuSpec {
    /// Canonical Modal GPU selector (`"T4"`, `"L4"`, `"A10G"`, `"L40S"`, `"A100-40GB"`, `"A100-80GB"`, `"H100"`, `"H200"`, `"B200"`).
    pub modal_gpu: String,
    /// `ml-exp` executor slug (`"modal-h100"`, `"modal-a100-80gb"`, etc.).
    pub executor_slug: String,
}

impl ModalGpuSpec {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        let stripped = lower.strip_prefix("modal-").unwrap_or(&lower);
        let (modal_gpu, slug) = match stripped {
            "t4" => ("T4", "modal-t4"),
            "l4" => ("L4", "modal-l4"),
            "a10g" | "a10" => ("A10G", "modal-a10g"),
            "l40s" => ("L40S", "modal-l40s"),
            "a100" | "a100-40gb" | "a100_40gb" => ("A100-40GB", "modal-a100"),
            "a100-80gb" | "a100_80gb" | "a100-80g" => ("A100-80GB", "modal-a100-80gb"),
            "h100" => ("H100", "modal-h100"),
            "h200" => ("H200", "modal-h200"),
            "b200" => ("B200", "modal-b200"),
            _ => {
                return Err(format!(
                    "unsupported Modal GPU '{raw}' (supported: T4, L4, A10G, L40S, A100, A100-80GB, H100, H200, B200)"
                ));
            }
        };
        Ok(Self {
            modal_gpu: modal_gpu.into(),
            executor_slug: slug.into(),
        })
    }

    pub fn modal_gpu_arg(&self, gpus: u32) -> String {
        let n = gpus.clamp(1, 8);
        if n == 1 {
            self.modal_gpu.clone()
        } else {
            format!("{}:{n}", self.modal_gpu)
        }
    }

    /// Reference published Modal per-second GPU rates (in USD/hr per GPU) for `ml-exp backend` telemetry.
    pub fn reference_price_per_hr_usd(&self) -> f64 {
        match self.modal_gpu.as_str() {
            "T4" => 0.59,
            "L4" => 0.80,
            "A10G" => 1.10,
            "L40S" => 1.95,
            "A100-40GB" => 2.10,
            "A100-80GB" => 2.50,
            "H100" => 3.95,
            "H200" => 4.54,
            "B200" => 6.25,
            _ => 1.00,
        }
    }
}

/// Generate a self-contained ephemeral Modal runner script.
/// Never embeds `ML_EXP_AGENT_TOKEN` in source text: reads it from the local process
/// environment and forwards it securely via `modal.Secret.from_dict(...)`.
#[allow(clippy::too_many_arguments)]
pub fn render_modal_runner_python(
    app_name: &str,
    server_url: &str,
    executor: &str,
    work_root: &str,
    modal_gpu_arg: &str,
    cpus: f64,
    memory_mb: u32,
    timeout_secs: u64,
    idle_shutdown_minutes: u64,
    once: bool,
    custom_image: Option<&str>,
    volume_name: Option<&str>,
) -> String {
    let server = server_url.trim_end_matches('/');
    let image_expr = match custom_image.map(str::trim).filter(|s| !s.is_empty()) {
        Some(img) => format!("modal.Image.from_registry({img:?}, add_python=\"3.11\")"),
        None => "modal.Image.debian_slim(python_version=\"3.11\").apt_install(\"git\", \"curl\", \"ca-certificates\").pip_install(\"uv\", \"torch\", \"numpy\", \"pyyaml\")".into(),
    };
    let volume_arg = match volume_name.map(str::trim).filter(|s| !s.is_empty()) {
        Some(vol) => format!(
            ", volumes={{ \"/vol\": modal.Volume.from_name({vol:?}, create_if_missing=True) }}"
        ),
        None => String::new(),
    };
    let once_py = if once { "True" } else { "False" };
    // Modal kills the container at `timeout`. The agent has to drain its job before that. A
    // container of a few minutes would drain at once, so it gets no deadline.
    let deadline = if timeout_secs >= 900 {
        let hours = (timeout_secs - 120) as f64 / 3600.0;
        format!("        \"--max-session-hours\", \"{hours:.4}\",\n")
    } else {
        String::new()
    };
    format!(
        r#"import os, stat, subprocess, sys, urllib.request
import modal

app = modal.App({app_name:?})
image = {image_expr}

@app.function(
    image=image,
    gpu={modal_gpu_arg:?},
    cpu={cpus:.1},
    memory={memory_mb},
    timeout={timeout_secs}{volume_arg},
)
def run_ml_exp_worker(agent_token: str):
    if not agent_token:
        raise RuntimeError("missing ML_EXP_AGENT_TOKEN")
    server = {server:?}
    work_root = {work_root:?}
    os.makedirs(work_root, mode=0o700, exist_ok=True)
    os.chmod(work_root, 0o700)
    worker = "/tmp/ml-exp-worker-rs"
    req = urllib.request.Request(
        f"{{server}}/api/agent/v1/worker-binary",
        headers={{"Authorization": f"Bearer {{agent_token}}"}},
    )
    with urllib.request.urlopen(req, timeout=60) as r, open(worker, "wb") as f:
        f.write(r.read())
    os.chmod(worker, os.stat(worker).st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["ML_EXP_AGENT_TOKEN"] = agent_token
    cmd = [
        worker, "agent",
        "--server", server,
        "--executor", {executor:?},
        "--work-root", work_root,
        "--ephemeral",
        "--idle-shutdown-minutes", "{idle_shutdown_minutes}",
{deadline}        "--label", "provisioner=modal-serverless",
        "--label", "machine={app_name}",
    ]
    if {once_py}:
        cmd.append("--once")
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if rc != 0:
        raise SystemExit(rc)

@app.local_entrypoint()
def main():
    tok = os.environ.get("ML_EXP_AGENT_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("local ML_EXP_AGENT_TOKEN is empty")
    run_ml_exp_worker.remote(tok)
"#
    )
}

fn run_modal_capture(modal_bin: &str, args: &[String]) -> Result<String, String> {
    let out = Command::new(modal_bin)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                MODAL_INSTALL_HINT.to_owned()
            } else {
                format!("failed to spawn `{modal_bin}`: {e}")
            }
        })?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        let detail = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        return Err(format!(
            "`{modal_bin} {}` failed (exit {:?}): {detail}",
            args.join(" "),
            out.status.code()
        ));
    }
    Ok(stdout)
}

pub fn parse_modal_apps_json(raw: &str) -> Vec<Value> {
    let Ok(parsed) = serde_json::from_str::<Value>(raw) else {
        return Vec::new();
    };
    let Some(arr) = parsed.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter(|row| {
            let desc = row
                .get("Description")
                .or_else(|| row.get("description"))
                .or_else(|| row.get("Name"))
                .or_else(|| row.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let state = row
                .get("State")
                .or_else(|| row.get("state"))
                .and_then(Value::as_str)
                .unwrap_or("");
            desc.starts_with("ml-exp-") && !state.eq_ignore_ascii_case("stopped")
        })
        .cloned()
        .collect()
}

pub fn list_apps_view(client: &Client, modal_bin: &str) -> Result<Value, String> {
    let raw = run_modal_capture(modal_bin, &["app".into(), "list".into(), "--json".into()])?;
    let apps = parse_modal_apps_json(&raw);
    let agents = client
        .get("/api/agents")
        .map_err(|e| format!("failed to query ml-exp agents: {e}"))?;
    Ok(json!({
        "modal_apps": apps,
        "agents": agents["agents"],
    }))
}

pub fn format_apps_view(v: &Value) -> String {
    let apps = v["modal_apps"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let mut out = String::new();
    if apps.is_empty() {
        out.push_str("No active `ml-exp-*` Modal serverless apps.\n");
    } else {
        let headers = vec![
            "APP_ID".into(),
            "DESCRIPTION".into(),
            "STATE".into(),
            "TASKS".into(),
        ];
        let mut rows = Vec::with_capacity(apps.len());
        for a in apps {
            let id = a
                .get("App ID")
                .or_else(|| a.get("app_id"))
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_owned();
            let desc = a
                .get("Description")
                .or_else(|| a.get("description"))
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_owned();
            let state = a
                .get("State")
                .or_else(|| a.get("state"))
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_owned();
            let tasks = a
                .get("Tasks")
                .or_else(|| a.get("tasks"))
                .map(|t| match t {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_else(|| "-".into());
            rows.push(vec![id, desc, state, tasks]);
        }
        out.push_str(&fmt_table(&headers, &rows));
        out.push('\n');
    }
    out.push('\n');
    out.push_str(&crate::agent::format_agent_list(v));
    out
}

pub fn stop_apps(modal_bin: &str, app_ids: &[String], stop_all: bool) -> Result<Value, String> {
    let targets: Vec<String> = if stop_all {
        let raw = run_modal_capture(modal_bin, &["app".into(), "list".into(), "--json".into()])?;
        parse_modal_apps_json(&raw)
            .into_iter()
            .filter_map(|a| {
                a.get("App ID")
                    .or_else(|| a.get("app_id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect()
    } else {
        app_ids.to_vec()
    };
    let mut stopped = Vec::new();
    let mut errors = Vec::new();
    for id in targets {
        match run_modal_capture(modal_bin, &["app".into(), "stop".into(), id.clone()]) {
            Ok(_) => stopped.push(id),
            Err(err) => errors.push(json!({"app_id": id, "error": err})),
        }
    }
    Ok(json!({
        "stopped": stopped,
        "errors": errors,
    }))
}

#[cfg(test)]
mod tests;

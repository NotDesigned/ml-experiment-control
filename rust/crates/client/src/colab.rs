//! Official `google-colab-cli` headless provisioner and queue-driven auto-scaler
//! (`ml-exp agent colab up | down | ls | usage | autoscale`).
//!
//! Invokes Google's official Apache-2.0 `colab` CLI (`uv tool install google-colab-cli`)
//! using the user's own OAuth2/ADC session — zero credential scraping or ToS bypasses —
//! and pairs it with the `ml-exp` Reverse-Pull Agent protocol for full GPU (`T4`, `L4`,
//! `G4`, `A100`, `H100`) and TPU (`v5e1`, `v6e1`) experiment lifecycle management.
use crate::{
    Client,
    agent_token::{self, ScopedToken},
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
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

mod autoscale;
mod guards;
pub use autoscale::autoscale;
pub use guards::{ColabAutoscaleOptions, ColabUpOptions, up};
use guards::{run_one_colab_vm, scoped_token};

pub const DEFAULT_COLAB_WORK_ROOT: &str = "/content/ml-exp";
pub const COLAB_INSTALL_HINT: &str = "Google's official `colab` CLI was not found on PATH.\nInstall it via:\n  uv tool install google-colab-cli\n  # or: pip install google-colab-cli\nThen run `colab usage` once to complete OAuth2 / ADC sign-in.";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColabHardware {
    Cpu,
    Gpu(String),
    Tpu(String),
}

impl ColabHardware {
    pub fn from_flags(gpu: Option<&str>, tpu: Option<&str>) -> Result<Self, String> {
        match (gpu, tpu) {
            (Some(_), Some(_)) => Err("pass either `--gpu` or `--tpu`, not both".into()),
            (Some(g), None) => {
                let norm = g.trim().to_ascii_uppercase();
                match norm.as_str() {
                    "T4" | "L4" | "G4" | "A100" | "H100" => Ok(Self::Gpu(norm)),
                    _ => Err(format!(
                        "unsupported Colab GPU '{g}' (supported: T4, L4, G4, A100, H100)"
                    )),
                }
            }
            (None, Some(t)) => {
                let norm = t.trim().to_ascii_lowercase().replace('-', "");
                match norm.as_str() {
                    "v5e1" | "v6e1" => Ok(Self::Tpu(norm)),
                    _ => Err(format!(
                        "unsupported Colab TPU '{t}' (supported: v5e1, v6e1)"
                    )),
                }
            }
            (None, None) => Ok(Self::Cpu),
        }
    }

    pub fn from_executor_id(executor: &str) -> Result<Self, String> {
        let lower = executor.trim().to_ascii_lowercase();
        let suffix = lower.strip_prefix("colab-").unwrap_or(&lower);
        match suffix {
            "cpu" => Ok(Self::Cpu),
            "t4" => Ok(Self::Gpu("T4".into())),
            "l4" => Ok(Self::Gpu("L4".into())),
            "g4" => Ok(Self::Gpu("G4".into())),
            "a100" => Ok(Self::Gpu("A100".into())),
            "h100" => Ok(Self::Gpu("H100".into())),
            "tpu-v5e1" | "v5e1" => Ok(Self::Tpu("v5e1".into())),
            "tpu-v6e1" | "v6e1" => Ok(Self::Tpu("v6e1".into())),
            _ => Err(format!(
                "cannot infer Colab hardware from executor '{executor}' \
                 (expected colab-cpu, colab-t4, colab-l4, colab-g4, colab-a100, colab-h100, colab-tpu-v5e1, or colab-tpu-v6e1)"
            )),
        }
    }

    pub fn slug(&self) -> String {
        match self {
            Self::Cpu => "cpu".into(),
            Self::Gpu(g) => g.to_ascii_lowercase(),
            Self::Tpu(t) => format!("tpu-{t}"),
        }
    }

    pub fn tpu_model(&self) -> Option<&str> {
        match self {
            Self::Tpu(t) => Some(t.as_str()),
            _ => None,
        }
    }

    pub fn colab_new_args(&self, high_mem: bool) -> Vec<String> {
        let mut args = Vec::new();
        match self {
            Self::Cpu => {}
            Self::Gpu(g) => {
                args.push("--gpu".into());
                args.push(g.clone());
            }
            Self::Tpu(t) => {
                args.push("--tpu".into());
                args.push(t.clone());
            }
        }
        if high_mem {
            args.push("--high-mem".into());
        }
        args
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColabUsage {
    pub balance_cu: Option<f64>,
    pub usage_rate_hr: Option<f64>,
    pub active_assignments: Option<u32>,
    pub raw: String,
}

/// Parse official `colab usage` output:
/// ```text
/// Current balance: 98.50 compute units
/// Usage rate: 5.37/hr
/// Active assignments: 1
/// ```
pub fn parse_usage_output(stdout: &str) -> ColabUsage {
    let mut out = ColabUsage {
        raw: stdout.trim().to_owned(),
        ..Default::default()
    };
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Current balance:") {
            let token = rest.split_whitespace().next().unwrap_or("");
            out.balance_cu = token.parse::<f64>().ok();
        } else if let Some(rest) = trimmed.strip_prefix("Usage rate:") {
            let token = rest.trim().split(['/', ' ']).next().unwrap_or("").trim();
            out.usage_rate_hr = token.parse::<f64>().ok();
        } else if let Some(rest) = trimmed.strip_prefix("Active assignments:") {
            let token = rest.split_whitespace().next().unwrap_or("");
            out.active_assignments = token.parse::<u32>().ok();
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColabSessionRow {
    pub name: String,
    pub endpoint: String,
    pub hardware: String,
    pub shape: String,
    pub variant: String,
    pub status: Option<String>,
}

/// Parse official `colab sessions` output lines:
/// `[name] endpoint | Hardware: A100 | Shape: High-RAM | Variant: GPU | Status: ACTIVE`
pub fn parse_sessions_output(stdout: &str) -> Vec<ColabSessionRow> {
    let mut rows = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('[') {
            continue;
        }
        let Some((name_part, rest)) = trimmed[1..].split_once(']') else {
            continue;
        };
        let parts: Vec<&str> = rest.split('|').map(str::trim).collect();
        let endpoint = parts.first().copied().unwrap_or("").to_owned();
        let mut hardware = "-".to_owned();
        let mut shape = "-".to_owned();
        let mut variant = "-".to_owned();
        let mut status = None;
        for part in parts.iter().skip(1) {
            if let Some(v) = part.strip_prefix("Hardware:") {
                hardware = v.trim().to_owned();
            } else if let Some(v) = part.strip_prefix("Shape:") {
                shape = v.trim().to_owned();
            } else if let Some(v) = part.strip_prefix("Variant:") {
                variant = v.trim().to_owned();
            } else if let Some(v) = part.strip_prefix("Status:") {
                status = Some(v.trim().to_owned());
            }
        }
        rows.push(ColabSessionRow {
            name: name_part.trim().to_owned(),
            endpoint,
            hardware,
            shape,
            variant,
            status,
        });
    }
    rows
}

/// Render the Python bootstrap script executed inside the Colab VM via `colab exec -f`.
/// Never embeds any secret token: it reads `ML_EXP_AGENT_TOKEN`, which the caller sets.
pub fn render_headless_bootstrap_python(
    server_url: &str,
    executor: &str,
    work_root: &str,
    max_session_hours: f64,
    idle_shutdown_minutes: u64,
    tpu_model: Option<&str>,
    session_name: &str,
) -> String {
    let server = server_url.trim_end_matches('/');
    let tpu_line = match tpu_model {
        Some(m) => format!("    \"--tpu-model\", {:?},\n", m),
        None => String::new(),
    };
    let machine = format!("machine={session_name}");
    format!(
        r#"import os, stat, subprocess, sys, urllib.request

token = os.environ.get("ML_EXP_AGENT_TOKEN", "").strip()
if not token:
    print("ml-exp-colab: missing ML_EXP_AGENT_TOKEN", file=sys.stderr, flush=True)
    sys.exit(2)

server = {server:?}
work_root = {work_root:?}
os.makedirs(work_root, mode=0o700, exist_ok=True)
os.chmod(work_root, 0o700)

worker = "/tmp/ml-exp-worker-rs"
req = urllib.request.Request(
    f"{{server}}/api/agent/v1/worker-binary",
    headers={{"Authorization": f"Bearer {{token}}"}},
)
with urllib.request.urlopen(req, timeout=60) as r, open(worker, "wb") as f:
    f.write(r.read())
os.chmod(worker, os.stat(worker).st_mode | stat.S_IXUSR)

cmd = [
    worker, "agent",
    "--server", server,
    "--executor", {executor:?},
    "--work-root", work_root,
    "--ephemeral",
    "--max-session-hours", "{max_session_hours:.2}",
    "--idle-shutdown-minutes", "{idle_shutdown_minutes}",
{tpu_line}    "--label", "provisioner=google-colab-cli",
    "--label", {machine:?},
]
rc = subprocess.run(cmd, env=os.environ.copy(), check=False).returncode
sys.exit(rc)
"#
    )
}

fn run_colab_capture(colab_bin: &str, args: &[String]) -> Result<String, String> {
    let mut command = Command::new(colab_bin);
    if matches!(args.first().map(String::as_str), Some("new" | "stop")) {
        // Half done, either would leave a VM that nobody stops.
        rented::shield(&mut command);
    }
    let out = command
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                COLAB_INSTALL_HINT.to_owned()
            } else {
                format!("failed to spawn `{colab_bin}`: {e}")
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
            "`{colab_bin} {}` failed (exit {:?}): {detail}",
            args.join(" "),
            out.status.code()
        ));
    }
    Ok(stdout)
}

pub fn fetch_usage(colab_bin: &str) -> Result<ColabUsage, String> {
    let stdout = run_colab_capture(colab_bin, &["usage".into()])?;
    Ok(parse_usage_output(&stdout))
}

pub fn usage_view(colab_bin: &str) -> Result<Value, String> {
    let u = fetch_usage(colab_bin)?;
    Ok(json!({
        "balance_cu": u.balance_cu,
        "usage_rate_hr": u.usage_rate_hr,
        "active_assignments": u.active_assignments,
        "raw": u.raw,
    }))
}

pub fn format_usage(v: &Value) -> String {
    let bal = v["balance_cu"]
        .as_f64()
        .map(|b| format!("{b:.2} CU"))
        .unwrap_or_else(|| "-".into());
    let rate = v["usage_rate_hr"]
        .as_f64()
        .map(|r| format!("{r:.2} CU/hr"))
        .unwrap_or_else(|| "-".into());
    let active = v["active_assignments"]
        .as_u64()
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".into());
    format!("Colab Compute Units: {bal} · Burn Rate: {rate} · Active VMs: {active}")
}

pub fn list_sessions_view(client: &Client, colab_bin: &str) -> Result<Value, String> {
    let stdout = run_colab_capture(colab_bin, &["sessions".into()])?;
    let colab_rows = parse_sessions_output(&stdout);
    let agents = client
        .get("/api/agents")
        .map_err(|e| format!("failed to query ml-exp agents: {e}"))?;
    let sessions_json: Vec<Value> = colab_rows
        .iter()
        .map(|r| {
            json!({
                "name": r.name,
                "endpoint": r.endpoint,
                "hardware": r.hardware,
                "shape": r.shape,
                "variant": r.variant,
                "status": r.status,
            })
        })
        .collect();
    Ok(json!({
        "colab_sessions": sessions_json,
        "agents": agents["agents"],
    }))
}

pub fn format_sessions_view(v: &Value) -> String {
    let sessions = v["colab_sessions"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut out = String::new();
    if sessions.is_empty() {
        out.push_str("No active Google Colab CLI sessions.\n");
    } else {
        out.push_str("COLAB_SESSION        HARDWARE  SHAPE     VARIANT  STATUS\n");
        for s in sessions {
            out.push_str(&format!(
                "{:<20} {:<9} {:<9} {:<8} {}\n",
                s["name"].as_str().unwrap_or("-"),
                s["hardware"].as_str().unwrap_or("-"),
                s["shape"].as_str().unwrap_or("-"),
                s["variant"].as_str().unwrap_or("-"),
                s["status"].as_str().unwrap_or("ACTIVE"),
            ));
        }
    }
    out.push('\n');
    out.push_str(&crate::agent::format_agent_list(v));
    out
}

pub fn stop_sessions(colab_bin: &str, names: &[String], stop_all: bool) -> Result<Value, String> {
    let targets: Vec<String> = if stop_all {
        let stdout = run_colab_capture(colab_bin, &["sessions".into()])?;
        parse_sessions_output(&stdout)
            .into_iter()
            .filter(|r| r.name.starts_with("ml-exp-"))
            .map(|r| r.name)
            .collect()
    } else {
        names.to_vec()
    };
    if targets.is_empty() {
        return Ok(json!({"stopped": [], "errors": []}));
    }
    let mut stopped = Vec::new();
    let mut errors = Vec::new();
    for name in targets {
        match run_colab_capture(colab_bin, &["stop".into(), "-s".into(), name.clone()]) {
            Ok(_) => stopped.push(name),
            Err(err) => errors.push(json!({"session": name, "error": err})),
        }
    }
    Ok(json!({"stopped": stopped, "errors": errors}))
}

#[cfg(test)]
mod tests;

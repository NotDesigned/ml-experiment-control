//! Serverless GPU container provisioner and queue-driven auto-scaler via official `modal`
//! (`ml-exp agent modal ls | up | down | autoscale`).
//!
//! Lets users submit unmodified PyTorch / JAX training commands (`ml-exp submit my-run
//! --executor modal-h100 --gpus 2 -- torchrun ...`) onto Modal's sub-5-second cold-start,
//! per-second-billed Serverless GPUs (`T4`, `L4`, `A10G`, `L40S`, `A100`, `A100-80GB`,
//! `H100`, `H200`, `B200`) with zero `@app.function` decorators in user training code.
use crate::Client;
use crate::presentation::fmt_table;
use ml_exp_core::cloud::agent::ProvisionerHeartbeatRequest;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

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
        "--label", "provisioner=modal-serverless",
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

struct TempScript(PathBuf);
impl Drop for TempScript {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct EphemeralTokenGuard<'a> {
    client: &'a Client,
    token_id: Option<String>,
}

impl Drop for EphemeralTokenGuard<'_> {
    fn drop(&mut self) {
        if let Some(tid) = self.token_id.take() {
            let _ = self.client.delete(&format!("/api/agents/tokens/{tid}"));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_or_mint_modal_token<'a>(
    client: &'a Client,
    token_file: Option<&PathBuf>,
    token_env: &str,
    work_root: &str,
    max_gpus: u32,
    max_sessions: u32,
    keep_token: bool,
    note: &str,
) -> Result<(String, EphemeralTokenGuard<'a>), String> {
    if let Some(path) = token_file {
        let tok = fs::read_to_string(path)
            .map_err(|e| format!("failed to read token file {}: {e}", path.display()))?
            .trim()
            .to_owned();
        if tok.is_empty() {
            return Err(format!("token file {} is empty", path.display()));
        }
        return Ok((
            tok,
            EphemeralTokenGuard {
                client,
                token_id: None,
            },
        ));
    }
    if let Ok(tok) = std::env::var(token_env) {
        let trimmed = tok.trim().to_owned();
        if !trimmed.is_empty() {
            return Ok((
                trimmed,
                EphemeralTokenGuard {
                    client,
                    token_id: None,
                },
            ));
        }
    }
    let resp = client
        .post(
            "/api/agents/tokens",
            &json!({
                "executor_prefix": "modal-",
                "work_root": work_root,
                "max_gpus": max_gpus.clamp(1, 8),
                "max_cpus": 128,
                "max_memory_gb": 1024,
                "max_sessions": max_sessions.max(8),
                "ephemeral": true,
                "note": note,
            }),
        )
        .map_err(|e| format!("failed to auto-mint scoped modal-* agent token: {e}"))?;
    let tok = resp["token"]
        .as_str()
        .ok_or_else(|| "server response missing agent token".to_owned())?
        .to_owned();
    let tid = if keep_token {
        None
    } else {
        resp["token_id"].as_str().map(str::to_owned)
    };
    Ok((
        tok,
        EphemeralTokenGuard {
            client,
            token_id: tid,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_one_modal_container(
    modal_bin: &str,
    server_url: &str,
    gpu_spec: &ModalGpuSpec,
    gpus: u32,
    cpus: u32,
    memory_gb: u32,
    timeout_secs: u64,
    executor: &str,
    work_root: &str,
    agent_token: &str,
    idle_shutdown_minutes: u64,
    once: bool,
    detach: bool,
    image: Option<&str>,
    volume: Option<&str>,
) -> Result<String, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let app_name = format!("ml-exp-{executor}-{ts}");
    let modal_gpu_arg = gpu_spec.modal_gpu_arg(gpus);
    let script = render_modal_runner_python(
        &app_name,
        server_url,
        executor,
        work_root,
        &modal_gpu_arg,
        f64::from(cpus.max(2)),
        memory_gb.max(8).saturating_mul(1024),
        timeout_secs.clamp(300, 86_400),
        idle_shutdown_minutes,
        once,
        image,
        volume,
    );
    let tmp_path =
        std::env::temp_dir().join(format!("ml-exp-modal-{}-{ts}.py", std::process::id()));
    fs::write(&tmp_path, script)
        .map_err(|e| format!("failed to write temporary Modal runner: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    let _tmp_guard = TempScript(tmp_path.clone());

    let mut args = vec!["run".to_owned()];
    if detach {
        args.push("--detach".into());
    }
    args.push(tmp_path.to_string_lossy().into_owned());

    eprintln!(
        "[ml-exp modal] launching serverless container '{app_name}' (gpu={modal_gpu_arg}, executor={executor})..."
    );
    let status = Command::new(modal_bin)
        .args(&args)
        .env("ML_EXP_AGENT_TOKEN", agent_token)
        .stdin(Stdio::null())
        .status()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                MODAL_INSTALL_HINT.to_owned()
            } else {
                format!("failed to invoke `{modal_bin} run`: {e}")
            }
        })?;
    if !status.success() {
        return Err(format!(
            "`{modal_bin} run` for '{app_name}' exited with status {:?}",
            status.code()
        ));
    }
    Ok(app_name)
}

#[derive(Clone, Debug)]
pub struct ModalUpOptions {
    pub modal_bin: String,
    pub server_url: String,
    pub gpu: String,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub timeout_secs: u64,
    pub executor: String,
    pub work_root: String,
    pub image: Option<String>,
    pub volume: Option<String>,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub idle_shutdown_minutes: u64,
    pub once: bool,
    pub detach: bool,
}

pub fn up(client: &Client, opts: ModalUpOptions) -> Result<Value, String> {
    let spec = ModalGpuSpec::parse(&opts.gpu)?;
    let resolved_executor = if opts.executor == "auto" {
        spec.executor_slug.clone()
    } else {
        opts.executor.clone()
    };
    let (agent_token, _tok_guard) = resolve_or_mint_modal_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        opts.gpus,
        8,
        opts.detach,
        &format!("ml-exp agent modal up ({resolved_executor})"),
    )?;
    let app_name = run_one_modal_container(
        &opts.modal_bin,
        &opts.server_url,
        &spec,
        opts.gpus,
        opts.cpus,
        opts.memory_gb,
        opts.timeout_secs,
        &resolved_executor,
        &opts.work_root,
        &agent_token,
        opts.idle_shutdown_minutes,
        opts.once,
        opts.detach,
        opts.image.as_deref(),
        opts.volume.as_deref(),
    )?;
    Ok(json!({
        "app_name": app_name,
        "executor": resolved_executor,
        "gpu": spec.modal_gpu_arg(opts.gpus),
        "reference_price_per_hr_usd": spec.reference_price_per_hr_usd() * f64::from(opts.gpus.max(1)),
        "detached": opts.detach,
    }))
}

#[derive(Clone, Debug)]
pub struct ModalAutoscaleOptions {
    pub modal_bin: String,
    pub server_url: String,
    pub executors: Vec<String>,
    pub max_containers: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub timeout_secs: u64,
    pub work_root: String,
    pub image: Option<String>,
    pub volume: Option<String>,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub idle_shutdown_minutes: u64,
    pub poll_secs: u64,
}

pub fn autoscale(client: &Client, opts: ModalAutoscaleOptions) -> Result<(), String> {
    if opts.executors.is_empty() {
        return Err("at least one `modal-*` executor is required for autoscale".into());
    }
    let mut gpu_map: BTreeMap<String, ModalGpuSpec> = BTreeMap::new();
    for ex in &opts.executors {
        ml_exp_core::identity::validate_id(ex)
            .map_err(|_| format!("invalid executor ID '{ex}'"))?;
        gpu_map.insert(ex.clone(), ModalGpuSpec::parse(ex)?);
    }
    // Verify `modal` binary is installed upfront.
    let _ = run_modal_capture(&opts.modal_bin, &["--version".into()])?;

    let (agent_token, _tok_guard) = resolve_or_mint_modal_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        8,
        opts.max_containers.max(8),
        false,
        "ml-exp agent modal autoscale",
    )?;

    let active_containers = Arc::new(AtomicU32::new(0));
    let mut last_spawn_by_exec: BTreeMap<String, Instant> = BTreeMap::new();
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));
    let min_price = gpu_map
        .values()
        .map(ModalGpuSpec::reference_price_per_hr_usd)
        .fold(None::<f64>, |acc, p| Some(acc.map_or(p, |a| a.min(p))));

    eprintln!(
        "[ml-exp modal autoscale] STANDBY for [{}] (max_containers={}, per-second serverless billing)",
        opts.executors.join(", "),
        opts.max_containers
    );

    loop {
        let current_active = active_containers.load(Ordering::Relaxed);
        let hb = ProvisionerHeartbeatRequest {
            provider: "modal-serverless".into(),
            executors: opts.executors.clone(),
            balance_cu: None,
            usage_rate_hr: None,
            balance_usd: None,
            price_per_hr_usd: min_price,
            active_vms: current_active,
            max_vms: opts.max_containers.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            eprintln!("[ml-exp modal autoscale] heartbeat warning: {err}");
        }

        if let Ok(agents_doc) = client.get("/api/agents") {
            if let Some(arr) = agents_doc["agents"].as_array() {
                for row in arr {
                    let Some(ex_id) = row["executor_id"].as_str() else {
                        continue;
                    };
                    let Some(spec) = gpu_map.get(ex_id).cloned() else {
                        continue;
                    };
                    let queued = row["queued_jobs"].as_u64().unwrap_or(0);
                    let sessions = row["session_count"].as_u64().unwrap_or(0);
                    if queued == 0 || sessions >= queued {
                        continue;
                    }
                    if active_containers.load(Ordering::Relaxed) >= opts.max_containers.max(1) {
                        break;
                    }
                    if last_spawn_by_exec
                        .get(ex_id)
                        .is_some_and(|t| t.elapsed() < Duration::from_secs(20))
                    {
                        continue;
                    }
                    last_spawn_by_exec.insert(ex_id.to_owned(), Instant::now());
                    active_containers.fetch_add(1, Ordering::Relaxed);

                    let modal_bin = opts.modal_bin.clone();
                    let server_url = opts.server_url.clone();
                    let work_root = opts.work_root.clone();
                    let image = opts.image.clone();
                    let volume = opts.volume.clone();
                    let cpus = opts.cpus;
                    let memory_gb = opts.memory_gb;
                    let timeout_secs = opts.timeout_secs;
                    let idle_mins = opts.idle_shutdown_minutes;
                    let token = agent_token.clone();
                    let ex_owned = ex_id.to_owned();
                    let active_ref = Arc::clone(&active_containers);
                    thread::spawn(move || {
                        if let Err(err) = run_one_modal_container(
                            &modal_bin,
                            &server_url,
                            &spec,
                            1,
                            cpus,
                            memory_gb,
                            timeout_secs,
                            &ex_owned,
                            &work_root,
                            &token,
                            idle_mins,
                            true,
                            false,
                            image.as_deref(),
                            volume.as_deref(),
                        ) {
                            eprintln!(
                                "[ml-exp modal autoscale] container for {ex_owned} failed: {err}"
                            );
                        }
                        active_ref.fetch_sub(1, Ordering::Relaxed);
                    });
                }
            }
        }
        thread::sleep(poll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modal_gpu_specs_and_renders_secret_free_runner() {
        let h100 = ModalGpuSpec::parse("modal-h100").unwrap();
        assert_eq!(h100.modal_gpu, "H100");
        assert_eq!(h100.executor_slug, "modal-h100");
        assert_eq!(h100.modal_gpu_arg(1), "H100");
        assert_eq!(h100.modal_gpu_arg(4), "H100:4");

        let a100_80 = ModalGpuSpec::parse("A100-80GB").unwrap();
        assert_eq!(a100_80.executor_slug, "modal-a100-80gb");

        let py = render_modal_runner_python(
            "ml-exp-modal-h100-1",
            "https://exp.example.com/",
            "modal-h100",
            "/tmp/ml-exp",
            "H100:2",
            16.0,
            65536,
            7200,
            2,
            true,
            None,
            Some("ml-exp-cache"),
        );
        assert!(py.contains("gpu=\"H100:2\""));
        assert!(py.contains("modal.Volume.from_name(\"ml-exp-cache\""));
        assert!(py.contains("provisioner=modal-serverless"));
        assert!(!py.contains("ml_exp_agt_"));

        let apps = parse_modal_apps_json(
            r#"[
                {"App ID": "ap-111", "Description": "ml-exp-modal-h100-1", "State": "ephemeral"},
                {"App ID": "ap-222", "Description": "other-app", "State": "deployed"},
                {"App ID": "ap-333", "Description": "ml-exp-modal-l4-2", "State": "stopped"}
            ]"#,
        );
        assert_eq!(apps.len(), 1);
        assert_eq!(apps[0]["App ID"], "ap-111");
    }
}

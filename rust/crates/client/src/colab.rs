//! Official `google-colab-cli` headless provisioner and queue-driven auto-scaler
//! (`ml-exp agent colab up | down | ls | usage | autoscale`).
//!
//! Invokes Google's official Apache-2.0 `colab` CLI (`uv tool install google-colab-cli`)
//! using the user's own OAuth2/ADC session — zero credential scraping or ToS bypasses —
//! and pairs it with the `ml-exp` Reverse-Pull Agent protocol for full GPU (`T4`, `L4`,
//! `G4`, `A100`, `H100`) and TPU (`v5e1`, `v6e1`) experiment lifecycle management.
use crate::Client;
use ml_exp_core::cloud::agent::ProvisionerHeartbeatRequest;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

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
/// Never embeds any secret token: reads `ML_EXP_AGENT_TOKEN` passed via `colab exec --env`.
pub fn render_headless_bootstrap_python(
    server_url: &str,
    executor: &str,
    work_root: &str,
    max_session_hours: f64,
    idle_shutdown_minutes: u64,
    tpu_model: Option<&str>,
) -> String {
    let server = server_url.trim_end_matches('/');
    let tpu_line = match tpu_model {
        Some(m) => format!("    \"--tpu-model\", {:?},\n", m),
        None => String::new(),
    };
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
]
rc = subprocess.run(cmd, env=os.environ.copy(), check=False).returncode
sys.exit(rc)
"#
    )
}

fn run_colab_capture(colab_bin: &str, args: &[String]) -> Result<String, String> {
    let out = Command::new(colab_bin)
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

struct SessionGuard {
    colab_bin: String,
    session_name: String,
    keep: bool,
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        if !self.keep {
            eprintln!(
                "[ml-exp colab] releasing Colab VM '{}' via `colab stop`...",
                self.session_name
            );
            let _ = run_colab_capture(
                &self.colab_bin,
                &["stop".into(), "-s".into(), self.session_name.clone()],
            );
        }
    }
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

fn resolve_or_mint_token<'a>(
    client: &'a Client,
    token_file: Option<&PathBuf>,
    token_env: &str,
    work_root: &str,
    max_sessions: u32,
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
    // Auto-mint a short-lived scoped `colab-*` token and revoke it automatically on exit.
    let resp = client
        .post(
            "/api/agents/tokens",
            &json!({
                "executor_prefix": "colab-",
                "work_root": work_root,
                "max_gpus": 1,
                "max_cpus": 16,
                "max_memory_gb": 128,
                "max_sessions": max_sessions.max(4),
                "ephemeral": true,
                "note": note,
            }),
        )
        .map_err(|e| format!("failed to auto-mint scoped colab-* agent token: {e}"))?;
    let tok = resp["token"]
        .as_str()
        .ok_or_else(|| "server response missing agent token".to_owned())?
        .to_owned();
    let tid = resp["token_id"].as_str().map(str::to_owned);
    eprintln!(
        "[ml-exp colab] minted ephemeral scoped `colab-*` token {} (auto-revoked on exit)",
        tid.as_deref().unwrap_or("?")
    );
    Ok((
        tok,
        EphemeralTokenGuard {
            client,
            token_id: tid,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_one_colab_vm(
    colab_bin: &str,
    server_url: &str,
    session_name: &str,
    hardware: &ColabHardware,
    high_mem: bool,
    executor: &str,
    work_root: &str,
    agent_token: &str,
    max_session_hours: f64,
    idle_shutdown_minutes: u64,
    keep: bool,
) -> Result<(), String> {
    let mut new_args = vec!["new".into(), "-s".into(), session_name.to_owned()];
    new_args.extend(hardware.colab_new_args(high_mem));
    eprintln!(
        "[ml-exp colab] provisioning VM '{session_name}' ({:?}{})...",
        hardware,
        if high_mem { ", high-mem" } else { "" }
    );
    run_colab_capture(colab_bin, &new_args)?;
    let _guard = SessionGuard {
        colab_bin: colab_bin.to_owned(),
        session_name: session_name.to_owned(),
        keep,
    };

    let script = render_headless_bootstrap_python(
        server_url,
        executor,
        work_root,
        max_session_hours,
        idle_shutdown_minutes,
        hardware.tpu_model(),
    );
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_path = std::env::temp_dir().join(format!(
        "ml-exp-colab-bootstrap-{}-{ts}.py",
        std::process::id()
    ));
    fs::write(&tmp_path, script)
        .map_err(|e| format!("failed to write temporary bootstrap script: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    let _tmp_guard = TempScript(tmp_path.clone());

    let mut exec_args = vec![
        "exec".into(),
        "-s".into(),
        session_name.to_owned(),
        "--env".into(),
        format!("ML_EXP_AGENT_TOKEN={agent_token}"),
    ];
    if let Some(tpu) = hardware.tpu_model() {
        exec_args.push("--env".into());
        exec_args.push(format!("ML_EXP_AGENT_TPU_MODEL={tpu}"));
    }
    exec_args.push("-f".into());
    exec_args.push(tmp_path.to_string_lossy().into_owned());

    eprintln!("[ml-exp colab] VM '{session_name}' ready; connecting agent to {server_url}...");
    let status = Command::new(colab_bin)
        .args(&exec_args)
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("failed to run `{colab_bin} exec`: {e}"))?;
    if !status.success() {
        return Err(format!(
            "Colab agent session '{session_name}' exited with status {:?}",
            status.code()
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct ColabUpOptions {
    pub colab_bin: String,
    pub server_url: String,
    pub hardware: ColabHardware,
    pub high_mem: bool,
    pub count: u32,
    pub session_prefix: Option<String>,
    pub executor: String,
    pub work_root: String,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub max_session_hours: f64,
    pub idle_shutdown_minutes: u64,
    pub keep: bool,
}

pub fn up(client: &Client, opts: ColabUpOptions) -> Result<Value, String> {
    let count = opts.count.clamp(1, 8);
    let (token, _tok_guard) = resolve_or_mint_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        count.max(4),
        "ml-exp agent colab up",
    )?;
    let prefix = opts
        .session_prefix
        .unwrap_or_else(|| format!("ml-exp-{}", opts.hardware.slug()));
    let suffix_base = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        % 10_000;

    let mut handles = Vec::with_capacity(count as usize);
    for idx in 1..=count {
        let sess_name = if count == 1 {
            format!("{prefix}-{suffix_base}")
        } else {
            format!("{prefix}-{suffix_base}-{idx}")
        };
        let colab_bin = opts.colab_bin.clone();
        let server_url = opts.server_url.clone();
        let hardware = opts.hardware.clone();
        let executor = opts.executor.clone();
        let work_root = opts.work_root.clone();
        let tok = token.clone();
        let high_mem = opts.high_mem;
        let max_hours = opts.max_session_hours;
        let idle_mins = opts.idle_shutdown_minutes;
        let keep = opts.keep;
        handles.push(thread::spawn(move || {
            let res = run_one_colab_vm(
                &colab_bin,
                &server_url,
                &sess_name,
                &hardware,
                high_mem,
                &executor,
                &work_root,
                &tok,
                max_hours,
                idle_mins,
                keep,
            );
            (sess_name, res)
        }));
    }

    let mut sessions = Vec::new();
    let mut first_err: Option<String> = None;
    for h in handles {
        match h.join() {
            Ok((name, Ok(()))) => sessions.push(json!({"session": name, "status": "completed"})),
            Ok((name, Err(err))) => {
                sessions.push(json!({"session": name, "status": "error", "error": err}));
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some("worker thread panicked".into());
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(json!({
        "hardware": opts.hardware.slug(),
        "sessions": sessions,
    }))
}

#[derive(Clone, Debug)]
pub struct ColabAutoscaleOptions {
    pub colab_bin: String,
    pub server_url: String,
    pub executors: Vec<String>,
    pub high_mem: bool,
    pub max_vms: u32,
    pub min_balance_cu: Option<f64>,
    pub work_root: String,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub max_session_hours: f64,
    pub idle_shutdown_minutes: u64,
    pub poll_secs: u64,
}

pub fn autoscale(client: &Client, opts: ColabAutoscaleOptions) -> Result<(), String> {
    if opts.executors.is_empty() {
        return Err("specify at least one executor in `--executors` (e.g. colab-t4,colab-a100,colab-tpu-v5e1)".into());
    }
    let mut hw_map: BTreeMap<String, ColabHardware> = BTreeMap::new();
    for ex in &opts.executors {
        let hw = ColabHardware::from_executor_id(ex)?;
        hw_map.insert(ex.clone(), hw);
    }
    // Verify `colab` CLI is installed and authorized up front.
    let initial_usage = fetch_usage(&opts.colab_bin)?;
    eprintln!(
        "[ml-exp colab autoscale] {} · watching {} executor(s): {}",
        format_usage(&json!({
            "balance_cu": initial_usage.balance_cu,
            "usage_rate_hr": initial_usage.usage_rate_hr,
            "active_assignments": initial_usage.active_assignments,
        })),
        hw_map.len(),
        opts.executors.join(", ")
    );

    let (token, _tok_guard) = resolve_or_mint_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        opts.max_vms.max(4),
        "ml-exp agent colab autoscale",
    )?;

    let stop = Arc::new(AtomicBool::new(false));
    let active_vms = Arc::new(AtomicU32::new(0));
    let launching: Arc<Mutex<BTreeMap<String, u32>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));
    let mut cached_usage = initial_usage;
    let mut last_usage_check = Instant::now();
    let mut seq = 0u64;

    eprintln!(
        "[ml-exp colab autoscale] STANDBY active (max_vms={}, idle_shutdown={}m). Press Ctrl-C to stop.",
        opts.max_vms, opts.idle_shutdown_minutes
    );

    while !stop.load(Ordering::Relaxed) {
        if last_usage_check.elapsed() >= Duration::from_secs(60) {
            if let Ok(u) = fetch_usage(&opts.colab_bin) {
                cached_usage = u;
            }
            last_usage_check = Instant::now();
        }
        let current_active = active_vms.load(Ordering::Relaxed);
        let hb = ProvisionerHeartbeatRequest {
            provider: "google-colab-cli".into(),
            executors: opts.executors.clone(),
            balance_cu: cached_usage.balance_cu,
            usage_rate_hr: cached_usage.usage_rate_hr,
            balance_usd: None,
            price_per_hr_usd: None,
            active_vms: current_active,
            max_vms: opts.max_vms.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            eprintln!("[ml-exp colab autoscale] warning: provisioner heartbeat failed: {err}");
        }

        if let Ok(agents_doc) = client.get("/api/agents") {
            if let Some(arr) = agents_doc["agents"].as_array() {
                for row in arr {
                    let Some(ex_id) = row["executor_id"].as_str() else {
                        continue;
                    };
                    let Some(hw) = hw_map.get(ex_id) else {
                        continue;
                    };
                    let queued = row["queued_jobs"].as_u64().unwrap_or(0);
                    let sessions = row["session_count"].as_u64().unwrap_or(0) as u32;
                    let max_sess = row["max_sessions"].as_u64().unwrap_or(4) as u32;
                    let draining = row["draining"].as_bool().unwrap_or(false);
                    if queued == 0 || draining {
                        continue;
                    }
                    let cur_total = active_vms.load(Ordering::Relaxed);
                    if cur_total >= opts.max_vms {
                        continue;
                    }
                    if let (Some(floor), Some(bal)) = (opts.min_balance_cu, cached_usage.balance_cu)
                    {
                        if bal < floor {
                            eprintln!(
                                "[ml-exp colab autoscale] budget guard: balance {bal:.2} CU < floor {floor:.2} CU; skipping scale-up for {ex_id}"
                            );
                            continue;
                        }
                    }
                    let in_flight = launching
                        .lock()
                        .ok()
                        .and_then(|m| m.get(ex_id).copied())
                        .unwrap_or(0);
                    if sessions + in_flight >= max_sess || in_flight as u64 >= queued {
                        continue;
                    }
                    // Scale up 1 VM for this queued executor!
                    seq += 1;
                    let sess_name = format!(
                        "ml-exp-{}-{}",
                        hw.slug(),
                        (SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs()
                            % 10_000)
                            + seq
                    );
                    active_vms.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut m) = launching.lock() {
                        *m.entry(ex_id.to_owned()).or_insert(0) += 1;
                    }
                    let colab_bin = opts.colab_bin.clone();
                    let server_url = opts.server_url.clone();
                    let hw_cloned = hw.clone();
                    let ex_owned = ex_id.to_owned();
                    let work_root = opts.work_root.clone();
                    let tok = token.clone();
                    let high_mem = opts.high_mem;
                    let max_hours = opts.max_session_hours;
                    let idle_mins = opts.idle_shutdown_minutes;
                    let active_ref = Arc::clone(&active_vms);
                    let launch_ref = Arc::clone(&launching);
                    eprintln!(
                        "[ml-exp colab autoscale] {ex_owned} has {queued} queued job(s) -> scaling up '{sess_name}'"
                    );
                    thread::spawn(move || {
                        let res = run_one_colab_vm(
                            &colab_bin,
                            &server_url,
                            &sess_name,
                            &hw_cloned,
                            high_mem,
                            &ex_owned,
                            &work_root,
                            &tok,
                            max_hours,
                            idle_mins,
                            false,
                        );
                        if let Err(err) = res {
                            eprintln!(
                                "[ml-exp colab autoscale] VM '{sess_name}' ended with error: {err}"
                            );
                        }
                        active_ref.fetch_sub(1, Ordering::Relaxed);
                        if let Ok(mut m) = launch_ref.lock() {
                            if let Some(cnt) = m.get_mut(&ex_owned) {
                                *cnt = cnt.saturating_sub(1);
                            }
                        }
                    });
                }
            }
        }

        thread::sleep(poll);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_executors_and_flags_for_gpus_and_tpus() {
        assert_eq!(
            ColabHardware::from_executor_id("colab-a100").unwrap(),
            ColabHardware::Gpu("A100".into())
        );
        assert_eq!(
            ColabHardware::from_executor_id("colab-h100").unwrap(),
            ColabHardware::Gpu("H100".into())
        );
        assert_eq!(
            ColabHardware::from_executor_id("colab-tpu-v5e1").unwrap(),
            ColabHardware::Tpu("v5e1".into())
        );
        assert_eq!(
            ColabHardware::from_executor_id("colab-tpu-v6e1").unwrap(),
            ColabHardware::Tpu("v6e1".into())
        );
        assert_eq!(
            ColabHardware::from_flags(None, Some("v5e1"))
                .unwrap()
                .colab_new_args(false),
            vec!["--tpu", "v5e1"]
        );
        assert_eq!(
            ColabHardware::from_flags(Some("A100"), None)
                .unwrap()
                .colab_new_args(true),
            vec!["--gpu", "A100", "--high-mem"]
        );
        assert!(ColabHardware::from_flags(Some("A100"), Some("v5e1")).is_err());
    }

    #[test]
    fn parses_official_colab_usage_and_sessions() {
        let usage = parse_usage_output(
            "Current balance: 98.50 compute units\nUsage rate: 5.37/hr\nActive assignments: 2\n",
        );
        assert_eq!(usage.balance_cu, Some(98.5));
        assert_eq!(usage.usage_rate_hr, Some(5.37));
        assert_eq!(usage.active_assignments, Some(2));

        let rows = parse_sessions_output(
            "[ml-exp-tpu-v5e1-1] m-s-abc123 | Hardware: V5E1 | Shape: Standard | Variant: TPU | Status: ACTIVE\n",
        );
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "ml-exp-tpu-v5e1-1");
        assert_eq!(rows[0].hardware, "V5E1");
        assert_eq!(rows[0].variant, "TPU");
        assert_eq!(rows[0].status.as_deref(), Some("ACTIVE"));
    }

    #[test]
    fn headless_bootstrap_never_embeds_secret_token() {
        let py = render_headless_bootstrap_python(
            "https://ml-exp.adscn.dev",
            "colab-tpu-v5e1",
            "/content/ml-exp",
            11.0,
            15,
            Some("v5e1"),
        );
        assert!(py.contains("os.environ.get(\"ML_EXP_AGENT_TOKEN\""));
        assert!(py.contains("--tpu-model"));
        assert!(py.contains("v5e1"));
        assert!(!py.contains("ml_exp_agt_"));
    }
}

//! Reverse-pull worker agent daemon (`ml-exp-worker-rs agent`).
//!
//! Connects outbound over HTTPS to `ml-expd`, registers local hardware & runtimes,
//! maintains 15s heartbeats + 25s long-poll job claims, schedules single-GPU (Colab)
//! or multi-GPU (local workstation) jobs with `nvidia-smi` VRAM conflict detection,
//! and supervises each leased job as an isolated `cloud-launch --agent-mode` child.
use ml_exp_core::{
    cloud::agent::{
        self, ActiveLeaseReport, AgentJobState, AgentRuntimeSpec, ClaimRequest, ClaimResponse,
        ClaimedExec, ClaimedJob, ExecStateReport, ExecStateResponse, GpuHeartbeat, GpuInventory,
        HeartbeatRequest, HeartbeatResponse, JobStateReport, PROTOCOL_VERSION, RegisterRequest,
        RegisterResponse,
    },
    datasets::SharedDataset,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{CString, OsString},
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    os::unix::{fs::PermissionsExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const EXTERNAL_VRAM_DEFAULT_MB: u64 = 1024;
const PACKAGE_TOKEN_ENV: &str = "ML_EXP_AGENT_PACKAGE_TOKEN";

#[derive(Clone, Debug)]
pub struct AgentConfig {
    pub server_url: String,
    pub executor: String,
    pub token: String,
    pub work_root: PathBuf,
    pub ephemeral: bool,
    pub max_concurrent_jobs: Option<u32>,
    pub allow_gpus: Option<BTreeSet<u32>>,
    pub require_gpu_model: Option<String>,
    pub tpu_model: Option<String>,
    pub external_vram_threshold_mb: u64,
    pub min_free_vram_mb: Option<u64>,
    pub runtimes: Vec<(String, PathBuf)>,
    pub shared_datasets: Vec<SharedDataset>,
    pub max_session_hours: Option<f64>,
    pub idle_shutdown_minutes: Option<u64>,
    pub min_free_disk_gb: u64,
    pub max_work_gb: Option<u64>,
    pub gc_older_than_secs: Option<u64>,
    pub claim_wait_secs: u64,
    pub use_proxy: bool,
    pub allow_insecure_http: bool,
    pub once: bool,
    pub labels: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct GpuSample {
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub memory_total_mb: u64,
    pub memory_used_mb: u64,
    pub memory_free_mb: u64,
    pub utilization_pct: Option<u32>,
}

#[derive(Clone, Debug)]
struct RunningJob {
    job_id: String,
    lease_id: String,
    project: String,
    run_id: String,
    attempt_id: String,
    pid: u32,
    assigned_gpus: Vec<u32>,
    cpus: u32,
    memory_gb: u32,
    drain_grace_secs: u64,
    state: AgentJobState,
    cancel_requested: bool,
    cancel_sent_at: Option<Instant>,
    drain_requested: bool,
    drain_sent_at: Option<Instant>,
}

struct SharedState {
    session_id: String,
    executor_id: String,
    heartbeat_interval_secs: u64,
    running: BTreeMap<String, RunningJob>,
    local_draining: bool,
    server_draining: bool,
    reexec_on_drain: bool,
    upgrade_downloaded: bool,
    need_reregister: bool,
    fatal_disconnect: bool,
    last_activity: Instant,
    completed_jobs: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GcPolicy {
    pub min_free_bytes: u64,
    pub max_work_bytes: Option<u64>,
    pub max_age_secs: Option<u64>,
    /// Minimum age in seconds before a completed attempt is eligible for pruning
    /// (protects just-finished attempts handing off detached checkpoint archivers).
    pub grace_secs: u64,
}

impl GcPolicy {
    pub fn is_enabled(&self) -> bool {
        self.min_free_bytes > 0 || self.max_work_bytes.is_some() || self.max_age_secs.is_some()
    }
}

pub fn parse_human_duration_secs(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("duration cannot be empty".into());
    }
    let (num_str, mult) = if let Some(n) = trimmed.strip_suffix('s') {
        (n, 1u64)
    } else if let Some(n) = trimmed.strip_suffix('m') {
        (n, 60u64)
    } else if let Some(n) = trimmed.strip_suffix('h') {
        (n, 3600u64)
    } else if let Some(n) = trimmed.strip_suffix('d') {
        (n, 86_400u64)
    } else if let Some(n) = trimmed.strip_suffix('w') {
        (n, 7 * 86_400u64)
    } else {
        (trimmed, 1u64)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid duration '{raw}' (examples: `30m`, `12h`, `2d`, `7d`)"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("duration '{raw}' must be positive"));
    }
    Ok(((val * (mult as f64)).round() as u64).max(1))
}

/// Unified external GPU occupancy predicate:
/// - When `--min-free-vram-gb` (`min_free_vram_mb`) is set, a GPU is considered externally
///   busy iff its real-time free VRAM is below `min_free_vram_mb`.
/// - Otherwise, a GPU is considered externally busy iff `memory_used_mb > external_vram_threshold_mb`.
pub fn gpu_is_externally_busy(
    g: &GpuSample,
    external_vram_threshold_mb: u64,
    min_free_vram_mb: Option<u64>,
) -> bool {
    if let Some(min_free) = min_free_vram_mb {
        g.memory_free_mb < min_free
    } else {
        g.memory_used_mb > external_vram_threshold_mb
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerUpdateOutcome {
    AlreadyUpToDate {
        sha256: String,
    },
    Updated {
        previous_sha256: String,
        new_sha256: String,
        bytes: usize,
    },
}

fn sha256_file_prefixed(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut f = fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(format!("sha256:{:x}", hasher.finalize()))
}

/// Download `/api/agent/v1/worker-binary`, verify SHA-256 against `x-ml-exp-worker-sha256`,
/// and atomically `rename` over `target_binary` (safe while old inode is still executing).
pub fn update_worker_binary(
    server_url: &str,
    token: &str,
    target_binary: &Path,
    use_proxy: bool,
    allow_insecure_http: bool,
    force: bool,
) -> Result<WorkerUpdateOutcome, String> {
    use sha2::{Digest, Sha256};
    let server = validate_server_url(server_url, allow_insecure_http)?;
    let client = build_http_client(Duration::from_secs(180), use_proxy)?;
    let prev_sha = sha256_file_prefixed(target_binary).unwrap_or_default();
    let url = format!("{server}/api/agent/v1/worker-binary");
    let mut req = client
        .get(&url)
        .bearer_auth(token)
        .header("x-ml-exp-agent-protocol", PROTOCOL_VERSION.to_string());
    if !force && !prev_sha.is_empty() {
        req = req.header("if-none-match", format!("\"{prev_sha}\""));
    }
    let resp = req
        .send()
        .map_err(|e| format!("failed to download worker binary: {e}"))?;
    let status = resp.status().as_u16();
    if status == 304 {
        return Ok(WorkerUpdateOutcome::AlreadyUpToDate { sha256: prev_sha });
    }
    if status != 200 {
        return Err(format!(
            "server rejected worker binary download with HTTP {status}"
        ));
    }
    let expected_hdr = resp
        .headers()
        .get("x-ml-exp-worker-sha256")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    const MAX_WORKER_BYTES: u64 = 128 * 1024 * 1024;
    let mut bytes = Vec::new();
    resp.take(MAX_WORKER_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("interrupted while reading worker binary: {e}"))?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_WORKER_BYTES {
        return Err("downloaded worker binary size out of bounds".into());
    }
    let computed_sha = format!("sha256:{:x}", Sha256::digest(&bytes));
    if let Some(exp) = &expected_hdr {
        if exp != &computed_sha {
            return Err(format!(
                "worker binary SHA-256 mismatch: header {exp} != body {computed_sha}"
            ));
        }
    }
    if !force && computed_sha == prev_sha {
        return Ok(WorkerUpdateOutcome::AlreadyUpToDate {
            sha256: computed_sha,
        });
    }
    let parent = target_binary
        .parent()
        .ok_or_else(|| format!("invalid target binary path {}", target_binary.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    let staged = parent.join(format!(
        ".{}.new.{}",
        target_binary
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("ml-exp-worker-rs"),
        std::process::id()
    ));
    {
        let mut f = fs::File::create(&staged)
            .map_err(|e| format!("failed to create {}: {e}", staged.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("failed to write {}: {e}", staged.display()))?;
        f.set_permissions(fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("failed to chmod {}: {e}", staged.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed to fsync {}: {e}", staged.display()))?;
    }
    if let Err(err) = fs::rename(&staged, target_binary) {
        let _ = fs::remove_file(&staged);
        return Err(format!(
            "failed to atomically replace {}: {err}",
            target_binary.display()
        ));
    }
    Ok(WorkerUpdateOutcome::Updated {
        previous_sha256: prev_sha,
        new_sha256: computed_sha,
        bytes: bytes.len(),
    })
}

/// Best-effort discovery of `(server_url, token_file, binary_path)` from installed
/// `ml-exp-agent-*.service` systemd units and `~/.config/ml-exp-agent/*.token` so
/// `ml-exp-worker-rs update --graceful` works with zero arguments on persistent hosts.
pub fn auto_discover_agent_credentials() -> (Option<String>, Option<PathBuf>, Option<PathBuf>) {
    let mut unit_dirs = Vec::new();
    let mut token_dirs = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        unit_dirs.push(h.join(".config/systemd/user"));
        token_dirs.push(h.join(".config/ml-exp-agent"));
    }
    unit_dirs.push(PathBuf::from("/etc/systemd/system"));
    token_dirs.push(PathBuf::from("/etc/ml-exp-agent"));

    let mut server = None;
    let mut token_file = None;
    let mut binary = None;

    for dir in unit_dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let fname_str = fname.to_string_lossy();
            if !fname_str.starts_with("ml-exp-agent-") || !fname_str.ends_with(".service") {
                continue;
            }
            let Ok(text) = fs::read_to_string(entry.path()) else {
                continue;
            };
            for line in text.lines() {
                if let Some(exec) = line.trim().strip_prefix("ExecStart=") {
                    let parts: Vec<&str> = exec.split_whitespace().collect();
                    if binary.is_none() {
                        if let Some(first) = parts.first() {
                            let p = PathBuf::from(first.trim_matches('"'));
                            if p.is_absolute() {
                                binary = Some(p);
                            }
                        }
                    }
                    for win in parts.windows(2) {
                        match win[0] {
                            "--server" if server.is_none() => {
                                server = Some(win[1].trim_matches('"').to_owned());
                            }
                            "--token-file" if token_file.is_none() => {
                                token_file = Some(PathBuf::from(win[1].trim_matches('"')));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    if token_file.is_none() {
        for dir in token_dirs {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("token") && p.is_file() {
                    token_file = Some(p);
                    break;
                }
            }
            if token_file.is_some() {
                break;
            }
        }
    }
    (server, token_file, binary)
}

/// Signal live local `ml-exp-worker-rs agent` daemons owned by the current UID with
/// `SIGUSR2` so they drain active jobs and `execv()` into the newly installed binary.
pub fn signal_running_agents_graceful_reexec() -> Vec<u32> {
    let self_pid = std::process::id();
    let my_uid = unsafe { libc::geteuid() };
    let mut signaled = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return signaled;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid == self_pid || pid == 0 {
            continue;
        }
        let proc_dir = entry.path();
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let Ok(meta) = fs::metadata(&proc_dir) else {
                continue;
            };
            if meta.uid() != my_uid {
                continue;
            }
        }
        let Ok(cmdline) = fs::read(proc_dir.join("cmdline")) else {
            continue;
        };
        let args: Vec<String> = cmdline
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        if args.len() < 2 {
            continue;
        }
        let is_worker = args[0].ends_with("ml-exp-worker-rs");
        let is_agent_daemon = args[1] == "agent"
            && args
                .get(2)
                .is_none_or(|sub| sub != "install-systemd" && sub != "update");
        if is_worker && is_agent_daemon {
            let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGUSR2) };
            if rc == 0 {
                signaled.push(pid);
            }
        }
    }
    signaled
}

#[derive(Debug)]
enum ApiError {
    Unauthorized(String),
    NotFound(String),
    Conflict(String),
    Rejected(u16, String),
    Transport(String),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unauthorized(m) => write!(f, "unauthorized: {m}"),
            Self::NotFound(m) => write!(f, "not found: {m}"),
            Self::Conflict(m) => write!(f, "conflict: {m}"),
            Self::Rejected(code, m) => write!(f, "HTTP {code}: {m}"),
            Self::Transport(m) => write!(f, "transport error: {m}"),
        }
    }
}

fn validate_server_url(raw: &str, allow_insecure_http: bool) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let url = reqwest::Url::parse(trimmed).map_err(|e| format!("invalid --server URL: {e}"))?;
    let host = url.host_str().unwrap_or("");
    let is_loopback = matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]");
    match url.scheme() {
        "https" => {}
        "http" if is_loopback || allow_insecure_http => {}
        _ => {
            return Err(
                "agent --server must use https:// (or loopback http:// for local testing)".into(),
            );
        }
    }
    Ok(trimmed.to_owned())
}

fn build_http_client(
    timeout: Duration,
    use_proxy: bool,
) -> Result<reqwest::blocking::Client, String> {
    let mut b = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(timeout);
    if !use_proxy {
        b = b.no_proxy();
    }
    b.build()
        .map_err(|e| format!("http client init failed: {e}"))
}

fn post_json<Req: serde::Serialize, Resp: serde::de::DeserializeOwned>(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    body: &Req,
) -> Result<Option<Resp>, ApiError> {
    let payload = serde_json::to_vec(body).map_err(|e| ApiError::Transport(e.to_string()))?;
    let resp = client
        .post(url)
        .bearer_auth(token)
        .header("content-type", "application/json")
        .header("x-ml-exp-agent-protocol", PROTOCOL_VERSION.to_string())
        .body(payload)
        .send()
        .map_err(|e| ApiError::Transport(e.to_string()))?;
    let status = resp.status().as_u16();
    if status == 204 {
        return Ok(None);
    }
    let text = resp.text().unwrap_or_default();
    match status {
        200 | 201 => {
            let parsed: Resp =
                serde_json::from_str(&text).map_err(|e| ApiError::Transport(e.to_string()))?;
            Ok(Some(parsed))
        }
        401 | 403 => Err(ApiError::Unauthorized(text)),
        404 => Err(ApiError::NotFound(text)),
        409 => Err(ApiError::Conflict(text)),
        _ => Err(ApiError::Rejected(status, text)),
    }
}

pub fn parse_nvidia_smi_csv(raw: &str) -> Vec<GpuSample> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 6 {
            continue;
        }
        let Ok(index) = cols[0].parse::<u32>() else {
            continue;
        };
        let uuid = cols[1].to_owned();
        let name = cols[2].to_owned();
        let memory_total_mb = cols[3].parse::<u64>().unwrap_or(0);
        let memory_used_mb = cols[4].parse::<u64>().unwrap_or(0);
        let memory_free_mb = cols[5]
            .parse::<u64>()
            .unwrap_or_else(|_| memory_total_mb.saturating_sub(memory_used_mb));
        let utilization_pct = cols.get(6).and_then(|s| s.parse::<u32>().ok());
        out.push(GpuSample {
            index,
            uuid,
            name,
            memory_total_mb,
            memory_used_mb,
            memory_free_mb,
            utilization_pct,
        });
    }
    out
}

/// Map a Google PCI device ID (vendor `0x1ae0`) to `(canonical_name, hbm_mib)`.
pub fn tpu_pci_device_info(device_hex: &str) -> (&'static str, u64) {
    let norm = device_hex
        .trim()
        .trim_start_matches("0x")
        .to_ascii_lowercase();
    match norm.as_str() {
        "006f" => ("Google TPU v6e1", 32_768),
        "0063" | "0062" => ("Google TPU v5e1", 16_384),
        "005e" => ("Google TPU v5p", 98_304),
        "0056" => ("Google TPU v4", 32_768),
        "0027" => ("Google TPU v2", 8_192),
        _ => ("Google TPU", 16_384),
    }
}

/// Normalize an explicit or environment-provided TPU hint (e.g. `"v5e1"`, `"v6e-1"`,
/// `"v5litepod-1"`) into `(canonical_name, hbm_mib)`.
pub fn normalize_tpu_model(hint: Option<&str>, pci_fallback: Option<(&str, u64)>) -> (String, u64) {
    if let Some(raw) = hint.map(str::trim).filter(|s| !s.is_empty()) {
        let upper = raw.to_ascii_uppercase();
        if upper.contains("V6E") {
            return ("Google TPU v6e1".into(), 32_768);
        }
        if upper.contains("V5E") || upper.contains("V5LITEPOD") {
            return ("Google TPU v5e1".into(), 16_384);
        }
        if upper.contains("V5P") {
            return ("Google TPU v5p".into(), 98_304);
        }
        if upper.contains("V4") {
            return ("Google TPU v4".into(), 32_768);
        }
        if upper.contains("V3") {
            return ("Google TPU v3".into(), 16_384);
        }
        if upper.contains("V2") {
            return ("Google TPU v2".into(), 8_192);
        }
        let label = if upper.contains("TPU") {
            raw.to_owned()
        } else {
            format!("Google TPU {raw}")
        };
        return (label, pci_fallback.map_or(16_384, |(_, m)| m));
    }
    match pci_fallback {
        Some((name, hbm)) => (name.to_owned(), hbm),
        None => ("Google TPU".into(), 16_384),
    }
}

fn probe_tpus(allow_gpus: Option<&BTreeSet<u32>>, tpu_hint: Option<&str>) -> Vec<GpuSample> {
    // 1. Scan /sys/bus/pci/devices for Google PCI vendor 0x1ae0 (TPU v2/v4/v5e/v5p/v6e).
    let mut pci_count = 0u32;
    let mut pci_info: Option<(&'static str, u64)> = None;
    if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(vendor) = fs::read_to_string(p.join("vendor")) else {
                continue;
            };
            if vendor.trim().eq_ignore_ascii_case("0x1ae0") {
                pci_count = pci_count.saturating_add(1);
                if pci_info.is_none() {
                    if let Ok(dev) = fs::read_to_string(p.join("device")) {
                        pci_info = Some(tpu_pci_device_info(&dev));
                    }
                }
            }
        }
    }
    // 2. Check /dev/accel* and /dev/vfio/<group> passthrough character devices.
    let mut dev_count = 0u32;
    if let Ok(entries) = fs::read_dir("/dev") {
        for entry in entries.flatten() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("accel"))
            {
                dev_count = dev_count.saturating_add(1);
            }
        }
    }
    if dev_count == 0 {
        if let Ok(entries) = fs::read_dir("/dev/vfio") {
            for entry in entries.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n != "vfio" && n.bytes().all(|b| b.is_ascii_digit()))
                {
                    dev_count = dev_count.saturating_add(1);
                }
            }
        }
    }
    // 3. Check standard Colab / Cloud TPU runtime environment variables.
    let env_type = std::env::var("TPU_ACCELERATOR_TYPE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let env_tpu_present = env_type.is_some()
        || std::env::var("COLAB_TPU_ADDR").is_ok_and(|s| !s.trim().is_empty())
        || std::env::var("TPU_NAME").is_ok_and(|s| !s.trim().is_empty())
        || std::env::var("XRT_TPU_CONFIG").is_ok_and(|s| !s.trim().is_empty())
        || std::env::var("PJRT_DEVICE")
            .ok()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("TPU"));
    let explicit_hint = tpu_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(env_type.as_deref());

    if pci_count == 0 && dev_count == 0 && !env_tpu_present && explicit_hint.is_none() {
        return Vec::new();
    }

    let (name, hbm_mb) = normalize_tpu_model(explicit_hint, pci_info);
    let chip_count = pci_count.max(dev_count).max(1);
    let mut samples = Vec::with_capacity(chip_count as usize);
    for idx in 0..chip_count {
        if let Some(allowed) = allow_gpus {
            if !allowed.contains(&idx) {
                continue;
            }
        }
        samples.push(GpuSample {
            index: idx,
            uuid: format!("TPU-{idx}"),
            name: name.clone(),
            memory_total_mb: hbm_mb,
            memory_used_mb: 0,
            memory_free_mb: hbm_mb,
            utilization_pct: None,
        });
    }
    samples
}

pub fn probe_gpus(allow_gpus: Option<&BTreeSet<u32>>) -> Vec<GpuSample> {
    probe_accelerators(allow_gpus, None)
}

pub fn probe_accelerators(
    allow_gpus: Option<&BTreeSet<u32>>,
    tpu_hint: Option<&str>,
) -> Vec<GpuSample> {
    if let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            let mut gpus = parse_nvidia_smi_csv(&text);
            if let Some(allowed) = allow_gpus {
                gpus.retain(|g| allowed.contains(&g.index));
            }
            if !gpus.is_empty() {
                return gpus;
            }
        }
    }
    probe_tpus(allow_gpus, tpu_hint)
}

fn probe_hostname() -> String {
    let mut buf = [0u8; 256];
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len() - 1) };
    if rc == 0 {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let s = String::from_utf8_lossy(&buf[..len]).trim().to_owned();
        if !s.is_empty() {
            return s;
        }
    }
    std::env::var("HOSTNAME").unwrap_or_else(|_| "agent-host".into())
}

fn probe_meminfo_mb() -> (u64, u64) {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return (16_384, 16_384);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
    }
    let total_mb = (total_kb / 1024).max(1024);
    let avail_mb = if avail_kb > 0 {
        avail_kb / 1024
    } else {
        total_mb
    };
    (total_mb, avail_mb)
}

#[allow(clippy::unnecessary_cast)]
fn probe_disk_bytes(path: &Path) -> (u64, u64) {
    let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) else {
        return (0, 0);
    };
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut stat) };
    if rc != 0 {
        return (0, 0);
    }
    let frsize = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    let total = (stat.f_blocks as u64).saturating_mul(frsize);
    let avail = (stat.f_bavail as u64).saturating_mul(frsize);
    (total, avail)
}

fn which_python() -> PathBuf {
    for candidate in ["python3", "python"] {
        if let Ok(out) = Command::new("which")
            .arg(candidate)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                if !s.is_empty() {
                    return PathBuf::from(s);
                }
            }
        }
    }
    PathBuf::from("/usr/bin/python3")
}

fn probe_runtime(name: &str, python: &Path, default: bool) -> AgentRuntimeSpec {
    let probe_script = r#"import json, sys
out = {"py": ".".join(map(str, sys.version_info[:3])), "torch": None, "cuda": None}
try:
    import torch
    out["torch"] = getattr(torch, "__version__", None)
    out["cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
except Exception:
    pass
print(json.dumps(out))"#;
    let mut py_ver = None;
    let mut torch_ver = None;
    let mut cuda_ver = None;
    if let Ok(output) = Command::new(python)
        .args(["-c", probe_script])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        if output.status.success() {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
                py_ver = val["py"].as_str().map(str::to_owned);
                torch_ver = val["torch"].as_str().map(str::to_owned);
                cuda_ver = val["cuda"].as_str().map(str::to_owned);
            }
        }
    }
    AgentRuntimeSpec {
        name: name.to_owned(),
        python: python.to_string_lossy().into_owned(),
        python_version: py_ver,
        torch_version: torch_ver,
        cuda_version: cuda_ver,
        default,
    }
}

/// Derive `PATH`, `VIRTUAL_ENV`, and `CONDA_PREFIX` overlays for a named host Python runtime.
pub fn runtime_env_overlay(python: &Path, ambient_path: &str) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let Some(bin_dir) = python.parent() else {
        return env;
    };
    let bin_str = bin_dir.to_string_lossy();
    if !bin_str.is_empty() {
        let rest: Vec<&str> = ambient_path
            .split(':')
            .filter(|p| !p.is_empty() && *p != bin_str.as_ref())
            .collect();
        let new_path = if rest.is_empty() {
            bin_str.into_owned()
        } else {
            format!("{bin_str}:{}", rest.join(":"))
        };
        env.insert("PATH".into(), new_path);
    }
    if let Some(prefix) = bin_dir.parent() {
        if prefix.join("pyvenv.cfg").exists() {
            env.insert("VIRTUAL_ENV".into(), prefix.to_string_lossy().into_owned());
        } else if prefix.join("conda-meta").is_dir() {
            env.insert("CONDA_PREFIX".into(), prefix.to_string_lossy().into_owned());
            if let Some(name) = prefix.file_name().and_then(|s| s.to_str()) {
                env.insert("CONDA_DEFAULT_ENV".into(), name.to_owned());
            }
        }
    }
    env
}

fn prepare_work_root(raw: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(raw)
        .map_err(|e| format!("failed to create work_root {}: {e}", raw.display()))?;
    fs::set_permissions(raw, fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("failed to chmod 0700 {}: {e}", raw.display()))?;
    let canonical = fs::canonicalize(raw)
        .map_err(|e| format!("failed to canonicalize {}: {e}", raw.display()))?;
    let runs = canonical.join("runs");
    fs::create_dir_all(&runs)
        .map_err(|e| format!("failed to create runs dir {}: {e}", runs.display()))?;
    fs::set_permissions(&runs, fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("failed to chmod 0700 {}: {e}", runs.display()))?;
    Ok(canonical)
}

fn signal_process_group(pid: u32, sig: libc::c_int) {
    if pid > 0 {
        unsafe {
            let _ = libc::kill(-(pid as libc::pid_t), sig);
        }
    }
}

fn pid_is_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        }
    }
    total
}

/// Prune completed attempt directories when age (`--gc-older-than`), total `runs/` footprint
/// (`--max-work-gb`), or free disk (`--min-free-disk-gb`) thresholds are exceeded, always
/// preserving active attempts, `.code-cache/`, `.exec/`, and `datasets/`.
pub fn gc_completed_runs(
    work_root: &Path,
    policy: &GcPolicy,
    active_rel_paths: &BTreeSet<PathBuf>,
) {
    if !policy.is_enabled() {
        return;
    }
    let runs_dir = work_root.join("runs");
    let Ok(projects) = fs::read_dir(&runs_dir) else {
        return;
    };
    let now = SystemTime::now();
    let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
    for proj_entry in projects.flatten() {
        let proj_name = proj_entry.file_name();
        if proj_name.to_string_lossy().starts_with('.') {
            continue;
        }
        let Ok(runs) = fs::read_dir(proj_entry.path()) else {
            continue;
        };
        for run_entry in runs.flatten() {
            let Ok(items) = fs::read_dir(run_entry.path()) else {
                continue;
            };
            for item in items.flatten() {
                let path = item.path();
                if !path.is_dir() {
                    continue;
                }
                let fname = item.file_name();
                if !fname.to_string_lossy().starts_with("attempt-") {
                    continue;
                }
                if let Ok(rel) = path.strip_prefix(&runs_dir) {
                    if active_rel_paths.contains(rel) {
                        continue;
                    }
                }
                let mtime = item
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                if policy.grace_secs > 0
                    && now
                        .duration_since(mtime)
                        .is_ok_and(|age| age < Duration::from_secs(policy.grace_secs))
                {
                    continue;
                }
                candidates.push((mtime, path));
            }
        }
    }
    candidates.sort_by_key(|(t, _)| *t);

    let remove_attempt = |path: &Path, reason: &str| {
        if fs::remove_dir_all(path).is_ok() {
            eprintln!(
                "ml-exp-agent: GC pruned attempt {} ({reason})",
                path.display()
            );
            if let Some(run_dir) = path.parent() {
                if fs::read_dir(run_dir).is_ok_and(|mut d| d.next().is_none()) {
                    let _ = fs::remove_dir(run_dir);
                    if let Some(proj_dir) = run_dir.parent() {
                        if proj_dir != runs_dir
                            && fs::read_dir(proj_dir).is_ok_and(|mut d| d.next().is_none())
                        {
                            let _ = fs::remove_dir(proj_dir);
                        }
                    }
                }
            }
        }
    };

    // Pass 1: age-based GC (`--gc-older-than`).
    let mut remaining = Vec::with_capacity(candidates.len());
    if let Some(max_age) = policy.max_age_secs {
        let cutoff = Duration::from_secs(max_age);
        for (mtime, path) in candidates {
            if now.duration_since(mtime).is_ok_and(|age| age >= cutoff) {
                remove_attempt(&path, "older-than");
            } else {
                remaining.push((mtime, path));
            }
        }
    } else {
        remaining = candidates;
    }

    // Pass 2: total `runs/` byte cap (`--max-work-gb`).
    if let Some(max_bytes) = policy.max_work_bytes {
        let mut sized: Vec<(SystemTime, PathBuf, u64)> = remaining
            .into_iter()
            .map(|(t, p)| {
                let sz = dir_size_bytes(&p);
                (t, p, sz)
            })
            .collect();
        let mut total_bytes: u64 = sized.iter().map(|(_, _, sz)| *sz).sum();
        let mut kept = Vec::with_capacity(sized.len());
        for (t, p, sz) in sized.drain(..) {
            if total_bytes > max_bytes {
                remove_attempt(&p, "max-work-gb");
                total_bytes = total_bytes.saturating_sub(sz);
            } else {
                kept.push((t, p));
            }
        }
        remaining = kept;
    }

    // Pass 3: minimum free filesystem space (`--min-free-disk-gb`).
    if policy.min_free_bytes > 0 {
        let (_, avail) = probe_disk_bytes(work_root);
        if avail < policy.min_free_bytes {
            for (_, path) in remaining {
                remove_attempt(&path, "min-free-disk-gb");
                let (_, now_avail) = probe_disk_bytes(work_root);
                if now_avail >= policy.min_free_bytes {
                    break;
                }
            }
        }
    }
}

fn post_state_with_retries(
    client: &reqwest::blocking::Client,
    server: &str,
    token: &str,
    job_id: &str,
    report: &JobStateReport,
) {
    let url = format!("{server}/api/agent/v1/jobs/{job_id}/state");
    for attempt in 0..4 {
        match post_json::<_, serde_json::Value>(client, &url, token, report) {
            Ok(_) => return,
            Err(ApiError::Conflict(msg)) => {
                eprintln!("ml-exp-agent: job {job_id} state rejected ({msg})");
                return;
            }
            Err(err) => {
                eprintln!(
                    "ml-exp-agent: state report for {job_id} ({:?}) attempt {} failed: {err}",
                    report.state,
                    attempt + 1
                );
                thread::sleep(Duration::from_secs(1 << attempt.min(3)));
            }
        }
    }
}

pub fn run(config: AgentConfig) -> Result<(), String> {
    let server = validate_server_url(&config.server_url, config.allow_insecure_http)?;
    if config.use_proxy {
        // SAFETY: called once during single-threaded agent startup before spawning threads.
        unsafe {
            std::env::set_var("ML_EXP_USE_PROXY", "1");
        }
    }
    let work_root = prepare_work_root(&config.work_root)?;
    let hostname = probe_hostname();
    let cpu_count = thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(2);
    let worker_sha256 =
        crate::cloud_bootstrap::running().unwrap_or_else(|_| format!("sha256:{}", "0".repeat(64)));
    let self_exe = std::env::current_exe()
        .map_err(|e| format!("failed to locate current worker binary: {e}"))?;
    let saved_argv: Vec<OsString> = std::env::args_os().collect();
    let gc_policy = GcPolicy {
        min_free_bytes: if config.ephemeral
            || config.max_work_gb.is_some()
            || config.gc_older_than_secs.is_some()
        {
            config.min_free_disk_gb.saturating_mul(1024 * 1024 * 1024)
        } else {
            0
        },
        max_work_bytes: config
            .max_work_gb
            .map(|g| g.saturating_mul(1024 * 1024 * 1024)),
        max_age_secs: config.gc_older_than_secs,
        grace_secs: if config.ephemeral { 0 } else { 120 },
    };
    if gc_policy.is_enabled() {
        gc_completed_runs(&work_root, &gc_policy, &BTreeSet::new());
    }

    // Probe accelerators (NVIDIA GPUs or Google Cloud/Colab TPUs) & enforce local guard.
    let initial_gpus = probe_accelerators(config.allow_gpus.as_ref(), config.tpu_model.as_deref());
    let is_tpu_host = initial_gpus
        .first()
        .is_some_and(|g| agent::is_tpu_model(&g.name));
    let tpu_chip_count = if is_tpu_host { initial_gpus.len() } else { 0 };
    let mut labels = config.labels.clone();
    if is_tpu_host {
        labels
            .entry("accelerator".into())
            .or_insert_with(|| "tpu".into());
    }
    if let Some(req_model) = &config.require_gpu_model {
        if initial_gpus.is_empty()
            || !initial_gpus
                .iter()
                .any(|g| agent::gpu_matches_requirement(&g.name, req_model))
        {
            let found: Vec<String> = initial_gpus.iter().map(|g| g.name.clone()).collect();
            return Err(format!(
                "GPU model guard failed: required '{req_model}', found {:?}",
                found
            ));
        }
    }

    // Build runtime table (always includes default "host").
    let mut runtime_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    for (name, py) in &config.runtimes {
        runtime_map.insert(name.clone(), py.clone());
    }
    runtime_map
        .entry("host".into())
        .or_insert_with(which_python);
    let runtime_specs: Vec<AgentRuntimeSpec> = runtime_map
        .iter()
        .map(|(name, py)| probe_runtime(name, py, name == "host"))
        .collect();
    let supported_runtime_names: Vec<String> =
        runtime_specs.iter().map(|r| r.name.clone()).collect();

    let max_concurrent = config
        .max_concurrent_jobs
        .unwrap_or_else(|| (initial_gpus.len() as u32).max(1));

    let started_at = Instant::now();
    let started_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let session_deadline_unix = config
        .max_session_hours
        .filter(|h| *h > 0.0 && h.is_finite())
        .map(|h| started_unix + (h * 3600.0) as i64);

    let api_client = build_http_client(Duration::from_secs(20), config.use_proxy)?;
    let claim_client = build_http_client(
        Duration::from_secs(config.claim_wait_secs.clamp(5, 25) + 15),
        config.use_proxy,
    )?;

    let stop_flag = Arc::new(AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        let _ = signal_hook::flag::register(sig, Arc::clone(&stop_flag));
    }
    let reexec_flag = Arc::new(AtomicBool::new(false));
    let _ = signal_hook::flag::register(signal_hook::consts::SIGUSR2, Arc::clone(&reexec_flag));

    let register_once = |client: &reqwest::blocking::Client,
                         active_leases: Vec<ActiveLeaseReport>|
     -> Result<RegisterResponse, ApiError> {
        let gpus_now = probe_accelerators(config.allow_gpus.as_ref(), config.tpu_model.as_deref());
        let (mem_total_mb, _) = probe_meminfo_mb();
        let (disk_total_bytes, disk_avail_bytes) = probe_disk_bytes(&work_root);
        let req = RegisterRequest {
            executor_id: config.executor.clone(),
            hostname: hostname.clone(),
            agent_version: env!("CARGO_PKG_VERSION").into(),
            worker_sha256: worker_sha256.clone(),
            work_root: work_root.to_string_lossy().into_owned(),
            ephemeral: config.ephemeral,
            max_concurrent_jobs: max_concurrent,
            gpus: gpus_now
                .into_iter()
                .map(|g| GpuInventory {
                    index: g.index,
                    uuid: g.uuid,
                    name: g.name,
                    memory_total_mb: g.memory_total_mb,
                    memory_free_mb: g.memory_free_mb,
                })
                .collect(),
            cpu_count,
            memory_total_mb: mem_total_mb,
            disk_total_bytes,
            disk_avail_bytes,
            runtimes: runtime_specs.clone(),
            shared_datasets: config.shared_datasets.clone(),
            session_deadline_unix,
            labels: labels.clone(),
            active_leases,
        };
        let url = format!("{server}/api/agent/v1/register");
        post_json::<_, RegisterResponse>(client, &url, &config.token, &req)?
            .ok_or_else(|| ApiError::Transport("empty register response".into()))
    };

    let reg = register_once(&api_client, Vec::new())
        .map_err(|e| format!("agent registration failed: {e}"))?;
    eprintln!(
        "ml-exp-agent: ONLINE executor={} session={} gpus={} slots={} work_root={} ephemeral={}",
        reg.executor_id,
        reg.session_id,
        initial_gpus.len(),
        max_concurrent,
        reg.work_root,
        config.ephemeral
    );

    let shared = Arc::new(Mutex::new(SharedState {
        session_id: reg.session_id,
        executor_id: reg.executor_id,
        heartbeat_interval_secs: reg.heartbeat_interval_secs.clamp(5, 60),
        running: BTreeMap::new(),
        local_draining: false,
        server_draining: reg.draining,
        reexec_on_drain: false,
        upgrade_downloaded: false,
        need_reregister: false,
        fatal_disconnect: false,
        last_activity: Instant::now(),
        completed_jobs: 0,
    }));

    // ---- Heartbeat + Deadline Drain + Cancel Enforcement Thread ----
    let hb_stop = Arc::clone(&stop_flag);
    let hb_reexec = Arc::clone(&reexec_flag);
    let hb_shared = Arc::clone(&shared);
    let hb_client = api_client.clone();
    let hb_server = server.clone();
    let hb_token = config.token.clone();
    let hb_work_root = work_root.clone();
    let hb_self_exe = self_exe.clone();
    let hb_use_proxy = config.use_proxy;
    let hb_allow_insecure = config.allow_insecure_http;
    let hb_allow_gpus = config.allow_gpus.clone();
    let hb_tpu_model = config.tpu_model.clone();
    let hb_vram_thresh = config
        .external_vram_threshold_mb
        .max(EXTERNAL_VRAM_DEFAULT_MB / 4);
    let hb_min_free_vram_mb = config.min_free_vram_mb;
    let hb_gc_policy = gc_policy;
    let mut last_periodic_gc = Instant::now();
    let hb_thread = thread::spawn(move || {
        while !hb_stop.load(Ordering::Relaxed) {
            let interval = hb_shared
                .lock()
                .map(|s| s.heartbeat_interval_secs)
                .unwrap_or(15);
            // Sleep in 500ms slices so SIGTERM wakes quickly.
            let end = Instant::now() + Duration::from_secs(interval);
            while Instant::now() < end && !hb_stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(500));
            }
            if hb_stop.load(Ordering::Relaxed) {
                break;
            }
            if hb_reexec.swap(false, Ordering::Relaxed) {
                if let Ok(mut st) = hb_shared.lock() {
                    if !st.reexec_on_drain {
                        eprintln!(
                            "ml-exp-agent: received SIGUSR2 graceful upgrade signal; draining active jobs before in-place exec()"
                        );
                    }
                    st.local_draining = true;
                    st.reexec_on_drain = true;
                }
            }
            if hb_gc_policy.is_enabled() && last_periodic_gc.elapsed() >= Duration::from_secs(600) {
                let active_paths: BTreeSet<PathBuf> = hb_shared
                    .lock()
                    .map(|st| {
                        st.running
                            .values()
                            .map(|r| {
                                PathBuf::from(&r.project)
                                    .join(&r.run_id)
                                    .join(&r.attempt_id)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                gc_completed_runs(&hb_work_root, &hb_gc_policy, &active_paths);
                last_periodic_gc = Instant::now();
            }
            let now_unix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
            let secs_until_deadline =
                session_deadline_unix.map(|d| d.saturating_sub(now_unix).max(0) as u64);

            let gpu_samples = probe_accelerators(hb_allow_gpus.as_ref(), hb_tpu_model.as_deref());
            let (_, disk_avail_bytes) = probe_disk_bytes(&hb_work_root);

            let (session_id, req, to_kill_sigkill) = {
                let Ok(mut st) = hb_shared.lock() else {
                    continue;
                };
                if st.need_reregister || st.fatal_disconnect {
                    continue;
                }
                // Proactive Colab deadline drain check:
                if let Some(rem) = secs_until_deadline {
                    let max_grace = st
                        .running
                        .values()
                        .map(|r| r.drain_grace_secs)
                        .max()
                        .unwrap_or(180);
                    if rem <= max_grace + 60 {
                        if !st.local_draining {
                            eprintln!(
                                "ml-exp-agent: session deadline in {rem}s; initiating graceful drain"
                            );
                            st.local_draining = true;
                        }
                        for job in st.running.values_mut() {
                            if !job.drain_requested {
                                job.drain_requested = true;
                                job.drain_sent_at = Some(Instant::now());
                                eprintln!(
                                    "ml-exp-agent: sending SIGUSR1 drain to job {} (pid={})",
                                    job.job_id, job.pid
                                );
                                signal_process_group(job.pid, libc::SIGUSR1);
                            } else if job.drain_sent_at.is_some_and(|t| {
                                t.elapsed() > Duration::from_secs(job.drain_grace_secs)
                            }) && job.cancel_sent_at.is_none()
                            {
                                job.cancel_sent_at = Some(Instant::now());
                                eprintln!(
                                    "ml-exp-agent: drain grace elapsed for {}; sending SIGTERM",
                                    job.job_id
                                );
                                signal_process_group(job.pid, libc::SIGTERM);
                            }
                        }
                    }
                }

                // Escalate stubborn cancelled children to SIGKILL after 15s grace.
                let mut sigkill_pids = Vec::new();
                for job in st.running.values() {
                    if job
                        .cancel_sent_at
                        .is_some_and(|t| t.elapsed() > Duration::from_secs(15))
                        && pid_is_alive(job.pid)
                    {
                        sigkill_pids.push(job.pid);
                    }
                }

                let mut leased_gpu_to_job: BTreeMap<u32, String> = BTreeMap::new();
                let mut active_leases = Vec::new();
                for job in st.running.values() {
                    for &g in &job.assigned_gpus {
                        leased_gpu_to_job.insert(g, job.job_id.clone());
                    }
                    active_leases.push(ActiveLeaseReport {
                        job_id: job.job_id.clone(),
                        lease_id: job.lease_id.clone(),
                        state: job.state,
                        pid_alive: pid_is_alive(job.pid),
                    });
                }

                let gpu_hbs: Vec<GpuHeartbeat> = gpu_samples
                    .iter()
                    .map(|g| {
                        let leased = leased_gpu_to_job.get(&g.index).cloned();
                        let external_busy = leased.is_none()
                            && gpu_is_externally_busy(g, hb_vram_thresh, hb_min_free_vram_mb);
                        GpuHeartbeat {
                            index: g.index,
                            memory_used_mb: g.memory_used_mb,
                            memory_free_mb: g.memory_free_mb,
                            utilization_pct: g.utilization_pct,
                            external_busy,
                            leased_by_job_id: leased,
                        }
                    })
                    .collect();

                let sid = st.session_id.clone();
                let req = HeartbeatRequest {
                    session_id: sid.clone(),
                    draining: st.local_draining,
                    uptime_secs: started_at.elapsed().as_secs(),
                    seconds_until_deadline: secs_until_deadline,
                    gpus: gpu_hbs,
                    disk_avail_bytes,
                    active_leases,
                };
                (sid, req, sigkill_pids)
            };

            for pid in to_kill_sigkill {
                signal_process_group(pid, libc::SIGKILL);
            }

            let url = format!("{hb_server}/api/agent/v1/heartbeat");
            match post_json::<_, HeartbeatResponse>(&hb_client, &url, &hb_token, &req) {
                Ok(Some(resp)) => {
                    if let Ok(mut st) = hb_shared.lock() {
                        if st.session_id != session_id {
                            continue;
                        }
                        st.server_draining = resp.executor_draining;
                        let need_upgrade_dl = resp.upgrade_requested && !st.upgrade_downloaded;
                        if resp.upgrade_requested {
                            st.local_draining = true;
                        }
                        if resp.disconnect {
                            eprintln!(
                                "ml-exp-agent: server requested disconnect; will re-register if token active"
                            );
                            st.need_reregister = true;
                        }
                        for jid in resp.cancel_job_ids {
                            if let Some(job) = st.running.get_mut(&jid) {
                                if !job.cancel_requested {
                                    job.cancel_requested = true;
                                    job.cancel_sent_at = Some(Instant::now());
                                    eprintln!(
                                        "ml-exp-agent: cancelling job {} (pid={})",
                                        jid, job.pid
                                    );
                                    signal_process_group(job.pid, libc::SIGTERM);
                                }
                            }
                        }
                        for jid in resp.drain_job_ids {
                            if let Some(job) = st.running.get_mut(&jid) {
                                if !job.drain_requested {
                                    job.drain_requested = true;
                                    job.drain_sent_at = Some(Instant::now());
                                    eprintln!(
                                        "ml-exp-agent: draining job {} (pid={}) via SIGUSR1",
                                        jid, job.pid
                                    );
                                    signal_process_group(job.pid, libc::SIGUSR1);
                                }
                            }
                        }
                        drop(st);
                        if need_upgrade_dl {
                            eprintln!(
                                "ml-exp-agent: remote upgrade requested (target={:?}); downloading & verifying new worker binary...",
                                resp.target_worker_sha256
                            );
                            match update_worker_binary(
                                &hb_server,
                                &hb_token,
                                &hb_self_exe,
                                hb_use_proxy,
                                hb_allow_insecure,
                                false,
                            ) {
                                Ok(WorkerUpdateOutcome::Updated {
                                    new_sha256, bytes, ..
                                }) => {
                                    eprintln!(
                                        "ml-exp-agent: staged upgraded worker binary ({bytes} bytes, {new_sha256}); will exec() once active jobs finish"
                                    );
                                    if let Ok(mut st2) = hb_shared.lock() {
                                        st2.upgrade_downloaded = true;
                                        st2.local_draining = true;
                                        st2.reexec_on_drain = true;
                                    }
                                }
                                Ok(WorkerUpdateOutcome::AlreadyUpToDate { sha256 }) => {
                                    eprintln!(
                                        "ml-exp-agent: binary on disk already matches {sha256}; will exec() once active jobs finish"
                                    );
                                    if let Ok(mut st2) = hb_shared.lock() {
                                        st2.upgrade_downloaded = true;
                                        st2.local_draining = true;
                                        st2.reexec_on_drain = true;
                                    }
                                }
                                Err(err) => {
                                    eprintln!("ml-exp-agent: remote binary upgrade failed: {err}");
                                }
                            }
                        }
                    }
                }
                Err(ApiError::Unauthorized(msg)) => {
                    eprintln!("ml-exp-agent: token revoked or invalid ({msg}); shutting down");
                    if let Ok(mut st) = hb_shared.lock() {
                        st.fatal_disconnect = true;
                    }
                    hb_stop.store(true, Ordering::Relaxed);
                    break;
                }
                Err(ApiError::NotFound(_)) | Err(ApiError::Conflict(_)) => {
                    if let Ok(mut st) = hb_shared.lock() {
                        st.need_reregister = true;
                    }
                }
                Err(err) => {
                    eprintln!("ml-exp-agent: heartbeat warning: {err}");
                }
                Ok(None) => {}
            }
        }
    });

    // ---- Main Claim & Supervision Loop ----
    let mut backoff_secs = 2u64;
    let ambient_path = std::env::var("PATH").unwrap_or_default();
    let mut do_reexec = false;
    while !stop_flag.load(Ordering::Relaxed) {
        if reexec_flag.swap(false, Ordering::Relaxed) {
            if let Ok(mut st) = shared.lock() {
                if !st.reexec_on_drain {
                    eprintln!(
                        "ml-exp-agent: received SIGUSR2 graceful upgrade signal; draining active jobs before in-place exec()"
                    );
                }
                st.local_draining = true;
                st.reexec_on_drain = true;
            }
        }
        let (need_rereg, fatal, draining, running_count, completed, last_activity, session_id) = {
            let Ok(st) = shared.lock() else {
                break;
            };
            (
                st.need_reregister,
                st.fatal_disconnect,
                st.local_draining || st.server_draining,
                st.running.len(),
                st.completed_jobs,
                st.last_activity,
                st.session_id.clone(),
            )
        };

        if fatal {
            break;
        }
        if config.once && completed > 0 && running_count == 0 {
            eprintln!("ml-exp-agent: --once job finished; exiting cleanly");
            break;
        }
        if need_rereg {
            let active_leases: Vec<ActiveLeaseReport> = shared
                .lock()
                .map(|st| {
                    st.running
                        .values()
                        .map(|job| ActiveLeaseReport {
                            job_id: job.job_id.clone(),
                            lease_id: job.lease_id.clone(),
                            state: job.state,
                            pid_alive: pid_is_alive(job.pid),
                        })
                        .collect()
                })
                .unwrap_or_default();
            match register_once(&api_client, active_leases) {
                Ok(new_reg) => {
                    eprintln!(
                        "ml-exp-agent: re-registered executor={} session={}",
                        new_reg.executor_id, new_reg.session_id
                    );
                    if let Ok(mut st) = shared.lock() {
                        st.session_id = new_reg.session_id;
                        st.executor_id = new_reg.executor_id;
                        st.heartbeat_interval_secs = new_reg.heartbeat_interval_secs.clamp(5, 60);
                        st.server_draining = new_reg.draining;
                        st.need_reregister = false;
                    }
                    backoff_secs = 2;
                    continue;
                }
                Err(ApiError::Unauthorized(msg)) => {
                    eprintln!("ml-exp-agent: token rejected during re-register ({msg}); exiting");
                    break;
                }
                Err(err) => {
                    eprintln!(
                        "ml-exp-agent: re-register failed ({err}); retrying in {backoff_secs}s"
                    );
                    thread::sleep(Duration::from_secs(backoff_secs));
                    backoff_secs = (backoff_secs * 2).min(30);
                    continue;
                }
            }
        }

        if draining {
            if running_count == 0 {
                if let Ok(st) = shared.lock() {
                    if st.reexec_on_drain {
                        do_reexec = true;
                        break;
                    }
                    if st.local_draining {
                        eprintln!("ml-exp-agent: local drain complete; exiting cleanly");
                        break;
                    }
                }
            }
            thread::sleep(Duration::from_secs(2));
            continue;
        }

        // Idle shutdown check (saves Colab Compute Units!).
        if let Some(idle_mins) = config.idle_shutdown_minutes {
            if running_count == 0
                && last_activity.elapsed() >= Duration::from_secs(idle_mins.saturating_mul(60))
            {
                eprintln!(
                    "ml-exp-agent: idle for {idle_mins} minute(s) with no running jobs; shutting down cleanly"
                );
                let _ = post_json::<_, HeartbeatResponse>(
                    &api_client,
                    &format!("{server}/api/agent/v1/heartbeat"),
                    &config.token,
                    &HeartbeatRequest {
                        session_id: session_id.clone(),
                        draining: true,
                        uptime_secs: started_at.elapsed().as_secs(),
                        seconds_until_deadline: None,
                        gpus: Vec::new(),
                        disk_avail_bytes: probe_disk_bytes(&work_root).1,
                        active_leases: Vec::new(),
                    },
                );
                break;
            }
        }

        let at_job_capacity = running_count >= max_concurrent as usize;

        // Compute currently free GPUs / TPUs / CPUs / RAM.
        let gpu_samples =
            probe_accelerators(config.allow_gpus.as_ref(), config.tpu_model.as_deref());
        let (leased_gpus, leased_cpus, leased_mem_mb) = {
            let Ok(st) = shared.lock() else {
                break;
            };
            let mut lg = BTreeSet::new();
            let mut lc = 0u32;
            let mut lm = 0u64;
            for r in st.running.values() {
                for &idx in &r.assigned_gpus {
                    lg.insert(idx);
                }
                lc = lc.saturating_add(r.cpus);
                lm = lm.saturating_add(u64::from(r.memory_gb).saturating_mul(1024));
            }
            (lg, lc, lm)
        };
        let free_gpu_indices: Vec<u32> = if at_job_capacity {
            Vec::new()
        } else {
            gpu_samples
                .iter()
                .filter(|g| {
                    !leased_gpus.contains(&g.index)
                        && !gpu_is_externally_busy(
                            g,
                            config.external_vram_threshold_mb,
                            config.min_free_vram_mb,
                        )
                })
                .map(|g| g.index)
                .collect()
        };
        let (mem_total_mb, _) = probe_meminfo_mb();
        let free_cpus = if at_job_capacity {
            0
        } else {
            cpu_count.saturating_sub(leased_cpus)
        };
        let free_memory_mb = if at_job_capacity {
            0
        } else {
            mem_total_mb.saturating_sub(leased_mem_mb)
        };
        let (_, disk_avail_bytes) = probe_disk_bytes(&work_root);

        let mut wait_seconds = config.claim_wait_secs.clamp(1, 25);
        if at_job_capacity {
            wait_seconds = wait_seconds.min(5);
        }
        if let Some(idle_mins) = config.idle_shutdown_minutes {
            if running_count == 0 {
                let budget = Duration::from_secs(idle_mins.saturating_mul(60))
                    .saturating_sub(last_activity.elapsed());
                wait_seconds = wait_seconds.min(budget.as_secs().max(1));
            }
        }

        let claim_req = ClaimRequest {
            session_id: session_id.clone(),
            free_gpu_indices,
            free_cpus,
            free_memory_mb,
            disk_avail_bytes,
            supported_runtimes: supported_runtime_names.clone(),
            wait_seconds,
            supports_exec: true,
        };
        let claim_url = format!("{server}/api/agent/v1/claim");
        match post_json::<_, ClaimResponse>(&claim_client, &claim_url, &config.token, &claim_req) {
            Ok(Some(ClaimResponse { exec: Some(ex), .. })) => {
                backoff_secs = 2;
                if let Ok(mut st) = shared.lock() {
                    st.last_activity = Instant::now();
                }
                spawn_claimed_exec(
                    ex,
                    &session_id,
                    &runtime_map,
                    &ambient_path,
                    &server,
                    &config.token,
                    &work_root,
                    &api_client,
                );
            }
            Ok(Some(ClaimResponse { job: Some(job), .. })) => {
                backoff_secs = 2;
                spawn_claimed_job(
                    job,
                    &self_exe,
                    &runtime_map,
                    &ambient_path,
                    &server,
                    &config.token,
                    &work_root,
                    config.ephemeral,
                    gc_policy,
                    config.allow_gpus.as_ref(),
                    config.tpu_model.as_deref(),
                    config.external_vram_threshold_mb,
                    config.min_free_vram_mb,
                    config.use_proxy,
                    is_tpu_host,
                    tpu_chip_count,
                    &api_client,
                    &shared,
                );
            }
            Ok(_) => {
                backoff_secs = 2;
            }
            Err(ApiError::Unauthorized(msg)) => {
                eprintln!("ml-exp-agent: token rejected during claim ({msg}); exiting");
                break;
            }
            Err(ApiError::NotFound(_)) | Err(ApiError::Conflict(_)) => {
                eprintln!("ml-exp-agent: session expired on server; re-registering");
                if let Ok(mut st) = shared.lock() {
                    st.need_reregister = true;
                }
                thread::sleep(Duration::from_secs(1));
            }
            Err(err) => {
                eprintln!("ml-exp-agent: claim failed ({err}); backing off {backoff_secs}s");
                thread::sleep(Duration::from_secs(backoff_secs));
                backoff_secs = (backoff_secs * 2).min(20);
            }
        }
    }

    // Graceful shutdown: signal any remaining active children and wait briefly.
    stop_flag.store(true, Ordering::Relaxed);
    let remaining_pids: Vec<u32> = shared
        .lock()
        .map(|st| st.running.values().map(|r| r.pid).collect())
        .unwrap_or_default();
    for pid in remaining_pids {
        signal_process_group(pid, libc::SIGTERM);
    }
    let shutdown_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < shutdown_deadline {
        let empty = shared
            .lock()
            .map(|st| st.running.is_empty())
            .unwrap_or(true);
        if empty {
            break;
        }
        thread::sleep(Duration::from_millis(250));
    }
    let _ = hb_thread.join();
    if do_reexec {
        eprintln!(
            "ml-exp-agent: drain complete; exec() in-place into upgraded binary {}",
            self_exe.display()
        );
        let mut cmd = Command::new(&self_exe);
        if saved_argv.len() > 1 {
            cmd.args(&saved_argv[1..]);
        }
        let err = cmd.exec();
        return Err(format!(
            "in-place exec() of {} failed: {err}",
            self_exe.display()
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn spawn_claimed_job(
    job: ClaimedJob,
    self_exe: &Path,
    runtime_map: &BTreeMap<String, PathBuf>,
    ambient_path: &str,
    server: &str,
    token: &str,
    work_root: &Path,
    ephemeral: bool,
    gc_policy: GcPolicy,
    allow_gpus: Option<&BTreeSet<u32>>,
    tpu_model: Option<&str>,
    external_vram_threshold_mb: u64,
    min_free_vram_mb: Option<u64>,
    use_proxy: bool,
    is_tpu_host: bool,
    tpu_chip_count: usize,
    api_client: &reqwest::blocking::Client,
    shared: &Arc<Mutex<SharedState>>,
) {
    let (session_id, currently_leased) = match shared.lock() {
        Ok(st) => {
            let mut lg = BTreeSet::new();
            for r in st.running.values() {
                for &idx in &r.assigned_gpus {
                    lg.insert(idx);
                }
            }
            (st.session_id.clone(), lg)
        }
        Err(_) => return,
    };

    // Pre-spawn NVML / VRAM TOCTOU guard: re-verify that every assigned GPU is still free
    // right after the 25s long-poll claim returns. If an external baremetal script grabbed
    // VRAM during the wait window, losslessly requeue the job (`AgentJobState::Requeued`)
    // instead of colliding and crashing with CUDA OOM.
    if !is_tpu_host && !job.assigned_gpu_indices.is_empty() {
        let fresh_gpus = probe_accelerators(allow_gpus, tpu_model);
        let mut conflict_reason = None;
        for &idx in &job.assigned_gpu_indices {
            if currently_leased.contains(&idx) {
                conflict_reason = Some(format!("GPU {idx} is already leased on this session"));
                break;
            }
            if let Some(sample) = fresh_gpus.iter().find(|g| g.index == idx) {
                if gpu_is_externally_busy(sample, external_vram_threshold_mb, min_free_vram_mb) {
                    conflict_reason = Some(format!(
                        "GPU {idx} became externally busy before spawn (used={} MiB, free={} MiB); requeued",
                        sample.memory_used_mb, sample.memory_free_mb
                    ));
                    break;
                }
            }
        }
        if let Some(reason) = conflict_reason {
            eprintln!("ml-exp-agent: {reason} (job={})", job.job_id);
            post_state_with_retries(
                api_client,
                server,
                token,
                &job.job_id,
                &JobStateReport {
                    session_id,
                    lease_id: job.lease_id,
                    state: AgentJobState::Requeued,
                    exit_code: None,
                    reason: Some(reason),
                    worker_receipt_delivered: false,
                },
            );
            return;
        }
    }

    let mut cmd = Command::new(self_exe);
    cmd.args([
        "cloud-launch",
        "--agent-mode",
        "--package-url",
        &job.package_url,
        "--package-token-env",
        PACKAGE_TOKEN_ENV,
        "--package-sha256",
        &job.package_sha256,
    ]);
    cmd.env(PACKAGE_TOKEN_ENV, &job.package_token);
    let assigned_csv = job
        .assigned_gpu_indices
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    if is_tpu_host {
        if std::env::var_os("PJRT_DEVICE").is_none() {
            cmd.env("PJRT_DEVICE", "TPU");
        }
        if std::env::var_os("JAX_PLATFORMS").is_none() {
            cmd.env("JAX_PLATFORMS", "tpu,cpu");
        }
        if tpu_chip_count > 1 && !assigned_csv.is_empty() {
            cmd.env("TPU_VISIBLE_CHIPS", &assigned_csv);
        }
    } else {
        cmd.env("CUDA_VISIBLE_DEVICES", &assigned_csv);
    }
    if use_proxy {
        cmd.env("ML_EXP_USE_PROXY", "1");
    }
    if ephemeral {
        cmd.env("ML_EXP_AGENT_EPHEMERAL", "1");
    }
    if let Some(py_path) = runtime_map
        .get(&job.runtime_name)
        .or_else(|| runtime_map.get("host"))
    {
        for (k, v) in runtime_env_overlay(py_path, ambient_path) {
            cmd.env(k, v);
        }
    }
    for (k, v) in &job.env_overrides {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null());
    // SAFETY: setpgid(0, 0) is async-signal-safe and isolates each job in its own process group.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let accel_kind = if is_tpu_host { "tpus" } else { "gpus" };
    eprintln!(
        "ml-exp-agent: starting {}/{}/{} (job={} {accel_kind}=[{}] runtime={})",
        job.project, job.run_id, job.attempt_id, job.job_id, assigned_csv, job.runtime_name
    );

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            eprintln!(
                "ml-exp-agent: failed to spawn worker for {}: {err}",
                job.job_id
            );
            post_state_with_retries(
                api_client,
                server,
                token,
                &job.job_id,
                &JobStateReport {
                    session_id,
                    lease_id: job.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: None,
                    reason: Some(format!("worker spawn failed: {err}")),
                    worker_receipt_delivered: false,
                },
            );
            return;
        }
    };
    let pid = child.id();

    if let Ok(mut st) = shared.lock() {
        st.last_activity = Instant::now();
        st.running.insert(
            job.job_id.clone(),
            RunningJob {
                job_id: job.job_id.clone(),
                lease_id: job.lease_id.clone(),
                project: job.project.clone(),
                run_id: job.run_id.clone(),
                attempt_id: job.attempt_id.clone(),
                pid,
                assigned_gpus: job.assigned_gpu_indices.clone(),
                cpus: job.cpus,
                memory_gb: job.memory_gb,
                drain_grace_secs: job.drain_grace_seconds.unwrap_or(180),
                state: AgentJobState::Running,
                cancel_requested: false,
                cancel_sent_at: None,
                drain_requested: false,
                drain_sent_at: None,
            },
        );
    }

    post_state_with_retries(
        api_client,
        server,
        token,
        &job.job_id,
        &JobStateReport {
            session_id,
            lease_id: job.lease_id.clone(),
            state: AgentJobState::Running,
            exit_code: None,
            reason: None,
            worker_receipt_delivered: false,
        },
    );

    let waiter_client = api_client.clone();
    let waiter_server = server.to_owned();
    let waiter_token = token.to_owned();
    let waiter_shared = Arc::clone(shared);
    let waiter_work_root = work_root.to_path_buf();
    thread::spawn(move || {
        let status = child.wait();
        let (latest_session_id, was_cancel, was_drain, active_rel_paths) = {
            let Ok(mut st) = waiter_shared.lock() else {
                return;
            };
            let removed = st.running.remove(&job.job_id);
            st.last_activity = Instant::now();
            st.completed_jobs = st.completed_jobs.saturating_add(1);
            let active: BTreeSet<PathBuf> = st
                .running
                .values()
                .map(|r| {
                    PathBuf::from(&r.project)
                        .join(&r.run_id)
                        .join(&r.attempt_id)
                })
                .collect();
            (
                st.session_id.clone(),
                removed.as_ref().is_some_and(|r| r.cancel_requested),
                removed.as_ref().is_some_and(|r| r.drain_requested),
                active,
            )
        };

        let (final_state, exit_code, reason) = match status {
            Ok(es) if was_cancel => (
                AgentJobState::Cancelled,
                es.code(),
                Some("cancelled by server".into()),
            ),
            Ok(es) if was_drain => (
                AgentJobState::Preempted,
                es.code(),
                Some("graceful drain before session deadline".into()),
            ),
            Ok(es) if es.success() => (AgentJobState::Succeeded, es.code(), None),
            Ok(es) => (
                AgentJobState::Failed,
                es.code(),
                Some(format!("worker exited with status {es}")),
            ),
            Err(err) => (
                AgentJobState::Failed,
                None,
                Some(format!("waitpid error: {err}")),
            ),
        };

        eprintln!(
            "ml-exp-agent: finished {}/{}/{} -> {:?} (exit={:?})",
            job.project, job.run_id, job.attempt_id, final_state, exit_code
        );

        post_state_with_retries(
            &waiter_client,
            &waiter_server,
            &waiter_token,
            &job.job_id,
            &JobStateReport {
                session_id: latest_session_id,
                lease_id: job.lease_id,
                state: final_state,
                exit_code,
                reason,
                worker_receipt_delivered: true,
            },
        );

        if gc_policy.is_enabled() {
            gc_completed_runs(&waiter_work_root, &gc_policy, &active_rel_paths);
        }
    });
}

fn post_exec_state_with_retries(
    client: &reqwest::blocking::Client,
    server: &str,
    token: &str,
    exec_id: &str,
    report: &ExecStateReport,
) {
    let url = format!("{server}/api/agent/v1/exec/{exec_id}/state");
    for attempt in 0..4u32 {
        match post_json::<_, ExecStateResponse>(client, &url, token, report) {
            Ok(_) => return,
            Err(ApiError::Unauthorized(_))
            | Err(ApiError::Conflict(_))
            | Err(ApiError::NotFound(_)) => return,
            Err(_) => {
                thread::sleep(Duration::from_millis(400 * u64::from(attempt + 1)));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_claimed_exec(
    ex: ClaimedExec,
    session_id: &str,
    runtime_map: &BTreeMap<String, PathBuf>,
    ambient_path: &str,
    server: &str,
    token: &str,
    work_root: &Path,
    api_client: &reqwest::blocking::Client,
) {
    let session_id = session_id.to_owned();
    let py_path = runtime_map
        .get(&ex.runtime_name)
        .or_else(|| runtime_map.get("host"))
        .cloned();
    let ambient_path = ambient_path.to_owned();
    let server = server.to_owned();
    let token = token.to_owned();
    let work_root = work_root.to_path_buf();
    let client = api_client.clone();

    thread::spawn(move || {
        eprintln!("ml-exp-agent: starting ephemeral exec {}", ex.exec_id);
        let exec_container = work_root.join("runs").join(".exec").join(&ex.exec_id);
        let attempt_root = exec_container.join("attempt-001");
        if let Err(err) = fs::create_dir_all(&attempt_root) {
            post_exec_state_with_retries(
                &client,
                &server,
                &token,
                &ex.exec_id,
                &ExecStateReport {
                    session_id,
                    lease_id: ex.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: Some(1),
                    log_lines: vec![format!("failed to create exec workdir: {err}")],
                    replace_logs: false,
                },
            );
            return;
        }
        let _ = fs::set_permissions(&exec_container, fs::Permissions::from_mode(0o700));

        let mut extra_env: BTreeMap<String, String> = BTreeMap::new();
        let exec_dir = if let (Some(src_id), Some(code_url), Some(code_token)) = (
            ex.code_source_id.as_deref(),
            ex.code_url.as_deref(),
            ex.code_token.as_deref(),
        ) {
            let cancel = AtomicBool::new(false);
            match crate::cloud_code::deliver_ephemeral_code(
                code_url,
                code_token,
                &attempt_root,
                src_id,
                &cancel,
            ) {
                Ok(code_dir) => {
                    let _ = fs::set_permissions(&code_dir, fs::Permissions::from_mode(0o700));
                    let code_str = code_dir.to_string_lossy().into_owned();
                    extra_env.insert("SOURCE_DIR".into(), code_str.clone());
                    let py_path_env = match std::env::var("PYTHONPATH") {
                        Ok(prev) if !prev.is_empty() => format!("{code_str}:{prev}"),
                        _ => code_str,
                    };
                    extra_env.insert("PYTHONPATH".into(), py_path_env);
                    code_dir
                }
                Err(err) => {
                    post_exec_state_with_retries(
                        &client,
                        &server,
                        &token,
                        &ex.exec_id,
                        &ExecStateReport {
                            session_id,
                            lease_id: ex.lease_id,
                            state: AgentJobState::Failed,
                            exit_code: Some(1),
                            log_lines: vec![err],
                            replace_logs: false,
                        },
                    );
                    let _ = fs::remove_dir_all(&exec_container);
                    return;
                }
            }
        } else {
            attempt_root.clone()
        };
        let mounts_dir = exec_dir.join("mounted_runs");
        if let Err(err) = fs::create_dir_all(&mounts_dir) {
            post_exec_state_with_retries(
                &client,
                &server,
                &token,
                &ex.exec_id,
                &ExecStateReport {
                    session_id,
                    lease_id: ex.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: Some(1),
                    log_lines: vec![format!("failed to create mounted_runs dir: {err}")],
                    replace_logs: false,
                },
            );
            let _ = fs::remove_dir_all(&exec_container);
            return;
        }
        for (alias, target) in &ex.mounted_runs {
            let link = mounts_dir.join(alias);
            let _ = fs::remove_file(&link);
            let _ = std::os::unix::fs::symlink(target, &link);
            let env_key: String = alias
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            extra_env.insert(format!("ML_EXP_MOUNT_{env_key}"), target.clone());
        }
        if !ex.mounted_runs.is_empty() {
            if let Ok(encoded) = serde_json::to_string(&ex.mounted_runs) {
                extra_env.insert("MOUNTED_RUNS_JSON".into(), encoded);
            }
        }
        extra_env.insert("PYTHONUNBUFFERED".into(), "1".into());
        if !ex.assigned_gpu_indices.is_empty() {
            let cuda_csv = ex
                .assigned_gpu_indices
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            extra_env.insert("CUDA_VISIBLE_DEVICES".into(), cuda_csv);
        } else {
            extra_env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
        }
        extra_env.insert("ML_EXP_EXECUTOR_KIND".into(), "agent".into());

        let mut argv = ex.command.clone();
        if let Some(script_src) = &ex.script {
            let sp = exec_dir.join("script.py");
            if let Err(err) = fs::write(&sp, script_src) {
                post_exec_state_with_retries(
                    &client,
                    &server,
                    &token,
                    &ex.exec_id,
                    &ExecStateReport {
                        session_id,
                        lease_id: ex.lease_id,
                        state: AgentJobState::Failed,
                        exit_code: Some(1),
                        log_lines: vec![format!("failed to write script.py: {err}")],
                        replace_logs: false,
                    },
                );
                let _ = fs::remove_dir_all(&exec_container);
                return;
            }
            extra_env.insert("ML_EXP_SCRIPT".into(), sp.to_string_lossy().into_owned());
            if argv.is_empty() {
                let python_bin = py_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "python3".into());
                argv = vec![python_bin, "-u".into(), sp.to_string_lossy().into_owned()];
            }
        }
        if argv.is_empty() {
            post_exec_state_with_retries(
                &client,
                &server,
                &token,
                &ex.exec_id,
                &ExecStateReport {
                    session_id,
                    lease_id: ex.lease_id,
                    state: AgentJobState::Failed,
                    exit_code: Some(2),
                    log_lines: vec!["ml-exp exec: no command or script provided".into()],
                    replace_logs: false,
                },
            );
            let _ = fs::remove_dir_all(&exec_container);
            return;
        }

        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..]);
        cmd.current_dir(&exec_dir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        if let Some(py) = &py_path {
            for (k, v) in runtime_env_overlay(py, &ambient_path) {
                cmd.env(k, v);
            }
        }
        for (k, v) in &extra_env {
            cmd.env(k, v);
        }
        for (k, v) in &ex.env {
            cmd.env(k, v);
        }
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                post_exec_state_with_retries(
                    &client,
                    &server,
                    &token,
                    &ex.exec_id,
                    &ExecStateReport {
                        session_id,
                        lease_id: ex.lease_id,
                        state: AgentJobState::Failed,
                        exit_code: Some(127),
                        log_lines: vec![format!("failed to spawn '{}': {err}", argv[0])],
                        replace_logs: false,
                    },
                );
                let _ = fs::remove_dir_all(&exec_container);
                return;
            }
        };
        let pid = child.id();

        post_exec_state_with_retries(
            &client,
            &server,
            &token,
            &ex.exec_id,
            &ExecStateReport {
                session_id: session_id.clone(),
                lease_id: ex.lease_id.clone(),
                state: AgentJobState::Running,
                exit_code: None,
                log_lines: Vec::new(),
                replace_logs: false,
            },
        );

        let (tx, rx) = mpsc::channel::<String>();
        let out_handle = child.stdout.take().map(|out| {
            let tx = tx.clone();
            thread::spawn(move || {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            })
        });
        let err_handle = child.stderr.take().map(|err| {
            let tx = tx.clone();
            thread::spawn(move || {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            })
        });
        drop(tx);

        let deadline = Instant::now() + Duration::from_secs(ex.max_time_seconds.clamp(10, 3600));
        let mut timed_out = false;
        let mut pending: Vec<String> = Vec::new();
        let mut last_flush = Instant::now();
        let mut exit_status: Option<std::process::ExitStatus> = None;

        loop {
            while let Ok(line) = rx.try_recv() {
                pending.push(line);
                if pending.len() >= 64 {
                    break;
                }
            }
            if !pending.is_empty()
                && (pending.len() >= 64 || last_flush.elapsed() >= Duration::from_millis(500))
            {
                let batch = std::mem::take(&mut pending);
                post_exec_state_with_retries(
                    &client,
                    &server,
                    &token,
                    &ex.exec_id,
                    &ExecStateReport {
                        session_id: session_id.clone(),
                        lease_id: ex.lease_id.clone(),
                        state: AgentJobState::Running,
                        exit_code: None,
                        log_lines: batch,
                        replace_logs: false,
                    },
                );
                last_flush = Instant::now();
            }
            if exit_status.is_none() {
                match child.try_wait() {
                    Ok(Some(st)) => exit_status = Some(st),
                    Ok(None) => {
                        if Instant::now() >= deadline && !timed_out {
                            timed_out = true;
                            signal_process_group(pid, libc::SIGTERM);
                            thread::sleep(Duration::from_secs(2));
                            if pid_is_alive(pid) {
                                signal_process_group(pid, libc::SIGKILL);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            if exit_status.is_some() {
                if let Some(h) = out_handle {
                    let _ = h.join();
                }
                if let Some(h) = err_handle {
                    let _ = h.join();
                }
                while let Ok(line) = rx.try_recv() {
                    pending.push(line);
                }
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }

        let (final_state, exit_code) = if timed_out {
            pending.push(format!(
                "[ml-exp exec] timed out after {}s",
                ex.max_time_seconds
            ));
            (AgentJobState::Timeout, Some(124))
        } else if let Some(st) = exit_status {
            if st.success() {
                (AgentJobState::Succeeded, Some(0))
            } else {
                (AgentJobState::Failed, Some(st.code().unwrap_or(1)))
            }
        } else {
            (AgentJobState::Failed, Some(1))
        };

        post_exec_state_with_retries(
            &client,
            &server,
            &token,
            &ex.exec_id,
            &ExecStateReport {
                session_id,
                lease_id: ex.lease_id,
                state: final_state,
                exit_code,
                log_lines: pending,
                replace_logs: false,
            },
        );
        let _ = fs::remove_dir_all(&exec_container);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_csv_rows() {
        let sample = "\
0, GPU-1111, NVIDIA A100-SXM4-40GB, 40960, 512, 40448, 0\n\
1, GPU-2222, NVIDIA GeForce RTX 5090, 32768, 12400, 20368, 78\n";
        let gpus = parse_nvidia_smi_csv(sample);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].name, "NVIDIA A100-SXM4-40GB");
        assert_eq!(gpus[0].memory_used_mb, 512);
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].memory_used_mb, 12400);
        assert_eq!(gpus[1].utilization_pct, Some(78));
    }

    #[test]
    fn runtime_env_overlay_detects_conda_and_venv() {
        let tmp = tempfile::tempdir().unwrap();
        let conda = tmp.path().join("pt26");
        fs::create_dir_all(conda.join("bin")).unwrap();
        fs::create_dir_all(conda.join("conda-meta")).unwrap();
        let py = conda.join("bin/python");
        let env = runtime_env_overlay(&py, "/usr/bin");
        assert_eq!(env["CONDA_PREFIX"], conda.to_string_lossy());
        assert_eq!(env["CONDA_DEFAULT_ENV"], "pt26");
        assert!(env["PATH"].starts_with(&format!("{}:", conda.join("bin").display())));

        let venv = tmp.path().join("myvenv");
        fs::create_dir_all(venv.join("bin")).unwrap();
        fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        let env2 = runtime_env_overlay(
            &venv.join("bin/python"),
            &format!("/usr/bin:{}", venv.join("bin").display()),
        );
        assert_eq!(env2["VIRTUAL_ENV"], venv.to_string_lossy());
        assert_eq!(
            env2["PATH"],
            format!("{}:/usr/bin", venv.join("bin").display())
        );
    }

    #[test]
    fn validates_server_url_schemes() {
        assert!(validate_server_url("https://ml-exp.adscn.dev/", false).is_ok());
        assert!(validate_server_url("http://127.0.0.1:18765", false).is_ok());
        assert!(validate_server_url("http://example.com:18765", false).is_err());
        assert!(validate_server_url("http://example.com:18765", true).is_ok());
    }

    #[test]
    fn normalizes_tpu_pci_and_hint_models() {
        assert_eq!(tpu_pci_device_info("0x006f"), ("Google TPU v6e1", 32_768));
        assert_eq!(tpu_pci_device_info("0x0063"), ("Google TPU v5e1", 16_384));
        assert_eq!(
            normalize_tpu_model(Some("v5e1"), None),
            ("Google TPU v5e1".into(), 16_384)
        );
        assert_eq!(
            normalize_tpu_model(Some("v6e-1"), None),
            ("Google TPU v6e1".into(), 32_768)
        );
        assert_eq!(
            normalize_tpu_model(Some("v5litepod-1"), None),
            ("Google TPU v5e1".into(), 16_384)
        );
    }

    #[test]
    fn vram_guard_and_persistent_gc_policies_work() {
        let g = GpuSample {
            index: 0,
            uuid: "GPU-1".into(),
            name: "NVIDIA GeForce RTX 5090".into(),
            memory_total_mb: 32_768,
            memory_used_mb: 2_500,
            memory_free_mb: 30_268,
            utilization_pct: Some(5),
        };
        assert!(gpu_is_externally_busy(&g, 1024, None));
        assert!(!gpu_is_externally_busy(&g, 1024, Some(16_384)));
        let busy = GpuSample {
            memory_used_mb: 22_768,
            memory_free_mb: 10_000,
            ..g
        };
        assert!(gpu_is_externally_busy(&busy, 1024, Some(16_384)));

        assert_eq!(parse_human_duration_secs("30m").unwrap(), 1800);
        assert_eq!(parse_human_duration_secs("48h").unwrap(), 48 * 3600);
        assert_eq!(parse_human_duration_secs("7d").unwrap(), 7 * 86_400);

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let a1 = root.join("runs/proj/r1/attempt-001");
        let a2 = root.join("runs/proj/r2/attempt-001");
        let active = root.join("runs/proj/r3/attempt-001");
        let cache = root.join("runs/.code-cache/source.abc");
        for d in [&a1, &a2, &active, &cache] {
            fs::create_dir_all(d).unwrap();
            fs::write(d.join("blob.bin"), vec![0u8; 4096]).unwrap();
        }
        let mut active_set = BTreeSet::new();
        active_set.insert(PathBuf::from("proj/r3/attempt-001"));
        let policy = GcPolicy {
            min_free_bytes: 0,
            max_work_bytes: Some(5000),
            max_age_secs: None,
            grace_secs: 0,
        };
        gc_completed_runs(root, &policy, &active_set);
        assert!(active.exists());
        assert!(cache.exists());
        assert_eq!(usize::from(a1.exists()) + usize::from(a2.exists()), 1);
    }
}

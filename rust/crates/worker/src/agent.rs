//! Reverse-pull worker agent daemon (`ml-exp-worker-rs agent`).
//!
//! Connects outbound over HTTPS to `ml-expd`, registers local hardware & runtimes,
//! maintains 15s heartbeats + 25s long-poll job claims, schedules single-GPU (Colab)
//! or multi-GPU (local workstation) jobs with `nvidia-smi` VRAM conflict detection,
//! and supervises each leased job as an isolated `cloud-launch --agent-mode` child.
use ml_exp_core::{
    cloud::agent::{
        self, ActiveLeaseReport, AgentJobState, AgentRuntimeSpec, ClaimRequest, ClaimResponse,
        ClaimedExec, ClaimedJob, ExecStateReport, GpuHeartbeat, GpuInventory, HeartbeatRequest,
        HeartbeatResponse, JobStateReport, PROTOCOL_VERSION, RegisterRequest, RegisterResponse,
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

mod api;
mod cleanup;
mod execs;
mod heartbeat;
mod inventory;
mod jobs;
mod main_loop;
mod probes;
mod reports;
use api::{ApiError, build_http_client, post_json, validate_server_url};
pub use api::{auto_discover_agent_credentials, signal_running_agents_graceful_reexec};
pub use cleanup::{gc_completed_runs, runtime_env_overlay};
use cleanup::{
    hide_own_environment, only_agent, pid_is_alive, prepare_work_root, signal_process_group,
    stop_grace,
};
use execs::spawn_claimed_exec;
use heartbeat::{Heartbeat, exec_in_place, session_deadline, stop_children};
use inventory::{Free, Registration, check_gpu_model};
use jobs::spawn_claimed_job;
pub use main_loop::run;
pub use probes::{
    normalize_tpu_model, parse_nvidia_smi_csv, probe_accelerators, tpu_pci_device_info,
};
use probes::{probe_disk_bytes, probe_hostname, probe_meminfo_mb, probe_runtime, which_python};
use reports::{post_exec_state, post_job_end, post_job_state};

const EXTERNAL_VRAM_DEFAULT_MB: u64 = 1024;
const PACKAGE_TOKEN_ENV: &str = "ML_EXP_AGENT_PACKAGE_TOKEN";
/// When the session of this machine ends. An upgraded agent takes it from the one before it.
const DEADLINE_ENV: &str = "ML_EXP_AGENT_DEADLINE_UNIX";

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

#[derive(Debug, Eq, PartialEq)]
enum DrainAction {
    Wait,
    Exit,
    Reexec,
    Upgrade,
}

fn drain_action(busy: usize, local: bool, reexec: bool, upgrade: bool) -> DrainAction {
    if busy > 0 {
        DrainAction::Wait
    } else if reexec {
        DrainAction::Reexec
    } else if local {
        DrainAction::Exit
    } else if upgrade {
        DrainAction::Upgrade
    } else {
        DrainAction::Wait
    }
}

struct SharedState {
    session_id: String,
    executor_id: String,
    heartbeat_interval_secs: u64,
    running: BTreeMap<String, RunningJob>,
    /// Diagnostic commands whose end is not reported yet, with their GPUs.
    execs: BTreeMap<String, Vec<u32>>,
    local_draining: bool,
    server_draining: bool,
    reexec_on_drain: bool,
    upgrade_pending: bool,
    need_reregister: bool,
    fatal_disconnect: bool,
    last_activity: Instant,
    completed_jobs: u64,
}

impl SharedState {
    fn new(registered: RegisterResponse) -> Self {
        Self {
            session_id: registered.session_id,
            executor_id: registered.executor_id,
            heartbeat_interval_secs: registered.heartbeat_interval_secs.clamp(5, 60),
            running: BTreeMap::new(),
            execs: BTreeMap::new(),
            local_draining: false,
            server_draining: registered.draining,
            reexec_on_drain: false,
            upgrade_pending: false,
            need_reregister: false,
            fatal_disconnect: false,
            last_activity: Instant::now(),
            completed_jobs: 0,
        }
    }

    /// Jobs and commands that would end with this process.
    fn busy(&self) -> usize {
        self.running.len() + self.execs.len()
    }

    fn leased_gpus(&self) -> BTreeSet<u32> {
        let jobs = self.running.values().flat_map(|job| &job.assigned_gpus);
        jobs.chain(self.execs.values().flatten()).copied().collect()
    }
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
    fn of(config: &AgentConfig) -> Self {
        Self {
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
        }
    }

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

#[cfg(test)]
mod tests;

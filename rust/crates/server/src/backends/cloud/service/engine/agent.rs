//! Durable reverse-pull Agent Broker: scoped token auth, dynamic executor
//! registry, multi-session pools, lease-fenced job queue, long-poll notifier,
//! and 120s heartbeat lease reaper.
use super::*;
use crate::backends::cloud::adapter::{Profile, Transport};
use ml_exp_core::{
    cloud::{
        self as domain, Job, Method, Request,
        agent::{
            self, AgentJobState, AgentRuntimeSpec, ClaimRequest, ClaimResponse, ClaimedExec,
            ClaimedJob, CreateAgentTokenRequest, DEFAULT_HEARTBEAT_INTERVAL_SECS, ExecStateReport,
            ExecStateResponse, GpuHeartbeat, GpuInventory, HeartbeatRequest, HeartbeatResponse,
            JobStateReport, JobStateResponse, ProvisionerHeartbeatRequest,
            ProvisionerHeartbeatResponse, RegisterRequest, RegisterResponse, TOKEN_PREFIX,
        },
    },
    datasets::SharedDataset,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    sync::{Arc, Mutex},
};
use subtle::ConstantTimeEq;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

const AGENTS_DIR: &str = "agents";
const TOKENS_FILE: &str = "tokens.json";
const EXECUTORS_FILE: &str = "executors.json";
const LEGACY_DEFAULT_LEASE_TTL_SECS: u64 = 45;

fn migrate_legacy_lease_ttl_secs(ttl_secs: &mut u64) -> bool {
    if *ttl_secs == LEGACY_DEFAULT_LEASE_TTL_SECS {
        *ttl_secs = agent::DEFAULT_LEASE_TTL_SECS;
        true
    } else {
        false
    }
}
const JOBS_FILE: &str = "jobs.json";
const SESSIONS_FILE: &str = "sessions.json";
const MAX_RETAINED_TERMINAL_JOBS: usize = 500;
const MAX_RETAINED_AGENT_EXECS: usize = 200;
const MAX_EXEC_LOG_LINES: usize = 4000;
const MAX_EXEC_LOG_BYTES: usize = 512 * 1024;

pub(crate) fn version_at_least(ver: &str, min_major: u32, min_minor: u32) -> bool {
    let mut parts = ver.trim().split('.');
    let major = parts.next().and_then(|s| s.parse::<u32>().ok());
    let minor = parts.next().and_then(|s| s.parse::<u32>().ok());
    match (major, minor) {
        (Some(maj), Some(min)) => (maj, min) >= (min_major, min_minor),
        _ => false,
    }
}

const MIN_CLAIM_VERSION: (u32, u32) = (0, 39);

fn supports_training_claim(ver: &str) -> bool {
    version_at_least(ver, MIN_CLAIM_VERSION.0, MIN_CLAIM_VERSION.1)
}

fn version_supports_exec(ver: &str) -> bool {
    version_at_least(ver, 0, 27)
}

fn version_supports_remote_upgrade(ver: &str) -> bool {
    version_at_least(ver, 0, 31)
}

fn now_utc() -> (i64, String) {
    let dt = OffsetDateTime::now_utc();
    let rfc = dt
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".into());
    (dt.unix_timestamp(), rfc)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn random_hex(nbytes: usize) -> cloud::Result<String> {
    let mut buf = vec![0u8; nbytes];
    getrandom::fill(&mut buf).map_err(why!(cloud::Error::configuration()))?;
    let mut out = String::with_capacity(nbytes * 2);
    for b in buf {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok(out)
}

fn agent_err(status: u16, code: &str) -> cloud::Error {
    cloud::Error {
        code: code.into(),
        http_status: Some(status),
        uncertain: false,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentExecutorTemplate {
    pub work_root: String,
    pub max_gpus: u32,
    pub max_cpus: u32,
    pub max_memory_gb: u32,
    pub max_walltime_seconds: u64,
    pub ephemeral: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_gpu_model: Option<String>,
    pub max_sessions: u32,
    pub lease_ttl_secs: u64,
}

impl AgentExecutorTemplate {
    fn to_profile(&self, executor: &str) -> cloud::Result<agent::Profile> {
        let profile = agent::Profile {
            executor: executor.to_owned(),
            work_root: self.work_root.clone(),
            max_gpus: self.max_gpus,
            max_cpus: self.max_cpus,
            max_memory_gb: self.max_memory_gb,
            max_walltime_seconds: self.max_walltime_seconds,
            ephemeral: self.ephemeral,
            require_gpu_model: self.require_gpu_model.clone(),
            max_sessions: self.max_sessions,
            lease_ttl_secs: self.lease_ttl_secs,
        };
        profile
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        Ok(profile)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedToken {
    token_id: String,
    secret_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executor_prefix: Option<String>,
    template: AgentExecutorTemplate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    note: Option<String>,
    created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revoked_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_used_at: Option<String>,
    #[serde(default)]
    last_used_unix: i64,
}

#[derive(Clone, Debug)]
pub struct AuthorizedToken {
    pub token_id: String,
    pub executor: Option<String>,
    pub executor_prefix: Option<String>,
    pub template: AgentExecutorTemplate,
}

impl AuthorizedToken {
    fn allows_executor(&self, executor: &str) -> bool {
        if let Some(bound) = &self.executor {
            bound == executor
        } else if let Some(prefix) = &self.executor_prefix {
            executor.starts_with(prefix)
        } else {
            false
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedAgentExecutor {
    pub profile: agent::Profile,
    #[serde(default)]
    pub draining: bool,
    #[serde(default)]
    pub known_runtime_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_shared_datasets: Vec<SharedDataset>,
    pub created_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentJobRecord {
    pub job_id: String,
    pub executor: String,
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
    pub submission_token: String,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub max_time_seconds: u64,
    pub priority: u8,
    pub provider_state: String,
    pub enqueued_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed_at: Option<String>,
    pub updated_at: String,
    pub updated_unix: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_id: Option<String>,
    #[serde(default)]
    pub assigned_gpu_indices: Vec<u32>,
    #[serde(default)]
    pub cancel_requested: bool,
    #[serde(default)]
    pub drain_requested: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub worker_receipt_delivered: bool,
}

impl AgentJobRecord {
    fn queued_for(&self, executor: &str) -> bool {
        self.executor == executor
            && self.provider_state == "QueuedForAgent"
            && !self.cancel_requested
    }

    fn queue_order(&self, other: &Self) -> std::cmp::Ordering {
        other
            .priority
            .cmp(&self.priority)
            .then_with(|| self.enqueued_at.cmp(&other.enqueued_at))
            .then_with(|| self.job_id.cmp(&other.job_id))
    }

    fn is_terminal(&self) -> bool {
        matches!(
            self.provider_state.as_str(),
            "Succeeded" | "Failed" | "Cancelled" | "Timeout" | "Preempted"
        )
    }
}

fn default_one_u32() -> u32 {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveSession {
    pub session_id: String,
    pub executor_id: String,
    pub token_id: String,
    pub hostname: String,
    pub agent_version: String,
    pub worker_sha256: String,
    pub work_root: String,
    #[serde(default)]
    pub ephemeral: bool,
    #[serde(default = "default_one_u32")]
    pub max_concurrent_jobs: u32,
    #[serde(default)]
    pub gpus: Vec<GpuInventory>,
    #[serde(default)]
    pub gpu_heartbeats: Vec<GpuHeartbeat>,
    #[serde(default)]
    pub cpu_count: u32,
    #[serde(default)]
    pub memory_total_mb: u64,
    #[serde(default)]
    pub disk_total_bytes: u64,
    #[serde(default)]
    pub disk_avail_bytes: u64,
    #[serde(default)]
    pub runtimes: Vec<AgentRuntimeSpec>,
    #[serde(default)]
    pub shared_datasets: Vec<SharedDataset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_deadline_unix: Option<i64>,
    #[serde(default)]
    pub labels: BTreeMap<String, String>,
    pub registered_at: String,
    pub last_heartbeat_at: String,
    pub last_heartbeat_unix: i64,
    #[serde(default)]
    pub draining: bool,
    #[serde(default)]
    pub uptime_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds_until_deadline: Option<u64>,
    #[serde(default)]
    pub force_disconnect: bool,
    #[serde(default)]
    pub supports_exec: bool,
    #[serde(default)]
    pub upgrade_requested: bool,
}

#[derive(Clone, Debug)]
pub struct AgentExecRecord {
    pub exec_id: String,
    pub executor: String,
    pub runtime_name: String,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub max_time_seconds: u64,
    pub command: Vec<String>,
    pub script: Option<String>,
    pub mounted_runs: BTreeMap<String, String>,
    pub env: BTreeMap<String, String>,
    pub code_source_id: Option<String>,
    pub code_url: Option<String>,
    pub code_token: Option<String>,
    pub state: String,
    pub exit_code: Option<i32>,
    pub logs: Vec<String>,
    pub log_bytes: usize,
    pub session_id: Option<String>,
    pub lease_id: Option<String>,
    pub created_unix: i64,
    pub updated_unix: i64,
}

impl AgentExecRecord {
    fn is_terminal(&self) -> bool {
        matches!(
            self.state.as_str(),
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT"
        )
    }
}

impl LiveSession {
    fn free_gpu_count(&self) -> u64 {
        if !self.gpu_heartbeats.is_empty() {
            self.gpu_heartbeats
                .iter()
                .filter(|g| !g.external_busy && g.leased_by_job_id.is_none())
                .count() as u64
        } else {
            self.gpus.len() as u64
        }
    }
    fn external_busy_gpu_count(&self) -> u64 {
        self.gpu_heartbeats
            .iter()
            .filter(|g| g.external_busy)
            .count() as u64
    }
    fn leased_gpu_count(&self) -> u64 {
        self.gpu_heartbeats
            .iter()
            .filter(|g| g.leased_by_job_id.is_some())
            .count() as u64
    }
}

#[derive(Clone, Debug)]
pub struct ProvisionerLease {
    pub provider: String,
    pub balance_cu: Option<f64>,
    pub usage_rate_hr: Option<f64>,
    pub balance_usd: Option<f64>,
    pub price_per_hr_usd: Option<f64>,
    pub active_vms: u32,
    pub max_vms: u32,
    pub expires_unix: i64,
    pub updated_at: String,
}

#[derive(Default)]
struct BrokerState {
    // Process-local only. The next daemon restores sessions with a fresh lease window.
    stopping: bool,
    tokens: Vec<SavedToken>,
    executors: BTreeMap<String, SavedAgentExecutor>,
    jobs: BTreeMap<String, AgentJobRecord>,
    sessions: BTreeMap<String, LiveSession>,
    sessions_saved_unix: i64,
    execs: BTreeMap<String, AgentExecRecord>,
    provisioners: BTreeMap<String, ProvisionerLease>,
}

/// Extracted attempt package details returned to an Agent claiming a job.
pub struct ClaimPackageInfo {
    pub runtime_name: String,
    pub drain_grace_seconds: Option<u64>,
    pub package_url: String,
    pub package_token: String,
    pub package_sha256: String,
}

impl BrokerState {
    fn claim_blocker(&self, executor: &str) -> Option<(&'static str, String)> {
        let mut sessions = self
            .sessions
            .values()
            .filter(|s| s.executor_id == executor && !s.force_disconnect)
            .peekable();
        sessions.peek()?;
        let executor_draining = self.executors.get(executor).is_some_and(|e| e.draining);
        let mut all_draining = true;
        let mut compatible = false;
        for session in sessions {
            all_draining &= session.draining;
            if supports_training_claim(&session.agent_version) {
                compatible = true;
                if !executor_draining && !session.draining {
                    return None;
                }
            }
        }
        let drain = if executor_draining {
            Some("agent executor is draining")
        } else if all_draining {
            Some("all active agent sessions are draining")
        } else {
            None
        };
        let (major, minor) = MIN_CLAIM_VERSION;
        let requirement = format!("training claims require ml-exp-worker-rs >= {major}.{minor}.0");
        if let Some(reason) = drain {
            return Some((
                "AGENT_DRAINING",
                if compatible {
                    reason.to_owned()
                } else {
                    format!("{reason}; {requirement}")
                },
            ));
        }
        Some((
            "AGENT_VERSION_REQUIRED",
            if compatible {
                format!("compatible sessions are draining; {requirement}")
            } else {
                requirement
            },
        ))
    }
}

pub struct ExecutorSnapshot {
    pub claim_blocker: Option<String>,
    pub online: bool,
    pub draining: bool,
    pub session_count: usize,
    pub total_gpus: u64,
    pub free_gpus: u64,
    pub allocated_gpus: u64,
    pub external_busy_gpus: u64,
    pub total_cpus: u64,
    pub total_memory_gb: u64,
    pub disk_avail_bytes: Option<u64>,
    pub disk_total_bytes: Option<u64>,
    pub last_heartbeat_at: Option<String>,
    pub min_seconds_until_deadline: Option<u64>,
    pub gpu_models: Vec<String>,
    pub runtimes: Vec<AgentRuntimeSpec>,
    pub shared_datasets: Vec<SharedDataset>,
    pub queued_jobs: usize,
    pub running_jobs: usize,
    pub sessions_view: Vec<Value>,
    pub autoscale_ready: bool,
    pub provisioner: Option<Value>,
}

impl ExecutorSnapshot {
    /// A listing preference only. Leave demand and autoscalable pools visible.
    pub(super) fn idle_offline(&self) -> bool {
        !self.online && !self.autoscale_ready && self.queued_jobs == 0 && self.running_jobs == 0
    }
}

pub struct AgentBroker {
    dir: Directory,
    slots_dir: Option<Directory>,
    state: Mutex<BrokerState>,
    notifiers: Mutex<BTreeMap<String, Arc<tokio::sync::Notify>>>,
}

impl AgentBroker {
    pub fn open(cloud_dir: &Path) -> cloud::Result<Arc<Self>> {
        let agents_path = cloud_dir.join(AGENTS_DIR);
        if !agents_path.exists() {
            fs::create_dir_all(&agents_path).map_err(io)?;
            let _ = fs::set_permissions(&agents_path, fs::Permissions::from_mode(0o700));
        }
        let dir = Directory::open(&agents_path, false).map_err(io)?;
        let slots_dir = Directory::open(&cloud_dir.join("slots"), false).ok();
        let mut state = BrokerState::default();
        let mut tokens_migrated = false;
        if dir.entry_exists(OsStr::new(TOKENS_FILE)).map_err(io)? {
            let bytes = dir
                .read_regular(OsStr::new(TOKENS_FILE), 4 * 1024 * 1024)
                .map_err(io)?;
            state.tokens =
                serde_json::from_slice(&bytes).map_err(why!(cloud::Error::evidence()))?;
            for token in &mut state.tokens {
                tokens_migrated |=
                    migrate_legacy_lease_ttl_secs(&mut token.template.lease_ttl_secs);
            }
            if tokens_migrated {
                let bytes =
                    serde_json::to_vec(&state.tokens).map_err(why!(cloud::Error::evidence()))?;
                dir.replace_regular(OsStr::new(TOKENS_FILE), &bytes)
                    .map_err(io)?;
            }
        }
        let mut executors_migrated = false;
        if dir.entry_exists(OsStr::new(EXECUTORS_FILE)).map_err(io)? {
            let bytes = dir
                .read_regular(OsStr::new(EXECUTORS_FILE), 4 * 1024 * 1024)
                .map_err(io)?;
            let mut list: Vec<SavedAgentExecutor> =
                serde_json::from_slice(&bytes).map_err(why!(cloud::Error::evidence()))?;
            for item in &mut list {
                executors_migrated |=
                    migrate_legacy_lease_ttl_secs(&mut item.profile.lease_ttl_secs);
                item.profile
                    .validate()
                    .map_err(why!(cloud::Error::evidence()))?;
                state
                    .executors
                    .insert(item.profile.executor.clone(), item.clone());
            }
            if executors_migrated {
                let bytes = serde_json::to_vec(&list).map_err(why!(cloud::Error::evidence()))?;
                dir.replace_regular(OsStr::new(EXECUTORS_FILE), &bytes)
                    .map_err(io)?;
            }
        }
        if dir.entry_exists(OsStr::new(JOBS_FILE)).map_err(io)? {
            let bytes = dir
                .read_regular(OsStr::new(JOBS_FILE), 16 * 1024 * 1024)
                .map_err(io)?;
            state.jobs = serde_json::from_slice(&bytes).map_err(why!(cloud::Error::evidence()))?;
        }
        if dir.entry_exists(OsStr::new(SESSIONS_FILE)).map_err(io)? {
            if let Ok(bytes) = dir.read_regular(OsStr::new(SESSIONS_FILE), 8 * 1024 * 1024) {
                if let Ok(loaded) = serde_json::from_slice::<BTreeMap<String, LiveSession>>(&bytes)
                {
                    let (now_unix, now_rfc) = now_utc();
                    for (sid, mut sess) in loaded {
                        if sess.force_disconnect {
                            continue;
                        }
                        // Grant a fresh TTL window across daemon restarts so connected
                        // agents continue heartbeating and claiming without session drops.
                        sess.last_heartbeat_unix = now_unix;
                        sess.last_heartbeat_at = now_rfc.clone();
                        state.sessions.insert(sid, sess);
                    }
                    state.sessions_saved_unix = now_unix;
                }
            }
        }
        Ok(Arc::new(Self {
            dir,
            slots_dir,
            state: Mutex::new(state),
            notifiers: Mutex::new(BTreeMap::new()),
        }))
    }

    pub fn saved_executors(&self) -> Vec<SavedAgentExecutor> {
        self.state
            .lock()
            .map(|s| s.executors.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Ensure static `Profile::Agent` definitions from `cloud.json` are tracked in broker state.
    pub fn ensure_static_executor(&self, profile: &agent::Profile) -> cloud::Result<()> {
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        if !guard.executors.contains_key(&profile.executor) {
            let (_, now) = now_utc();
            guard.executors.insert(
                profile.executor.clone(),
                SavedAgentExecutor {
                    profile: profile.clone(),
                    draining: false,
                    known_runtime_names: vec!["host".into()],
                    known_shared_datasets: Vec::new(),
                    created_at: now,
                },
            );
            self.save_executors_locked(&guard)?;
        }
        Ok(())
    }

    pub fn notifier(&self, executor: &str) -> Arc<tokio::sync::Notify> {
        let mut guard = self.notifiers.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(executor.to_owned())
            .or_insert_with(|| Arc::new(tokio::sync::Notify::new()))
            .clone()
    }

    fn wake(&self, executor: &str) {
        if let Ok(guard) = self.notifiers.lock() {
            if let Some(n) = guard.get(executor) {
                n.notify_waiters();
            }
        }
    }

    fn save_tokens_locked(&self, state: &BrokerState) -> cloud::Result<()> {
        let bytes = serde_json::to_vec(&state.tokens).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(TOKENS_FILE), &bytes)
            .map_err(io)
    }

    fn save_executors_locked(&self, state: &BrokerState) -> cloud::Result<()> {
        let list: Vec<&SavedAgentExecutor> = state.executors.values().collect();
        let bytes = serde_json::to_vec(&list).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(EXECUTORS_FILE), &bytes)
            .map_err(io)
    }

    fn save_jobs_locked(&self, state: &mut BrokerState) -> cloud::Result<()> {
        // Bound retained terminal history to keep disk & RAM small under systemd MemoryMax=768M.
        let mut terminal: Vec<(i64, String)> = state
            .jobs
            .values()
            .filter(|j| j.is_terminal())
            .map(|j| (j.updated_unix, j.job_id.clone()))
            .collect();
        if terminal.len() > MAX_RETAINED_TERMINAL_JOBS {
            terminal.sort_by_key(|(ts, _)| *ts);
            let remove_count = terminal.len() - MAX_RETAINED_TERMINAL_JOBS;
            for (_, id) in terminal.into_iter().take(remove_count) {
                state.jobs.remove(&id);
            }
        }
        let bytes = serde_json::to_vec(&state.jobs).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(JOBS_FILE), &bytes)
            .map_err(io)
    }

    fn save_sessions_locked(&self, state: &mut BrokerState, now_unix: i64) -> cloud::Result<()> {
        let bytes = serde_json::to_vec(&state.sessions).map_err(why!(cloud::Error::evidence()))?;
        self.dir
            .replace_regular(OsStr::new(SESSIONS_FILE), &bytes)
            .map_err(io)?;
        state.sessions_saved_unix = now_unix;
        Ok(())
    }

    /// Inspect an Attempt's sealed worker-exchange receipt on disk, if any, so an expired
    /// or orphaned agent session never marks an already-finished Attempt as `Preempted` or
    /// leaves it stuck at `Running`.
    fn worker_terminal_receipt(
        &self,
        job: &AgentJobRecord,
    ) -> Option<(&'static str, Option<i32>, Option<String>)> {
        use ml_exp_core::managed::evidence::{Phase, Training};
        let slots = self.slots_dir.as_ref()?;
        let name = format!(
            "{}.json.exchange.json",
            native::attempt_slot(&job.project, &job.run_id, &job.attempt_id).ok()?
        );
        if !slots.entry_exists(OsStr::new(&name)).ok()? {
            return None;
        }
        let bytes = slots
            .read_regular(OsStr::new(&name), 16 * 1024 * 1024)
            .ok()?;
        let saved: super::exchange::Saved = serde_json::from_slice(&bytes).ok()?;
        if saved.evidence.worker.phase != Phase::Finished {
            return None;
        }
        let receipt = saved.evidence.worker.receipt.as_ref()?;
        let exit_code = receipt.process.exit_code;
        match receipt.training {
            Training::Completed => Some(("Succeeded", exit_code.or(Some(0)), None)),
            Training::Failed => Some((
                "Failed",
                exit_code,
                Some("reconciled from finished worker receipt".into()),
            )),
            Training::TimedOut => Some((
                "Timeout",
                exit_code,
                Some("reconciled from timed-out worker receipt".into()),
            )),
            Training::Cancelled => Some((
                "Cancelled",
                exit_code,
                Some("reconciled from cancelled worker receipt".into()),
            )),
            Training::Unknown => None,
        }
    }

    /// Reap sessions whose heartbeat exceeded their executor's `lease_ttl_secs`,
    /// reconciling any non-terminal jobs leased by dead/orphaned sessions against their
    /// sealed worker receipts (or transitioning unfinished ones to `Preempted`).
    fn reap_expired_locked(&self, state: &mut BrokerState, now_unix: i64, now_rfc: &str) -> bool {
        // HTTP is offline during publisher/observer shutdown. Missing heartbeats
        // during that period are not evidence of agent failure.
        if state.stopping {
            return false;
        }
        let mut expired_sessions: Vec<(String, u64)> = Vec::new();
        for (sid, sess) in &state.sessions {
            let ttl = state
                .executors
                .get(&sess.executor_id)
                .map(|e| e.profile.lease_ttl_secs)
                .unwrap_or(agent::DEFAULT_LEASE_TTL_SECS);
            if now_unix.saturating_sub(sess.last_heartbeat_unix) > ttl as i64 {
                expired_sessions.push((sid.clone(), ttl));
            }
        }
        state
            .provisioners
            .retain(|_, lease| lease.expires_unix > now_unix);
        let mut sessions_dirty = false;
        let mut jobs_dirty = false;
        for (sid, ttl) in expired_sessions {
            state.sessions.remove(&sid);
            sessions_dirty = true;
            for job in state.jobs.values_mut() {
                if !job.is_terminal() && job.session_id.as_deref() == Some(sid.as_str()) {
                    if let Some((prov_state, code, reason)) = self.worker_terminal_receipt(job) {
                        job.provider_state = prov_state.into();
                        job.exit_code = code;
                        job.reason = reason;
                        job.worker_receipt_delivered = true;
                    } else {
                        job.provider_state = "Preempted".into();
                        job.reason = Some(format!("agent heartbeat expired ({ttl}s TTL)"));
                    }
                    job.updated_at = now_rfc.to_owned();
                    job.updated_unix = now_unix;
                    jobs_dirty = true;
                }
            }
            for ex in state.execs.values_mut() {
                if !ex.is_terminal() && ex.session_id.as_deref() == Some(sid.as_str()) {
                    ex.state = "FAILED".into();
                    ex.exit_code = Some(1);
                    ex.logs.push(format!(
                        "[ml-exp exec] agent session heartbeat expired ({ttl}s TTL)"
                    ));
                    ex.updated_unix = now_unix;
                }
            }
        }

        // Also reconcile any non-terminal leased jobs whose `session_id` is already absent
        // from `state.sessions` (e.g. orphaned across a prior restart without `sessions.json`).
        let active_sids: std::collections::BTreeSet<String> =
            state.sessions.keys().cloned().collect();
        for job in state.jobs.values_mut() {
            if job.is_terminal() || job.provider_state == "QueuedForAgent" {
                continue;
            }
            let orphaned = match job.session_id.as_deref() {
                Some(sid) => !active_sids.contains(sid),
                None => true,
            };
            if !orphaned {
                continue;
            }
            let ttl = state
                .executors
                .get(&job.executor)
                .map(|e| e.profile.lease_ttl_secs)
                .unwrap_or(agent::DEFAULT_LEASE_TTL_SECS);
            if now_unix.saturating_sub(job.updated_unix) <= ttl as i64 {
                continue;
            }
            if let Some((prov_state, code, reason)) = self.worker_terminal_receipt(job) {
                job.provider_state = prov_state.into();
                job.exit_code = code;
                job.reason = reason;
                job.worker_receipt_delivered = true;
            } else {
                job.provider_state = "Preempted".into();
                job.reason = Some(format!("orphaned agent session expired ({ttl}s TTL)"));
            }
            job.updated_at = now_rfc.to_owned();
            job.updated_unix = now_unix;
            jobs_dirty = true;
        }

        if sessions_dirty {
            let _ = self.save_sessions_locked(state, now_unix);
        }
        if jobs_dirty {
            let _ = self.save_jobs_locked(state);
        }
        jobs_dirty
    }

    pub fn begin_shutdown(&self) -> cloud::Result<()> {
        let mut state = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        state.stopping = true;
        self.save_sessions_locked(&mut state, now_utc().0)
    }

    pub fn reap_expired(&self) {
        let (now_unix, now_rfc) = now_utc();
        if let Ok(mut guard) = self.state.lock() {
            self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        }
    }

    // ---- Admin Token & Executor Management ----

    pub fn create_token(
        &self,
        req: CreateAgentTokenRequest,
        existing_non_agent_executor: impl Fn(&str) -> bool,
    ) -> cloud::Result<(Value, Option<agent::Profile>)> {
        let (executor, executor_prefix) = match (req.executor, req.executor_prefix) {
            (Some(ex), None) => {
                ml_exp_core::identity::validate_id(&ex)
                    .map_err(why!(agent_err(422, "INVALID_AGENT_EXECUTOR")))?;
                if existing_non_agent_executor(&ex) {
                    return Err(agent_err(409, "EXECUTOR_ALREADY_EXISTS"));
                }
                (Some(ex), None)
            }
            (None, Some(prefix)) => {
                if prefix.len() < 2
                    || prefix.len() > 48
                    || !prefix.as_bytes()[0].is_ascii_lowercase()
                    || !prefix
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                {
                    return Err(agent_err(422, "INVALID_AGENT_PREFIX"));
                }
                (None, Some(prefix))
            }
            _ => return Err(agent_err(422, "AGENT_TOKEN_SCOPE_REQUIRED")),
        };

        let work_root = req.work_root.unwrap_or_else(|| {
            if req.ephemeral {
                "/content/ml-exp".into()
            } else {
                "/var/lib/ml-exp-agent".into()
            }
        });
        let max_sessions = req
            .max_sessions
            .unwrap_or(if req.ephemeral { 4 } else { 1 });
        let template = AgentExecutorTemplate {
            work_root,
            max_gpus: req.max_gpus,
            max_cpus: req.max_cpus,
            max_memory_gb: req.max_memory_gb,
            max_walltime_seconds: req.max_walltime_seconds,
            ephemeral: req.ephemeral,
            require_gpu_model: req.require_gpu_model.filter(|s| !s.trim().is_empty()),
            max_sessions,
            lease_ttl_secs: req.lease_ttl_secs,
        };
        // Validate template against a synthetic/exact executor name up front.
        let sample_name = executor
            .as_deref()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{}sample", executor_prefix.as_deref().unwrap_or("agent-")));
        let sample_profile = template.to_profile(&sample_name)?;

        let token_id = random_hex(8)?;
        let secret = random_hex(32)?;
        let plaintext = format!("{TOKEN_PREFIX}{token_id}.{secret}");
        let secret_sha256 = sha256_hex(secret.as_bytes());
        let (_, now_rfc) = now_utc();

        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let mut created_profile = None;
        if let Some(ex) = &executor {
            if let Some(existing) = guard.executors.get(ex) {
                if existing.profile != sample_profile {
                    // Existing executor keeps its immutable profile digest; return it as-is
                    // unless work_root conflicts.
                    if existing.profile.work_root != sample_profile.work_root {
                        return Err(agent_err(409, "AGENT_WORK_ROOT_CONFLICT"));
                    }
                }
            } else {
                guard.executors.insert(
                    ex.clone(),
                    SavedAgentExecutor {
                        profile: sample_profile.clone(),
                        draining: false,
                        known_runtime_names: vec!["host".into()],
                        known_shared_datasets: Vec::new(),
                        created_at: now_rfc.clone(),
                    },
                );
                self.save_executors_locked(&guard)?;
                created_profile = Some(sample_profile);
            }
        }
        guard.tokens.push(SavedToken {
            token_id: token_id.clone(),
            secret_sha256,
            executor: executor.clone(),
            executor_prefix: executor_prefix.clone(),
            template: template.clone(),
            note: req.note.clone(),
            created_at: now_rfc.clone(),
            revoked_at: None,
            last_used_at: None,
            last_used_unix: 0,
        });
        self.save_tokens_locked(&guard)?;

        let view = json!({
            "token_id": token_id,
            "token": plaintext,
            "executor": executor,
            "executor_prefix": executor_prefix,
            "template": template,
            "note": req.note,
            "created_at": now_rfc,
        });
        Ok((view, created_profile))
    }

    pub fn list_tokens(&self) -> cloud::Result<Value> {
        let guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let items: Vec<Value> = guard
            .tokens
            .iter()
            .map(|t| {
                json!({
                    "token_id": t.token_id,
                    "executor": t.executor,
                    "executor_prefix": t.executor_prefix,
                    "work_root": t.template.work_root,
                    "ephemeral": t.template.ephemeral,
                    "max_gpus": t.template.max_gpus,
                    "max_sessions": t.template.max_sessions,
                    "require_gpu_model": t.template.require_gpu_model,
                    "note": t.note,
                    "created_at": t.created_at,
                    "revoked_at": t.revoked_at,
                    "last_used_at": t.last_used_at,
                    "active": t.revoked_at.is_none(),
                })
            })
            .collect();
        Ok(json!({ "tokens": items }))
    }

    pub fn revoke_token(&self, token_id: &str) -> cloud::Result<Value> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let Some(tok) = guard.tokens.iter_mut().find(|t| t.token_id == token_id) else {
            return Err(agent_err(404, "AGENT_TOKEN_NOT_FOUND"));
        };
        if tok.revoked_at.is_none() {
            tok.revoked_at = Some(now_rfc.clone());
        }
        let revoked_at = tok.revoked_at.clone();
        let mut disconnected_sessions = 0usize;
        for sess in guard.sessions.values_mut() {
            if sess.token_id == token_id {
                sess.force_disconnect = true;
                disconnected_sessions += 1;
            }
        }
        self.save_tokens_locked(&guard)?;
        if disconnected_sessions > 0 {
            let _ = self.save_sessions_locked(&mut guard, now_unix);
        }
        Ok(json!({
            "token_id": token_id,
            "revoked_at": revoked_at,
            "disconnected_sessions": disconnected_sessions,
        }))
    }

    pub fn set_executor_draining(&self, executor: &str, draining: bool) -> cloud::Result<Value> {
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let Some(saved) = guard.executors.get_mut(executor) else {
            return Err(agent_err(404, "AGENT_EXECUTOR_NOT_FOUND"));
        };
        saved.draining = draining;
        self.save_executors_locked(&guard)?;
        drop(guard);
        self.wake(executor);
        Ok(json!({
            "executor_id": executor,
            "draining": draining,
        }))
    }

    pub fn request_executor_upgrade(
        &self,
        executor: &str,
        target_worker_sha256: Option<String>,
    ) -> cloud::Result<Value> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        if !guard.executors.contains_key(executor) {
            return Err(agent_err(404, "AGENT_EXECUTOR_NOT_FOUND"));
        }
        let mut upgrading_sessions = Vec::new();
        let mut legacy_draining_sessions = Vec::new();
        let mut already_current_sessions = Vec::new();
        for sess in guard.sessions.values_mut() {
            if sess.executor_id != executor || sess.force_disconnect {
                continue;
            }
            if target_worker_sha256.as_deref().is_some_and(|sha| {
                sha == sess.worker_sha256 && sess.agent_version == env!("CARGO_PKG_VERSION")
            }) {
                already_current_sessions.push(sess.session_id.clone());
                continue;
            }
            if version_supports_remote_upgrade(&sess.agent_version) {
                sess.upgrade_requested = true;
                upgrading_sessions.push(sess.session_id.clone());
            } else {
                sess.draining = true;
                legacy_draining_sessions
                    .push(format!("{} (v{})", sess.session_id, sess.agent_version));
            }
        }
        let active_jobs = guard
            .jobs
            .values()
            .filter(|j| {
                j.executor == executor && !j.is_terminal() && j.provider_state != "QueuedForAgent"
            })
            .count();
        let _ = self.save_sessions_locked(&mut guard, now_unix);
        drop(guard);
        self.wake(executor);
        Ok(json!({
            "executor_id": executor,
            "server_version": env!("CARGO_PKG_VERSION"),
            "target_worker_sha256": target_worker_sha256,
            "upgrading_sessions": upgrading_sessions,
            "legacy_draining_sessions": legacy_draining_sessions,
            "already_current_sessions": already_current_sessions,
            "active_jobs": active_jobs,
        }))
    }

    pub fn authenticate_token(&self, bearer: &str) -> cloud::Result<AuthorizedToken> {
        let denied = || agent_err(401, "AGENT_AUTH_REQUIRED");
        let (tid, secret) = agent::parse_agent_token(bearer).ok_or_else(denied)?;
        let candidate_hash = sha256_hex(secret.as_bytes());
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let Some(tok) = guard.tokens.iter_mut().find(|t| t.token_id == tid) else {
            return Err(denied());
        };
        if tok.revoked_at.is_some() {
            return Err(denied());
        }
        if !bool::from(
            tok.secret_sha256
                .as_bytes()
                .ct_eq(candidate_hash.as_bytes()),
        ) {
            return Err(denied());
        }
        let auth = AuthorizedToken {
            token_id: tok.token_id.clone(),
            executor: tok.executor.clone(),
            executor_prefix: tok.executor_prefix.clone(),
            template: tok.template.clone(),
        };
        if now_unix.saturating_sub(tok.last_used_unix) >= 60 {
            tok.last_used_unix = now_unix;
            tok.last_used_at = Some(now_rfc);
            let _ = self.save_tokens_locked(&guard);
        }
        Ok(auth)
    }

    // ---- Agent Data Plane (`/api/agent/v1/*`) ----

    pub fn register(
        &self,
        auth: &AuthorizedToken,
        req: RegisterRequest,
        expected_worker_sha256: Option<String>,
        existing_non_agent_executor: impl Fn(&str) -> bool,
    ) -> cloud::Result<(RegisterResponse, Option<agent::Profile>)> {
        let resolved_executor = match (&auth.executor, &auth.executor_prefix) {
            (Some(bound), None) => {
                if req.executor_id == "auto" || req.executor_id == *bound {
                    bound.clone()
                } else {
                    return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
                }
            }
            (None, Some(prefix)) => {
                let candidate = if req.executor_id == "auto" {
                    let slug = req
                        .gpus
                        .first()
                        .map(|g| agent::gpu_model_slug(&g.name))
                        .unwrap_or_else(|| "cpu".into());
                    format!("{prefix}{slug}")
                } else {
                    req.executor_id.clone()
                };
                if !candidate.starts_with(prefix)
                    || ml_exp_core::identity::validate_id(&candidate).is_err()
                {
                    return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
                }
                candidate
            }
            _ => return Err(agent_err(401, "AGENT_AUTH_REQUIRED")),
        };

        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let mut newly_created = None;
        if !guard.executors.contains_key(&resolved_executor) {
            if existing_non_agent_executor(&resolved_executor) {
                return Err(agent_err(409, "EXECUTOR_ALREADY_EXISTS"));
            }
            let profile = auth.template.to_profile(&resolved_executor)?;
            guard.executors.insert(
                resolved_executor.clone(),
                SavedAgentExecutor {
                    profile: profile.clone(),
                    draining: false,
                    known_runtime_names: vec!["host".into()],
                    known_shared_datasets: Vec::new(),
                    created_at: now_rfc.clone(),
                },
            );
            self.save_executors_locked(&guard)?;
            newly_created = Some(profile);
        }

        let saved_exec = guard
            .executors
            .get(&resolved_executor)
            .ok_or_else(cloud::Error::configuration)?
            .clone();
        let profile = &saved_exec.profile;

        if req.work_root != profile.work_root {
            return Err(agent_err(422, "AGENT_WORK_ROOT_MISMATCH"));
        }
        if let Some(required_model) = &profile.require_gpu_model {
            if req.gpus.is_empty()
                || !req
                    .gpus
                    .iter()
                    .any(|g| agent::gpu_matches_requirement(&g.name, required_model))
            {
                return Err(agent_err(409, "AGENT_GPU_MODEL_MISMATCH"));
            }
        }

        // Enforce pool size (`max_sessions`) before mutating sessions or jobs:
        let same_host_ids: Vec<String> = guard
            .sessions
            .values()
            .filter(|s| s.executor_id == resolved_executor && s.hostname == req.hostname)
            .map(|s| s.session_id.clone())
            .collect();
        let other_active_sids: Vec<String> = guard
            .sessions
            .values()
            .filter(|s| {
                s.executor_id == resolved_executor
                    && !s.force_disconnect
                    && !same_host_ids.contains(&s.session_id)
            })
            .map(|s| s.session_id.clone())
            .collect();
        let victim_to_remove = if other_active_sids.len() >= profile.max_sessions as usize {
            if profile.max_sessions == 1 {
                let idle_victim = other_active_sids
                    .iter()
                    .find(|sid| {
                        !guard.jobs.values().any(|j| {
                            !j.is_terminal() && j.session_id.as_deref() == Some(sid.as_str())
                        })
                    })
                    .cloned();
                match idle_victim {
                    Some(v) => Some(v),
                    None => return Err(agent_err(409, "AGENT_POOL_FULL")),
                }
            } else {
                return Err(agent_err(409, "AGENT_POOL_FULL"));
            }
        } else {
            None
        };
        if let Some(victim) = victim_to_remove {
            guard.sessions.remove(&victim);
        }

        let session_id = format!("sess_{}", random_hex(16)?);

        // Adopt any live leases carried over by an agent re-registering with active children.
        let mut jobs_dirty = false;
        for active in &req.active_leases {
            if !active.pid_alive {
                continue;
            }
            if let Some(job) = guard.jobs.get_mut(&active.job_id) {
                if !job.is_terminal()
                    && job.executor == resolved_executor
                    && job.lease_id.as_deref() == Some(active.lease_id.as_str())
                    && !job.cancel_requested
                {
                    job.session_id = Some(session_id.clone());
                    job.updated_at = now_rfc.clone();
                    job.updated_unix = now_unix;
                    jobs_dirty = true;
                }
            }
        }

        // Replace any prior session from the exact same hostname, reconciling any remaining
        // non-adopted jobs against finished worker receipts before falling back to Preempted.
        for old_sid in same_host_ids {
            guard.sessions.remove(&old_sid);
            for job in guard.jobs.values_mut() {
                if !job.is_terminal() && job.session_id.as_deref() == Some(old_sid.as_str()) {
                    if let Some((prov_state, code, reason)) = self.worker_terminal_receipt(job) {
                        job.provider_state = prov_state.into();
                        job.exit_code = code;
                        job.reason = reason;
                        job.worker_receipt_delivered = true;
                    } else {
                        job.provider_state = "Preempted".into();
                        job.reason = Some("agent host re-registered new session".into());
                    }
                    job.updated_at = now_rfc.clone();
                    job.updated_unix = now_unix;
                    jobs_dirty = true;
                }
            }
        }

        // Record any newly advertised runtime names on the executor so they remain resolvable.
        let mut runtimes = req.runtimes;
        if runtimes.is_empty() {
            runtimes.push(AgentRuntimeSpec {
                name: "host".into(),
                python: "python3".into(),
                python_version: None,
                torch_version: None,
                cuda_version: None,
                default: true,
            });
        }
        if let Some(ex_mut) = guard.executors.get_mut(&resolved_executor) {
            let mut meta_changed = false;
            for rt in &runtimes {
                if !ex_mut.known_runtime_names.contains(&rt.name) {
                    ex_mut.known_runtime_names.push(rt.name.clone());
                    meta_changed = true;
                }
            }
            for ds in &req.shared_datasets {
                if let Some(existing) = ex_mut
                    .known_shared_datasets
                    .iter_mut()
                    .find(|x| x.name == ds.name)
                {
                    if *existing != *ds {
                        *existing = ds.clone();
                        meta_changed = true;
                    }
                } else {
                    ex_mut.known_shared_datasets.push(ds.clone());
                    meta_changed = true;
                }
            }
            if meta_changed {
                let _ = self.save_executors_locked(&guard);
            }
        }

        let initial_heartbeats: Vec<GpuHeartbeat> = req
            .gpus
            .iter()
            .map(|g| GpuHeartbeat {
                index: g.index,
                memory_used_mb: g.memory_total_mb.saturating_sub(g.memory_free_mb),
                memory_free_mb: g.memory_free_mb,
                utilization_pct: Some(0),
                external_busy: false,
                leased_by_job_id: None,
            })
            .collect();
        let secs_until = req
            .session_deadline_unix
            .map(|d| d.saturating_sub(now_unix).max(0) as u64);
        let supports_exec = version_supports_exec(&req.agent_version);
        guard.sessions.insert(
            session_id.clone(),
            LiveSession {
                session_id: session_id.clone(),
                executor_id: resolved_executor.clone(),
                token_id: auth.token_id.clone(),
                hostname: req.hostname,
                agent_version: req.agent_version,
                worker_sha256: req.worker_sha256,
                work_root: req.work_root,
                ephemeral: req.ephemeral,
                max_concurrent_jobs: req.max_concurrent_jobs.max(1),
                gpus: req.gpus,
                gpu_heartbeats: initial_heartbeats,
                cpu_count: req.cpu_count,
                memory_total_mb: req.memory_total_mb,
                disk_total_bytes: req.disk_total_bytes,
                disk_avail_bytes: req.disk_avail_bytes,
                runtimes,
                shared_datasets: req.shared_datasets,
                session_deadline_unix: req.session_deadline_unix,
                labels: req.labels,
                registered_at: now_rfc.clone(),
                last_heartbeat_at: now_rfc,
                last_heartbeat_unix: now_unix,
                draining: false,
                uptime_secs: 0,
                seconds_until_deadline: secs_until,
                force_disconnect: false,
                supports_exec,
                upgrade_requested: false,
            },
        );
        let _ = self.save_sessions_locked(&mut guard, now_unix);
        if jobs_dirty {
            self.save_jobs_locked(&mut guard)?;
        }

        let resp = RegisterResponse {
            session_id,
            executor_id: resolved_executor,
            heartbeat_interval_secs: DEFAULT_HEARTBEAT_INTERVAL_SECS,
            lease_ttl_secs: profile.lease_ttl_secs,
            expected_worker_sha256,
            work_root: profile.work_root.clone(),
            draining: saved_exec.draining,
        };
        Ok((resp, newly_created))
    }

    pub fn heartbeat(
        &self,
        auth: &AuthorizedToken,
        req: HeartbeatRequest,
        expected_worker_sha256: Option<String>,
    ) -> cloud::Result<HeartbeatResponse> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let Some(sess) = guard.sessions.get_mut(&req.session_id) else {
            return Ok(HeartbeatResponse {
                ok: false,
                server_time: now_rfc,
                queued_matching_jobs: 0,
                cancel_job_ids: Vec::new(),
                drain_job_ids: Vec::new(),
                executor_draining: false,
                disconnect: true,
                upgrade_requested: false,
                target_worker_sha256: None,
            });
        };
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        if sess.force_disconnect {
            return Ok(HeartbeatResponse {
                ok: false,
                server_time: now_rfc,
                queued_matching_jobs: 0,
                cancel_job_ids: Vec::new(),
                drain_job_ids: Vec::new(),
                executor_draining: true,
                disconnect: true,
                upgrade_requested: false,
                target_worker_sha256: None,
            });
        }
        let draining_changed = sess.draining != req.draining;
        sess.last_heartbeat_unix = now_unix;
        sess.last_heartbeat_at = now_rfc.clone();
        sess.draining = req.draining || sess.upgrade_requested;
        sess.uptime_secs = req.uptime_secs;
        sess.seconds_until_deadline = req.seconds_until_deadline.or_else(|| {
            sess.session_deadline_unix
                .map(|d| d.saturating_sub(now_unix).max(0) as u64)
        });
        if !req.gpus.is_empty() {
            sess.gpu_heartbeats = req.gpus;
        }
        sess.disk_avail_bytes = req.disk_avail_bytes;
        let executor_id = sess.executor_id.clone();
        let emit_upgrade =
            sess.upgrade_requested && version_supports_remote_upgrade(&sess.agent_version);

        let executor_draining = guard
            .executors
            .get(&executor_id)
            .is_some_and(|e| e.draining);

        let mut jobs_dirty = false;
        let mut cancel_job_ids = Vec::new();
        // Adopt any valid active lease on this executor whose session_id rotated across
        // a reconnect, and ask the agent to cancel any lease that is terminal/cancelled/mismatched.
        for active in &req.active_leases {
            let valid = if let Some(j) = guard.jobs.get_mut(&active.job_id) {
                if !j.is_terminal()
                    && j.executor == executor_id
                    && j.lease_id.as_deref() == Some(active.lease_id.as_str())
                    && !j.cancel_requested
                {
                    if j.session_id.as_deref() != Some(req.session_id.as_str()) {
                        j.session_id = Some(req.session_id.clone());
                        j.updated_at = now_rfc.clone();
                        j.updated_unix = now_unix;
                        jobs_dirty = true;
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !valid && !cancel_job_ids.contains(&active.job_id) {
                cancel_job_ids.push(active.job_id.clone());
            }
        }

        let active_job_ids: std::collections::BTreeSet<&str> = req
            .active_leases
            .iter()
            .map(|a| a.job_id.as_str())
            .collect();
        let mut drain_job_ids = Vec::new();
        let mut queued_matching_jobs = 0usize;
        for job in guard.jobs.values_mut() {
            if job.executor != executor_id || job.is_terminal() {
                continue;
            }
            if job.provider_state == "QueuedForAgent" && !job.cancel_requested {
                queued_matching_jobs += 1;
            } else if job.session_id.as_deref() == Some(req.session_id.as_str()) {
                if job.cancel_requested {
                    if !cancel_job_ids.contains(&job.job_id) {
                        cancel_job_ids.push(job.job_id.clone());
                    }
                } else if job.drain_requested {
                    drain_job_ids.push(job.job_id.clone());
                } else if job.provider_state != "Claimed"
                    && !active_job_ids.contains(job.job_id.as_str())
                    && now_unix.saturating_sub(job.updated_unix) > 15
                {
                    if let Some((prov_state, code, reason)) = self.worker_terminal_receipt(job) {
                        job.provider_state = prov_state.into();
                        job.exit_code = code;
                        job.reason = reason;
                        job.worker_receipt_delivered = true;
                        job.updated_at = now_rfc.clone();
                        job.updated_unix = now_unix;
                        jobs_dirty = true;
                    }
                }
            }
        }
        if jobs_dirty {
            let _ = self.save_jobs_locked(&mut guard);
        }
        if draining_changed || now_unix.saturating_sub(guard.sessions_saved_unix) >= 60 {
            let _ = self.save_sessions_locked(&mut guard, now_unix);
        }

        Ok(HeartbeatResponse {
            ok: true,
            server_time: now_rfc,
            queued_matching_jobs,
            cancel_job_ids,
            drain_job_ids,
            executor_draining,
            disconnect: false,
            upgrade_requested: emit_upgrade,
            target_worker_sha256: if emit_upgrade {
                expected_worker_sha256
            } else {
                None
            },
        })
    }

    pub fn session_executor(
        &self,
        auth: &AuthorizedToken,
        session_id: &str,
    ) -> cloud::Result<String> {
        let guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let sess = guard
            .sessions
            .get(session_id)
            .ok_or_else(|| agent_err(404, "AGENT_SESSION_NOT_FOUND"))?;
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        Ok(sess.executor_id.clone())
    }

    pub fn try_claim(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
        resolve_package: impl Fn(&AgentJobRecord) -> cloud::Result<ClaimPackageInfo>,
    ) -> cloud::Result<Option<ClaimedJob>> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        if guard.stopping {
            return Ok(None);
        }
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let Some(sess) = guard.sessions.get_mut(&req.session_id) else {
            return Err(agent_err(404, "AGENT_SESSION_NOT_FOUND"));
        };
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        if sess.force_disconnect {
            return Err(agent_err(409, "AGENT_SESSION_DISCONNECTED"));
        }
        sess.last_heartbeat_unix = now_unix;
        sess.last_heartbeat_at = now_rfc.clone();
        sess.disk_avail_bytes = req.disk_avail_bytes;
        if req.supports_exec {
            sess.supports_exec = true;
        }
        if sess.draining || !supports_training_claim(&sess.agent_version) {
            return Ok(None);
        }
        let executor_id = sess.executor_id.clone();
        let max_concurrent = sess.max_concurrent_jobs as usize;
        let shared_datasets = sess.shared_datasets.clone();

        if guard
            .executors
            .get(&executor_id)
            .is_some_and(|e| e.draining)
        {
            return Ok(None);
        }

        let active_on_session = guard
            .jobs
            .values()
            .filter(|j| {
                !j.is_terminal() && j.session_id.as_deref() == Some(req.session_id.as_str())
            })
            .count();
        if active_on_session >= max_concurrent {
            return Ok(None);
        }

        let mut candidates: Vec<AgentJobRecord> = guard
            .jobs
            .values()
            .filter(|j| j.queued_for(&executor_id))
            .cloned()
            .collect();
        candidates.sort_by(AgentJobRecord::queue_order);

        for cand in candidates {
            if cand.gpus as usize > req.free_gpu_indices.len() {
                continue;
            }
            if cand.cpus > req.free_cpus {
                continue;
            }
            // Allow 4 GiB slack for OS/kernel memory reporting (e.g. Colab reports 83.5 GiB).
            let need_mb = u64::from(cand.memory_gb).saturating_mul(1024);
            if need_mb > req.free_memory_mb.saturating_add(4096) {
                continue;
            }
            let Ok(pkg_info) = resolve_package(&cand) else {
                continue;
            };
            if !req.supported_runtimes.is_empty()
                && !req
                    .supported_runtimes
                    .iter()
                    .any(|r| r == &pkg_info.runtime_name)
            {
                continue;
            }
            let assigned: Vec<u32> = req
                .free_gpu_indices
                .iter()
                .take(cand.gpus as usize)
                .copied()
                .collect();
            let lease_id = format!("lease_{}", random_hex(16)?);

            let Some(job_mut) = guard.jobs.get_mut(&cand.job_id) else {
                continue;
            };
            job_mut.provider_state = "Claimed".into();
            job_mut.claimed_at = Some(now_rfc.clone());
            job_mut.reason = None;
            job_mut.session_id = Some(req.session_id.clone());
            job_mut.lease_id = Some(lease_id.clone());
            job_mut.assigned_gpu_indices = assigned.clone();
            job_mut.updated_at = now_rfc.clone();
            job_mut.updated_unix = now_unix;
            self.save_jobs_locked(&mut guard)?;

            let mut env_overrides = BTreeMap::new();
            env_overrides.insert("ML_EXP_EXECUTOR_KIND".into(), "agent".into());
            env_overrides.insert("ML_EXP_AGENT_EXECUTOR".into(), executor_id.clone());
            for ds in &shared_datasets {
                let key = format!(
                    "ML_EXP_SHARED_{}",
                    ds.name
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() {
                            c.to_ascii_uppercase()
                        } else {
                            '_'
                        })
                        .collect::<String>()
                );
                env_overrides.insert(key, ds.path.clone());
            }

            return Ok(Some(ClaimedJob {
                job_id: cand.job_id,
                lease_id,
                project: cand.project,
                run_id: cand.run_id,
                attempt_id: cand.attempt_id,
                runtime_name: pkg_info.runtime_name,
                assigned_gpu_indices: assigned,
                gpus: cand.gpus,
                cpus: cand.cpus,
                memory_gb: cand.memory_gb,
                max_time_seconds: cand.max_time_seconds,
                drain_grace_seconds: pkg_info.drain_grace_seconds,
                package_url: pkg_info.package_url,
                package_token: pkg_info.package_token,
                package_sha256: pkg_info.package_sha256,
                env_overrides,
            }));
        }

        Ok(None)
    }

    /// Check whether `executor` has any online session and whether at least one
    /// supports ephemeral `ml-exp exec` (`v0.27.0+`).
    pub fn exec_online_status(&self, executor: &str) -> (bool, bool) {
        let (now_unix, now_rfc) = now_utc();
        let Ok(mut guard) = self.state.lock() else {
            return (false, false);
        };
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        let mut any_online = false;
        let mut any_exec = false;
        for s in guard.sessions.values() {
            if s.executor_id == executor && !s.force_disconnect && !s.draining {
                any_online = true;
                if s.supports_exec || version_supports_exec(&s.agent_version) {
                    any_exec = true;
                }
            }
        }
        (any_online, any_exec)
    }

    pub fn exec_with_code_online_status(&self, executor: &str) -> bool {
        let (now_unix, now_rfc) = now_utc();
        let Ok(mut guard) = self.state.lock() else {
            return false;
        };
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        guard.sessions.values().any(|s| {
            s.executor_id == executor
                && !s.force_disconnect
                && !s.draining
                && version_at_least(&s.agent_version, 0, 31)
        })
    }

    pub fn exec_code_source(&self, exec_id: &str) -> Option<String> {
        let guard = self.state.lock().ok()?;
        guard
            .execs
            .get(exec_id)
            .and_then(|e| e.code_source_id.clone())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_exec(
        &self,
        exec_id: String,
        executor: String,
        runtime_name: String,
        gpus: u32,
        cpus: u32,
        memory_gb: u32,
        max_time_seconds: u64,
        command: Vec<String>,
        script: Option<String>,
        mounted_runs: BTreeMap<String, String>,
        env: BTreeMap<String, String>,
        code_grant: Option<(String, String, String)>,
    ) -> cloud::Result<()> {
        let (now_unix, _) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        // Prune oldest terminal execs to stay strictly bounded in memory.
        let terminal_count = guard.execs.values().filter(|e| e.is_terminal()).count();
        if terminal_count >= MAX_RETAINED_AGENT_EXECS {
            let mut old: Vec<(i64, String)> = guard
                .execs
                .values()
                .filter(|e| e.is_terminal())
                .map(|e| (e.updated_unix, e.exec_id.clone()))
                .collect();
            old.sort_by_key(|(ts, _)| *ts);
            let drop_n = terminal_count.saturating_sub(MAX_RETAINED_AGENT_EXECS - 1);
            for (_, id) in old.into_iter().take(drop_n) {
                guard.execs.remove(&id);
            }
        }
        let (code_source_id, code_url, code_token) = match code_grant {
            Some((sid, url, tok)) => (Some(sid), Some(url), Some(tok)),
            None => (None, None, None),
        };
        guard.execs.insert(
            exec_id.clone(),
            AgentExecRecord {
                exec_id,
                executor: executor.clone(),
                runtime_name,
                gpus,
                cpus,
                memory_gb,
                max_time_seconds,
                command,
                script,
                mounted_runs,
                env,
                code_source_id,
                code_url,
                code_token,
                state: "QUEUED".into(),
                exit_code: None,
                logs: Vec::new(),
                log_bytes: 0,
                session_id: None,
                lease_id: None,
                created_unix: now_unix,
                updated_unix: now_unix,
            },
        );
        drop(guard);
        self.wake(&executor);
        Ok(())
    }

    pub fn try_claim_exec(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
    ) -> cloud::Result<Option<ClaimedExec>> {
        if !req.supports_exec {
            return Ok(None);
        }
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        if guard.stopping {
            return Ok(None);
        }
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        let Some(sess) = guard.sessions.get_mut(&req.session_id) else {
            return Err(agent_err(404, "AGENT_SESSION_NOT_FOUND"));
        };
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        if sess.force_disconnect {
            return Err(agent_err(409, "AGENT_SESSION_DISCONNECTED"));
        }
        sess.last_heartbeat_unix = now_unix;
        sess.last_heartbeat_at = now_rfc;
        sess.disk_avail_bytes = req.disk_avail_bytes;
        sess.supports_exec = true;
        if sess.draining {
            return Ok(None);
        }
        let executor_id = sess.executor_id.clone();

        let next_id = guard
            .execs
            .values()
            .filter(|e| {
                e.executor == executor_id
                    && e.state == "QUEUED"
                    && (e.gpus == 0 || req.free_gpu_indices.len() >= e.gpus as usize)
            })
            .min_by_key(|e| (e.created_unix, e.exec_id.clone()))
            .map(|e| e.exec_id.clone());
        let Some(exec_id) = next_id else {
            return Ok(None);
        };
        let lease_id = format!("lease_{}", random_hex(16)?);
        let Some(ex) = guard.execs.get_mut(&exec_id) else {
            return Ok(None);
        };
        ex.state = "STARTING".into();
        ex.session_id = Some(req.session_id.clone());
        ex.lease_id = Some(lease_id.clone());
        ex.updated_unix = now_unix;
        let assigned_gpu_indices: Vec<u32> = if ex.gpus > 0 {
            req.free_gpu_indices
                .iter()
                .copied()
                .take(ex.gpus as usize)
                .collect()
        } else {
            Vec::new()
        };
        let mut env = ex.env.clone();
        if !assigned_gpu_indices.is_empty() && !env.contains_key("CUDA_VISIBLE_DEVICES") {
            let cuda_csv = assigned_gpu_indices
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            env.insert("CUDA_VISIBLE_DEVICES".into(), cuda_csv);
        }
        Ok(Some(ClaimedExec {
            exec_id: ex.exec_id.clone(),
            lease_id,
            runtime_name: ex.runtime_name.clone(),
            gpus: ex.gpus,
            assigned_gpu_indices,
            cpus: ex.cpus,
            memory_gb: ex.memory_gb,
            max_time_seconds: ex.max_time_seconds,
            command: ex.command.clone(),
            script: ex.script.clone(),
            mounted_runs: ex.mounted_runs.clone(),
            env,
            code_source_id: ex.code_source_id.clone(),
            code_url: ex.code_url.clone(),
            code_token: ex.code_token.clone(),
        }))
    }

    pub fn report_exec_state(
        &self,
        auth: &AuthorizedToken,
        exec_id: &str,
        req: ExecStateReport,
    ) -> cloud::Result<ExecStateResponse> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        if let Some(sess) = guard.sessions.get_mut(&req.session_id) {
            if sess.token_id != auth.token_id {
                return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
            }
            sess.last_heartbeat_unix = now_unix;
            sess.last_heartbeat_at = now_rfc;
        }
        let Some(ex) = guard.execs.get_mut(exec_id) else {
            return Err(agent_err(404, "EXEC_NOT_FOUND"));
        };
        if !auth.allows_executor(&ex.executor) {
            return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
        }
        if ex.lease_id.as_deref() != Some(req.lease_id.as_str()) {
            return Err(agent_err(409, "STALE_LEASE"));
        }
        let mapped = match req.state {
            AgentJobState::Requeued => "QUEUED",
            AgentJobState::Starting => "STARTING",
            AgentJobState::Running => "RUNNING",
            AgentJobState::Succeeded => "SUCCEEDED",
            AgentJobState::Failed | AgentJobState::Preempted => "FAILED",
            AgentJobState::Cancelled => "CANCELLED",
            AgentJobState::Timeout => "TIMEOUT",
        };
        if req.replace_logs {
            ex.logs.clear();
            ex.log_bytes = 0;
        }
        for line in req.log_lines {
            let line_bytes = line.len() + 1;
            if ex.logs.len() >= MAX_EXEC_LOG_LINES || ex.log_bytes + line_bytes > MAX_EXEC_LOG_BYTES
            {
                if ex.logs.len() >= MAX_EXEC_LOG_LINES && !ex.logs.is_empty() {
                    let removed = ex.logs.remove(0);
                    ex.log_bytes = ex.log_bytes.saturating_sub(removed.len() + 1);
                } else {
                    continue;
                }
            }
            ex.log_bytes += line_bytes;
            ex.logs.push(line);
        }
        if !ex.is_terminal() {
            ex.state = mapped.to_owned();
            if req.exit_code.is_some() {
                ex.exit_code = req.exit_code;
            } else if ex.is_terminal() && ex.exit_code.is_none() {
                ex.exit_code = Some(if ex.state == "SUCCEEDED" { 0 } else { 1 });
            }
        }
        ex.updated_unix = now_unix;
        Ok(ExecStateResponse {
            ok: true,
            exec_id: ex.exec_id.clone(),
            state: ex.state.clone(),
        })
    }

    pub fn get_exec(&self, exec_id: &str, max_lines: u32) -> Option<Value> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().ok()?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        let ex = guard.execs.get(exec_id)?;
        let cap = max_lines.clamp(100, MAX_EXEC_LOG_LINES as u32) as usize;
        let skip = ex.logs.len().saturating_sub(cap);
        let logs: Vec<&String> = ex.logs.iter().skip(skip).collect();
        Some(json!({
            "exec_id": ex.exec_id,
            "executor": ex.executor,
            "kind": "agent",
            "state": ex.state,
            "job_id": ex.lease_id,
            "mounted_runs": ex.mounted_runs,
            "logs": logs,
            "exit_code": ex.exit_code,
        }))
    }

    pub fn report_job_state(
        &self,
        auth: &AuthorizedToken,
        job_id: &str,
        req: JobStateReport,
    ) -> cloud::Result<JobStateResponse> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        if let Some(sess) = guard.sessions.get_mut(&req.session_id) {
            if sess.token_id != auth.token_id {
                return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
            }
            sess.last_heartbeat_unix = now_unix;
            sess.last_heartbeat_at = now_rfc.clone();
        }

        let Some(job) = guard.jobs.get_mut(job_id) else {
            return Err(agent_err(404, "AGENT_JOB_NOT_FOUND"));
        };
        if !auth.allows_executor(&job.executor) {
            return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
        }
        if job.lease_id.as_deref() != Some(req.lease_id.as_str()) {
            return Err(agent_err(409, "STALE_LEASE"));
        }
        let target_state = req.state.provider_state();
        if job.is_terminal() {
            if job.provider_state == target_state {
                return Ok(JobStateResponse {
                    ok: true,
                    job_id: job.job_id.clone(),
                    provider_state: job.provider_state.clone(),
                });
            }
            return Err(agent_err(409, "JOB_ALREADY_TERMINAL"));
        }
        if req.state == AgentJobState::Requeued {
            if job.worker_receipt_delivered {
                return Err(agent_err(409, "JOB_ALREADY_STARTED"));
            }
            if job.cancel_requested {
                job.provider_state = AgentJobState::Cancelled.provider_state().into();
            } else {
                job.provider_state = "QueuedForAgent".into();
                job.claimed_at = None;
                job.session_id = None;
                job.lease_id = None;
                job.assigned_gpu_indices.clear();
            }
            if req.reason.is_some() {
                job.reason = req.reason;
            }
            job.updated_at = now_rfc;
            job.updated_unix = now_unix;
            let executor = job.executor.clone();
            let out = JobStateResponse {
                ok: true,
                job_id: job.job_id.clone(),
                provider_state: job.provider_state.clone(),
            };
            self.save_jobs_locked(&mut guard)?;
            drop(guard);
            self.wake(&executor);
            return Ok(out);
        }
        // If server requested cancellation and agent exits cleanly/non-zero during stop, record Cancelled.
        let effective = if job.cancel_requested && req.state.is_terminal() {
            AgentJobState::Cancelled.provider_state()
        } else {
            target_state
        };
        job.provider_state = effective.to_owned();
        if req.exit_code.is_some() {
            job.exit_code = req.exit_code;
        }
        if req.reason.is_some() {
            job.reason = req.reason;
        }
        job.worker_receipt_delivered = job.worker_receipt_delivered || req.worker_receipt_delivered;
        job.updated_at = now_rfc;
        job.updated_unix = now_unix;
        let executor = job.executor.clone();
        let out = JobStateResponse {
            ok: true,
            job_id: job.job_id.clone(),
            provider_state: job.provider_state.clone(),
        };
        self.save_jobs_locked(&mut guard)?;
        drop(guard);
        if req.state.is_terminal() {
            self.wake(&executor);
        }
        Ok(out)
    }

    // ---- Capacity, Catalogue & Admin Views ----

    pub fn executor_snapshot(&self, executor: &str) -> ExecutorSnapshot {
        let (now_unix, now_rfc) = now_utc();
        let Ok(mut guard) = self.state.lock() else {
            return ExecutorSnapshot {
                claim_blocker: None,
                online: false,
                draining: false,
                session_count: 0,
                total_gpus: 0,
                free_gpus: 0,
                allocated_gpus: 0,
                external_busy_gpus: 0,
                total_cpus: 0,
                total_memory_gb: 0,
                disk_avail_bytes: None,
                disk_total_bytes: None,
                last_heartbeat_at: None,
                min_seconds_until_deadline: None,
                gpu_models: Vec::new(),
                runtimes: Vec::new(),
                shared_datasets: Vec::new(),
                queued_jobs: 0,
                running_jobs: 0,
                sessions_view: Vec::new(),
                autoscale_ready: false,
                provisioner: None,
            };
        };
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let draining = guard.executors.get(executor).is_some_and(|e| e.draining);
        let known_rt_names = guard
            .executors
            .get(executor)
            .map(|e| e.known_runtime_names.clone())
            .unwrap_or_else(|| vec!["host".into()]);
        let known_shared_ds = guard
            .executors
            .get(executor)
            .map(|e| e.known_shared_datasets.clone())
            .unwrap_or_default();
        let sessions: Vec<&LiveSession> = guard
            .sessions
            .values()
            .filter(|s| s.executor_id == executor && !s.force_disconnect)
            .collect();

        let mut total_gpus = 0u64;
        let mut free_gpus = 0u64;
        let mut allocated_gpus = 0u64;
        let mut external_busy_gpus = 0u64;
        let mut total_cpus = 0u64;
        let mut total_mem_mb = 0u64;
        let mut disk_avail: Option<u64> = None;
        let mut disk_total: Option<u64> = None;
        let mut latest_hb: Option<String> = None;
        let mut min_deadline: Option<u64> = None;
        let mut gpu_models = Vec::new();
        let mut runtimes: Vec<AgentRuntimeSpec> = Vec::new();
        let mut shared_datasets: Vec<SharedDataset> = Vec::new();
        let mut sessions_view = Vec::new();

        for s in &sessions {
            total_gpus += s.gpus.len() as u64;
            if !s.draining {
                free_gpus += s.free_gpu_count();
            }
            allocated_gpus += s.leased_gpu_count();
            external_busy_gpus += s.external_busy_gpu_count();
            total_cpus += u64::from(s.cpu_count);
            total_mem_mb += s.memory_total_mb;
            disk_avail =
                Some(disk_avail.map_or(s.disk_avail_bytes, |cur| cur.max(s.disk_avail_bytes)));
            disk_total =
                Some(disk_total.map_or(s.disk_total_bytes, |cur| cur.max(s.disk_total_bytes)));
            if latest_hb
                .as_deref()
                .is_none_or(|prev| s.last_heartbeat_at.as_str() > prev)
            {
                latest_hb = Some(s.last_heartbeat_at.clone());
            }
            let remaining = s
                .session_deadline_unix
                .map(|d| d.saturating_sub(now_unix).max(0) as u64);
            if let Some(rem) = remaining {
                min_deadline = Some(min_deadline.map_or(rem, |cur| cur.min(rem)));
            }
            for g in &s.gpus {
                if !gpu_models.contains(&g.name) {
                    gpu_models.push(g.name.clone());
                }
            }
            for rt in &s.runtimes {
                if !runtimes.iter().any(|x| x.name == rt.name) {
                    runtimes.push(rt.clone());
                }
            }
            for ds in &s.shared_datasets {
                if !shared_datasets.iter().any(|x| x.name == ds.name) {
                    shared_datasets.push(ds.clone());
                }
            }
            let active_jobs: Vec<String> = guard
                .jobs
                .values()
                .filter(|j| {
                    !j.is_terminal() && j.session_id.as_deref() == Some(s.session_id.as_str())
                })
                .map(|j| format!("{}/{}", j.project, j.run_id))
                .collect();
            sessions_view.push(json!({
                "session_id": s.session_id,
                "hostname": s.hostname,
                "agent_version": s.agent_version,
                "sdk_ready": !s.draining && !s.force_disconnect && supports_training_claim(&s.agent_version),
                "worker_sha256": s.worker_sha256,
                "work_root": s.work_root,
                "ephemeral": s.ephemeral,
                "draining": s.draining,
                "gpus": s.gpus,
                "gpu_heartbeats": s.gpu_heartbeats,
                "free_gpus": s.free_gpu_count(),
                "external_busy_gpus": s.external_busy_gpu_count(),
                "cpu_count": s.cpu_count,
                "memory_total_mb": s.memory_total_mb,
                "disk_avail_bytes": s.disk_avail_bytes,
                "disk_total_bytes": s.disk_total_bytes,
                "registered_at": s.registered_at,
                "last_heartbeat_at": s.last_heartbeat_at,
                "uptime_secs": s.uptime_secs,
                "seconds_until_deadline": remaining,
                "active_jobs": active_jobs,
                "labels": s.labels,
            }));
        }

        // Always advertise known prebuilt runtimes (including default "host") even while offline.
        for name in known_rt_names {
            if !runtimes.iter().any(|r| r.name == name) {
                runtimes.push(AgentRuntimeSpec {
                    default: name == "host",
                    name,
                    python: "python3".into(),
                    python_version: None,
                    torch_version: None,
                    cuda_version: None,
                });
            }
        }
        if !runtimes.iter().any(|r| r.default) {
            if let Some(first) = runtimes.first_mut() {
                first.default = true;
            }
        }
        for ds in known_shared_ds {
            if !shared_datasets.iter().any(|x| x.name == ds.name) {
                shared_datasets.push(ds);
            }
        }

        let mut queued_jobs = 0usize;
        let mut running_jobs = 0usize;
        for j in guard.jobs.values() {
            if j.executor != executor || j.is_terminal() {
                continue;
            }
            if j.provider_state == "QueuedForAgent" {
                queued_jobs += 1;
            } else {
                running_jobs += 1;
            }
        }

        let provisioner = guard
            .provisioners
            .get(executor)
            .filter(|p| p.expires_unix > now_unix)
            .map(|p| {
                json!({
                    "provider": p.provider,
                    "balance_cu": p.balance_cu,
                    "usage_rate_hr": p.usage_rate_hr,
                    "balance_usd": p.balance_usd,
                    "price_per_hr_usd": p.price_per_hr_usd,
                    "active_vms": p.active_vms,
                    "max_vms": p.max_vms,
                    "updated_at": p.updated_at,
                })
            });
        let autoscale_ready = provisioner.is_some();

        ExecutorSnapshot {
            online: !sessions.is_empty(),
            claim_blocker: guard.claim_blocker(executor).map(|(_, reason)| reason),
            draining,
            session_count: sessions.len(),
            total_gpus,
            free_gpus,
            allocated_gpus,
            external_busy_gpus,
            total_cpus,
            total_memory_gb: total_mem_mb / 1024,
            disk_avail_bytes: disk_avail,
            disk_total_bytes: disk_total,
            last_heartbeat_at: latest_hb,
            min_seconds_until_deadline: min_deadline,
            gpu_models,
            runtimes,
            shared_datasets,
            queued_jobs,
            running_jobs,
            sessions_view,
            autoscale_ready,
            provisioner,
        }
    }

    pub fn resolve_runtime(
        &self,
        executor: &str,
        runtime_id: &str,
        worker_sha256: Option<&str>,
    ) -> Option<ml_exp_core::cloud::run::Runtime> {
        let snap = self.executor_snapshot(executor);
        for rt in &snap.runtimes {
            if let Ok(built) =
                agent::prebuilt_runtime(executor, &rt.name, worker_sha256, rt.default)
            {
                if built.runtime_id == runtime_id {
                    return Some(built);
                }
            }
        }
        // Fallback: always accept canonical "host" runtime for any agent executor.
        if let Ok(host) = agent::prebuilt_runtime(executor, "host", worker_sha256, true) {
            if host.runtime_id == runtime_id {
                return Some(host);
            }
        }
        None
    }

    pub fn prebuilt_runtimes(
        &self,
        executor: &str,
        worker_sha256: Option<&str>,
    ) -> Vec<ml_exp_core::cloud::run::Runtime> {
        let snap = self.executor_snapshot(executor);
        let mut out = Vec::new();
        for rt in &snap.runtimes {
            if let Ok(built) =
                agent::prebuilt_runtime(executor, &rt.name, worker_sha256, rt.default)
            {
                out.push(built);
            }
        }
        if out.is_empty() {
            if let Ok(host) = agent::prebuilt_runtime(executor, "host", worker_sha256, true) {
                out.push(host);
            }
        }
        out
    }

    pub fn list_agents_view(&self) -> Value {
        let executors: Vec<SavedAgentExecutor> = self.saved_executors();
        let mut items = Vec::with_capacity(executors.len());
        for saved in executors {
            let ex = &saved.profile.executor;
            let snap = self.executor_snapshot(ex);
            items.push(json!({
                "executor_id": ex,
                "hidden_by_default": snap.idle_offline(),
                "online": snap.online,
                "draining": snap.draining,
                "ephemeral": saved.profile.ephemeral,
                "work_root": saved.profile.work_root,
                "require_gpu_model": saved.profile.require_gpu_model,
                "max_sessions": saved.profile.max_sessions,
                "session_count": snap.session_count,
                "total_gpus": snap.total_gpus,
                "free_gpus": snap.free_gpus,
                "allocated_gpus": snap.allocated_gpus,
                "external_busy_gpus": snap.external_busy_gpus,
                "gpu_models": snap.gpu_models,
                "disk_avail_bytes": snap.disk_avail_bytes,
                "disk_total_bytes": snap.disk_total_bytes,
                "min_seconds_until_deadline": snap.min_seconds_until_deadline,
                "queued_jobs": snap.queued_jobs,
                "running_jobs": snap.running_jobs,
                "last_heartbeat_at": snap.last_heartbeat_at,
                "autoscale_ready": snap.autoscale_ready,
                "provisioner": snap.provisioner,
                "sessions": snap.sessions_view,
                "created_at": saved.created_at,
            }));
        }
        json!({ "agents": items })
    }

    pub fn provisioner_heartbeat(
        &self,
        req: ProvisionerHeartbeatRequest,
        existing_non_agent_executor: impl Fn(&str) -> bool,
    ) -> cloud::Result<(ProvisionerHeartbeatResponse, Vec<agent::Profile>)> {
        if req.provider.trim().is_empty()
            || req.provider.len() > 64
            || req.executors.is_empty()
            || req.executors.len() > 32
        {
            return Err(agent_err(422, "INVALID_PROVISIONER_HEARTBEAT"));
        }
        let (now_unix, now_rfc) = now_utc();
        let ttl = req.ttl_secs.clamp(15, 300) as i64;
        let expires_unix = now_unix + ttl;
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let mut enrolled_executors = Vec::with_capacity(req.executors.len());
        let mut created_profiles = Vec::new();
        let mut executors_dirty = false;

        for raw_ex in &req.executors {
            let ex = raw_ex.trim();
            ml_exp_core::identity::validate_id(ex)
                .map_err(why!(agent_err(422, "INVALID_AGENT_EXECUTOR")))?;
            if existing_non_agent_executor(ex) {
                return Err(agent_err(409, "EXECUTOR_ALREADY_EXISTS"));
            }
            if !guard.executors.contains_key(ex) {
                // Inherit template from any active matching prefix token (e.g. `colab-*`),
                // or synthesize a standard ephemeral agent profile.
                let matched_tpl = guard
                    .tokens
                    .iter()
                    .find(|t| {
                        t.revoked_at.is_none()
                            && t.executor_prefix
                                .as_deref()
                                .is_some_and(|p| ex.starts_with(p))
                    })
                    .map(|t| t.template.clone())
                    .unwrap_or_else(|| AgentExecutorTemplate {
                        work_root: req
                            .work_root
                            .clone()
                            .unwrap_or_else(|| "/content/ml-exp".into()),
                        max_gpus: 1,
                        max_cpus: 16,
                        max_memory_gb: 128,
                        max_walltime_seconds: agent::DEFAULT_MAX_WALLTIME_SECONDS,
                        ephemeral: true,
                        require_gpu_model: None,
                        max_sessions: 4,
                        lease_ttl_secs: agent::DEFAULT_LEASE_TTL_SECS,
                    });
                let profile = matched_tpl.to_profile(ex)?;
                guard.executors.insert(
                    ex.to_owned(),
                    SavedAgentExecutor {
                        profile: profile.clone(),
                        draining: false,
                        known_runtime_names: vec!["host".into()],
                        known_shared_datasets: Vec::new(),
                        created_at: now_rfc.clone(),
                    },
                );
                created_profiles.push(profile);
                executors_dirty = true;
            }
            guard.provisioners.insert(
                ex.to_owned(),
                ProvisionerLease {
                    provider: req.provider.trim().to_owned(),
                    balance_cu: req.balance_cu,
                    usage_rate_hr: req.usage_rate_hr,
                    balance_usd: req.balance_usd,
                    price_per_hr_usd: req.price_per_hr_usd,
                    active_vms: req.active_vms,
                    max_vms: req.max_vms.max(1),
                    expires_unix,
                    updated_at: now_rfc.clone(),
                },
            );
            enrolled_executors.push(ex.to_owned());
        }
        if executors_dirty {
            self.save_executors_locked(&guard)?;
        }
        Ok((
            ProvisionerHeartbeatResponse {
                ok: true,
                enrolled_executors,
                expires_at_unix: expires_unix,
            },
            created_profiles,
        ))
    }

    pub(super) fn attempt_timing(&self, job: &Job) -> Option<Value> {
        let id = agent::Profile::job_id_for(&job.submission_token).ok()?;
        let guard = self.state.lock().ok()?;
        let stored = guard.jobs.get(&id)?;
        if stored.project != job.project
            || stored.run_id != job.run_id
            || stored.attempt_id != job.attempt_id
            || stored.submission_token != job.submission_token
        {
            return None;
        }
        let reason = stored
            .reason
            .as_deref()
            .filter(|_| stored.is_terminal())
            .map(|r| {
                experiment_redact::redact_lines(r)
                    .chars()
                    .filter(|c| !c.is_control())
                    .take(256)
                    .collect::<String>()
            });
        Some(
            json!({"enqueued_at":stored.enqueued_at,"claimed_at":stored.claimed_at,"reason":reason}),
        )
    }

    fn job_row_locked(state: &BrokerState, job: &AgentJobRecord) -> Value {
        let mut row = json!({
            "job_id": job.job_id,
            "executor": job.executor,
            "project": job.project,
            "run_id": job.run_id,
            "attempt_id": job.attempt_id,
            "submission_token": job.submission_token,
            "provider_state": job.provider_state,
            "enqueued_at": job.enqueued_at,
            "updated_at": job.updated_at,
            "exit_code": job.exit_code,
            "reason": job.reason,
        });
        if job.provider_state == "QueuedForAgent" {
            let online = state
                .sessions
                .values()
                .any(|s| s.executor_id == job.executor && !s.force_disconnect);
            let (code, reason) = if !online {
                (
                    "AGENT_OFFLINE",
                    format!(
                        "no active agent session connected for '{}'; waiting for agent to join",
                        job.executor
                    ),
                )
            } else if let Some(blocker) = state.claim_blocker(&job.executor) {
                blocker
            } else {
                (
                    "AGENT_BUSY",
                    format!(
                        "waiting for {} free GPU(s) on agent '{}'",
                        job.gpus, job.executor
                    ),
                )
            };
            let pos = 1 + state
                .jobs
                .values()
                .filter(|other| other.queued_for(&job.executor) && other.queue_order(job).is_lt())
                .count();
            row["queue_code"] = json!(code);
            row["queue_reason"] = json!(reason);
            row["queue_position"] = json!(pos);
        }
        row
    }
}

/// In-process `Transport` implementation bridging `cloud::Adapter` / `Outbox`
/// directly to `AgentBroker`'s durable queue with zero network hops.
impl Transport for AgentBroker {
    fn request(&self, request: &Request, _cancelled: &AtomicBool) -> cloud::Result<Value> {
        let domain::Endpoint::Agent { executor } = &request.endpoint else {
            return Err(cloud::Error::configuration());
        };
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        match (request.method, request.action.as_str()) {
            (Method::Post, "CreateAgentJob") => {
                let body = request
                    .body
                    .as_ref()
                    .ok_or_else(cloud::Error::configuration)?;
                let job: Job = serde_json::from_value(body["job"].clone())
                    .map_err(why!(cloud::Error::configuration()))?;
                let job_id = agent::Profile::job_id_for(&job.submission_token)
                    .map_err(why!(cloud::Error::configuration()))?;
                if !guard.jobs.contains_key(&job_id) {
                    guard.jobs.insert(
                        job_id.clone(),
                        AgentJobRecord {
                            job_id: job_id.clone(),
                            executor: executor.clone(),
                            project: job.project,
                            run_id: job.run_id,
                            attempt_id: job.attempt_id,
                            submission_token: job.submission_token,
                            gpus: job.gpus,
                            cpus: job.cpus,
                            memory_gb: job.memory_gb,
                            max_time_seconds: job.max_time_seconds,
                            priority: job.priority,
                            provider_state: "QueuedForAgent".into(),
                            enqueued_at: now_rfc.clone(),
                            claimed_at: None,
                            updated_at: now_rfc,
                            updated_unix: now_unix,
                            session_id: None,
                            lease_id: None,
                            assigned_gpu_indices: Vec::new(),
                            cancel_requested: false,
                            drain_requested: false,
                            exit_code: None,
                            reason: None,
                            worker_receipt_delivered: false,
                        },
                    );
                    self.save_jobs_locked(&mut guard)?;
                    drop(guard);
                    self.wake(executor);
                }
                Ok(json!({ "job_id": job_id }))
            }
            (Method::Get, "GetAgentJob") => {
                let job_id = request
                    .path
                    .strip_prefix("/jobs/")
                    .ok_or_else(cloud::Error::configuration)?;
                let job = guard
                    .jobs
                    .get(job_id)
                    .ok_or_else(|| agent_err(404, "AGENT_JOB_NOT_FOUND"))?;
                if job.executor != *executor {
                    return Err(cloud::Error::evidence());
                }
                Ok(Self::job_row_locked(&guard, job))
            }
            (Method::Get, "ListAgentJobs") => {
                let token = request
                    .query
                    .get("submission_token")
                    .ok_or_else(cloud::Error::configuration)?;
                let rows: Vec<Value> = guard
                    .jobs
                    .values()
                    .filter(|j| j.executor == *executor && j.submission_token == *token)
                    .map(|j| Self::job_row_locked(&guard, j))
                    .collect();
                Ok(json!({ "jobs": rows }))
            }
            (Method::Post, "StopAgentJob") => {
                let job_id = request
                    .path
                    .strip_prefix("/jobs/")
                    .and_then(|s| s.strip_suffix("/stop"))
                    .ok_or_else(cloud::Error::configuration)?;
                let Some(job) = guard.jobs.get_mut(job_id) else {
                    return Err(agent_err(404, "AGENT_JOB_NOT_FOUND"));
                };
                if job.executor != *executor {
                    return Err(cloud::Error::evidence());
                }
                if !job.is_terminal() {
                    job.cancel_requested = true;
                    if job.provider_state == "QueuedForAgent" {
                        job.provider_state = "Cancelled".into();
                        job.reason = Some("cancelled before agent claim".into());
                    }
                    job.updated_at = now_rfc;
                    job.updated_unix = now_unix;
                    self.save_jobs_locked(&mut guard)?;
                }
                let exec_id = executor.clone();
                drop(guard);
                self.wake(&exec_id);
                Ok(json!({ "ok": true }))
            }
            _ => Err(cloud::Error::configuration()),
        }
    }
}

/// Build an immutable `cloud::service::Definition` for an `agent::Profile`.
pub(super) fn definition_for_profile(
    profile: &agent::Profile,
    worker_sha256: Option<&str>,
) -> cloud::Result<Definition> {
    let run_root = format!("{}/runs", profile.work_root);
    let data_root = format!("{}/datasets", profile.work_root);
    let host_rt = agent::prebuilt_runtime(&profile.executor, "host", worker_sha256, true)
        .map_err(why!(cloud::Error::configuration()))?;
    let mut runtimes = BTreeMap::new();
    runtimes.insert(host_rt.runtime_id.clone(), host_rt);
    let def = Definition {
        executor: profile.executor.clone(),
        profile: Profile::Agent(profile.clone()),
        run_root,
        credentials_file: None,
        registry_auth_file: None,
        runtimes,
        data_root: Some(data_root),
        datasets: Vec::new(),
        imports: Vec::new(),
        collector: None,
        oss_import_image: None,
        result_job: Default::default(),
        allocation: Default::default(),
        self_user_id: None,
        self_guaranteed_gpu_cap: None,
        self_cpu_cap: None,
        shared_datasets: Vec::new(),
        timeout_seconds: 30,
    };
    def.validate()?;
    Ok(def)
}

// ---- Service Facade Methods for Agent Broker ----

impl Service {
    pub fn agent_broker(&self) -> &Arc<AgentBroker> {
        &self.agent_broker
    }

    pub fn reap_agent_leases(&self) {
        self.agent_broker.reap_expired();
    }

    pub(super) fn register_dynamic_agent_backend(
        &self,
        profile: &agent::Profile,
    ) -> cloud::Result<()> {
        let worker_sha = self.builds.as_ref().map(|b| b.worker_sha256.as_str());
        let def = definition_for_profile(profile, worker_sha)?;
        let adapter = Adapter::new(def.profile.clone(), self.agent_broker.clone() as Shared)?;
        let mut guard = self
            .backends
            .write()
            .map_err(|_| cloud::Error::evidence())?;
        guard.entry(def.executor.clone()).or_insert_with(|| {
            Arc::new(Backend {
                definition: def,
                adapter,
                collector: None,
            })
        });
        Ok(())
    }

    pub fn agent_create_token(&self, req: CreateAgentTokenRequest) -> cloud::Result<Value> {
        let (view, maybe_profile) = self.agent_broker.create_token(req, |ex| {
            self.backend(ex)
                .ok()
                .is_some_and(|b| !b.adapter.profile.is_agent())
        })?;
        if let Some(profile) = maybe_profile {
            self.register_dynamic_agent_backend(&profile)?;
        }
        Ok(view)
    }

    pub fn agent_list_tokens(&self) -> cloud::Result<Value> {
        self.agent_broker.list_tokens()
    }

    pub fn agent_revoke_token(&self, token_id: &str) -> cloud::Result<Value> {
        self.agent_broker.revoke_token(token_id)
    }

    pub fn agent_list(&self) -> Value {
        self.agent_broker.list_agents_view()
    }

    pub fn agent_set_draining(&self, executor: &str, draining: bool) -> cloud::Result<Value> {
        self.agent_broker.set_executor_draining(executor, draining)
    }

    pub fn agent_request_upgrade(&self, executor: &str) -> cloud::Result<Value> {
        let expected_worker = self.builds.as_ref().map(|b| b.worker_sha256.clone());
        self.agent_broker
            .request_executor_upgrade(executor, expected_worker)
    }

    pub fn agent_provisioner_heartbeat(
        &self,
        req: ProvisionerHeartbeatRequest,
    ) -> cloud::Result<ProvisionerHeartbeatResponse> {
        let (resp, new_profiles) = self.agent_broker.provisioner_heartbeat(req, |ex| {
            self.backend(ex)
                .ok()
                .is_some_and(|b| !b.adapter.profile.is_agent())
        })?;
        for profile in &new_profiles {
            self.register_dynamic_agent_backend(profile)?;
        }
        Ok(resp)
    }

    pub fn agent_authenticate(&self, bearer: &str) -> cloud::Result<AuthorizedToken> {
        self.agent_broker.authenticate_token(bearer)
    }

    pub fn agent_register(
        &self,
        auth: &AuthorizedToken,
        req: RegisterRequest,
    ) -> cloud::Result<RegisterResponse> {
        let expected_worker = self.builds.as_ref().map(|b| b.worker_sha256.clone());
        let (resp, maybe_profile) =
            self.agent_broker
                .register(auth, req, expected_worker, |ex| {
                    self.backend(ex)
                        .ok()
                        .is_some_and(|b| !b.adapter.profile.is_agent())
                })?;
        if let Some(profile) = maybe_profile {
            self.register_dynamic_agent_backend(&profile)?;
        }
        Ok(resp)
    }

    pub fn agent_heartbeat(
        &self,
        auth: &AuthorizedToken,
        req: HeartbeatRequest,
    ) -> cloud::Result<HeartbeatResponse> {
        let expected_worker = self.builds.as_ref().map(|b| b.worker_sha256.clone());
        self.agent_broker.heartbeat(auth, req, expected_worker)
    }

    pub fn agent_claim_once(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
    ) -> cloud::Result<Option<ClaimedJob>> {
        self.agent_broker.try_claim(auth, req, |job| {
            let prepared = self
                .saved_attempt(&job.project, &job.run_id, &job.attempt_id)?
                .ok_or_else(cloud::Error::evidence)?;
            let pkg = prepared
                .execution
                .package()
                .map_err(why!(cloud::Error::evidence()))?;
            let package_bytes = serde_json::to_vec(
                &serde_json::to_value(&pkg).map_err(why!(cloud::Error::evidence()))?,
            )
            .map_err(why!(cloud::Error::evidence()))?;
            let package_sha256 = helper::sha256_bytes(&package_bytes);
            let drain_grace_seconds = pkg
                .manifest
                .environment
                .get("ML_EXP_DRAIN_GRACE_SECONDS")
                .and_then(|s| s.parse::<u64>().ok());
            // Derive runtime name from sentinel image `agent/<name>@sha256:...` or default "host".
            let runtime_name = prepared
                .execution
                .job
                .image
                .strip_prefix("agent/")
                .and_then(|rest| rest.split_once('@'))
                .map(|(n, _)| n.to_owned())
                .unwrap_or_else(|| "host".into());
            Ok(ClaimPackageInfo {
                runtime_name,
                drain_grace_seconds,
                package_url: format!("{}/package", pkg.channel.url),
                package_token: pkg.channel.token,
                package_sha256,
            })
        })
    }

    pub fn agent_claim_next(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
    ) -> cloud::Result<ClaimResponse> {
        if let Some(exec) = self.agent_broker.try_claim_exec(auth, req)? {
            return Ok(ClaimResponse {
                job: None,
                exec: Some(exec),
            });
        }
        let job = self.agent_claim_once(auth, req)?;
        Ok(ClaimResponse { job, exec: None })
    }

    pub fn agent_report_exec_state(
        &self,
        auth: &AuthorizedToken,
        exec_id: &str,
        req: ExecStateReport,
    ) -> cloud::Result<ExecStateResponse> {
        self.agent_broker.report_exec_state(auth, exec_id, req)
    }

    pub fn agent_report_state(
        &self,
        auth: &AuthorizedToken,
        job_id: &str,
        req: JobStateReport,
    ) -> cloud::Result<JobStateResponse> {
        self.agent_broker.report_job_state(auth, job_id, req)
    }

    pub fn agent_worker_binary(&self) -> cloud::Result<(String, exchange::WorkerContent)> {
        let builds = self
            .builds
            .as_ref()
            .ok_or_else(|| agent_err(404, "AGENT_WORKER_BINARY_UNAVAILABLE"))?;
        let content = self.stored_worker(&builds.worker_sha256)?;
        Ok((builds.worker_sha256.clone(), content))
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    #[test]
    fn queued_job_distinguishes_old_workers_from_draining_and_busy_pools() {
        let mut state = BrokerState::default();
        let job: AgentJobRecord = serde_json::from_value(json!({
            "job_id":"j","executor":"pool","project":"demo","run_id":"trial",
            "attempt_id":"attempt-002","submission_token":"synthetic",
            "gpus":1,"cpus":1,"memory_gb":1,"max_time_seconds":60,"priority":5,
            "provider_state":"QueuedForAgent","enqueued_at":"2026-01-01T00:00:00Z",
            "updated_at":"2026-01-01T00:00:00Z","updated_unix":1767225600
        }))
        .unwrap();
        let row = |state: &BrokerState| AgentBroker::job_row_locked(state, &job);
        let mut session: LiveSession = serde_json::from_value(json!({
            "session_id":"a","executor_id":"pool","token_id":"synthetic","hostname":"host",
            "agent_version":"0.32.0","worker_sha256":"synthetic","work_root":"synthetic",
            "registered_at":"2026-01-01T00:00:00Z","last_heartbeat_at":"2026-01-01T00:00:00Z",
            "last_heartbeat_unix":1767225600
        }))
        .unwrap();
        assert_eq!(row(&state)["queue_code"], "AGENT_OFFLINE");
        state.sessions.insert("a".into(), session.clone());
        assert_eq!(row(&state)["queue_code"], "AGENT_VERSION_REQUIRED");
        session.draining = true;
        state.sessions.insert("a".into(), session.clone());
        let waiting = row(&state);
        assert_eq!(waiting["queue_code"], "AGENT_DRAINING");
        assert!(
            waiting["queue_reason"]
                .as_str()
                .unwrap()
                .contains(">= 0.39.0")
        );
        session.agent_version = "0.39.0".into();
        session.session_id = "b".into();
        state.sessions.insert("b".into(), session.clone());
        assert_eq!(
            row(&state)["queue_reason"],
            "all active agent sessions are draining"
        );
        session.draining = false;
        state.sessions.insert("b".into(), session.clone());
        assert_eq!(row(&state)["queue_code"], "AGENT_BUSY");
        session.force_disconnect = true;
        state.sessions.insert("b".into(), session);
        assert_eq!(row(&state)["queue_reason"], waiting["queue_reason"]);
    }

    #[test]
    fn queue_diagnostics_follow_claim_order_and_session_drain() {
        let mut state = BrokerState::default();
        let stamp = "2026-01-01T00:00:00Z";
        let job: AgentJobRecord = serde_json::from_value(json!({
            "job_id":"b","executor":"pool","project":"demo","run_id":"train",
            "attempt_id":"attempt-001","submission_token":"fixture",
            "gpus":1,"cpus":1,"memory_gb":1,"max_time_seconds":60,"priority":1,
            "provider_state":"QueuedForAgent","enqueued_at":stamp,"updated_at":stamp,"updated_unix":0
        })).unwrap();
        for id in ["a", "b", "c", "high", "early", "cancelled", "foreign"] {
            let mut other = job.clone();
            other.job_id = id.into();
            match id {
                "high" => other.priority = 2,
                "early" => other.enqueued_at = "2025-12-31T23:59:59Z".into(),
                "cancelled" => {
                    other.priority = 2;
                    other.cancel_requested = true;
                }
                "foreign" => {
                    other.priority = 2;
                    other.executor = "another".into();
                }
                _ => {}
            }
            state.jobs.insert(id.into(), other);
        }
        for (id, position) in [("high", 1), ("early", 2), ("a", 3), ("b", 4), ("c", 5)] {
            let row = AgentBroker::job_row_locked(&state, &state.jobs[id]);
            assert_eq!(row["queue_position"], position);
            assert_eq!(row["queue_code"], "AGENT_OFFLINE");
        }
        for (id, draining, expected) in [
            ("one", true, "AGENT_DRAINING"),
            ("two", false, "AGENT_BUSY"),
        ] {
            let session: LiveSession = serde_json::from_value(json!({
                "session_id":id,"executor_id":"pool","token_id":"fixture","hostname":"host",
                "agent_version":"0.41.0","worker_sha256":"worker","work_root":"work",
                "registered_at":stamp,"last_heartbeat_at":stamp,"last_heartbeat_unix":0,
                "draining":draining
            }))
            .unwrap();
            state.sessions.insert(id.into(), session);
            assert_eq!(
                AgentBroker::job_row_locked(&state, &job)["queue_code"],
                expected
            );
        }
    }
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;
    use ml_exp_core::cloud::agent::DEFAULT_LEASE_TTL_SECS;

    #[test]
    fn keep_demand_and_autoscaling_visible_without_a_session() {
        let root = tempfile::tempdir().unwrap();
        let broker = AgentBroker::open(root.path()).unwrap();
        let mut snapshot = broker.executor_snapshot("pool");
        assert!(snapshot.idle_offline());
        snapshot.queued_jobs = 1;
        assert!(!snapshot.idle_offline());
        snapshot.queued_jobs = 0;
        snapshot.running_jobs = 1;
        assert!(!snapshot.idle_offline());
        snapshot.running_jobs = 0;
        snapshot.autoscale_ready = true;
        assert!(!snapshot.idle_offline());
    }

    #[test]
    fn publisher_shutdown_beyond_ttl_does_not_expire_sessions() {
        let root = tempfile::tempdir().unwrap();
        let broker = AgentBroker::open(root.path()).unwrap();
        let (now, stamp) = now_utc();
        let session: LiveSession = serde_json::from_value(json!({
            "session_id":"test", "executor_id":"test", "token_id":"id", "hostname":"host",
            "agent_version":"0.41.0", "worker_sha256":"worker", "work_root":"/work",
            "registered_at":stamp, "last_heartbeat_at":stamp, "last_heartbeat_unix":now
        }))
        .unwrap();
        broker
            .state
            .lock()
            .unwrap()
            .sessions
            .insert("test".into(), session);
        broker.begin_shutdown().unwrap();
        {
            let mut state = broker.state.lock().unwrap();
            broker.reap_expired_locked(&mut state, now + 120, &stamp);
            assert!(state.sessions.contains_key("test"));
        }
        drop(broker);
        let restored = AgentBroker::open(root.path()).unwrap();
        let mut state = restored.state.lock().unwrap();
        assert!(state.sessions.contains_key("test"));
        restored.reap_expired_locked(&mut state, now + DEFAULT_LEASE_TTL_SECS as i64, &stamp);
        assert!(state.sessions.contains_key("test"));
        restored.reap_expired_locked(&mut state, now + DEFAULT_LEASE_TTL_SECS as i64 + 1, &stamp);
        assert!(state.sessions.is_empty());
    }

    #[test]
    fn legacy_persisted_ttl_is_migrated_for_executors_and_tokens() {
        let root = tempfile::tempdir().unwrap();
        let broker = AgentBroker::open(root.path()).unwrap();
        let legacy_profile = json!({
            "executor":"local-5090", "work_root":"/work", "max_gpus":1, "max_cpus":1,
            "max_memory_gb":1, "max_walltime_seconds":60, "ephemeral":false,
            "max_sessions":1, "lease_ttl_secs":LEGACY_DEFAULT_LEASE_TTL_SECS
        });
        let legacy_template = json!({
            "work_root":"/work", "max_gpus":1, "max_cpus":1, "max_memory_gb":1,
            "max_walltime_seconds":60, "ephemeral":false, "max_sessions":1,
            "lease_ttl_secs":LEGACY_DEFAULT_LEASE_TTL_SECS
        });
        broker
            .dir
            .replace_regular(
                OsStr::new(TOKENS_FILE),
                &serde_json::to_vec(&json!([{
                    "token_id":"token", "secret_sha256":"hash", "executor":"local-5090",
                    "template":legacy_template, "created_at":"2026-01-01T00:00:00Z"
                }]))
                .unwrap(),
            )
            .unwrap();
        broker
            .dir
            .replace_regular(
                OsStr::new(EXECUTORS_FILE),
                &serde_json::to_vec(&json!([{
                    "profile":legacy_profile, "created_at":"2026-01-01T00:00:00Z"
                }]))
                .unwrap(),
            )
            .unwrap();
        drop(broker);

        let restored = AgentBroker::open(root.path()).unwrap();
        let state = restored.state.lock().unwrap();
        assert_eq!(
            state.tokens[0].template.lease_ttl_secs,
            DEFAULT_LEASE_TTL_SECS
        );
        assert_eq!(
            state.executors["local-5090"].profile.lease_ttl_secs,
            DEFAULT_LEASE_TTL_SECS
        );
        drop(state);
        drop(restored);

        let reopened = AgentBroker::open(root.path()).unwrap();
        let state = reopened.state.lock().unwrap();
        assert_eq!(
            state.tokens[0].template.lease_ttl_secs,
            DEFAULT_LEASE_TTL_SECS
        );
        assert_eq!(
            state.executors["local-5090"].profile.lease_ttl_secs,
            DEFAULT_LEASE_TTL_SECS
        );
    }

    #[test]
    fn default_ttl_survives_a_short_host_pause() {
        let root = tempfile::tempdir().unwrap();
        let broker = AgentBroker::open(root.path()).unwrap();
        let stamp = "2026-01-01T00:00:00Z";
        let now = 1_000_i64;
        let profile: SavedAgentExecutor = serde_json::from_value(json!({
            "profile": {
                "executor":"test", "work_root":"/work", "max_gpus":1, "max_cpus":1,
                "max_memory_gb":1, "max_walltime_seconds":60, "ephemeral":true,
                "max_sessions":1, "lease_ttl_secs":DEFAULT_LEASE_TTL_SECS
            },
            "created_at":stamp
        }))
        .unwrap();
        let session: LiveSession = serde_json::from_value(json!({
            "session_id":"session", "executor_id":"test", "token_id":"id", "hostname":"host",
            "agent_version":"0.41.0", "worker_sha256":"worker", "work_root":"/work",
            "registered_at":stamp, "last_heartbeat_at":stamp, "last_heartbeat_unix":now
        }))
        .unwrap();
        let job: AgentJobRecord = serde_json::from_value(json!({
            "job_id":"agent-job", "executor":"test", "project":"demo", "run_id":"trial",
            "attempt_id":"attempt-001", "submission_token":"fixture", "gpus":1, "cpus":1,
            "memory_gb":1, "max_time_seconds":60, "priority":1, "provider_state":"Running",
            "enqueued_at":stamp, "updated_at":stamp, "updated_unix":now,
            "session_id":"session"
        }))
        .unwrap();
        let mut state = broker.state.lock().unwrap();
        state.executors.insert("test".into(), profile);
        state.sessions.insert("session".into(), session);
        state.jobs.insert("agent-job".into(), job);
        broker.reap_expired_locked(&mut state, now + 60, stamp);
        assert_eq!(state.jobs["agent-job"].provider_state, "Running");
        assert!(state.sessions.contains_key("session"));
    }
}

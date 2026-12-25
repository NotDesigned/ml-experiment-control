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

mod broker;
mod claims;
mod execs;
mod provisioning;
mod registration;
mod service;
mod sessions;
mod views;
use broker::BrokerState;
pub use broker::{AgentBroker, ClaimPackageInfo, ExecutorSnapshot};
pub(super) use provisioning::definition_for_profile;

const AGENTS_DIR: &str = "agents";
const TOKENS_FILE: &str = "tokens.json";
const EXECUTORS_FILE: &str = "executors.json";

fn migrate_legacy_lease_ttl_secs(ttl_secs: &mut u64) -> bool {
    if *ttl_secs == agent::LEGACY_DEFAULT_LEASE_TTL_SECS {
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
/// How much longer than its time limit a command may be silent: it can wait for its code.
const UNREPORTED_EXEC_SECS: i64 = 600;

/// The first worker versions that run training jobs, `exec`, and `exec` with code or a
/// remote upgrade.
const TRAINING: (u32, u32) = (0, 39);
pub(super) const EXEC: (u32, u32) = (0, 27);
pub(super) const EXEC_WITH_CODE: (u32, u32) = (0, 31);
const REMOTE_UPGRADE: (u32, u32) = (0, 31);

/// Major and minor. A version that cannot be read is older than every other.
fn version(raw: &str) -> (u32, u32) {
    let mut parts = raw.trim().split('.').map(str::parse);
    match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => (major, minor),
        _ => (0, 0),
    }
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
impl SavedAgentExecutor {
    fn new(profile: agent::Profile, created_at: String) -> Self {
        Self {
            profile,
            draining: false,
            known_runtime_names: vec!["host".into()],
            known_shared_datasets: Vec::new(),
            created_at,
        }
    }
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
    /// Since when the agent that holds this job does not name it. Never saved, so that a
    /// restart of the server gives every agent the whole time again.
    #[serde(skip)]
    pub missing_since: Option<i64>,
}

impl AgentJobRecord {
    /// Back to the queue. Without its lease no earlier claim counts any more.
    fn requeue(&mut self) {
        self.provider_state = "QueuedForAgent".into();
        self.claimed_at = None;
        self.session_id = None;
        self.lease_id = None;
        self.assigned_gpu_indices.clear();
        self.missing_since = None;
    }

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
    #[serde(default)]
    pub force_disconnect: bool,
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

    /// End a command that its agent no longer reports.
    fn give_up(&mut self, why: &str, now_unix: i64) {
        self.state = "FAILED".into();
        self.exit_code = Some(1);
        self.logs.push(format!("[ml-exp exec] {why}"));
        self.updated_unix = now_unix;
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

#[cfg(test)]
mod lost_tests;

#[cfg(test)]
mod queue_tests;

#[cfg(test)]
mod shutdown_tests;

//! Reverse-pull worker agent profile, pure request compilers, and `/api/agent/v1/*`
//! wire protocol types. No network, filesystem, or clock I/O lives here.
use super::*;
use crate::state::RunState;

pub const PROTOCOL_VERSION: u32 = 1;
pub const TOKEN_PREFIX: &str = "ml_exp_agt_";
pub const DEFAULT_HEARTBEAT_INTERVAL_SECS: u64 = 15;
pub const DEFAULT_LEASE_TTL_SECS: u64 = 120;
pub const DEFAULT_MAX_WALLTIME_SECONDS: u64 = 86_400;
pub const MAX_AGENT_WALLTIME_SECONDS: u64 = 1000 * 3600;
pub const MAX_AGENT_CONCURRENT_SESSIONS: u32 = 64;
pub const AGENT_JOB_ID_PREFIX: &str = "agent-";
/// Environment variable selecting a requirements file relative to the delivered code root
/// for content-addressed `uv`/pip `--system-site-packages` delta venvs on Agent hosts.
/// Set to `"none"` to disable automatic `requirements-agent.txt` detection.
pub const AGENT_REQUIREMENTS_ENV: &str = "ML_EXP_AGENT_REQUIREMENTS";
/// Default requirements file auto-detected in the submitted source tree on Agent hosts.
pub const DEFAULT_AGENT_REQUIREMENTS_FILE: &str = "requirements-agent.txt";

/// Validate a relative requirements file path inside a submitted source directory.
pub fn validate_requirements_path(raw: &str) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 || trimmed.contains('\0') {
        return Err(Error("invalid agent requirements path"));
    }
    if trimmed.eq_ignore_ascii_case("none") {
        return Ok(());
    }
    let path = std::path::Path::new(trimmed);
    if path.is_absolute() {
        return Err(Error("agent requirements path must be relative"));
    }
    for comp in path.components() {
        match comp {
            std::path::Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .ok_or(Error("agent requirements path must be utf-8"))?;
                if s.is_empty() || s.contains('\\') {
                    return Err(Error("invalid agent requirements path component"));
                }
            }
            _ => return Err(Error("agent requirements path cannot traverse directories")),
        }
    }
    Ok(())
}

fn default_max_walltime_seconds() -> u64 {
    DEFAULT_MAX_WALLTIME_SECONDS
}
fn default_ephemeral() -> bool {
    true
}
fn default_max_sessions() -> u32 {
    4
}
fn default_lease_ttl_secs() -> u64 {
    DEFAULT_LEASE_TTL_SECS
}
fn is_false(v: &bool) -> bool {
    !*v
}

/// Immutable structural profile of a reverse-pull Agent executor.
///
/// Only static bounds live here so `Profile::digest()` (`backend_config_sha256`)
/// remains invariant across agent reconnects, GPU upgrades, and daemon restarts.
/// Dynamic capacity (online state, live GPUs, VRAM, deadlines) is tracked in the
/// server's `AgentBroker` and capacity cache.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub executor: String,
    pub work_root: String,
    pub max_gpus: u32,
    pub max_cpus: u32,
    pub max_memory_gb: u32,
    #[serde(default = "default_max_walltime_seconds")]
    pub max_walltime_seconds: u64,
    #[serde(default = "default_ephemeral")]
    pub ephemeral: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_gpu_model: Option<String>,
    #[serde(default = "default_max_sessions")]
    pub max_sessions: u32,
    #[serde(default = "default_lease_ttl_secs")]
    pub lease_ttl_secs: u64,
}

impl Profile {
    pub fn validate(&self) -> Result<()> {
        identity::validate_id(&self.executor).map_err(|_| Error("agent executor"))?;
        absolute_path(&self.work_root)?;
        if self.work_root == "/" || self.work_root.ends_with('/') {
            return Err(Error("agent work_root"));
        }
        if self.max_gpus > 64
            || self.max_cpus == 0
            || self.max_cpus > 4096
            || self.max_memory_gb == 0
            || self.max_memory_gb > 65536
            || self.max_walltime_seconds == 0
            || self.max_walltime_seconds > MAX_AGENT_WALLTIME_SECONDS
            || self.max_sessions == 0
            || self.max_sessions > MAX_AGENT_CONCURRENT_SESSIONS
            || !(15..=600).contains(&self.lease_ttl_secs)
        {
            return Err(Error("agent limits"));
        }
        if let Some(model) = &self.require_gpu_model {
            if model.is_empty() || model.len() > 128 || model.chars().any(char::is_control) {
                return Err(Error("agent require_gpu_model"));
            }
        }
        Ok(())
    }

    pub fn endpoint(&self) -> Endpoint {
        Endpoint::Agent {
            executor: self.executor.clone(),
        }
    }

    pub fn job_id_for(submission_token: &str) -> Result<String> {
        submission::validate_submission_token(submission_token)
            .map_err(|_| Error("agent submission token"))?;
        Ok(format!("{AGENT_JOB_ID_PREFIX}{submission_token}"))
    }

    pub fn create_request(&self, job: &Job) -> Result<Request> {
        self.validate()?;
        job.validate()?;
        if job.gpus > self.max_gpus
            || job.cpus > self.max_cpus
            || job.memory_gb > self.max_memory_gb
            || job.max_time_seconds > self.max_walltime_seconds
        {
            return Err(Error("agent resource limits"));
        }
        request(
            self.endpoint(),
            Method::Post,
            "CreateAgentJob",
            "/jobs".into(),
            BTreeMap::new(),
            Some(json!({
                "executor": self.executor,
                "job": job,
            })),
            false,
        )
    }

    pub fn get(&self, job_id: &str) -> Result<Request> {
        self.validate()?;
        component(job_id)?;
        request(
            self.endpoint(),
            Method::Get,
            "GetAgentJob",
            format!("/jobs/{job_id}"),
            BTreeMap::new(),
            None,
            true,
        )
    }

    pub fn list(&self, job: &Job) -> Result<Request> {
        self.validate()?;
        job.validate()?;
        request(
            self.endpoint(),
            Method::Get,
            "ListAgentJobs",
            "/jobs".into(),
            BTreeMap::from([("submission_token".into(), job.submission_token.clone())]),
            None,
            true,
        )
    }

    pub fn stop(&self, job_id: &str) -> Result<Request> {
        self.validate()?;
        component(job_id)?;
        request(
            self.endpoint(),
            Method::Post,
            "StopAgentJob",
            format!("/jobs/{job_id}/stop"),
            BTreeMap::new(),
            Some(json!({})),
            false,
        )
    }

    pub fn validate_job(
        &self,
        row: &Value,
        job: &Job,
        expected_id: Option<&str>,
    ) -> Result<JobObservation> {
        self.validate()?;
        job.validate()?;
        let job_id = row["job_id"].as_str().ok_or(Error("agent job id"))?;
        component(job_id)?;
        if expected_id.is_some_and(|exp| exp != job_id) {
            return Err(Error("agent job id mismatch"));
        }
        if row["executor"].as_str() != Some(self.executor.as_str())
            || row["project"].as_str() != Some(job.project.as_str())
            || row["run_id"].as_str() != Some(job.run_id.as_str())
            || row["attempt_id"].as_str() != Some(job.attempt_id.as_str())
            || row["submission_token"].as_str() != Some(job.submission_token.as_str())
        {
            return Err(Error("agent job scope mismatch"));
        }
        let provider_state = row["provider_state"]
            .as_str()
            .ok_or(Error("agent provider state"))?
            .to_owned();
        let state = match provider_state.as_str() {
            "QueuedForAgent" => RunState::Queued,
            "Claimed" | "Starting" => RunState::Starting,
            "Running" => RunState::Running,
            "Succeeded" => RunState::Succeeded,
            "Failed" | "Timeout" => RunState::Failed,
            "Cancelled" => RunState::Cancelled,
            "Preempted" => RunState::Preempted,
            _ => RunState::Unknown,
        };
        let queue = if state == RunState::Queued {
            row.get("queue_reason")
                .and_then(Value::as_str)
                .map(|reason| QueueDiagnostic {
                    source: "agent-broker".into(),
                    code: row
                        .get("queue_code")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    code_type: Some("AgentQueue".into()),
                    reason: Some(reason.to_owned()),
                    position: row.get("queue_position").and_then(Value::as_u64),
                    priority: Some(u64::from(job.priority)),
                    enqueued_at: row
                        .get("enqueued_at")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    blocker: None,
                })
        } else {
            None
        };
        Ok(JobObservation {
            job_id: job_id.to_owned(),
            provider_state,
            state,
            queue,
        })
    }
}

/// Deterministic prebuilt host/conda/venv Runtime receipt for an Agent executor.
/// Zero Dockerfile / container build required.
pub fn prebuilt_runtime(
    executor: &str,
    name: &str,
    worker_sha256: Option<&str>,
    default: bool,
) -> Result<super::run::Runtime> {
    identity::validate_id(executor).map_err(|_| Error("agent executor"))?;
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    {
        return Err(Error("agent runtime name"));
    }
    let runtime_hash = canonical::digest(&json!(["native-agent-runtime.v1", executor, name]))
        .map_err(|_| Error("agent runtime hash"))?;
    let image_hash = canonical::digest(&json!(["native-agent-image.v1", name]))
        .map_err(|_| Error("agent image hash"))?;
    let worker = match worker_sha256 {
        Some(w) if helper::valid_digest(w) => w.to_owned(),
        _ => format!("sha256:{}", "0".repeat(64)),
    };
    let runtime = super::run::Runtime {
        runtime_id: format!("runtime.{runtime_hash}"),
        source_id: format!("source.{}", "0".repeat(64)),
        image: format!("agent/{name}@sha256:{image_hash}"),
        source_dir: "/tmp".into(),
        worker_path: "/usr/local/bin/ml-exp-worker-rs".into(),
        worker_sha256: worker,
        prebuilt: true,
        name: Some(name.to_owned()),
        default,
    };
    runtime.validate()?;
    Ok(runtime)
}

/// Parse an agent bearer token `ml_exp_agt_<tid>.<secret_hex>` into `(token_id, secret)`.
pub fn parse_agent_token(token: &str) -> Option<(&str, &str)> {
    let rest = token.strip_prefix(TOKEN_PREFIX)?;
    let (tid, secret) = rest.split_once('.')?;
    if tid.len() < 8
        || tid.len() > 32
        || !tid
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        || secret.len() != 64
        || !secret
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return None;
    }
    Some((tid, secret))
}

/// Map a raw `nvidia-smi` GPU or Cloud/Colab TPU product name to a concise executor suffix slug
/// (e.g. `"NVIDIA A100-SXM4-40GB"` -> `"a100"`, `"Google TPU v5e1"` -> `"tpu-v5e1"`).
pub fn gpu_model_slug(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    // TPU chips first (Colab v5e1/v6e1, Cloud TPU v2/v3/v4/v5p).
    for (needle, slug) in [
        ("V6E1", "tpu-v6e1"),
        ("V6E-1", "tpu-v6e1"),
        ("V6E", "tpu-v6e1"),
        ("V5E1", "tpu-v5e1"),
        ("V5E-1", "tpu-v5e1"),
        ("V5LITEPOD-1", "tpu-v5e1"),
        ("V5E", "tpu-v5e1"),
        ("V5P", "tpu-v5p"),
        ("TPU V4", "tpu-v4"),
        ("TPU V3", "tpu-v3"),
        ("TPU V2", "tpu-v2"),
    ] {
        if upper.contains(needle) {
            return slug.to_owned();
        }
    }
    if upper.contains("TPU") {
        return "tpu".into();
    }
    for (needle, slug) in [
        ("H200", "h200"),
        ("H100", "h100"),
        ("B200", "b200"),
        ("A100", "a100"),
        ("L40S", "l40s"),
        ("L40", "l40"),
        ("L4", "l4"),
        ("T4", "t4"),
        ("V100", "v100"),
        ("A10G", "a10g"),
        ("A10", "a10"),
        ("5090", "rtx5090"),
        ("4090", "rtx4090"),
        ("3090", "rtx3090"),
        ("RTX PRO 6000", "g4"),
        ("6000", "rtx6000"),
    ] {
        if upper.contains(needle) {
            return slug.to_owned();
        }
    }
    if upper == "G4" || upper.contains("NVIDIA G4") {
        return "g4".into();
    }
    let cleaned: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .take(16)
        .collect();
    if cleaned.is_empty() {
        "gpu".into()
    } else {
        cleaned
    }
}

/// Whether a reported accelerator model name represents a Google TPU rather than a CUDA GPU.
pub fn is_tpu_model(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.contains("TPU")
        || upper.contains("V5E")
        || upper.contains("V6E")
        || upper.contains("V5LITEPOD")
        || upper.contains("V5P")
}

/// Case-insensitive substring check for `--require-gpu-model`.
pub fn gpu_matches_requirement(gpu_name: &str, requirement: &str) -> bool {
    gpu_name
        .to_ascii_lowercase()
        .contains(&requirement.trim().to_ascii_lowercase())
}

// ---- Wire Protocol DTOs (`/api/agent/v1/*`) ----

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuInventory {
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub memory_total_mb: u64,
    pub memory_free_mb: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuHeartbeat {
    pub index: u32,
    pub memory_used_mb: u64,
    pub memory_free_mb: u64,
    #[serde(default)]
    pub utilization_pct: Option<u32>,
    #[serde(default)]
    pub external_busy: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leased_by_job_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentRuntimeSpec {
    pub name: String,
    pub python: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torch_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_version: Option<String>,
    #[serde(default)]
    pub default: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActiveLeaseReport {
    pub job_id: String,
    pub lease_id: String,
    pub state: AgentJobState,
    pub pid_alive: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum AgentJobState {
    Starting,
    Running,
    Requeued,
    Succeeded,
    Failed,
    Cancelled,
    Timeout,
    Preempted,
}

impl AgentJobState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::Timeout | Self::Preempted
        )
    }
    pub fn provider_state(self) -> &'static str {
        match self {
            Self::Starting => "Starting",
            Self::Running => "Running",
            Self::Requeued => "QueuedForAgent",
            Self::Succeeded => "Succeeded",
            Self::Failed => "Failed",
            Self::Cancelled => "Cancelled",
            Self::Timeout => "Timeout",
            Self::Preempted => "Preempted",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegisterRequest {
    pub executor_id: String,
    pub hostname: String,
    pub agent_version: String,
    pub worker_sha256: String,
    pub work_root: String,
    #[serde(default = "default_ephemeral")]
    pub ephemeral: bool,
    #[serde(default = "default_max_sessions")]
    pub max_concurrent_jobs: u32,
    #[serde(default)]
    pub gpus: Vec<GpuInventory>,
    pub cpu_count: u32,
    pub memory_total_mb: u64,
    pub disk_total_bytes: u64,
    pub disk_avail_bytes: u64,
    #[serde(default)]
    pub runtimes: Vec<AgentRuntimeSpec>,
    #[serde(default)]
    pub shared_datasets: Vec<crate::datasets::SharedDataset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_deadline_unix: Option<i64>,
    #[serde(default)]
    pub labels: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_leases: Vec<ActiveLeaseReport>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterResponse {
    pub session_id: String,
    pub executor_id: String,
    pub heartbeat_interval_secs: u64,
    pub lease_ttl_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_worker_sha256: Option<String>,
    pub work_root: String,
    pub draining: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeartbeatRequest {
    pub session_id: String,
    #[serde(default)]
    pub draining: bool,
    #[serde(default)]
    pub uptime_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds_until_deadline: Option<u64>,
    #[serde(default)]
    pub gpus: Vec<GpuHeartbeat>,
    pub disk_avail_bytes: u64,
    #[serde(default)]
    pub active_leases: Vec<ActiveLeaseReport>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatResponse {
    pub ok: bool,
    pub server_time: String,
    pub queued_matching_jobs: usize,
    #[serde(default)]
    pub cancel_job_ids: Vec<String>,
    #[serde(default)]
    pub drain_job_ids: Vec<String>,
    #[serde(default)]
    pub executor_draining: bool,
    #[serde(default)]
    pub disconnect: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub upgrade_requested: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_worker_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimRequest {
    pub session_id: String,
    #[serde(default)]
    pub free_gpu_indices: Vec<u32>,
    pub free_cpus: u32,
    pub free_memory_mb: u64,
    pub disk_avail_bytes: u64,
    #[serde(default)]
    pub supported_runtimes: Vec<String>,
    #[serde(default)]
    pub wait_seconds: u64,
    /// Advertised by v0.27.0+ agents capable of running ephemeral `ml-exp exec` tasks.
    #[serde(default)]
    pub supports_exec: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimedExec {
    pub exec_id: String,
    pub lease_id: String,
    pub runtime_name: String,
    #[serde(default)]
    pub gpus: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assigned_gpu_indices: Vec<u32>,
    pub cpus: u32,
    pub memory_gb: u32,
    pub max_time_seconds: u64,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<String>,
    #[serde(default)]
    pub mounted_runs: BTreeMap<String, String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_token: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimedJob {
    pub job_id: String,
    pub lease_id: String,
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
    pub runtime_name: String,
    #[serde(default)]
    pub assigned_gpu_indices: Vec<u32>,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub max_time_seconds: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_grace_seconds: Option<u64>,
    pub package_url: String,
    pub package_token: String,
    pub package_sha256: String,
    #[serde(default)]
    pub env_overrides: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimResponse {
    pub job: Option<ClaimedJob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec: Option<ClaimedExec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecStateReport {
    pub session_id: String,
    pub lease_id: String,
    pub state: AgentJobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub log_lines: Vec<String>,
    #[serde(default)]
    pub replace_logs: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecStateResponse {
    pub ok: bool,
    pub exec_id: String,
    pub state: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStateReport {
    pub session_id: String,
    pub lease_id: String,
    pub state: AgentJobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub worker_receipt_delivered: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStateResponse {
    pub ok: bool,
    pub job_id: String,
    pub provider_state: String,
}

/// Operator provisioner heartbeat (`POST /api/agents/provisioner/heartbeat`) advertising
/// standby autoscaling capacity (e.g. official `google-colab-cli`) and live compute-unit balance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvisionerHeartbeatRequest {
    /// Human provider identifier (e.g. `"google-colab-cli"`).
    pub provider: String,
    /// Executor IDs this provisioner can spin up on demand (e.g. `["colab-a100", "colab-tpu-v5e1"]`).
    pub executors: Vec<String>,
    /// Optional Colab Compute Units balance reported by `colab usage`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance_cu: Option<f64>,
    /// Optional hourly burn rate reported by `colab usage` (or USD/hr when `balance_usd` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_rate_hr: Option<f64>,
    /// Optional cloud account balance in USD (e.g. RunPod `clientBalance`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance_usd: Option<f64>,
    /// Optional per-instance / per-GPU hourly price in USD (e.g. RunPod / Modal `$/hr`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_per_hr_usd: Option<f64>,
    /// Currently active VMs managed by this provisioner.
    #[serde(default)]
    pub active_vms: u32,
    /// Max concurrent VMs allowed by this provisioner.
    #[serde(default = "default_provisioner_max_vms")]
    pub max_vms: u32,
    /// Heartbeat TTL in seconds before standby executors revert to OFFLINE (default 120s).
    #[serde(default = "default_lease_ttl_secs")]
    pub ttl_secs: u64,
    /// Optional work_root used if pre-enrolling an executor that has never registered yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_root: Option<String>,
}

fn default_provisioner_max_vms() -> u32 {
    2
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvisionerHeartbeatResponse {
    pub ok: bool,
    pub enrolled_executors: Vec<String>,
    pub expires_at_unix: i64,
}

/// Admin request body for `POST /api/agents/tokens`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateAgentTokenRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executor_prefix: Option<String>,
    #[serde(default)]
    pub work_root: Option<String>,
    #[serde(default = "default_create_gpus")]
    pub max_gpus: u32,
    #[serde(default = "default_create_cpus")]
    pub max_cpus: u32,
    #[serde(default = "default_create_memory_gb")]
    pub max_memory_gb: u32,
    #[serde(default = "default_max_walltime_seconds")]
    pub max_walltime_seconds: u64,
    #[serde(default = "default_ephemeral")]
    pub ephemeral: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_gpu_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sessions: Option<u32>,
    #[serde(default = "default_lease_ttl_secs")]
    pub lease_ttl_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

fn default_create_gpus() -> u32 {
    1
}
fn default_create_cpus() -> u32 {
    16
}
fn default_create_memory_gb() -> u32 {
    128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_profile_validates_and_compiles_requests() {
        let profile = Profile {
            executor: "colab-a100".into(),
            work_root: "/content/ml-exp".into(),
            max_gpus: 1,
            max_cpus: 16,
            max_memory_gb: 128,
            max_walltime_seconds: 86_400,
            ephemeral: true,
            require_gpu_model: Some("A100".into()),
            max_sessions: 1,
            lease_ttl_secs: DEFAULT_LEASE_TTL_SECS,
        };
        profile.validate().unwrap();
        let rt = prebuilt_runtime("colab-a100", "host", None, true).unwrap();
        assert!(rt.prebuilt);
        assert_eq!(rt.name.as_deref(), Some("host"));
        assert!(rt.default);
        let job = Job {
            project: "demo".into(),
            run_id: "r1".into(),
            attempt_id: "attempt-001".into(),
            submission_token: "a".repeat(32),
            source_id: rt.source_id.clone(),
            image: rt.image.clone(),
            command: vec!["python3".into(), "train.py".into()],
            gpus: 1,
            cpus: 8,
            memory_gb: 32,
            max_time_seconds: 3600,
            priority: 5,
            read_only_storage: false,
        };
        let req = profile.create_request(&job).unwrap();
        assert_eq!(req.action, "CreateAgentJob");
        assert_eq!(req.endpoint.host().unwrap(), "colab-a100.agent.internal");
        let obs = profile
            .validate_job(
                &json!({
                    "job_id": Profile::job_id_for(&job.submission_token).unwrap(),
                    "executor": "colab-a100",
                    "project": "demo",
                    "run_id": "r1",
                    "attempt_id": "attempt-001",
                    "submission_token": job.submission_token,
                    "provider_state": "QueuedForAgent",
                    "queue_code": "AGENT_OFFLINE",
                    "queue_reason": "waiting for agent session to connect",
                    "queue_position": 1
                }),
                &job,
                None,
            )
            .unwrap();
        assert_eq!(obs.state, RunState::Queued);
        assert_eq!(
            obs.queue.as_ref().and_then(|q| q.code.as_deref()),
            Some("AGENT_OFFLINE")
        );
    }

    #[test]
    fn parse_token_and_gpu_slug_work() {
        let tok = format!("{TOKEN_PREFIX}0123456789abcdef.{}", "a".repeat(64));
        let (tid, sec) = parse_agent_token(&tok).unwrap();
        assert_eq!(tid, "0123456789abcdef");
        assert_eq!(sec.len(), 64);
        assert!(parse_agent_token("bad").is_none());
        assert_eq!(gpu_model_slug("NVIDIA A100-SXM4-40GB"), "a100");
        assert_eq!(gpu_model_slug("NVIDIA GeForce RTX 5090"), "rtx5090");
        assert_eq!(gpu_model_slug("Tesla T4"), "t4");
        assert_eq!(gpu_model_slug("Google TPU v5e1"), "tpu-v5e1");
        assert_eq!(gpu_model_slug("v6e-1"), "tpu-v6e1");
        assert_eq!(gpu_model_slug("v5litepod-1"), "tpu-v5e1");
        assert_eq!(gpu_model_slug("NVIDIA RTX PRO 6000"), "g4");
        assert!(is_tpu_model("Google TPU v5e1"));
        assert!(is_tpu_model("v6e-1"));
        assert!(!is_tpu_model("NVIDIA A100-SXM4-40GB"));
        assert!(gpu_matches_requirement("NVIDIA A100-SXM4-40GB", "a100"));
        assert!(!gpu_matches_requirement("Tesla T4", "A100"));
        assert!(validate_requirements_path("requirements-agent.txt").is_ok());
        assert!(validate_requirements_path("envs/colab.txt").is_ok());
        assert!(validate_requirements_path("none").is_ok());
        assert!(validate_requirements_path("../escape.txt").is_err());
        assert!(validate_requirements_path("/etc/passwd").is_err());
        assert!(validate_requirements_path("").is_err());
        // Backward compatibility: ClaimResponse without `exec` omits `exec` on wire.
        let resp = ClaimResponse {
            job: None,
            exec: None,
        };
        let encoded = serde_json::to_string(&resp).unwrap();
        assert!(!encoded.contains("exec"));
        // Backward compatibility: RegisterRequest with empty `active_leases` omits field on wire,
        // and payloads without `active_leases` deserialize cleanly.
        let reg = RegisterRequest {
            executor_id: "local-5090".into(),
            hostname: "box".into(),
            agent_version: "0.29.2".into(),
            worker_sha256: format!("sha256:{}", "a".repeat(64)),
            work_root: "/work".into(),
            ephemeral: false,
            max_concurrent_jobs: 1,
            gpus: Vec::new(),
            cpu_count: 16,
            memory_total_mb: 65536,
            disk_total_bytes: 1000,
            disk_avail_bytes: 500,
            runtimes: Vec::new(),
            shared_datasets: Vec::new(),
            session_deadline_unix: None,
            labels: BTreeMap::new(),
            active_leases: Vec::new(),
        };
        let reg_json = serde_json::to_string(&reg).unwrap();
        assert!(!reg_json.contains("active_leases"));
        let decoded: RegisterRequest = serde_json::from_str(&reg_json).unwrap();
        assert!(decoded.active_leases.is_empty());
        // Backward compatibility: HeartbeatResponse with upgrade_requested=false omits new keys.
        let hb = HeartbeatResponse {
            ok: true,
            server_time: "2026-12-11T00:00:00Z".into(),
            queued_matching_jobs: 0,
            cancel_job_ids: Vec::new(),
            drain_job_ids: Vec::new(),
            executor_draining: false,
            disconnect: false,
            upgrade_requested: false,
            target_worker_sha256: None,
        };
        let hb_json = serde_json::to_string(&hb).unwrap();
        assert!(!hb_json.contains("upgrade_requested"));
        assert!(!hb_json.contains("target_worker_sha256"));
        assert!(!AgentJobState::Requeued.is_terminal());
        assert_eq!(AgentJobState::Requeued.provider_state(), "QueuedForAgent");
    }
}

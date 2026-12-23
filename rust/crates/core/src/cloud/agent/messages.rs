//! Messages between an agent and the server.
use super::*;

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

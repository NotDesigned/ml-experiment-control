//! Provisioner heartbeats and token requests.
use super::*;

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

pub(super) fn default_provisioner_max_vms() -> u32 {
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

pub(super) fn default_create_gpus() -> u32 {
    1
}

pub(super) fn default_create_cpus() -> u32 {
    16
}

pub(super) fn default_create_memory_gb() -> u32 {
    128
}

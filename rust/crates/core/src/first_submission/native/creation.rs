//! Pure authorship of a standalone Run and its first Attempt. The caller owns
//! approved source/runtime observations, time and atomic directory publication.
use super::{Approval, Binding, Error, Profile, Result, Runtime, definition};
use crate::{canonical, identity, metrics::MetricSchema, slurm};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

mod planning;
mod recording;
mod validation;
pub use planning::{plan_with_archive, receipt, same_creation};
pub use validation::{Authority, Delivery, Documents, plan};

pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
pub const MAX_COMMAND_ARGS: usize = 128;
pub const MAX_COMMAND_ARG_BYTES: usize = 8192;
/// A refusal the caller can act on, so it keeps its own words at the HTTP boundary.
pub const CODE_DELIVERY_UNSUPPORTED: &str = "code_source_id needs a Slurm executor that delivers code, with a delivery root and a worker store configured; keep the code in the image";
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scheduling {
    #[serde(default)]
    pub allocation: crate::cloud::pai::Allocation,
    #[serde(default = "default_priority")]
    pub priority: u8,
}
fn default_priority() -> u8 {
    5
}
fn is_false(value: &bool) -> bool {
    !*value
}
fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MountedRun {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    pub run_id: String,
    pub attempt_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateSource {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    pub run_id: String,
    pub attempt_id: String,
}

/// Policy controlling whether registered checkpoints are uploaded to OSS / S3 object storage:
/// - `all` (default): upload checkpoints continuously beside training and flush on exit.
/// - `final`: register checkpoints locally during training without uploading intermediate steps,
///   then upload ONLY the highest-step final checkpoint when training finishes.
/// - `off`: register checkpoints locally on backend storage without uploading any bytes to OSS/S3
///   (ideal for fast local-5090 ablations over residential uplink).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckpointArchiveMode {
    #[default]
    #[serde(alias = "true", alias = "always")]
    All,
    #[serde(alias = "last")]
    Final,
    #[serde(alias = "false", alias = "none")]
    Off,
}

impl CheckpointArchiveMode {
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" | "true" | "always" => Some(Self::All),
            "final" | "last" => Some(Self::Final),
            "off" | "false" | "none" => Some(Self::Off),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Final => "final",
            Self::Off => "off",
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub run_id: String,
    pub runtime_id: String,
    pub executor: String,
    pub command: Vec<String>,
    pub resources: slurm::Resources,
    pub walltime_seconds: u64,
    pub seed: i64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_preparation: Option<crate::data_preparation::Request>,
    #[serde(default)]
    pub parameters: Map<String, Value>,
    #[serde(default)]
    pub evaluation: Map<String, Value>,
    #[serde(default)]
    pub metrics_schema: MetricSchema,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub display: crate::metric_view::Rules,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<crate::metric_view::Workspace>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub periodic_eval: Option<crate::periodic::Plan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_from: Option<crate::checkpoints::Reference>,
    /// Inherit raw `state/` files from a prior Run/Attempt (same or cross-Project) on shared storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_state_from: Option<StateSource>,
    /// Read-only reference mounts of prior Runs' `state/` directories (`MOUNTED_RUNS_JSON`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mount_runs: Vec<MountedRun>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<crate::artifacts::publication::Policy>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<crate::datasets::Input>,
    /// Operator/Agent-registered pre-staged shared dataset names (`DATASETS_JSON` & `./data/<name>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_data: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wandb: Option<crate::tracking::WandbOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlflow: Option<crate::tracking::MlflowOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<Scheduling>,
    /// Keep backend `state/` from automatic purge until an explicit `purge-state` request.
    #[serde(default, skip_serializing_if = "is_false")]
    pub keep_state: bool,
    /// Immediately auto-purge backend `state/` once a `SUCCEEDED` Run's artifacts and
    /// checkpoints are verified (bypasses server `purge_delay_seconds`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub auto_purge_state_on_success: bool,
    /// Optional `$STATE_DIR`-relative glob pattern (e.g. `work/train/checkpoints/step_*.pt`)
    /// watched by the worker's background sidecar thread to hash, register, and archive
    /// checkpoints to OSS off the training thread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_glob: Option<String>,
    /// Optional object-store checkpoint upload policy (`all`, `final`, or `off`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_archive: Option<CheckpointArchiveMode>,
    /// Explicitly declare that this Run produces no checkpoints (e.g. eval/benchmark/diagnostic
    /// jobs), allowing it to pass server-enforced checkpoint lifecycle policies without setting
    /// `checkpoint_glob`. Cannot be combined with `keep_state` or `checkpoint_glob`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_checkpoints: bool,
    /// Maximum automatic same-Run retries when the scheduler preempts/evicts an Attempt (`0..=20`).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub retry_on_preempt: u32,
    /// Maximum automatic same-Run continuations when an Attempt hits walltime,
    /// exits cleanly with code 99 / `SIGUSR1` (pre-expiry drain), or triggers the
    /// stall watchdog (`0..=50`). Exit code 0 never continues; ordinary failures stop.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub max_continuations: u32,
    /// Send `SIGUSR1` to the training process group this many seconds before walltime
    /// (`10..=3600`, must be `< walltime_seconds`) so `train.py` can flush an atomic
    /// checkpoint and exit with code 99 (zero wasted steps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_grace_seconds: Option<u64>,
    /// Kill and mark `WATCHDOG:STALLED` if neither stdout/stderr nor `METRICS_PATH` /
    /// `$ML_EXP_HEARTBEAT_PATH` shows progress for this many seconds (`60..=86400`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_timeout_seconds: Option<u64>,
    /// Wrap the training command with `python -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$GPUS`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub torchrun: bool,
    /// Minimum acceptable GPU count for automatic queue/fragmentation fallback (`1..gpus`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_gpus: Option<u32>,
    /// Seconds to wait in `QUEUED` before falling back toward `min_gpus` (`15..=86400`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_timeout_seconds: Option<u64>,
    /// Desired target GPU count (e.g. `8`) for checkpoint-aligned automatic upscale once a
    /// contiguous single-node GPU slot frees up on the cluster.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_gpus: Option<u32>,
    /// Code delivered to each Attempt instead of baked into the image. Absent, the
    /// Run works from the image and its identity is what it always was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_source_id: Option<String>,
    /// Lightweight experiment batch / research campaign label within a Project.
    /// Mapped to W&B `group`, MLflow tag `ml_expd.group`, and filterable via `?group=`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

#[cfg(test)]
mod tests;

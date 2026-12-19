//! Pure authorship of a standalone Run and its first Attempt. The caller owns
//! approved source/runtime observations, time and atomic directory publication.
use super::{Approval, Binding, Error, Profile, Result, Runtime, definition};
use crate::{canonical, identity, metrics::MetricSchema, slurm};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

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
impl Request {
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_REQUEST_BYTES {
            return Err(Error("Run request size"));
        }
        let value = crate::json::mapping(bytes).map_err(|_| Error("Run request JSON"))?;
        serde_json::from_value(Value::Object(value)).map_err(|_| Error("Run request schema"))
    }
    pub fn validate(&self, project: &str) -> Result<()> {
        if !crate::metric_view::validate(&self.display) {
            return Err(Error("invalid metric display rules"));
        }
        if let Some(plan) = &self.periodic_eval {
            if !plan.validate()
                || self.checkpoint_glob.is_none()
                || self.checkpoint_archive.unwrap_or_default() != CheckpointArchiveMode::All
            {
                return Err(Error(
                    "periodic_eval requires a valid bounded plan and checkpoint_glob with archive=all",
                ));
            }
        }
        crate::environment::validate(&self.env).map_err(|_| Error("Run environment"))?;
        if let Some(group) = &self.group {
            identity::validate_id(group).map_err(|_| Error("Run group"))?;
        }
        if let Some(glob) = &self.checkpoint_glob {
            crate::checkpoints::validate_glob(glob)
                .map_err(|_| Error("checkpoint_glob must be a safe $STATE_DIR-relative pattern"))?;
        }
        if self.keep_state && self.auto_purge_state_on_success {
            return Err(Error(
                "keep_state and auto_purge_state_on_success cannot both be true",
            ));
        }
        if self.no_checkpoints
            && (self.keep_state
                || self.checkpoint_glob.is_some()
                || matches!(
                    self.checkpoint_archive,
                    Some(CheckpointArchiveMode::All | CheckpointArchiveMode::Final)
                ))
        {
            return Err(Error(
                "no_checkpoints cannot be combined with keep_state, checkpoint_glob, or checkpoint_archive=all|final",
            ));
        }
        if let Some(code) = &self.code_source_id {
            crate::sources::validate_source_id(code).map_err(|_| Error("code source"))?;
            // A preparation job may run before any Attempt exists, so it has no
            // delivered code to read: its script stays in the image.
            if self.data_preparation.is_some() {
                return Err(Error("data_preparation needs its code in the image"));
            }
            // Reserved only here: old stored Runs may hold these names.
            if self.env.contains_key("SOURCE_DIR")
                || self.env.contains_key("PYTHONDONTWRITEBYTECODE")
            {
                return Err(Error(
                    "SOURCE_DIR and PYTHONDONTWRITEBYTECODE are set by the platform for delivered code",
                ));
            }
        }
        if let Some(preparation) = &self.data_preparation {
            preparation
                .validate()
                .map_err(|_| Error("data preparation"))?;
        }
        if self
            .scheduling
            .as_ref()
            .is_some_and(|s| !(1..=9).contains(&s.priority))
        {
            return Err(Error("scheduling priority"));
        }
        crate::datasets::inputs(&self.data).map_err(|_| Error("dataset inputs"))?;
        if let Some(policy) = &self.artifacts {
            policy.validate().map_err(|_| Error("artifact policy"))?;
        }
        if let Some(reference) = &self.resume_from {
            // The server fills a left-out Attempt before the Run is frozen, and the
            // restore check refuses any reference that is still unresolved.
            reference
                .validate_received()
                .map_err(|_| Error("checkpoint reference"))?;
            if reference.run_id == self.run_id {
                return Err(Error("checkpoint source is the new Run"));
            }
        }
        if let Some(src) = &self.resume_state_from {
            if let Some(ref p) = src.project {
                identity::validate_id(p).map_err(|_| Error("resume_state_from project"))?;
            }
            identity::validate_id(&src.run_id).map_err(|_| Error("resume_state_from run_id"))?;
            identity::validate_attempt(&src.attempt_id)
                .map_err(|_| Error("resume_state_from attempt_id"))?;
            let same_project = src.project.as_deref().is_none_or(|p| p == project);
            if same_project && src.run_id == self.run_id {
                return Err(Error("resume_state_from source is the new Run"));
            }
        }
        if self.retry_on_preempt > 20 {
            return Err(Error("retry_on_preempt exceeds maximum 20"));
        }
        if self.max_continuations > 50 {
            return Err(Error("max_continuations exceeds maximum 50"));
        }
        if self
            .drain_grace_seconds
            .is_some_and(|drain| !(10..=3600).contains(&drain) || drain >= self.walltime_seconds)
        {
            return Err(Error(
                "drain_grace_seconds must be 10..=3600 and strictly less than walltime_seconds",
            ));
        }
        if self
            .stall_timeout_seconds
            .is_some_and(|stall| !(60..=86400).contains(&stall))
        {
            return Err(Error("stall_timeout_seconds must be 60..=86400"));
        }
        if self.mount_runs.len() > 16 {
            return Err(Error("mount_runs exceeds maximum 16"));
        }
        if self.shared_data.len() > 32 {
            return Err(Error("shared_data exceeds maximum 32"));
        }
        let mut shared_names = std::collections::BTreeSet::new();
        for name in &self.shared_data {
            identity::validate_id(name).map_err(|_| Error("shared_data name"))?;
            if !shared_names.insert(name.as_str()) || self.data.iter().any(|d| d.name == *name) {
                return Err(Error("shared_data duplicate or conflicts with data"));
            }
        }
        let mut mount_names = std::collections::BTreeSet::new();
        for m in &self.mount_runs {
            identity::validate_id(&m.name).map_err(|_| Error("mount_runs name"))?;
            if let Some(ref p) = m.project {
                identity::validate_id(p).map_err(|_| Error("mount_runs project"))?;
            }
            identity::validate_id(&m.run_id).map_err(|_| Error("mount_runs run_id"))?;
            identity::validate_attempt(&m.attempt_id)
                .map_err(|_| Error("mount_runs attempt_id"))?;
            let same_project = m.project.as_deref().is_none_or(|p| p == project);
            if (same_project && m.run_id == self.run_id) || !mount_names.insert(m.name.as_str()) {
                return Err(Error("mount_runs duplicate or self-reference"));
            }
        }
        if let Some(min_g) = self.min_gpus {
            if min_g == 0 || min_g >= self.resources.gpus {
                return Err(Error("min_gpus must be in 1..gpus"));
            }
        }
        if let Some(ft) = self.fallback_timeout_seconds {
            if !(15..=86400).contains(&ft) || self.min_gpus.is_none() {
                return Err(Error(
                    "fallback_timeout_seconds requires min_gpus and 15..=86400",
                ));
            }
        }
        if let Some(tg) = self.target_gpus {
            if tg == 0 || tg > 1024 || tg < self.resources.gpus {
                return Err(Error("target_gpus must be >= gpus and <= 1024"));
            }
        }
        identity::validate_id(project).map_err(|_| Error("project"))?;
        identity::validate_id(&self.run_id).map_err(|_| Error("run_id"))?;
        identity::validate_id(&self.executor).map_err(|_| Error("executor"))?;
        if self.command.is_empty() || self.command[0].is_empty() {
            return Err(Error("Run command is empty"));
        }
        if self.command.len() > MAX_COMMAND_ARGS {
            return Err(Error("Run command exceeds 128-argument limit"));
        }
        if self.command.iter().any(|v| v.contains('\0')) {
            return Err(Error("Run command contains NUL byte"));
        }
        if self.command.iter().any(|v| v.len() > MAX_COMMAND_ARG_BYTES) {
            return Err(Error(
                "Run command argument exceeds 8192-byte limit (put large inline scripts in a workspace file instead of passing them after `--`)",
            ));
        }
        if !self.runtime_id.strip_prefix("runtime.").is_some_and(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        }) || self.resources.memory_gb.is_none()
            || self.walltime_seconds == 0
            || self.walltime_seconds > 1000 * 3600
        {
            return Err(Error("Run request bounds"));
        }
        if serde_json::to_vec(self)
            .map_err(|_| Error("Run request encoding"))?
            .len()
            > MAX_REQUEST_BYTES
        {
            return Err(Error(
                "Run request JSON exceeds 64 KiB limit (shorten inline command/env or move inline script to a workspace file)",
            ));
        }
        self.resources
            .validate_compute()
            .map_err(|_| Error("Run resources"))
    }
    pub fn identity(&self, project: &str) -> Result<String> {
        self.validate(project)?;
        canonical::protocol_identity(&json!({"project":project,"request":self}))
            .map_err(|_| Error("Run request identity"))
    }
}
pub struct Documents {
    pub run: Value,
    pub attempt: Value,
    pub status: Value,
    pub request: Value,
}
pub struct Authority<'a> {
    pub project_sha256: &'a str,
    pub source_receipt_sha256: &'a str,
    pub backend_config_sha256: &'a str,
    pub checkpoint: Option<&'a Value>,
    pub datasets: &'a [crate::datasets::Receipt],
    pub tracking_route: Option<&'a Value>,
    /// Where this executor delivers, and the worker a new Run freezes. Absent, the
    /// Run works from its image and its documents are what they always were.
    pub delivery: Option<Delivery<'a>>,
}
#[derive(Clone, Copy)]
pub struct Delivery<'a> {
    pub settings: &'a slurm::delivery::Settings,
    pub worker_sha256: &'a str,
}
pub fn plan(
    project: &str,
    request: &Request,
    profile: &Profile,
    runtime: &Runtime,
    authority: Authority<'_>,
    now: &str,
) -> Result<Documents> {
    plan_with_archive(project, request, profile, runtime, authority, now, None)
}
pub fn plan_with_archive(
    project: &str,
    request: &Request,
    profile: &Profile,
    runtime: &Runtime,
    authority: Authority<'_>,
    now: &str,
    archive: Option<&crate::checkpoints::archive::Receipt>,
) -> Result<Documents> {
    if archive.is_some()
        && (!profile.kind.is_slurm()
            || authority.delivery.is_none()
            || authority.checkpoint.is_none())
    {
        return Err(Error(
            "archived restore requires a Slurm delivery worker and a registered checkpoint",
        ));
    }
    let archive = archive.map(|receipt| json!(receipt));
    request.validate(project)?;
    if request.checkpoint_glob.is_some()
        && (!profile.kind.is_slurm() || authority.delivery.is_none())
    {
        return Err(Error("checkpoint_glob requires a Slurm delivery worker"));
    }
    if request.scheduling.is_some() {
        return Err(Error("cloud scheduling requires a cloud executor"));
    }
    let delivery = match authority.delivery {
        Some(offer) => {
            offer
                .settings
                .validate(&profile.mount_root, &profile.run_root, &profile.data_root)
                .map_err(|_| Error("delivery root"))?;
            Some(
                offer
                    .settings
                    .freeze(offer.worker_sha256, request.code_source_id.as_deref())
                    .map_err(|_| Error("frozen delivery"))?,
            )
        }
        None if request.code_source_id.is_some() => {
            return Err(Error(CODE_DELIVERY_UNSUPPORTED));
        }
        None => None,
    };
    OffsetDateTime::parse(now, &Rfc3339).map_err(|_| Error("creation time"))?;
    if request.executor != profile.target.backend_id || request.runtime_id != runtime.runtime_id {
        return Err(Error("Run runtime or executor"));
    }
    let command = request.command.clone();
    let datasets = crate::datasets::select(
        &request.data,
        authority.datasets,
        project,
        &profile.target,
        &profile.data_root,
    )
    .map_err(|_| Error("dataset receipt scope"))?;
    crate::datasets::manifest_budget(&datasets)
        .map_err(|_| Error(crate::datasets::ManifestsTooLarge::CAUSE))?;
    let effective_source_id = if runtime.prebuilt {
        request
            .code_source_id
            .as_deref()
            .ok_or(Error("prebuilt runtime requires code_source_id"))?
    } else {
        runtime.source_id.as_str()
    };
    let baremetal = profile.kind.is_baremetal();
    let spec = slurm::JobSpec {
        run_id: request.run_id.clone(),
        attempt_id: "attempt-001".into(),
        image_id: runtime.image_id.clone(),
        backend: slurm::SlurmConfig {
            launcher: profile.launcher,
            gpu_request: profile.gpu_request,
            kind: profile.kind.as_str().into(),
            ssh_alias: profile.ssh_alias.clone(),
            partition: profile.partition.clone(),
            account: profile.account.clone(),
            qos: profile.qos.clone(),
            gres: if baremetal {
                format!("npu:{}:{}", profile.gpu_type, request.resources.gpus)
            } else {
                format!("gpu:{}:{}", profile.gpu_type, request.resources.gpus)
            },
            time: format!(
                "{:02}:{:02}:{:02}",
                request.walltime_seconds / 3600,
                request.walltime_seconds / 60 % 60,
                request.walltime_seconds % 60
            ),
            source_dir: format!("{}/sources/{}", profile.mount_root, effective_source_id),
            sif_path: runtime.sif_path.clone(),
            mount_root: profile.mount_root.clone(),
            oci_image: profile
                .launcher
                .is_apptainer()
                .then(|| runtime.oci_image.clone()),
            apptainer_cache_dir: None,
            apptainer_tmp_dir: None,
            apptainer_unsquash: false,
            image_stage_timeout_seconds: 1080,
        },
        storage: slurm::Storage {
            run_dir: format!("{}/{}/{}", profile.run_root, project, request.run_id),
            project_data_root: format!("{}/{}", profile.data_root, project),
        },
        resources: request.resources.clone(),
        execution: slurm::ExecutionConfig {
            source_mount: runtime.source_dir.clone(),
            // Delivered code is worked on where it was delivered, not in the image.
            workdir: delivery
                .as_ref()
                .and_then(slurm::delivery::Frozen::workdir)
                .unwrap_or_else(|| runtime.source_dir.clone()),
            managed_io: true,
            env: request.env.clone(),
        },
        command,
    };
    let mut protocol = json!({"source_id":effective_source_id,"image":runtime.oci_image,"runtime_id":runtime.runtime_id,
        "command":request.command,"parameters":request.parameters,"seed":request.seed,
        "evaluation":request.evaluation,"metrics_schema":request.metrics_schema});
    if !request.data.is_empty() {
        protocol["data"] = json!(request.data);
    }
    if !request.env.is_empty() {
        protocol["env"] = json!(request.env);
    }
    if let Some(preparation) = &request.data_preparation {
        protocol["data_preparation"] = json!(preparation);
    }
    if let Some(code) = &request.code_source_id {
        protocol["code_source_id"] = json!(code);
    }
    if request.torchrun {
        protocol["torchrun"] = json!(true);
    }
    if let Some(ref src) = request.resume_state_from {
        protocol["resume_state_from"] = json!(src);
    }
    if !request.mount_runs.is_empty() {
        protocol["mount_runs"] = json!(request.mount_runs);
    }
    if !request.shared_data.is_empty() {
        protocol["shared_data"] = json!(request.shared_data);
    }
    match (&request.resume_from, authority.checkpoint) {
        (Some(reference), Some(value)) => {
            slurm::staging::select_checkpoint(
                reference,
                value,
                project,
                &profile.target.storage_scope,
                &profile.run_root,
                archive.as_ref(),
            )
            .map_err(|_| Error("checkpoint scope or identity"))?;
            protocol["resume_from"] = json!(reference);
        }
        (None, None) => {}
        _ => return Err(Error("checkpoint evidence")),
    }
    let campaign = request
        .group
        .clone()
        .unwrap_or_else(|| format!("run-{}", request.run_id));
    let mut run = json!({"schema_version":1,"project":project,"run_id":request.run_id,
        "created_at":now,"source_id":effective_source_id,"image_id":runtime.image_id,
        "config_path":"request.json","seed":request.seed,"campaign":campaign,
        "parameters":request.parameters,"backend":spec.backend,"storage":spec.storage,
        "resources":spec.resources,"execution":spec.execution,"command":spec.command,
        "container":{"runtime_id":runtime.runtime_id},"inputs":[],"assets":[],
        "evaluation":{"metrics_schema":request.metrics_schema,"protocol":protocol,
            "protocol_id":canonical::protocol_identity(&protocol).map_err(|_|Error("evaluation protocol"))?},
        "native_creation":{"format":"native-run-creation.v1","request_sha256":request.identity(project)?,
            "project_sha256":authority.project_sha256,"source_receipt_sha256":authority.source_receipt_sha256,
            "backend_config_sha256":authority.backend_config_sha256}});
    if let Some(pattern) = &request.checkpoint_glob {
        run["native_creation"]["checkpoint_glob"] = json!(pattern);
        run["native_creation"]["checkpoint_archive"] =
            json!(request.checkpoint_archive.unwrap_or_default());
        if request.periodic_eval.is_some() {
            run["native_creation"]["periodic_eval"] = json!(true);
        }
    }
    if let Some(view) = &request.workspace {
        run["workspace"] = json!(view);
    }
    if !request.display.is_empty() {
        run["display"] = json!(request.display);
    }
    if let Some(group) = &request.group {
        run["group"] = json!(group);
    }
    if let Some(checkpoint) = authority.checkpoint {
        run["resume_from"] = json!(request.resume_from);
        run["native_checkpoint"] = checkpoint.clone();
        if let Some(receipt) = archive {
            run[slurm::staging::ARCHIVE] = receipt;
        }
    }
    if let Some(policy) = &request.artifacts {
        run["artifacts"] = json!(policy);
    }
    if let Some(preparation) = &request.data_preparation {
        run["data_preparation"] = json!(preparation);
    }
    if !datasets.is_empty() {
        run["native_datasets"] = json!(datasets);
    }
    if let Some(options) = &request.wandb {
        run["wandb"] = options.to_value();
    }
    if let Some(options) = &request.mlflow {
        run["mlflow"] = options.to_value();
    }
    if let Some(route) = authority.tracking_route {
        run["tracking_route"] = route.clone();
    }
    if let Some(frozen) = &delivery {
        run[slurm::delivery::KEY] = json!(frozen);
        if let Some(code) = &frozen.code_source_id {
            run["code_source_id"] = json!(code);
        }
    }
    // Bind the full trusted runtime, including its materialization receipt.
    run["native_creation"]["runtime_sha256"] = json!(
        canonical::protocol_identity(&json!(runtime)).map_err(|_| Error("runtime identity"))?
    );
    if request.torchrun {
        run["native_creation"]["torchrun"] = json!(true);
    }
    if let Some(ref src) = request.resume_state_from {
        run["native_creation"]["resume_state_from"] = json!(src);
    }
    if let Some(drain) = request.drain_grace_seconds {
        run["native_creation"]["drain_grace_seconds"] = json!(drain);
    }
    if let Some(stall) = request.stall_timeout_seconds {
        run["native_creation"]["stall_timeout_seconds"] = json!(stall);
    }
    if !request.mount_runs.is_empty() {
        run["native_creation"]["mount_runs"] = json!(request.mount_runs);
    }
    if let Some(min_g) = request.min_gpus {
        run["native_creation"]["min_gpus"] = json!(min_g);
        if let Some(ft) = request.fallback_timeout_seconds {
            run["native_creation"]["fallback_timeout_seconds"] = json!(ft);
        }
    }
    if let Some(tg) = request.target_gpus {
        run["native_creation"]["target_gpus"] = json!(tg);
    }
    let mut attempt = run.clone();
    attempt["attempt_id"] = json!("attempt-001");
    let binding = Binding {
        project: project.into(),
        run_id: request.run_id.clone(),
        attempt_id: "attempt-001".into(),
        project_sha256: authority.project_sha256.into(),
        run_sha256: canonical::protocol_identity(&run).map_err(|_| Error("Run hash"))?,
        attempt_sha256: canonical::protocol_identity(&attempt)
            .map_err(|_| Error("Attempt hash"))?,
        source_receipt_sha256: authority.source_receipt_sha256.into(),
        backend_config_sha256: authority.backend_config_sha256.into(),
    };
    definition(
        &run,
        &attempt,
        &binding,
        profile,
        runtime,
        &Approval {
            max_gpu_hours: f64::from(request.resources.gpus) * request.walltime_seconds as f64
                / 3600.,
            reason: String::new(),
        },
    )?;
    Ok(Documents {
        run,
        attempt,
        status: json!({"project":project,"run_id":request.run_id,"attempt_id":"attempt-001",
        "state":"NOT_SUBMITTED","updated_at":now}),
        request: json!(request),
    })
}
/// Compare immutable authorship only; later scheduler/worker state is separate.
/// Canonical bytes decide, as they do for the request identity: a repeat that
/// respells a number has the same digest and is the same creation.
pub fn same_creation(expected: &Documents, run: &Value, attempt: &Value, request: &Value) -> bool {
    let without_time = |value: &Value| {
        let mut v = value.clone();
        if let Some(m) = v.as_object_mut() {
            m.remove("created_at");
        }
        v
    };
    run["created_at"]
        .as_str()
        .is_some_and(|s| OffsetDateTime::parse(s, &Rfc3339).is_ok())
        && canonical::equal(&without_time(&expected.run), &without_time(run))
        && canonical::equal(&without_time(&expected.attempt), &without_time(attempt))
        && canonical::equal(&expected.request, request)
        && run["created_at"] == attempt["created_at"]
}
pub fn receipt(
    project: &str,
    request: &Request,
    run: &Value,
    attempt: &Value,
    reused: bool,
) -> Result<Value> {
    let mut value = json!({"project":project,"run_id":request.run_id,"attempt_id":"attempt-001","creation_state":"CREATED",
        "source_id":run["source_id"],"runtime_id":request.runtime_id,"request_sha256":request.identity(project)?,
        "run_sha256":slurm::helper::sha256_bytes(&serde_json::to_vec(run).map_err(|_|Error("Run hash"))?),
        "attempt_sha256":slurm::helper::sha256_bytes(&serde_json::to_vec(attempt).map_err(|_|Error("Attempt hash"))?),
        "protocol_id":run["evaluation"]["protocol_id"],"created_at":run["created_at"],"reused":reused,
        "scheduler_mutation_performed":false});
    // What was frozen, so a client that left the Attempt out can check its request.
    if let Some(reference) = &request.resume_from {
        value["resume_from"] = json!(reference);
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Value {
        json!({"run_id":"trial","runtime_id":format!("runtime.{}","1".repeat(64)),"executor":"slurm-test",
            "command":["python","train.py"],"resources":{"gpus":1,"cpus":2,"memory_gb":4},"walltime_seconds":300,"seed":42})
    }
    #[test]
    fn run_input_refuses_ambiguous_config_and_preserves_metric_and_evaluation_identity() {
        let base = request();
        let parsed: Request = serde_json::from_value(base.clone()).unwrap();
        assert!(parsed.validate("demo").is_ok());
        assert!(serde_json::to_value(&parsed).unwrap().get("env").is_none());
        let mut configured = parsed.clone();
        configured.env.insert("OMP_NUM_THREADS".into(), "4".into());
        assert_ne!(
            parsed.identity("demo").unwrap(),
            configured.identity("demo").unwrap()
        );
        configured
            .env
            .insert("OUTPUT_DIR".into(), "/another/path".into());
        assert!(configured.validate("demo").is_err());
        for field in ["inputs", "resume_from", "backend", "storage"] {
            let mut bad = base.clone();
            bad[field] = json!({});
            assert!(Request::from_slice(&serde_json::to_vec(&bad).unwrap()).is_err());
        }
        let duplicate = base.to_string().replacen("{", "{\"seed\":1,", 1);
        assert!(Request::from_slice(duplicate.as_bytes()).is_err());
        let nested = base
            .to_string()
            .replacen("{", "{\"parameters\":{\"lr\":1,\"lr\":2},", 1);
        assert!(Request::from_slice(nested.as_bytes()).is_err());
        for field in ["cpus", "memory_gb"] {
            let mut bad = base.clone();
            bad["resources"][field] = json!(0);
            let bad: Request = serde_json::from_value(bad).unwrap();
            assert!(bad.validate("demo").is_err());
        }
        let mut cpu = parsed.clone();
        cpu.resources.gpus = 0;
        assert!(cpu.validate("demo").is_ok());
        // The Slurm GPU backend retains its separate positive-GPU constraint.
        assert!(cpu.resources.validate().is_err());
        assert_ne!(
            cpu.identity("demo").unwrap(),
            parsed.identity("demo").unwrap()
        );
        let mut alternate = base.clone();
        alternate["metrics_schema"] = json!({"definitions":{"loss":{"unit":"nats/token"}}});
        alternate["evaluation"] = json!({"variant_id":"v1","D_FT":0,"loss_mask":"prefix"});
        let one: Request = serde_json::from_value(alternate.clone()).unwrap();
        alternate["evaluation"]["variant_id"] = json!("v2");
        let two: Request = serde_json::from_value(alternate.clone()).unwrap();
        assert_ne!(one.identity("demo").unwrap(), two.identity("demo").unwrap());
        alternate["metrics_schema"]["definitions"]["loss"]["unit"] = json!("");
        assert!(Request::from_slice(&serde_json::to_vec(&alternate).unwrap()).is_err());
    }
    #[test]
    fn a_respelled_repeat_is_the_same_creation_and_a_changed_value_is_not() {
        let parse = |text: String| serde_json::from_str::<Value>(&text).unwrap();
        let document = |lr: &str| {
            parse(format!(
                r#"{{"created_at":"2026-01-01T00:00:00Z","parameters":{{"lr":{lr}}}}}"#
            ))
        };
        let original = |lr: &str| parse(format!(r#"{{"parameters":{{"lr":{lr}}}}}"#));
        let expected = Documents {
            run: document("1.5"),
            attempt: document("1.5"),
            status: json!({}),
            request: original("1.5"),
        };
        let same = |lr: &str| same_creation(&expected, &document(lr), &document(lr), &original(lr));
        assert_ne!(expected.run, document("1.50"));
        assert!(same("1.5"));
        assert!(same("1.50"));
        assert!(same("15e-1"));
        assert!(!same("1.6"));
        // A float stays a float, because canonical bytes are also delivered.
        let whole = Documents {
            run: document("2.0"),
            attempt: document("2.0"),
            status: json!({}),
            request: original("2.0"),
        };
        assert!(!same_creation(
            &whole,
            &document("2"),
            &document("2"),
            &original("2")
        ));

        let spelled = |lr: &str| {
            let mut request = request();
            request["parameters"] = json!({});
            let text = request.to_string().replacen(
                r#""parameters":{}"#,
                &format!(r#""parameters":{{"lr":{lr}}}"#),
                1,
            );
            Request::from_slice(text.as_bytes())
                .unwrap()
                .identity("demo")
                .unwrap()
        };
        assert_eq!(spelled("1.5"), spelled("1.50"));
    }
    #[test]
    fn planning_refuses_dataset_manifests_over_their_budget() {
        let digest = format!("sha256:{}", "a".repeat(64));
        let target = slurm::helper::Target {
            backend_id: "slurm-test".into(),
            profile_sha256: digest.clone(),
            storage_scope: digest.clone(),
        };
        let profile = Profile {
            kind: super::super::BackendKind::Slurm,
            target: target.clone(),
            ssh_alias: "cluster".into(),
            partition: "gpu".into(),
            account: "team".into(),
            qos: "normal".into(),
            launcher: Default::default(),
            gpu_request: Default::default(),
            gpu_type: "h200".into(),
            mount_root: "/shared".into(),
            run_root: "/shared/runs".into(),
            data_root: "/shared/datasets".into(),
            max_gpus: 8,
            max_cpus: 64,
            max_memory_gb: 512,
            max_walltime_seconds: 86400,
        };
        let runtime = Runtime {
            runtime_id: format!("runtime.{}", "1".repeat(64)),
            source_id: format!("source.{}", "2".repeat(64)),
            image_id: digest.clone(),
            sif_path: "/shared/images/code.sif".into(),
            sif_sha256: digest.clone(),
            oci_image: format!("registry.example/team/code@{digest}"),
            worker: slurm::managed::Runtime {
                program: "/opt/ml-expd/worker".into(),
                base_environment: BTreeMap::new(),
                runtime_environment: Vec::new(),
            },
            source_dir: "/workspace".into(),
            prebuilt: false,
            name: None,
        };
        let receipt = crate::datasets::oversized_receipt("demo", &target, &profile.data_root);
        let mut value = request();
        value["data"] = json!([{"name":"train","asset_id":receipt.asset_id}]);
        let request: Request = serde_json::from_value(value).unwrap();
        let refused = plan(
            "demo",
            &request,
            &profile,
            &runtime,
            Authority {
                project_sha256: &digest,
                source_receipt_sha256: &digest,
                backend_config_sha256: &digest,
                checkpoint: None,
                datasets: std::slice::from_ref(&receipt),
                tracking_route: None,
                delivery: None,
            },
            "2026-10-29T00:00:00Z",
        )
        .err()
        .unwrap();
        assert_eq!(refused.0, crate::datasets::ManifestsTooLarge::CAUSE);
    }
    #[test]
    fn an_absent_code_source_changes_nothing_and_a_present_one_is_bound() {
        let parsed: Request = serde_json::from_value(request()).unwrap();
        assert!(
            serde_json::to_value(&parsed)
                .unwrap()
                .get("code_source_id")
                .is_none()
        );
        // Pinned: this is the identity of a Run stored before the field existed.
        assert_eq!(
            parsed.identity("demo").unwrap(),
            canonical::protocol_identity(&json!({"project":"demo","request":{
                "run_id":"trial","runtime_id":format!("runtime.{}","1".repeat(64)),
                "executor":"slurm-test","command":["python","train.py"],
                "resources":parsed.resources,"walltime_seconds":300,"seed":42,
                "parameters":{},"evaluation":{},"metrics_schema":parsed.metrics_schema}}))
            .unwrap()
        );
        let code = |digit: &str| {
            let mut value = request();
            value["code_source_id"] = json!(format!("source.{}", digit.repeat(64)));
            serde_json::from_value::<Request>(value).unwrap()
        };
        assert_ne!(
            code("a").identity("demo").unwrap(),
            parsed.identity("demo").unwrap()
        );
        assert_ne!(
            code("a").identity("demo").unwrap(),
            code("b").identity("demo").unwrap()
        );
        let mut bad = code("a");
        bad.code_source_id = Some("source.short".into());
        assert!(bad.validate("demo").is_err());
        for name in ["SOURCE_DIR", "PYTHONDONTWRITEBYTECODE"] {
            let mut reserved = code("a");
            reserved.env.insert(name.into(), "x".into());
            assert!(reserved.validate("demo").is_err(), "{name}");
            // Without delivery these stay ordinary names, as in old stored Runs.
            let mut plain = parsed.clone();
            plain.env.insert(name.into(), "x".into());
            assert!(plain.validate("demo").is_ok(), "{name}");
        }
        let mut preparing = code("a");
        preparing.data_preparation = serde_json::from_value(json!({"script":"fetch.py"})).unwrap();
        assert!(preparing.validate("demo").is_err());
    }
    #[test]
    fn a_slurm_run_refuses_delivered_code_with_a_clear_cause() {
        let digest = format!("sha256:{}", "a".repeat(64));
        let target = slurm::helper::Target {
            backend_id: "slurm-test".into(),
            profile_sha256: digest.clone(),
            storage_scope: digest.clone(),
        };
        let profile = Profile {
            kind: super::super::BackendKind::Slurm,
            target,
            ssh_alias: "cluster".into(),
            partition: "gpu".into(),
            account: "team".into(),
            qos: "normal".into(),
            launcher: Default::default(),
            gpu_request: Default::default(),
            gpu_type: "h200".into(),
            mount_root: "/shared".into(),
            run_root: "/shared/runs".into(),
            data_root: "/shared/datasets".into(),
            max_gpus: 8,
            max_cpus: 64,
            max_memory_gb: 512,
            max_walltime_seconds: 86400,
        };
        let runtime = Runtime {
            runtime_id: format!("runtime.{}", "1".repeat(64)),
            source_id: format!("source.{}", "2".repeat(64)),
            image_id: digest.clone(),
            sif_path: "/shared/images/code.sif".into(),
            sif_sha256: digest.clone(),
            oci_image: format!("registry.example/team/code@{digest}"),
            worker: slurm::managed::Runtime {
                program: "/opt/ml-expd/worker".into(),
                base_environment: BTreeMap::new(),
                runtime_environment: Vec::new(),
            },
            source_dir: "/workspace".into(),
            prebuilt: false,
            name: None,
        };
        let mut glob: Request = serde_json::from_value(request()).unwrap();
        glob.checkpoint_glob = Some("step_*.pt".into());
        let result = plan(
            "demo",
            &glob,
            &profile,
            &runtime,
            Authority {
                project_sha256: &digest,
                source_receipt_sha256: &digest,
                backend_config_sha256: &digest,
                checkpoint: None,
                datasets: &[],
                tracking_route: None,
                delivery: None,
            },
            "2026-10-29T00:00:00Z",
        );
        assert!(matches!(result, Err(Error(reason)) if reason.contains("checkpoint_glob")));
        let mut value = request();
        value["code_source_id"] = json!(format!("source.{}", "3".repeat(64)));
        let request: Request = serde_json::from_value(value).unwrap();
        let refused = plan(
            "demo",
            &request,
            &profile,
            &runtime,
            Authority {
                project_sha256: &digest,
                source_receipt_sha256: &digest,
                backend_config_sha256: &digest,
                checkpoint: None,
                datasets: &[],
                tracking_route: None,
                delivery: None,
            },
            "2026-10-29T00:00:00Z",
        )
        .err()
        .unwrap();
        assert_eq!(refused.0, CODE_DELIVERY_UNSUPPORTED);
    }
    #[test]
    fn a_slurm_run_with_delivery_freezes_its_worker_and_works_in_its_delivered_code() {
        check_delivery(slurm::Launcher::Apptainer, false);
    }

    #[test]
    fn host_steps_use_delivered_code_and_preserve_device_and_scratch_policy() {
        check_delivery(slurm::Launcher::HtRun, false);
    }

    #[test]
    fn host_steps_verify_the_frozen_dataset_and_expose_its_path_without_binds() {
        check_delivery(slurm::Launcher::HtRun, true);
    }

    #[test]
    fn host_torchrun_admits_a_relative_script_and_stages_one_wrapper() {
        check_delivery_command(slurm::Launcher::HtRun, false, true);
    }

    fn check_delivery(launcher: slurm::Launcher, with_data: bool) {
        check_delivery_command(launcher, with_data, false);
    }

    fn check_delivery_command(launcher: slurm::Launcher, with_data: bool, torchrun: bool) {
        let digest = format!("sha256:{}", "a".repeat(64));
        let target = slurm::helper::Target {
            backend_id: "slurm-test".into(),
            profile_sha256: digest.clone(),
            storage_scope: digest.clone(),
        };
        let profile = Profile {
            kind: super::super::BackendKind::Slurm,
            target,
            ssh_alias: "cluster".into(),
            partition: "gpu".into(),
            account: "team".into(),
            qos: "normal".into(),
            launcher,
            gpu_request: slurm::GpuRequest::GpusPerNode,
            gpu_type: "h200".into(),
            mount_root: "/shared".into(),
            run_root: "/shared/runs".into(),
            data_root: "/shared/datasets".into(),
            max_gpus: 8,
            max_cpus: 64,
            max_memory_gb: 512,
            max_walltime_seconds: 86400,
        };
        let mut runtime = Runtime {
            runtime_id: format!("runtime.{}", "1".repeat(64)),
            source_id: format!("source.{}", "2".repeat(64)),
            image_id: digest.clone(),
            sif_path: "/shared/images/code.sif".into(),
            sif_sha256: digest.clone(),
            oci_image: format!("registry.example/team/code@{digest}"),
            worker: slurm::managed::Runtime {
                program: "/opt/ml-expd/worker".into(),
                base_environment: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
                runtime_environment: Vec::new(),
            },
            source_dir: "/workspace".into(),
            prebuilt: false,
            name: None,
        };
        if launcher == slurm::Launcher::HtRun {
            runtime.prebuilt = true;
            runtime.sif_path.clear();
            runtime.sif_sha256.clear();
            runtime.oci_image.clear();
            runtime
                .worker
                .runtime_environment
                .push("CUDA_VISIBLE_DEVICES".into());
        }
        let settings = slurm::delivery::Settings {
            root: "/shared/ml-exp".into(),
        };
        let hex = "9".repeat(64);
        let worker = format!("sha256:{hex}");
        let code = format!("source.{}", "3".repeat(64));
        let mut receipts = Vec::new();
        if with_data {
            let mut receipt =
                crate::datasets::oversized_receipt("demo", &profile.target, &profile.data_root);
            receipt.definition.files.truncate(1);
            receipt.asset_id = receipt.definition.asset_id();
            receipt.root = format!("{}/demo/{}/tree", profile.data_root, receipt.asset_id);
            receipts.push(receipt);
        }
        let authority = |delivery| Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            backend_config_sha256: &digest,
            checkpoint: None,
            datasets: &receipts,
            tracking_route: None,
            delivery,
        };
        let offer = Delivery {
            settings: &settings,
            worker_sha256: &worker,
        };
        let mut value = request();
        value["code_source_id"] = json!(code);
        if with_data {
            value["data"] = json!([{"name":"train","asset_id":receipts[0].asset_id}]);
        }
        if torchrun {
            value["resources"]["gpus"] = json!(8);
            value["command"] = json!(["src/train.py"]);
            let direct: Request = serde_json::from_value(value.clone()).unwrap();
            let rejected = plan(
                "demo",
                &direct,
                &profile,
                &runtime,
                authority(Some(offer)),
                "2026-10-29T00:00:00Z",
            );
            assert!(matches!(rejected, Err(Error(reason)) if reason.contains("executable")));
            value["torchrun"] = json!(true);
        }
        let mut with_code: Request = serde_json::from_value(value).unwrap();
        with_code.checkpoint_glob = Some("work/train/step_*.pt".to_owned());
        // A foreign cloud path is never usable as a shared filesystem path.
        // Only verified delivery gives the job an Attempt-local RESUME_DIR.
        {
            use crate::checkpoints::{self, archive};
            let now = "2026-10-29T00:00:00Z";
            let source = checkpoints::Context {
                project: "demo".into(),
                run_id: "cloud".into(),
                attempt_id: "attempt-001".into(),
                source_id: code.clone(),
                image_id: digest.clone(),
                storage_scope: "cloud-oss".into(),
                state_root: "/cloud/runs/demo/cloud/state".into(),
            };
            let ready = json!({"step":9537,"files":[{"path":"work/train/step_9537.pt","bytes":7,"sha256":"a".repeat(64)}]});
            let doc = checkpoints::register(&checkpoints::document(&source, &ready).unwrap(), now)
                .unwrap();
            let mut receipt = archive::Receipt::new(&doc, now, vec![123]).unwrap();
            let mut restored = with_code.clone();
            restored.resume_from = Some(checkpoints::Reference {
                run_id: source.run_id,
                attempt_id: source.attempt_id,
                checkpoint_id: receipt.checkpoint_id.clone(),
            });
            let plan_restore = |archive| {
                plan_with_archive(
                    "demo",
                    &restored,
                    &profile,
                    &runtime,
                    Authority {
                        checkpoint: Some(&doc),
                        ..authority(Some(offer))
                    },
                    now,
                    archive,
                )
            };
            assert!(plan_restore(None).is_err());
            let planned = plan_restore(Some(&receipt)).unwrap();
            assert_eq!(planned.attempt[slurm::staging::ARCHIVE], json!(receipt));
            receipt.bytes += 1;
            assert!(
                plan_with_archive(
                    "demo",
                    &restored,
                    &profile,
                    &runtime,
                    Authority {
                        checkpoint: Some(&doc),
                        ..authority(Some(offer))
                    },
                    now,
                    Some(&receipt)
                )
                .is_err()
            );
        }
        let documents = plan(
            "demo",
            &with_code,
            &profile,
            &runtime,
            authority(Some(offer)),
            "2026-10-29T00:00:00Z",
        )
        .unwrap();
        assert_eq!(
            documents.attempt["native_creation"]["checkpoint_glob"],
            "work/train/step_*.pt"
        );
        assert_eq!(
            documents.attempt["native_creation"]["checkpoint_archive"],
            "all"
        );
        let workdir = format!("/shared/ml-exp/code/{code}/code");
        assert_eq!(documents.run["execution"]["workdir"], workdir.as_str());
        assert_eq!(documents.run["execution"]["source_mount"], "/workspace");
        assert_eq!(documents.run["code_source_id"], code.as_str());
        assert_eq!(
            documents.run[slurm::delivery::KEY]["worker_sha256"],
            worker.as_str()
        );
        assert_eq!(
            documents.run["evaluation"]["protocol"]["code_source_id"],
            code.as_str()
        );
        let binding = Binding {
            project: "demo".into(),
            run_id: "trial".into(),
            attempt_id: "attempt-001".into(),
            project_sha256: digest.clone(),
            run_sha256: canonical::protocol_identity(&documents.run).unwrap(),
            attempt_sha256: canonical::protocol_identity(&documents.attempt).unwrap(),
            source_receipt_sha256: digest.clone(),
            backend_config_sha256: digest.clone(),
        };
        let prepared = super::super::prepare(
            &documents.run,
            &documents.attempt,
            binding,
            &profile,
            &runtime,
            Approval {
                max_gpu_hours: 1.0,
                reason: String::new(),
            },
            // Unlike the fixture hashes, so the plan cannot appear to contain it.
            &"0123456789abcdef".repeat(2),
            "2026-10-29T00:00:00Z",
            "2026-10-29T01:00:00Z",
        )
        .unwrap();
        let path = format!("/shared/ml-exp/bin/workers/{hex}");
        let (manifest, script) = prepared.request.prepared_content().unwrap();
        // The job proves the worker it froze, then starts that one and not the image's.
        assert!(script.contains(&format!("{hex} {path} | sha256sum --check --status")));
        assert!(script.contains(&format!("{path} managed-launch")));
        assert!(!script.contains("/opt/ml-expd/worker"));
        let intent = prepared.request.intent();
        assert_eq!(intent.staging.worker.program, path);
        let staged = slurm::staging::admit(intent, manifest.as_bytes()).unwrap();
        let package = staged.managed;
        assert_eq!(package.config.verify_dataset_contents, with_data);
        if with_data {
            assert_eq!(package.config.datasets[0].receipt, receipts[0]);
            let paths: Value =
                serde_json::from_str(&package.manifest.environment["DATASETS_JSON"]).unwrap();
            assert_eq!(paths["train"], receipts[0].root);
            assert!(!script.contains("--bind"));
        }
        assert_eq!(
            package.config.code_source_id.as_deref(),
            Some(code.as_str())
        );
        assert_eq!(package.config.workdir.to_str(), Some(workdir.as_str()));
        assert_eq!(package.manifest.workdir, workdir);
        assert_eq!(package.manifest.environment["SOURCE_DIR"], workdir);
        assert_eq!(package.manifest.environment["PYTHONDONTWRITEBYTECODE"], "1");
        if torchrun {
            assert_eq!(documents.attempt["command"], json!(["src/train.py"]));
            assert_eq!(
                package.manifest.argv,
                crate::cloud::run::wrap_torchrun(&with_code.command, 8)
            );
            assert_eq!(package.manifest.environment["PYTHONUNBUFFERED"], "1");
            crate::managed::execution_environment(&package.config, &package.manifest).unwrap();
        }

        if launcher == slurm::Launcher::HtRun {
            assert!(script.contains("srun --ntasks-per-node=1 --kill-on-bad-exit=1 ht-run "));
            assert!(script.contains("#SBATCH --gpus-per-node="));
            assert!(!script.contains("apptainer") && !script.contains("SIF_VERIFICATION"));
            let tmp = &package.manifest.environment["TMPDIR"];
            assert!(tmp.starts_with("/shared/") && script.contains(&format!("TMPDIR={tmp} ")));
            assert_eq!(documents.attempt["backend"]["launcher"], "ht-run");
            return;
        }
        assert!(documents.attempt["backend"].get("launcher").is_none());
        assert!(script.contains("SIF_VERIFICATION_FAILED"));
        // Without code the worker is still frozen, and the image holds the code.
        let plain: Request = serde_json::from_value(request()).unwrap();
        let documents = plan(
            "demo",
            &plain,
            &profile,
            &runtime,
            authority(Some(offer)),
            "2026-10-29T00:00:00Z",
        )
        .unwrap();
        assert_eq!(documents.run["execution"]["workdir"], "/workspace");
        assert!(documents.run.get("code_source_id").is_none());
        assert!(
            documents.run[slurm::delivery::KEY]
                .get("code_source_id")
                .is_none()
        );
        // Without delivery, nothing new is written into the Run.
        let documents = plan(
            "demo",
            &plain,
            &profile,
            &runtime,
            authority(None),
            "2026-10-29T00:00:00Z",
        )
        .unwrap();
        assert!(documents.run.get(slurm::delivery::KEY).is_none());
        // A root a job does not bind is refused before anything is written.
        let outside = slurm::delivery::Settings {
            root: "/elsewhere".into(),
        };
        let refused = plan(
            "demo",
            &with_code,
            &profile,
            &runtime,
            authority(Some(Delivery {
                settings: &outside,
                worker_sha256: &worker,
            })),
            "2026-10-29T00:00:00Z",
        )
        .err()
        .unwrap();
        assert_eq!(refused.0, "delivery root");
    }
    #[test]
    fn optional_cloud_policy_is_identity_bound_and_omission_preserves_original_bytes() {
        let base = request();
        let original: Request = serde_json::from_value(base.clone()).unwrap();
        assert!(
            serde_json::to_value(&original)
                .unwrap()
                .get("scheduling")
                .is_none()
        );
        let mut changed = base;
        changed["scheduling"] = json!({"allocation":"allow_idle"});
        let idle: Request = serde_json::from_value(changed.clone()).unwrap();
        assert_eq!(idle.scheduling.as_ref().unwrap().priority, 5);
        assert_ne!(
            idle.identity("demo").unwrap(),
            original.identity("demo").unwrap()
        );
        changed["scheduling"]["priority"] = json!(0);
        assert!(
            serde_json::from_value::<Request>(changed.clone())
                .unwrap()
                .validate("demo")
                .is_err()
        );
        changed["scheduling"]["priority"] = json!(10);
        assert!(
            serde_json::from_value::<Request>(changed)
                .unwrap()
                .validate("demo")
                .is_err()
        );
    }
}

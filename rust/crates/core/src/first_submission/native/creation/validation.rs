//! Validate a creation request and plan its documents.
use super::*;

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

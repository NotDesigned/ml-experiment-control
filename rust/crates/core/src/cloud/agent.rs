//! Reverse-pull worker agent profile, pure request compilers, and `/api/agent/v1/*`
//! wire protocol types. No network, filesystem, or clock I/O lives here.
use super::*;
use crate::state::RunState;

mod messages;
mod provisioning;
pub use messages::{
    ActiveLeaseReport, AgentJobState, AgentRuntimeSpec, ClaimRequest, ClaimResponse, ClaimedExec,
    ClaimedJob, ExecStateReport, ExecStateResponse, GpuHeartbeat, GpuInventory, HeartbeatRequest,
    HeartbeatResponse, JobStateReport, JobStateResponse, RegisterRequest, RegisterResponse,
    gpu_matches_requirement, gpu_model_slug, is_tpu_model,
};
pub use provisioning::{
    CreateAgentTokenRequest, ProvisionerHeartbeatRequest, ProvisionerHeartbeatResponse,
};

pub const PROTOCOL_VERSION: u32 = 1;
pub const TOKEN_PREFIX: &str = "ml_exp_agt_";
pub const DEFAULT_HEARTBEAT_INTERVAL_SECS: u64 = 15;
pub const DEFAULT_LEASE_TTL_SECS: u64 = 120;
/// Read as the default wherever a server stored it.
pub const LEGACY_DEFAULT_LEASE_TTL_SECS: u64 = 45;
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
/// The default lease was 45 seconds until 0.45.19, and every Attempt of that time froze the
/// digest of a profile with that number. How long the server waits for a heartbeat is no part of
/// what an Attempt may do, so the default keeps its first spelling.
fn write_lease_ttl_secs<S: serde::Serializer>(
    lease_ttl_secs: &u64,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_u64(match *lease_ttl_secs {
        DEFAULT_LEASE_TTL_SECS => LEGACY_DEFAULT_LEASE_TTL_SECS,
        chosen => chosen,
    })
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
    #[serde(
        default = "default_lease_ttl_secs",
        serialize_with = "write_lease_ttl_secs"
    )]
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
        if !job.oss_mounts.is_empty() {
            return Err(Error("object store mounts need PAI"));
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

#[cfg(test)]
mod tests;

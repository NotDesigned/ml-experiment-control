//! Native admission of an already-authored first Run/Attempt. Effects and
//! materialization receipts are supplied by the service; no caller script is
//! accepted in place of the command frozen in the scientific manifest.
use crate::{canonical, identity, slurm};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use slurm::helper::{self, FrozenIntent, Request, Scope, Target};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("native first submission admission failed: {0}")]
pub struct Error(pub &'static str);
pub type Result<T> = std::result::Result<T, Error>;
const FORMAT: &str = "native-first-submission.v1";
pub mod creation;
pub mod retry;

mod preparing;
pub use preparing::{definition, prepare};

/// Project committed native submission evidence into an otherwise unsubmitted
/// Run read. This never refreshes a provider or replaces an existing scheduler
/// state. A receipt proves the recorded observation, not current liveness.
pub fn project_run(mut run: Value, submission: &Value) -> Result<Value> {
    let id = field(submission, "submission_id")?;
    crate::operations::validate_action_id(id).map_err(|_| Error("Submission identity"))?;
    if submission["project"] != run["project"]
        || submission["run_id"] != run["run_id"]
        || submission["attempt_id"] != run["current_attempt_id"]
        || submission["operation"] != "SUBMIT_RUN"
        || submission["status"] != submission["execution"]["status"]
    {
        return Err(Error("Submission scope"));
    }
    run["native_submission"] = json!({"submission_id":id,"status":submission["status"],"source":"native-action-commit","next_action":submission["next_action"]});
    if let Some(phase) = serde_json::from_value::<slurm::delivery::DispatchPhase>(
        submission["dispatch_phase"].clone(),
    )
    .ok()
    .filter(|_| {
        matches!(
            submission["status"].as_str(),
            Some("PREPARED" | "EXECUTING")
        ) && submission["next_action"] == "WAIT"
    }) {
        run["native_submission"]["dispatch_phase"] = json!(phase);
    }
    let cancelled = submission["cancellation"]["termination_verified"] == true;
    if !cancelled
        && submission["native_scheduler_observation"] != true
        && !matches!(
            run["evidence"]["scheduler"]["state"].as_str(),
            None | Some("UNKNOWN" | "NOT_SUBMITTED")
        )
    {
        return Ok(run);
    }
    let (state, detail, at) = match submission["status"].as_str() {
        Some("PREPARED") => {
            if let Some(reason) = submission.get("delivery_failure") {
                if let Ok(failure) =
                    serde_json::from_value::<slurm::delivery::DeliveryFailure>(reason.clone())
                {
                    run["native_submission"]["delivery_failure"] = json!(failure);
                }
            }
            return Ok(run);
        }
        Some("EXECUTING" | "RECONCILE_REQUIRED") => (
            json!("UNKNOWN"),
            json!({"diagnostic":"SUBMISSION_UNCERTAIN","submission_id":id}),
            Value::Null,
        ),
        Some("VERIFIED") => {
            let status: slurm::JobStatus = serde_json::from_value(
                submission["execution"]["result"]["observation"]["status"].clone(),
            )
            .map_err(|_| Error("scheduler receipt"))?;
            status.validate().map_err(|_| Error("scheduler receipt"))?;
            if status.job_id.as_str()
                != field(
                    &submission["execution"]["result"]["submission"],
                    "backend_job_id",
                )?
                || status.scheduler_name
                    != slurm::scheduler_job_name(
                        field(&run, "run_id")?,
                        field(submission, "attempt_id")?,
                    )
                    .map_err(|_| Error("scheduler name"))?
            {
                return Err(Error("scheduler binding"));
            }
            let status = if cancelled {
                let cancellation: slurm::cancellation::State = decode(&submission["cancellation"])?;
                cancellation
                    .validate()
                    .map_err(|_| Error("cancellation receipt"))?;
                let terminal = cancellation
                    .observation
                    .ok_or(Error("cancellation observation"))?
                    .status;
                if terminal.job_id != status.job_id
                    || terminal.ssh_alias != status.ssh_alias
                    || terminal.scheduler_name != status.scheduler_name
                    || terminal.partition != status.partition
                    || !terminal.state.is_terminal()
                    || run["evidence"]["scheduler"]["state"]
                        .as_str()
                        .is_some_and(|state| {
                            matches!(state, "SUCCEEDED" | "FAILED" | "CANCELLED" | "PREEMPTED")
                                && serde_json::to_value(terminal.state).ok().as_ref()
                                    != Some(&json!(state))
                        })
                {
                    return Err(Error("cancellation scope or terminal conflict"));
                }
                terminal
            } else {
                status
            };
            let state = serde_json::to_value(status.state).map_err(|_| Error("scheduler state"))?;
            let at = serde_json::to_value(&status.observed_at)
                .map_err(|_| Error("scheduler timestamp"))?;
            let detail = json!({"backend":submission["execution"]["result"]["submission"]["backend"],"backend_job_id":status.job_id,
                "raw_state":status.raw_state,"partition":status.partition,"elapsed":status.elapsed,"exit_code":status.exit_code,"reason":status.reason,"queue":status.queue,"submission_id":id});
            (state, detail, at)
        }
        _ => return Err(Error("Submission state")),
    };
    run["scheduler_state"] = state.clone();
    run["is_terminal"] = json!(matches!(
        state.as_str(),
        Some("SUCCEEDED" | "FAILED" | "CANCELLED" | "PREEMPTED")
    ));
    let source = if submission["native_scheduler_observation"] == true {
        "native-scheduler-observation"
    } else {
        "native-action-commit"
    };
    run["evidence"]["scheduler"] = json!({"state":state,"attempt_id":submission["attempt_id"],"detail":detail,"as_of":at,
        "source":source,"stale":if at.is_null(){Value::Null}else{json!(true)},"freshness":if at.is_null(){"UNKNOWN"}else{"STALE"},
        "stale_reason":if source=="native-action-commit"{"committed observation; no provider refresh on GET"}else{"cached observation; no provider refresh on GET"},"evidence_availability":{"availability":"PRESENT","source":source,"submission_id":id}});
    Ok(run)
}

/// Exact Attempt views consume the same committed scheduler evidence as Run
/// views. A historical Attempt never borrows another Attempt's receipt, and a
/// scheduler terminal state never becomes process or publication evidence.
pub fn project_attempt(mut value: Value, submission: &Value, scope: &Scope) -> Result<Value> {
    scope.validate().map_err(|_| Error("observation scope"))?;
    let collection = value["project"] == scope.project
        && value["run_id"] == scope.run_id
        && value["attempt_id"] == scope.attempt_id;
    let shown = value["scope"]["project"] == scope.project
        && value["scope"]["scope_type"] == "attempt"
        && value["scope"]["object_id"] == format!("{}::{}", scope.run_id, scope.attempt_id)
        && value["run_id"] == scope.run_id
        && value["attempt"]["attempt_id"] == scope.attempt_id;
    if !collection && !shown {
        return Err(Error("observation scope"));
    }
    let projected = project_run(
        json!({"project":scope.project,"run_id":scope.run_id,
        "current_attempt_id":scope.attempt_id,"evidence":value["evidence"]}),
        submission,
    )?;
    value["evidence"] = projected["evidence"].clone();
    value["native_submission"] = projected["native_submission"].clone();
    if shown
        && projected["scheduler_state"].is_string()
        && (submission["cancellation"]["termination_verified"] == true
            || submission["native_scheduler_observation"] == true
            || matches!(
                value["attempt"]["state"].as_str(),
                None | Some("UNKNOWN" | "NOT_SUBMITTED")
            ))
    {
        value["attempt"]["state"] = projected["scheduler_state"].clone();
        value["attempt"]["backend_job_id"] =
            projected["evidence"]["scheduler"]["detail"]["backend_job_id"].clone();
    }
    Ok(value)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    #[default]
    Slurm,
    Baremetal,
}
impl BackendKind {
    pub fn is_slurm(&self) -> bool {
        matches!(self, Self::Slurm)
    }
    pub fn is_baremetal(&self) -> bool {
        matches!(self, Self::Baremetal)
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Slurm => "slurm",
            Self::Baremetal => "baremetal",
        }
    }
}
fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default, skip_serializing_if = "slurm::Launcher::is_apptainer")]
    pub launcher: slurm::Launcher,
    #[serde(default, skip_serializing_if = "slurm::GpuRequest::is_typed")]
    pub gpu_request: slurm::GpuRequest,
    #[serde(default, skip_serializing_if = "BackendKind::is_slurm")]
    pub kind: BackendKind,
    pub target: Target,
    pub ssh_alias: String,
    pub partition: String,
    pub account: String,
    pub qos: String,
    pub gpu_type: String,
    pub mount_root: String,
    pub run_root: String,
    pub data_root: String,
    pub max_gpus: u32,
    pub max_cpus: u32,
    pub max_memory_gb: u32,
    pub max_walltime_seconds: u64,
}

/// A published code+environment image, already materialized by the builder
/// shell, or an operator-registered prebuilt image on a bare-metal host.
/// This is trusted operator/builder evidence, never an API assertion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Runtime {
    pub runtime_id: String,
    #[serde(default)]
    pub source_id: String,
    pub image_id: String,
    #[serde(default)]
    pub sif_path: String,
    #[serde(default)]
    pub sif_sha256: String,
    #[serde(default)]
    pub oci_image: String,
    pub worker: slurm::managed::Runtime,
    /// Source directory inside the immutable image.
    pub source_dir: String,
    /// Operator-registered shared image (e.g. pre-installed Ascend container on
    /// bare metal) where each Run supplies its own `code_source_id`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub prebuilt: bool,
    /// Optional human-friendly alias (e.g. `"mindspeed-mm"`) exposed in `GET /api/executors`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Runtime {
    pub fn is_host_runtime(&self) -> bool {
        self.prebuilt
            && self.sif_sha256.is_empty()
            && self.sif_path.is_empty()
            && self.oci_image.is_empty()
            && self
                .worker
                .runtime_environment
                .iter()
                .any(|k| k == "CUDA_VISIBLE_DEVICES")
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Approval {
    pub max_gpu_hours: f64,
    #[serde(default)]
    pub reason: String,
}

/// Raw hashes are filesystem observations, not the scientific JSON identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
    pub project_sha256: String,
    pub run_sha256: String,
    pub attempt_sha256: String,
    pub source_receipt_sha256: String,
    pub backend_config_sha256: String,
}

// Manifest contents and private requests deliberately have no Debug output.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prepared {
    pub format: String,
    pub definition_sha256: String,
    pub binding: Binding,
    pub approval: Approval,
    pub plan: Value,
    pub request: Request,
}

fn digest<T: Serialize>(value: &T) -> Result<String> {
    canonical::protocol_identity(&serde_json::to_value(value).map_err(|_| Error("encoding"))?)
        .map_err(|_| Error("encoding"))
}
fn field<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or(Error("manifest field"))
}
fn decode<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T> {
    serde_json::from_value(value.clone()).map_err(|_| Error("manifest schema"))
}
pub fn slot(project: &str, run: &str) -> Result<String> {
    identity::validate_id(project).map_err(|_| Error("project"))?;
    identity::validate_id(run).map_err(|_| Error("run"))?;
    digest(&json!({"format":FORMAT,"project":project,"run_id":run})).map(|value| value[7..].into())
}
/// Preserve the original first-Attempt filename; every continuation has its own
/// immutable slot so historical reads cannot resolve the current Attempt.
pub fn attempt_slot(project: &str, run: &str, attempt: &str) -> Result<String> {
    retry::number(attempt)?;
    let original = slot(project, run)?;
    Ok(if attempt == "attempt-001" {
        original
    } else {
        format!("{original}.{attempt}")
    })
}
impl Profile {
    pub fn validate(&self) -> Result<()> {
        self.target.validate().map_err(|_| Error("target"))?;
        if self.kind.is_baremetal()
            && (!self.launcher.is_apptainer() || !self.gpu_request.is_typed())
        {
            return Err(Error("Slurm policy on baremetal"));
        }
        if [
            &self.ssh_alias,
            &self.partition,
            &self.account,
            &self.qos,
            &self.gpu_type,
        ]
        .iter()
        .any(|value| !slurm::component(value))
            || !slurm::absolute_path(&self.mount_root)
            || self.mount_root == "/"
            || !slurm::path_within(&self.run_root, &self.mount_root)
            || !slurm::path_within(&self.data_root, &self.mount_root)
            || self.run_root == self.data_root
            || self.max_gpus == 0
            || self.max_cpus == 0
            || self.max_memory_gb == 0
            || self.max_walltime_seconds == 0
            || self.max_walltime_seconds > 1000 * 3600
        {
            return Err(Error("profile"));
        }
        Ok(())
    }
}

/// Parse the actual stored manifest. Neither a client nor an outer adapter can
/// replace its argv/resources/backend with a separately supplied JobSpec.
pub fn job(run: &Value, binding: &Binding) -> Result<slurm::JobSpec> {
    Ok(slurm::JobSpec {
        run_id: binding.run_id.clone(),
        attempt_id: binding.attempt_id.clone(),
        image_id: field(run, "image_id")?.into(),
        backend: decode(&run["backend"])?,
        storage: decode(&run["storage"])?,
        resources: decode(&run["resources"])?,
        execution: decode(&run["execution"])?,
        command: decode(&run["command"])?,
    })
}

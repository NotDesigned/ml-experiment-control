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

/// Only expose fixed transfer phases and lengths from an identity-checked read.
pub fn delivery_progress(snapshot: &Value) -> Option<Value> {
    let progress = &snapshot["delivery_progress"];
    let phase = progress["phase"].as_str()?;
    if !matches!(phase, "UPLOADING_WORKER" | "UPLOADING_CODE") {
        return None;
    }
    let length = progress["total_bytes"].as_u64()?;
    Some(json!({"phase":phase,"total_bytes":length}))
}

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
            if let Some(progress) = delivery_progress(submission) {
                run["native_submission"]["delivery_progress"] = progress;
            } else if let Some(reason) = submission.get("delivery_failure") {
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
/// The worker a job runs: the one its Run froze on shared storage, else the image's own.
fn frozen_worker(
    attempt: &Value,
    runtime: &Runtime,
) -> Result<(Option<slurm::delivery::Frozen>, slurm::managed::Runtime)> {
    let delivery =
        slurm::delivery::Frozen::from_document(attempt).map_err(|_| Error("frozen delivery"))?;
    let mut worker = runtime.worker.clone();
    if let Some(frozen) = &delivery {
        worker.program = frozen.worker_path();
    }
    Ok((delivery, worker))
}
fn comparable(value: &Value) -> Result<Value> {
    let mut value = value.as_object().cloned().ok_or(Error("manifest"))?;
    for key in ["attempt_id", "created_at", "attempt_created_at"] {
        value.remove(key);
    }
    Ok(Value::Object(value))
}
pub fn definition(
    run: &Value,
    attempt: &Value,
    binding: &Binding,
    profile: &Profile,
    runtime: &Runtime,
    approval: &Approval,
) -> Result<String> {
    profile.validate()?;
    if !approval.max_gpu_hours.is_finite() {
        return Err(Error("nonfinite cost metadata"));
    }
    identity::validate_id(&binding.project).map_err(|_| Error("project"))?;
    slot(&binding.project, &binding.run_id)?;
    retry::number(&binding.attempt_id)?;
    for hash in [
        &binding.project_sha256,
        &binding.run_sha256,
        &binding.attempt_sha256,
        &binding.source_receipt_sha256,
        &binding.backend_config_sha256,
    ] {
        if !helper::valid_digest(hash) {
            return Err(Error("observed hash"));
        }
    }
    for value in [run, attempt] {
        if value["schema_version"] != 1
            || field(value, "project")? != binding.project
            || field(value, "run_id")? != binding.run_id
            || !value.get("resume").is_none_or(Value::is_null)
        {
            return Err(Error("manifest identity"));
        }
    }
    let continuation = binding.attempt_id != "attempt-001";
    if continuation {
        let receipt = retry::validate_attempt(run, attempt, binding)?;
        if receipt.backend_id != profile.target.backend_id {
            return Err(Error("retry backend"));
        }
    }
    if field(attempt, "attempt_id")? != binding.attempt_id
        || run.get("attempt_id").is_some()
        || !continuation && comparable(run)? != comparable(attempt)?
        || !run
            .get("inputs")
            .is_none_or(|v| v.is_array() && v.as_array().unwrap().is_empty())
        || !run
            .get("assets")
            .is_none_or(|v| v.is_array() && v.as_array().unwrap().is_empty())
    {
        return Err(Error("unsupported first Attempt or unmaterialized input"));
    }
    crate::sources::validate_source_id(field(run, "source_id")?).map_err(|_| Error("source"))?;
    match (
        attempt.get("resume_from").filter(|v| !v.is_null()),
        attempt.get("native_checkpoint"),
    ) {
        (Some(reference), Some(value)) => {
            let reference: crate::checkpoints::Reference = decode(reference)?;
            slurm::staging::select_checkpoint(
                &reference,
                value,
                &binding.project,
                &profile.target.storage_scope,
                &profile.run_root,
                attempt.get(slurm::staging::ARCHIVE),
            )
            .map_err(|_| Error("checkpoint scope or identity"))?;
            if reference.run_id == binding.run_id && !continuation {
                return Err(Error("checkpoint restore"));
            }
        }
        (None, None) if attempt.get(slurm::staging::ARCHIVE).is_none() => {}
        _ => return Err(Error("checkpoint evidence")),
    }
    let spec = job(attempt, binding)?;
    spec.validate().map_err(|_| Error("job"))?;
    let datasets = crate::datasets::document_mounts(
        run,
        &binding.project,
        &profile.target,
        &spec.storage.project_data_root,
    )
    .map_err(|_| Error("dataset bindings"))?;
    let (delivery, worker) = frozen_worker(attempt, runtime)?;
    if slurm::delivery::Frozen::from_document(run).map_err(|_| Error("frozen delivery"))?
        != delivery
        || delivery
            .as_ref()
            .is_some_and(|frozen| !slurm::path_within(&frozen.root, &profile.mount_root))
        || run.get("code_source_id").and_then(Value::as_str)
            != delivery
                .as_ref()
                .and_then(|frozen| frozen.code_source_id.as_deref())
    {
        return Err(Error("frozen delivery"));
    }
    slurm::managed::document_package(
        &Scope {
            project: binding.project.clone(),
            run_id: binding.run_id.clone(),
            attempt_id: binding.attempt_id.clone(),
        },
        &spec,
        &worker,
        attempt,
        &datasets,
    )
    .map_err(Error)?;
    let gpu = slurm::parse_gres(&spec.backend.gres).map_err(|_| Error("GPU request"))?;
    let seconds = slurm::walltime_seconds(&spec.backend.time).map_err(|_| Error("walltime"))?;
    if spec.storage.run_dir
        != format!(
            "{}/{}/{}",
            profile.run_root.trim_end_matches('/'),
            binding.project,
            binding.run_id
        )
        || spec.storage.project_data_root
            != format!(
                "{}/{}",
                profile.data_root.trim_end_matches('/'),
                binding.project
            )
        || [
            &spec.backend.apptainer_cache_dir,
            &spec.backend.apptainer_tmp_dir,
        ]
        .into_iter()
        .any(|v| {
            v.as_deref()
                .is_some_and(|v| !slurm::path_within(v, &profile.mount_root))
        })
        || spec.backend.ssh_alias != profile.ssh_alias
        || spec.backend.partition != profile.partition
        || spec.backend.account != profile.account
        || spec.backend.qos != profile.qos
        || spec.backend.mount_root != profile.mount_root
        || gpu.gpu_type != profile.gpu_type
        || spec.resources.gpus > profile.max_gpus
        || spec.resources.cpus > profile.max_cpus
        || spec
            .resources
            .memory_gb
            .is_none_or(|v| v > profile.max_memory_gb)
        || seconds > profile.max_walltime_seconds
    {
        return Err(Error("backend policy or GPU budget"));
    }
    let baremetal = profile.kind.is_baremetal();
    if spec.backend.is_baremetal() != baremetal
        || profile.gpu_request != spec.backend.gpu_request
        || profile.launcher != spec.backend.launcher
    {
        return Err(Error("backend kind"));
    }
    let expected_source = if runtime.prebuilt {
        run.get("code_source_id")
            .and_then(Value::as_str)
            .ok_or(Error("prebuilt runtime requires code_source_id"))?
    } else {
        runtime.source_id.as_str()
    };
    if expected_source != field(run, "source_id")?
        || runtime.image_id != spec.image_id
        || (!profile.launcher.is_apptainer()
            && (!runtime.is_host_runtime()
                || delivery
                    .as_ref()
                    .and_then(slurm::delivery::Frozen::workdir)
                    .is_none()
                || attempt.get("data_preparation").is_some()))
        || (!baremetal
            && profile.launcher.is_apptainer()
            && (runtime.sif_path != spec.backend.sif_path
                || !helper::valid_digest(&runtime.sif_sha256)))
        || (profile.launcher.is_apptainer()
            && spec.backend.oci_image.as_deref() != Some(&runtime.oci_image))
        || !slurm::absolute_path(&runtime.source_dir)
        || spec.execution.workdir
            != delivery
                .as_ref()
                .and_then(slurm::delivery::Frozen::workdir)
                .unwrap_or_else(|| runtime.source_dir.clone())
        || field(&run["container"], "runtime_id")? != runtime.runtime_id
        || !runtime
            .runtime_id
            .strip_prefix("runtime.")
            .is_some_and(|v| {
                v.len() == 64
                    && v.bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })
    {
        return Err(Error("published runtime"));
    }
    digest(
        &json!({"format":FORMAT,"binding":binding,"profile":profile,"runtime":runtime,"approval":approval,
        "run":run,"attempt":attempt}),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare(
    run: &Value,
    attempt: &Value,
    binding: Binding,
    profile: &Profile,
    runtime: &Runtime,
    approval: Approval,
    token: &str,
    now: &str,
    expires: &str,
) -> Result<Prepared> {
    let definition_sha256 = definition(run, attempt, &binding, profile, runtime, &approval)?;
    let start = OffsetDateTime::parse(now, &Rfc3339).map_err(|_| Error("time"))?;
    let end = OffsetDateTime::parse(expires, &Rfc3339).map_err(|_| Error("time"))?;
    if end <= start || end - start > time::Duration::hours(24) {
        return Err(Error("gate window"));
    }
    let manifest = canonical::text(attempt).map_err(|_| Error("encoding"))?;
    let spec = job(attempt, &binding)?;
    let datasets = crate::datasets::document_mounts(
        run,
        &binding.project,
        &profile.target,
        &spec.storage.project_data_root,
    )
    .map_err(|_| Error("dataset bindings"))?;
    let scope = Scope {
        project: binding.project.clone(),
        run_id: binding.run_id.clone(),
        attempt_id: binding.attempt_id.clone(),
    };
    let (delivery, worker) = frozen_worker(attempt, runtime)?;
    let package = slurm::managed::plan_for_document(&scope, &spec, &worker, attempt, &datasets)
        .map_err(|_| Error("managed launch"))?;
    let mut launch_spec = spec.clone();
    launch_spec.command =
        slurm::managed::command(&package, &worker).map_err(|_| Error("managed launch command"))?;
    let scheduler_name = slurm::scheduler_job_name(&binding.run_id, &binding.attempt_id)
        .map_err(|_| Error("scheduler name"))?;
    let script = if profile.kind.is_baremetal() {
        let walltime = slurm::walltime_seconds(&spec.backend.time).map_err(|_| Error("time"))?;
        let attempt_dir = format!("{}/attempts/{}", spec.storage.run_dir, binding.attempt_id);
        let submission_marker =
            identity::submission_marker(token).map_err(|_| Error("submission marker"))?;
        let dataset_roots: Vec<String> = datasets
            .iter()
            .map(|m| m.receipt.root.clone())
            .chain(package.config.shared_datasets.values().cloned())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let plan = crate::baremetal::LaunchPlan {
            format: crate::baremetal::LAUNCH_FORMAT.into(),
            job_name: scheduler_name.clone(),
            submission_marker,
            image: runtime.oci_image.clone(),
            image_id: runtime.image_id.clone(),
            npus: spec.resources.gpus,
            cpus: spec.resources.cpus,
            memory_gb: spec.resources.memory_gb,
            walltime_seconds: walltime,
            mount_root: spec.backend.mount_root.clone(),
            run_dir: spec.storage.run_dir.clone(),
            attempt_dir,
            attempt_sha256: helper::sha256_bytes(manifest.as_bytes()),
            worker_path: worker.program.clone(),
            worker_sha256: delivery.as_ref().map(|d| d.worker_sha256.clone()),
            workdir: spec.execution.workdir.clone(),
            dataset_roots,
            command: launch_spec.command.clone(),
        };
        plan.encode().map_err(|_| Error("baremetal launch plan"))?
    } else {
        let attempt_path = format!(
            "{}/attempts/{}/attempt.json",
            spec.storage.run_dir, binding.attempt_id
        );
        let verify = format!(
            "if ! printf '%s  %s\\n' {} {} | sha256sum --check --status; then\n  printf '%s\\n' 'ML_EXPD_STAGING=FAILED code=ATTEMPT_VERIFICATION_FAILED' >&2\n  exit 78\nfi\nprintf '%s\\n' ML_EXPD_STAGING=READY\n",
            slurm::shell_quote(&helper::sha256_bytes(manifest.as_bytes())[7..])
                .map_err(|_| Error("Attempt hash"))?,
            slurm::shell_quote(&attempt_path).map_err(|_| Error("Attempt path"))?,
        );
        let verify = if profile.launcher.is_apptainer() {
            format!(
                "{verify}if ! printf '%s  %s\\n' {} {} | sha256sum --check --status; then\n  printf '%s\\n' 'ML_EXPD_RUNTIME=FAILED code=SIF_VERIFICATION_FAILED' >&2\n  exit 78\nfi\nprintf '%s\\n' ML_EXPD_RUNTIME=VERIFIED\n",
                slurm::shell_quote(&runtime.sif_sha256[7..]).map_err(|_| Error("SIF hash"))?,
                slurm::shell_quote(&runtime.sif_path).map_err(|_| Error("SIF path"))?
            )
        } else {
            verify
        };
        // The worker a Run froze is the file of that hash, or the job stops before it starts.
        let verify = match &delivery {
            Some(frozen) => format!(
                "{verify}if ! printf '%s  %s\\n' {} {} | sha256sum --check --status; then\n  printf '%s\\n' 'ML_EXPD_WORKER=FAILED code=WORKER_VERIFICATION_FAILED' >&2\n  exit 78\nfi\nprintf '%s\\n' ML_EXPD_WORKER=VERIFIED\n",
                slurm::shell_quote(&frozen.worker_sha256[7..]).map_err(|_| Error("worker hash"))?,
                slurm::shell_quote(&frozen.worker_path()).map_err(|_| Error("worker path"))?
            ),
            None => verify,
        };
        slurm::render_checked_job(
            &launch_spec,
            Some(token),
            &datasets,
            &package.config.shared_datasets,
            &verify,
        )
        .map_err(|_| Error("script"))?
    };
    let request = Request::prepare(
        FrozenIntent {
            target: profile.target.clone(),
            staging: slurm::staging::Requirement {
                runs_root: profile.run_root.clone(),
                worker,
            },
            scope,
            submission_token: token.into(),
            scheduler_name,
            manifest_sha256: helper::sha256_bytes(manifest.as_bytes()),
            script_sha256: helper::sha256_bytes(script.as_bytes()),
        },
        manifest,
        script,
    )
    .map_err(|_| Error("helper request"))?;
    let plan=slurm::action::prepare(json!({"operation":"SUBMIT_RUN","scope":{"project":binding.project,"scope_type":"run","object_id":binding.run_id},
        "run_id":binding.run_id,"attempt_id":binding.attempt_id,"execution_campaign_sha256":binding.run_sha256,
        "execution_manifest_sha256":request.intent().manifest_sha256,"ready":true,"gates":[],"created_at":now,"gate_expires_at":expires,
        "native_admission":{"format":FORMAT,"definition_sha256":definition_sha256,"binding":binding,"approval":approval},
        "preflight_summary":{"backend":profile.target.backend_id,"resources":run["resources"],"time":run["backend"]["time"],"max_gpu_hours":approval.max_gpu_hours},
    }),&request).map_err(|_|Error("Action"))?;
    Ok(Prepared {
        format: FORMAT.into(),
        definition_sha256,
        binding,
        approval,
        plan,
        request,
    })
}
impl Prepared {
    pub fn validate(&self) -> Result<()> {
        if self.format != FORMAT
            || !helper::valid_digest(&self.definition_sha256)
            || self.plan["native_admission"]
                != json!({"format":FORMAT,"definition_sha256":self.definition_sha256,"binding":self.binding,"approval":self.approval})
            || self.plan["scope"]["project"] != self.binding.project
            || self.plan["run_id"] != self.binding.run_id
            || self.plan["attempt_id"] != self.binding.attempt_id
        {
            return Err(Error("prepared binding"));
        }
        slurm::action::validate(&self.plan, &self.request).map_err(|_| Error("prepared Action"))
    }
}

//! Backend-neutral cloud Run authorship. Provider configuration and runtime
//! receipts are trusted inputs, never fields supplied by the HTTP caller.
use super::*;
pub use crate::first_submission::native::creation::Request as Create;
use crate::first_submission::native::{
    Binding,
    creation::{Documents, Request},
};

/// Why a Run that names its own GPUs is refused.
pub const DEVICE_ENVIRONMENT: &str = "cloud device environment";

mod execution;
pub use execution::{execution, wrap_torchrun};

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Runtime {
    pub runtime_id: String,
    pub source_id: String,
    pub image: String,
    pub source_dir: String,
    pub worker_path: String,
    pub worker_sha256: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub prebuilt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub default: bool,
}
impl Runtime {
    pub fn validate(&self) -> Result<()> {
        crate::sources::validate_source_id(&self.source_id).map_err(|_| Error("source ID"))?;
        if !self
            .runtime_id
            .strip_prefix("runtime.")
            .is_some_and(|s| helper::valid_digest(&format!("sha256:{s}")))
            || !helper::valid_digest(&self.worker_sha256)
        {
            return Err(Error("runtime receipt"));
        }
        absolute_path(&self.source_dir)?;
        absolute_path(&self.worker_path)?;
        Job {
            project: "check".into(),
            run_id: "check".into(),
            attempt_id: "attempt-001".into(),
            submission_token: "0".repeat(32),
            source_id: self.source_id.clone(),
            image: self.image.clone(),
            command: vec!["true".into()],
            gpus: 0,
            cpus: 1,
            memory_gb: 1,
            max_time_seconds: 1,
            priority: 5,
            read_only_storage: false,
            oss_mounts: BTreeMap::new(),
        }
        .validate()
    }
}
pub struct Authority<'a> {
    pub project_sha256: &'a str,
    pub source_receipt_sha256: &'a str,
    pub profile_sha256: &'a str,
    pub tracking_route: &'a Value,
    pub target: &'a helper::Target,
    pub run_root: &'a str,
    pub data_root: &'a str,
    pub datasets: &'a [crate::datasets::Receipt],
    pub checkpoint: Option<&'a Value>,
    /// Verified source `(storage_scope, state_root)` when restoring an OSS-archived
    /// checkpoint across executors (`source_executor != target_executor`). When `None`,
    /// the checkpoint must belong to `target.storage_scope` and `run_root`.
    pub checkpoint_source_scope: Option<(&'a str, &'a str)>,
}
pub fn documents(
    project: &str,
    request: &Request,
    runtime: &Runtime,
    authority: Authority<'_>,
    now: &str,
) -> Result<Documents> {
    request
        .validate(project)
        .map_err(|_| Error("Run request"))?;
    if crate::environment::device_key(&request.env).is_some() {
        return Err(Error(DEVICE_ENVIRONMENT));
    }
    runtime.validate()?;
    time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
        .map_err(|_| Error("Run time"))?;
    if request.runtime_id != runtime.runtime_id
        || [
            authority.project_sha256,
            authority.source_receipt_sha256,
            authority.profile_sha256,
        ]
        .into_iter()
        .any(|s| !helper::valid_digest(s))
    {
        return Err(Error("cloud Run authority or unsupported input"));
    }
    let datasets = crate::datasets::select(
        &request.data,
        authority.datasets,
        project,
        authority.target,
        authority.data_root,
    )
    .map_err(|_| Error("cloud dataset scope"))?;
    crate::datasets::manifest_budget(&datasets)
        .map_err(|_| Error(crate::datasets::ManifestsTooLarge::CAUSE))?;
    match (&request.resume_from, authority.checkpoint) {
        (None, None) => {}
        (Some(reference), Some(value)) => {
            let local_state_root = format!(
                "{}/{}/{}/{}/state",
                authority.run_root, project, reference.run_id, reference.attempt_id
            );
            let (expected_scope, expected_state_root) = match authority.checkpoint_source_scope {
                Some((scope, state_root)) => (scope, state_root),
                None => (
                    authority.target.storage_scope.as_str(),
                    local_state_root.as_str(),
                ),
            };
            crate::checkpoints::selected_at(
                reference,
                value,
                project,
                expected_scope,
                expected_state_root,
            )
            .map_err(|_| Error("cloud checkpoint scope"))?;
        }
        _ => return Err(Error("cloud restore evidence")),
    }
    let mut protocol = json!({"source_id":runtime.source_id,"image":runtime.image,"runtime_id":runtime.runtime_id,
        "command":request.command,"parameters":request.parameters,"seed":request.seed,"evaluation":request.evaluation,"metrics_schema":request.metrics_schema});
    if let Some(plan) = &request.periodic_eval {
        // Two different evaluators must never silently share a scientific protocol.
        protocol["periodic_eval"] = json!({"label":plan.label,"command":plan.command,"executor":plan.executor,"runtime_id":plan.runtime_id});
    }
    request.record_protocol(&mut protocol);
    let protocol_id = digest(&protocol)?;
    // Validate arbitrary project schemas without inventing scientific metrics.
    crate::metrics::MetricSchema::from_value(&request.metrics_schema.to_value())
        .map_err(|_| Error("metric schema"))?;
    let campaign = request
        .group
        .clone()
        .unwrap_or_else(|| format!("run-{}", request.run_id));
    let mut run = json!({"schema_version":1,"project":project,"run_id":request.run_id,"created_at":now,
        "source_id":runtime.source_id,"image_id":runtime.image,"config_path":"request.json","seed":request.seed,"campaign":campaign,
        "parameters":request.parameters,"backend":{"kind":"cloud","executor":request.executor},"resources":request.resources,
        "container":{"runtime_id":runtime.runtime_id},"command":request.command,"inputs":[],"assets":[],"native_cloud":{"walltime_seconds":request.walltime_seconds},
        "evaluation":{"protocol":protocol,"protocol_id":protocol_id,"metrics_schema":request.metrics_schema},"tracking_route":authority.tracking_route,
        "native_creation":{"format":"native-cloud-run.v1","request_sha256":request.identity(project).map_err(|_|Error("Run request hash"))?,
            "project_sha256":authority.project_sha256,"source_receipt_sha256":authority.source_receipt_sha256,"backend_config_sha256":authority.profile_sha256,
            "runtime_sha256":digest(&json!(runtime))?}});
    request.record_description(&mut run, &datasets, authority.checkpoint);
    if !request.env.is_empty() {
        run["env"] = json!(request.env);
    }
    run["native_cloud"]["data_root"] = json!(authority.data_root);
    run["native_cloud"]["target"] = json!(authority.target);
    if let Some(policy) = &request.scheduling {
        run["native_cloud"]["scheduling"] = json!(policy);
    }
    if request.keep_state {
        run["native_cloud"]["keep_state"] = json!(true);
    }
    if request.auto_purge_state_on_success {
        run["native_cloud"]["auto_purge_state_on_success"] = json!(true);
    }
    if request.periodic_eval.is_some() {
        run["native_cloud"]["periodic_eval"] = json!(true);
    }
    if let Some(glob) = &request.checkpoint_glob {
        run["native_cloud"]["checkpoint_glob"] = json!(glob);
    }
    if let Some(mode) = request.checkpoint_archive {
        run["native_cloud"]["checkpoint_archive_mode"] = json!(mode);
    }
    if request.retry_on_preempt > 0 {
        run["native_cloud"]["retry_on_preempt"] = json!(request.retry_on_preempt);
    }
    if request.max_continuations > 0 {
        run["native_cloud"]["max_continuations"] = json!(request.max_continuations);
    }
    request.record_options(&mut run["native_cloud"]);
    // An Attempt is a copy of this document, so a retry or a resume keeps this code.
    if let Some(code) = &request.code_source_id {
        run["code_source_id"] = json!(code);
    }
    let mut attempt = run.clone();
    attempt["attempt_id"] = json!("attempt-001");
    Ok(Documents {
        run,
        attempt,
        status: json!({"project":project,"run_id":request.run_id,"attempt_id":"attempt-001","state":"NOT_SUBMITTED","updated_at":now}),
        request: json!(request),
    })
}

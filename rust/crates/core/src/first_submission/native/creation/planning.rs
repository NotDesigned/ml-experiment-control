//! Plan a Run with its checkpoint archive policy.
use super::*;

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

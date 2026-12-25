//! Compile and prepare the first submission of a Run.
use super::*;

/// The worker a job runs: the one its Run froze on shared storage, else the image's own.
pub(super) fn frozen_worker(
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

pub(super) fn comparable(value: &Value) -> Result<Value> {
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
        "preflight_summary":{"backend":profile.target.backend_id,"resources":attempt["resources"],"time":run["backend"]["time"],"max_gpu_hours":approval.max_gpu_hours},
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

//! Compile the execution of a frozen Run.
use super::*;

#[allow(clippy::too_many_arguments)]
pub fn execution(
    run: &Value,
    attempt: &Value,
    binding: Binding,
    runtime: &Runtime,
    root: &str,
    token: &str,
    allocation: pai::Allocation,
    channel: exchange::Channel,
) -> Result<action::Execution> {
    runtime.validate()?;
    let project = &binding.project;
    let run_id = &binding.run_id;
    let attempt_id = &binding.attempt_id;
    let mut parent = attempt.clone();
    parent
        .as_object_mut()
        .ok_or(Error("Attempt object"))?
        .remove("attempt_id");
    if run["native_creation"]["format"] != "native-cloud-run.v1"
        || run["project"] != *project
        || run["run_id"] != *run_id
        || attempt["attempt_id"] != *attempt_id
        || helper::sha256_bytes(&serde_json::to_vec(run).map_err(|_| Error("Run encoding"))?)
            != binding.run_sha256
        || helper::sha256_bytes(
            &serde_json::to_vec(attempt).map_err(|_| Error("Attempt encoding"))?,
        ) != binding.attempt_sha256
        || run["native_creation"]["project_sha256"] != binding.project_sha256
        || run["native_creation"]["source_receipt_sha256"] != binding.source_receipt_sha256
        || (attempt_id == "attempt-001" && parent != *run)
        || run["source_id"] != runtime.source_id
        || run["image_id"] != runtime.image
        || run["container"]["runtime_id"] != runtime.runtime_id
        || run["native_creation"]["backend_config_sha256"] != binding.backend_config_sha256
        || run["native_creation"]["runtime_sha256"] != digest(&json!(runtime))?
    {
        return Err(Error("frozen cloud Run"));
    }
    if attempt_id != "attempt-001" {
        super::super::retry::validate_attempt(run, attempt, &binding)?;
    }
    let attempt_resources = attempt
        .get("resources")
        .unwrap_or(&run["resources"])
        .clone();
    let request: Request = serde_json::from_value(json!({
        "run_id": run_id,
        "runtime_id": runtime.runtime_id,
        "executor": run["backend"]["executor"],
        "command": run["command"],
        "resources": attempt_resources,
        "walltime_seconds": run["native_cloud"]["walltime_seconds"],
        "seed": run["seed"]
    }))
    .map_err(|_| Error("cloud Run resources"))?;
    let effective_argv = if run["native_cloud"].get("torchrun") == Some(&json!(true)) {
        wrap_torchrun(&request.command, request.resources.gpus)
    } else {
        request.command.clone()
    };
    let code = run
        .get("code_source_id")
        .map(|value| value.as_str().ok_or(Error("frozen code source")))
        .transpose()?;
    // The launch identity is bound, so where the code lives is decided here and not
    // when it arrives. Each Attempt has its own copy.
    let workdir = match code {
        Some(_) => format!(
            "{root}/{project}/{run_id}/{attempt_id}/{}",
            super::super::launch::CODE
        ),
        None => runtime.source_dir.clone(),
    };
    // A Run on an image that can bootstrap froze the worker it runs with. Any other runs
    // with the image's own, and its package stays what it always was.
    let worker = match run["native_cloud"].get("worker_sha256") {
        Some(value) => value.as_str().ok_or(Error("frozen worker"))?,
        None => &runtime.worker_sha256,
    };
    let mut package = super::super::launch::compile(super::super::launch::Input {
        root,
        project,
        run: run_id,
        attempt: attempt_id,
        workdir: &workdir,
        argv: &effective_argv,
        timeout_seconds: request.walltime_seconds,
        worker_sha256: worker,
        storage: serde_json::from_value(run["native_cloud"]["storage"].clone())
            .map_err(|_| Error("frozen cloud storage"))?,
        channel,
    })?;
    let user_env =
        crate::environment::from_document(run).map_err(|_| Error("frozen Run environment"))?;
    package.manifest.environment.extend(user_env);
    if run["native_cloud"].get("torchrun") == Some(&json!(true)) {
        package
            .manifest
            .environment
            .entry("PYTHONUNBUFFERED".into())
            .or_insert_with(|| "1".into());
    }
    if run["native_cloud"].get("project_cache") == Some(&json!(true)) {
        let root_path = std::path::Path::new(root);
        let cache_parent = root_path
            .parent()
            .filter(|p| p.starts_with(&package.storage.mount))
            .unwrap_or(&package.storage.mount);
        package.manifest.environment.insert(
            "PROJECT_CACHE_DIR".into(),
            format!("{}/project-cache/{project}", cache_parent.display()),
        );
    }
    if let Some(mounts_val) = run["native_cloud"].get("mount_runs") {
        let mounts: Vec<crate::first_submission::native::creation::MountedRun> =
            serde_json::from_value(mounts_val.clone()).map_err(|_| Error("frozen mount_runs"))?;
        if !mounts.is_empty() {
            let mut map = BTreeMap::new();
            for m in mounts {
                identity::validate_id(&m.name).map_err(|_| Error("frozen mount_runs"))?;
                if let Some(ref p) = m.project {
                    identity::validate_id(p).map_err(|_| Error("frozen mount_runs"))?;
                }
                identity::validate_id(&m.run_id).map_err(|_| Error("frozen mount_runs"))?;
                identity::validate_attempt(&m.attempt_id)
                    .map_err(|_| Error("frozen mount_runs"))?;
                let src_proj = m.project.as_deref().unwrap_or(project.as_str());
                let state_path = format!("{root}/{src_proj}/{}/{}/state", m.run_id, m.attempt_id);
                map.insert(m.name, state_path);
            }
            crate::environment::inject_mount_env(&mut package.manifest.environment, &map)
                .map_err(|_| Error("frozen mount_runs"))?;
        }
    }
    if let Some(code) = code {
        package.code_source_id = Some(code.into());
        package.manifest.environment.extend([
            ("SOURCE_DIR".to_owned(), workdir.clone()),
            ("PYTHONDONTWRITEBYTECODE".to_owned(), "1".to_owned()),
        ]);
    }
    package.checkpoint_context = Some(crate::checkpoints::Context {
        project: project.clone(),
        run_id: run_id.clone(),
        attempt_id: attempt_id.clone(),
        source_id: runtime.source_id.clone(),
        image_id: runtime.image.clone(),
        storage_scope: format!(
            "sha256:{}",
            crate::canonical::digest(
                &json!({"profile":binding.backend_config_sha256,"run_root":root})
            )
            .map_err(|_| Error("checkpoint storage"))?
        ),
        state_root: package
            .config
            .attempt_root
            .join("state")
            .to_str()
            .ok_or(Error("checkpoint state path"))?
            .into(),
    });
    package.artifacts = run
        .get("artifacts")
        .map(|p| serde_json::from_value(p.clone()).map_err(|_| Error("artifact policy")))
        .transpose()?;
    // Only a Run whose frozen worker can copy checkpoints to the object store says so.
    package.checkpoint_archive = run["native_cloud"]
        .get("checkpoint_archive")
        .map(|value| value.as_bool().ok_or(Error("frozen checkpoint archive")))
        .transpose()?
        .unwrap_or(false);
    package.checkpoint_archive_final_only = package.checkpoint_archive
        && run["native_cloud"]
            .get("checkpoint_archive_mode")
            .and_then(Value::as_str)
            == Some("final");
    package.checkpoint_glob = run["native_cloud"]
        .get("checkpoint_glob")
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or(Error("frozen checkpoint glob"))
        })
        .transpose()?;
    let datasets = match run.get("native_datasets") {
        None => Vec::new(),
        Some(v) => serde_json::from_value(v.clone()).map_err(|_| Error("frozen cloud datasets"))?,
    };
    if let Some(drain) = run["native_cloud"]
        .get("drain_grace_seconds")
        .and_then(Value::as_u64)
    {
        package
            .manifest
            .environment
            .insert("ML_EXP_DRAIN_GRACE_SECONDS".into(), drain.to_string());
        package.manifest.environment.insert(
            "ML_EXP_WALLTIME_SECONDS".into(),
            request.walltime_seconds.to_string(),
        );
    }
    if let Some(stall) = run["native_cloud"]
        .get("stall_timeout_seconds")
        .and_then(Value::as_u64)
    {
        package
            .manifest
            .environment
            .insert("ML_EXP_STALL_TIMEOUT_SECONDS".into(), stall.to_string());
        package.manifest.environment.insert(
            "ML_EXP_HEARTBEAT_PATH".into(),
            format!("{root}/{project}/{run_id}/{attempt_id}/state/.heartbeat"),
        );
    }
    let resolve_source_state = |src: &Value| -> Result<String> {
        let src_proj = src
            .get("project")
            .and_then(Value::as_str)
            .unwrap_or(project.as_str());
        let src_run = src["run_id"]
            .as_str()
            .ok_or(Error("frozen resume_state_from"))?;
        let src_att = src["attempt_id"]
            .as_str()
            .ok_or(Error("frozen resume_state_from"))?;
        identity::validate_id(src_proj).map_err(|_| Error("frozen resume_state_from"))?;
        identity::validate_id(src_run).map_err(|_| Error("frozen resume_state_from"))?;
        identity::validate_attempt(src_att).map_err(|_| Error("frozen resume_state_from"))?;
        Ok(format!("{root}/{src_proj}/{src_run}/{src_att}/state"))
    };
    let resume_state_dir =
        if let Some(provenance) = attempt["native_cloud_retry"].get("resume_state_from") {
            // Provenance-aware ancestor selected at retry creation time (skips empty/unstarted
            // intermediate Attempts and cross-Run rescale placeholders).
            Some(resolve_source_state(provenance)?)
        } else if attempt_id != "attempt-001"
            && (run["native_cloud"].get("retry_on_preempt").is_some()
                || run["native_cloud"].get("max_continuations").is_some())
        {
            // Legacy same-Run retry without provenance field: inherit parent Attempt's state/.
            attempt["native_cloud_retry"]["parent_binding"]["attempt_id"]
                .as_str()
                .map(|parent_att| format!("{root}/{project}/{run_id}/{parent_att}/state"))
        } else if let Some(src) = run["native_cloud"].get("resume_state_from") {
            Some(resolve_source_state(src)?)
        } else {
            None
        };
    if let Some(dir) = resume_state_dir {
        package
            .manifest
            .environment
            .insert("RESUME_STATE_DIR".into(), dir);
    }
    package.attach(
        run["native_cloud"]["data_root"]
            .as_str()
            .ok_or(Error("frozen data root"))?,
        datasets,
        // A retry from the start freezes this as null, which is no checkpoint at all.
        attempt
            .get("native_checkpoint")
            .filter(|value| !value.is_null())
            .cloned(),
    )?;
    if let Some(shared_val) = run["native_cloud"].get("shared_datasets") {
        let shared: BTreeMap<String, String> = serde_json::from_value(shared_val.clone())
            .map_err(|_| Error("frozen shared_datasets"))?;
        if !shared.is_empty() {
            package.attach_shared_datasets(shared)?;
        }
    }
    if runtime.prebuilt {
        package.enable_host_runtime_env()?;
    }
    if let Some(value) = run.get("data_preparation") {
        let plan = crate::data_preparation::Plan {
            contract: crate::data_preparation::CONTRACT.into(),
            request: serde_json::from_value(value.clone())
                .map_err(|_| Error("frozen data preparation"))?,
            source_id: runtime.source_id.clone(),
            image: runtime.image.clone(),
            cache_root: format!(
                "{}/{}",
                run["native_cloud"]["data_root"]
                    .as_str()
                    .ok_or(Error("frozen data root"))?,
                project
            ),
            mounted_root: run["native_cloud"]["storage"]["mount"]
                .as_str()
                .ok_or(Error("data preparation mount"))?
                .into(),
            workdir: runtime.source_dir.clone(),
            env: crate::environment::from_document(run).map_err(|_| Error("frozen environment"))?,
            require_cached: run["native_cloud"]["data_preparation_before_job"] == true,
        };
        crate::managed::attach_preparation(&mut package.config, &mut package.manifest, plan)
            .map_err(|_| Error("data preparation launch"))?;
    }
    let policy: Option<crate::first_submission::native::creation::Scheduling> = run["native_cloud"]
        .get("scheduling")
        .map(|v| serde_json::from_value(v.clone()).map_err(|_| Error("frozen scheduling policy")))
        .transpose()?;
    if policy
        .as_ref()
        .is_some_and(|p| !(1..=9).contains(&p.priority))
    {
        return Err(Error("frozen scheduling priority"));
    }
    let command = package.download_command(&runtime.worker_path)?;
    let job = Job {
        project: project.clone(),
        run_id: run_id.clone(),
        attempt_id: attempt_id.clone(),
        submission_token: token.into(),
        source_id: runtime.source_id.clone(),
        image: runtime.image.clone(),
        command,
        gpus: request.resources.gpus,
        cpus: request.resources.cpus,
        memory_gb: request.resources.memory_gb.ok_or(Error("memory"))?,
        max_time_seconds: request.walltime_seconds,
        priority: policy.as_ref().map(|p| p.priority).unwrap_or(5),
        read_only_storage: false,
    };
    let result = action::Execution {
        backend_id: request.executor,
        profile_sha256: binding.backend_config_sha256.clone(),
        binding,
        job,
        allocation: policy.map(|p| p.allocation).unwrap_or(allocation),
        launch_package: Box::new(package),
    };
    result.validate()?;
    Ok(result)
}

pub fn wrap_torchrun(command: &[String], gpus: u32) -> Vec<String> {
    if command.is_empty() {
        return Vec::new();
    }
    let first = command[0].as_str();
    let base = first.rsplit('/').next().unwrap_or(first);
    if base == "torchrun" {
        return command.to_vec();
    }
    let (py_bin, mut rest) = if matches!(base, "python" | "python3") {
        (first.to_owned(), &command[1..])
    } else {
        ("python3".to_owned(), command)
    };
    while rest.first().is_some_and(|arg| arg == "-u") {
        rest = &rest[1..];
    }
    let mut out = vec![py_bin, "-u".into()];
    if gpus > 0 {
        out.extend([
            "-m".into(),
            "torch.distributed.run".into(),
            "--standalone".into(),
            "--nnodes=1".into(),
            format!("--nproc_per_node={gpus}"),
        ]);
    }
    out.extend(rest.iter().cloned());
    out
}

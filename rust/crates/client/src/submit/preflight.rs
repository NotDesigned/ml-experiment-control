//! Validate a submission without sending it, and submit several seeds.
use super::*;

pub fn preflight_with_seeds(
    client: &Client,
    base_spec: &Spec,
    seeds: &[i64],
) -> Result<Value, Error> {
    let _health = client.submission_health()?;
    let spec = resolve_dynamic_spec(client, base_spec)?;
    let executors = client.get("/api/executors")?;
    let rows = executors["executors"].as_array().ok_or(Error::Response)?;
    let chosen = choose(&spec, rows)?;
    let chosen_id = chosen["executor_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    if std::env::var("ML_EXP_ALLOW_OFFLINE").as_deref() != Ok("1") {
        if let Some(msg) = executor_offline_reason(&chosen_id, chosen) {
            return Err(Error::Submit(msg));
        }
    }
    validate_executor_inputs(&spec, &chosen_id, chosen)?;
    crate::datasets::validate_submit_datasets(
        client,
        &spec.project,
        &chosen_id,
        &spec.data,
        &_health,
    )?;
    let prebuilt = select_prebuilt_runtime(&spec, chosen)?;
    let spec = apply_path_prepend(&spec, prebuilt.is_some());
    let (base, prebuilt_runtime_id) = match prebuilt {
        Some((rt_id, image)) => (image, Some(rt_id)),
        None => {
            let dockerfile = read_dockerfile(&spec.directory, &spec.dockerfile)?;
            (base_image(&dockerfile)?, None)
        }
    };
    let (gpus, cpus, memory_gb) = resources(&spec, &chosen_id, &chosen["limits"])?;
    if gpus == 0 && matches!(chosen["kind"].as_str(), Some("slurm" | "baremetal")) {
        return Err(Error::Submit(format!(
            "{chosen_id} requires --gpus >= 1 (or --npus >= 1); this executor does not run CPU-only jobs"
        )));
    }
    let allocation = if matches!(
        chosen["kind"].as_str(),
        Some("slurm" | "baremetal" | "agent")
    ) {
        if let Some(sched) = spec.extra.get("scheduling") {
            let only_alloc = sched
                .as_object()
                .is_some_and(|m| m.len() == 1 && m.contains_key("allocation"));
            if only_alloc {
                let alloc_name = sched["allocation"].as_str().unwrap_or("allocation");
                eprintln!(
                    "note: ignoring PAI-only --allocation '{alloc_name}' on {} executor {chosen_id}",
                    chosen["kind"].as_str().unwrap_or("Slurm")
                );
            } else {
                return Err(Error::Submit(format!(
                    "{chosen_id} is a {} executor, which has no priority choice (hint: remove run.scheduling.priority when targeting {chosen_id})",
                    chosen["kind"].as_str().unwrap_or("Slurm")
                )));
            }
        }
        None
    } else {
        spec.extra
            .get("scheduling")
            .and_then(|s| s.get("allocation"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| chosen["default_allocation"].as_str().map(str::to_owned))
    };
    let backend = client
        .get(&format!("/api/backends/{chosen_id}/capacity"))
        .ok();
    let mut warnings = backend
        .as_ref()
        .map(|cap_doc| {
            preflight_capacity_warnings(&chosen_id, allocation.as_deref(), gpus, cap_doc)
        })
        .unwrap_or_default();
    let resume_from_info =
        preflight_resume_check(client, &spec, &chosen_id, chosen, rows, &mut warnings)?;
    let available_shared = chosen
        .pointer("/capabilities/shared_datasets")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut resolved_shared = Vec::new();
    for wanted in &spec.shared_datasets {
        if let Some(found) = available_shared
            .iter()
            .find(|d| d["name"].as_str().is_some_and(|n| n == wanted))
        {
            resolved_shared.push(json!({
                "name": wanted,
                "path": found["path"],
                "workspace_link": format!("./data/{wanted}"),
                "env_var": ml_exp_core::environment::shared_dataset_env_key(wanted),
                "available": true,
            }));
        }
    }
    if !spec.shared_datasets.is_empty() {
        if let Some(old_ver) = backend.as_ref().and_then(pre_029_agent_session_version) {
            warnings.push(format!(
                "shared dataset mount on {chosen_id} requires ml-exp-worker-rs >= 0.29.0, but online agent session reports {old_ver}; upgrade ml-exp-worker-rs on {chosen_id} before submitting"
            ));
        }
    }
    if let Ok(preflight_archive) =
        sources::pack_directory_with_excludes(&spec.directory, &spec.exclude)
    {
        if let Some(warn) = preflight_archive.nested_exclude_warning() {
            warnings.push(warn);
        }
        if let Some(warn) = preflight_archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES)
        {
            warnings.push(warn);
        }
    }
    let is_torchrun = spec.extra.get("torchrun") == Some(&json!(true));
    let resolved_command = if is_torchrun {
        ml_exp_core::cloud::run::wrap_torchrun(&spec.command, gpus.max(1))
    } else {
        spec.command.clone()
    };
    let base_run_name = spec.run_id.clone().unwrap_or_else(|| "<auto>".into());
    let expanded_runs: Vec<String> = if seeds.is_empty() {
        Vec::new()
    } else if seeds.len() == 1 {
        vec![base_run_name.clone()]
    } else {
        seeds
            .iter()
            .map(|s| format!("{base_run_name}-s{s}"))
            .collect()
    };
    let candidate_names: Vec<&str> = if !expanded_runs.is_empty() {
        expanded_runs
            .iter()
            .map(String::as_str)
            .filter(|s| *s != "<auto>")
            .collect()
    } else if let Some(ref r) = spec.run_id {
        vec![r.as_str()]
    } else {
        Vec::new()
    };
    if let Ok(proj_seg) = observation::segment(&spec.project) {
        for rname in candidate_names {
            if let Ok(run_seg) = observation::segment(rname) {
                if let Ok(existing_run) = client.get(&format!("/api/runs/{proj_seg}/{run_seg}")) {
                    let st = existing_run["state"].as_str().unwrap_or("existing");
                    warnings.push(format!(
                        "Run '{rname}' already exists in project '{}' (state: {st}); submitting modified code or flags under the same name will fail with HTTP 409 RUN_ALREADY_EXISTS — use a new name (e.g. '{rname}-v2') or `ml-exp resume {rname} --update-code`",
                        spec.project
                    ));
                }
            }
        }
    }
    let data_rows: Vec<Value> = spec
        .data
        .iter()
        .map(|(name, asset_id)| json!({"name": name, "asset_id": asset_id}))
        .collect();
    let status_label = if warnings.iter().any(|w| {
        w.contains("exceeds your personal guaranteed cap")
            || w.contains("shared dataset")
            || w.contains("cross-executor")
            || w.contains("RUN_ALREADY_EXISTS")
    }) {
        "WARNING"
    } else {
        "OK"
    };
    let mut doc = json!({
        "preflight": status_label,
        "project": spec.project,
        "run_id": base_run_name,
        "executor": chosen_id,
        "kind": chosen["kind"],
        "gpus": gpus,
        "cpus": cpus,
        "memory_gb": memory_gb,
        "walltime_seconds": spec.walltime_seconds,
        "allocation": allocation,
        "torchrun": is_torchrun,
        "resolved_command": resolved_command,
        "dockerfile": if prebuilt_runtime_id.is_some() { Value::Null } else { json!(spec.dockerfile) },
        "runtime_id": prebuilt_runtime_id,
        "base_image": base,
        "data": data_rows,
        "warnings": warnings,
        "backend": backend,
    });
    if let Some(hint) = backfill_hint(spec.walltime_seconds, chosen) {
        doc["backfill_hint"] = json!(hint);
    }
    if chosen["capabilities"]["checkpoint_retention"] == true
        && spec.extra.contains_key("checkpoint_glob")
        && spec.extra.get("keep_state") != Some(&Value::Bool(true))
        && spec
            .extra
            .get("checkpoint_archive")
            .and_then(Value::as_str)
            .unwrap_or("all")
            == "all"
    {
        let seconds = if spec.extra.get("auto_purge_state_on_success") == Some(&Value::Bool(true)) {
            0
        } else {
            86400
        };
        doc["state_retention"] = json!({"keep_latest":2,"delay_seconds":seconds});
        warnings.push(format!("Managed Slurm keeps the latest two checkpoints locally after OSS verification. Eligible state is reclaimed {seconds}s after success and collection. Use --keep-state to retain it."));
        doc["warnings"] = json!(warnings);
    }
    doc["metrics_hint"] = if let Some(workspace) = spec.extra.get("workspace") {
        doc["workspace"] = workspace.clone();
        let filters = spec
            .extra
            .get("display")
            .and_then(Value::as_object)
            .into_iter()
            .flat_map(|m| m.values())
            .filter(|r| r["publish"] == false)
            .count();
        json!(format!(
            "log_train / log_val / log_eval with absolute steps. {} private scalar rules. W&B auto workspace {}. Compare related Runs with --group.",
            filters, workspace["auto_create"]
        ))
    } else {
        json!(
            "Use absolute steps and log_eval(tables=...) for detailed results. Try ml-exp init --template llm-training or ml-exp tracking suggest PROJECT/RUN."
        )
    };
    if !expanded_runs.is_empty() {
        doc["expanded_runs"] = json!(expanded_runs);
        doc["seeds"] = json!(seeds);
        doc["seed_delivery"] = json!(
            "frozen in request.seed metadata & run_id suffix `-s<SEED>` (pass explicit CLI arg if your script reads a flag)"
        );
    }
    if let Some(p) = spec.extra.get("periodic_eval") {
        doc["periodic_eval"] = p.clone();
    }
    if let Some(rf) = resume_from_info {
        doc["resume_from"] = rf;
    }
    if let Some(fork) = spec.extra.get("resume_state_from") {
        doc["fork_state"] = fork.clone();
    }
    if let Some(mounts) = spec.extra.get("mount_runs") {
        doc["mount_runs"] = mounts.clone();
    }
    if !resolved_shared.is_empty() {
        doc["shared_datasets"] = json!(resolved_shared);
    }
    Ok(doc)
}

pub fn run_seeds(
    client: &Client,
    base_spec: &Spec,
    seeds: &[i64],
    state_directory: &Path,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    if seeds.is_empty() || seeds.len() > 64 {
        return Err(Error::Submit("--seeds requires 1..=64 seeds".into()));
    }
    let health = client.submission_health()?;
    let resolved_base = resolve_dynamic_spec(client, base_spec)?;
    let catalog = client.get("/api/executors").ok();
    let rows = catalog
        .as_ref()
        .and_then(|v| v["executors"].as_array())
        .map(Vec::as_slice);
    let prebuilt = match rows.and_then(|rows| choose(&resolved_base, rows).ok()) {
        Some(chosen) => select_prebuilt_runtime(&resolved_base, chosen)?,
        None => None,
    };
    let resolved_base = apply_path_prepend(&resolved_base, prebuilt.is_some());
    let dockerfile = if prebuilt.is_some() {
        None
    } else {
        Some(read_dockerfile(
            &resolved_base.directory,
            &resolved_base.dockerfile,
        )?)
    };
    let first_archive =
        sources::pack_directory_with_excludes(&resolved_base.directory, &resolved_base.exclude)?;
    if let Some(warn) = first_archive.nested_exclude_warning() {
        (hooks.progress)(&format!("WARNING: {warn}"));
    }
    if let Some(warn) = first_archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES) {
        (hooks.progress)(&format!("WARNING: {warn}"));
    }
    let mut results = Vec::with_capacity(seeds.len());

    for &seed in seeds {
        let mut s = resolved_base.clone();
        s.seed = seed;
        if let Some(base_run) = &resolved_base.run_id {
            s.run_id = Some(if seeds.len() == 1 {
                base_run.clone()
            } else {
                format!("{base_run}-s{seed}")
            });
        }
        let archive = first_archive.try_clone()?;
        let sub_hooks = Hooks {
            confirm: hooks.confirm,
            progress: hooks.progress,
            poll: hooks.poll,
            deadline: hooks.deadline,
            silence: hooks.silence,
            follow: hooks.follow && seeds.len() == 1,
            follow_poll: hooks.follow_poll,
        };
        let out = run_with_archive(
            client,
            &s,
            dockerfile.clone(),
            prebuilt.clone(),
            rows,
            archive,
            &health,
            state_directory,
            sub_hooks,
        )?;
        results.push(out);
    }
    if results.len() == 1 {
        Ok(results.remove(0))
    } else {
        Ok(json!({
            "project": resolved_base.project,
            "submitted_count": results.iter().filter(|row|row["status"]=="VERIFIED").count(),
            "status": if results.iter().any(|row|row["status"]=="SUBMITTING"){"SUBMITTING"}else if results.iter().all(|row|row["status"]=="VERIFIED"){"VERIFIED"}else{"UNCONFIRMED"},
            "runs": results,
        }))
    }
}

pub(super) fn login_shell_resets_path(spec: &Spec) -> bool {
    let sets_path = ["PATH", PATH_PREPEND_ENV]
        .iter()
        .any(|key| spec.env.contains_key(*key));
    let mut words = spec.command.iter().map(String::as_str);
    let shell = words
        .next()
        .and_then(|program| program.rsplit('/').next())
        .is_some_and(|name| matches!(name, "bash" | "sh" | "zsh" | "dash"));
    sets_path
        && shell
        && words
            .take_while(|word| word.starts_with('-'))
            .any(|word| word == "--login" || (!word.starts_with("--") && word[1..].contains('l')))
}

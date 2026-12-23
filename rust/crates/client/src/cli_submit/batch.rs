//! Submit every Run of a batch file.
use super::*;

/// Validate all of them before any Run is submitted.
fn specs(
    args: &SubmitArgs,
    inputs: &Inputs<'_>,
    batch_path: &Path,
) -> Result<Vec<submit::Spec>, Box<dyn std::error::Error>> {
    let Inputs {
        settings,
        directory,
        repo,
        file_bytes,
        file_disables_wandb,
        checkpoints,
        views,
        ..
    } = inputs;
    let &SubmitArgs {
        gpus,
        min_gpus,
        queue_timeout,
        target_gpus,
        auto_upscale,
        time,
        ref project,
        ref executor,
        cpus,
        memory,
        ref data,
        ref shared_datasets,
        ref env,
        ref allocation,
        priority,
        tracking,
        ref mlflow_experiment,
        ref wandb_project,
        ref wandb_mirror,
        ref wandb_resume_from,
        new_wandb_run,
        keep_state,
        auto_purge_state_on_success,
        ref exclude,
        retry_on_preempt,
        max_continuations,
        total_time,
        drain_grace,
        stall_timeout,
        ref resume_from,
        ref fork_state,
        ref mount_runs,
        torchrun,
        ref launcher,
        ref profile,
        ref group,
        seed,
        ref dockerfile,
        ref runtime,
        ref requirements,
        ref command,
        ..
    } = args;
    let raw_text = std::fs::read_to_string(batch_path)
        .map_err(|_| format!("cannot read batch spec {}", batch_path.display()))?;
    let batch_spec = ml_exp_client::batch_submit::BatchSpec::parse(&raw_text)?;
    let defs = &batch_spec.defaults;
    let parse_opt_time = |raw: Option<&str>| -> Result<Option<u64>, String> {
        raw.map(submit::parse_time).transpose()
    };
    let parse_opt_tracking = |raw: Option<&str>| -> Result<Option<submit::Tracking>, String> {
        raw.map(submit::parse_tracking).transpose()
    };
    let def_time = parse_opt_time(defs.time.as_deref())?;
    let def_qtimeout = parse_opt_time(defs.queue_timeout.as_deref())?;
    let def_drain = parse_opt_time(defs.drain_grace.as_deref())?;
    let def_stall = parse_opt_time(defs.stall_timeout.as_deref())?;
    let def_tracking = parse_opt_tracking(defs.tracking.as_deref())?;

    // Validate all specs up front before submitting any Run.
    let mut specs = Vec::with_capacity(batch_spec.runs.len());
    for item in &batch_spec.runs {
        let eff_profile = item
            .profile
            .as_deref()
            .or(defs.profile.as_deref())
            .or(profile.as_deref());
        let profiled = match eff_profile {
            Some(name) => repo.with_profile(name)?,
            None => repo.clone(),
        };
        let eff_exec_opt = item
            .executor
            .clone()
            .or_else(|| defs.executor.clone())
            .or_else(|| executor.clone());
        let target_exec = eff_exec_opt
            .as_deref()
            .or(profiled.executor.as_deref())
            .or(settings.executor.as_deref());
        let repo_cfg = profiled.for_executor(target_exec);
        let (inline_proj, bare_run) = submit::split_project_run(
            item.project
                .as_deref()
                .or(defs.project.as_deref())
                .or(project.as_deref()),
            &item.name,
        )?;
        let eff_alloc = item
            .allocation
            .clone()
            .or_else(|| defs.allocation.clone())
            .or_else(|| allocation.clone());
        let allocation_from_config = eff_alloc.is_none() && repo_cfg.allocation.is_some();

        let mut merged_env: Vec<(String, String)> = repo_cfg.env.clone().into_iter().collect();
        for (k, v) in &defs.env {
            merged_env.retain(|(ek, _)| ek != k);
            merged_env.push((k.clone(), v.clone()));
        }
        for (k, v) in env {
            merged_env.retain(|(ek, _)| ek != k);
            merged_env.push((k.clone(), v.clone()));
        }
        for (k, v) in &item.env {
            merged_env.retain(|(ek, _)| ek != k);
            merged_env.push((k.clone(), v.clone()));
        }

        let mut merged_data = repo_cfg.data.clone();
        for (n, v) in defs.data.iter().chain(data.iter()).chain(item.data.iter()) {
            merged_data.retain(|(dn, _)| dn != n);
            merged_data.push((n.clone(), v.clone()));
        }

        let mut eff_cmd = if !item.command.is_empty() {
            item.command.clone()
        } else if !defs.command.is_empty() {
            defs.command.clone()
        } else if !command.is_empty() {
            command.clone()
        } else {
            repo_cfg.command.clone()
        };
        if !repo_cfg.args.is_empty() {
            eff_cmd.extend(repo_cfg.args.clone());
        }
        eff_cmd.extend(item.args.clone());

        let item_launcher = item
            .launcher
            .as_deref()
            .or(defs.launcher.as_deref())
            .or(launcher.as_deref());
        let eff_torchrun = match item_launcher {
            Some(l) if l.eq_ignore_ascii_case("torchrun") => true,
            Some(l) if l.eq_ignore_ascii_case("direct") || l.eq_ignore_ascii_case("none") => false,
            _ => item
                .torchrun
                .or(defs.torchrun)
                .unwrap_or(torchrun || repo_cfg.torchrun == Some(true)),
        };
        let eff_resume = item
            .fork_state
            .as_ref()
            .map(|s| format!("state:{s}"))
            .or_else(|| item.resume_from.clone())
            .or_else(|| fork_state.as_ref().map(|s| format!("state:{s}")))
            .or_else(|| resume_from.clone());
        let item_time = parse_opt_time(item.time.as_deref())?;
        let item_qtimeout = parse_opt_time(item.queue_timeout.as_deref())?;
        let item_drain = parse_opt_time(item.drain_grace.as_deref())?;
        let item_stall = parse_opt_time(item.stall_timeout.as_deref())?;
        let eff_walltime = item_time
            .or(def_time)
            .or(time)
            .or(repo_cfg.walltime_seconds);
        let eff_max_continuations = resolve_max_continuations(
            item.max_continuations
                .or(defs.max_continuations)
                .or(max_continuations),
            total_time,
            eff_walltime,
            repo_cfg.max_continuations,
        )?;
        let eff_tracking = tracking.or(def_tracking).or(repo_cfg.tracking);
        let eff_wandb_mirror = item
            .wandb_mirror
            .clone()
            .or_else(|| defs.wandb_mirror.clone())
            .or_else(|| wandb_mirror.clone())
            .or_else(|| repo_cfg.wandb_mirror.clone())
            .or_else(|| {
                if eff_tracking.is_none_or(|t| t.wandb) && !file_disables_wandb {
                    Some("on_metric".into())
                } else {
                    None
                }
            });
        let mut spec = submit::spec(
            submit::Options {
                project: inline_proj
                    .map(str::to_owned)
                    .or_else(|| item.project.clone())
                    .or_else(|| defs.project.clone())
                    .or_else(|| project.clone())
                    .or(repo_cfg.project),
                executor: eff_exec_opt.or(repo_cfg.executor),
                directory: directory.clone(),
                dockerfile: item
                    .dockerfile
                    .clone()
                    .or_else(|| defs.dockerfile.clone())
                    .or_else(|| dockerfile.clone())
                    .or(repo_cfg.dockerfile),
                runtime: runtime.clone().or(repo_cfg.runtime),
                command: eff_cmd,
                gpus: item.gpus.or(defs.gpus).or(gpus).or(repo_cfg.gpus),
                cpus: item.cpus.or(defs.cpus).or(cpus).or(repo_cfg.cpus),
                memory_gb: item.memory.or(defs.memory).or(memory).or(repo_cfg.memory),
                walltime_seconds: eff_walltime,
                seed: item.seed.or(seed),
                run_id: Some(bare_run.to_owned()),
                data: merged_data,
                shared_datasets: {
                    let mut sd = repo_cfg.shared_datasets.clone();
                    for name in shared_datasets {
                        if !sd.iter().any(|x| x == name) {
                            sd.push(name.clone());
                        }
                    }
                    sd
                },
                env: {
                    let mut e = merged_env;
                    if let Some(req_file) = requirements {
                        let k = ml_exp_core::cloud::agent::AGENT_REQUIREMENTS_ENV;
                        e.retain(|(ek, _)| ek != k);
                        e.push((k.to_owned(), req_file.clone()));
                    }
                    e
                },
                path_prepend: repo_cfg.path_prepend.clone(),
                allocation: eff_alloc.or(repo_cfg.allocation),
                allocation_from_config,
                priority: item
                    .priority
                    .or(defs.priority)
                    .or(priority)
                    .or(repo_cfg.priority),
                tracking: eff_tracking,
                mlflow_experiment: mlflow_experiment
                    .clone()
                    .or_else(|| defs.mlflow_experiment.clone())
                    .or(repo_cfg.mlflow_experiment),
                wandb_project: wandb_project
                    .clone()
                    .or_else(|| defs.wandb_project.clone())
                    .or(repo_cfg.wandb_project),
                wandb_mirror: eff_wandb_mirror,
                wandb_resume_from: item
                    .wandb_resume_from
                    .clone()
                    .or_else(|| wandb_resume_from.clone()),
                new_wandb_run: item.new_wandb_run.unwrap_or(new_wandb_run),
                keep_state: item
                    .keep_state
                    .or(defs.keep_state)
                    .unwrap_or(keep_state || repo_cfg.keep_state == Some(true)),
                auto_purge_state_on_success: item
                    .auto_purge_state_on_success
                    .or(defs.auto_purge_state_on_success)
                    .unwrap_or(
                        auto_purge_state_on_success
                            || repo_cfg.auto_purge_state_on_success == Some(true),
                    ),
                checkpoint_defaults: repo_cfg.checkpoints,
                checkpoints: item.checkpoints(defs, checkpoints),
                exclude: {
                    let mut ex = repo_cfg.exclude;
                    for p in exclude {
                        if !ex.contains(p) {
                            ex.push(p.clone());
                        }
                    }
                    ex
                },
                retry_on_preempt: item
                    .retry_on_preempt
                    .or(defs.retry_on_preempt)
                    .or(retry_on_preempt)
                    .or(repo_cfg.retry_on_preempt),
                max_continuations: eff_max_continuations,
                drain_grace_seconds: resolve_drain_grace(
                    item_drain.or(def_drain).or(drain_grace),
                    repo_cfg.drain_grace_seconds,
                    eff_walltime,
                ),
                stall_timeout_seconds: item_stall
                    .or(def_stall)
                    .or(stall_timeout)
                    .or(repo_cfg.stall_timeout_seconds),
                resume_from: eff_resume,
                mount_runs: mount_runs.clone(),
                torchrun: eff_torchrun,
                min_gpus: item
                    .min_gpus
                    .or(defs.min_gpus)
                    .or(min_gpus)
                    .or(repo_cfg.min_gpus),
                fallback_timeout_seconds: item_qtimeout
                    .or(def_qtimeout)
                    .or(queue_timeout)
                    .or(repo_cfg.fallback_timeout_seconds),
                target_gpus: item
                    .target_gpus
                    .or(defs.target_gpus)
                    .or(target_gpus)
                    .or(repo_cfg.target_gpus),
                auto_upscale: item
                    .auto_upscale
                    .or(defs.auto_upscale)
                    .unwrap_or(auto_upscale || repo_cfg.auto_upscale == Some(true)),
                group: item
                    .group
                    .clone()
                    .or_else(|| defs.group.clone())
                    .or_else(|| group.clone())
                    .or_else(env_group)
                    .or(repo_cfg.group),
            },
            file_bytes.as_deref(),
            settings.project.as_deref(),
            settings.executor.as_deref(),
        )?;
        views.apply(&mut spec)?;
        ml_exp_core::identity::validate_id(&spec.project)?;
        ml_exp_core::identity::validate_id(&spec.executor)?;
        specs.push(spec);
    }
    Ok(specs)
}

pub(super) fn handle(
    args: &SubmitArgs,
    inputs: &Inputs<'_>,
    batch_path: &Path,
) -> Result<Output, Box<dyn std::error::Error>> {
    let specs = specs(args, inputs, batch_path)?;
    let Inputs {
        client,
        config,
        json_output,
        ..
    } = *inputs;
    let (preflight, wait) = (args.preflight, args.wait);
    let state_dir = submissions_directory(config);
    let mut rows_json = Vec::with_capacity(specs.len());
    let mut rows_text = Vec::with_capacity(specs.len());
    let mut had_error = false;
    for (spec, outcome) in submit::batch_outcomes(&specs, |spec| {
        if preflight {
            submit::preflight(client, spec)
        } else {
            submit::run(
                client,
                spec,
                &state_dir,
                hooks(&mut |_| Ok(true), &mut printed, wait),
            )
        }
    }) {
        let rname = spec.run_id.as_deref().unwrap_or("-");
        match outcome {
            Ok(val) => {
                let st = if preflight {
                    match val["preflight"].as_str() {
                        Some("OK") => "PREFLIGHT_OK",
                        Some("WARNING") => "PREFLIGHT_WARN",
                        _ if val["ok"] == true => "PREFLIGHT_OK",
                        _ => "PREFLIGHT_ERR",
                    }
                } else {
                    val["job_state"]
                        .as_str()
                        .or_else(|| val["status"].as_str())
                        .unwrap_or("SUBMITTED")
                };
                let sub = val["submission_id"].as_str().unwrap_or("-");
                rows_text.push((
                    rname.to_owned(),
                    st.to_owned(),
                    spec.executor.clone(),
                    format!("{}g", spec.gpus),
                    sub.to_owned(),
                ));
                rows_json.push(val);
            }
            Err(err) => {
                had_error = true;
                let mut row = serde_json::json!({
                    "run_id": rname,
                    "executor": spec.executor,
                    "gpus": spec.gpus,
                    "error": err.to_string(),
                });
                let status =
                    if let ml_exp_client::Error::SubmissionUnconfirmed { submission, .. } = &err {
                        row["submission_id"] = submission.clone().into();
                        let diagnostic = ml_exp_client::error_document(&err);
                        for key in ["code", "http_code", "http_status", "retry_after_seconds"] {
                            if let Some(value) = diagnostic["error"].get(key) {
                                row[key] = value.clone();
                            }
                        }
                        "UNCONFIRMED"
                    } else {
                        "ERROR"
                    };
                row["status"] = status.into();
                rows_text.push((
                    rname.to_owned(),
                    status.into(),
                    spec.executor.clone(),
                    format!("{}g", spec.gpus),
                    err.to_string(),
                ));
                rows_json.push(row);
            }
        }
    }
    if json_output {
        let doc = serde_json::json!({
            "batch_count": rows_json.len(),
            "ok": !had_error,
            "runs": rows_json,
        });
        if had_error {
            write_stdout_line(&serde_json::to_string_pretty(&doc)?)?;
            return Err(Box::new(Reported(
                "one or more batch Runs failed to submit".into(),
            )));
        }
        Ok(Output::Json(doc))
    } else {
        let mut w = [3usize, 5, 8, 4];
        for (r, s, e, g, _) in &rows_text {
            w[0] = w[0].max(r.len());
            w[1] = w[1].max(s.len());
            w[2] = w[2].max(e.len());
            w[3] = w[3].max(g.len());
        }
        let mut out = vec![format!(
            "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  SUBMISSION",
            "RUN",
            "STATE",
            "EXECUTOR",
            "GPUS",
            w0 = w[0],
            w1 = w[1],
            w2 = w[2],
            w3 = w[3]
        )];
        for (r, s, e, g, sub) in &rows_text {
            out.push(format!(
                "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {sub}",
                r,
                s,
                e,
                g,
                w0 = w[0],
                w1 = w[1],
                w2 = w[2],
                w3 = w[3]
            ));
        }
        let rendered = out.join("\n");
        if had_error {
            write_stdout_line(&rendered)?;
            return Err(Box::new(Reported(
                "one or more batch Runs failed to submit".into(),
            )));
        }
        Ok(Output::Text(rendered))
    }
}

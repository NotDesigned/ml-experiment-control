//! Handler for `ml-exp submit` (single-run, multi-seed, and `--batch` matrix submissions).
use crate::cli_args::SubmitArgs;
use crate::{
    Output, Reported, confirm, env_group, hooks, printed, report, submissions_directory,
    write_stdout_line,
};
use ml_exp_client::{Client, config, presentation};
use std::path::{Path, PathBuf};

pub(crate) fn handle(
    submit_args: SubmitArgs,
    client: &Client,
    settings: &config::Settings,
    config: &Path,
    json_output: bool,
) -> Result<Output, Box<dyn std::error::Error>> {
    let SubmitArgs {
        target,
        gpus,
        min_gpus,
        queue_timeout,
        target_gpus,
        auto_upscale,
        time,
        project,
        executor,
        dir,
        cpus,
        memory,
        data,
        shared_datasets,
        env,
        allocation,
        priority,
        tracking,
        mlflow_experiment,
        wandb_project,
        wandb_mirror,
        wandb_resume_from,
        new_wandb_run,
        keep_state,
        auto_purge_state_on_success,
        checkpoint_glob,
        checkpoint_archive,
        exclude,
        no_checkpoints,
        periodic_eval,
        retry_on_preempt,
        max_continuations,
        total_time,
        drain_grace,
        stall_timeout,
        resume_from,
        fork_state,
        batch,
        mount_runs,
        torchrun,
        launcher,
        profile,
        group,
        seed,
        seeds,
        run,
        dockerfile,
        runtime,
        requirements,
        file,
        wait,
        preflight,
        confirm: ask_confirm,
        yes: _,
        detach: _,
        command,
    } = submit_args;
    let validated_requirements = match requirements {
        Some(raw) => {
            ml_exp_core::cloud::agent::validate_requirements_path(&raw).map_err(|e| {
                ml_exp_client::Error::Submit(format!("invalid --requirements '{raw}': {}", e.0))
            })?;
            Some(raw.trim().to_owned())
        }
        None => None,
    };
    let out = {
        let (directory, resolved_run) = match (dir, target, run) {
            (Some(d), Some(t), None) => (d, Some(t)),
            (Some(_), Some(_), Some(_)) => {
                return Err("pass Run name positionally or with --run, not both".into());
            }
            (Some(d), None, r) => (d, r),
            (None, Some(t), Some(r)) => (PathBuf::from(t), Some(r)),
            (None, Some(t), None) => {
                let p = std::path::Path::new(&t);
                if t == "." || p.is_dir() {
                    (PathBuf::from(t), None)
                } else {
                    (PathBuf::from("."), Some(t))
                }
            }
            (None, None, r) => (PathBuf::from("."), r),
        };
        let raw_repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(&directory)?;
        let mut rules = raw_repo_cfg.display.clone();
        for key in &raw_repo_cfg.metrics {
            rules
                .entry(key.clone())
                .or_default()
                .primary
                .get_or_insert(true);
        }
        let workspace_config = raw_repo_cfg.workspace.clone();
        let evaluation_config = raw_repo_cfg.periodic_eval.clone();
        let evaluation_catalog = if periodic_eval {
            if raw_repo_cfg.periodic_eval.is_empty() {
                return Err("--periodic-eval needs [periodic_eval] in ml-exp.toml".into());
            }
            Some(client.get("/api/executors")?)
        } else {
            None
        };
        let apply_views =
            |spec: &mut ml_exp_client::submit::Spec| -> Result<(), Box<dyn std::error::Error>> {
                if spec.extra.contains_key("periodic_eval") {
                    return Err(
                        "use [periodic_eval] and --periodic-eval to authorize a budget".into(),
                    );
                }
                if let Some(workspace) = &workspace_config {
                    spec.extra
                        .insert("workspace".into(), serde_json::json!(workspace));
                }
                if !rules.is_empty() {
                    spec.extra
                        .insert("display".into(), serde_json::json!(rules));
                }
                if let Some(catalog) = &evaluation_catalog {
                    let plan =
                        ml_exp_client::submit::periodic_plan(spec, &evaluation_config, catalog)?;
                    if !spec.extra.contains_key("checkpoint_glob")
                        || spec
                            .extra
                            .get("checkpoint_archive")
                            .is_some_and(|m| m != "all")
                    {
                        return Err("periodic evaluation requires checkpoint_glob and checkpoint_archive = all".into());
                    }
                    spec.extra
                        .insert("periodic_eval".into(), serde_json::json!(plan));
                }
                Ok(())
            };
        let file_bytes = file
            .map(|path| {
                std::fs::read(&path)
                    .map_err(|_| format!("cannot read the experiment file {}", path.display()))
            })
            .transpose()?;
        let file_disables_wandb = file_bytes
            .as_deref()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok())
            .is_some_and(|v| v["run"]["wandb"]["enabled"] == false);
        if let Some(batch_path) = batch {
            let raw_text = std::fs::read_to_string(&batch_path)
                .map_err(|_| format!("cannot read batch spec {}", batch_path.display()))?;
            let batch_spec = ml_exp_client::batch_submit::BatchSpec::parse(&raw_text)?;
            let defs = &batch_spec.defaults;
            let parse_opt_time = |raw: Option<&str>| -> Result<Option<u64>, String> {
                raw.map(ml_exp_client::submit::parse_time).transpose()
            };
            let parse_opt_tracking =
                |raw: Option<&str>| -> Result<Option<ml_exp_client::submit::Tracking>, String> {
                    raw.map(ml_exp_client::submit::parse_tracking).transpose()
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
                    Some(name) => raw_repo_cfg.with_profile(name)?,
                    None => raw_repo_cfg.clone(),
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
                let (inline_proj, bare_run) = ml_exp_client::submit::split_project_run(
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

                let mut merged_env: Vec<(String, String)> =
                    repo_cfg.env.clone().into_iter().collect();
                for (k, v) in &defs.env {
                    merged_env.retain(|(ek, _)| ek != k);
                    merged_env.push((k.clone(), v.clone()));
                }
                for (k, v) in &env {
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
                    Some(l)
                        if l.eq_ignore_ascii_case("direct") || l.eq_ignore_ascii_case("none") =>
                    {
                        false
                    }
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
                let (eff_no_checkpoints, eff_checkpoint_glob) = resolve_checkpoints(
                    item.no_checkpoints
                        .or(defs.no_checkpoints)
                        .or(no_checkpoints.then_some(true)),
                    item.checkpoint_glob
                        .clone()
                        .or_else(|| defs.checkpoint_glob.clone())
                        .or_else(|| checkpoint_glob.clone()),
                    repo_cfg.no_checkpoints,
                    repo_cfg.checkpoint_glob,
                );
                let mut spec = ml_exp_client::submit::spec(
                    ml_exp_client::submit::Options {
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
                            for name in &shared_datasets {
                                if !sd.iter().any(|x| x == name) {
                                    sd.push(name.clone());
                                }
                            }
                            sd
                        },
                        env: {
                            let mut e = merged_env;
                            if let Some(req_file) = &validated_requirements {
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
                        checkpoint_glob: eff_checkpoint_glob,
                        checkpoint_archive: item
                            .checkpoint_archive
                            .clone()
                            .or_else(|| defs.checkpoint_archive.clone())
                            .or_else(|| checkpoint_archive.clone())
                            .or(repo_cfg.checkpoint_archive),
                        exclude: {
                            let mut ex = repo_cfg.exclude;
                            for p in &exclude {
                                if !ex.contains(p) {
                                    ex.push(p.clone());
                                }
                            }
                            ex
                        },
                        no_checkpoints: eff_no_checkpoints,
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
                apply_views(&mut spec)?;
                ml_exp_core::identity::validate_id(&spec.project)?;
                ml_exp_core::identity::validate_id(&spec.executor)?;
                specs.push(spec);
            }
            let state_dir = submissions_directory(config);
            let mut rows_json = Vec::with_capacity(specs.len());
            let mut rows_text = Vec::with_capacity(specs.len());
            let mut had_error = false;
            for (spec, outcome) in ml_exp_client::submit::batch_outcomes(&specs, |spec| {
                if preflight {
                    ml_exp_client::submit::preflight(client, spec)
                } else {
                    ml_exp_client::submit::run(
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
                        let status = if let ml_exp_client::Error::SubmissionUnconfirmed {
                            submission,
                            ..
                        } = &err
                        {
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
                Output::Json(doc)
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
                Output::Text(rendered)
            }
        } else {
            let (inline_proj, run_id) = match resolved_run.as_deref() {
                Some(raw) => {
                    let (ip, rn) =
                        ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
                    (ip.map(str::to_owned), Some(rn.to_owned()))
                }
                None => (None, None),
            };
            let profiled_cfg = match profile.as_deref() {
                Some(name) => raw_repo_cfg.with_profile(name)?,
                None => raw_repo_cfg,
            };
            let target_executor = executor
                .as_deref()
                .or(profiled_cfg.executor.as_deref())
                .or(settings.executor.as_deref());
            let repo_cfg = profiled_cfg.for_executor(target_executor);
            let allocation_from_config = allocation.is_none() && repo_cfg.allocation.is_some();
            let mut merged_env: Vec<(String, String)> = repo_cfg.env.clone().into_iter().collect();
            for (k, v) in env {
                merged_env.retain(|(ek, _)| ek != &k);
                merged_env.push((k, v));
            }
            if let Some(req_file) = &validated_requirements {
                let k = ml_exp_core::cloud::agent::AGENT_REQUIREMENTS_ENV;
                merged_env.retain(|(ek, _)| ek != k);
                merged_env.push((k.to_owned(), req_file.clone()));
            }
            let mut merged_data = repo_cfg.data.clone();
            for (name, val) in data {
                merged_data.retain(|(dn, _)| dn != &name);
                merged_data.push((name, val));
            }
            let effective_command = if command.is_empty() {
                let mut combined = repo_cfg.command.clone();
                combined.extend(repo_cfg.args.clone());
                combined
            } else if !repo_cfg.command.is_empty()
                && command.first().is_some_and(|first| first.starts_with('-'))
            {
                let mut combined = repo_cfg.command.clone();
                combined.extend(repo_cfg.args.clone());
                combined.extend(command);
                combined
            } else {
                let mut combined = command;
                if !repo_cfg.args.is_empty() {
                    combined.extend(repo_cfg.args.clone());
                }
                combined
            };
            let effective_torchrun = match launcher.as_deref() {
                Some(l) if l.eq_ignore_ascii_case("torchrun") => true,
                Some(l) if l.eq_ignore_ascii_case("direct") || l.eq_ignore_ascii_case("none") => {
                    false
                }
                _ => torchrun || repo_cfg.torchrun == Some(true),
            };
            let effective_resume = fork_state.map(|s| format!("state:{s}")).or(resume_from);
            let effective_walltime = time.or(repo_cfg.walltime_seconds);
            let effective_max_continuations = resolve_max_continuations(
                max_continuations,
                total_time,
                effective_walltime,
                repo_cfg.max_continuations,
            )?;
            let (no_checkpoints, checkpoint_glob) = resolve_checkpoints(
                no_checkpoints.then_some(true),
                checkpoint_glob,
                repo_cfg.no_checkpoints,
                repo_cfg.checkpoint_glob,
            );
            let effective_tracking = tracking.or(repo_cfg.tracking);
            let effective_wandb_mirror = wandb_mirror.or(repo_cfg.wandb_mirror).or_else(|| {
                if effective_tracking.is_none_or(|t| t.wandb) && !file_disables_wandb {
                    Some("on_metric".into())
                } else {
                    None
                }
            });
            let mut spec = ml_exp_client::submit::spec(
                ml_exp_client::submit::Options {
                    project: inline_proj.or(project).or(repo_cfg.project),
                    executor: executor.or(repo_cfg.executor),
                    directory,
                    dockerfile: dockerfile.or(repo_cfg.dockerfile),
                    runtime: runtime.or(repo_cfg.runtime),
                    command: effective_command,
                    gpus: gpus.or(repo_cfg.gpus),
                    cpus: cpus.or(repo_cfg.cpus),
                    memory_gb: memory.or(repo_cfg.memory),
                    walltime_seconds: effective_walltime,
                    seed,
                    run_id,
                    data: merged_data,
                    shared_datasets: {
                        let mut sd = repo_cfg.shared_datasets.clone();
                        for name in shared_datasets {
                            if !sd.iter().any(|x| x == &name) {
                                sd.push(name);
                            }
                        }
                        sd
                    },
                    env: merged_env,
                    path_prepend: repo_cfg.path_prepend.clone(),
                    allocation: allocation.or(repo_cfg.allocation),
                    allocation_from_config,
                    priority: priority.or(repo_cfg.priority),
                    tracking: effective_tracking,
                    mlflow_experiment: mlflow_experiment.or(repo_cfg.mlflow_experiment),
                    wandb_project: wandb_project.or(repo_cfg.wandb_project),
                    wandb_mirror: effective_wandb_mirror,
                    wandb_resume_from,
                    new_wandb_run,
                    keep_state: keep_state || repo_cfg.keep_state == Some(true),
                    auto_purge_state_on_success: auto_purge_state_on_success
                        || repo_cfg.auto_purge_state_on_success == Some(true),
                    checkpoint_glob,
                    checkpoint_archive: checkpoint_archive.or(repo_cfg.checkpoint_archive),
                    exclude: {
                        let mut ex = repo_cfg.exclude;
                        for p in exclude {
                            if !ex.contains(&p) {
                                ex.push(p);
                            }
                        }
                        ex
                    },
                    no_checkpoints,
                    retry_on_preempt: retry_on_preempt.or(repo_cfg.retry_on_preempt),
                    max_continuations: effective_max_continuations,
                    drain_grace_seconds: resolve_drain_grace(
                        drain_grace,
                        repo_cfg.drain_grace_seconds,
                        effective_walltime,
                    ),
                    stall_timeout_seconds: stall_timeout.or(repo_cfg.stall_timeout_seconds),
                    resume_from: effective_resume,
                    mount_runs,
                    torchrun: effective_torchrun,
                    min_gpus: min_gpus.or(repo_cfg.min_gpus),
                    fallback_timeout_seconds: queue_timeout.or(repo_cfg.fallback_timeout_seconds),
                    target_gpus: target_gpus.or(repo_cfg.target_gpus),
                    auto_upscale: auto_upscale || repo_cfg.auto_upscale == Some(true),
                    group: group.or_else(env_group).or(repo_cfg.group),
                },
                file_bytes.as_deref(),
                settings.project.as_deref(),
                settings.executor.as_deref(),
            )?;
            apply_views(&mut spec)?;
            ml_exp_core::identity::validate_id(&spec.project)?;
            ml_exp_core::identity::validate_id(&spec.executor)?;
            if preflight {
                let val = ml_exp_client::submit::preflight_with_seeds(client, &spec, &seeds)?;
                if json_output {
                    Output::Json(val)
                } else {
                    Output::Text(presentation::preflight_summary(&val))
                }
            } else {
                let auto_yes = !ask_confirm;
                let value = if !seeds.is_empty() {
                    ml_exp_client::submit::run_seeds(
                        client,
                        &spec,
                        &seeds,
                        &submissions_directory(config),
                        hooks(
                            &mut |summary| confirm(summary, auto_yes),
                            &mut printed,
                            wait,
                        ),
                    )?
                } else {
                    ml_exp_client::submit::run(
                        client,
                        &spec,
                        &submissions_directory(config),
                        hooks(
                            &mut |summary| confirm(summary, auto_yes),
                            &mut printed,
                            wait,
                        ),
                    )?
                };
                report(value, json_output)?
            }
        }
    };
    Ok(out)
}

fn resolve_checkpoints(
    explicit_no_checkpoints: Option<bool>,
    explicit_glob: Option<String>,
    repo_no_checkpoints: Option<bool>,
    repo_glob: Option<String>,
) -> (bool, Option<String>) {
    // Only suppress the inherited glob. Keep explicit conflicts visible to submit::spec.
    let glob = if explicit_no_checkpoints == Some(true) {
        explicit_glob
    } else {
        explicit_glob.or(repo_glob)
    };
    (
        explicit_no_checkpoints
            .or(repo_no_checkpoints)
            .unwrap_or(false),
        glob,
    )
}

fn resolve_drain_grace(
    explicit_drain: Option<u64>,
    repo_drain: Option<u64>,
    walltime_seconds: Option<u64>,
) -> Option<u64> {
    if explicit_drain.is_some() {
        return explicit_drain;
    }
    match (repo_drain, walltime_seconds) {
        (Some(cfg_d), Some(w)) if cfg_d >= w => {
            eprintln!(
                "note: omitting ml-exp.toml drain_grace ({cfg_d}s) because --time ({w}s) <= drain_grace"
            );
            None
        }
        (cfg_opt, _) => cfg_opt,
    }
}

fn resolve_max_continuations(
    explicit: Option<u32>,
    total_time: Option<u64>,
    per_attempt_walltime: Option<u64>,
    repo_default: Option<u32>,
) -> Result<Option<u32>, Box<dyn std::error::Error>> {
    if let Some(n) = explicit {
        return Ok(Some(n));
    }
    if let Some(total) = total_time {
        if total == 0 {
            return Err("--total-time must be greater than 0".into());
        }
        let Some(per) = per_attempt_walltime.filter(|&w| w > 0) else {
            return Err(
                "--total-time requires per-attempt --time (e.g. `--time 24h --total-time 72h`)"
                    .into(),
            );
        };
        let needed = (total.saturating_sub(1)) / per;
        if needed > 50 {
            return Err(format!(
                "--total-time requires {needed} continuations (maximum 50); increase per-attempt --time"
            )
            .into());
        }
        return Ok(Some(needed as u32));
    }
    Ok(repo_default)
}

#[cfg(test)]
mod tests {
    use super::resolve_checkpoints;
    use crate::cli_args::{Args, Command};
    use clap::Parser;
    use ml_exp_client::repo_config::RepoConfig;

    #[test]
    fn cli_no_checkpoints_overrides_toml_glob() {
        let config =
            RepoConfig::parse_ml_exp_toml(r#"checkpoint_glob = "snapshots/step_*.pt""#).unwrap();
        // Parsing the full clap tree needs the CLI's stack size in debug builds.
        let submit = std::thread::Builder::new()
            .stack_size(crate::STACK_BYTES)
            .spawn(|| {
                let args = Args::try_parse_from(["ml-exp", "submit", "probe", "--no-checkpoints"])
                    .unwrap();
                let Command::Submit(submit) = args.command else {
                    panic!("expected submit");
                };
                submit
            })
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(
            resolve_checkpoints(
                None,
                None,
                config.no_checkpoints,
                config.checkpoint_glob.clone()
            ),
            (false, Some("snapshots/step_*.pt".into()))
        );
        assert_eq!(
            resolve_checkpoints(
                submit.no_checkpoints.then_some(true),
                submit.checkpoint_glob,
                config.no_checkpoints,
                config.checkpoint_glob,
            ),
            (true, None)
        );
    }

    #[test]
    fn batch_checkpoint_overrides_preserve_explicit_conflicts() {
        let glob = Some("snapshots/step_*.pt".to_owned());
        assert_eq!(
            resolve_checkpoints(Some(false), None, Some(true), glob.clone()),
            (false, glob.clone())
        );
        assert_eq!(
            resolve_checkpoints(Some(true), glob.clone(), None, None),
            (true, glob)
        );
    }
}

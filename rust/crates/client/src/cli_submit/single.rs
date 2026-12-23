//! Submit one Run, or one Run for each seed.
use super::*;

pub(super) fn handle(
    args: SubmitArgs,
    inputs: Inputs<'_>,
) -> Result<Output, Box<dyn std::error::Error>> {
    let Inputs {
        client,
        settings,
        config,
        json_output,
        directory,
        resolved_run,
        repo,
        file_bytes,
        file_disables_wandb,
        checkpoints,
        views,
        ..
    } = inputs;
    let SubmitArgs {
        gpus,
        min_gpus,
        queue_timeout,
        target_gpus,
        auto_upscale,
        time,
        project,
        executor,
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
        exclude,
        retry_on_preempt,
        max_continuations,
        total_time,
        drain_grace,
        stall_timeout,
        resume_from,
        fork_state,
        mount_runs,
        torchrun,
        launcher,
        profile,
        group,
        seed,
        seeds,
        dockerfile,
        runtime,
        requirements,
        wait,
        preflight,
        command,
        confirm: ask_confirm,
        ..
    } = args;
    let (inline_proj, run_id) = match resolved_run.as_deref() {
        Some(raw) => {
            let (ip, rn) = submit::split_project_run(project.as_deref(), raw)?;
            (ip.map(str::to_owned), Some(rn.to_owned()))
        }
        None => (None, None),
    };
    let profiled_cfg = match profile.as_deref() {
        Some(name) => repo.with_profile(name)?,
        None => repo,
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
    if let Some(req_file) = &requirements {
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
        Some(l) if l.eq_ignore_ascii_case("direct") || l.eq_ignore_ascii_case("none") => false,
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
    let effective_tracking = tracking.or(repo_cfg.tracking);
    let effective_wandb_mirror = wandb_mirror.or(repo_cfg.wandb_mirror).or_else(|| {
        if effective_tracking.is_none_or(|t| t.wandb) && !file_disables_wandb {
            Some("on_metric".into())
        } else {
            None
        }
    });
    let mut spec = submit::spec(
        submit::Options {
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
            checkpoint_defaults: repo_cfg.checkpoints,
            checkpoints,
            exclude: {
                let mut ex = repo_cfg.exclude;
                for p in exclude {
                    if !ex.contains(&p) {
                        ex.push(p);
                    }
                }
                ex
            },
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
    views.apply(&mut spec)?;
    ml_exp_core::identity::validate_id(&spec.project)?;
    ml_exp_core::identity::validate_id(&spec.executor)?;
    if preflight {
        let val = submit::preflight_with_seeds(client, &spec, &seeds)?;
        if json_output {
            Ok(Output::Json(val))
        } else {
            Ok(Output::Text(presentation::preflight_summary(&val)))
        }
    } else {
        let auto_yes = !ask_confirm;
        let value = if !seeds.is_empty() {
            submit::run_seeds(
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
            submit::run(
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
        report(value, json_output)
    }
}

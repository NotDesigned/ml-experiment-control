//! Continue or retry a Run.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: ResumeArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let ResumeArgs {
        run_pos,
        run,
        project,
        checkpoint,
        executor,
        runtime,
        gpus,
        cpus,
        memory,
        time,
        allocation,
        priority,
        min_gpus,
        queue_timeout,
        retry_on_preempt,
        max_continuations,
        drain_grace,
        stall_timeout,
        reupload_code,
        dir,
        exclude,
        overrides: param_overrides,
        env,
        target_gpus,
        auto_upscale,
        new_wandb_run,
        new_run,
        rescale,
        reconcile,
        timeout,
        wait,
        confirm: ask_confirm,
        yes: _,
        detach: _,
        command,
    } = command;

    if run_pos.is_some() && run.is_some() {
        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
    }
    let raw_target = run_pos
        .or(run)
        .ok_or("specify which Run to resume: `ml-exp resume <RUN>`")?;
    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
    let state_dir = submissions_directory(config);
    let chosen_dir = ml_exp_client::submit::sync_run_directory(
        client,
        &state_dir,
        project.as_deref(),
        default_proj,
        &raw_target,
    )?;
    let overrides = ml_exp_client::submit::RetryOverrides {
        new_run_id: new_run,
        gpus,
        cpus,
        memory_gb: memory,
        walltime_seconds: time,
        allocation,
        priority,
        retry_on_preempt,
        max_continuations,
        drain_grace_seconds: drain_grace,
        stall_timeout_seconds: stall_timeout,
        min_gpus,
        fallback_timeout_seconds: queue_timeout,
        target_gpus,
        auto_upscale,
        checkpoint: checkpoint.clone(),
        reupload_code_dir: reupload_code.then(|| dir.unwrap_or_else(|| PathBuf::from("."))),
        exclude,
        executor,
        runtime_id: runtime,
        command: (!command.is_empty()).then_some(command),
        overrides: param_overrides,
        env: env.into_iter().collect(),
        new_wandb_run,
    };
    Ok(if reconcile {
        if overrides.has_shape_changes() || checkpoint.is_some() {
            return Err(
                                "cannot combine `--reconcile` with resource/checkpoint overrides; reconcile first, then run `ml-exp resume <RUN>`"
                                    .into(),
                            );
        }
        let health = client.health()?;
        let latest = ml_exp_client::submit::latest(&chosen_dir)?;
        let submission = latest
            .submission_id
            .ok_or(ml_exp_client::Error::Observation(
                "this Run has no submission to reconcile yet",
            ))?;
        let val = submissions::reconcile_run(
            client,
            &submission,
            &latest.project,
            &latest.run_id,
            &health,
        )?;
        if ctx.json {
            Output::Json(val)
        } else {
            let st = val["status"].as_str().unwrap_or("UNKNOWN");
            let err = val["execution"]["error"]
                .as_str()
                .map(|e| format!(" ({e})"))
                .unwrap_or_default();
            let sched_state = val
                .pointer("/cloud_observation/observation/state")
                .or_else(|| val.pointer("/execution/result/observation/status/state"))
                .or_else(|| val.pointer("/execution/result/observation/state"))
                .and_then(serde_json::Value::as_str);
            let native_state = val
                .pointer("/cloud_observation/observation/provider_state")
                .and_then(serde_json::Value::as_str);
            let sched_suffix = match (sched_state, native_state) {
                (Some(s), Some(n)) if !n.is_empty() && !s.eq_ignore_ascii_case(n) => {
                    format!(" · {s} ({n})")
                }
                (Some(s), _) => format!(" · {s}"),
                _ => String::new(),
            };
            Output::Text(format!(
                "Reconciled {}/{} ({submission}): {st}{sched_suffix}{err}",
                latest.project, latest.run_id
            ))
        }
    } else if rescale {
        if !overrides.has_shape_changes() {
            return Err(
                                "specify at least one override with `--rescale` (e.g. `--gpus 4`, `--time 6h`, `--update-code`, `-o train.micro_batch_size=16`, or `--target-gpus 8`)"
                                    .into(),
                            );
        }
        let auto_yes = !ask_confirm;
        let value = ml_exp_client::submit::rescale(
            client,
            &state_dir,
            &chosen_dir,
            overrides,
            std::time::Duration::from_secs(timeout),
            hooks(
                &mut |summary| confirm(summary, auto_yes),
                &mut printed,
                wait,
            ),
        )?;
        report(value, ctx.json)?
    } else {
        let auto_yes = !ask_confirm;
        let value = if overrides.has_shape_changes() {
            ml_exp_client::submit::resume_with_overrides(
                client,
                &state_dir,
                &chosen_dir,
                overrides,
                std::time::Duration::from_secs(timeout),
                hooks(
                    &mut |summary| confirm(summary, auto_yes),
                    &mut printed,
                    wait,
                ),
            )?
        } else {
            ml_exp_client::submit::retry(
                client,
                &chosen_dir,
                checkpoint,
                hooks(
                    &mut |summary| confirm(summary, auto_yes),
                    &mut printed,
                    wait,
                ),
            )?
        };
        report(value, ctx.json)?
    })
}

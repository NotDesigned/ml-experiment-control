//! Retry the latest Attempt.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: RetryArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let RetryArgs {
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
        wait,
        confirm: ask_confirm,
        yes: _,
        detach: _,
        command,
    } = command;

    if run_pos.is_some() && run.is_some() {
        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
    }
    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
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
    let state_dir = submissions_directory(config);
    let raw_target = run_pos
        .or(run)
        .ok_or("specify which Run to retry: `ml-exp retry <RUN>`")?;
    let chosen_dir = ml_exp_client::submit::sync_run_directory(
        client,
        &state_dir,
        project.as_deref(),
        default_proj,
        &raw_target,
    )?;
    let auto_yes = !ask_confirm;
    let value = if overrides.has_shape_changes() {
        ml_exp_client::submit::continue_with_overrides(
            client,
            &state_dir,
            &chosen_dir,
            overrides,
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
    report(value, ctx.json)
}

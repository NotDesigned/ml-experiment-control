//! Cancel a Run and keep its state.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: PauseArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let PauseArgs {
        run_pos,
        run,
        project,
        timeout,
        confirm: ask_confirm,
        yes: _,
    } = command;

    if run_pos.is_some() && run.is_some() {
        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
    }
    let raw_target = run_pos
        .or(run)
        .ok_or("specify which Run to pause: `ml-exp pause <RUN>`")?;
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
    let auto_yes = !ask_confirm;
    let value = ml_exp_client::submit::pause(
        client,
        &chosen_dir,
        std::time::Duration::from_secs(timeout),
        hooks(
            &mut |summary| confirm(summary, auto_yes),
            &mut printed,
            false,
        ),
    )?;
    Ok(if ctx.json {
        Output::Json(value)
    } else {
        let proj = value["project"].as_str().unwrap_or("-");
        let run_name = value["run_id"].as_str().unwrap_or("-");
        let pinned = if value["keep_state_pinned"] == true {
            "state/ pinned"
        } else {
            "state/ retained"
        };
        Output::Text(format!(
            "Paused {proj}/{run_name} ({pinned}; resume anytime with `ml-exp resume {run_name}`)."
        ))
    })
}

//! Cancel a Run and keep its state.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: PauseArgs) -> CommandResult {
    let run = one_run(
        command.run_pos,
        command.run,
        "specify which Run to pause: `ml-exp pause <RUN>`",
    )?;
    let value = pause(
        ctx,
        command.project.as_deref(),
        &run,
        command.timeout,
        !command.confirm,
    )?;
    Ok(ctx.show(value, paused))
}

pub(crate) fn pause(
    ctx: &Context<'_>,
    project: Option<&str>,
    run: &str,
    timeout: u64,
    yes: bool,
) -> Result<serde_json::Value, ml_exp_client::Error> {
    ml_exp_client::submit::pause(
        ctx.client,
        &ctx.run_directory(project, run)?,
        std::time::Duration::from_secs(timeout),
        hooks(&mut |summary| confirm(summary, yes), &mut printed, false),
    )
}

pub(crate) fn paused(value: &serde_json::Value) -> String {
    let project = value["project"].as_str().unwrap_or("-");
    let run = value["run_id"].as_str().unwrap_or("-");
    let state = if value["keep_state_pinned"] == true {
        "pinned"
    } else {
        "retained"
    };
    format!("Paused {project}/{run} (state/ {state}; resume anytime with `ml-exp resume {run}`).")
}

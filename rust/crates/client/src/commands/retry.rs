//! Retry the latest Attempt.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: RetryArgs) -> CommandResult {
    let client = ctx.client;
    let run = one_run(
        command.run_pos,
        command.run,
        "specify which Run to retry: `ml-exp retry <RUN>`",
    )?;
    let overrides = ml_exp_client::submit::RetryOverrides::from(command.changes);
    let chosen_dir = ctx.run_directory(command.project.as_deref(), &run)?;
    let mut ask = |summary: &str| confirm(summary, !command.confirm);
    let mut say = printed;
    let hooks = hooks(&mut ask, &mut say, command.wait);
    let value = if overrides.has_shape_changes() {
        ml_exp_client::submit::continue_with_overrides(
            client,
            &submissions_directory(ctx.config),
            &chosen_dir,
            overrides,
            hooks,
        )?
    } else {
        ml_exp_client::submit::retry(client, &chosen_dir, overrides.checkpoint, hooks)?
    };
    report(value, ctx.json)
}

//! Continue or retry a Run.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: ResumeArgs) -> CommandResult {
    let client = ctx.client;
    let run = one_run(
        command.run_pos,
        command.run,
        "specify which Run to resume: `ml-exp resume <RUN>`",
    )?;
    let state_dir = submissions_directory(ctx.config);
    let chosen_dir = ctx.run_directory(command.project.as_deref(), &run)?;
    let overrides = ml_exp_client::submit::RetryOverrides::from(command.changes);
    if command.reconcile {
        if overrides.has_shape_changes() || overrides.checkpoint.is_some() {
            return Err("cannot combine `--reconcile` with resource/checkpoint overrides; reconcile first, then run `ml-exp resume <RUN>`".into());
        }
        return reconcile::settle(ctx, &chosen_dir, &client.health()?);
    }
    if command.rescale && !overrides.has_shape_changes() {
        return Err("specify at least one override with `--rescale` (e.g. `--gpus 4`, `--time 6h`, `--update-code`, `-o train.micro_batch_size=16`, or `--target-gpus 8`)".into());
    }
    let stop_within = std::time::Duration::from_secs(command.timeout);
    let mut ask = |summary: &str| confirm(summary, !command.confirm);
    let mut say = printed;
    let hooks = hooks(&mut ask, &mut say, command.wait);
    let value = if command.rescale {
        ml_exp_client::submit::rescale(
            client,
            &state_dir,
            &chosen_dir,
            overrides,
            stop_within,
            hooks,
        )?
    } else if overrides.has_shape_changes() {
        ml_exp_client::submit::resume_with_overrides(
            client,
            &state_dir,
            &chosen_dir,
            overrides,
            stop_within,
            hooks,
        )?
    } else {
        ml_exp_client::submit::retry(client, &chosen_dir, overrides.checkpoint, hooks)?
    };
    report(value, ctx.json)
}

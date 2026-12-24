//! Continue an active Run with new resources.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: RescaleArgs) -> CommandResult {
    let run = one_run(
        command.run_pos,
        command.run,
        "specify which Run to rescale: `ml-exp rescale <RUN> --gpus N`",
    )?;
    let overrides = ml_exp_client::submit::RetryOverrides::from(command.changes);
    if !overrides.has_shape_changes() {
        return Err("specify at least one override (e.g. `--gpus 4`, `--time 6h`, `--update-code`, `-o train.micro_batch_size=16`, or `--target-gpus 8`)".into());
    }
    let chosen_dir = ctx.run_directory(command.project.as_deref(), &run)?;
    let value = ml_exp_client::submit::rescale(
        ctx.client,
        &submissions_directory(ctx.config),
        &chosen_dir,
        overrides,
        std::time::Duration::from_secs(command.timeout),
        hooks(
            &mut |summary| confirm(summary, !command.confirm),
            &mut printed,
            command.wait,
        ),
    )?;
    report(value, ctx.json)
}

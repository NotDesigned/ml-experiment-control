//! List active Runs.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: PsArgs) -> CommandResult {
    let Context { client, .. } = *ctx;
    let PsArgs {
        project,
        group,
        executor,
        state,
        all,
        limit,
        wide,
    } = command;

    if !(1..=500).contains(&limit) {
        return Err("ps --limit must be 1..500".into());
    }
    let health = client.health()?;
    let value = fetch_active_runs(
        client,
        &health,
        limit,
        state.as_deref(),
        all,
        all,
        project.as_deref(),
        group.as_deref(),
        executor.as_deref(),
    )?;
    Ok(if ctx.json {
        Output::Json(value)
    } else {
        Output::Text(presentation::active_runs_with_options(&value, wide))
    })
}

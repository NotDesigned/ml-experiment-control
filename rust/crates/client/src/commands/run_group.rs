//! The detailed `run` commands.
use super::*;

mod logs;
mod metrics;
mod status;

pub(crate) fn handle(ctx: &Context<'_>, command: Run, inputs: RunInputs) -> CommandResult {
    let client = ctx.client;
    let RunInputs {
        batch,
        experiment,
        saved,
        submission_plan,
        watch_duration,
    } = inputs;

    let health = if matches!(&command, Run::Status(_)) {
        super::status::observation_health(|| client.health(), std::thread::sleep)?
    } else {
        client.health()?
    };
    Ok(match command {
        Run::Batch {
            project, state_dir, ..
        } => Output::Json(ml_exp_client::batch::prepare(
            client,
            &project,
            batch.as_ref().ok_or("batch unavailable")?,
            &state_dir,
            &health,
        )?),
        Run::BatchStatus { state_dir } => {
            Output::Json(ml_exp_client::batch::status(client, &state_dir)?)
        }
        Run::BatchContinue {
            state_dir,
            confirmation,
        } => Output::Json(ml_exp_client::batch::advance(
            client,
            &state_dir,
            &confirmation,
        )?),
        Run::BatchSubmit {
            state_dir,
            max_active,
            confirmation,
        } => Output::Json(ml_exp_client::batch::dispatch(
            client,
            &state_dir,
            max_active,
            &confirmation,
            &health,
        )?),
        Run::Start { project, state, .. } => Output::Json(ml_exp_client::preparations::prepare(
            client,
            &project,
            experiment.as_ref().ok_or("experiment unavailable")?,
            &state,
            &health,
        )?),
        Run::Continue {
            project,
            preparation,
            confirmation,
        } => Output::Json(ml_exp_client::preparations::advance(
            client,
            &project,
            &preparation,
            &confirmation,
        )?),
        Run::Collect { submission } => {
            Output::Json(artifacts::observe(client, &submission, true, &health)?)
        }
        Run::PurgeState {
            project,
            run,
            attempt,
            confirmation,
            ..
        } => Output::Json(ml_exp_client::purge_state::purge(
            client,
            project.as_deref().ok_or("missing project")?,
            run.as_deref().ok_or("missing run")?,
            attempt.as_deref(),
            &confirmation,
        )?),
        Run::Artifacts { submission } => {
            Output::Json(artifacts::observe(client, &submission, false, &health)?)
        }
        Run::Files { submission } => Output::Json(artifacts::files(client, &submission, &health)?),
        Run::File {
            submission,
            path,
            output,
        } => Output::Json(artifacts::download_file(
            client,
            &submission,
            &path,
            &output,
            &health,
        )?),
        Run::Download {
            submission,
            output,
            keep,
            keep_state,
        } => {
            if keep_state {
                ml_exp_client::purge_state::set_keep_state_for_submission(
                    client,
                    &submission,
                    true,
                )?;
            }
            let mut val = artifacts::download(client, &submission, &output, !keep, &health)?;
            if keep_state {
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("keep_state".into(), serde_json::json!(true));
                }
            }
            Output::Json(val)
        }
        Run::Attach { .. } | Run::LocalStatus { .. } => {
            unreachable!("local commands handled above")
        }
        Run::Checkpoints { attempt, .. } if !ctx.json => Output::Text(presentation::checkpoints(
            &submissions::execute(
                client,
                submission_plan.as_ref().expect("validated native plan"),
                &health,
            )?,
            attempt.is_some(),
        )),
        Run::Tracking { .. } if !ctx.json => {
            Output::Text(presentation::tracking(&submissions::execute(
                client,
                submission_plan.as_ref().expect("validated native plan"),
                &health,
            )?))
        }
        Run::Tracking { .. }
        | Run::Sync { .. }
        | Run::History { .. }
        | Run::Retry { .. }
        | Run::Create { .. }
        | Run::Prepare { .. }
        | Run::Preparation { .. }
        | Run::Submission { .. }
        | Run::Renew { .. }
        | Run::Execute { .. }
        | Run::Cancel { .. }
        | Run::Reconcile { .. }
        | Run::Refresh { .. }
        | Run::Checkpoint { .. }
        | Run::Checkpoints { .. } => Output::Json(submissions::execute(
            client,
            submission_plan.as_ref().expect("validated native plan"),
            &health,
        )?),
        Run::Status(args) => status::handle(ctx, &health, saved.as_ref(), watch_duration, args)?,
        Run::Logs(args) => {
            logs::handle(ctx, &health, saved.as_ref(), submission_plan.as_ref(), args)?
        }
        Run::AppendDerived {
            target,
            metrics,
            confirmation,
            ..
        } => Output::Json(ml_exp_client::derived::append(
            client,
            saved.as_ref(),
            target.selection(),
            &metrics,
            &confirmation,
        )?),
        Run::RebuildWandb {
            target,
            exclude_names,
            confirmation,
            ..
        } => Output::Json(ml_exp_client::wandb_rebuild::rebuild(
            client,
            saved.as_ref(),
            target.selection(),
            &exclude_names,
            &confirmation,
        )?),
        Run::Diagnose { target, lines, .. } => {
            let value =
                read::provider_diagnostics(client, saved.as_ref(), target.selection(), lines)?;
            ctx.show(value, presentation::provider_diagnostics)
        }
        Run::Metrics(args) => metrics::handle(ctx, saved.as_ref(), args)?,
    })
}

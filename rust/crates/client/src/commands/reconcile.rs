//! Settle an uncertain submission.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: ReconcileArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let ReconcileArgs {
        run_pos,
        run,
        project,
    } = command;

    if run_pos.is_some() && run.is_some() {
        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
    }
    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
    let state_dir = submissions_directory(config);
    let health = client.health()?;
    let raw_target = run_pos
        .or(run)
        .ok_or("specify which Run to reconcile: `ml-exp reconcile <RUN>`")?;
    let chosen_dir = ml_exp_client::submit::sync_run_directory(
        client,
        &state_dir,
        project.as_deref(),
        default_proj,
        &raw_target,
    )?;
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
    Ok(if ctx.json {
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
    })
}

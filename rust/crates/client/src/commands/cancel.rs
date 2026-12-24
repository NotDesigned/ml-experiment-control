//! Cancel Runs.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: CancelArgs) -> CommandResult {
    let Context { client, config, .. } = *ctx;
    let CancelArgs {
        runs_pos,
        run,
        project,
        pause,
        timeout,
        confirm: ask_confirm,
        yes: _,
    } = command;

    let mut targets = runs_pos;
    targets.extend(run);
    targets.retain(|s| !s.trim().is_empty());
    if targets.is_empty() {
        return Err("specify which Run(s) to cancel: `ml-exp cancel <RUN> [<RUN2>...]`".into());
    }
    let default_proj = ctx.project();
    let state_dir = submissions_directory(config);
    let auto_yes = !ask_confirm;
    Ok(if pause {
        let mut values = targets
            .iter()
            .map(|run| pause::pause(ctx, project.as_deref(), run, timeout, auto_yes))
            .collect::<Result<Vec<_>, _>>()?;
        if !ctx.json {
            Output::Text(
                values
                    .iter()
                    .map(pause::paused)
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        } else if values.len() == 1 {
            Output::Json(values.remove(0))
        } else {
            Output::Json(serde_json::json!({ "paused": values }))
        }
    } else {
        let mut cancelled_vals = Vec::with_capacity(targets.len());
        let mut cancelled_names = Vec::with_capacity(targets.len());
        for raw in &targets {
            let (run_name, value) = ml_exp_client::submit::cancel_named(
                client,
                &state_dir,
                project.as_deref(),
                default_proj.as_deref(),
                raw,
                hooks(
                    &mut |summary| confirm(summary, auto_yes),
                    &mut printed,
                    false,
                ),
            )?;
            cancelled_names.push(run_name);
            cancelled_vals.push(value);
        }
        if ctx.json {
            if cancelled_vals.len() == 1 {
                Output::Json(cancelled_vals.remove(0))
            } else {
                Output::Json(serde_json::json!({ "cancelled": cancelled_vals }))
            }
        } else {
            let mut before_submission = Vec::new();
            let mut already_finished: Vec<String> = Vec::new();
            let mut verified: Vec<String> = Vec::new();
            let mut pending: Vec<String> = Vec::new();
            let mut uncertain: Vec<String> = Vec::new();
            for (name, val) in cancelled_names.iter().zip(cancelled_vals.iter()) {
                if val["status"] == "CANCELLED"
                    && val["preparation_id"].is_string()
                    && val["scheduler_submitted"] == false
                {
                    before_submission.push(name.clone());
                    continue;
                }
                let is_uncertain = val["delivery_uncertain"] == true;
                let is_verified = val["cancellation"]["termination_verified"] == true
                    || val["cloud_observation"]["termination_verified"] == true;
                if is_uncertain {
                    let reason = val["delivery_reason"]
                        .as_str()
                        .unwrap_or("backend unreachable or timeout");
                    uncertain.push(format!("{name} ({reason})"));
                } else if is_verified
                    && val["job_state"]
                        .as_str()
                        .or_else(|| ml_exp_client::submit::job_state(val))
                        == Some("SUCCEEDED")
                {
                    already_finished.push(name.clone());
                } else if is_verified {
                    verified.push(name.clone());
                } else {
                    pending.push(name.clone());
                }
            }
            let mut lines = Vec::new();
            if !before_submission.is_empty() {
                lines.push(format!(
                    "Cancelled before submission: {}.",
                    before_submission.join(", ")
                ));
            }
            if !already_finished.is_empty() {
                lines.push(format!(
                    "Already finished successfully, nothing was cancelled: {}.",
                    already_finished.join(", ")
                ));
            }
            if !verified.is_empty() {
                lines.push(format!(
                    "Cancelled (termination verified): {}.",
                    verified.join(", ")
                ));
            }
            if !pending.is_empty() {
                lines.push(format!(
                    "Cancel requested for: {}. `ml-exp status` shows when stopped.",
                    pending.join(", ")
                ));
            }
            if !uncertain.is_empty() {
                lines.push(format!(
                                    "WARNING: cancel delivery UNCERTAIN (remote job/container may STILL BE RUNNING): {}. Re-run `ml-exp cancel` once the backend is reachable.",
                                    uncertain.join(", ")
                                ));
                write_stdout_line(&lines.join("\n"))?;
                return Err(Box::new(crate::Reported(
                    "cancel could not be confirmed on remote backend".into(),
                )));
            }
            Output::Text(lines.join("\n"))
        }
    })
}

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
    let single = targets.len() == 1;
    let mut done = Vec::with_capacity(targets.len());
    let mut failed = Vec::new();
    for raw in targets {
        let outcome = if pause {
            pause::pause(ctx, project.as_deref(), &raw, timeout, auto_yes)
                .map(|value| (raw.clone(), value))
        } else {
            ml_exp_client::submit::cancel_named(
                client,
                &state_dir,
                project.as_deref(),
                default_proj.as_deref(),
                &raw,
                hooks(
                    &mut |summary| confirm(summary, auto_yes),
                    &mut printed,
                    false,
                ),
            )
        };
        match outcome {
            Ok(row) => done.push(row),
            Err(error) if single => return Err(error.into()),
            // The other Runs still hold their machines, so each of them is tried.
            Err(error) => failed.push((raw, error)),
        }
    }
    let uncertain = done
        .iter()
        .any(|(_, value)| value["delivery_uncertain"] == true);
    let output = if ctx.json && single {
        Output::Json(done.remove(0).1)
    } else if ctx.json {
        let values: Vec<_> = done.into_iter().map(|(_, value)| value).collect();
        let key = if pause { "paused" } else { "cancelled" };
        let mut document = serde_json::json!({ key: values });
        if !failed.is_empty() {
            let rows = failed.iter().map(|(run, error)| {
                let mut row = ml_exp_client::error_document(error);
                row["run"] = run.as_str().into();
                row
            });
            document["failed"] = rows.collect();
        }
        Output::Json(document)
    } else {
        let mut lines = if pause {
            done.iter().map(|(_, value)| pause::paused(value)).collect()
        } else {
            cancelled(&done)
        };
        lines.extend(
            failed
                .iter()
                .map(|(run, error)| format!("Failed for {run}: {error}")),
        );
        Output::Text(lines.join("\n"))
    };
    let error = if uncertain {
        Some("cancel could not be confirmed on remote backend".into())
    } else {
        failed.into_iter().next().map(|(_, error)| error.into())
    };
    finish(output, error)
}

/// One line for each way in which these Runs were cancelled.
fn cancelled(done: &[(String, serde_json::Value)]) -> Vec<String> {
    let mut not_sent = Vec::new();
    let mut before_submission = Vec::new();
    let mut already_finished: Vec<String> = Vec::new();
    let mut verified: Vec<String> = Vec::new();
    let mut pending: Vec<String> = Vec::new();
    let mut uncertain: Vec<String> = Vec::new();
    for (name, val) in done {
        if val["status"] == "NOT_SENT" && val["scheduler_submitted"] == false {
            not_sent.push(name.clone());
            continue;
        }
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
    if !not_sent.is_empty() {
        lines.push(format!(
            "Never sent to the scheduler, automatic submission stopped: {}.",
            not_sent.join(", ")
        ));
    }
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
    }
    lines
}

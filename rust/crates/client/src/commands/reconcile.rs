//! Settle an uncertain submission.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: ReconcileArgs) -> CommandResult {
    let run = one_run(
        command.run_pos,
        command.run,
        "specify which Run to reconcile: `ml-exp reconcile <RUN>`",
    )?;
    let health = ctx.client.health()?;
    settle(
        ctx,
        &ctx.run_directory(command.project.as_deref(), &run)?,
        &health,
    )
}

/// Ask the scheduler what became of the last submission in `directory`.
pub(crate) fn settle(
    ctx: &Context<'_>,
    directory: &Path,
    health: &serde_json::Value,
) -> CommandResult {
    let latest = ml_exp_client::submit::latest(directory)?;
    let submission = latest
        .submission_id
        .ok_or(ml_exp_client::Error::Observation(
            "this Run has no submission to reconcile yet",
        ))?;
    let val = submissions::reconcile_run(
        ctx.client,
        &submission,
        &latest.project,
        &latest.run_id,
        health,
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
            "Reconciled {}/{} ({submission}): {st}{sched_suffix}{err}{}",
            latest.project,
            latest.run_id,
            unsent_note(&val)
        ))
    })
}

/// There is nothing to settle for a submission that was never sent. Say so, and why.
fn unsent_note(view: &serde_json::Value) -> String {
    use ml_exp_core::slurm::delivery::DeliveryFailure;
    if view["status"] != "PREPARED" {
        return String::new();
    }
    let reason = serde_json::from_value::<DeliveryFailure>(view["delivery_failure"].clone())
        .map(|reason| format!(": {}", reason.detail()))
        .unwrap_or_default();
    format!(". No job has been sent yet{reason}")
}

#[test]
fn an_unsent_submission_says_so_with_the_delivery_failure() {
    use serde_json::json;
    let note = |status: &str, reason: serde_json::Value| {
        unsent_note(&json!({"status":status,"delivery_failure":reason}))
    };
    assert_eq!(note("PREPARED", json!(null)), ". No job has been sent yet");
    assert!(note("PREPARED", json!("CONNECTION_FAILED")).contains("sent yet: SSH connection"));
    assert_eq!(note("VERIFIED", json!(null)), "");
}

//! The one-screen status of a Run.
use super::*;

/// Clean single-state stage-folded status summary (`ml-exp status <run>`).
/// Suppresses `NOT_OBSERVED` / protocol noise unless `--verbose` is requested.
pub fn concise_status_for(value: &Value, named: bool) -> Result<String> {
    root(value)?;
    let preparation = object(get(value, "preparation"));
    let scheduler = object(get(value, "scheduler"));
    let training = object(get(value, "training"));
    let publication = object(get(value, "publication"));
    let verification = object(get(value, "verification"));
    let progress = object(get(value, "progress"));
    let model = object(get(value, "model"));

    let raw_sched = Some(displayed_status(value, ""))
        // Keep the preparation phase and elapsed time in the concise view.
        .filter(|state| {
            !matches!(*state, "PREPARING_IMAGE" | "AWAITING_SUBMISSION")
                || get(scheduler, "state") != "NOT_SUBMITTED"
                || !get(preparation, "status").is_string()
        })
        .or_else(|| get(scheduler, "state").as_str())
        .unwrap_or("");
    let prep_status = get(preparation, "status").as_str().unwrap_or("");
    let prep_runtime = object(get(preparation, "runtime"));
    let rt_progress = object(get(prep_runtime, "progress"));
    let rt_error = object(get(prep_runtime, "build_error"));
    let mut prep_detail: Option<String> = None;
    let mut image_error_line: Option<String> = None;

    let has_pending_prep = matches!(
        prep_status,
        "PREPARED" | "PREPARING" | "AWAITING_CONFIRMATION" | "BUILDING" | "READY"
    ) || get(value, "preparation_id").is_string();
    let state = if !matches!(raw_sched, "" | "NOT_OBSERVED" | "NOT_SUBMITTED" | "UNKNOWN") {
        raw_sched.to_owned()
    } else if value["timing"]["confirmation_reason"] == "MISSING_SLURM_PREPARATION"
        || value["submission_status"] != "EXECUTING"
            && value["reconcile_submission"]
                .as_str()
                .is_some_and(|id| ml_exp_core::operations::validate_action_id(id).is_ok())
    {
        "UNKNOWN".to_owned()
    } else if matches!(
        value["submission_status"].as_str(),
        Some("EXECUTING" | "SUBMITTING")
    ) {
        "SUBMITTING".to_owned()
    } else if value["submission_status"] == "PREPARED" && raw_sched == "NOT_SUBMITTED" {
        // SSH delivery can still be underway before the durable execution claim.
        "SUBMISSION_PREPARED".to_owned()
    } else if let Some(classified) = has_pending_prep
        .then(|| crate::observation::pending_status(value))
        .flatten()
    {
        if classified.state == "PREPARING_IMAGE" {
            if let Some(phase_label) = classified.phase_label {
                let elapsed_suffix = get(rt_progress, "started_at")
                    .as_str()
                    .or_else(|| get(rt_error, "started_at").as_str())
                    .and_then(|s| {
                        time::OffsetDateTime::parse(
                            s,
                            &time::format_description::well_known::Rfc3339,
                        )
                        .ok()
                    })
                    .and_then(|start| {
                        let diff = (time::OffsetDateTime::now_utc() - start).whole_seconds();
                        (diff >= 0).then_some(format_duration_short(Some(diff as u64)))
                    })
                    .filter(|d| d != "-")
                    .map(|d| format!(", {d} elapsed"))
                    .unwrap_or_default();
                prep_detail = Some(format!("{phase_label}{elapsed_suffix}"));
            }
        } else if classified.state == "FAILED" {
            prep_detail = classified.phase_label.map(str::to_owned);
            if let Some(code) = classified.image_error_code {
                image_error_line = match classified.image_error_detail {
                    Some(reason) if !reason.is_empty() => Some(format!(
                        "Image Error: {code} — {}",
                        truncate_cell(&reason, 240)
                    )),
                    _ => Some(format!("Image Error: {code}")),
                };
            }
        } else if let Some(label) = classified.phase_label {
            prep_detail = Some(label.to_owned());
        }
        classified.state.to_owned()
    } else if !raw_sched.is_empty() {
        raw_sched.to_owned()
    } else {
        show(first(&[get(progress, "phase"), get(value, "status")]))
    };

    let backend = {
        let sched_backend = text(get(scheduler, "backend"), "");
        if !sched_backend.is_empty() && sched_backend != "not observed" {
            sched_backend
        } else {
            text(get(object(get(preparation, "frozen")), "executor"), "")
        }
    };
    let job_id = text(get(scheduler, "job_id"), "");
    let mut state_line = format!("State: {state}");
    let mut state_meta = Vec::new();
    if !backend.is_empty() && backend != "not observed" {
        state_meta.push(backend);
    }
    if !job_id.is_empty() && job_id != "not observed" {
        state_meta.push(format!("job {job_id}"));
    }
    if let Some(detail) = prep_detail {
        state_meta.push(detail);
    }
    if !state_meta.is_empty() {
        state_line.push_str(&format!(" ({})", state_meta.join(" · ")));
    }

    let mut lines = vec![heading(value, named), state_line];
    if let Ok(reason) = serde_json::from_value::<ml_exp_core::slurm::delivery::DeliveryFailure>(
        value["delivery_failure"]["reason"].clone(),
    ) {
        lines.push(format!(
            "Last submission delivery failed ({}): {}.",
            reason.code(),
            reason.detail()
        ));
    }
    if matches!(state.as_str(), "UNKNOWN" | "NOT_SUBMITTED")
        && value["timing"]["confirmation_reason"] == "MISSING_SLURM_PREPARATION"
    {
        lines.push("Submission unconfirmed. The Slurm preparation record is missing, so reconciliation is blocked. Ask an operator to verify the original job before resubmitting.".into());
    } else if state == "UNKNOWN" {
        if let Some(id) = value["reconcile_submission"]
            .as_str()
            .filter(|id| ml_exp_core::operations::validate_action_id(id).is_ok())
        {
            lines.push(format!(
                "Submission unconfirmed. Check `ml-exp run reconcile {id}` before resubmitting."
            ));
        } else if matches!(
            progress["diagnostic"].as_str(),
            Some("NO_EXACT_SUBMISSION" | "AMBIGUOUS_SUBMISSIONS")
        ) {
            lines.push(
                "No unique submission for this attempt. Check the scheduler before resubmitting."
                    .into(),
            );
        }
    }
    match state.as_str() {
        "SUBMITTING" => {
            if let Ok(phase)=serde_json::from_value::<ml_exp_core::slurm::delivery::DispatchPhase>(value["dispatch_phase"].clone()) {
                lines.push(format!("{}. This submission is in progress.",phase.label()));
            } else if let Some(id) = value["reconcile_submission"].as_str() {
                lines.push(format!(
                    "Submission unconfirmed. If this does not change within a few minutes, check `ml-exp run reconcile {id}` before resubmitting."
                ));
            } else {
                lines.push("Submission unconfirmed. Recheck this run before resubmitting.".into());
            }
        }
        "SUBMISSION_PREPARED" => lines.push(
            "No confirmed job yet. Delivery may still be in progress. Recheck this run before resubmitting.".into(),
        ),
        "FINALIZING" => lines.push("Slurm completed. Waiting for the training receipt.".into()),
        "UNVERIFIED" => lines.push(
            "Scheduler completed. Training success could not be verified. Check logs before retrying."
                .into(),
        ),
        _ if value["continuation_pending"] == true => lines.push(
            "The server sends the next Attempt of this Run by itself. Do not resubmit it.".into(),
        ),
        _ => {}
    }
    if let Some(shape) = value.get("shape").filter(|v| v.is_object()) {
        if let Some(gpus) = shape.get("gpus").and_then(Value::as_u64) {
            let unit = if gpus == 1 { "GPU" } else { "GPUs" };
            let mut details = Vec::new();
            let requested = shape.get("requested_gpus").and_then(Value::as_u64);
            if shape.get("stepped_down").and_then(Value::as_bool) == Some(true) {
                if let Some(req) = requested {
                    details.push(format!("stepped down from {req} GPUs"));
                } else {
                    details.push("stepped down".into());
                }
            }
            if let Some(min_g) = shape.get("min_gpus").and_then(Value::as_u64) {
                details.push(format!("min {min_g}"));
            }
            if let Some(alloc) = shape.get("allocation").and_then(Value::as_str) {
                details.push(alloc.to_owned());
            }
            if details.is_empty() {
                lines.push(format!("Shape: {gpus} {unit}"));
            } else {
                lines.push(format!("Shape: {gpus} {unit} ({})", details.join(" · ")));
            }
        }
    }
    let is_queued = matches!(
        state.as_str(),
        "BUILDING" | "PREPARING_IMAGE" | "AWAITING_SUBMISSION" | "QUEUED" | "PENDING" | "STARTING"
    );
    let is_running = state == "RUNNING";
    let is_terminal = matches!(
        state.as_str(),
        "SUCCEEDED"
            | "FAILED"
            | "CANCELLED"
            | "PREEMPTED"
            | "TIMEOUT"
            | "UNVERIFIED"
            | "FINALIZING"
    );

    if let Some(timing) = value.get("timing").filter(|v| v.is_object()) {
        if matches!(state.as_str(), "UNKNOWN" | "NOT_SUBMITTED" | "SUBMITTING") {
            if let Some(wait) = timing["confirmation_wait_seconds"].as_u64() {
                lines.push(format!(
                    "Waiting for submission confirmation: {}",
                    format_duration_short(Some(wait))
                ));
            }
        }
        let queued = timing.get("queued_seconds").and_then(Value::as_u64);
        let running = timing.get("running_seconds").and_then(Value::as_u64);
        let remaining = timing.get("remaining_seconds").and_then(Value::as_u64);
        let limit = timing.get("walltime_seconds").and_then(Value::as_u64);
        let mut t_parts = Vec::new();
        if let Some(r) = running {
            let verb = if is_terminal { "ran" } else { "running" };
            if let Some(q) = queued.filter(|&q| q > 0) {
                t_parts.push(format!(
                    "{verb} {} (queued {})",
                    format_duration_short(Some(r)),
                    format_duration_short(Some(q))
                ));
            } else {
                t_parts.push(format!("{verb} {}", format_duration_short(Some(r))));
            }
        } else if let Some(q) = queued {
            t_parts.push(format!("queued {}", format_duration_short(Some(q))));
        }
        if let Some(rem) = remaining {
            t_parts.push(format!("{} left", format_duration_short(Some(rem))));
        } else if !is_terminal {
            if let Some(lim) = limit {
                t_parts.push(format!("limit {}", format_duration_short(Some(lim))));
            }
        }
        if !t_parts.is_empty() {
            lines.push(format!("Timing: {}", t_parts.join(" · ")));
        }
    }
    if prep_status == "ABANDONED"
        && matches!(state.as_str(), "FAILED" | "CANCELLED")
        && get(value, "attempt_id").is_null()
    {
        let reason =
            ml_exp_core::preparation::classify_pending(get(value, "preparation"), None).note;
        lines.push(format!("Preparation: {}", truncate_cell(&reason, 240)));
    }
    if let Some(err_line) = image_error_line {
        lines.push(err_line);
    }

    if is_queued {
        let q_lines = queue_lines(
            first(&[
                object(get(value, "queue")),
                object(get(scheduler, "queue")),
                object(get(progress, "queue")),
            ]),
            get(scheduler, "reason"),
            true,
        )?;
        for ql in q_lines {
            if !ql.contains("NOT_OBSERVED") && !ql.contains("no blocker reported") {
                lines.push(ql);
            }
        }
    }

    if let Some(sf) = startup_failure_line(get(value, "startup_failure")) {
        lines.push(sf);
    }

    if is_running || is_terminal {
        let step = model
            .get("step")
            .unwrap_or_else(|| get(object(get(model, "detail")), "step"));
        let metric = object(get(model, "last_metric"));
        let mut prog_parts = Vec::new();
        if number(step)?.is_some() {
            prog_parts.push(format!("step {}", show(step)));
        }
        if truth(metric) && get(metric, "name").is_string() {
            prog_parts.push(format!(
                "{}={}",
                show(get(metric, "name")),
                fmt_metric_number(get(metric, "value"))
            ));
        }
        if !prog_parts.is_empty() {
            lines.push(format!("Progress: {}", prog_parts.join(" · ")));
        }
        if let Some(eval_obj) = value
            .get("eval_metrics")
            .and_then(Value::as_object)
            .filter(|m| !m.is_empty())
        {
            let rules = value.get("display").and_then(|v| {
                serde_json::from_value::<ml_exp_core::metric_view::Rules>(v.clone()).ok()
            });
            let mut pairs: Vec<(&String, &Value)> = eval_obj
                .iter()
                .filter(|(key, _)| {
                    rules.as_ref().is_none_or(|rules| {
                        let rule = ml_exp_core::metric_view::resolve(rules, key);
                        rule.visible == Some(true) || rule.primary == Some(true)
                    })
                })
                .collect();
            pairs.sort_by(|a, b| a.0.cmp(b.0));
            let formatted: Vec<String> = pairs
                .iter()
                .take(8)
                .map(|(k, v)| format!("{k}={}", fmt_metric_number(v)))
                .collect();
            let extra = if pairs.len() > 8 {
                format!(" (+{} more)", pairs.len() - 8)
            } else {
                String::new()
            };
            if !formatted.is_empty() {
                lines.push(format!("Eval: {}{extra}", formatted.join(" · ")));
            }
        }
    }

    if (is_queued || is_running)
        && get(value, "input_delivery")
            .get("phase")
            .and_then(Value::as_str)
            .is_some_and(|p| p != "READY" && p != "COMPLETE")
    {
        if let Some(il) = input_line(first(&[
            object(get(value, "input_delivery")),
            object(get(progress, "input_delivery")),
        ]))? {
            lines.push(il);
        }
    }

    if is_terminal {
        if state == "FAILED" || state == "PREEMPTED" {
            let mut emitted_reason = false;
            if let Some(launch_err) = format_launch_error(
                get(training, "launch_error"),
                get(training, "launch_command").as_str(),
            ) {
                lines.push(format!("Reason: {launch_err}"));
                emitted_reason = true;
            } else {
                for item in [get(scheduler, "reason"), get(publication, "error")] {
                    let diag = diagnostic(item);
                    if !diag.is_empty() && !diag.contains("NOT_OBSERVED") {
                        lines.push(format!("Reason: {diag}"));
                        emitted_reason = true;
                        break;
                    }
                }
            }
            if !emitted_reason {
                if let Some(sig) = get(training, "termination_signal").as_i64() {
                    lines.push(format!("Reason: terminated by signal {sig}"));
                } else if let Some(code) = get(training, "exit_code").as_i64().filter(|&c| c != 0) {
                    lines.push(format!("Reason: process exited with code {code}"));
                } else if let Some(reason) = slurm_exit_reason(scheduler) {
                    lines.push(format!("Reason: {reason}"));
                } else {
                    // The two exceptions say what was not found, not why the job ended.
                    let diag = diagnostic(get(progress, "diagnostic"));
                    if !matches!(
                        diag.as_str(),
                        "" | "NO_EXACT_SUBMISSION" | "AMBIGUOUS_SUBMISSIONS"
                    ) && !diag.contains("NOT_OBSERVED")
                    {
                        lines.push(format!("Reason: {diag}"));
                    }
                }
            }
        }
        let verified_raw = get(verification, "state");
        let verified = if !verified_raw.is_null() {
            verified_raw
        } else if !get(verification, "status").is_null() {
            get(verification, "status")
        } else {
            get(publication, "verification")
        };
        let available = get(publication, "status") == "AVAILABLE"
            && verified == "SHA256_VERIFIED"
            && get(publication, "download_available") == true;
        if available {
            lines.push(format!(
                "Results: ready (`ml-exp results {}`)",
                show(get(value, "run_id"))
            ));
        } else if let Some(hint) = get(publication, "recovery").as_str() {
            lines.push(hint.to_owned());
        }
    }

    lines.extend(periodic_lines(value));
    lines.extend(metric_health_lines(value));
    Ok(lines.join("\n"))
}

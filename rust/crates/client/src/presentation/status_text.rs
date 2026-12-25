//! Detailed status text and provider diagnostics.
use super::*;

pub fn format_launch_error(launch_error: &Value, command: Option<&str>) -> Option<String> {
    let obj = launch_error.as_object()?;
    let stage = obj
        .get("stage")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let code = obj
        .get("code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let cmd_clean = command.map(clean_log_line).filter(|s| !s.trim().is_empty());
    let detail = match (stage, code, cmd_clean.as_deref()) {
        ("SPAWN", "NOT_FOUND", Some(cmd)) => format!("executable '{cmd}' not found in PATH"),
        ("SPAWN", "NOT_FOUND", None) => "executable not found in PATH".to_owned(),
        ("SPAWN", "PERMISSION_DENIED", Some(cmd)) => {
            format!("executable '{cmd}' lacks execute permission")
        }
        ("SPAWN", "PERMISSION_DENIED", None) => "executable lacks execute permission".to_owned(),
        (_, _, Some(cmd)) => format!("command '{cmd}'"),
        (_, _, None) => String::new(),
    };
    if detail.is_empty() {
        Some(format!("{stage}: {code}"))
    } else {
        Some(format!("{stage}: {code} ({detail})"))
    }
}

/// The batch job's own `code:signal` status, for a worker that left no receipt.
pub(super) fn slurm_exit_reason(scheduler: &Value) -> Option<String> {
    let (code, signal) = get(scheduler, "exit_code").as_str()?.split_once(':')?;
    let state = get(scheduler, "native_state").as_str().unwrap_or("FAILED");
    let end = match (code, signal) {
        ("0", "0") => return (state != "FAILED").then(|| format!("Slurm reported {state}")),
        (code, "0") => format!("exit code {code}"),
        (_, signal) => format!("signal {signal}"),
    };
    Some(format!(
        "Slurm reported {state} with {end}; no exit receipt from the worker has reached the server"
    ))
}

pub(super) fn training_line(training: &Value) -> Result<String> {
    let mut parts = vec![
        show(get(training, "status")),
        format!(
            "process {}",
            text(get(training, "process_state"), "not observed")
        ),
    ];
    if !get(training, "exit_code").is_null() {
        parts.push(format!("exit {}", show(get(training, "exit_code"))));
    }
    if !get(training, "termination_signal").is_null() {
        parts.push(format!(
            "signal {}",
            show(get(training, "termination_signal"))
        ));
    }
    if let Some(err) = format_launch_error(
        get(training, "launch_error"),
        get(training, "launch_command").as_str(),
    ) {
        parts.push(err);
    }
    let observed = observed(training)?;
    if !observed.is_empty() {
        parts.push(format!("process evidence: {observed}"));
    }
    Ok(format!("Training: {}", parts.join("; ")))
}

pub(super) fn result_lines(publication: &Value, verification: &Value) -> Vec<String> {
    let verified = if verification.is_object() {
        get(verification, "status")
    } else {
        verification
    };
    let available = get(publication, "status") == "AVAILABLE"
        && verified == "SHA256_VERIFIED"
        && get(publication, "download_available") == true;
    vec![
        format!(
            "Results: {}; download {}",
            text(get(publication, "status"), "NOT_OBSERVED"),
            if available {
                "available"
            } else {
                "unavailable"
            }
        ),
        format!("Verification: {}", text(verified, "NOT_OBSERVED")),
    ]
}

pub(super) fn input_line(value: &Value) -> Result<Option<String>> {
    if !truth(value) {
        return Ok(None);
    }
    let mut parts = vec![show(get(value, "phase"))];
    if number(get(value, "received_bytes"))?.is_some() {
        parts.push(format!(
            "{} / {}",
            bytes(get(value, "received_bytes"))?,
            bytes(get(value, "expected_bytes"))?
        ));
    }
    if number(get(value, "bytes_per_second"))?.is_some() {
        parts.push(format!("{}/s", bytes(get(value, "bytes_per_second"))?));
    }
    if let Some(age) = age(get(value, "seconds_since_progress"))? {
        parts.push(format!("last progress {age}"));
    }
    let observed = observed(value)?;
    if !observed.is_empty() {
        parts.push(observed);
    }
    for field in [
        "code",
        "error_class",
        "failed_phase",
        "http_status",
        "errno",
        "retries",
        "retry_count",
    ] {
        if !get(value, field).is_null() {
            parts.push(format!("{field}={}", show(get(value, field))));
        }
    }
    Ok(Some(format!("Input evidence: {}", parts.join("; "))))
}

pub(super) fn root(value: &Value) -> Result<()> {
    if value.is_object() {
        Ok(())
    } else {
        Err(PresentationError)
    }
}

/// The Attempt, worth showing only once its Run has more than one. Attempts are
/// numbered from attempt-001 and only a retry adds the next, so a later number
/// means the Run was retried.
pub fn retried_attempt(attempt: &Value) -> Option<&str> {
    attempt.as_str().filter(|attempt| {
        ml_exp_core::first_submission::native::retry::number(attempt).is_ok_and(|n| n > 1)
    })
}

/// `Run: PROJECT/RUN`, then the Attempt when the Run has more than one or `named`
/// says the reader chose it.
pub(super) fn heading(value: &Value, named: bool) -> String {
    let mut line = format!(
        "Run: {}/{}",
        show(get(value, "project")),
        show(get(value, "run_id"))
    );
    let attempt = get(value, "attempt_id");
    if retried_attempt(attempt).is_some() || (named && attempt.is_string()) {
        line.push_str(&format!(" · {}", show(attempt)));
    }
    line
}

/// Render reported scheduler, process/model and publication states separately.
/// Absolute timestamps and already-computed ages come only from `value`.
pub fn status_summary(value: &Value) -> Result<String> {
    status_summary_for(value, false)
}

/// As [`status_summary`]; `named` shows the Attempt the reader chose with --attempt.
pub fn status_summary_for(value: &Value, named: bool) -> Result<String> {
    root(value)?;
    let preparation = object(get(value, "preparation"));
    let scheduler = object(get(value, "scheduler"));
    let training = object(get(value, "training"));
    let publication = object(get(value, "publication"));
    let verification = object(get(value, "verification"));
    let progress = object(get(value, "progress"));
    let model = object(get(value, "model"));
    let worker = first(&[
        object(get(value, "worker_phase")),
        object(get(progress, "worker_phase")),
    ]);
    let mut lines = vec![
        heading(value, named),
        stage_line(
            first(&[
                get(progress, "phase"),
                get(preparation, "phase"),
                get(scheduler, "state"),
            ]),
            worker,
        ),
    ];
    if !get(preparation, "status").is_null() && get(preparation, "status") != "NOT_OBSERVED" {
        lines.push(format!("Preparation: {}", show(get(preparation, "status"))));
        if let Some(reason) = preparation["abandoned_reason"].as_str() {
            lines.push(format!("Reason: {}", truncate_cell(reason, 240)));
        }
    }
    let state = displayed_status(value, "UNKNOWN");
    if value["run_state"].is_string() || state != scheduler["state"].as_str().unwrap_or("UNKNOWN") {
        lines.insert(1, format!("State: {state}"));
    }
    let observed_scheduler = observed(scheduler)?;
    lines.push(format!(
        "Scheduler: {}{}",
        show(get(scheduler, "state")),
        if observed_scheduler.is_empty() {
            String::new()
        } else {
            format!("; {observed_scheduler}")
        }
    ));
    lines.push(format!(
        "Backend: {}; job {}; native {}",
        text(get(scheduler, "backend"), "not observed"),
        text(get(scheduler, "job_id"), "not observed"),
        text(get(scheduler, "native_state"), "not observed")
    ));
    let identity = object(get(value, "identity"));
    if truth(identity) {
        lines.push(format!(
            "Made from: environment {}; code {}",
            text(get(identity, "runtime_id"), "not recorded"),
            text(get(identity, "code_source_id"), "in the image")
        ));
    }
    lines.extend(queue_lines(
        first(&[
            object(get(value, "queue")),
            object(get(scheduler, "queue")),
            object(get(progress, "queue")),
        ]),
        get(scheduler, "reason"),
        member(get(scheduler, "state"), &["QUEUED", "PENDING"])?,
    )?);
    lines.push(training_line(training)?);
    if let Some(code) = training["diagnostic"].as_str() {
        lines.push(format!("Training evidence missing ({code})"));
    }
    if matches!(scheduler["state"].as_str(), Some("FAILED" | "PREEMPTED")) {
        if let Some(reason) = scheduler["reason"].as_str() {
            lines.push(format!("Scheduler reason: {reason}"));
        }
    }
    lines.extend(worker_lines(worker)?);
    lines.extend(startup_failure_line(get(value, "startup_failure")));
    let step = model
        .get("step")
        .unwrap_or_else(|| get(object(get(model, "detail")), "step"));
    let measurement = if number(step)?.is_some() {
        format!("step {}", show(step))
    } else {
        text(get(model, "state"), "NOT_OBSERVED")
    };
    let observed_model = observed(model)?;
    lines.push(format!(
        "Model: {measurement}{}",
        if observed_model.is_empty() {
            String::new()
        } else {
            format!("; {observed_model}")
        }
    ));
    let metric = object(get(model, "last_metric"));
    if truth(metric) {
        lines.push(format!(
            "Last metric: {}={} {}; {}",
            show(get(metric, "name")),
            text(get(metric, "value"), "missing"),
            show(get(metric, "unit")),
            text(get(metric, "status"), "status not recorded")
        ));
        if get(model, "observed_at").is_null() {
            lines.push("Metric time not recorded; freshness is unknown.".into());
        }
    }
    lines.extend(progress_lines(progress)?);
    if let Some(line) = input_line(first(&[
        object(get(value, "input_delivery")),
        object(get(progress, "input_delivery")),
    ]))? {
        lines.push(line);
    }
    lines.extend(result_lines(publication, verification));
    if let Some(hint) = get(publication, "recovery").as_str() {
        lines.push(hint.to_owned());
    }
    for item in [
        get(progress, "diagnostic"),
        get(publication, "diagnostic"),
        get(publication, "error"),
    ] {
        let diagnostic = diagnostic(item);
        if !diagnostic.is_empty() {
            lines.push(format!("Diagnostic: {diagnostic}"));
        }
    }
    lines.extend(next_lines(value));
    lines.extend(periodic_lines(value));
    lines.extend(metric_health_lines(value));
    Ok(lines.join("\n"))
}

/// Provider text is shown as evidence, not as a conclusion about the training code.
pub fn provider_diagnostics(value: &Value) -> String {
    let word = |value: &Value| clean_log_line(value.as_str().unwrap_or("not reported"));
    let mut lines = vec![format!(
        "{} · {}",
        heading(value, false),
        word(&value["backend"])
    )];
    lines.extend(startup_failure_line(&value["startup_failure"]));
    if !value["diagnostic"].is_null() {
        lines.push(format!("Provider not read: {}", word(&value["diagnostic"])));
        return lines.join("\n");
    }
    let provider = &value["provider"];
    lines.push(format!(
        "Provider job: {} · {}{}",
        word(&provider["job_id"]),
        word(&provider["provider_state"]),
        provider["sub_status"]
            .as_str()
            .filter(|sub| !sub.is_empty())
            .map(|sub| format!(" ({})", clean_log_line(sub)))
            .unwrap_or_default()
    ));
    lines.push(format!(
        "Reason: {} {}",
        word(&provider["reason_code"]),
        clean_log_line(provider["reason_message"].as_str().unwrap_or_default())
    ));
    let list = |value: &Value| value.as_array().cloned().unwrap_or_default();
    for pod in list(&provider["pods"]) {
        lines.push(format!(
            "Pod {} ({}): {}",
            word(&pod["pod_id"]),
            word(&pod["type"]),
            word(&pod["status"])
        ));
        if !pod["logs_error"].is_null() {
            let error = clean_log_line(&pod["logs_error"].to_string());
            lines.push(format!("  logs unavailable: {error}"));
        }
        for line in list(&pod["logs"]) {
            let line = clean_log_line(line.as_str().unwrap_or_default());
            lines.push(format!("  {line}"));
        }
    }
    if provider["pods_total"].as_u64().unwrap_or(0) as usize > list(&provider["pods"]).len() {
        lines.push(format!("Pods shown: first of {}", provider["pods_total"]));
    }
    if !provider["events_error"].is_null() {
        let error = clean_log_line(&provider["events_error"].to_string());
        lines.push(format!("Events unavailable: {error}"));
    }
    for event in list(&provider["events"]) {
        let event = clean_log_line(event.as_str().unwrap_or_default());
        lines.push(format!("Event: {event}"));
    }
    lines.join("\n")
}

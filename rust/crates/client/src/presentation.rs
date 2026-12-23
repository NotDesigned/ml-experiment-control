//! Pure human summaries of already-bound evidence. No clock, configuration,
//! provider reads, scientific selection or mutation is hidden in rendering.
use ml_exp_core::metrics::json_text;
use serde_json::{Value, json};
use time::OffsetDateTime;

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("cannot render malformed experiment evidence")]
pub struct PresentationError;
pub type Result<T> = std::result::Result<T, PresentationError>;
fn get<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&Value::Null)
}
fn object(value: &Value) -> &Value {
    if value.is_object() {
        value
    } else {
        &Value::Null
    }
}
fn truth(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) => true,
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
        Value::Number(v) => v.as_f64().is_none_or(|n| n != 0.0),
    }
}
fn first<'a>(values: &[&'a Value]) -> &'a Value {
    values
        .iter()
        .copied()
        .find(|value| truth(value))
        .unwrap_or(&Value::Null)
}
/// Whether a terminal can show this character as itself. Refuses controls, line
/// breaks and wide spaces, private use, and format characters such as the bidi
/// overrides that could make a printed command read differently from what runs.
fn terminal_safe(c: char) -> bool {
    c == ' '
        || !(c.is_control()
            || c.is_whitespace()
            || matches!(c,
                '\u{2028}' | '\u{2029}'
                | '\u{e000}'..='\u{f8ff}' | '\u{f0000}'..='\u{ffffd}' | '\u{100000}'..='\u{10fffd}'
                | '\u{ad}' | '\u{600}'..='\u{605}' | '\u{61c}' | '\u{6dd}' | '\u{70f}'
                | '\u{890}' | '\u{891}' | '\u{8e2}' | '\u{180e}' | '\u{200b}'..='\u{200f}'
                | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{2066}'..='\u{206f}'
                | '\u{feff}' | '\u{fff9}'..='\u{fffb}' | '\u{110bd}' | '\u{110cd}'
                | '\u{13430}'..='\u{1343f}' | '\u{1bca0}'..='\u{1bca3}'
                | '\u{1d173}'..='\u{1d17a}' | '\u{e0001}' | '\u{e0020}'..='\u{e007f}'))
}
fn text(value: &Value, default: &str) -> String {
    if !matches!(value, Value::String(_) | Value::Number(_) | Value::Bool(_)) {
        return default.into();
    }
    let raw = json_text(value)
        .chars()
        .map(|c| if terminal_safe(c) { c } else { ' ' })
        .collect::<String>();
    let clean = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.is_empty() {
        return default.into();
    }
    let mut result = clean.chars().take(400).collect::<String>();
    if clean.chars().count() > 400 {
        result.push('…');
    }
    result
}
fn show(value: &Value) -> String {
    text(value, "UNKNOWN")
}
fn number(value: &Value) -> Result<Option<f64>> {
    let Some(value) = value.as_number() else {
        return Ok(None);
    };
    let finite = value.as_f64().filter(|v| v.is_finite());
    if finite.is_none() && !value.to_string().contains(['.', 'e', 'E']) {
        return Err(PresentationError);
    }
    Ok(finite.filter(|v| *v >= 0.0))
}
fn bytes(value: &Value) -> Result<String> {
    let Some(mut value) = number(value)? else {
        return Ok("unknown".into());
    };
    let units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut index = 0;
    while value >= 1024.0 && index < units.len() - 1 {
        value /= 1024.0;
        index += 1;
    }
    Ok(format!("{value:.1} {}", units[index]))
}
fn divided(digits: &str, divisor: u32) -> (String, u32) {
    let mut result = String::new();
    let mut remainder = 0;
    for byte in digits.bytes() {
        let value = remainder * 10 + u32::from(byte - b'0');
        let next = value / divisor;
        remainder = value % divisor;
        if next != 0 || !result.is_empty() {
            result.push(char::from(b'0' + next as u8));
        }
    }
    if result.is_empty() {
        result.push('0');
    }
    (result, remainder)
}
fn age(value: &Value) -> Result<Option<String>> {
    let Some(number) = number(value)? else {
        return Ok(None);
    };
    let raw = value.as_number().expect("number checked").to_string();
    let seconds = if raw.contains(['.', 'e', 'E']) {
        format!("{:.0}", number.trunc())
            .trim_start_matches('-')
            .to_owned()
    } else {
        raw.trim_start_matches('-').into()
    };
    let (minutes, remainder) = divided(&seconds, 60);
    Ok(Some(if minutes == "0" {
        format!("{remainder}s ago")
    } else {
        let (hours, minute) = divided(&minutes, 60);
        if hours == "0" {
            format!("{minutes}m {remainder}s ago")
        } else {
            format!("{hours}h {minute}m ago")
        }
    }))
}
fn observed(value: &Value) -> Result<String> {
    let mut timestamp = ["observed_at", "as_of", "at"]
        .into_iter()
        .map(|key| get(value, key))
        .find(|v| !v.is_null())
        .cloned()
        .unwrap_or(Value::Null);
    if let Some(number) = number(&timestamp)? {
        // datetime.fromtimestamp rounds to microseconds before timespec=seconds.
        let mut seconds = number.floor();
        if (number.fract() * 1_000_000.0).round_ties_even() >= 1_000_000.0 {
            seconds += 1.0;
        }
        timestamp = if seconds <= 253_402_300_799.0 {
            OffsetDateTime::from_unix_timestamp(seconds as i64)
                .ok()
                .map(|v| {
                    Value::String(format!(
                        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}+00:00",
                        v.year(),
                        u8::from(v.month()),
                        v.day(),
                        v.hour(),
                        v.minute(),
                        v.second()
                    ))
                })
                .unwrap_or(Value::Null)
        } else {
            Value::Null
        };
    }
    let mut parts = Vec::new();
    if !timestamp.is_null() {
        parts.push(format!("observed {}", show(&timestamp)));
    }
    if get(value, "stale") == true {
        parts.push("stale evidence".into());
    }
    Ok(parts.join("; "))
}
fn diagnostic(value: &Value) -> String {
    if value.is_object() {
        ["code", "reason", "message", "error_code"]
            .into_iter()
            .map(|key| get(value, key))
            .filter(|v| truth(v))
            .map(show)
            .collect::<Vec<_>>()
            .join("; ")
    } else {
        text(value, "")
    }
}
fn command(argv: &Value) -> Option<String> {
    let args = argv.as_array()?;
    if args.is_empty() || args.len() > 64 {
        return None;
    }
    let mut result = Vec::new();
    for arg in args {
        let arg = arg.as_str()?;
        if arg.is_empty() || !arg.chars().all(terminal_safe) {
            return None;
        }
        result.push(
            if arg
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_@%+=:,./-".contains(&c))
            {
                arg.into()
            } else {
                format!("'{}'", arg.replace('\'', "'\"'\"'"))
            },
        );
    }
    let joined = result.join(" ");
    (joined.chars().count() <= 2048).then_some(joined)
}
fn next_lines(value: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(actions) = get(value, "next_actions").as_array() {
        for item in actions.iter().take(4).filter(|v| v.is_object()) {
            let mut label = format!("Next: {}", show(get(item, "kind")));
            if get(item, "requires_execution") == true {
                label.push_str(" (explicit execution required)");
            }
            if truth(get(item, "reason")) {
                label.push_str(&format!(" — {}", show(get(item, "reason"))));
            }
            lines.push(label);
            if !get(item, "argv").is_null() {
                lines.push(format!(
                    "  {}",
                    command(get(item, "argv"))
                        .unwrap_or_else(|| "Command unavailable; inspect JSON details.".into())
                ));
            }
        }
    }
    if lines.is_empty() {
        lines.push(format!(
            "Next: {}",
            text(
                get(value, "next_action"),
                "inspect existing evidence; no action specified"
            )
        ));
    }
    lines
}
fn member(value: &Value, names: &[&str]) -> Result<bool> {
    if value.is_array() || value.is_object() {
        return Err(PresentationError);
    }
    Ok(value.as_str().is_some_and(|value| names.contains(&value)))
}
fn queue_lines(queue: &Value, reason: &Value, waiting: bool) -> Result<Vec<String>> {
    let blocker = object(get(queue, "blocker"));
    let reason = first(&[get(queue, "reason"), get(blocker, "Reason"), reason]);
    let mut details = [
        first(&[get(queue, "code"), get(blocker, "Code")]),
        get(queue, "provider_code"),
    ]
    .into_iter()
    .filter(|v| truth(v))
    .map(show)
    .collect::<Vec<_>>();
    if number(get(queue, "position"))?.is_some() {
        if number(get(queue, "pending_total"))?.is_some() {
            details.push(format!(
                "position {}/{}",
                show(get(queue, "position")),
                show(get(queue, "pending_total"))
            ));
        } else {
            details.push(format!("position {}", show(get(queue, "position"))));
        }
    }
    if !truth(reason) && details.is_empty() && !waiting {
        return Ok(Vec::new());
    }
    let observed = observed(queue)?;
    if !observed.is_empty() {
        details.push(observed);
    }
    Ok(vec![format!(
        "{}{}{}",
        if waiting {
            "Waiting: "
        } else {
            "Scheduler reason: "
        },
        text(reason, "reason not observed"),
        if details.is_empty() {
            String::new()
        } else {
            format!(" ({})", details.join("; "))
        }
    )])
}
fn progress_lines(value: &Value) -> Result<Vec<String>> {
    let age = age(get(value, "seconds_since_progress"))?;
    let observed = observed(
        &serde_json::json!({"observed_at":get(value,"last_progress_unix"),"stale":get(value,"stale")}),
    )?;
    let mut parts = Vec::new();
    if let Some(age) = age {
        parts.push(format!("last recorded {age}"));
    }
    if !observed.is_empty() {
        parts.push(observed);
    }
    let mut lines = vec![format!(
        "Progress: {}",
        if parts.is_empty() {
            "recent progress not observed".into()
        } else {
            parts.join("; ")
        }
    )];
    if get(value, "no_progress_warning") == true {
        lines.push("Warning: no recorded progress; this does not establish failure.".into());
    }
    Ok(lines)
}
fn stage_line(phase: &Value, worker: &Value) -> String {
    format!(
        "Stage: {}{}",
        show(phase),
        if truth(get(worker, "phase")) && ml_exp_core::canonical::equal(phase, get(worker, "phase"))
        {
            " (last reported worker phase; not a heartbeat)"
        } else {
            ""
        }
    )
}
fn worker_lines(worker: &Value) -> Result<Vec<String>> {
    if !truth(worker) {
        return Ok(Vec::new());
    }
    let mut parts = vec![
        show(get(worker, "phase")),
        "last reported; not a heartbeat".into(),
    ];
    let observed = observed(worker)?;
    if !observed.is_empty() {
        parts.push(observed);
    }
    if let Some(age) = age(get(worker, "age_seconds"))? {
        parts.push(format!("report {age}"));
    }
    Ok(vec![format!("Worker phase: {}", parts.join("; "))])
}
/// What a cloud worker said when it could not start, kept only until it first reports.
fn startup_failure_line(value: &Value) -> Option<String> {
    let failure = object(value);
    if !truth(get(failure, "message")) {
        return None;
    }
    let mut line = format!("Startup failure: {}", text(get(failure, "message"), ""));
    if truth(get(failure, "received_at")) {
        line.push_str(&format!(
            " (reported {})",
            show(get(failure, "received_at"))
        ));
    }
    Some(line)
}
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
fn slurm_exit_reason(scheduler: &Value) -> Option<String> {
    let (code, signal) = get(scheduler, "exit_code").as_str()?.split_once(':')?;
    let state = get(scheduler, "native_state").as_str().unwrap_or("FAILED");
    let end = match (code, signal) {
        ("0", "0") => return (state != "FAILED").then(|| format!("Slurm reported {state}")),
        (code, "0") => format!("exit code {code}"),
        (_, signal) => format!("signal {signal}"),
    };
    Some(format!(
        "Slurm reported {state} with {end}; the worker sent no exit receipt"
    ))
}

fn training_line(training: &Value) -> Result<String> {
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
fn result_lines(publication: &Value, verification: &Value) -> Vec<String> {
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
fn input_line(value: &Value) -> Result<Option<String>> {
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
fn root(value: &Value) -> Result<()> {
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
fn heading(value: &Value, named: bool) -> String {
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
    let word = |value: &Value| value.as_str().unwrap_or("not reported").to_owned();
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
            .map(|sub| format!(" ({sub})"))
            .unwrap_or_default()
    ));
    lines.push(format!(
        "Reason: {} {}",
        word(&provider["reason_code"]),
        provider["reason_message"].as_str().unwrap_or_default()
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
            lines.push(format!("  logs unavailable: {}", pod["logs_error"]));
        }
        for line in list(&pod["logs"]) {
            lines.push(format!("  {}", line.as_str().unwrap_or_default()));
        }
    }
    if provider["pods_total"].as_u64().unwrap_or(0) as usize > list(&provider["pods"]).len() {
        lines.push(format!("Pods shown: first of {}", provider["pods_total"]));
    }
    if !provider["events_error"].is_null() {
        lines.push(format!("Events unavailable: {}", provider["events_error"]));
    }
    for event in list(&provider["events"]) {
        lines.push(format!("Event: {}", event.as_str().unwrap_or_default()));
    }
    lines.join("\n")
}

/// `ml-exp run checkpoints`: the Run first, then each checkpoint with the id that
/// `--checkpoint` takes. `named` shows the Attempt the reader chose.
pub fn checkpoints(value: &Value, named: bool) -> String {
    let mut lines = vec![heading(value, named)];
    let row = |document: &Value, archived: bool| {
        let files = get(document, "files").as_array().map_or(0, Vec::len);
        format!(
            "{} · step {} · {files} file{} · registered {}{}",
            show(get(document, "checkpoint_id")),
            show(get(document, "step")),
            if files == 1 { "" } else { "s" },
            text(get(document, "registered_at"), "at an unrecorded time"),
            if archived {
                " · object-store copy verified"
            } else {
                ""
            }
        )
    };
    if let Some(sync) = value.get("checkpoint_sync") {
        lines.push(format!(
            "Checkpoint sync · {} · {} · failures {}",
            show(&sync["status"]),
            show(&sync["phase"]),
            show(&sync["failures"])
        ));
    }
    let purge = &value["state_purge"];
    if let Some(keep) = purge["keep_latest"].as_u64() {
        let mut line = format!(
            "Slurm state · {} · keep latest {keep} · {} pruned · {} bytes reclaimed by pruning",
            show(&purge["status"]),
            purge["pruned"].as_array().map_or(0, Vec::len),
            show(&purge["removed_bytes"])
        );
        if let Some(at) = purge["purge_at"]
            .as_str()
            .filter(|_| purge["status"] == "SCHEDULED")
        {
            line.push_str(&format!(" · due {at}"));
        }
        lines.push(line);
    }
    match get(value, "checkpoints").as_array() {
        // One exact checkpoint is its own document.
        None => lines.push(format!("Checkpoint: {}", row(value, false))),
        Some(rows) if rows.is_empty() => lines.push("Checkpoints: none registered".into()),
        Some(rows) => {
            lines.push(format!("Checkpoints: {}", rows.len()));
            let archives = object(get(value, "archives"));
            for document in rows {
                let id = get(document, "checkpoint_id").as_str().unwrap_or_default();
                let local_removed = purge["status"] == "PURGED"
                    || purge["pruned"]
                        .as_array()
                        .is_some_and(|ids| ids.iter().any(|v| v == id));
                lines.push(format!(
                    "  {}{}",
                    row(document, truth(get(archives, id))),
                    if local_removed {
                        " · local copy removed"
                    } else {
                        ""
                    }
                ));
            }
            lines.push(if purge.get("keep_latest").is_some() {
                "Use --resume-from on a new Run to restore a verified OSS checkpoint.".into()
            } else {
                "Resume from one: ml-exp retry --checkpoint ID (the Run continues as a new Attempt)"
                    .into()
            });
        }
    }
    lines.join("\n")
}
/// `ml-exp run tracking`: the Run's W&B destination and how much of it is confirmed.
/// One line per W&B Run, named by its Attempt only when the Run has more than one.
pub fn tracking(value: &Value) -> String {
    let mut lines = vec![heading(value, false)];
    if let Some(view) = value.get("workspace") {
        lines.push(format!(
            "Workspace {}  {}",
            show(&view["state"]),
            view["url"].as_str().unwrap_or("")
        ));
    }
    let route = object(get(value, "wandb"));
    lines.push(if get(route, "enabled") == true {
        format!(
            "W&B: {}/{}",
            show(get(route, "entity")),
            show(get(route, "project"))
        )
    } else {
        "W&B: disabled for this Run".into()
    });
    let scopes = get(value, "scopes").as_array().cloned().unwrap_or_default();
    let several = scopes.len() > 1;
    for scope in &scopes {
        let mut line = String::new();
        if several {
            line.push_str(&format!("{}: ", text(get(scope, "attempt"), "Attempt")));
        }
        line.push_str(&format!(
            "{} · {} of {} records confirmed · {}",
            text(
                get(scope, "url"),
                &text(get(scope, "wandb_id"), "no W&B Run")
            ),
            text(get(scope, "confirmed"), "0"),
            text(get(scope, "total"), "0"),
            show(get(scope, "status"))
        ));
        if let Some(error) = get(scope, "error").as_str().filter(|e| !e.is_empty()) {
            line.push_str(&format!(" · {}", text(&json!(error), "")));
        }
        lines.push(line);
    }
    if scopes.is_empty() {
        lines.push("Records: none published yet".into());
    }
    lines.join("\n")
}
/// `ml-exp results`: the Run, where its verified results are and what the server kept.
pub fn results(project: &str, run: &str, value: &Value) -> String {
    let mut lines = vec![heading(&json!({"project":project,"run_id":run}), false)];
    if !get(value, "extracted_dir").is_null() {
        let count = get(value, "files_extracted").as_u64().unwrap_or(0);
        if let Some(globs) = get(value, "glob_patterns")
            .as_array()
            .filter(|a| !a.is_empty())
        {
            let total = get(value, "total_archive_files").as_u64().unwrap_or(count);
            let pats: Vec<&str> = globs.iter().filter_map(Value::as_str).collect();
            lines.push(format!(
                "Results: unpacked {count} of {total} verified file(s) matching [{}] into {}",
                pats.join(", "),
                show(get(value, "extracted_dir"))
            ));
            if let Some(matched) = get(value, "matched_files")
                .as_array()
                .filter(|a| !a.is_empty() && a.len() <= 8)
            {
                let names: Vec<&str> = matched.iter().filter_map(Value::as_str).collect();
                lines.push(format!("Matched: {}", names.join(", ")));
            }
        } else {
            lines.push(format!(
                "Results: unpacked {count} verified file(s) into {}",
                show(get(value, "extracted_dir"))
            ));
        }
    } else if get(value, "local_archive").is_null() {
        // `--collect` starts publication; the download comes after.
        if let Some(summary) = value.get("collector") {
            lines.push(crate::artifacts::collector_message(summary));
        }
        lines.push(format!(
            "Results: {}; `ml-exp results` downloads them once published",
            text(get(value, "status"), "collection requested")
        ));
        return lines.join("\n");
    } else {
        lines.push(format!(
            "Results: {}; every file verified{}",
            show(get(value, "local_archive")),
            if get(value, "reused_existing_archive") == true {
                " (the archive already here)"
            } else {
                ""
            }
        ));
    }
    if let Some(skipped) = get(value, "skipped").as_array().filter(|s| !s.is_empty()) {
        lines.push(format!(
            "Not published: {} file(s), see --json",
            skipped.len()
        ));
    }
    lines.push(
        if get(value, "release_requested") == true {
            "Server copy: released"
        } else {
            "Server copy: kept"
        }
        .into(),
    );
    if get(value, "keep_state") == true {
        lines.push("Backend state/: kept (auto-purge paused)".into());
    }
    lines.join("\n")
}

fn clean_log_line(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c == '\t' || terminal_safe(c) {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
}

/// Filter log streams in-place by substring and retain at most `max_lines` per stream.
pub fn filter_logs(value: &mut Value, grep: &str, max_lines: usize) {
    let trim_rows = |rows: &mut Vec<Value>| -> usize {
        let mut matched: Vec<Value> = rows
            .drain(..)
            .filter(|v| v.as_str().is_some_and(|line| line.contains(grep)))
            .collect();
        if matched.len() > max_lines {
            matched.drain(..matched.len() - max_lines);
        }
        let count = matched.len();
        *rows = matched;
        count
    };
    if let Some(streams) = value.get_mut("streams").and_then(Value::as_object_mut) {
        for stream in streams.values_mut() {
            if let Some(rows) = stream.get_mut("lines").and_then(Value::as_array_mut) {
                let count = trim_rows(rows);
                if let Some(obj) = stream.as_object_mut() {
                    obj.insert("matched_lines".into(), json!(count));
                }
            }
        }
    }
    for flat in ["stdout", "stderr"] {
        if let Some(rows) = value.get_mut(flat).and_then(Value::as_array_mut) {
            trim_rows(rows);
        }
    }
}

/// Render bounded Attempt log streams as plain text for terminal inspection.
pub fn logs(value: &Value, stream: &str) -> String {
    logs_with_options(value, stream, false)
}

fn normalize_warning_key(line: &str) -> String {
    let s = line.trim();
    // Strip leading multi-rank prefixes like `[rank0]:`, `[rank 3]`, `rank0:`
    let s = if let Some(rest) = s.strip_prefix("[rank") {
        rest.find(']')
            .map(|i| rest[i + 1..].trim_start_matches([':', ' ']))
            .unwrap_or(s)
    } else if let Some(rest) = s.strip_prefix("rank") {
        let digits_end = rest
            .find(|c: char| !c.is_ascii_digit() && c != ' ')
            .unwrap_or(0);
        if digits_end > 0 && rest[digits_end..].starts_with(':') {
            rest[digits_end + 1..].trim_start()
        } else {
            s
        }
    } else {
        s
    };
    s.to_owned()
}

/// Collapse repeated identical lines (including identical PyTorch/Triton warnings
/// duplicated across multi-GPU torchrun ranks) into `[xN] <line>`.
pub fn fold_repeated_stderr(lines: &[String]) -> Vec<String> {
    let mut order: Vec<String> = Vec::new();
    let mut counts: std::collections::HashMap<String, (usize, String)> =
        std::collections::HashMap::new();
    for line in lines {
        let key = normalize_warning_key(line);
        if key.is_empty() {
            continue;
        }
        if let Some((cnt, _)) = counts.get_mut(&key) {
            *cnt += 1;
        } else {
            order.push(key.clone());
            counts.insert(key, (1, line.clone()));
        }
    }
    order
        .into_iter()
        .filter_map(|key| {
            let (cnt, sample) = counts.remove(&key)?;
            if cnt > 1 {
                Some(format!("[x{cnt}] {key}"))
            } else {
                Some(sample)
            }
        })
        .collect()
}

/// Render Attempt logs with optional stderr duplicate folding (enabled by default in CLI).
pub fn logs_with_options(value: &Value, stream: &str, fold_stderr: bool) -> String {
    let streams = if value["streams"].is_object() {
        &value["streams"]
    } else if value["data"]["streams"].is_object() {
        &value["data"]["streams"]
    } else {
        &Value::Null
    };
    let extract = |name: &str| -> Vec<String> {
        streams[name]["lines"]
            .as_array()
            .or_else(|| value[name].as_array())
            .map(|rows| {
                rows.iter()
                    .filter_map(Value::as_str)
                    .map(clean_log_line)
                    .collect()
            })
            .unwrap_or_default()
    };
    let render_err = || -> Vec<String> {
        let raw = extract("stderr");
        if fold_stderr {
            fold_repeated_stderr(&raw)
        } else {
            raw
        }
    };
    match stream {
        "stdout" => extract("stdout").join("\n"),
        "stderr" => render_err().join("\n"),
        _ => {
            let out = extract("stdout");
            let err = render_err();
            match (out.is_empty(), err.is_empty()) {
                (false, true) => out.join("\n"),
                (true, false) => format!("--- stderr ---\n{}", err.join("\n")),
                (false, false) => format!("{}\n--- stderr ---\n{}", out.join("\n"), err.join("\n")),
                (true, true) => String::new(),
            }
        }
    }
}

/// Diagnostic line shown by `ml-exp logs` when human text output would otherwise be blank.
pub fn empty_logs_hint(value: &Value, stream: &str, grep: Option<&str>) -> String {
    if value["availability"] == "NO_ATTEMPT"
        && matches!(value["state"].as_str(), Some("FAILED" | "CANCELLED"))
    {
        return format!(
            "{} before submission: {}. No training logs available.",
            show(&value["state"]),
            truncate_cell(value["reason"].as_str().unwrap_or("preparation ended"), 240)
        );
    }
    if value["availability"] == "NO_ATTEMPT" && value["state"] == "NOT_SUBMITTED" {
        return "NOT_SUBMITTED: no training Attempt yet; training logs are unavailable.".into();
    }
    if value["availability"] == "NO_ATTEMPT" && value["state"] == "AWAITING_SUBMISSION" {
        return "AWAITING_SUBMISSION: runtime ready, no scheduler submission or training logs yet."
            .into();
    }
    if value["availability"] == "NO_ATTEMPT" && value["state"] == "PREPARING_IMAGE" {
        return "PREPARING_IMAGE: no training Attempt yet; training logs are unavailable.".into();
    }
    if let Some(pat) = grep {
        return format!("(no log lines matched --grep {pat:?})");
    }
    let streams = if value["streams"].is_object() {
        &value["streams"]
    } else {
        &value["data"]["streams"]
    };
    let out_avail = streams["stdout"]["available_lines"].as_u64().unwrap_or(0);
    let err_avail = streams["stderr"]["available_lines"].as_u64().unwrap_or(0);
    let mode = streams["stdout"]["mode"]
        .as_str()
        .or_else(|| streams["stderr"]["mode"].as_str())
        .unwrap_or("unknown");
    if stream == "stdout" && err_avail > 0 {
        return format!(
            "(no stdout lines yet; stderr has {err_avail} line(s) — omit --no-stderr or pass --stream stderr)"
        );
    }
    if stream == "stderr" && out_avail > 0 {
        return format!(
            "(no stderr lines yet; stdout has {out_avail} line(s) — pass --stream stdout)"
        );
    }
    let launch_err = if value["launch_error"].is_object() {
        &value["launch_error"]
    } else {
        &value["data"]["launch_error"]
    };
    let launch_cmd = value["launch_command"]
        .as_str()
        .or_else(|| value["data"]["launch_command"].as_str());
    if let Some(msg) = format_launch_error(launch_err, launch_cmd) {
        return format!("(no stdout/stderr captured — process failed before starting — {msg})");
    }
    format!("(no log output yet; mode={mode}, stdout={out_avail} lines, stderr={err_avail} lines)")
}

/// Fixed ~12-line (<200 tokens) digest of a Run's logs and structured metrics.
pub fn logs_summary(run_id: &str, logs_val: &Value, metrics_val: Option<&Value>) -> String {
    logs_summary_structured(run_id, None, logs_val, metrics_val, &[])["summary"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

/// Structured + human digest of a Run's logs & metrics, pulling `Startup:` from
/// `head_logs_val` (so long runs never lose early config lines), prioritizing
/// north-star milestones (`preferred_metrics`, `val/loss`, `val/bpb`, `*_mean`),
/// and excluding cumulative token counters from `Recent(avg 3)`.
pub fn logs_summary_structured(
    run_id: &str,
    head_logs_val: Option<&Value>,
    logs_val: &Value,
    metrics_val: Option<&Value>,
    preferred_metrics: &[String],
) -> Value {
    if logs_val["availability"] == "NO_ATTEMPT" {
        let mut summary = logs_val.clone();
        summary["summary"] = Value::String(empty_logs_hint(logs_val, "both", None));
        return summary;
    }
    let extract_stream = |doc: &Value, name: &str| -> Vec<String> {
        doc["streams"][name]["lines"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(clean_log_line)
                    .filter(|l| !l.trim().is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };
    let stdout = extract_stream(logs_val, "stdout");
    let head_stdout = head_logs_val
        .map(|h| extract_stream(h, "stdout"))
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| stdout.clone());
    let stderr = extract_stream(logs_val, "stderr");

    fn compact_cluster_paths(raw: &str) -> String {
        let mut s = raw.trim().to_owned();
        for (marker, replacement) in [
            ("/code/", "<code/>"),
            ("/state/", "<state/>"),
            ("/outputs/", "<outputs/>"),
        ] {
            while let Some(pos) = s.find(marker) {
                let prefix = &s[..pos];
                let start = prefix
                    .rfind(|c: char| c.is_whitespace() || c == '=' || c == '\'' || c == '"')
                    .map(|idx| idx + 1)
                    .unwrap_or(0);
                if prefix[start..].starts_with("/mnt/")
                    || prefix[start..].starts_with("/datapool/")
                    || prefix[start..].contains("/ml-expd/")
                {
                    let mut next = String::with_capacity(s.len());
                    next.push_str(&s[..start]);
                    next.push_str(replacement);
                    next.push_str(&s[pos + marker.len()..]);
                    s = next;
                } else {
                    break;
                }
            }
        }
        s
    }

    fn is_counter_metric(low: &str) -> bool {
        low.ends_with("/tokens")
            || low.ends_with("_tokens")
            || low == "tokens"
            || low.ends_with("/count")
            || low.ends_with("_count")
            || low.ends_with("/samples")
            || low.ends_with("_samples")
            || low.ends_with("/bytes")
            || low.ends_with("_bytes")
            || low == "step"
            || low == "global_step"
    }

    let mut out_lines = vec![format!("Log Summary: {run_id}")];

    // 1. Config / startup lines from HEAD of stdout (never slid off by long runs)
    let is_config_line = |l: &str| {
        let low = l.to_ascii_lowercase();
        low.contains("param")
            || low.contains("world")
            || low.contains("config")
            || low.contains("lr=")
            || low.contains("warmup")
            || low.contains("accum")
            || low.contains("steps=")
            || low.contains("batch")
            || low.contains("model")
    };
    let mut cfg_lines: Vec<&str> = head_stdout
        .iter()
        .map(String::as_str)
        .filter(|l| is_config_line(l) && !l.starts_with("[pai] launching training"))
        .take(3)
        .collect();
    if cfg_lines.len() < 2 {
        for l in head_stdout.iter().map(String::as_str) {
            if cfg_lines.len() >= 3 {
                break;
            }
            if is_config_line(l) && !cfg_lines.contains(&l) {
                cfg_lines.push(l);
            }
        }
    }
    if cfg_lines.is_empty() {
        cfg_lines = head_stdout.iter().map(String::as_str).take(2).collect();
    }
    let startup_out: Vec<String> = cfg_lines
        .iter()
        .map(|l| truncate_cell(&compact_cluster_paths(l), 220))
        .collect();
    if !startup_out.is_empty() {
        out_lines.push("Startup:".into());
        for l in &startup_out {
            out_lines.push(format!("  {l}"));
        }
    }

    // 2. Structured metrics: priority-sorted val/eval milestones + step-sorted instantaneous perf
    let mut milestones_out: Vec<String> = Vec::new();
    let mut recent_avg_map = serde_json::Map::new();
    let mut emitted_milestones = false;
    let mut emitted_perf = false;
    if let Some(records) = metrics_val.and_then(|v| v["records"].as_array()) {
        let mut latest_by_name: std::collections::BTreeMap<String, (i64, String)> =
            std::collections::BTreeMap::new();
        let mut recent_perf: std::collections::BTreeMap<String, Vec<(i64, f64)>> =
            std::collections::BTreeMap::new();
        for (seq, rec) in records.iter().enumerate() {
            let Some(name) = rec.get("name").and_then(Value::as_str) else {
                continue;
            };
            let step = rec
                .get("step")
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                .unwrap_or(seq as i64);
            let val_str = fmt_metric_number(rec.get("value").unwrap_or(&Value::Null));
            let replace = latest_by_name
                .get(name)
                .is_none_or(|(prev_step, _)| step >= *prev_step);
            if replace {
                latest_by_name.insert(name.to_owned(), (step, val_str));
            }
            let low = name.to_ascii_lowercase();
            if !is_counter_metric(&low)
                && (low.contains("tok_s")
                    || low.contains("tok/s")
                    || low.contains("tokens_per_sec")
                    || low == "tps"
                    || low.contains("step_time")
                    || low.contains("peak_mem")
                    || low.contains("loss")
                    || low.contains("grad"))
                && !low.starts_with("val/")
                && !low.starts_with("eval/")
            {
                if let Some(f) = rec.get("value").and_then(Value::as_f64) {
                    recent_perf
                        .entry(name.to_owned())
                        .or_default()
                        .push((step, f));
                }
            }
        }
        let mut candidates: Vec<(u8, &String, &(i64, String))> = latest_by_name
            .iter()
            .filter(|(k, _)| {
                let low = k.to_ascii_lowercase();
                !is_counter_metric(&low)
                    && (preferred_metrics.iter().any(|p| p == *k)
                        || low.starts_with("val/")
                        || low.starts_with("eval/"))
            })
            .map(|(k, v)| {
                let low = k.to_ascii_lowercase();
                let rank = if preferred_metrics.iter().any(|p| p == k) {
                    0
                } else if matches!(
                    low.as_str(),
                    "eval/val_loss"
                        | "val/loss"
                        | "eval/loss"
                        | "eval/val_bpb"
                        | "val/bpb"
                        | "eval/bpb"
                        | "eval/val_ppl"
                        | "val/ppl"
                        | "eval/ppl"
                ) {
                    1
                } else if low.ends_with("_acc_mean")
                    || low.ends_with("_acc_avg")
                    || matches!(low.as_str(), "eval/acc" | "eval/f1" | "val/acc" | "val/f1")
                {
                    2
                } else if low.ends_with("_mean") || low.ends_with("_avg") {
                    3
                } else if low.starts_with("val/") {
                    4
                } else {
                    5
                };
                (rank, k, v)
            })
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        let val_items: Vec<String> = candidates
            .into_iter()
            .take(8)
            .map(|(_, k, (s, v))| format!("{k}={v} (@s={s})"))
            .collect();
        if !val_items.is_empty() {
            out_lines.push(format!("Milestones: {}", val_items.join(" · ")));
            milestones_out = val_items;
            emitted_milestones = true;
        }
        let mut perf_items: Vec<String> = Vec::new();
        for (k, mut pts) in recent_perf {
            if perf_items.len() >= 5 {
                break;
            }
            pts.sort_by_key(|(s, _)| *s);
            let tail = &pts[pts.len().saturating_sub(3)..];
            let avg = tail.iter().map(|(_, v)| *v).sum::<f64>() / tail.len().max(1) as f64;
            perf_items.push(format!("{k}={avg:.4}"));
            recent_avg_map.insert(k, json!((avg * 10000.0).round() / 10000.0));
        }
        if !perf_items.is_empty() {
            out_lines.push(format!("Recent(avg 3): {}", perf_items.join(" · ")));
            emitted_perf = true;
        }
    }

    // Fallback: parse space/pipe-separated `key=val` milestones & perf directly from stdout
    if !emitted_milestones || !emitted_perf {
        let mut parsed_milestones: Vec<String> = Vec::new();
        let mut parsed_perf: std::collections::BTreeMap<String, Vec<f64>> =
            std::collections::BTreeMap::new();
        for line in &stdout {
            let mut step_tok: Option<String> = None;
            let mut line_vals: Vec<String> = Vec::new();
            let tokens: Vec<&str> = line
                .split(|c: char| c.is_whitespace() || c == '|' || c == ',' || c == ';')
                .filter(|t| !t.is_empty())
                .collect();
            for (idx, tok) in tokens.iter().enumerate() {
                if let Some((k, v)) = tok.split_once('=') {
                    let key =
                        k.trim_matches(|c: char| c == '[' || c == ']' || c == '(' || c == ')');
                    let val = v.trim_matches(|c: char| c == ',' || c == ')' || c == ']');
                    if val.is_empty() {
                        continue;
                    }
                    let low_k = key.to_ascii_lowercase();
                    if matches!(low_k.as_str(), "step" | "global_step" | "iter") {
                        step_tok = Some(val.to_owned());
                    } else if !is_counter_metric(&low_k)
                        && (low_k.starts_with("val/")
                            || low_k.starts_with("eval/")
                            || low_k.starts_with("val_")
                            || low_k.starts_with("eval_")
                            || low_k == "ppl")
                    {
                        line_vals.push(format!("{key}={val}"));
                    } else if !emitted_perf
                        && !is_counter_metric(&low_k)
                        && (low_k.contains("tok/s")
                            || low_k.contains("tok_s")
                            || low_k.contains("tokens_per_sec")
                            || low_k == "tps"
                            || low_k.contains("step_time")
                            || low_k.contains("peak_mem")
                            || low_k.contains("grad_norm")
                            || low_k == "train/loss"
                            || low_k == "loss")
                    {
                        let numeric =
                            val.trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '/');
                        if let Ok(f) = numeric.parse::<f64>() {
                            parsed_perf.entry(key.to_owned()).or_default().push(f);
                        }
                    }
                } else if tok.eq_ignore_ascii_case("step") {
                    if let Some(next_tok) = tokens.get(idx + 1) {
                        if next_tok.chars().all(|c| c.is_ascii_digit()) {
                            step_tok = Some((*next_tok).to_owned());
                        }
                    }
                }
            }
            if !emitted_milestones && !line_vals.is_empty() {
                let label = match step_tok {
                    Some(s) => format!("s={s}: {}", line_vals.join(" ")),
                    None => line_vals.join(" "),
                };
                parsed_milestones.push(label);
            }
        }
        if !emitted_milestones && !parsed_milestones.is_empty() {
            let start = parsed_milestones.len().saturating_sub(4);
            out_lines.push("Milestones:".into());
            for m in &parsed_milestones[start..] {
                let c = truncate_cell(m, 200);
                out_lines.push(format!("  {c}"));
                milestones_out.push(c);
            }
        }
        if !emitted_perf && !parsed_perf.is_empty() {
            let mut perf_items: Vec<String> = Vec::new();
            for (k, vals) in parsed_perf.into_iter().take(5) {
                let tail: &[f64] = &vals[vals.len().saturating_sub(3)..];
                let avg = tail.iter().sum::<f64>() / tail.len().max(1) as f64;
                perf_items.push(format!("{k}={avg:.4}"));
                recent_avg_map.insert(k, json!((avg * 10000.0).round() / 10000.0));
            }
            out_lines.push(format!("Recent(avg 3): {}", perf_items.join(" · ")));
        }
    }

    // 3. Last 2 stdout lines
    let latest_stdout_out: Vec<String> = stdout[stdout.len().saturating_sub(2)..]
        .iter()
        .map(|l| truncate_cell(&compact_cluster_paths(l), 200))
        .collect();
    if !latest_stdout_out.is_empty() {
        out_lines.push("Latest stdout:".into());
        for l in &latest_stdout_out {
            out_lines.push(format!("  {l}"));
        }
    }

    // 4. Anomalies / collapsed stderr count
    let folded_err = fold_repeated_stderr(&stderr);
    let mut anomalies_out: Vec<String> = Vec::new();
    if let Some(msg) = format_launch_error(
        &logs_val["launch_error"],
        logs_val["launch_command"].as_str(),
    ) {
        anomalies_out.push(truncate_cell(&msg, 160));
    }
    anomalies_out.extend(
        stdout
            .iter()
            .chain(folded_err.iter())
            .map(String::as_str)
            .filter(|l| {
                let low = l.to_ascii_lowercase();
                low.contains("traceback")
                    || low.contains("out of memory")
                    || low.contains("cuda error")
                    || low.contains("nan")
                    || low.contains("runtimeerror")
            })
            .take(3)
            .map(|a| truncate_cell(a.trim(), 160)),
    );
    if !anomalies_out.is_empty() {
        out_lines.push("Alerts:".into());
        for a in &anomalies_out {
            out_lines.push(format!("  {a}"));
        }
    } else if !stderr.is_empty() {
        out_lines.push(format!(
            "Stderr: {} raw line(s) collapsed to {} unique warning(s)",
            stderr.len(),
            folded_err.len()
        ));
    }

    let summary_text = out_lines.join("\n");
    json!({
        "run_id": run_id,
        "startup": startup_out,
        "milestones": milestones_out,
        "recent_avg": Value::Object(recent_avg_map),
        "latest_stdout": latest_stdout_out,
        "alerts": anomalies_out,
        "stderr_raw_lines": stderr.len(),
        "stderr_unique_warnings": folded_err.len(),
        "summary": summary_text,
    })
}

fn format_duration_short(seconds: Option<u64>) -> String {
    let Some(sec) = seconds else {
        return "-".into();
    };
    if sec < 60 {
        format!("{sec}s")
    } else if sec < 3600 {
        format!("{}m{:02}s", sec / 60, sec % 60)
    } else {
        format!("{}h{:02}m", sec / 3600, (sec % 3600) / 60)
    }
}

fn sanitize_terminal_text(s: &str) -> String {
    s.chars()
        .map(|c| if terminal_safe(c) { c } else { ' ' })
        .collect()
}

fn truncate_cell(s: &str, max_chars: usize) -> String {
    let clean = sanitize_terminal_text(s);
    if max_chars == 0 {
        return clean;
    }
    let count = clean.chars().count();
    if count <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn snap_head_end(chars: &[char], target: usize, min_len: usize) -> usize {
    if target >= chars.len() || target <= min_len {
        return target.min(chars.len());
    }
    // Prefer ending cleanly right before a `-` or `_` delimiter within 5 chars.
    let floor = target.saturating_sub(5).max(min_len);
    for idx in (floor..=target).rev() {
        if matches!(chars[idx], '-' | '_') {
            return idx;
        }
    }
    target
}

fn snap_tail_start(chars: &[char], target_start: usize, max_len: usize) -> usize {
    let n = chars.len();
    if target_start == 0 || target_start >= n {
        return target_start.min(n);
    }
    let min_start = n.saturating_sub(max_len);
    let max_start = (target_start + 4).min(n.saturating_sub(3));
    for idx in (min_start..=target_start).rev() {
        if idx > 0 && matches!(chars[idx - 1], '-' | '_') {
            return idx;
        }
    }
    for idx in target_start..=max_start {
        if idx > 0 && matches!(chars[idx - 1], '-' | '_') {
            return idx;
        }
    }
    target_start
}

fn middle_elide_chars(chars: &[char], max_chars: usize) -> String {
    if max_chars == 0 || chars.len() <= max_chars {
        return chars.iter().collect();
    }
    if max_chars <= 6 {
        let mut s: String = chars.iter().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        return s;
    }
    let avail = max_chars - 1;
    let raw_tail = (avail * 45 / 100).max(4);
    let raw_head = avail - raw_tail;
    let head_end = snap_head_end(chars, raw_head, 4.min(raw_head));
    let tail_budget = avail.saturating_sub(head_end);
    let raw_tail_start = chars.len().saturating_sub(tail_budget);
    let tail_start = snap_tail_start(chars, raw_tail_start, tail_budget).max(head_end);
    let mut out = String::with_capacity(max_chars + 4);
    out.extend(&chars[..head_end]);
    out.push('…');
    out.extend(&chars[tail_start..]);
    out
}

/// Disambiguating smart truncation for batches of Run IDs in `ml-exp list`,
/// `ml-exp ps`, and multi-run `ml-exp status`.
///
/// Preserves:
/// 1. Campaign/family prefix (`recon-v2…`),
/// 2. Diverging middle variant token where sibling Run IDs split (`…dec-sharew…` vs `…dec-sharp…`),
/// 3. Trailing model-size/seed suffix (`…125m-2p5b-s0` vs `…s2`).
///
/// Guarantees two distinct Run IDs in the same table never collapse to the same label.
pub fn smart_truncate_ids(ids: &[String], max_chars: usize) -> Vec<String> {
    let cleaned: Vec<Vec<char>> = ids
        .iter()
        .map(|s| sanitize_terminal_text(s).chars().collect())
        .collect();
    if max_chars == 0 {
        return cleaned.iter().map(|c| c.iter().collect()).collect();
    }
    if max_chars < 12 {
        return cleaned
            .iter()
            .map(|c| middle_elide_chars(c, max_chars))
            .collect();
    }

    let mut out: Vec<String> = Vec::with_capacity(cleaned.len());
    for (i, chars) in cleaned.iter().enumerate() {
        if chars.len() <= max_chars {
            out.push(chars.iter().collect());
            continue;
        }
        // Find longest common prefix with any distinct sibling ID in the table.
        let mut best_lcp = 0usize;
        for (j, other) in cleaned.iter().enumerate() {
            if i == j || other == chars {
                continue;
            }
            let lcp = chars
                .iter()
                .zip(other.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp > best_lcp {
                best_lcp = lcp;
            }
        }
        if best_lcp < 10 {
            out.push(middle_elide_chars(chars, max_chars));
            continue;
        }
        // Snap back to the start of the diverging `-`/`_`-delimited token (and include
        // one short preceding context token like `dec-` when room allows).
        let mut tok_start = best_lcp;
        while tok_start > 0 && !matches!(chars[tok_start - 1], '-' | '_') {
            tok_start -= 1;
        }
        let mut ctx_start = tok_start;
        if tok_start >= 2 {
            let mut prev = tok_start - 1;
            while prev > 0 && !matches!(chars[prev - 1], '-' | '_') {
                prev -= 1;
            }
            if tok_start - prev <= 6 {
                ctx_start = prev;
            }
        }
        let rem_with_ctx = chars.len() - ctx_start;
        let rem_tok = chars.len() - tok_start;
        let min_head = 8usize;
        if min_head + 1 + rem_with_ctx <= max_chars {
            let head_budget = max_chars - 1 - rem_with_ctx;
            let head_end = snap_head_end(chars, head_budget, 6.min(head_budget));
            let mut s = String::with_capacity(max_chars + 4);
            s.extend(&chars[..head_end]);
            s.push('…');
            s.extend(&chars[ctx_start..]);
            out.push(s);
        } else if min_head + 1 + rem_tok <= max_chars {
            let head_budget = max_chars - 1 - rem_tok;
            let head_end = snap_head_end(chars, head_budget, 6.min(head_budget));
            let mut s = String::with_capacity(max_chars + 4);
            s.extend(&chars[..head_end]);
            s.push('…');
            s.extend(&chars[tok_start..]);
            out.push(s);
        } else {
            // Two-ellipsis form: `head…diverging-mid…tail`
            let avail = max_chars.saturating_sub(2);
            let head_target = (avail / 4).clamp(6, 10);
            let head_end = snap_head_end(chars, head_target, 5);
            let tail_target = (avail / 4).clamp(6, 10);
            let raw_tail_start = chars.len().saturating_sub(tail_target);
            let tail_start = snap_tail_start(chars, raw_tail_start, tail_target + 2);
            let tail_len = chars.len().saturating_sub(tail_start);
            let mid_budget = avail.saturating_sub(head_end + tail_len).max(4);
            let mid_start = if ctx_start + mid_budget <= tail_start {
                ctx_start
            } else {
                tok_start.min(tail_start.saturating_sub(mid_budget))
            };
            let mid_end = (mid_start + mid_budget).min(tail_start);
            let mid_clean_end =
                if mid_end > mid_start + 3 && matches!(chars[mid_end - 1], '-' | '_') {
                    mid_end - 1
                } else {
                    mid_end
                };
            let mut s = String::with_capacity(max_chars + 6);
            s.extend(&chars[..head_end]);
            s.push('…');
            s.extend(&chars[mid_start..mid_clean_end]);
            s.push('…');
            s.extend(&chars[tail_start..]);
            out.push(s);
        }
    }

    // Final collision-avoidance pass: ensure no two distinct input IDs share an identical rendering.
    for i in 0..out.len() {
        for j in (i + 1)..out.len() {
            if out[i] == out[j] && cleaned[i] != cleaned[j] {
                let diff_at = cleaned[i]
                    .iter()
                    .zip(cleaned[j].iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                for &k in &[i, j] {
                    let c = &cleaned[k];
                    let avail = max_chars.saturating_sub(2);
                    let h = 6.min(avail / 3);
                    let t = 6.min(avail / 3);
                    let m = avail.saturating_sub(h + t).max(3);
                    let ms = diff_at.saturating_sub(1).min(c.len().saturating_sub(m + t));
                    let me = (ms + m).min(c.len().saturating_sub(t));
                    let ts = c.len().saturating_sub(t).max(me);
                    let mut s = String::with_capacity(max_chars + 6);
                    s.extend(&c[..h.min(ms)]);
                    s.push('…');
                    s.extend(&c[ms..me]);
                    s.push('…');
                    s.extend(&c[ts..]);
                    out[k] = s;
                }
            }
        }
    }
    out
}

fn fmt_metric_number(v: &Value) -> String {
    match v.as_f64() {
        Some(f) if f.abs() >= 1000.0 => format!("{f:.1}"),
        Some(f) if f.abs() >= 100.0 => format!("{f:.2}"),
        Some(f) if f.abs() >= 0.001 || f == 0.0 => format!("{f:.4}"),
        Some(f) => format!("{f:.3e}"),
        None => text(v, "-"),
    }
}

pub(crate) fn fmt_table(headers: &[String], rows: &[Vec<String>]) -> String {
    let ncols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for r in rows {
        for (i, cell) in r.iter().take(ncols).enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    let fmt_row = |cols: &[String]| -> String {
        let mut line = String::new();
        for (i, col) in cols.iter().take(ncols).enumerate() {
            if i + 1 == ncols {
                line.push_str(col);
            } else {
                let pad = widths[i].saturating_sub(col.chars().count()) + 2;
                line.push_str(col);
                for _ in 0..pad {
                    line.push(' ');
                }
            }
        }
        line
    };
    let mut out = fmt_row(headers);
    for r in rows {
        out.push('\n');
        out.push_str(&fmt_row(r));
    }
    out
}

/// Compact tabular overview for `ml-exp list`.
pub fn run_list(value: &Value) -> String {
    run_list_with_options(value, false, false)
}

pub fn run_list_filtered(value: &Value, hide_unsubmitted: bool) -> String {
    run_list_with_options(value, hide_unsubmitted, false)
}

pub fn run_list_with_options(value: &Value, hide_unsubmitted: bool, wide: bool) -> String {
    let project = text(get(value, "project"), "unknown");
    let group_filter = get(value, "group").as_str().filter(|s| !s.is_empty());
    let scope_label = match group_filter {
        Some(g) => format!("Project: {project} · Group: {g}"),
        None => format!("Project: {project}"),
    };
    let total = get(value, "total_matched").as_u64().unwrap_or(0);
    let Some(all_rows) = get(value, "runs").as_array() else {
        return format!("{scope_label} (0 runs)");
    };
    let hidden_unsubmitted = if hide_unsubmitted {
        all_rows
            .iter()
            .filter(|r| get(r, "state").as_str() == Some("NOT_SUBMITTED"))
            .count()
    } else {
        0
    };
    let rows: Vec<&Value> = all_rows
        .iter()
        .filter(|r| !hide_unsubmitted || get(r, "state").as_str() != Some("NOT_SUBMITTED"))
        .collect();
    if rows.is_empty() {
        return if hidden_unsubmitted > 0 {
            format!(
                "{scope_label} (0 submitted runs; {hidden_unsubmitted} NOT_SUBMITTED hidden, pass --all)"
            )
        } else {
            format!("{scope_label} (0 matching runs)")
        };
    }
    let custom_cols: Vec<String> = get(value, "metric_columns")
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let show_group_col = group_filter.is_none()
        && rows
            .iter()
            .any(|r| get(r, "group").as_str().is_some_and(|g| !g.is_empty()));

    let mut header = if hidden_unsubmitted > 0 {
        format!(
            "{scope_label} (showing {} of {total}; {hidden_unsubmitted} NOT_SUBMITTED hidden, pass --all)",
            rows.len()
        )
    } else {
        format!("{scope_label} (showing {} of {total})", rows.len())
    };
    let mut headers = vec!["RUN".to_owned()];
    if show_group_col {
        headers.push("GROUP".to_owned());
    }
    headers.push("STATE".to_owned());
    headers.push("GPUS(ALLOC)".to_owned());
    if custom_cols.is_empty() {
        headers.push("STEP / LATEST_METRIC".into());
    } else {
        headers.push("STEP".into());
        for col in &custom_cols {
            headers.push(truncate_cell(col, if wide { 0 } else { 24 }));
        }
    }
    headers.push("ELAPSED".into());
    headers.push("QUEUE / NOTE".into());

    let raw_run_ids: Vec<String> = rows
        .iter()
        .map(|row| text(get(row, "run_id"), "-"))
        .collect();
    let display_run_ids = smart_truncate_ids(&raw_run_ids, if wide { 0 } else { 38 });

    let mut table: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    for (row, run_id) in rows.into_iter().zip(display_run_ids) {
        let state = text(get(row, "state"), "UNKNOWN");
        let gpus = match (get(row, "gpus").as_u64(), get(row, "allocation").as_str()) {
            (Some(g), Some(alloc)) => format!("{g}({alloc})"),
            (Some(g), None) => g.to_string(),
            _ => text(get(row, "executor"), "-"),
        };
        let mut cells = vec![run_id];
        if show_group_col {
            cells.push(truncate_cell(
                &text(get(row, "group"), "-"),
                if wide { 0 } else { 20 },
            ));
        }
        cells.push(state);
        cells.push(gpus);
        if custom_cols.is_empty() {
            cells.push(format_progress_metric_cell(
                row,
                if wide { 120 } else { 34 },
            ));
        } else {
            let step = get(row, "step")
                .as_i64()
                .map(|s| s.to_string())
                .or_else(|| get(row, "step").as_u64().map(|s| s.to_string()))
                .unwrap_or_else(|| "-".into());
            cells.push(step);
            let metrics_obj = get(row, "metrics");
            for col in &custom_cols {
                let v = metrics_obj.get(col.as_str()).unwrap_or(&Value::Null);
                cells.push(if v.is_null() {
                    "-".into()
                } else {
                    fmt_metric_number(v)
                });
            }
        }
        cells.push(format_duration_short(get(row, "elapsed_seconds").as_u64()));
        cells.push(run_note(row, if wide { 0 } else { 32 }));
        table.push(cells);
    }
    header.push('\n');
    header.push_str(&fmt_table(&headers, &table));
    header
}

/// Cross-project active Runs table + resource/quota summary for `ml-exp ps` and `list/status -A`.
pub fn active_runs(value: &Value) -> String {
    active_runs_with_options(value, false)
}

pub fn active_runs_with_options(value: &Value, wide: bool) -> String {
    let total = get(value, "total_matched").as_u64().unwrap_or(0);
    let scanned = get(value, "projects_scanned").as_u64().unwrap_or(0);
    let group_filter = get(value, "group").as_str().filter(|s| !s.is_empty());
    let exec_filter = get(value, "executor").as_str().filter(|s| !s.is_empty());
    let mut filter_parts = Vec::new();
    if let Some(g) = group_filter {
        filter_parts.push(format!("group={g}"));
    }
    if let Some(e) = exec_filter {
        filter_parts.push(format!("executor={e}"));
    }
    let filter_suffix = if filter_parts.is_empty() {
        String::new()
    } else {
        format!(" [{}]", filter_parts.join(", "))
    };
    let rows = get(value, "runs")
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if rows.is_empty() {
        return format!("No active Runs across {scanned} project(s){filter_suffix}.");
    }
    let show_group_col = rows
        .iter()
        .any(|r| get(r, "group").as_str().is_some_and(|g| !g.is_empty()));
    let mut headers = vec!["PROJECT".to_owned(), "RUN".to_owned()];
    if show_group_col {
        headers.push("GROUP".to_owned());
    }
    headers.extend([
        "STATE".to_owned(),
        "EXECUTOR".to_owned(),
        "GPUS(ALLOC)".to_owned(),
        "STEP / LATEST_METRIC".to_owned(),
        "ELAPSED".to_owned(),
        "NOTE".to_owned(),
    ]);
    let raw_run_ids: Vec<String> = rows
        .iter()
        .map(|row| text(get(row, "run_id"), "-"))
        .collect();
    let display_run_ids = smart_truncate_ids(&raw_run_ids, if wide { 0 } else { 36 });

    let mut table: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    for (row, run_id) in rows.iter().zip(display_run_ids) {
        let proj = truncate_cell(&text(get(row, "project"), "-"), if wide { 0 } else { 24 });
        let state = text(get(row, "state"), "UNKNOWN");
        let exec = truncate_cell(&text(get(row, "executor"), "-"), if wide { 0 } else { 16 });
        let gpus = match (get(row, "gpus").as_u64(), get(row, "allocation").as_str()) {
            (Some(g), Some(alloc)) => format!("{g}({alloc})"),
            (Some(g), None) => g.to_string(),
            _ => "-".into(),
        };
        let metric_col = format_progress_metric_cell(row, if wide { 120 } else { 32 });
        let elapsed = format_duration_short(get(row, "elapsed_seconds").as_u64());
        let note = run_note(row, if wide { 0 } else { 26 });
        let mut cells = vec![proj, run_id];
        if show_group_col {
            cells.push(truncate_cell(
                &text(get(row, "group"), "-"),
                if wide { 0 } else { 18 },
            ));
        }
        cells.extend([state, exec, gpus, metric_col, elapsed, note]);
        table.push(cells);
    }

    let mut out = format!(
        "Active Runs across {scanned} project(s) (showing {} of {total}){filter_suffix}\n",
        rows.len()
    );
    out.push_str(&fmt_table(&headers, &table));

    if let Some(by_exec) = value
        .pointer("/summary/by_executor")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
    {
        let mut parts = Vec::new();
        for (exec, info) in by_exec {
            let gpus = info["gpus"].as_u64().unwrap_or(0);
            let runs_n = info["runs"].as_u64().unwrap_or(0);
            let unit = if exec.contains("ascend") { "npu" } else { "g" };
            let alloc_detail = info["by_allocation"]
                .as_object()
                .map(|m| {
                    m.iter()
                        .map(|(k, v)| format!("{} {k}", v.as_u64().unwrap_or(0)))
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            if gpus > 0 && !alloc_detail.is_empty() {
                parts.push(format!("{exec}: {gpus}{unit} ({alloc_detail})"));
            } else {
                parts.push(format!("{exec}: {runs_n} run(s)"));
            }
        }
        out.push_str(&format!(
            "\nResources: {} · total {total} run(s)",
            parts.join(" · ")
        ));
    }
    out
}

/// Align structured metric records across one or more Runs by `step`.
pub fn metrics_compare(
    runs: &[(String, Value)],
    requested_keys: &[String],
    max_rows: usize,
) -> String {
    metrics_compare_at_steps(runs, requested_keys, &[], max_rows)
}

fn resolve_compare_keys(runs: &[(String, Value)], requested_keys: &[String]) -> Vec<String> {
    use std::collections::BTreeSet;
    if !requested_keys.is_empty() {
        return requested_keys.to_vec();
    }
    let mut discovered = BTreeSet::new();
    for (_, payload) in runs {
        if let Some(records) = get(payload, "records").as_array() {
            for rec in records {
                if let Some(name) = rec.get("name").and_then(Value::as_str) {
                    discovered.insert(name.to_owned());
                }
            }
        }
    }
    if runs.len() >= 2 {
        let val_or_eval: Vec<String> = discovered
            .iter()
            .filter(|k| {
                let low = k.to_ascii_lowercase();
                low.starts_with("val/") || low.starts_with("eval/")
            })
            .take(6)
            .cloned()
            .collect();
        if !val_or_eval.is_empty() {
            return val_or_eval;
        }
    }
    discovered.into_iter().take(6).collect()
}

type StepPoint = (Option<f64>, String);
type StepSeries = std::collections::BTreeMap<i64, StepPoint>;
type SeriesGrid = std::collections::BTreeMap<(usize, usize), StepSeries>;

fn nearest_step_entry(series: &StepSeries, target: i64) -> Option<(i64, &StepPoint, bool)> {
    if let Some(exact) = series.get(&target) {
        return Some((target, exact, true));
    }
    let tolerance = (target.abs() / 20).clamp(5, 100);
    let before = series.range(..=target).next_back();
    let after = series.range(target..).next();
    let best = match (before, after) {
        (Some((sb, vb)), Some((sa, va))) => {
            if (target - *sb).abs() <= (*sa - target).abs() {
                (*sb, vb)
            } else {
                (*sa, va)
            }
        }
        (Some((sb, vb)), None) => (*sb, vb),
        (None, Some((sa, va))) => (*sa, va),
        (None, None) => return None,
    };
    if (best.0 - target).abs() <= tolerance {
        Some((best.0, best.1, false))
    } else {
        None
    }
}

/// Structured JSON matrix for `ml-exp compare --at-steps 500,1000,2000 --json`.
pub fn metrics_compare_at_steps_json(
    runs: &[(String, Value)],
    requested_keys: &[String],
    exact_steps: &[i64],
) -> Value {
    let keys = resolve_compare_keys(runs, requested_keys);
    let mut per_series: SeriesGrid = SeriesGrid::new();
    for (r_idx, (_, payload)) in runs.iter().enumerate() {
        let Some(records) = get(payload, "records").as_array() else {
            continue;
        };
        for (seq, rec) in records.iter().enumerate() {
            let Some(name) = rec.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(k_idx) = keys.iter().position(|k| k == name) else {
                continue;
            };
            let step = rec
                .get("step")
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                .unwrap_or(seq as i64);
            let raw_val = rec.get("value").unwrap_or(&Value::Null);
            let num = raw_val.as_f64();
            let val_str = fmt_metric_number(raw_val);
            per_series
                .entry((r_idx, k_idx))
                .or_default()
                .insert(step, (num, val_str));
        }
    }

    let run_names: Vec<String> = runs.iter().map(|(r, _)| r.clone()).collect();
    let mut rows_out = Vec::with_capacity(exact_steps.len());
    for &target in exact_steps {
        let mut values_by_run = serde_json::Map::new();
        let mut observed_by_run = serde_json::Map::new();
        for (r_idx, (run_name, _)) in runs.iter().enumerate() {
            let mut m_vals = serde_json::Map::new();
            let mut m_steps = serde_json::Map::new();
            for (k_idx, key) in keys.iter().enumerate() {
                if let Some((obs_step, (num, txt), _)) = per_series
                    .get(&(r_idx, k_idx))
                    .and_then(|series| nearest_step_entry(series, target))
                {
                    m_vals.insert(
                        key.clone(),
                        num.map(|f| json!(f)).unwrap_or_else(|| json!(txt)),
                    );
                    m_steps.insert(key.clone(), json!(obs_step));
                    continue;
                }
                m_vals.insert(key.clone(), Value::Null);
                m_steps.insert(key.clone(), Value::Null);
            }
            values_by_run.insert(run_name.clone(), Value::Object(m_vals));
            observed_by_run.insert(run_name.clone(), Value::Object(m_steps));
        }
        rows_out.push(json!({
            "step": target,
            "values": values_by_run,
            "observed_steps": observed_by_run,
        }));
    }

    json!({
        "runs": run_names,
        "metrics": keys,
        "steps": exact_steps,
        "rows": rows_out,
    })
}

/// Align structured metrics by step; when `exact_steps` is non-empty, outputs a
/// compact Markdown pipe table pinned to those milestone steps.
pub fn metrics_compare_at_steps(
    runs: &[(String, Value)],
    requested_keys: &[String],
    exact_steps: &[i64],
    max_rows: usize,
) -> String {
    use std::collections::BTreeMap;

    if runs.is_empty() {
        return "No Runs selected.".into();
    }
    let keys = resolve_compare_keys(runs, requested_keys);
    if keys.is_empty() {
        let names: Vec<&str> = runs.iter().map(|(r, _)| r.as_str()).collect();
        return format!("Runs: {} (no metric points recorded yet)", names.join(", "));
    }

    // step -> (run_idx, key_idx) -> formatted value
    let mut by_step: BTreeMap<i64, BTreeMap<(usize, usize), String>> = BTreeMap::new();
    let mut per_series: SeriesGrid = SeriesGrid::new();
    for (r_idx, (_, payload)) in runs.iter().enumerate() {
        let Some(records) = get(payload, "records").as_array() else {
            continue;
        };
        for (seq, rec) in records.iter().enumerate() {
            let Some(name) = rec.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(k_idx) = keys.iter().position(|k| k == name) else {
                continue;
            };
            let step = rec
                .get("step")
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                .unwrap_or(seq as i64);
            let raw_val = rec.get("value").unwrap_or(&Value::Null);
            let val_str = fmt_metric_number(raw_val);
            by_step
                .entry(step)
                .or_default()
                .insert((r_idx, k_idx), val_str.clone());
            per_series
                .entry((r_idx, k_idx))
                .or_default()
                .insert(step, (raw_val.as_f64(), val_str));
        }
    }

    if by_step.is_empty() {
        return format!("No matching metric points for keys: {}", keys.join(", "));
    }

    // Strip shared run prefix (at `-`/`_` boundary) when comparing >= 2 long Run names
    // so headers stay compact and never collide after truncation.
    let shared_prefix = if runs.len() >= 2 {
        let first = runs[0].0.as_bytes();
        let mut common_len = first.len();
        for (name, _) in &runs[1..] {
            let bytes = name.as_bytes();
            common_len = common_len.min(bytes.len());
            for i in 0..common_len {
                if first[i] != bytes[i] {
                    common_len = i;
                    break;
                }
            }
        }
        let raw_prefix = &runs[0].0[..common_len];
        // Cut back to a `-` or `_` separator so suffixes remain readable words.
        let cut = raw_prefix.rfind(['-', '_']).map(|i| i + 1).unwrap_or(0);
        if cut >= 8 && runs.iter().all(|(n, _)| n.len() > cut) {
            &runs[0].0[..cut]
        } else {
            ""
        }
    } else {
        ""
    };
    fn short_run<'a>(name: &'a str, shared_prefix: &str) -> &'a str {
        name.strip_prefix(shared_prefix).unwrap_or(name)
    }

    let is_markdown = !exact_steps.is_empty();
    let mut headers = vec!["STEP".to_owned()];
    let mut header_notes: Vec<String> = Vec::new();
    if !shared_prefix.is_empty() {
        header_notes.push(format!("Runs prefix: {shared_prefix}*"));
    }
    if runs.len() == 1 {
        header_notes.push(format!("Run: {}", runs[0].0));
        for k in &keys {
            headers.push(if is_markdown {
                k.clone()
            } else {
                truncate_cell(k, 36)
            });
        }
    } else if keys.len() == 1 {
        header_notes.push(format!("Metric: {}", keys[0]));
        for (run_name, _) in runs {
            let label = short_run(run_name, shared_prefix);
            headers.push(if is_markdown {
                label.to_owned()
            } else {
                truncate_cell(label, 36)
            });
        }
    } else {
        for (run_name, _) in runs {
            let label = short_run(run_name, shared_prefix);
            for k in &keys {
                if is_markdown {
                    headers.push(format!("{label}:{k}"));
                } else {
                    // Never truncate the metric name; only shorten the run part if needed.
                    let run_part = truncate_cell(label, 24);
                    headers.push(format!("{run_part}:{k}"));
                }
            }
        }
    }
    let header_note = header_notes.join(" · ");

    type StepCells = BTreeMap<(usize, usize), String>;
    let selected: Vec<(i64, StepCells)> = if !exact_steps.is_empty() {
        exact_steps
            .iter()
            .copied()
            .map(|target| {
                let mut cells = StepCells::new();
                for r_idx in 0..runs.len() {
                    for k_idx in 0..keys.len() {
                        if let Some((obs_step, (_, val_str), is_exact)) = per_series
                            .get(&(r_idx, k_idx))
                            .and_then(|series| nearest_step_entry(series, target))
                        {
                            let cell = if is_exact {
                                val_str.clone()
                            } else {
                                format!("{val_str} (@{obs_step})")
                            };
                            cells.insert((r_idx, k_idx), cell);
                        }
                    }
                }
                (target, cells)
            })
            .collect()
    } else {
        let all_steps: Vec<_> = by_step.into_iter().collect();
        let start = all_steps.len().saturating_sub(max_rows.max(1));
        all_steps[start..].to_vec()
    };
    let mut rows = Vec::new();
    for (step, cells_map) in &selected {
        let mut row = vec![step.to_string()];
        for r_idx in 0..runs.len() {
            for k_idx in 0..keys.len() {
                row.push(
                    cells_map
                        .get(&(r_idx, k_idx))
                        .cloned()
                        .unwrap_or_else(|| "-".into()),
                );
            }
        }
        rows.push(row);
    }

    if !exact_steps.is_empty() {
        let mut md = Vec::with_capacity(rows.len() + 3);
        if !header_note.is_empty() {
            md.push(header_note);
        }
        md.push(format!("| {} |", headers.join(" | ")));
        md.push(format!(
            "| {} |",
            headers
                .iter()
                .map(|_| "---")
                .collect::<Vec<_>>()
                .join(" | ")
        ));
        for row in rows {
            md.push(format!("| {} |", row.join(" | ")));
        }
        return md.join("\n");
    }

    if header_note.is_empty() {
        fmt_table(&headers, &rows)
    } else {
        format!("{header_note}\n{}", fmt_table(&headers, &rows))
    }
}

fn displayed_status<'a>(value: &'a Value, fallback: &'static str) -> &'a str {
    let scheduler = &value["scheduler"];
    let raw = value["run_state"].as_str().unwrap_or_else(|| {
        if value["training"]["diagnostic"] == "SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT" {
            "UNVERIFIED"
        } else {
            scheduler["state"].as_str().unwrap_or(fallback)
        }
    });
    let native = scheduler["native_state"].as_str().unwrap_or_default();
    let model = &value["model"];
    let metrics = !model["step"].is_null() || model["last_metric"]["name"].is_string();
    let phase = value["worker_phase"]["phase"].as_str();
    let worker = phase.or_else(|| value["worker"]["state"].as_str());
    let live = metrics || matches!(worker, Some("STARTED" | "RUNNING" | "FINISHED"));
    let stopping = matches!(native, "Stopping" | "Terminating" | "Cancelling");
    match raw {
        "RUNNING" | "UNKNOWN" | "" if stopping => "STOPPING",
        "STARTING" | "QUEUED" if live => "RUNNING",
        _ => raw,
    }
}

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
        || value["reconcile_submission"]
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
                for item in [
                    get(scheduler, "reason"),
                    get(progress, "diagnostic"),
                    get(publication, "error"),
                ] {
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

fn periodic_lines(value: &Value) -> Vec<String> {
    value["periodic_eval"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|job| {
            format!(
                "Evaluation @ {}  {}  {}",
                job["step"],
                job["state"].as_str().unwrap_or("-"),
                job["run_id"].as_str().unwrap_or("-")
            )
        })
        .collect()
}

pub fn metrics_overview(view: &Value) -> String {
    let mut lines = vec![format!(
        "{}  {} series · value @ measured step",
        view["run_id"].as_str().unwrap_or("-"),
        view["total_series"]
    )];
    lines.extend(periodic_lines(view));
    if view["truncated"] == true {
        lines.push("Partial history · rankings cover received points only".into());
    }
    let txt = |v: &Value| v.as_str().unwrap_or("-").to_owned();
    let point = |v: &Value| {
        if v["step"].is_number() {
            format!("{} @ {}", fmt_metric_number(&v["value"]), v["step"])
        } else {
            "-".into()
        }
    };
    lines.push(format!(
        "{:<16} {:<36} {:>6}  {:<21} {:<21} {}",
        "GROUP", "METRIC", "POINTS", "LATEST", "BEST", "FINAL"
    ));
    let mut rows = Vec::new();
    let mut names = std::collections::BTreeMap::new();
    let series = view["series"].as_array().map_or(&[][..], Vec::as_slice);
    for s in series {
        *names.entry(txt(&s["context"]["name"])).or_insert(0usize) += 1;
    }
    for s in series {
        let mut name = txt(&s["context"]["name"]);
        if names[&name] > 1 {
            let ctx = &s["context"];
            let labels = ["unit", "dataset_id", "variant_id", "protocol_id"]
                .into_iter()
                .filter(|k| !ctx[*k].is_null())
                .map(|k| format!("{k}={}", ctx[k]))
                .collect::<Vec<_>>();
            name.push_str(&format!(" [{}]", labels.join(", ")));
        }
        let extra = if s["conflicts"].as_array().is_some_and(|a| !a.is_empty()) {
            format!("  conflicts {}", s["conflicts"])
        } else {
            String::new()
        };
        rows.push(format!(
            "{:<16} {:<36} {:>6}  {:<21} {:<21} {}{}",
            txt(&s["rule"]["group"]),
            name,
            s["points"].as_u64().unwrap_or(0),
            point(&s["latest"]),
            point(&s["best"]),
            point(&s["final"]),
            extra
        ));
    }
    rows.sort();
    if rows.len() < view["total_series"].as_u64().unwrap_or(0) as usize {
        lines.push(format!(
            "{} visible · use --details for all series",
            rows.len()
        ))
    }
    lines.extend(rows);
    if view["final_step"].is_null() {
        lines.push("Final is unset · use --final-step <checkpoint step> to select it.".into());
    }
    lines.join("\n")
}

/// Evaluation and checkpoint writes often pause metrics for a few minutes.
const NO_PROGRESS_MINUTES: u64 = 15;

fn progress_warning(state: &str, progress: &Value) -> Option<String> {
    if state != "RUNNING" {
        return None;
    }
    let mut parts = Vec::new();
    if let Some(minutes) = progress["no_progress_minutes"]
        .as_u64()
        .filter(|m| *m >= NO_PROGRESS_MINUTES)
    {
        parts.push(format!("no progress for {minutes} min"));
    }
    if progress["traceback_seen"] == true {
        parts.push("Traceback seen".to_owned());
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

fn run_note(row: &Value, limit: usize) -> String {
    let note = truncate_cell(&text(get(row, "queue_reason"), "-"), limit);
    match progress_warning(
        row["state"].as_str().unwrap_or_default(),
        &row["metric_progress"],
    ) {
        Some(warning) => format!("{warning} · {note}"),
        None => note,
    }
}

fn metric_health_lines(value: &Value) -> Vec<String> {
    let state = displayed_status(value, "UNKNOWN");
    let mut lines = Vec::new();
    let metrics = &value["metrics"];
    if let Some(warning) = progress_warning(state, &metrics["progress"]) {
        lines.push(format!("WARNING: {warning} (observed metrics and logs)"));
    }
    if let Some(count) = metrics["records"].as_u64() {
        let invalid = metrics["invalid"].as_u64().unwrap_or(0);
        let mut line = format!("Metrics: {count} records · {invalid} invalid");
        if metrics["latest_step"].is_number() {
            line.push_str(&format!(" · step {}", metrics["latest_step"]));
        }
        if let Some(at) = metrics["last_received_at"].as_str() {
            line.push_str(&format!(" · received {at}"));
        }
        lines.push(line);
        for issue in metrics["issues"].as_array().into_iter().flatten() {
            lines.push(format!(
                "  WARNING {}  {} (×{})",
                show(&issue["name"]),
                show(&issue["reason"]),
                show(&issue["count"])
            ));
            if issue["reason"] == "ML_EXP_SDK_REQUIRED" {
                lines.push("  Some records do not match the ml_exp SDK format.".into());
                lines.push(
                    "  Already using the SDK? Check whether an exporter overwrote $OUTPUT_DIR/metrics.jsonl. Save custom history as history.jsonl.".into(),
                );
                lines.push(
                    "  Otherwise, migrate training to import ml_exp and call ml_exp.log(). Run ml-exp update.".into(),
                );
            }
        }
    }
    let tracking = &value["tracking"];
    if let Some(status) = tracking["status"].as_str() {
        lines.push(format!("Tracking: {status}"));
    }
    for (key, label) in [("wandb", "W&B"), ("mlflow", "MLflow")] {
        let provider = &tracking[key];
        if let Some(status) = provider["status"].as_str() {
            let mut line = format!("{label}: {status}");
            if status != "SKIPPED_NO_METRICS" {
                if let (Some(done), Some(total)) =
                    (provider["confirmed"].as_u64(), provider["total"].as_u64())
                {
                    line.push_str(&format!("  {done}/{total} events"));
                }
            }
            if let Some(error) = provider["error"]
                .as_str()
                .or_else(|| provider["reason"].as_str())
            {
                line.push_str(&format!(" ({error})"));
            }
            if let Some(n) = provider["skipped_points"].as_u64().filter(|n| *n > 0) {
                line.push_str(&format!(
                    " · WARNING skipped {n} points {}",
                    provider["skipped_names"]
                ));
            }
            if provider["skipped_params"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
            {
                line.push_str(&format!(
                    " · WARNING skipped params {}",
                    provider["skipped_params"]
                ));
            }
            lines.push(line);
        }
    }
    lines
}

fn shared_storage_label(doc: &Value) -> Option<String> {
    let storage = &doc["shared_storage"];
    let gib = storage["fs_avail_bytes"].as_u64()? as f64 / 1073741824.0;
    let inodes = storage["fs_avail_inodes"]
        .as_u64()
        .map_or_else(|| "unknown".to_string(), |n| n.to_string());
    let age = storage["age_seconds"].as_u64()?;
    Some(format!(
        "Shared free: {gib:.1} GiB · {inodes} inodes ({age}s ago)"
    ))
}

#[test]
fn shared_storage_visible_in_catalogue_and_capacity() {
    let doc = serde_json::json!({"executor_id":"cluster","status":"OK","data":{},"shared_storage":{"fs_avail_bytes":3221225472_u64,"fs_avail_inodes":7,"age_seconds":9}});
    for rendered in [
        backend_summary(&serde_json::json!({"executors":[doc]})),
        backend_summary(&doc),
        backend_multi_table(&[doc]),
    ] {
        assert!(rendered.contains("3.0 GiB"));
        assert!(rendered.contains("7 inodes"));
    }
}

fn capacity_is_offline(doc: &Value) -> bool {
    let status = get(doc, "status").as_str().unwrap_or("");
    let avail = get(doc, "availability").as_str().unwrap_or("");
    let diag = get(doc, "diagnostic").as_str().unwrap_or("");
    let gw_status = doc
        .pointer("/gateway_health/status")
        .and_then(Value::as_str)
        .unwrap_or("");
    let agent_offline = doc.pointer("/data/agent/online").and_then(Value::as_bool) == Some(false);
    status == "OFFLINE"
        || avail == "offline"
        || gw_status == "OFFLINE"
        || agent_offline
        || matches!(diag, "BACKEND_OFFLINE" | "SCHEDULER_QUERY_UNAVAILABLE")
}

/// Human-readable summary for `ml-exp backend [executor]`.
pub fn backend_summary(value: &Value) -> String {
    backend_details(value, true)
}

fn backend_details(value: &Value, show_backfill: bool) -> String {
    if let Some(executors) = get(value, "executors")
        .as_array()
        .or_else(|| value.as_array())
    {
        let headers = vec![
            "EXECUTOR".to_owned(),
            "STATUS".to_owned(),
            "KIND".to_owned(),
            "MAX_GPUS".to_owned(),
            "MAX_CPUS".to_owned(),
            "MAX_MEM_GB".to_owned(),
            "ALLOCATIONS".to_owned(),
        ];
        let mut rows = Vec::new();
        for ex in executors {
            let id = text(get(ex, "executor_id"), "-");
            let status_cell = match ex.pointer("/health/status").and_then(Value::as_str) {
                Some("OFFLINE") => "OFFLINE".to_owned(),
                Some("DRAINING") => "DRAINING".to_owned(),
                Some("STANDBY") => "STANDBY".to_owned(),
                Some("ONLINE") => "ONLINE".to_owned(),
                _ if ex.get("online").and_then(Value::as_bool) == Some(false) => {
                    "OFFLINE".to_owned()
                }
                _ if ex.get("enabled").and_then(Value::as_bool) == Some(false) => {
                    "DISABLED".to_owned()
                }
                _ => "ONLINE".to_owned(),
            };
            let kind_raw = text(get(ex, "kind"), "-");
            let kind = match get(ex, "device_model").as_str() {
                Some(model) => format!("{kind_raw}({model})"),
                None => kind_raw,
            };
            let limits = object(get(ex, "limits"));
            let gpus = text(get(limits, "gpus"), "-");
            let cpus = text(get(limits, "cpus"), "-");
            let mem = text(get(limits, "memory_gb"), "-");
            let prebuilt: Vec<&str> = get(ex, "capabilities")
                .get("prebuilt_runtimes")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|r| {
                            r.get("name")
                                .and_then(Value::as_str)
                                .or_else(|| r.get("runtime_id").and_then(Value::as_str))
                        })
                        .collect()
                })
                .unwrap_or_default();
            let allocs = get(ex, "allocation_policies")
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .or_else(|| {
                    get(ex, "partition").as_str().map(|p| {
                        if prebuilt.is_empty() {
                            format!("partition={p}")
                        } else {
                            format!("partition={p} runtimes={}", prebuilt.join(","))
                        }
                    })
                })
                .or_else(|| {
                    if get(ex, "kind").as_str() == Some("agent") {
                        let mut parts = Vec::new();
                        if let Some(reason) = ex
                            .pointer("/capabilities/agent/claim_blocker")
                            .filter(|v| v.is_string())
                        {
                            parts.push(text(reason, "-"));
                        }
                        if let Some(sess) = ex.pointer("/health/sessions").and_then(Value::as_u64) {
                            let max_s = ex
                                .pointer("/capabilities/agent/max_sessions")
                                .and_then(Value::as_u64)
                                .unwrap_or(1);
                            parts.push(format!("sess={sess}/{max_s}"));
                        }
                        if let (Some(free_g), Some(tot_g)) = (
                            ex.pointer("/health/free_gpus").and_then(Value::as_u64),
                            ex.pointer("/health/total_gpus").and_then(Value::as_u64),
                        ) {
                            let models: Vec<&str> = ex
                                .pointer("/health/gpu_models")
                                .and_then(Value::as_array)
                                .map(|a| a.iter().filter_map(Value::as_str).collect())
                                .unwrap_or_default();
                            if models.is_empty() {
                                parts.push(format!("gpus={free_g}/{tot_g}"));
                            } else {
                                parts.push(format!("gpus={free_g}/{tot_g} ({})", models.join(",")));
                            }
                        }
                        if ex
                            .pointer("/health/autoscale_ready")
                            .and_then(Value::as_bool)
                            == Some(true)
                        {
                            if let Some(cu) = ex
                                .pointer("/health/provisioner/balance_cu")
                                .and_then(Value::as_f64)
                            {
                                parts.push(format!("autoscale({cu:.1}CU)"));
                            } else {
                                parts.push("autoscale".to_owned());
                            }
                        }
                        if !prebuilt.is_empty() {
                            parts.push(format!("runtimes={}", prebuilt.join(",")));
                        }
                        if parts.is_empty() {
                            None
                        } else {
                            Some(parts.join(" "))
                        }
                    } else if !prebuilt.is_empty() {
                        Some(format!("runtimes={}", prebuilt.join(",")))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "-".into());
            let allocs = match shared_storage_label(ex) {
                Some(storage) => format!("{allocs} · {storage}"),
                None => allocs,
            };
            rows.push(vec![id, status_cell, kind, gpus, cpus, mem, allocs]);
        }
        return fmt_table(&headers, &rows);
    }

    let executor = text(get(value, "executor_id"), "unknown");
    let offline = capacity_is_offline(value);
    let data = object(get(value, "data"));
    let status = if offline {
        "OFFLINE".to_owned()
    } else if let Some(s) = get(value, "status").as_str().filter(|s| !s.is_empty()) {
        s.to_owned()
    } else if let Some(agent_obj) = get(data, "agent").as_object() {
        if agent_obj.get("online").and_then(Value::as_bool) != Some(true) {
            "OFFLINE".to_owned()
        } else if agent_obj.get("draining").and_then(Value::as_bool) == Some(true) {
            "DRAINING".to_owned()
        } else {
            "ONLINE".to_owned()
        }
    } else {
        "UNKNOWN".to_owned()
    };
    let partition_label = get(data, "partition")
        .as_str()
        .map(|p| format!(" · partition {p}"))
        .unwrap_or_default();
    let mut lines = vec![format!("Backend: {executor} ({status}{partition_label})")];
    let backfill = &data["queue_summary"]["backfill"];
    if show_backfill && !offline && backfill["scheduler_type"] == "sched/backfill" {
        let interval = backfill["interval_seconds"]
            .as_u64()
            .map(|s| format!(" ({}s interval)", s))
            .unwrap_or_default();
        lines.push(format!("Slurm backfill enabled{interval}. Set --time to a realistic runtime plus margin. Shorter jobs using fewer GPUs may start sooner."));
    }
    if !offline {
        if let Some(storage) = shared_storage_label(value) {
            lines.push(storage);
        }
    }
    if offline {
        if get(data, "agent").is_object() || get(data, "kind").as_str() == Some("agent") {
            let queued = data
                .pointer("/agent/queued_jobs")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_s = data
                .pointer("/agent/max_sessions")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            lines.push(format!(
                "Status: OFFLINE — no active agent session connected (0/{max_s} sessions; {queued} queued)"
            ));
            lines.push("Hint: Start the Colab cell or `ml-exp-worker-rs agent` to bring this executor ONLINE automatically.".into());
            return lines.join("\n");
        }
        let gw = value.get("gateway_health");
        let since = gw
            .and_then(|g| g.get("offline_since"))
            .and_then(Value::as_str);
        let err = gw
            .and_then(|g| g.get("last_error"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let since_note = since.map(|s| format!(" since {s}")).unwrap_or_default();
        lines.push(format!(
            "Status: OFFLINE — SSH/scheduler gateway unreachable{since_note} (stale capacity snapshot hidden)"
        ));
        if let Some(e) = err {
            lines.push(format!("Last Error: {e}"));
        }
        if let Some(obs) = get(value, "observed_at").as_str() {
            lines.push(format!(
                "Last Online Snapshot: {obs} (auto-recovers to ONLINE when gateway reconnects)"
            ));
        }
        return lines.join("\n");
    }
    if truth(data) {
        if let Some(agent_obj) = get(data, "agent").as_object() {
            let sess_cnt = agent_obj
                .get("session_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_sess = agent_obj
                .get("max_sessions")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            let draining = agent_obj
                .get("draining")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let free_g = agent_obj
                .get("free_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let tot_g = agent_obj
                .get("total_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let alloc_g = agent_obj
                .get("allocated_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let ext_g = agent_obj
                .get("external_busy_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let q = agent_obj
                .get("queued_jobs")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let r = agent_obj
                .get("running_jobs")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let models: Vec<&str> = agent_obj
                .get("gpu_models")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let is_tpu = models
                .iter()
                .any(|m| ml_exp_core::cloud::agent::is_tpu_model(m))
                || executor.contains("tpu");
            let autoscale_ready = agent_obj
                .get("autoscale_ready")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let pool_suffix = if draining {
                " (DRAINING)"
            } else if sess_cnt == 0 && autoscale_ready {
                " (STANDBY autoscaler ready)"
            } else {
                ""
            };
            lines.push(format!(
                "Agent Pool: {sess_cnt}/{max_sess} session(s) online{pool_suffix}"
            ));
            if let Some(reason) = agent_obj.get("claim_blocker").filter(|v| v.is_string()) {
                lines.push(format!("Training blocked: {}", text(reason, "-")));
            }
            if let Some(prov) = agent_obj.get("provisioner").and_then(Value::as_object) {
                let provider = prov
                    .get("provider")
                    .and_then(Value::as_str)
                    .unwrap_or("autoscaler");
                let mut p_info = Vec::new();
                if let Some(usd) = prov.get("balance_usd").and_then(Value::as_f64) {
                    p_info.push(format!("${usd:.2} balance"));
                }
                if let Some(cu) = prov.get("balance_cu").and_then(Value::as_f64) {
                    p_info.push(format!("{cu:.2} CU"));
                }
                if let Some(price) = prov.get("price_per_hr_usd").and_then(Value::as_f64) {
                    p_info.push(format!("${price:.2}/hr"));
                }
                if let Some(rate) = prov.get("usage_rate_hr").and_then(Value::as_f64) {
                    if prov.get("balance_usd").is_some_and(|v| !v.is_null()) {
                        p_info.push(format!("burn ${rate:.2}/hr"));
                    } else {
                        p_info.push(format!("{rate:.2}/hr"));
                    }
                }
                if let (Some(act), Some(max)) = (
                    prov.get("active_vms").and_then(Value::as_u64),
                    prov.get("max_vms").and_then(Value::as_u64),
                ) {
                    p_info.push(format!("{act}/{max} VMs"));
                }
                let detail = if p_info.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", p_info.join(" · "))
                };
                lines.push(format!("Provisioner: {provider}{detail}"));
            }
            if !models.is_empty() {
                let label = if is_tpu {
                    "TPU Model(s)"
                } else {
                    "GPU Model(s)"
                };
                lines.push(format!("{label}: {}", models.join(", ")));
            }
            let unit_label = if is_tpu { "TPUs" } else { "GPUs" };
            let mut gpu_line =
                format!("{unit_label}: {free_g} free / {tot_g} total ({alloc_g} leased");
            if ext_g > 0 {
                gpu_line.push_str(&format!(", {ext_g} externally busy"));
            }
            gpu_line.push(')');
            lines.push(gpu_line);
            lines.push(format!("Queue: {q} queued, {r} running"));
            if let Some(secs) = agent_obj
                .get("min_seconds_until_deadline")
                .and_then(Value::as_u64)
            {
                lines.push(format!(
                    "Session Deadline: {} remaining (proactive SIGUSR1 drain armed)",
                    format_duration_short(Some(secs))
                ));
            }
            if let Some(avail) = get(get(data, "storage"), "fs_avail_bytes").as_u64() {
                let gib = avail as f64 / (1024.0 * 1024.0 * 1024.0);
                lines.push(format!("Workspace Disk: {gib:.1} GiB free"));
            }
            return lines.join("\n");
        }
        let computed_slurm_summary =
            if get(data, "queue_summary").is_null() && get(data, "nodes").is_array() {
                serde_json::from_value::<ml_exp_core::slurm::AllocationSnapshot>(data.clone())
                    .ok()
                    .map(|snap| ml_exp_core::slurm::summarize_allocation(&snap))
            } else {
                None
            };
        let queue_summary_val = computed_slurm_summary
            .as_ref()
            .unwrap_or_else(|| get(data, "queue_summary"));

        let res = object(get(data, "resources"));
        let gpus = object(get(res, "gpus"));
        let is_npu =
            get(data, "accelerator").as_str() == Some("npu") || get(data, "ascend").is_object();
        let dev_unit = if is_npu { "NPU" } else { "GPU" };
        let is_slurm = matches!(get(data, "source").as_str(), Some("slurm" | "baremetal"))
            || get(data, "nodes").is_array();
        if let Some(model) = get(data, "device_model").as_str() {
            lines.push(format!("Device: {model}"));
        }
        if truth(gpus) {
            if is_slurm && queue_summary_val.is_object() {
                let usable_free = queue_summary_val["usable_gpus_free"]
                    .as_u64()
                    .unwrap_or_else(|| get(gpus, "unallocated").as_u64().unwrap_or(0));
                let unavail_free = queue_summary_val["unavailable_gpus_free"]
                    .as_u64()
                    .unwrap_or(0);
                let unavail_nodes = queue_summary_val["unavailable_nodes"].as_u64().unwrap_or(0);
                let mut gpu_line = format!(
                    "Usable {dev_unit}s: {usable_free} free / {} total ({} allocated",
                    text(get(gpus, "total"), "?"),
                    text(get(gpus, "allocated"), "?")
                );
                if unavail_nodes > 0 {
                    gpu_line.push_str(&format!(
                        ", {unavail_free} on {unavail_nodes} unavailable node(s)"
                    ));
                }
                gpu_line.push(')');
                lines.push(gpu_line);
                let qos = &queue_summary_val["slurm_qos"];
                if let (Some(standard), Some(preemptible)) = (
                    qos["standard_gpus_allocated"].as_u64(),
                    qos["preemptible_gpus_allocated"].as_u64(),
                ) {
                    lines.push(format!(
                        "GPU allocation: {standard} standard, {preemptible} preemptible (subject to scheduling)"
                    ));
                }
                if let (Some(used), Some(limit)) = (
                    qos["personal_gpus_used"].as_u64(),
                    qos["personal_gpu_limit"].as_u64(),
                ) {
                    lines.push(format!("Your QoS GPU quota: {used} / {limit} used"));
                }
            } else {
                if let Some(sq) = queue_summary_val
                    .get("self_quota")
                    .and_then(Value::as_object)
                {
                    let running = sq
                        .get("guaranteed_running_gpus")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let idle_running = sq
                        .get("idle_running_gpus")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let blocked = sq
                        .get("self_quota_blocked")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let personal_blocked = sq
                        .get("personal_gpu_quota_blocked")
                        .and_then(Value::as_bool);
                    let subquota_blocked = sq
                        .get("subquota_guaranteed_blocked")
                        .and_then(Value::as_bool);
                    let min_blocked_req =
                        sq.get("min_blocked_request_gpus").and_then(Value::as_u64);
                    let cap_opt = sq.get("guaranteed_cap_gpus").and_then(Value::as_u64);
                    let self_line = if let Some(cap) = cap_opt {
                        let free = sq
                            .get("free_gpus")
                            .and_then(Value::as_u64)
                            .unwrap_or_else(|| cap.saturating_sub(running));
                        let mut s =
                            format!("Self Guaranteed: {running} / {cap} running ({free} free");
                        match (personal_blocked, subquota_blocked) {
                            (Some(true), Some(true)) => {
                                if free == 0 {
                                    s.push_str(", personal cap reached & sub-quota pool full");
                                } else if let Some(req) = min_blocked_req {
                                    s.push_str(&format!(
                                        ", personal cap < {req}g queued & sub-quota pool full"
                                    ));
                                } else {
                                    s.push_str(", personal cap & sub-quota pool blocked");
                                }
                            }
                            (Some(true), _) => {
                                if free == 0 {
                                    s.push_str(", personal cap reached");
                                } else if let Some(req) = min_blocked_req {
                                    s.push_str(&format!(", personal cap < {req}g queued"));
                                } else {
                                    s.push_str(", personal cap blocked");
                                }
                            }
                            (_, Some(true)) => {
                                s.push_str(", sub-quota pool full");
                            }
                            (None, None) if blocked => {
                                if running == 0 || running < cap {
                                    s.push_str(", sub-quota full");
                                } else {
                                    s.push_str(", self-quota blocked");
                                }
                            }
                            _ => {}
                        }
                        s.push(')');
                        s
                    } else {
                        let mut s = format!("Self Guaranteed: {running} running");
                        if personal_blocked == Some(true) {
                            s.push_str(" (personal cap blocked)");
                        } else if subquota_blocked == Some(true) || blocked {
                            s.push_str(" (sub-quota/guaranteed blocked)");
                        }
                        s
                    };
                    lines.push(self_line);
                    lines.push(format!("Self Allow-Idle: {idle_running} running"));
                    let run_cpus = sq.get("running_cpus").and_then(Value::as_u64);
                    let cpu_cap = sq.get("cpu_cap").and_then(Value::as_u64);
                    let cpu_blocked = sq
                        .get("cpu_quota_blocked")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let run_mem = sq.get("running_memory_gb").and_then(Value::as_u64);
                    if run_cpus.is_some() || cpu_cap.is_some() {
                        let used = run_cpus.unwrap_or(0);
                        let mut cpu_line = if let Some(cap) = cpu_cap {
                            let free = sq
                                .get("free_cpus")
                                .and_then(Value::as_u64)
                                .unwrap_or_else(|| cap.saturating_sub(used));
                            format!("Self CPU: {used} / {cap} running ({free} free")
                        } else {
                            format!("Self CPU: {used} running")
                        };
                        if cpu_blocked {
                            cpu_line.push_str(", CPU-cap blocked");
                        }
                        if cpu_cap.is_some() {
                            cpu_line.push(')');
                        }
                        if let Some(mem) = run_mem.filter(|&m| m > 0) {
                            cpu_line.push_str(&format!(" | Self Mem: {mem} GiB"));
                        }
                        lines.push(cpu_line);
                    }
                }
                let label = if queue_summary_val.get("self_quota").is_some() {
                    "Workspace Pool"
                } else {
                    "Quota GPUs"
                };
                let mut gpu_line = format!(
                    "{label}: {} free / {} total ({} allocated",
                    text(get(gpus, "unallocated"), "?"),
                    text(get(gpus, "total"), "?"),
                    text(get(gpus, "allocated"), "?")
                );
                let ws_guar = queue_summary_val
                    .get("workspace_guaranteed_gpus")
                    .and_then(Value::as_u64);
                let ws_idle = queue_summary_val
                    .get("workspace_idle_gpus")
                    .and_then(Value::as_u64);
                if let Some(g) = ws_guar {
                    let pool_total = queue_summary_val
                        .get("workspace_guaranteed_total_gpus")
                        .and_then(Value::as_u64)
                        .or_else(|| get(gpus, "total").as_u64());
                    if let Some(t) = pool_total {
                        gpu_line.push_str(&format!("; {g}/{t} guaranteed"));
                    } else {
                        gpu_line.push_str(&format!("; {g} guaranteed"));
                    }
                    if let Some(idle) = ws_idle {
                        gpu_line.push_str(&format!(", {idle} idle-preemptible"));
                    }
                } else if let Some(idle) = ws_idle {
                    gpu_line.push_str(&format!(", {idle} idle-preemptible"));
                } else if let Some(used_total) = get(gpus, "used_including_idle").as_u64() {
                    gpu_line.push_str(&format!(", {used_total} active incl. allow_idle"));
                }
                gpu_line.push(')');
                lines.push(gpu_line);
            }
        }
        let cpus = object(get(res, "cpus"));
        if truth(cpus) {
            lines.push(format!(
                "Quota CPUs: {} free / {} total",
                text(
                    queue_summary_val
                        .get("usable_cpus_free")
                        .unwrap_or_else(|| get(cpus, "unallocated")),
                    "?"
                ),
                text(get(cpus, "total"), "?")
            ));
        }
        if let Some(mem_free) = queue_summary_val
            .get("usable_memory_bytes_free")
            .unwrap_or_else(|| get(object(get(res, "memory_bytes")), "unallocated"))
            .as_u64()
        {
            lines.push(format!(
                "Quota Memory Free: {} GiB",
                mem_free / (1024 * 1024 * 1024)
            ));
        }
        if let Some(avail) = get(get(data, "storage"), "fs_avail_bytes").as_u64() {
            let total = get(get(data, "storage"), "fs_total_bytes").as_u64();
            let fmt_sz = |b: u64| {
                const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
                const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
                if (b as f64) >= TIB {
                    format!("{:.2} TiB", b as f64 / TIB)
                } else {
                    format!("{:.1} GiB", b as f64 / GIB)
                }
            };
            let (pct_str, low_warn) = match total.filter(|&t| t > 0) {
                Some(t) => {
                    let pct = (avail as f64 * 100.0) / (t as f64);
                    let low = pct < 15.0 || avail < 500 * 1024 * 1024 * 1024;
                    (
                        format!(" / {} ({pct:.0}% free)", fmt_sz(t)),
                        if low { " [LOW SPACE WARNING]" } else { "" },
                    )
                }
                None => (
                    String::new(),
                    if avail < 500 * 1024 * 1024 * 1024 {
                        " [LOW SPACE WARNING]"
                    } else {
                        ""
                    },
                ),
            };
            let fs_label = if is_slurm {
                "Shared FS Free"
            } else {
                "Shared Storage Free"
            };
            lines.push(format!("{fs_label}: {}{pct_str}{low_warn}", fmt_sz(avail)));
        }
        if let Some(queue_summary) = queue_summary_val.as_object() {
            if let Some(slots) = queue_summary
                .get("slots_by_gpus")
                .and_then(Value::as_object)
            {
                let s8 = slots.get("8").and_then(Value::as_u64).unwrap_or(0);
                let s4 = slots.get("4").and_then(Value::as_u64).unwrap_or(0);
                let s2 = slots.get("2").and_then(Value::as_u64).unwrap_or(0);
                let s1 = slots.get("1").and_then(Value::as_u64).unwrap_or(0);
                let max_node = queue_summary
                    .get("max_single_node_free_gpus")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let usable = queue_summary
                    .get("usable_gpus_free")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let s8_note = if usable >= 8 && s8 == 0 {
                    format!("0 (fragmented, max {max_node}/node)")
                } else {
                    s8.to_string()
                };
                lines.push(format!(
                    "Slots Now: 8-{dev_unit}: {s8_note} · 4-{dev_unit}: {s4} · 2-{dev_unit}: {s2} · 1-{dev_unit}: {s1}"
                ));
            }
            if let Some(ascend) = get(data, "ascend").as_object() {
                if let Some(free_ids) = ascend.get("free_npu_ids").and_then(Value::as_array) {
                    let ids: Vec<String> = free_ids
                        .iter()
                        .filter_map(|v| v.as_u64().map(|n| n.to_string()))
                        .collect();
                    let label = if ids.is_empty() {
                        "none".to_owned()
                    } else {
                        ids.join(", ")
                    };
                    lines.push(format!("Free NPUs: {label}"));
                }
                if let Some(devices) = ascend.get("devices").and_then(Value::as_array) {
                    let detail: Vec<String> = devices
                        .iter()
                        .map(|d| {
                            let id = text(get(d, "npu_id"), "?");
                            let owner = text(get(d, "owner"), "?");
                            let used_g = d
                                .get("hbm_used_mb")
                                .and_then(Value::as_u64)
                                .map(|m| m as f64 / 1024.0)
                                .unwrap_or(0.0);
                            let total_g = d
                                .get("hbm_total_mb")
                                .and_then(Value::as_u64)
                                .map(|m| m / 1024)
                                .unwrap_or(0);
                            format!("{id}:{owner}({used_g:.1}/{total_g}G)")
                        })
                        .collect();
                    if !detail.is_empty() {
                        lines.push(format!("NPU Detail: {}", detail.join(" ")));
                    }
                }
            }
            if let Some(free_nodes) = queue_summary.get("free_nodes").and_then(Value::as_array) {
                let mut node_parts: Vec<String> = free_nodes
                    .iter()
                    .take(8)
                    .map(|n| {
                        format!(
                            "{}({} {}/{}g)",
                            text(get(n, "node"), "?"),
                            text(get(n, "state"), "?"),
                            text(get(n, "launchable_gpus"), "?"),
                            text(get(n, "total_gpus"), "?")
                        )
                    })
                    .collect();
                if free_nodes.len() > 8 {
                    node_parts.push(format!("+{} more", free_nodes.len() - 8));
                }
                let unavail_suffix = queue_summary
                    .get("unavailable_node_list")
                    .and_then(Value::as_array)
                    .filter(|u| !u.is_empty())
                    .map(|u| {
                        let items: Vec<String> = u
                            .iter()
                            .take(4)
                            .map(|n| {
                                format!(
                                    "{}({} {}/{}g)",
                                    text(get(n, "node"), "?"),
                                    text(get(n, "state"), "?"),
                                    text(get(n, "free_gpus"), "?"),
                                    text(get(n, "total_gpus"), "?")
                                )
                            })
                            .collect();
                        let extra = if u.len() > 4 {
                            format!(", +{} more", u.len() - 4)
                        } else {
                            String::new()
                        };
                        format!(" [unavailable: {}{extra}]", items.join(", "))
                    })
                    .unwrap_or_default();
                if !node_parts.is_empty() || !unavail_suffix.is_empty() {
                    let body = if node_parts.is_empty() {
                        "none".into()
                    } else {
                        node_parts.join(", ")
                    };
                    lines.push(format!("Free Nodes: {body}{unavail_suffix}"));
                }
            }

            let queued_count = queue_summary
                .get("queued_workloads")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let min_blocked = queue_summary
                .get("min_fragment_blocked_gpus")
                .and_then(Value::as_u64);
            let hint = queue_summary
                .get("dispatch_hint")
                .and_then(Value::as_str)
                .unwrap_or("");
            if !hint.is_empty() {
                lines.push(format!("Queue Insight: {hint}"));
            } else if queued_count == 0 {
                lines.push("Queue Insight: 0 workloads queued in quota".into());
            } else if let Some(b) = min_blocked {
                lines.push(format!(
                    "Queue Insight: {queued_count} queued; >={b}-GPU blocked by fragmentation (try --gpus {} or --min-gpus {})",
                    b / 2,
                    (b / 2).max(1)
                ));
            } else {
                lines.push(format!("Queue Insight: {queued_count} workload(s) queued"));
            }
        }
    }
    if let Some(diag) = get(value, "diagnostic").as_str().filter(|s| !s.is_empty()) {
        let hint = match diag {
            "SCHEDULER_QUERY_UNAVAILABLE" => {
                " (scheduler/SSH gateway unreachable or query timed out)"
            }
            "QUERY_IN_PROGRESS" => " (another refresh is already in flight)",
            _ => "",
        };
        lines.push(format!("Diagnostic: {diag}{hint}"));
    }
    if let Some(obs) = get(value, "observed_at").as_str() {
        lines.push(format!("Observed: {obs} (pass `--refresh` for live query)"));
    } else if let Some(checked) = get(value, "checked_at").as_str() {
        lines.push(format!("Checked: {checked}"));
    }
    lines.join("\n")
}

/// Format compact `STEP / LATEST_METRIC` cell for `list` and `ps`, appending
/// `/total_steps (pct%, ~ETA)` and `tok/s` when available on active Runs.
fn format_progress_metric_cell(row: &Value, max_width: usize) -> String {
    let step_num = get(row, "step").as_u64().or_else(|| {
        get(row, "step")
            .as_i64()
            .filter(|&s| s >= 0)
            .map(|s| s as u64)
    });
    let total_steps = get(row, "total_steps").as_u64().filter(|&t| t > 0);
    let elapsed = get(row, "elapsed_seconds").as_u64();
    let is_active = matches!(
        get(row, "state").as_str().unwrap_or(""),
        "RUNNING" | "STARTING" | "QUEUED" | "BUILDING" | "PREPARING_IMAGE" | "AWAITING_SUBMISSION"
    );
    let step_part = match (step_num, total_steps) {
        (Some(s), Some(tot)) if tot >= s => {
            let pct = (s.saturating_mul(100)) / tot;
            let eta = if is_active && s > 0 && tot > s {
                elapsed.filter(|&e| e >= 60).map(|e| {
                    let rem = (e as f64) * ((tot - s) as f64) / (s as f64);
                    format!(" ~{}", format_duration_short(Some(rem as u64)))
                })
            } else {
                None
            };
            format!("s={s}/{tot}({pct}%{})", eta.unwrap_or_default())
        }
        (Some(s), _) => format!("s={s}"),
        (None, _) => String::new(),
    };
    let tps_part = if is_active {
        get(row, "tok_per_sec")
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|tps| {
                if tps >= 1_000_000.0 {
                    format!("{:.2}M/s", tps / 1_000_000.0)
                } else if tps >= 1_000.0 {
                    format!("{:.0}k/s", tps / 1_000.0)
                } else {
                    format!("{:.0}/s", tps)
                }
            })
    } else {
        None
    };
    let m = get(row, "latest_metric");
    let m_str = if m.is_object() && m["name"].is_string() {
        let name = text(&m["name"], "");
        let val = fmt_metric_number(&m["value"]);
        Some(format!("{name}={val}"))
    } else {
        None
    };
    let mut parts = Vec::new();
    if !step_part.is_empty() {
        parts.push(step_part);
    }
    if let Some(tps) = tps_part {
        parts.push(tps);
    } else if let Some(ms) = m_str {
        parts.push(ms);
    }
    if parts.is_empty() {
        "-".into()
    } else {
        truncate_cell(&parts.join(" "), max_width)
    }
}

/// Compact multi-executor capacity table for `ml-exp backend [--refresh] e1 e2 e3 ...`.
pub fn backend_multi_table(results: &[Value]) -> String {
    let headers = vec![
        "EXECUTOR".to_owned(),
        "GPUS(FREE/TOT)".to_owned(),
        "SLOTS(8/4/2/1)".to_owned(),
        "SELF(GUAR|IDLE|CPU)".to_owned(),
        "Q".to_owned(),
        "STORAGE".to_owned(),
        "NOTE".to_owned(),
    ];
    let mut rows: Vec<Vec<String>> = Vec::with_capacity(results.len());
    for doc in results {
        let exec = text(get(doc, "executor_id"), "-");
        let status = text(get(doc, "status"), "");
        let data = get(doc, "data");
        if capacity_is_offline(doc) {
            let reason = if doc.pointer("/data/agent").is_some()
                || doc.pointer("/data/kind").and_then(Value::as_str) == Some("agent")
            {
                "no active agent session"
            } else {
                doc.pointer("/gateway_health/last_error")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("gateway unreachable")
            };
            rows.push(vec![
                exec,
                "OFFLINE".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                truncate_cell(&format!("OFFLINE ({reason})"), 42),
            ]);
            continue;
        }
        if status == "ERROR" || data.is_null() {
            let diag = truncate_cell(&text(get(doc, "diagnostic"), "unavailable"), 36);
            rows.push(vec![
                exec,
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                shared_storage_label(doc).unwrap_or_else(|| "-".into()),
                diag,
            ]);
            continue;
        }
        let is_slurm = matches!(get(data, "source").as_str(), Some("slurm" | "baremetal"))
            || get(data, "nodes").is_array();
        let computed_slurm = if is_slurm && get(data, "queue_summary").is_null() {
            serde_json::from_value::<ml_exp_core::slurm::AllocationSnapshot>(data.clone())
                .ok()
                .map(|snap| ml_exp_core::slurm::summarize_allocation(&snap))
        } else {
            None
        };
        let qs = computed_slurm
            .as_ref()
            .unwrap_or_else(|| get(data, "queue_summary"));
        let gpus_cell = if is_slurm {
            let free = qs["usable_gpus_free"]
                .as_u64()
                .or_else(|| get(data, "summary")["gpus_free"].as_u64());
            let total = data
                .pointer("/resources/gpus/total")
                .and_then(Value::as_u64)
                .or_else(|| get(data, "summary")["gpus_total"].as_u64());
            match (free, total) {
                (Some(f), Some(t)) => format!("{f}/{t}"),
                _ => "-".into(),
            }
        } else {
            let g = get(get(data, "resources"), "gpus");
            let free = qs["usable_gpus_free"]
                .as_u64()
                .or_else(|| g["unallocated"].as_u64());
            let total = g["total"].as_u64();
            match (free, total) {
                (Some(f), Some(t)) => format!("{f}/{t}"),
                _ => "-".into(),
            }
        };
        let slots_cell = if let Some(s) = qs.get("slots_by_gpus").and_then(Value::as_object) {
            format!(
                "{}/{}/{}/{}",
                s.get("8").and_then(Value::as_u64).unwrap_or(0),
                s.get("4").and_then(Value::as_u64).unwrap_or(0),
                s.get("2").and_then(Value::as_u64).unwrap_or(0),
                s.get("1").and_then(Value::as_u64).unwrap_or(0),
            )
        } else {
            "-".into()
        };
        let qos = &qs["slurm_qos"];
        let self_cell = if let (Some(used), Some(limit)) = (
            qos["personal_gpus_used"].as_u64(),
            qos["personal_gpu_limit"].as_u64(),
        ) {
            format!("{used}/{limit} QoS")
        } else if let Some(sq) = qs.get("self_quota").and_then(Value::as_object) {
            let gr = sq
                .get("guaranteed_running_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let gc = sq.get("guaranteed_cap_gpus").and_then(Value::as_u64);
            let g_part = match gc {
                Some(c) => format!("{gr}/{c}g"),
                None => format!("{gr}g"),
            };
            let ir = sq
                .get("idle_running_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let i_part = format!("{ir}i");
            let cr = sq.get("running_cpus").and_then(Value::as_u64);
            let cc = sq.get("cpu_cap").and_then(Value::as_u64);
            match (cr, cc) {
                (Some(u), Some(c)) => format!("{g_part}|{i_part}|{u}/{c}c"),
                (Some(u), None) if u > 0 => format!("{g_part}|{i_part}|{u}c"),
                _ => format!("{g_part}|{i_part}"),
            }
        } else {
            "-".into()
        };
        let q_cell = qs["queued_workloads"]
            .as_u64()
            .or_else(|| get(data, "pending_queue_entries").as_u64())
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".into());
        let cpfs_cell = if let Some(label) = shared_storage_label(doc) {
            label
        } else if let Some(avail) = get(get(data, "storage"), "fs_avail_bytes").as_u64() {
            const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
            const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
            if (avail as f64) >= TIB {
                format!("{:.1}T", avail as f64 / TIB)
            } else {
                format!("{:.0}G", avail as f64 / GIB)
            }
        } else {
            "-".into()
        };
        let hint = if let Some(ag) = get(data, "agent").as_object() {
            let sess = ag.get("session_count").and_then(Value::as_u64).unwrap_or(0);
            let max_s = ag.get("max_sessions").and_then(Value::as_u64).unwrap_or(1);
            let model = ag
                .get("gpu_models")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_str)
                .unwrap_or("agent");
            let dl = ag
                .get("min_seconds_until_deadline")
                .and_then(Value::as_u64)
                .map(|s| format!(" {}", format_duration_short(Some(s))))
                .unwrap_or_default();
            format!("{model} ({sess}/{max_s}s{dl})")
        } else if let (Some(standard), Some(preemptible)) = (
            qos["standard_gpus_allocated"].as_u64(),
            qos["preemptible_gpus_allocated"].as_u64(),
        ) {
            format!("{standard} standard, {preemptible} preemptible")
        } else {
            qs["dispatch_hint"]
                .as_str()
                .or_else(|| get(doc, "diagnostic").as_str())
                .unwrap_or("-")
                .to_owned()
        };
        rows.push(vec![
            exec,
            gpus_cell,
            slots_cell,
            self_cell,
            q_cell,
            cpfs_cell,
            truncate_cell(&hint, 42),
        ]);
    }
    fmt_table(&headers, &rows)
}

/// Render operator-registered read-only shared datasets across executors (`ml-exp data ls --shared`).
pub fn shared_datasets_table(executors_doc: &Value, filter_executor: Option<&str>) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for ex in get(executors_doc, "executors")
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        let eid = text(get(ex, "executor_id"), "-");
        if filter_executor.is_some_and(|want| want != eid) {
            continue;
        }
        for ds in ex
            .pointer("/capabilities/shared_datasets")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[])
        {
            rows.push(vec![
                eid.clone(),
                text(get(ds, "name"), "-"),
                text(get(ds, "path"), "-"),
                truncate_cell(&text(get(ds, "description"), "-"), 40),
            ]);
        }
    }
    if rows.is_empty() {
        return match filter_executor {
            Some(ex) => format!("No shared read-only datasets registered on executor `{ex}`."),
            None => "No shared read-only datasets registered on any executor.".into(),
        };
    }
    let headers = vec![
        "EXECUTOR".to_owned(),
        "DATASET".to_owned(),
        "PATH".to_owned(),
        "DESCRIPTION".to_owned(),
    ];
    format!(
        "Shared read-only datasets ({} entry/entries)\n{}",
        rows.len(),
        fmt_table(&headers, &rows)
    )
}

pub fn dataset_aliases(value: &Value) -> String {
    let project = text(get(value, "project"), "unknown");
    let Some(aliases) = get(value, "aliases").as_object() else {
        return format!("Project: {project} (0 aliases)");
    };
    if aliases.is_empty() {
        return format!("Project: {project} (0 aliases)");
    }
    let mut out = format!("Project: {project} ({} alias(es))", aliases.len());
    for (alias, asset) in aliases {
        out.push_str(&format!(
            "\n  @{} -> {}",
            truncate_cell(alias, 64),
            text(asset, "unknown")
        ));
    }
    out
}

pub fn dataset_list(value: &Value) -> String {
    let project = text(get(value, "project"), "unknown");
    let executor = text(get(value, "executor"), "-");
    let reverse_aliases: std::collections::BTreeMap<String, Vec<String>> = {
        let mut m: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        if let Some(obj) = get(value, "aliases").as_object() {
            for (alias, asset_val) in obj {
                if let Some(asset) = asset_val.as_str() {
                    m.entry(asset.to_owned())
                        .or_default()
                        .push(format!("@{alias}"));
                }
            }
        }
        m
    };
    let rows_arr = get(value, "datasets")
        .as_array()
        .or_else(|| get(value, "assets").as_array());
    let Some(items) = rows_arr else {
        return format!("Project: {project} · Executor: {executor} (0 datasets)");
    };
    if items.is_empty() {
        return format!("Project: {project} · Executor: {executor} (0 datasets)");
    }
    let headers = vec![
        "ALIAS".to_owned(),
        "ASSET_ID".to_owned(),
        "STATUS".to_owned(),
        "SIZE".to_owned(),
        "FILES".to_owned(),
    ];
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
        let asset = text(get(item, "asset_id"), "-");
        let alias_str = reverse_aliases
            .get(&asset)
            .map(|v| v.join(","))
            .unwrap_or_else(|| "-".into());
        let status = text(
            first(&[get(item, "status"), get(item, "delivery_status")]),
            "READY",
        );
        let size_val = first(&[
            get(item, "archive_bytes"),
            get(object(get(item, "definition")), "archive_bytes"),
        ]);
        let size = bytes(size_val).unwrap_or_else(|_| "-".into());
        let files = get(item, "file_count")
            .as_u64()
            .or_else(|| {
                get(object(get(item, "definition")), "files")
                    .as_array()
                    .map(|a| a.len() as u64)
            })
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".into());
        rows.push(vec![
            truncate_cell(&alias_str, 24),
            truncate_cell(&asset, 26),
            status,
            size,
            files,
        ]);
    }
    format!(
        "Project: {project} · Executor: {executor} ({} dataset(s))\n{}",
        items.len(),
        fmt_table(&headers, &rows)
    )
}

pub fn dataset_upload(value: &Value) -> String {
    let asset = text(get(value, "asset_id"), "unknown");
    let status = text(get(value, "status"), "UPLOADED");
    if let Some(alias) = get(value, "alias").as_str() {
        format!("Dataset {status}: {asset} (bound as @{alias} — use `--data name=@{alias}`)")
    } else {
        format!("Dataset {status}: {asset}")
    }
}

pub fn runtime_view(value: &Value) -> String {
    if let Some(lines) = get(value, "lines").as_array() {
        let body: Vec<String> = lines
            .iter()
            .filter_map(Value::as_str)
            .map(clean_log_line)
            .collect();
        if !body.is_empty() {
            return body.join("\n");
        }
    }
    if let Some(items) = get(value, "runtimes")
        .as_array()
        .or_else(|| value.as_array())
    {
        if items.is_empty() {
            return "0 runtime environments recorded.".into();
        }
        let headers = vec![
            "RUNTIME_ID".to_owned(),
            "STATUS".to_owned(),
            "EXECUTOR".to_owned(),
            "DOCKERFILE".to_owned(),
        ];
        let mut rows = Vec::new();
        for item in items {
            let id = truncate_cell(&text(get(item, "runtime_id"), "-"), 28);
            let status = text(get(item, "status"), "-");
            let def = object(get(item, "definition"));
            let ex = text(first(&[get(item, "executor"), get(def, "executor")]), "-");
            let df = text(
                first(&[get(item, "dockerfile"), get(def, "dockerfile")]),
                "Dockerfile",
            );
            rows.push(vec![id, status, ex, df]);
        }
        return fmt_table(&headers, &rows);
    }
    let id = text(get(value, "runtime_id"), "unknown");
    let status = text(get(value, "status"), "UNKNOWN");
    if value["image_reused"] == true {
        return format!("Runtime: {id} ({status}, verified PAI image reused)");
    }
    format!("Runtime: {id} ({status})")
}

pub fn update_summary(value: &Value) -> String {
    let ver = text(get(value, "version"), "unknown");
    let target = text(get(value, "target"), "");
    if get(value, "installed") == true {
        format!("Updated ml-exp to v{ver} ({target}).")
    } else if get(value, "up_to_date") == true
        || (!ver.is_empty() && ver == env!("CARGO_PKG_VERSION"))
    {
        format!("ml-exp is up to date (v{ver}, {target}).")
    } else {
        format!("Latest available release: v{ver} ({target}) — run `ml-exp update` to install.")
    }
}

/// Format an archive file listing (`ml-exp cat <RUN>` / `ml-exp state ls <RUN>`),
/// collapsing noisy cache trees (`cache/triton/*`, `__pycache__/*`, `wandb/*`) into
/// single summary lines unless `show_all` is true.
pub fn archive_file_list(project: &str, run: &str, listed: &Value, show_all: bool) -> String {
    fn noise_group(path: &str) -> Option<String> {
        let trimmed = path.trim_start_matches("./").trim_start_matches('/');
        let mut parts = trimmed.split('/');
        let first = parts.next()?;
        let second = parts.next();
        let is_noise = matches!(
            first,
            "cache" | ".cache" | "triton" | ".triton" | "__pycache__" | "wandb" | "tmp" | ".tmp"
        ) || second
            .is_some_and(|s| matches!(s, "triton" | ".triton" | "__pycache__"));
        if !is_noise {
            return None;
        }
        match second {
            Some(s) if parts.next().is_some() => Some(format!("{first}/{s}/")),
            _ => Some(format!("{first}/")),
        }
    }
    fn fmt_bytes(b: u64) -> String {
        if b >= 1024 * 1024 {
            format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0))
        } else if b >= 1024 {
            format!("{:.1} KiB", b as f64 / 1024.0)
        } else {
            format!("{b} B")
        }
    }

    let mut lines = vec![format!("Files in {project}/{run}:")];
    let Some(files) = listed["files"].as_array() else {
        lines.push("  (no files)".into());
        return lines.join("\n");
    };
    if files.is_empty() {
        lines.push("  (no files)".into());
        return lines.join("\n");
    }

    let mut collapsed: std::collections::BTreeMap<String, (usize, u64)> =
        std::collections::BTreeMap::new();
    let mut kept: Vec<(&str, u64)> = Vec::new();
    for f in files {
        let p = f["path"].as_str().unwrap_or("-");
        let bytes = f["bytes"].as_u64().unwrap_or(0);
        if !show_all {
            if let Some(group) = noise_group(p) {
                let entry = collapsed.entry(group).or_insert((0, 0));
                entry.0 += 1;
                entry.1 = entry.1.saturating_add(bytes);
                continue;
            }
        }
        kept.push((p, bytes));
    }

    for (p, bytes) in &kept {
        lines.push(format!("  {p:<48} {:>10}", fmt_bytes(*bytes)));
    }
    for (group, (count, total_bytes)) in &collapsed {
        lines.push(format!(
            "  {group:<48} ({count} files, {} — pass --all to expand)",
            fmt_bytes(*total_bytes)
        ));
    }
    lines.join("\n")
}

pub fn preflight_summary(value: &Value) -> String {
    let mut lines = vec![format!(
        "Preflight: {} ({}/{})",
        text(get(value, "preflight"), "OK"),
        text(get(value, "project"), "-"),
        text(get(value, "run_id"), "-")
    )];
    if let Some(hint) = value["metrics_hint"].as_str() {
        lines.push(hint.to_owned());
    }
    let gpus = get(value, "gpus").as_u64().unwrap_or(0);
    let cpus = get(value, "cpus").as_u64().unwrap_or(0);
    let mem = get(value, "memory_gb").as_u64().unwrap_or(0);
    let wall = format_duration_short(get(value, "walltime_seconds").as_u64());
    let alloc = get(value, "allocation")
        .as_str()
        .map(|a| format!(" · allocation {a}"))
        .unwrap_or_default();
    lines.push(format!(
        "Executor: {} ({gpus} GPU, {cpus} CPU, {mem} GiB, time {wall}{alloc})",
        text(get(value, "executor"), "-")
    ));
    if let Some(img) = get(value, "base_image").as_str() {
        if get(value, "dockerfile").is_null() {
            lines.push(format!("Image: prebuilt ({img})"));
        } else {
            lines.push(format!(
                "Image: {} (base {img})",
                text(get(value, "dockerfile"), "Dockerfile")
            ));
        }
    }
    if let Some(data) = get(value, "data").as_array().filter(|a| !a.is_empty()) {
        let names: Vec<String> = data
            .iter()
            .filter_map(|d| {
                Some(format!(
                    "{}={}",
                    d["name"].as_str()?,
                    d["asset_id"].as_str()?
                ))
            })
            .collect();
        if !names.is_empty() {
            lines.push(format!("Data: {}", names.join(", ")));
        }
    }
    if let Some(shared) = get(value, "shared_datasets")
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let items: Vec<String> = shared
            .iter()
            .filter_map(|d| {
                let name = d["name"].as_str()?;
                if d["available"] == true {
                    Some(format!(
                        "{name}={} -> ./data/{name} (OK)",
                        d["path"].as_str().unwrap_or("-")
                    ))
                } else {
                    Some(format!("{name} (MISSING)"))
                }
            })
            .collect();
        if !items.is_empty() {
            lines.push(format!("Shared Data: {}", items.join(", ")));
        }
    }
    if let Some(rf) = get(value, "resume_from").as_object() {
        let run_id = rf.get("run_id").and_then(Value::as_str).unwrap_or("-");
        let cid = rf
            .get("checkpoint_id")
            .and_then(Value::as_str)
            .unwrap_or("-");
        let short_cid = if cid.len() > 24 {
            format!("{}…", &cid[..24])
        } else {
            cid.to_owned()
        };
        let step_part = rf
            .get("step")
            .and_then(Value::as_u64)
            .map(|s| format!("step {s}, "))
            .unwrap_or_default();
        let cross = rf
            .get("cross_executor")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let src = rf
            .get("source_executor")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let dst = rf
            .get("target_executor")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let oss = rf
            .get("oss_archived")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mode = if cross {
            if oss {
                format!("cross-executor {src} -> {dst} via OSS archive: OK")
            } else {
                format!("cross-executor {src} -> {dst}: NOT archived in OSS")
            }
        } else if oss {
            format!("same-executor {dst}, OSS archived: yes")
        } else {
            format!("same-executor {dst}, local storage")
        };
        lines.push(format!("Resume: {run_id}:{short_cid} ({step_part}{mode})"));
    }
    if let Some(cmd) = get(value, "resolved_command")
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let argv: Vec<&str> = cmd.iter().filter_map(Value::as_str).collect();
        if !argv.is_empty() {
            lines.push(format!("Command: {}", argv.join(" ")));
        }
    }
    if let Some(expanded) = get(value, "expanded_runs")
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let runs: Vec<&str> = expanded.iter().filter_map(Value::as_str).collect();
        let delivery = get(value, "seed_delivery")
            .as_str()
            .map(|d| format!(" ({d})"))
            .unwrap_or_default();
        lines.push(format!("Expanded Runs: {}{delivery}", runs.join(", ")));
    }
    if let Some(message) = get(value, "backfill_hint").as_str() {
        lines.push(message.to_owned());
    }
    if let Some(warnings) = get(value, "warnings").as_array().filter(|a| !a.is_empty()) {
        for w in warnings {
            if let Some(msg) = w.as_str() {
                lines.push(format!("Warning: {msg}"));
            }
        }
    }
    if let Some(backend) = value.get("backend").filter(|v| v.is_object()) {
        lines.push(backend_details(
            backend,
            !value["backfill_hint"].is_string(),
        ));
    }
    lines.join("\n")
}

pub fn wait_summary(value: &Value) -> String {
    let status = text(get(value, "status"), "UNKNOWN");
    let until = text(get(value, "until"), "terminal");
    let elapsed = format_duration_short(get(value, "elapsed_seconds").as_u64());
    let mut lines = vec![format!("Wait: {status} (until {until}, elapsed {elapsed})")];
    if let Some(runs) = get(value, "runs").as_array() {
        for r in runs {
            let run_id = text(get(r, "run_id"), "-");
            let state = text(get(r, "state"), "UNKNOWN");
            let outcome = text(get(r, "outcome"), "-");
            let step = get(r, "step")
                .as_i64()
                .map(|s| format!(" · step {s}"))
                .unwrap_or_default();
            lines.push(format!("  {run_id}: {outcome} ({state}{step})"));
        }
    }
    lines.join("\n")
}

/// Simple `*` / `?` glob matcher for multi-run `ml-exp status "prefix-*"`.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Strip null/NOT_OBSERVED/UNKNOWN boilerplate and long 64-char sha256 identity hashes
/// from `ml-exp status --json` (~80% smaller for Agent contexts; full JSON stays in `--verbose-json`).
pub fn compact_status_json(value: &Value) -> Value {
    fn prune(v: &Value) -> Option<Value> {
        match v {
            Value::Null => None,
            Value::String(s) if s == "NOT_OBSERVED" || s == "UNKNOWN" => None,
            Value::Object(map) => {
                let mut out = serde_json::Map::new();
                for (k, val) in map {
                    if matches!(
                        k.as_str(),
                        "identity"
                            | "stale"
                            | "observed_at"
                            | "metric_record"
                            | "protocol_id"
                            | "environment_source_id"
                            | "runtime_id"
                            | "image_id"
                            | "source_id"
                            | "config_sha256"
                    ) {
                        continue;
                    }
                    if let Some(kept) = prune(val) {
                        out.insert(k.clone(), kept);
                    }
                }
                if out.is_empty() {
                    None
                } else {
                    Some(Value::Object(out))
                }
            }
            Value::Array(arr) => {
                if arr.is_empty() {
                    None
                } else {
                    Some(Value::Array(arr.clone()))
                }
            }
            other => Some(other.clone()),
        }
    }
    prune(value).unwrap_or_else(|| serde_json::json!({}))
}

/// Compact 1-line-per-run aligned table for multi-run / glob `ml-exp status`.
pub fn compact_status_table(statuses: &[Value]) -> String {
    compact_status_table_with_options(statuses, false)
}

pub fn compact_status_table_with_options(statuses: &[Value], wide: bool) -> String {
    if statuses.is_empty() {
        return "No matching Runs.".into();
    }
    let headers = vec![
        "RUN".to_owned(),
        "STATE".to_owned(),
        "GPU".to_owned(),
        "STEP".to_owned(),
        "METRIC".to_owned(),
        "TIMING".to_owned(),
        "INVALID".to_owned(),
        "W&B".to_owned(),
        "MLFLOW".to_owned(),
    ];
    let raw_run_ids: Vec<String> = statuses
        .iter()
        .map(|val| text(get(val, "run_id"), "-"))
        .collect();
    let display_run_ids = smart_truncate_ids(&raw_run_ids, if wide { 0 } else { 36 });
    let mut rows = Vec::with_capacity(statuses.len());
    for (val, run_id) in statuses.iter().zip(display_run_ids) {
        let state = displayed_status(val, "UNKNOWN");
        let gpu = val
            .get("shape")
            .and_then(|s| s.get("gpus"))
            .and_then(Value::as_u64)
            .map(|g| {
                let alloc = val["shape"]["allocation"].as_str();
                match alloc {
                    Some(a) => format!("{g}({a})"),
                    None => g.to_string(),
                }
            })
            .unwrap_or_else(|| "-".into());
        let step = val
            .pointer("/model/step")
            .filter(|s| s.is_number())
            .map(Value::to_string)
            .unwrap_or_else(|| "-".into());
        let metric = val
            .pointer("/model/last_metric")
            .filter(|m| m.is_object() && m["name"].is_string())
            .map(|m| {
                truncate_cell(
                    &format!(
                        "{}={}",
                        m["name"].as_str().unwrap_or(""),
                        fmt_metric_number(&m["value"])
                    ),
                    24,
                )
            })
            .unwrap_or_else(|| "-".into());
        let timing = val
            .get("timing")
            .filter(|t| t.is_object())
            .map(|t| {
                let r = t.get("running_seconds").and_then(Value::as_u64);
                let rem = t.get("remaining_seconds").and_then(Value::as_u64);
                let q = t.get("queued_seconds").and_then(Value::as_u64);
                match (r, rem, q) {
                    (Some(ran), Some(left), _) => format!(
                        "{}/{} left",
                        format_duration_short(Some(ran)),
                        format_duration_short(Some(left))
                    ),
                    (Some(ran), None, _) => format_duration_short(Some(ran)),
                    (None, _, Some(queued)) => format!("q {}", format_duration_short(Some(queued))),
                    _ => "-".into(),
                }
            })
            .unwrap_or_else(|| "-".into());
        let tracking = &val["tracking"];
        let provider = |key: &str| {
            text(
                &tracking[key]["status"],
                tracking["status"].as_str().unwrap_or("-"),
            )
        };
        let warning = progress_warning(state, &val["metrics"]["progress"]);
        let state = warning.map_or_else(|| state.to_owned(), |w| format!("{state} WARNING: {w}"));
        rows.push(vec![
            run_id,
            state,
            gpu,
            step,
            metric,
            timing,
            text(&val["metrics"]["invalid"], "-"),
            provider("wandb"),
            provider("mlflow"),
        ]);
    }
    let mut table = fmt_table(&headers, &rows);
    for val in statuses {
        if let Some(code) = val["training"]["diagnostic"].as_str() {
            let reason = val["scheduler"]["reason"].as_str().unwrap_or("");
            use std::fmt::Write;
            let _ = write!(
                table,
                "\n{}  {code} {reason}",
                text(get(val, "run_id"), "-")
            );
        }
    }
    table
}

fn shell_quote_arg(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@,+".contains(&b))
    {
        return arg.to_owned();
    }
    format!("'{}'", arg.replace('\'', "'\\''"))
}

fn fmt_human_walltime(secs: u64) -> String {
    if secs == 0 {
        return "0s".into();
    }
    if secs % 3600 == 0 {
        format!("{}h", secs / 3600)
    } else if secs % 60 == 0 {
        format!("{}m", secs / 60)
    } else {
        format!("{secs}s")
    }
}

/// Extract a structured submission specification and copy-pasteable reproduction command
/// from `status_doc` (`status::observe`) + `run_doc` (`GET /api/runs/{project}/{run}`).
pub fn run_spec_structured(status_doc: &Value, run_doc: &Value) -> Value {
    let meta = run_doc
        .pointer("/manifest/metadata")
        .filter(|v| v.is_object())
        .unwrap_or(run_doc);
    let project = status_doc["project"]
        .as_str()
        .or_else(|| run_doc["project"].as_str())
        .or_else(|| meta["project"].as_str())
        .unwrap_or("-");
    let run_id = status_doc["run_id"]
        .as_str()
        .or_else(|| run_doc["run_id"].as_str())
        .or_else(|| meta["run_id"].as_str())
        .unwrap_or("-");
    let attempt_id = status_doc["attempt_id"]
        .as_str()
        .or_else(|| run_doc["current_attempt_id"].as_str())
        .unwrap_or("attempt-001");
    let state = status_doc
        .pointer("/scheduler/state")
        .and_then(Value::as_str)
        .or_else(|| run_doc["scheduler_state"].as_str())
        .unwrap_or("UNKNOWN");
    let created_at = meta["created_at"].as_str();
    let group = meta["group"]
        .as_str()
        .or_else(|| run_doc["campaign"].as_str());
    let executor = meta
        .pointer("/backend/executor")
        .and_then(Value::as_str)
        .or_else(|| {
            status_doc
                .pointer("/scheduler/backend")
                .and_then(Value::as_str)
        })
        .unwrap_or("-");
    let gpus = meta.pointer("/resources/gpus").and_then(Value::as_u64);
    let cpus = meta.pointer("/resources/cpus").and_then(Value::as_u64);
    let memory_gb = meta.pointer("/resources/memory_gb").and_then(Value::as_u64);
    let walltime_seconds = meta
        .pointer("/native_cloud/walltime_seconds")
        .and_then(Value::as_u64)
        .or_else(|| meta["walltime_seconds"].as_u64());
    let allocation = meta
        .pointer("/native_cloud/scheduling/allocation")
        .and_then(Value::as_str);
    let priority = meta
        .pointer("/native_cloud/scheduling/priority")
        .and_then(Value::as_u64);
    let seed = meta["seed"].as_i64();
    let torchrun = meta
        .pointer("/native_cloud/torchrun")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let code_source_id = meta["code_source_id"].as_str().or_else(|| {
        meta.pointer("/evaluation/protocol/code_source_id")
            .and_then(Value::as_str)
    });
    let base_source_id = meta["source_id"].as_str();
    let runtime_id = meta
        .pointer("/container/runtime_id")
        .and_then(Value::as_str);
    let image_id = meta["image_id"].as_str();
    let checkpoint_glob = meta
        .pointer("/native_cloud/checkpoint_glob")
        .and_then(Value::as_str);
    let checkpoint_archive_mode = meta
        .pointer("/native_cloud/checkpoint_archive_mode")
        .and_then(Value::as_str);

    let command: Vec<String> = meta["command"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let cli_overrides: Vec<String> = command
        .iter()
        .skip(1)
        .filter(|arg| {
            !arg.starts_with('-')
                && arg.contains('=')
                && !arg.starts_with("http://")
                && !arg.starts_with("https://")
        })
        .cloned()
        .collect();

    let datasets: Vec<(String, String)> = meta
        .pointer("/evaluation/protocol/data")
        .and_then(Value::as_array)
        .or_else(|| meta["native_datasets"].as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|d| {
                    let name = d["name"].as_str()?;
                    let asset = d["asset_id"].as_str().unwrap_or("-");
                    Some((name.to_owned(), asset.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default();

    let shared_datasets: Vec<String> = meta
        .pointer("/evaluation/protocol/shared_datasets")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .or_else(|| {
            meta.pointer("/native_cloud/shared_datasets")
                .and_then(Value::as_object)
                .map(|m| m.keys().cloned().collect())
        })
        .unwrap_or_default();

    let resume_from = meta.get("resume_from").filter(|v| v.is_object()).map(|r| {
        let rr = r["run_id"].as_str().unwrap_or("?");
        match r["checkpoint_id"].as_str() {
            Some(cid) => format!("{rr}:{cid}"),
            None => rr.to_owned(),
        }
    });

    let mut user_env = serde_json::Map::new();
    if let Some(env_obj) = meta["env"].as_object() {
        for (k, v) in env_obj {
            if matches!(
                k.as_str(),
                "SOURCE_DIR" | "PYTHONDONTWRITEBYTECODE" | "ML_EXP_AGENT_PATH_PREPEND"
            ) {
                continue;
            }
            user_env.insert(k.clone(), v.clone());
        }
    }

    // Synthesize copy-pasteable `ml-exp submit` reproduction command.
    let mut repro = vec![
        "ml-exp".to_owned(),
        "submit".to_owned(),
        shell_quote_arg(&format!("{run_id}-repro")),
        "--project".to_owned(),
        shell_quote_arg(project),
        "--executor".to_owned(),
        shell_quote_arg(executor),
    ];
    if let Some(g) = gpus {
        repro.push("--gpus".into());
        repro.push(g.to_string());
    }
    if let Some(c) = cpus {
        repro.push("--cpus".into());
        repro.push(c.to_string());
    }
    if let Some(m) = memory_gb {
        repro.push("--memory".into());
        repro.push(m.to_string());
    }
    if let Some(w) = walltime_seconds {
        repro.push("--time".into());
        repro.push(fmt_human_walltime(w));
    }
    if let Some(alloc) = allocation {
        repro.push("--allocation".into());
        repro.push(shell_quote_arg(alloc));
    }
    if let Some(grp) = group {
        if grp != format!("run-{run_id}") {
            repro.push("--group".into());
            repro.push(shell_quote_arg(grp));
        }
    }
    if let Some(s) = seed.filter(|&s| s != 0) {
        repro.push("--seed".into());
        repro.push(s.to_string());
    }
    if torchrun {
        repro.push("--torchrun".into());
    }
    if let Some(glob) = checkpoint_glob {
        repro.push("--checkpoint-glob".into());
        repro.push(shell_quote_arg(glob));
    }
    if let Some(cam) = checkpoint_archive_mode {
        repro.push("--checkpoint-archive".into());
        repro.push(shell_quote_arg(cam));
    }
    for (name, asset) in &datasets {
        repro.push("--data".into());
        repro.push(shell_quote_arg(&format!("{name}={asset}")));
    }
    for sd in &shared_datasets {
        repro.push("--shared-data".into());
        repro.push(shell_quote_arg(sd));
    }
    if let Some(rf) = &resume_from {
        repro.push("--resume-from".into());
        repro.push(shell_quote_arg(rf));
    }
    for (k, v) in &user_env {
        if let Some(vs) = v.as_str() {
            repro.push("--env".into());
            repro.push(shell_quote_arg(&format!("{k}={vs}")));
        }
    }
    if !command.is_empty() {
        repro.push("--".into());
        for arg in &command {
            repro.push(shell_quote_arg(arg));
        }
    }
    let reproduce_command = repro.join(" ");

    json!({
        "project": project,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "state": state,
        "created_at": created_at,
        "group": group,
        "executor": executor,
        "resources": {
            "gpus": gpus,
            "cpus": cpus,
            "memory_gb": memory_gb,
            "walltime_seconds": walltime_seconds,
            "allocation": allocation,
            "priority": priority,
        },
        "source": {
            "code_source_id": code_source_id,
            "base_source_id": base_source_id,
            "runtime_id": runtime_id,
            "image_id": image_id,
        },
        "seed": seed,
        "torchrun": torchrun,
        "checkpoint_glob": checkpoint_glob,
        "checkpoint_archive": checkpoint_archive_mode,
        "datasets": datasets.iter().map(|(n, a)| json!({"name": n, "asset_id": a})).collect::<Vec<_>>(),
        "shared_datasets": shared_datasets,
        "resume_from": resume_from,
        "env": user_env,
        "command": command,
        "overrides": cli_overrides,
        "reproduce_command": reproduce_command,
    })
}

pub fn format_run_spec(spec: &Value) -> String {
    let project = spec["project"].as_str().unwrap_or("-");
    let run_id = spec["run_id"].as_str().unwrap_or("-");
    let attempt_id = spec["attempt_id"].as_str().unwrap_or("-");
    let state = spec["state"].as_str().unwrap_or("UNKNOWN");
    let executor = spec["executor"].as_str().unwrap_or("-");
    let mut lines = vec![format!(
        "Run: {project}/{run_id} ({attempt_id})  [State: {state}]"
    )];
    if let Some(ts) = spec["created_at"].as_str() {
        let grp = spec["group"]
            .as_str()
            .map(|g| format!("  group={g}"))
            .unwrap_or_default();
        lines.push(format!("Created:   {ts}{grp}"));
    }
    let gpus = spec.pointer("/resources/gpus").and_then(Value::as_u64);
    let cpus = spec.pointer("/resources/cpus").and_then(Value::as_u64);
    let mem = spec.pointer("/resources/memory_gb").and_then(Value::as_u64);
    let wall = spec
        .pointer("/resources/walltime_seconds")
        .and_then(Value::as_u64);
    let alloc = spec
        .pointer("/resources/allocation")
        .and_then(Value::as_str);
    let mut res_parts = vec![format!("executor={executor}")];
    if let Some(g) = gpus {
        res_parts.push(format!("gpus={g}"));
    }
    if let Some(c) = cpus {
        res_parts.push(format!("cpus={c}"));
    }
    if let Some(m) = mem {
        res_parts.push(format!("memory={m}G"));
    }
    if let Some(w) = wall {
        res_parts.push(format!("time={}", fmt_human_walltime(w)));
    }
    if let Some(a) = alloc {
        res_parts.push(format!("allocation={a}"));
    }
    lines.push(format!("Resources: {}", res_parts.join("  ")));

    let code_src = spec
        .pointer("/source/code_source_id")
        .and_then(Value::as_str)
        .or_else(|| {
            spec.pointer("/source/base_source_id")
                .and_then(Value::as_str)
        });
    let rt = spec.pointer("/source/runtime_id").and_then(Value::as_str);
    let img = spec.pointer("/source/image_id").and_then(Value::as_str);
    if code_src.is_some() || rt.is_some() {
        lines.push(format!(
            "Code/Env:  source={}  runtime={}",
            code_src.unwrap_or("-"),
            rt.unwrap_or("-")
        ));
    }
    if let Some(image) = img {
        lines.push(format!("Image:     {image}"));
    }
    if let Some(rf) = spec["resume_from"].as_str() {
        lines.push(format!("Lineage:   resume_from={rf}"));
    }
    let mut ds_items = Vec::new();
    if let Some(arr) = spec["datasets"].as_array() {
        for d in arr {
            if let (Some(n), Some(a)) = (d["name"].as_str(), d["asset_id"].as_str()) {
                ds_items.push(format!("{n}={a}"));
            }
        }
    }
    if let Some(arr) = spec["shared_datasets"].as_array() {
        for s in arr.iter().filter_map(Value::as_str) {
            ds_items.push(format!("shared:{s}"));
        }
    }
    if !ds_items.is_empty() {
        lines.push(format!("Datasets:  {}", ds_items.join(", ")));
    }
    if let Some(glob) = spec["checkpoint_glob"].as_str() {
        let cam = spec["checkpoint_archive"].as_str().unwrap_or("all");
        lines.push(format!("Ckpts:     glob={glob}  archive={cam}"));
    }
    if let Some(env_obj) = spec["env"].as_object().filter(|m| !m.is_empty()) {
        let kvs: Vec<String> = env_obj
            .iter()
            .map(|(k, v)| format!("{k}={}", v.as_str().unwrap_or("?")))
            .collect();
        lines.push(format!("Env:       {}", kvs.join("  ")));
    }
    if let Some(ovs) = spec["overrides"].as_array().filter(|a| !a.is_empty()) {
        let list: Vec<&str> = ovs.iter().filter_map(Value::as_str).collect();
        lines.push(format!("Overrides: {}", list.join(" ")));
    }
    if let Some(cmd) = spec["command"].as_array().filter(|a| !a.is_empty()) {
        let joined: Vec<String> = cmd
            .iter()
            .filter_map(Value::as_str)
            .map(shell_quote_arg)
            .collect();
        let prefix = if spec["torchrun"].as_bool() == Some(true) {
            "[torchrun] "
        } else {
            ""
        };
        lines.push(format!("Command:   {prefix}{}", joined.join(" ")));
    }
    if let Some(repro) = spec["reproduce_command"].as_str() {
        lines.push(format!("\nReproduce:\n  {repro}"));
    }
    lines.join("\n")
}

#[cfg(test)]
mod run_spec_tests {
    use super::*;

    #[test]
    fn extracts_and_formats_reproducible_submission_spec() {
        let status_doc = json!({
            "project": "pc-rgdn-clean",
            "run_id": "recon-v2-m16",
            "attempt_id": "attempt-001",
            "scheduler": { "state": "RUNNING", "backend": "local-5090" }
        });
        let run_doc = json!({
            "project": "pc-rgdn-clean",
            "run_id": "recon-v2-m16",
            "manifest": {
                "metadata": {
                    "created_at": "2026-12-11T02:00:00Z",
                    "group": "recon-v2",
                    "seed": 42,
                    "code_source_id": "source.2ecf8df35ba8a",
                    "image_id": "agent/rgdn@sha256:abc",
                    "backend": { "executor": "local-5090" },
                    "container": { "runtime_id": "runtime.123" },
                    "resources": { "gpus": 1, "cpus": 8, "memory_gb": 32 },
                    "command": ["python", "train.py", "model.m=16", "lr=3e-4"],
                    "env": { "WANDB_MODE": "online", "SOURCE_DIR": "/internal" },
                    "native_cloud": {
                        "walltime_seconds": 14400,
                        "torchrun": true,
                        "checkpoint_glob": "work/ckpt/step_*.pt",
                        "checkpoint_archive_mode": "off",
                        "shared_datasets": { "fineweb_500m": "/data/fw" }
                    }
                }
            }
        });
        let spec = run_spec_structured(&status_doc, &run_doc);
        assert_eq!(spec["overrides"], json!(["model.m=16", "lr=3e-4"]));
        assert!(spec["env"].get("SOURCE_DIR").is_none());
        let text = format_run_spec(&spec);
        assert!(text.contains("source.2ecf8df35ba8a"), "{text}");
        assert!(text.contains("--checkpoint-archive off"), "{text}");
        assert!(text.contains("--shared-data fineweb_500m"), "{text}");
        assert!(
            text.contains("-- python train.py model.m=16 lr=3e-4"),
            "{text}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sdk_format_warning_explains_possible_overwrite_even_with_valid_records() {
        let render = |records: u64, reason: &str| {
            metric_health_lines(&json!({"metrics": {
                "records": records, "invalid": 2,
                "issues": [{"name": "metrics.jsonl", "reason": reason, "count": 2}]
            }}))
        };
        for records in [0, 3] {
            let lines = render(records, "ML_EXP_SDK_REQUIRED");
            assert_eq!(lines[0], format!("Metrics: {records} records · 2 invalid"));
            assert_eq!(
                lines[1],
                "  WARNING metrics.jsonl  ML_EXP_SDK_REQUIRED (×2)"
            );
            let advice = lines[2..].join(" ");
            assert!(advice.contains("overwrote $OUTPUT_DIR/metrics.jsonl"));
            assert!(advice.contains("history.jsonl"));
            assert!(advice.contains("ml_exp.log()"));
        }
        let malformed = render(0, "INVALID_METRIC_JSONL");
        assert_eq!(malformed.len(), 2);
        assert!(malformed[1].contains("INVALID_METRIC_JSONL"));
    }

    #[test]
    fn bidi_overrides_and_other_unsafe_characters_are_refused_for_the_terminal() {
        for c in [
            '\u{202a}',
            '\u{202b}',
            '\u{202c}',
            '\u{202d}',
            '\u{202e}',
            '\u{2066}',
            '\u{2067}',
            '\u{2068}',
            '\u{2069}',
            '\u{200b}',
            '\u{200f}',
            '\u{ad}',
            '\u{feff}',
            '\u{e0041}',
            '\u{e000}',
            '\u{f0000}',
            '\u{10fffd}',
            '\n',
            '\t',
            '\u{1b}',
            '\u{7f}',
            '\u{85}',
            '\u{a0}',
            '\u{2003}',
            '\u{2028}',
            '\u{2029}',
            '\u{3000}',
        ] {
            assert!(!terminal_safe(c), "{:x}", u32::from(c));
            let word = format!("rm{c}file");
            assert_eq!(command(&json!(["run", word])), None);
            assert_eq!(text(&json!(word), "default"), "rm file");
        }
        for c in [' ', 'a', '~', 'é', '训', '😀', '\u{378}'] {
            assert!(terminal_safe(c), "{:x}", u32::from(c));
        }
        assert_eq!(
            command(&json!(["run", "训练 😀"])).unwrap(),
            "run '训练 😀'"
        );
    }

    #[test]
    fn draining_pool_and_waiting_job_show_the_server_claim_requirement() {
        let reason =
            "agent executor is draining; training claims require ml-exp-worker-rs >= 0.39.0";
        let detail = backend_summary(&json!({
            "executor_id":"pool","status":"DRAINING","availability":"available",
            "data":{"kind":"agent","agent":{"online":true,"draining":true,
                "session_count":1,"free_gpus":2,"total_gpus":2,"running_jobs":0,
                "queued_jobs":1,"claim_blocker":reason}}
        }));
        assert!(
            detail.contains(&format!("Training blocked: {reason}")),
            "{detail}"
        );
        let catalogue = backend_summary(&json!({"executors":[{
            "executor_id":"pool","kind":"agent","health":{"status":"DRAINING"},
            "capabilities":{"agent":{"claim_blocker":reason}}
        }]}));
        assert!(catalogue.contains(reason), "{catalogue}");
        let status = status_summary(&json!({
            "project":"demo","run_id":"trial","scheduler":{"state":"QUEUED"},
            "queue":{"code":"AGENT_DRAINING","reason":reason,"position":1}
        }))
        .unwrap();
        assert!(status.contains(&format!("Waiting: {reason}")), "{status}");
    }

    #[test]
    fn a_startup_failure_is_one_line_in_status_and_diagnose() {
        let failure = json!({"message":"managed launch storage failed at crates/worker/src/cloud.rs:123: denied\nnext","received_at":"2026-11-07T00:00:00Z"});
        let expected = "Startup failure: managed launch storage failed at crates/worker/src/cloud.rs:123: denied next (reported 2026-11-07T00:00:00Z)";
        let status = status_summary(&json!({"project":"p","run_id":"r","attempt_id":"attempt-001","startup_failure":failure})).unwrap();
        assert!(status.lines().any(|line| line == expected), "{status}");
        let diagnose = provider_diagnostics(
            &json!({"project":"p","run_id":"r","attempt_id":"attempt-001",
            "backend":"pai-dlc","diagnostic":"NO_PROVIDER_JOB_RECORDED","startup_failure":failure}),
        );
        assert!(diagnose.lines().any(|line| line == expected), "{diagnose}");
        assert!(diagnose.contains("Provider not read"));
        for absent in [json!(null), json!({}), json!({"message":""}), json!("text")] {
            assert!(startup_failure_line(&absent).is_none());
        }
        assert!(
            !status_summary(&json!({"project":"p","run_id":"r"}))
                .unwrap()
                .contains("Startup failure")
        );
    }

    #[test]
    fn stage_line_compares_a_phase_by_its_canonical_bytes() {
        let worker = json!({"phase":"TRAINING"});
        assert!(stage_line(&json!("TRAINING"), &worker).contains("not a heartbeat"));
        assert!(!stage_line(&json!("OTHER"), &worker).contains("not a heartbeat"));
        let numeric = json!({"phase":1});
        assert!(stage_line(&json!(1), &numeric).contains("not a heartbeat"));
        assert!(!stage_line(&json!(1.0), &numeric).contains("not a heartbeat"));
    }

    #[test]
    fn logs_and_run_list_render_plain_text_and_filter_substrings() {
        let mut payload = json!({
            "streams": {
                "stdout": { "lines": ["step 1 loss=4.2", "step 2 val/loss=3.1", "step 3 val/loss=2.8"] },
                "stderr": { "lines": ["warn 1"] }
            }
        });
        filter_logs(&mut payload, "val/loss", 1);
        assert_eq!(logs(&payload, "both"), "step 3 val/loss=2.8");

        let list = json!({
            "project": "r-gdn",
            "total_matched": 2,
            "runs": [
                {
                    "run_id": "rgdn-s0",
                    "state": "RUNNING",
                    "gpus": 4,
                    "allocation": "allow_idle",
                    "step": 1200,
                    "latest_metric": { "name": "val/loss", "value": 2.75 },
                    "elapsed_seconds": 3720,
                    "queue_reason": "Running"
                }
            ]
        });
        let rendered = run_list(&list);
        assert!(rendered.contains("Project: r-gdn (showing 1 of 2)"));
        assert!(rendered.contains("4(allow_idle)"));
        assert!(rendered.contains("s=1200 val/loss=2.7500"));
        assert!(rendered.contains("1h02m"));
    }

    #[test]
    fn slurm_backend_summary_shows_usable_slots_fragmentation_and_drained_nodes() {
        let raw = concat!(
            "NodeName=gpu01 Partitions=h200 CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
            "NodeName=gpu02 Partitions=h200 CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
            "NodeName=gpu03 Partitions=h200 CfgTRES=cpu=64,gres/gpu=8 AllocTRES= CPUTot=64 CPUAlloc=0 RealMemory=512000 AllocMem=0 State=IDLE+DRAIN\n",
            "\nML_EXPD_QUEUE\n2001\n2002\n2003\n"
        );
        let snap = ml_exp_core::slurm::parse_allocation(raw, "h200").unwrap();
        let mut data = serde_json::to_value(&snap).unwrap();
        data["source"] = json!("slurm");
        data["partition"] = json!("h200");
        data["queue_summary"] = ml_exp_core::slurm::summarize_allocation(&snap);
        let rendered = backend_summary(&json!({
            "executor_id": "wyd-h200",
            "status": "OBSERVED",
            "data": data,
            "observed_at": "2026-12-01T12:00:00Z"
        }));
        assert!(
            rendered.contains("Backend: wyd-h200 (OBSERVED · partition h200)"),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "Usable GPUs: 8 free / 24 total (8 allocated, 8 on 1 unavailable node(s))"
            ),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "Slots Now: 8-GPU: 0 (fragmented, max 4/node) · 4-GPU: 2 · 2-GPU: 4 · 1-GPU: 8"
            ),
            "{rendered}"
        );
        assert!(
            rendered.contains("Free Nodes: gpu01(MIXED 4/8g), gpu02(MIXED 4/8g) [unavailable: gpu03(IDLE+DRAIN 8/8g)]"),
            "{rendered}"
        );
        assert!(
            rendered.contains("Queue Insight: 3 pending in partition; 8-GPU contiguous: 0"),
            "{rendered}"
        );
    }

    #[test]
    fn pai_backend_summary_renders_two_layer_quota_and_per_node_slots() {
        let dequeued = json!({
            "Workloads": [
                {"WorkloadId": "dlc-mine-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "3"}},
                {"WorkloadId": "dlc-other-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": true, "Resource": {"GPU": "4"}}
            ]
        });
        let enqueued = json!({
            "Workloads": [
                {"WorkloadId": "dlc-mine-q", "Status": "Enqueued", "WorkloadStatus": "Queuing", "UserId": "u1", "Resource": {"GPU": "1"}, "Code": "CheckSelfQuotaFailed", "Reason": "GuaranteedCheckSelfFail"}
            ]
        });
        let nodes = json!({
            "Nodes": [
                {"NodeName": "rg-node0", "NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "7"},
                {"NodeName": "rg-node1", "NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "8"}
            ]
        });
        // Case 1: No configured personal cap + GuaranteedCheckSelfFail must NEVER fabricate `3 / 3`.
        let qs_unconfigured = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
            Some(&dequeued),
            Some(&enqueued),
            Some(&nodes),
            1,
            Some(64),
            None,
            None,
            None,
            &["dlc-mine-1".into()],
        );
        let rendered = backend_summary(&json!({
            "executor_id": "pai-h200",
            "status": "OBSERVED",
            "data": {
                "source": "pai-quota",
                "resources": {
                    "gpus": {"total": 64, "allocated": 63, "unallocated": 1}
                },
                "queue_summary": qs_unconfigured
            },
            "observed_at": "2026-12-02T03:00:00Z"
        }));
        assert!(
            rendered.contains("Self Guaranteed: 3 running (sub-quota/guaranteed blocked)"),
            "{rendered}"
        );
        assert!(
            rendered.contains("Self Allow-Idle: 0 running"),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "Workspace Pool: 1 free / 64 total (63 allocated; 3/64 guaranteed, 4 idle-preemptible)"
            ),
            "{rendered}"
        );
        assert!(
            rendered.contains("Slots Now: 8-GPU: 0 · 4-GPU: 0 · 2-GPU: 0 · 1-GPU: 1"),
            "{rendered}"
        );
        assert!(
            rendered.contains("Free Nodes: node0(Ready 1/8g)"),
            "{rendered}"
        );

        // Case 2: Two-gate oversubscribed quota (10×8g = 80g > 64g shared pool):
        // 7/8 personal running + 2g queued job -> blocked by personal cap (1g free < 2g queued)
        // even when shared pool is 59/64 guaranteed (5g pool free).
        let dequeued_7g = json!({
            "Workloads": [
                {"WorkloadId": "dlc-mine-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "7"}},
                {"WorkloadId": "dlc-team-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": false, "Resource": {"GPU": "52"}},
                {"WorkloadId": "dlc-team-idle", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u3", "UseOversoldResource": true, "Resource": {"GPU": "4"}}
            ]
        });
        let enqueued_2g = json!({
            "Workloads": [
                {"WorkloadId": "dlc-mine-q", "Status": "Enqueued", "WorkloadStatus": "Queuing", "UserId": "u1", "Resource": {"GPU": "2"}, "Code": "CheckSelfQuotaFailed", "Reason": "GuaranteedCheckSelfFail, limited quotaName:quota6ansazrfpce"}
            ]
        });
        let nodes_4g = json!({
            "Nodes": [
                {"NodeName": "rg-node0", "NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "4"}
            ]
        });
        let qs_personal = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
            Some(&dequeued_7g),
            Some(&enqueued_2g),
            Some(&nodes_4g),
            4,
            Some(64),
            None,
            Some(8),
            Some(200),
            &["dlc-mine-1".into()],
        );
        let rendered_personal = backend_summary(&json!({
            "executor_id": "pai-h200",
            "status": "OBSERVED",
            "data": {
                "source": "pai-quota",
                "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
                "queue_summary": qs_personal
            },
            "observed_at": "2026-12-09T01:40:00Z"
        }));
        assert!(
            rendered_personal
                .contains("Self Guaranteed: 7 / 8 running (1 free, personal cap < 2g queued)"),
            "{rendered_personal}"
        );
        assert!(
            rendered_personal.contains(
                "Workspace Pool: 4 free / 64 total (60 allocated; 59/64 guaranteed, 4 idle-preemptible)"
            ),
            "{rendered_personal}"
        );
        assert!(
            rendered_personal.contains(
                "Queue Insight: personal guaranteed cap reached for queued 2g job (you: 7/8g running, 1g free; shared pool: 59/64g guaranteed)"
            ),
            "{rendered_personal}"
        );

        // Case 3: 5/8 personal running (3g free >= 2g queued), but shared 64g pool is 63/64 guaranteed.
        let dequeued_pool_full = json!({
            "Workloads": [
                {"WorkloadId": "dlc-mine-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "5"}},
                {"WorkloadId": "dlc-team-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": false, "Resource": {"GPU": "58"}}
            ]
        });
        let qs_pool_full = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
            Some(&dequeued_pool_full),
            Some(&enqueued_2g),
            Some(&nodes),
            1,
            Some(64),
            None,
            Some(8),
            None,
            &["dlc-mine-1".into()],
        );
        let rendered_pool_full = backend_summary(&json!({
            "executor_id": "pai-h200",
            "status": "OBSERVED",
            "data": {
                "source": "pai-quota",
                "resources": {"gpus": {"total": 64, "allocated": 63, "unallocated": 1}},
                "queue_summary": qs_pool_full
            },
            "observed_at": "2026-12-09T01:40:00Z"
        }));
        assert!(
            rendered_pool_full
                .contains("Self Guaranteed: 5 / 8 running (3 free, sub-quota pool full)"),
            "{rendered_pool_full}"
        );
        assert!(
            rendered_pool_full.contains(
                "Queue Insight: shared sub-quota guaranteed pool full for queued 2g job (shared pool: 63/64g guaranteed; you: 5/8g running, 3g free)"
            ),
            "{rendered_pool_full}"
        );

        let no_cap_rendered = backend_summary(&json!({
            "executor_id": "pai-h200",
            "status": "OBSERVED",
            "data": {
                "source": "pai-quota",
                "resources": {"gpus": {"total": 64, "allocated": 62, "unallocated": 2}},
                "queue_summary": {
                    "self_quota": {
                        "guaranteed_running_gpus": 6,
                        "idle_running_gpus": 0,
                        "self_quota_blocked": false
                    }
                }
            }
        }));
        assert!(
            no_cap_rendered.contains("Self Guaranteed: 6 running\n"),
            "{no_cap_rendered}"
        );
    }

    #[test]
    fn slurm_preemption_and_user_quota_stay_separate_from_free_gpus() {
        let doc = json!({
            "executor_id":"cluster", "status":"FRESH",
            "data":{"source":"slurm", "partition":"gpu",
                "resources":{"gpus":{"allocated":128,"total":128,"unallocated":0}},
                "queue_summary":{"usable_gpus_free":0, "slurm_qos":{
                    "standard_gpus_allocated":120, "preemptible_gpus_allocated":8,
                    "personal_gpus_used":0, "personal_gpu_limit":32
                }}
            }
        });
        let single = backend_summary(&doc);
        assert!(single.contains("0 free / 128 total"), "{single}");
        assert!(single.contains("120 standard, 8 preemptible"), "{single}");
        assert!(
            single.contains("Your QoS GPU quota: 0 / 32 used"),
            "{single}"
        );
        let multi = backend_multi_table(&[doc]);
        assert!(multi.contains("0/128"), "{multi}");
        assert!(multi.contains("120 standard, 8 preemptible"), "{multi}");
        assert!(multi.contains("0/32 QoS"), "{multi}");
    }

    #[test]
    fn offline_backend_hides_stale_slots_in_both_single_and_multi_views() {
        let stale_offline = json!({
            "executor_id": "wyd-l40s",
            "status": "OFFLINE",
            "diagnostic": "BACKEND_OFFLINE",
            "observed_at": "2026-12-07T23:34:23Z",
            "gateway_health": {
                "status": "OFFLINE",
                "offline_since": "2026-12-08T00:20:00Z",
                "last_error": "Connection reset by peer"
            },
            "data": {
                "source": "slurm",
                "partition": "l40s",
                "summary": {"gpus_free": 8, "gpus_total": 8},
                "queue_summary": {"usable_gpus_free": 8, "slots_by_gpus": {"8": 1, "4": 2, "2": 4, "1": 8}}
            }
        });
        let single = backend_summary(&stale_offline);
        assert!(
            single.contains("Backend: wyd-l40s (OFFLINE · partition l40s)"),
            "{single}"
        );
        assert!(single.contains("Status: OFFLINE"), "{single}");
        assert!(single.contains("Connection reset by peer"), "{single}");
        assert!(
            !single.contains("Slots Now:"),
            "stale slots must be hidden when OFFLINE: {single}"
        );

        let multi = backend_multi_table(&[stale_offline]);
        assert!(multi.contains("OFFLINE"), "{multi}");
        assert!(
            !multi.contains("1/2/4/8"),
            "stale slots must not appear in multi table: {multi}"
        );

        let catalogue = backend_summary(&json!({
            "executors": [
                {"executor_id": "pai-h200", "kind": "pai-dlc", "enabled": true, "online": true, "health": {"status": "ONLINE"}, "limits": {"gpus": 8, "cpus": 64, "memory_gb": 512}},
                {"executor_id": "wyd-l40s", "kind": "slurm", "enabled": true, "online": false, "health": {"status": "OFFLINE"}, "partition": "l40s", "limits": {"gpus": 8, "cpus": 128, "memory_gb": 693}}
            ]
        }));
        assert!(catalogue.contains("STATUS"), "{catalogue}");
        assert!(catalogue.contains("ONLINE"), "{catalogue}");
        assert!(catalogue.contains("OFFLINE"), "{catalogue}");
    }

    #[test]
    fn concise_status_renders_preparing_image_for_oci_to_sif_and_failure() {
        let converting = json!({
            "project": "demo",
            "run_id": "run-sif",
            "scheduler": {"state": "NOT_SUBMITTED"},
            "preparation": {
                "status": "PREPARING",
                "phase": "ENVIRONMENT_PREPARATION",
                "frozen": {"executor": "wyd-h200"},
                "runtime": {
                    "status": "EXECUTING",
                    "build_error": {
                        "code": "OCI_TO_SIF_EXECUTING",
                        "phase": "OCI_TO_SIF",
                        "started_at": "2026-12-02T00:00:00Z"
                    }
                }
            }
        });
        let rendered = concise_status_for(&converting, false).unwrap();
        assert!(
            rendered.contains("State: PREPARING_IMAGE (wyd-h200 · converting OCI -> SIF"),
            "{rendered}"
        );

        let failed = json!({
            "project": "demo",
            "run_id": "run-sif",
            "scheduler": {"state": "NOT_SUBMITTED"},
            "preparation": {
                "status": "PREPARING",
                "phase": "ENVIRONMENT_PREPARATION",
                "frozen": {"executor": "wyd-h200"},
                "runtime": {
                    "status": "RECONCILE_REQUIRED",
                    "build_error": {
                        "code": "OCI_TO_SIF_UNCONFIRMED",
                        "phase": "OCI_TO_SIF",
                        "stderr": "disk full in /tmp"
                    }
                }
            }
        });
        let failed_rendered = concise_status_for(&failed, false).unwrap();
        assert!(
            failed_rendered.contains("State: FAILED (wyd-h200 · OCI -> SIF failed)"),
            "{failed_rendered}"
        );
        assert!(
            failed_rendered.contains("Image Error: OCI_TO_SIF_UNCONFIRMED — disk full in /tmp"),
            "{failed_rendered}"
        );
    }

    #[test]
    fn confirmation_precedes_stale_preparation_and_retains_wait_time() {
        let mut value = json!({
            "project":"demo", "run_id":"sample","attempt_id":"attempt-001",
            "scheduler":{"state":"UNKNOWN"}, "preparation":{"status":"READY"},
            "submission_status":"EXECUTING","timing":{"confirmation_wait_seconds":120}
        });
        let shown = concise_status_for(&value, false).unwrap();
        assert!(
            shown.contains("SUBMITTING") && shown.contains("Waiting for submission confirmation")
        );
        value["submission_status"] = Value::Null;
        value["timing"]["confirmation_reason"] = json!("MISSING_SLURM_PREPARATION");
        let shown = concise_status_for(&value, false).unwrap();
        assert!(shown.contains("reconciliation is blocked"));
        value["scheduler"]["state"] = json!("RUNNING");
        let shown = concise_status_for(&value, false).unwrap();
        assert!(!shown.contains("reconciliation is blocked"));
    }

    #[test]
    fn confirmation_wait_is_not_scheduler_queue_time() {
        let value = json!({
            "project":"sample", "run_id":"example", "attempt_id":"attempt-001",
            "scheduler":{"state":"UNKNOWN"},
            "progress":{"availability":"UNAVAILABLE","diagnostic":"NO_EXACT_SUBMISSION"},
            "timing":{"confirmation_wait_seconds":960,"confirmation_reason":"MISSING_SLURM_PREPARATION"}
        });
        let rendered = concise_status_for(&value, false).unwrap();
        assert!(rendered.contains("State: UNKNOWN"));
        assert!(rendered.contains(&format!(
            "Waiting for submission confirmation: {}",
            format_duration_short(Some(960))
        )));
        assert!(!rendered.contains("queued "));
        assert!(rendered.contains("reconciliation is blocked"));
    }

    #[test]
    fn concise_status_guides_unconfirmed_submission_only() {
        let mut value = json!({
            "project": "sample",
            "run_id": "example",
            "attempt_id": "attempt-001",
            "scheduler": {"state": "UNKNOWN"},
            "progress": {
                "availability": "UNAVAILABLE",
                "diagnostic": "NO_EXACT_SUBMISSION"
            }
        });
        let rendered = concise_status_for(&value, false).unwrap();
        assert!(rendered.contains("State: UNKNOWN"));
        assert!(rendered.contains("Check the scheduler before resubmitting"));
        assert!(!rendered.contains("reconcile"));
        value["progress"]["diagnostic"] = json!("AMBIGUOUS_SUBMISSIONS");
        assert!(
            !concise_status_for(&value, false)
                .unwrap()
                .contains("reconcile")
        );
        value["progress"] = json!({});
        value["reconcile_submission"] = json!("action-0123456789abcdef");
        assert!(
            concise_status_for(&value, false)
                .unwrap()
                .contains("ml-exp run reconcile action-0123456789abcdef")
        );
        value["scheduler"]["state"] = json!("RUNNING");
        assert!(
            !concise_status_for(&value, true)
                .unwrap()
                .contains("reconcile")
        );
    }

    #[test]
    fn concise_eval_respects_rules_and_keeps_raw_scores() {
        let doc = json!({"project":"demo","run_id":"r","scheduler":{"state":"RUNNING"},
            "eval_metrics":{"eval/raw":1,"eval/main":2},
            "display":{"eval/*":{"visible":false},"eval/main":{"primary":true}}});
        let view = concise_status_for(&doc, false).unwrap();
        assert!(view.contains("eval/main="));
        assert!(!view.contains("eval/raw"));
        assert_eq!(doc["eval_metrics"]["eval/raw"], 1);
    }
    #[test]
    fn concise_status_renders_stepped_down_shape() {
        let val = json!({
            "project": "demo",
            "run_id": "run-stepdown",
            "attempt_id": "attempt-002",
            "scheduler": {"state": "RUNNING", "backend": "pai-h200", "job_id": "dlc-123"},
            "shape": {
                "gpus": 1,
                "requested_gpus": 2,
                "min_gpus": 1,
                "allocation": "allow_idle",
                "stepped_down": true,
                "history": [{"attempt_id": "attempt-002", "from_gpus": 2, "to_gpus": 1}]
            }
        });
        let rendered = concise_status_for(&val, false).unwrap();
        assert!(
            rendered.contains("Shape: 1 GPU (stepped down from 2 GPUs · min 1 · allow_idle)"),
            "{rendered}"
        );

        let with_timing = json!({
            "project": "demo",
            "run_id": "run-timing",
            "scheduler": {"state": "RUNNING", "backend": "pai-h200"},
            "timing": {
                "queued_seconds": 240,
                "running_seconds": 4320,
                "remaining_seconds": 10080,
                "walltime_seconds": 14400
            }
        });
        let t_rendered = concise_status_for(&with_timing, false).unwrap();
        assert!(
            t_rendered.contains("Timing: running 1h12m (queued 4m00s) · 2h48m left"),
            "{t_rendered}"
        );
    }

    #[test]
    fn fold_repeated_stderr_collapses_ranks_and_duplicates() {
        let lines: Vec<String> = vec![
            "[rank0]: UserWarning: tl.make_block_ptr is deprecated".into(),
            "[rank1]: UserWarning: tl.make_block_ptr is deprecated".into(),
            "[rank2]: UserWarning: tl.make_block_ptr is deprecated".into(),
            "unique error line".into(),
            "same warning".into(),
            "same warning".into(),
        ];
        let folded = fold_repeated_stderr(&lines);
        assert_eq!(folded.len(), 3);
        assert!(folded[0].starts_with("[x3] "), "{:?}", folded);
        assert_eq!(folded[1], "unique error line");
        assert_eq!(folded[2], "[x2] same warning");
    }

    #[test]
    fn logs_summary_extracts_startup_milestones_and_alerts() {
        let logs = json!({
            "streams": {
                "stdout": {
                    "lines": [
                        "Starting run: params=340M world_size=4 lr=3e-4 warmup=200",
                        "step 100 | train/loss=4.12 | tok/s=120000",
                        "step 500 | val/loss=3.45 | ppl=31.5",
                        "step 1000 | val/loss=3.10 | ppl=22.2"
                    ]
                },
                "stderr": {
                    "lines": [
                        "UserWarning: deprecated",
                        "UserWarning: deprecated",
                        "CUDA out of memory near step 1001"
                    ]
                }
            }
        });
        let metrics = json!({
            "records": [
                {"step": 500, "name": "val/loss", "value": 3.45},
                {"step": 1000, "name": "val/loss", "value": 3.10},
                {"step": 998, "name": "perf/tok_s", "value": 120000.0},
                {"step": 999, "name": "perf/tok_s", "value": 121000.0},
                {"step": 1000, "name": "perf/tok_s", "value": 122000.0}
            ]
        });
        let summary = logs_summary("rgdn-demo", &logs, Some(&metrics));
        assert!(summary.contains("Log Summary: rgdn-demo"), "{summary}");
        assert!(summary.contains("Startup:"), "{summary}");
        assert!(summary.contains("Milestones:"), "{summary}");
        assert!(summary.contains("Recent(avg 3):"), "{summary}");
        assert!(summary.contains("Alerts:"), "{summary}");
    }

    #[test]
    fn compact_status_json_strips_nulls_and_long_hashes() {
        let raw = json!({
            "project": "demo",
            "run_id": "r1",
            "attempt_id": "attempt-001",
            "scheduler": {
                "state": "RUNNING",
                "backend": "pai-h200",
                "reason": null,
                "native_state": "UNKNOWN"
            },
            "preparation": {
                "status": "NOT_OBSERVED",
                "phase": null,
                "runtime_id": "runtime.45924380e3a53d0580db73fce99f5f778cc44357f2542ba4626347785b095345"
            },
            "identity": {
                "protocol_id": "45924380e3a53d0580db73fce99f5f778cc44357f2542ba4626347785b095345"
            },
            "queue": null,
            "model": { "step": 500, "state": "step 500" }
        });
        let compact = compact_status_json(&raw);
        assert_eq!(compact["project"], "demo");
        assert_eq!(compact["scheduler"]["state"], "RUNNING");
        assert!(compact["scheduler"].get("reason").is_none());
        assert!(compact["scheduler"].get("native_state").is_none());
        assert!(compact.get("identity").is_none());
        assert!(compact.get("queue").is_none());
        assert!(compact.get("preparation").is_none());
    }

    #[test]
    fn compact_status_table_and_glob_match_work() {
        assert!(glob_match("pc-rgdn-*", "pc-rgdn-postb-1"));
        assert!(glob_match("run-?-a", "run-2-a"));
        assert!(!glob_match("pc-rgdn-*", "other-1"));

        let statuses = vec![
            json!({
                "run_id": "r-a",
                "scheduler": {"state": "RUNNING", "backend": "pai-h200"},
                "shape": {"gpus": 4},
                "model": {"step": 500, "last_metric": {"name": "val/loss", "value": 3.12}},
                "timing": {"running_seconds": 3600, "walltime_seconds": 14400, "remaining_seconds": 10800}
            }),
            json!({
                "run_id": "r-b",
                "scheduler": {"state": "SUCCEEDED", "backend": "wyd-h200"},
                "shape": {"gpus": 2},
                "model": {"step": 1000},
                "timing": {"running_seconds": 7200}
            }),
        ];
        let table = compact_status_table(&statuses);
        assert!(table.contains("RUN"), "{table}");
        assert!(table.contains("r-a"), "{table}");
        assert!(table.contains("r-b"), "{table}");
        assert!(table.contains("RUNNING"), "{table}");
        assert!(table.contains("SUCCEEDED"), "{table}");
    }

    #[test]
    fn metrics_compare_at_steps_renders_markdown_pipe_table() {
        let runs = vec![
            (
                "base".into(),
                json!({
                    "records": [
                        {"step": 500, "name": "val/loss", "value": 3.5},
                        {"step": 1000, "name": "val/loss", "value": 3.1}
                    ]
                }),
            ),
            (
                "exp".into(),
                json!({
                    "records": [
                        {"step": 500, "name": "val/loss", "value": 3.4},
                        {"step": 1000, "name": "val/loss", "value": 2.95}
                    ]
                }),
            ),
        ];
        let md = metrics_compare_at_steps(&runs, &["val/loss".into()], &[500, 1000], 20);
        assert!(md.contains("| STEP |"), "{md}");
        assert!(md.contains("| --- |"), "{md}");
        assert!(md.contains("| 500 |"), "{md}");
        assert!(md.contains("| 1000 |"), "{md}");
    }

    #[test]
    fn run_list_filtered_hides_unsubmitted_by_default() {
        let payload = json!({
            "project": "demo",
            "runs": [
                {"run_id": "good-run", "state": "RUNNING", "executor": "pai-h200"},
                {"run_id": "abandoned-run", "state": "NOT_SUBMITTED", "executor": "pai-h200"}
            ]
        });
        let filtered = run_list_filtered(&payload, true);
        assert!(filtered.contains("good-run"), "{filtered}");
        assert!(!filtered.contains("abandoned-run"), "{filtered}");
        let full = run_list_filtered(&payload, false);
        assert!(full.contains("abandoned-run"), "{full}");
    }

    #[test]
    fn run_list_hints_at_all_only_when_rows_are_hidden() {
        let payload = json!({
            "project": "demo",
            "total_matched": 3,
            "runs": [
                {"run_id": "running", "state": "RUNNING"},
                {"run_id": "draft-one", "state": "NOT_SUBMITTED"},
                {"run_id": "draft-two", "state": "NOT_SUBMITTED"}
            ]
        });
        let filtered = run_list_filtered(&payload, true);
        assert_eq!(
            filtered.lines().next(),
            Some("Project: demo (showing 1 of 3; 2 NOT_SUBMITTED hidden, pass --all)")
        );
        let full = run_list_filtered(&payload, false);
        assert_eq!(full.lines().next(), Some("Project: demo (showing 3 of 3)"));
        assert!(full.contains("draft-one") && full.contains("draft-two"));
    }

    #[test]
    fn archive_file_list_collapses_triton_cache_by_default() {
        let listed = json!({
            "files": [
                {"path": "cache/triton/abc123/kernel.json", "bytes": 1024},
                {"path": "cache/triton/def456/kernel.json", "bytes": 2048},
                {"path": "eval_results.json", "bytes": 512},
                {"path": "metrics.jsonl", "bytes": 4096}
            ]
        });
        let compact = archive_file_list("demo", "r1", &listed, false);
        assert!(compact.contains("eval_results.json"), "{compact}");
        assert!(compact.contains("metrics.jsonl"), "{compact}");
        assert!(compact.contains("cache/triton/"), "{compact}");
        assert!(compact.contains("2 files"), "{compact}");
        assert!(!compact.contains("abc123"), "{compact}");

        let expanded = archive_file_list("demo", "r1", &listed, true);
        assert!(
            expanded.contains("cache/triton/abc123/kernel.json"),
            "{expanded}"
        );
        assert!(
            expanded.contains("cache/triton/def456/kernel.json"),
            "{expanded}"
        );
    }

    #[test]
    fn logs_summary_parses_stdout_key_val_milestones_and_compacts_paths() {
        let logs = json!({
            "streams": {
                "stdout": {
                    "lines": [
                        "[pai] launching training (1 GPU): /opt/venv/bin/python /mnt/workspace/ml-expd/v2/runs/pc-rgdn/r1/attempt-001/code/src/train.py --config /mnt/workspace/ml-expd/v2/runs/pc-rgdn/r1/attempt-001/code/cfg.yaml",
                        "[train] params=500M steps=1908 accum=8 warmup=100 lr=3e-4",
                        "global_step=500 val/loss=4.2399 val/bpb=1.3838 tok/s=98500",
                        "global_step=1000 val/loss=3.8120 val/bpb=1.2450 tok/s=99100"
                    ]
                },
                "stderr": { "lines": [] }
            }
        });
        let summary = logs_summary("r1", &logs, None);
        assert!(
            summary.contains("params=500M steps=1908 accum=8 warmup=100"),
            "{summary}"
        );
        assert!(summary.contains("<code/>src/train.py"), "{summary}");
        assert!(summary.contains("Milestones:"), "{summary}");
        assert!(
            summary.contains("s=500: val/loss=4.2399 val/bpb=1.3838"),
            "{summary}"
        );
        assert!(
            summary.contains("s=1000: val/loss=3.8120 val/bpb=1.2450"),
            "{summary}"
        );
        assert!(
            summary.contains("Recent(avg 3): tok/s=98800.0000"),
            "{summary}"
        );
    }

    #[test]
    fn logs_summary_prioritizes_eval_val_loss_and_acc_mean_over_submetrics() {
        let mut records = vec![
            json!({"step": 1500, "name": "val/loss", "value": 3.7225}),
            json!({"step": 1908, "name": "eval/val_loss", "value": 3.6410}),
            json!({"step": 1908, "name": "eval/passkey_acc_mean", "value": 0.9125}),
            json!({"step": 1908, "name": "eval/mq_niah_acc_mean", "value": 0.2274}),
        ];
        for i in 0..12 {
            records.push(json!({
                "step": 1908,
                "name": format!("eval/aaa_subtask_{i:02}_len1024"),
                "value": 0.5
            }));
        }
        let metrics = json!({"records": records});
        let logs = json!({"stdout": [], "stderr": []});
        let summary = logs_summary("demo-run", &logs, Some(&metrics));
        assert!(
            summary.contains("eval/val_loss=3.6410 (@s=1908)"),
            "{summary}"
        );
        assert!(
            summary.contains("eval/passkey_acc_mean=0.9125 (@s=1908)"),
            "{summary}"
        );
        assert!(
            summary.contains("eval/mq_niah_acc_mean=0.2274 (@s=1908)"),
            "{summary}"
        );
        assert!(summary.contains("val/loss=3.7225 (@s=1500)"), "{summary}");
    }

    #[test]
    fn compare_strips_common_run_prefix_and_preserves_metric_names() {
        let runs = vec![
            (
                "pc-rgdn-postb-softcasc-1g-500m-alpha".into(),
                json!({
                    "records": [
                        {"step": 500, "name": "val/loss", "value": 4.2},
                        {"step": 500, "name": "val/bpb", "value": 1.38}
                    ]
                }),
            ),
            (
                "pc-rgdn-postb-softcasc-1g-500m-beta".into(),
                json!({
                    "records": [
                        {"step": 500, "name": "val/loss", "value": 4.1},
                        {"step": 500, "name": "val/bpb", "value": 1.35}
                    ]
                }),
            ),
        ];
        let md =
            metrics_compare_at_steps(&runs, &["val/loss".into(), "val/bpb".into()], &[500], 20);
        assert!(
            md.contains("Runs prefix: pc-rgdn-postb-softcasc-1g-500m-*"),
            "{md}"
        );
        assert!(md.contains("alpha:val/loss"), "{md}");
        assert!(md.contains("alpha:val/bpb"), "{md}");
        assert!(md.contains("beta:val/loss"), "{md}");
        assert!(md.contains("beta:val/bpb"), "{md}");
    }

    #[test]
    fn update_summary_reports_up_to_date_when_equal() {
        let up = json!({"version": "0.18.3", "current": "0.18.3", "up_to_date": true, "target": "x86_64-unknown-linux-musl", "installed": false});
        let s = update_summary(&up);
        assert!(s.contains("up to date (v0.18.3"), "{s}");

        let newer = json!({"version": "99.0.0", "current": "0.18.3", "up_to_date": false, "target": "x86_64-unknown-linux-musl", "installed": false});
        let s2 = update_summary(&newer);
        assert!(s2.contains("Latest available release: v99.0.0"), "{s2}");
    }

    #[test]
    fn logs_summary_structured_uses_head_prioritizes_val_loss_and_skips_token_counters() {
        let head = json!({
            "streams": {
                "stdout": {
                    "lines": [
                        "[train] params=500M world_size=1 steps=1908 accum=8 warmup=100"
                    ]
                },
                "stderr": { "lines": [] }
            }
        });
        let tail = json!({
            "streams": {
                "stdout": {
                    "lines": [
                        "global_step=1908 train/loss=2.91"
                    ]
                },
                "stderr": { "lines": [] }
            }
        });
        let metrics = json!({
            "records": [
                {"step": 500, "name": "val/tokens", "value": 1998848.0},
                {"step": 1908, "name": "val/loss", "value": 3.01},
                {"step": 1908, "name": "val/bpb", "value": 1.1973},
                {"step": 1908, "name": "eval/passkey_acc_mean", "value": 0.85},
                {"step": 1908, "name": "eval/dacc_k4_len1024", "value": 0.42},
                {"step": 100, "name": "train/tokens", "value": 1000000.0},
                {"step": 1908, "name": "train/tokens", "value": 500000000.0},
                {"step": 1906, "name": "perf/tokens_per_sec", "value": 66000.0},
                {"step": 1907, "name": "perf/tokens_per_sec", "value": 66500.0},
                {"step": 1908, "name": "perf/tokens_per_sec", "value": 67000.0}
            ]
        });
        let doc = logs_summary_structured(
            "long-run",
            Some(&head),
            &tail,
            Some(&metrics),
            &["val/loss".into()],
        );
        let summary = doc["summary"].as_str().unwrap();
        assert!(summary.contains("params=500M"), "{summary}");
        assert!(summary.contains("val/loss=3.0100 (@s=1908)"), "{summary}");
        assert!(
            summary.contains("eval/passkey_acc_mean=0.8500"),
            "{summary}"
        );
        assert!(!summary.contains("val/tokens"), "{summary}");
        assert!(!summary.contains("train/tokens"), "{summary}");
        assert_eq!(doc["recent_avg"]["perf/tokens_per_sec"], json!(66500.0));
    }

    #[test]
    fn baremetal_ascend_backend_summary_renders_npu_slots_and_free_ids() {
        let cap = json!({
            "executor_id": "ascend-950dt",
            "status": "OBSERVED",
            "observed_at": "2026-12-02T08:00:00Z",
            "data": {
                "source": "baremetal",
                "scope": "node",
                "accelerator": "npu",
                "device_model": "Ascend950DT",
                "resources": {
                    "gpus": {"total": 8, "allocated": 1, "unallocated": 7},
                    "cpus": {"total": 192, "allocated": 16, "unallocated": 176},
                    "memory_bytes": {"total": 2_199_023_255_552u64, "allocated": 0, "unallocated": 2_199_023_255_552u64}
                },
                "nodes": [{
                    "node": "hidevlab-bj",
                    "state": "MIXED",
                    "resources": {
                        "gpus": {"total": 8, "allocated": 1, "unallocated": 7},
                        "cpus": {"total": 192, "allocated": 16, "unallocated": 176},
                        "memory_bytes": {"total": 2_199_023_255_552u64, "allocated": 0, "unallocated": 2_199_023_255_552u64}
                    }
                }],
                "pending_queue_entries": 0,
                "queue_summary": {
                    "usable_gpus_free": 7,
                    "unavailable_gpus_free": 0,
                    "unavailable_nodes": 0,
                    "max_single_node_free_gpus": 7,
                    "slots_by_gpus": {"8": 0, "4": 1, "2": 3, "1": 7}
                },
                "ascend": {
                    "free_npu_ids": [0, 2, 3, 4, 5, 6, 7],
                    "devices": [
                        {"npu_id": 0, "owner": "free", "hbm_used_mb": 4818, "hbm_total_mb": 98304},
                        {"npu_id": 1, "owner": "external", "hbm_used_mb": 65536, "hbm_total_mb": 98304}
                    ]
                }
            }
        });
        let rendered = backend_summary(&cap);
        assert!(rendered.contains("Device: Ascend950DT"), "{rendered}");
        assert!(
            rendered.contains("Usable NPUs: 7 free / 8 total"),
            "{rendered}"
        );
        assert!(
            rendered.contains("Slots Now: 8-NPU: 0 · 4-NPU: 1"),
            "{rendered}"
        );
        assert!(
            rendered.contains("Free NPUs: 0, 2, 3, 4, 5, 6, 7"),
            "{rendered}"
        );
        assert!(rendered.contains("1:external(64.0/96G)"), "{rendered}");
    }

    #[test]
    fn active_runs_renders_cross_project_table_with_groups_and_resource_summary() {
        let payload = json!({
            "total_matched": 2,
            "projects_scanned": 5,
            "runs": [
                {
                    "project": "r-gdn",
                    "run_id": "gdn2-350m-s0",
                    "group": "clean-mainline",
                    "state": "RUNNING",
                    "executor": "pai-h200",
                    "gpus": 2,
                    "allocation": "guaranteed",
                    "step": 6320,
                    "latest_metric": {"name": "val/loss", "value": 3.45},
                    "elapsed_seconds": 3700,
                    "queue_reason": "Running"
                },
                {
                    "project": "slowrun-restart",
                    "run_id": "sbm-ascend-s0",
                    "group": null,
                    "state": "RUNNING",
                    "executor": "ascend-950dt",
                    "gpus": 4,
                    "allocation": "ascend950dt",
                    "step": null,
                    "latest_metric": null,
                    "elapsed_seconds": 900,
                    "queue_reason": "RUNNING"
                }
            ],
            "summary": {
                "total_runs": 2,
                "total_gpus": 6,
                "by_executor": {
                    "ascend-950dt": {"runs": 1, "gpus": 4, "by_allocation": {"ascend950dt": 4}},
                    "pai-h200": {"runs": 1, "gpus": 2, "by_allocation": {"guaranteed": 2}}
                }
            }
        });
        let rendered = active_runs(&payload);
        assert!(rendered.contains("PROJECT"), "{rendered}");
        assert!(rendered.contains("GROUP"), "{rendered}");
        assert!(rendered.contains("clean-mainline"), "{rendered}");
        assert!(
            rendered.contains("ascend-950dt: 4npu (4 ascend950dt)"),
            "{rendered}"
        );
        assert!(
            rendered.contains("pai-h200: 2g (2 guaranteed)"),
            "{rendered}"
        );
    }

    #[test]
    fn empty_logs_hint_explains_empty_stream_and_other_stream_lines() {
        let payload = json!({
            "streams": {
                "stdout": {"mode": "local_file", "lines": [], "available_lines": 0},
                "stderr": {"mode": "local_file", "lines": ["err"], "available_lines": 1}
            }
        });
        let hint = empty_logs_hint(&payload, "stdout", None);
        assert!(hint.contains("stderr has 1 line(s)"), "{hint}");
        let empty = json!({
            "streams": {
                "stdout": {"mode": "local_file", "lines": [], "available_lines": 0},
                "stderr": {"mode": "local_file", "lines": [], "available_lines": 0}
            }
        });
        let hint2 = empty_logs_hint(&empty, "both", None);
        assert!(hint2.contains("mode=local_file"), "{hint2}");
    }

    #[test]
    fn failed_slurm_job_without_a_receipt_shows_the_scheduler_exit() {
        for (state, exit, expected) in [
            (
                "FAILED",
                "1:0",
                Some("Slurm reported FAILED with exit code 1"),
            ),
            (
                "OUT_OF_MEMORY",
                "0:125",
                Some("OUT_OF_MEMORY with signal 125"),
            ),
            ("NODE_FAIL", "0:0", Some("Slurm reported NODE_FAIL")),
            ("FAILED", "0:0", None),
        ] {
            let mut doc = json!({
                "project":"demo", "run_id":"failed", "attempt_id":"attempt-001",
                "scheduler":{"state":"FAILED","native_state":state,"exit_code":exit},
                "training":{"status":"UNKNOWN","exit_code":null}
            });
            let view = concise_status_for(&doc, true).unwrap();
            match expected {
                Some(text) => assert!(view.contains(text), "{view}"),
                None => assert!(!view.contains("Reason:"), "{view}"),
            }
            doc["training"]["exit_code"] = json!(7);
            let view = concise_status_for(&doc, true).unwrap();
            assert!(view.contains("process exited with code 7"), "{view}");
            assert!(!view.contains("Slurm reported"), "{view}");
        }
    }

    #[test]
    fn progress_warnings_follow_displayed_state_per_run() {
        let doc = |id: &str, state: &str, native: &str| {
            json!({
                "project":"demo", "run_id":id, "attempt_id":"attempt-001",
                "scheduler":{"state":state, "native_state":native},
                "model":{"step":1.5},
                "metrics":{"progress":{"no_progress_minutes":15,"traceback_seen":true}}
            })
        };
        let mut resumed = doc("resumed", "RUNNING", "Running");
        resumed["model"]["step"] = json!(1.75);
        resumed["metrics"]["progress"] = json!({});
        let statuses = [
            doc("starting", "STARTING", "Creating"),
            doc("queued", "QUEUED", "Pending"),
            doc("stopping", "RUNNING", "Stopping"),
            resumed,
        ];
        for (index, status) in statuses.iter().enumerate() {
            let expected = if index == 2 { "STOPPING" } else { "RUNNING" };
            for view in [
                concise_status_for(status, true).unwrap(),
                status_summary(status).unwrap(),
            ] {
                assert!(view.contains(expected), "{view}");
                assert_eq!(view.contains("no progress for 15 min"), index < 2, "{view}");
                assert_eq!(view.contains("Traceback seen"), index < 2, "{view}");
            }
        }
        for wide in [false, true] {
            let table = compact_status_table_with_options(&statuses, wide);
            for (index, status) in statuses.iter().enumerate() {
                let id = status["run_id"].as_str().unwrap();
                let row = table.lines().find(|line| line.contains(id)).unwrap();
                assert_eq!(row.contains("no progress for 15 min"), index < 2, "{row}");
                assert_eq!(row.contains("Traceback seen"), index < 2, "{row}");
            }
            let clear = compact_status_table_with_options(&statuses[2..], wide);
            assert!(!clear.contains("WARNING"), "{clear}");
        }
    }

    #[test]
    fn concise_status_and_table_promote_starting_to_running_when_metrics_are_live() {
        let doc = json!({
            "project": "pc-rgdn-clean",
            "run_id": "pai-live-step",
            "attempt_id": "attempt-001",
            "scheduler": { "state": "STARTING" },
            "model": {
                "step": 6020,
                "last_metric": { "name": "train/loss", "value": 3.41 }
            }
        });
        let summary = concise_status_for(&doc, true).unwrap();
        assert!(summary.contains("RUNNING"), "{summary}");
        let table = compact_status_table(&[doc]);
        assert!(table.contains("RUNNING"), "{table}");
    }

    #[test]
    fn concise_status_and_table_show_stopping_instead_of_unknown() {
        let doc = json!({
            "project": "pc-rgdn-clean",
            "run_id": "gdn2-350m-15b-s0",
            "attempt_id": "attempt-001",
            "scheduler": {
                "state": "RUNNING",
                "backend": "pai-h200",
                "job_id": "dlc123",
                "native_state": "Stopping"
            }
        });
        let summary = concise_status_for(&doc, true).unwrap();
        assert!(summary.contains("State: STOPPING"), "{summary}");
        let table = compact_status_table(&[doc]);
        assert!(table.contains("STOPPING"), "{table}");
    }

    #[test]
    fn concise_status_and_table_promote_queued_to_running_when_worker_is_live() {
        let doc = json!({
            "project": "pc-rgdn-clean",
            "run_id": "s1-a0-gdn2-s0-c62fd0a",
            "attempt_id": "attempt-001",
            "scheduler": { "state": "QUEUED", "native_state": "Creating" },
            "worker_phase": { "phase": "STARTED" }
        });
        let summary = concise_status_for(&doc, true).unwrap();
        assert!(summary.contains("State: RUNNING"), "{summary}");
        let table = compact_status_table(&[doc]);
        assert!(table.contains("RUNNING"), "{table}");
    }

    #[test]
    fn concise_status_and_empty_logs_surface_spawn_not_found_diagnostic() {
        let doc = json!({
            "project": "pc-rgdn-clean",
            "run_id": "probe-local-5090-py",
            "attempt_id": "attempt-001",
            "scheduler": {
                "state": "FAILED",
                "backend": "local-5090",
                "job_id": "agent-f4391ed",
                "native_state": "Failed"
            },
            "training": {
                "status": "FAILED",
                "exit_code": null,
                "launch_error": {"stage": "SPAWN", "code": "NOT_FOUND"},
                "launch_command": "python"
            },
            "publication": {
                "status": "AVAILABLE",
                "download_available": true
            },
            "verification": {
                "status": "SHA256_VERIFIED"
            }
        });
        let summary = concise_status_for(&doc, false).unwrap();
        assert!(
            summary.contains("Reason: SPAWN: NOT_FOUND (executable 'python' not found in PATH)"),
            "{summary}"
        );
        assert!(summary.contains("Results: ready"), "{summary}");

        let logs_doc = json!({
            "streams": {
                "stdout": {"mode": "collected_tail", "lines": [], "available_lines": 0},
                "stderr": {"mode": "collected_tail", "lines": [], "available_lines": 0}
            },
            "launch_error": {"stage": "SPAWN", "code": "NOT_FOUND"},
            "launch_command": "python"
        });
        let hint = empty_logs_hint(&logs_doc, "both", None);
        assert!(
            hint.contains("SPAWN: NOT_FOUND (executable 'python' not found in PATH)"),
            "{hint}"
        );
    }

    #[test]
    fn smart_truncate_ids_disambiguates_long_shared_prefix_runs_and_supports_wide() {
        let r_sharp = "recon-v2-vec-m16-ptd-resgate-dec-sharp-125m-2p5b-s2".to_owned();
        let r_sharew = "recon-v2-vec-m16-ptd-resgate-dec-sharew-125m-2p5b-s0".to_owned();
        let r_nogram = "recon-v2-vec-m16-ptd-resgate-dec-nogramcut-125m-2p5b-s0".to_owned();
        let r_tokenw = "recon-v2-vec-m16-ptd-resgate-tokenwdec-sharp-125m-2p5b-s1".to_owned();

        let ids = vec![
            r_sharp.clone(),
            r_sharew.clone(),
            r_nogram.clone(),
            r_tokenw.clone(),
        ];
        for max_w in [36usize, 38usize] {
            let truncated = smart_truncate_ids(&ids, max_w);
            assert_eq!(truncated.len(), 4);
            for s in &truncated {
                assert!(
                    s.chars().count() <= max_w,
                    "exceeded {max_w} chars ({}): {s}",
                    s.chars().count()
                );
            }
            // Every row must remain visually distinct and preserve variant + seed!
            let unique: std::collections::BTreeSet<_> = truncated.iter().collect();
            assert_eq!(unique.len(), 4, "colliding rows: {truncated:?}");
            assert!(
                truncated[0].contains("sharp") && truncated[0].ends_with("s2"),
                "{}",
                truncated[0]
            );
            assert!(
                truncated[1].contains("sharew") && truncated[1].ends_with("s0"),
                "{}",
                truncated[1]
            );
            assert!(
                truncated[2].contains("nogram") && truncated[2].ends_with("s0"),
                "{}",
                truncated[2]
            );
            assert!(
                truncated[3].contains("tokenw") && truncated[3].ends_with("s1"),
                "{}",
                truncated[3]
            );
        }

        // Verify `run_list_with_options(..., wide = true)` keeps full untruncated IDs.
        let payload = json!({
            "project": "pc-rgdn-clean",
            "total_matched": 2,
            "runs": [
                {"run_id": r_sharp, "state": "RUNNING", "gpus": 2, "allocation": "dedicated"},
                {"run_id": r_sharew, "state": "RUNNING", "gpus": 2, "allocation": "dedicated"}
            ]
        });
        let compact_tbl = run_list_with_options(&payload, false, false);
        assert!(
            compact_tbl.contains("sharp") && compact_tbl.contains("sharew"),
            "{compact_tbl}"
        );
        let wide_tbl = run_list_with_options(&payload, false, true);
        assert!(
            wide_tbl.contains("recon-v2-vec-m16-ptd-resgate-dec-sharp-125m-2p5b-s2")
                && wide_tbl.contains("recon-v2-vec-m16-ptd-resgate-dec-sharew-125m-2p5b-s0"),
            "{wide_tbl}"
        );
    }

    #[test]
    fn compare_at_steps_supports_nearest_step_fallback_and_structured_json() {
        let runs = vec![
            (
                "run-exact".into(),
                json!({
                    "records": [
                        {"step": 500, "name": "val/loss", "value": 4.2488},
                        {"step": 1000, "name": "val/loss", "value": 3.7152}
                    ]
                }),
            ),
            (
                "run-offset".into(),
                json!({
                    "records": [
                        {"step": 512, "name": "val/loss", "value": 4.2100},
                        {"step": 1000, "name": "val/loss", "value": 3.6900}
                    ]
                }),
            ),
        ];
        let md = metrics_compare_at_steps(&runs, &["val/loss".into()], &[500, 1000, 2000], 20);
        assert!(md.contains("4.2488"), "{md}");
        assert!(md.contains("4.2100 (@512)"), "{md}");
        assert!(md.contains("| 2000 | - | - |"), "{md}");

        let mat = metrics_compare_at_steps_json(&runs, &["val/loss".into()], &[500, 1000]);
        assert_eq!(mat["rows"][0]["step"], 500);
        assert_eq!(mat["rows"][0]["values"]["run-exact"]["val/loss"], 4.2488);
        assert_eq!(
            mat["rows"][0]["observed_steps"]["run-offset"]["val/loss"],
            512
        );
    }
}

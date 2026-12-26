//! One bounded, best-effort POST per CLI invocation. Never capture argv, logs,
//! command output or a provider body. Only the authenticated API receives it.
use crate::{Client, Error};
use ml_exp_core::feedback::Report;
use serde_json::Value;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum WaitExit {
    #[error("wait ended with TIMEOUT")]
    Timeout,
    #[error("wait ended with FAILED")]
    Failed,
}

/// A command, how one of its messages begins, and the category of that message.
const CAUSES: [(&str, &str, &str); 15] = [
    ("data", "data sync ", "DATA_SYNC_FAILED"),
    (
        "attach-eval",
        "evaluation finished with exit code 0, but no numeric metrics",
        "ATTACH_EVAL_NO_METRICS",
    ),
    (
        "attach-eval",
        "evaluation produced ",
        "ATTACH_EVAL_METRIC_LIMIT",
    ),
    (
        "attach-eval",
        "derived evaluation batch exceeds",
        "ATTACH_EVAL_BATCH_TOO_LARGE",
    ),
    (
        "attach-eval",
        "invalid JSON on line ",
        "ATTACH_EVAL_METRICS_FILE_INVALID",
    ),
    (
        "attach-eval",
        "--metrics-file ",
        "ATTACH_EVAL_METRICS_FILE_EMPTY",
    ),
    (
        "attach-eval",
        "cannot read --metrics-file ",
        "ATTACH_EVAL_METRICS_FILE_READ",
    ),
    ("exec", "ephemeral exec ", "EXEC_COMMAND_FAILED"),
    ("exec", "exec ", "EXEC_NO_MACHINE"),
    ("attach-eval", "exec ", "ATTACH_EVAL_NO_MACHINE"),
    ("exec", "stopped waiting for exec ", "EXEC_STILL_RUNNING"),
    (
        "attach-eval",
        "stopped waiting for exec ",
        "ATTACH_EVAL_STILL_RUNNING",
    ),
    (
        "results",
        "the collector job ended ",
        "RESULTS_COLLECTOR_FAILED",
    ),
    (
        "results",
        "timed out waiting for verified result publication",
        "RESULTS_WAIT_TIMEOUT",
    ),
    (
        "results",
        "confirm with --confirmation",
        "RESULTS_CONFIRMATION_REQUIRED",
    ),
];

/// What reading one file of a result archive can answer, in every command that does it.
const RESULT_FILE_CAUSES: [(&str, &str); 3] = [
    ("invalid relative path for cat: ", "RESULT_PATH_INVALID"),
    (
        "results are not archived on the server yet; ",
        "RESULTS_NOT_ARCHIVED",
    ),
    ("file '", "RESULT_FILE_NOT_FOUND"),
];

/// Fixed words in a refusal by `submit` that names no option, and their category.
const SUBMIT_CAUSES: [(&str, &str); 15] = [
    ("nothing says ", "SUBMIT_SETTING_MISSING"),
    ("no executor named ", "SUBMIT_EXECUTOR_NOT_FOUND"),
    (" is currently OFFLINE", "SUBMIT_EXECUTOR_OFFLINE"),
    (" is not accepting new Runs", "SUBMIT_EXECUTOR_CLOSED"),
    (" shape holds this request", "SUBMIT_RESOURCES_TOO_LARGE"),
    ("unknown runtime '", "SUBMIT_RUNTIME_NOT_FOUND"),
    (
        " needs a Dockerfile starting with FROM ",
        "SUBMIT_DOCKERFILE_MISSING",
    ),
    (
        " is not among the files to upload",
        "SUBMIT_FILE_NOT_UPLOADED",
    ),
    ("dataset alias @", "SUBMIT_DATASET_NOT_FOUND"),
    (" was not found; available: ", "SUBMIT_DATASET_NOT_FOUND"),
    (
        ", but submit requires a usable archive",
        "SUBMIT_DATASET_NOT_READY",
    ),
    (" is not registered on ", "SUBMIT_SHARED_DATASET_NOT_FOUND"),
    ("storage critically low on ", "SUBMIT_STORAGE_LOW"),
    (
        ". No training job was submitted",
        "SUBMIT_PREPARATION_FAILED",
    ),
    ("shows no job has been sent yet", "SUBMIT_NOT_SENT"),
];

/// Answers of a healthy server to an ordinary request: the results are not there yet, or a
/// name that the user chose is missing or taken.
const EXPECTED: [(u16, &str); 6] = [
    (404, "EXPERIMENT_NOT_FOUND"),
    (409, "ARTIFACTS_NOT_READY"),
    (409, "ARTIFACT_NOT_PUBLISHED"),
    (409, "RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE"),
    (409, "RUN_ALREADY_EXISTS"),
    (409, "SHARED_DATASET_NOT_FOUND"),
];

/// The option that a message begins with. Only "NAME is not a valid Run name" and its like
/// begin with a word of the user's.
fn leading_option(detail: &str) -> Option<&str> {
    if detail.contains(" is not a valid ") && detail.ends_with(" name") {
        return None;
    }
    let start = detail.strip_prefix("invalid ").unwrap_or(detail);
    let name = start.strip_prefix("--")?;
    let end = name
        .find(|c: char| c != '-' && !c.is_ascii_lowercase())
        .unwrap_or(name.len());
    (end > 0).then(|| &start[..end + 2])
}

// Error::Submit is shared by many CLI commands. Derive the category from
// Clap's subcommand name, never from user-supplied paths or error details.
fn validation_label(command: &str, detail: &str) -> String {
    if matches!(command, "submit" | "exec") && detail.starts_with("invalid or reserved environment")
    {
        return "SUBMIT_ENV_INVALID".into();
    }
    if command == "submit" {
        return if detail.contains("uses ht-run") {
            "SUBMIT_MOUNT_UNSUPPORTED"
        } else if detail.contains("--resume-from") {
            "SUBMIT_RESUME_INVALID"
        } else if detail.contains("metrics SDK support") {
            "SUBMIT_AGENT_OUTDATED"
        } else if let Some(option) = leading_option(detail) {
            return format!("SUBMIT_VALIDATION: {option}");
        } else {
            SUBMIT_CAUSES
                .iter()
                .find(|(words, _)| detail.contains(words))
                .map_or("SUBMIT_VALIDATION", |(_, label)| *label)
        }
        .into();
    }
    if matches!(command, "cat" | "results" | "state") {
        if let Some((_, label)) = RESULT_FILE_CAUSES
            .iter()
            .find(|(start, _)| detail.starts_with(start))
        {
            return (*label).into();
        }
    }
    if let Some((_, _, label)) = CAUSES
        .iter()
        .find(|(owner, start, _)| command == *owner && detail.starts_with(start))
    {
        return (*label).into();
    }
    if command.is_empty()
        || command.len() > 48
        || !command
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
    {
        return "CLIENT_VALIDATION".into();
    }
    let label = format!("{}_ERROR", command.replace('-', "_").to_ascii_uppercase());
    match leading_option(detail) {
        Some(option) => format!("{label}: {option}"),
        None => label,
    }
}

fn classify(
    command: &str,
    event: Option<String>,
    err: Option<&(dyn std::error::Error + 'static)>,
) -> Option<(&'static str, String)> {
    let Some(err) = err else {
        return event.map(|s| {
            if s.starts_with("HTTP ") {
                ("friction", format!("recovered: {s}"))
            } else {
                ("friction", s)
            }
        });
    };
    let (kind, mut message) = if command == "cancel"
        && err.to_string() == "cancel could not be confirmed on remote backend"
    {
        ("bug", "CANCEL_DELIVERY_UNCERTAIN".into())
    } else if command == "submit" && err.to_string() == "one or more batch Runs failed to submit" {
        ("bug", "SUBMIT_BATCH_FAILED".into())
    } else if let Some(exit) = err.downcast_ref::<WaitExit>() {
        (
            "friction",
            match exit {
                WaitExit::Timeout => "WAIT_TIMEOUT",
                WaitExit::Failed => "WAIT_RUN_FAILED",
            }
            .to_owned(),
        )
    } else if let Some(error) = err.downcast_ref::<Error>() {
        match error {
            Error::Http(f) => {
                let expected = EXPECTED.contains(&(f.status, f.error_code.as_str()));
                let message = if f.status == 422 && f.error_code == "SUBMISSION_ADMISSION_REJECTED"
                {
                    let cause = f.details.as_ref().and_then(Value::as_str);
                    let label = match cause {
                        Some("nonfinite cost metadata") => Some("SUBMISSION_COST_METADATA"),
                        Some("project") => Some("SUBMISSION_PROJECT"),
                        Some("observed hash") => Some("SUBMISSION_OBSERVED_HASH"),
                        Some("manifest identity") => Some("SUBMISSION_MANIFEST_IDENTITY"),
                        Some("retry backend") => Some("SUBMISSION_RETRY_BACKEND"),
                        Some("unsupported first Attempt or unmaterialized input") => {
                            Some("SUBMISSION_FIRST_ATTEMPT")
                        }
                        Some("source") => Some("SUBMISSION_SOURCE"),
                        Some("checkpoint scope or identity") => Some("SUBMISSION_CHECKPOINT_SCOPE"),
                        Some("checkpoint restore") => Some("SUBMISSION_CHECKPOINT_RESTORE"),
                        Some("checkpoint evidence") => Some("SUBMISSION_CHECKPOINT_EVIDENCE"),
                        Some("job") => Some("SUBMISSION_JOB"),
                        Some("dataset bindings") => Some("SUBMISSION_DATASET_BINDINGS"),
                        Some("frozen delivery") => Some("SUBMISSION_FROZEN_DELIVERY"),
                        Some("GPU request") => Some("SUBMISSION_GPU_REQUEST"),
                        Some("walltime") => Some("SUBMISSION_WALLTIME"),
                        Some("backend policy or GPU budget") => Some("SUBMISSION_BACKEND_POLICY"),
                        Some("backend kind") => Some("SUBMISSION_BACKEND_KIND"),
                        Some("prebuilt runtime requires code_source_id") => {
                            Some("SUBMISSION_CODE_SOURCE")
                        }
                        Some("published runtime") => Some("SUBMISSION_PUBLISHED_RUNTIME"),
                        Some("time") => Some("SUBMISSION_TIME"),
                        Some("gate window") => Some("SUBMISSION_GATE_WINDOW"),
                        Some("encoding") => Some("SUBMISSION_ENCODING"),
                        _ => None,
                    };
                    label.unwrap_or("SUBMISSION_ADMISSION_REJECTED").to_owned()
                } else {
                    format!("HTTP {} {}", f.status, code(&f.error_code))
                };
                (if expected { "friction" } else { "bug" }, message)
            }
            Error::Submit(s) => ("friction", validation_label(command, s)),
            // The text is fixed in the program, so it holds nothing a user typed.
            Error::Observation(cause) => ("bug", format!("OBSERVATION_ERROR: {cause}")),
            _ => ("bug", code(&error.code()).to_owned()),
        }
    } else if let Some(source) = err.source() {
        // A command that printed its whole output first fails with the cause inside.
        return classify(command, event, Some(source));
    } else {
        ("bug", "COMMAND_FAILED".into())
    };
    if let Some(previous) = event.filter(|s| s != &message) {
        message.push_str(" after ");
        message.push_str(&previous);
    }
    Some((kind, message))
}

#[derive(Default)]
pub(crate) struct Signals {
    supported: AtomicBool,
    warned: AtomicBool,
    event: Mutex<Option<String>>,
    context: Mutex<(Option<String>, Option<String>)>,
}
fn code(s: &str) -> &str {
    if s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        s
    } else {
        "API_ERROR"
    }
}
impl Signals {
    pub fn headers(&self, response: &reqwest::blocking::Response) {
        let get = |key: &str| response.headers().get(key).and_then(|v| v.to_str().ok());
        if get("x-ml-exp-feedback") == Some("1") {
            self.supported.store(true, Ordering::Relaxed);
        }
        if let (Some(min), Some(max)) = (get("x-ml-exp-client-min"), get("x-ml-exp-client-max")) {
            let version = env!("CARGO_PKG_VERSION");
            if crate::update::parse_semver(min).is_some()
                && crate::update::parse_semver(max).is_some()
                && (crate::update::is_newer(min, version) || crate::update::is_newer(version, max))
                && !self.warned.swap(true, Ordering::Relaxed)
            {
                eprintln!(
                    "[ml-exp] Client {version} outside server range {min}..={max}. Run ml-exp update --version {max} before continuing."
                );
            }
        }
        if response.status().is_server_error() {
            let name = code(get("x-ml-expd-error-code").unwrap_or("API_ERROR"));
            *self.event.lock().unwrap() =
                Some(format!("HTTP {} {name}", response.status().as_u16()));
        }
    }
    pub fn observe(&self, v: &Value) {
        if let Some(id) = v["run_id"].as_str() {
            let run = v["project"]
                .as_str()
                .map_or_else(|| id.to_owned(), |p| format!("{p}/{id}"));
            let mut context = self.context.lock().unwrap();
            if let Some(backend) = executor(v) {
                context.1 = Some(backend);
            } else if context.0.as_deref() != Some(&run) {
                context.1 = None;
            }
            context.0 = Some(run);
        }
        if v["status"] == "BLOCKED" || v["state"] == "BLOCKED" {
            let reasons = v["blocked_by"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(code)
                .take(8)
                .collect::<Vec<_>>()
                .join(",");
            *self.event.lock().unwrap() = Some(format!("BLOCKED {reasons}"));
        }
    }
}
fn executor(v: &Value) -> Option<String> {
    [
        "/executor",
        "/executor_id",
        "/backend_id",
        "/execution/executor",
        "/current_attempt/executor",
        "/evidence/scheduler/detail/backend",
        "/manifest/metadata/backend/executor",
        "/manifest/metadata/native_cloud/target/backend_id",
    ]
    .iter()
    .find_map(|p| v.pointer(p)?.as_str().map(str::to_owned))
}
impl Client {
    pub fn feedback(&self, report: Report, auto: bool) -> Result<Value, Error> {
        let r = report
            .sanitize(&self.token)
            .ok_or(Error::Observation("invalid feedback or run identity"))?;
        let body = serde_json::to_value(r).map_err(|_| Error::Response)?;
        self.post_timeout(
            "/api/feedback",
            &body,
            if auto {
                Duration::from_millis(1200)
            } else {
                Duration::from_secs(10)
            },
        )
    }
    pub fn feedback_executor(&self, run: &str) -> Option<String> {
        if run.contains(&self.token) {
            return None;
        }
        let (p, r) = run.split_once('/')?;
        ml_exp_core::identity::validate_id(p).ok()?;
        ml_exp_core::identity::validate_id(r).ok()?;
        executor(
            &self
                .get_timeout(&format!("/api/runs/{p}/{r}"), Duration::from_secs(3))
                .ok()?,
        )
    }
    pub fn report_exit(
        &self,
        command: &str,
        err: Option<&(dyn std::error::Error + 'static)>,
        run: Option<String>,
        backend: Option<String>,
    ) {
        if !self.signals.supported.load(Ordering::Relaxed)
            || command == "feedback"
            || std::env::var("ML_EXPD_FEEDBACK").as_deref() == Ok("0")
        {
            return;
        }
        let event = self.signals.event.lock().unwrap().take();
        let Some((kind, message)) = classify(command, event, err) else {
            return;
        };
        let (seen, observed) = self.signals.context.lock().unwrap().clone();
        let r = Report {
            kind: kind.into(),
            message,
            version: env!("CARGO_PKG_VERSION").into(),
            command: Some(command.into()),
            run: seen.or(run),
            executor: observed.or(backend),
        };
        let _ = self.feedback(r, true);
    }
}

#[cfg(test)]
mod tests;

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

/// How each message of attach-eval begins, and its category.
const ATTACH_EVAL: [(&str, &str); 6] = [
    (
        "evaluation finished with exit code 0, but no numeric metrics",
        "ATTACH_EVAL_NO_METRICS",
    ),
    ("evaluation produced ", "ATTACH_EVAL_METRIC_LIMIT"),
    (
        "derived evaluation batch exceeds",
        "ATTACH_EVAL_BATCH_TOO_LARGE",
    ),
    ("invalid JSON on line ", "ATTACH_EVAL_METRICS_FILE_INVALID"),
    ("--metrics-file ", "ATTACH_EVAL_METRICS_FILE_EMPTY"),
    (
        "cannot read --metrics-file ",
        "ATTACH_EVAL_METRICS_FILE_READ",
    ),
];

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
        } else {
            "SUBMIT_VALIDATION"
        }
        .into();
    }
    if command == "attach-eval" {
        if let Some((_, label)) = ATTACH_EVAL
            .iter()
            .find(|(start, _)| detail.starts_with(start))
        {
            return (*label).into();
        }
    }
    if command.is_empty()
        || command.len() > 48
        || !command
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
    {
        return "CLIENT_VALIDATION".into();
    }
    format!("{}_ERROR", command.replace('-', "_").to_ascii_uppercase())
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
                // A result that is not published yet is an ordinary wait.
                let waits = ["ARTIFACTS_NOT_READY", "ARTIFACT_NOT_PUBLISHED"];
                let waits = f.status == 409 && waits.contains(&f.error_code.as_str());
                (
                    if waits { "friction" } else { "bug" },
                    format!("HTTP {} {}", f.status, code(&f.error_code)),
                )
            }
            Error::Submit(s) => ("friction", validation_label(command, s)),
            // The text is fixed in the program, so it holds nothing a user typed.
            Error::Observation(cause) => ("bug", format!("OBSERVATION_ERROR: {cause}")),
            _ => ("bug", code(&error.code()).to_owned()),
        }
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
mod tests {
    use super::*;
    #[test]
    fn exec_errors_preserve_specialized_causes_and_hide_command_text() {
        let generic = Error::Submit("sample".into());
        assert_eq!(
            classify("exec", Some("HTTP 503 API_ERROR".into()), Some(&generic))
                .unwrap()
                .1,
            "EXEC_ERROR after HTTP 503 API_ERROR"
        );
        let specific = Error::Submit("invalid or reserved environment".into());
        assert_eq!(
            classify("exec", None, Some(&specific)).unwrap().1,
            "SUBMIT_ENV_INVALID"
        );
    }

    #[test]
    fn cat_errors_hide_paths_and_preserve_prior_events() {
        let invalid = Error::Submit("invalid relative path for cat: ../sample".into());
        assert_eq!(
            classify("cat", None, Some(&invalid)),
            Some(("friction", "CAT_ERROR".into()))
        );

        let missing = Error::Submit(
            "file '--resume-from' not found in verified archive. Available: sample.txt".into(),
        );
        assert_eq!(
            classify("cat", Some("HTTP 503 API_ERROR".into()), Some(&missing)),
            Some(("friction", "CAT_ERROR after HTTP 503 API_ERROR".into()))
        );
    }

    #[test]
    fn non_submit_validation_keeps_the_originating_command() {
        assert_eq!(
            validation_label("not/a/canonical/name", "secret"),
            "CLIENT_VALIDATION"
        );
        for (command, label) in [
            ("reconcile", "RECONCILE_ERROR"),
            ("attach-eval", "ATTACH_EVAL_ERROR"),
            ("data", "DATA_ERROR"),
        ] {
            let err = Error::Submit("private path /tmp/data/--resume-from".into());
            assert_eq!(
                classify(command, None, Some(&err)),
                Some(("friction", label.into()))
            );
        }
    }

    #[test]
    fn classify_results_errors_by_command() {
        let sample = Error::Submit("sample".into());
        assert_eq!(
            classify("results", None, Some(&sample)),
            Some(("friction", "RESULTS_ERROR".into()))
        );
        assert_eq!(
            classify("submit", None, Some(&sample)).unwrap().1,
            "SUBMIT_VALIDATION"
        );
        let sample = Error::Submit("sample --resume-from".into());
        let event = Some("HTTP 503 API_ERROR".to_owned());
        assert_eq!(
            classify("results", event, Some(&sample)).unwrap().1,
            "RESULTS_ERROR after HTTP 503 API_ERROR"
        );
        assert_eq!(
            classify("submit", None, Some(&sample)).unwrap().1,
            "SUBMIT_RESUME_INVALID"
        );
    }

    #[test]
    fn classify_final_outcome_without_forwarding_details() {
        let event = Some("HTTP 503 API_ERROR".to_owned());
        assert_eq!(
            classify("wait", event.clone(), None).unwrap().1,
            "recovered: HTTP 503 API_ERROR"
        );
        assert_eq!(
            classify("wait", event, Some(&WaitExit::Timeout)).unwrap().1,
            "WAIT_TIMEOUT after HTTP 503 API_ERROR"
        );
        assert_eq!(
            classify("wait", None, Some(&WaitExit::Failed)).unwrap().1,
            "WAIT_RUN_FAILED"
        );
        assert_eq!(
            classify("submit", None, Some(&Error::Submit("secret".into())))
                .unwrap()
                .1,
            "SUBMIT_VALIDATION"
        );
        assert_eq!(classify("wait", None, None), None);
    }

    #[test]
    fn an_observation_keeps_its_fixed_cause_and_a_missing_result_is_no_bug() {
        let error = Error::Observation("this Run has no results yet");
        assert_eq!(
            classify("cat", Some("HTTP 503 API_ERROR".into()), Some(&error)),
            Some((
                "bug",
                "OBSERVATION_ERROR: this Run has no results yet after HTTP 503 API_ERROR".into()
            ))
        );
        for (code, kind) in [
            ("ARTIFACTS_NOT_READY", "friction"),
            ("ARTIFACT_NOT_PUBLISHED", "friction"),
            ("SUBMISSION_CONFLICT", "bug"),
        ] {
            let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
                409,
                Some(code),
                None,
                b"{}",
                "",
                0,
            );
            assert_eq!(
                classify("results", None, Some(&Error::Http(Box::new(failure)))),
                Some((kind, format!("HTTP 409 {code}")))
            );
        }
    }

    #[test]
    fn attach_eval_causes_have_their_own_category_and_hide_the_file() {
        for (detail, label) in [
            (
                "evaluation finished with exit code 0, but no numeric metrics were found in /home/me",
                "ATTACH_EVAL_NO_METRICS",
            ),
            (
                "evaluation produced 129 metric records (limit 128)",
                "ATTACH_EVAL_METRIC_LIMIT",
            ),
            (
                "derived evaluation batch exceeds 2 MiB limit",
                "ATTACH_EVAL_BATCH_TOO_LARGE",
            ),
            (
                "invalid JSON on line 3 of /home/me/results.json: expected value",
                "ATTACH_EVAL_METRICS_FILE_INVALID",
            ),
            (
                "--metrics-file /home/me/results.json is empty",
                "ATTACH_EVAL_METRICS_FILE_EMPTY",
            ),
            (
                "cannot read --metrics-file /home/me/results.json: denied",
                "ATTACH_EVAL_METRICS_FILE_READ",
            ),
            ("anything else about /home/me", "ATTACH_EVAL_ERROR"),
        ] {
            let error = Error::Submit(detail.into());
            let (kind, message) = classify("attach-eval", None, Some(&error)).unwrap();
            assert_eq!((kind, message.as_str()), ("friction", label));
        }
    }

    #[test]
    fn classify_reported_submit_and_cancel_outcomes() {
        let submit = std::io::Error::other("one or more batch Runs failed to submit");
        assert_eq!(
            classify("submit", None, Some(&submit)).unwrap(),
            ("bug", "SUBMIT_BATCH_FAILED".into())
        );
        let cancel = std::io::Error::other("cancel could not be confirmed on remote backend");
        assert_eq!(
            classify("cancel", None, Some(&cancel)).unwrap(),
            ("bug", "CANCEL_DELIVERY_UNCERTAIN".into())
        );
    }
}

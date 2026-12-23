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
    let (kind, mut message) = if let Some(exit) = err.downcast_ref::<WaitExit>() {
        (
            "friction",
            match exit {
                WaitExit::Timeout => "WAIT_TIMEOUT",
                WaitExit::Failed
                    if event.as_deref() == Some("HTTP 503 WORKER_OBSERVATION_UNAVAILABLE") =>
                {
                    "WAIT_OBSERVATION_UNAVAILABLE"
                }
                WaitExit::Failed => "WAIT_RUN_FAILED",
            }
            .to_owned(),
        )
    } else if let Some(error) = err.downcast_ref::<Error>() {
        match error {
            Error::Http(f)
                if command == "wait"
                    && f.status == 503
                    && f.error_code == "WORKER_OBSERVATION_UNAVAILABLE" =>
            {
                ("friction", "WAIT_OBSERVATION_UNAVAILABLE".into())
            }
            Error::Http(f) => ("bug", format!("HTTP {} {}", f.status, code(&f.error_code))),
            Error::Submit(s) => ("friction", validation_label(command, s)),
            Error::Observation(_) => ("bug", "OBSERVATION_ERROR".into()),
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
    fn wait_observation_unavailable_is_distinct_from_run_failure() {
        let event = Some("HTTP 503 WORKER_OBSERVATION_UNAVAILABLE".to_owned());
        assert_eq!(
            classify("wait", event, Some(&WaitExit::Failed)),
            Some((
                "friction",
                "WAIT_OBSERVATION_UNAVAILABLE after HTTP 503 WORKER_OBSERVATION_UNAVAILABLE".into()
            ))
        );
        assert_eq!(
            classify(
                "wait",
                Some("HTTP 503 API_ERROR".into()),
                Some(&WaitExit::Failed)
            ),
            Some((
                "friction",
                "WAIT_RUN_FAILED after HTTP 503 API_ERROR".into()
            ))
        );
        let unavailable = Error::Http(Box::new(
            ml_exp_core::diagnostic::HttpFailure::from_response(
                503,
                Some("WORKER_OBSERVATION_UNAVAILABLE"),
                None,
                b"",
                "",
                0,
            ),
        ));
        assert_eq!(
            classify("wait", None, Some(&unavailable)),
            Some(("friction", "WAIT_OBSERVATION_UNAVAILABLE".into()))
        );
        let ordinary = Error::Http(Box::new(
            ml_exp_core::diagnostic::HttpFailure::from_response(
                503,
                Some("API_ERROR"),
                None,
                b"",
                "",
                0,
            ),
        ));
        assert_eq!(
            classify("wait", None, Some(&ordinary)),
            Some(("bug", "HTTP 503 API_ERROR".into()))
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
            classify(
                "wait",
                Some("HTTP 503 WORKER_OBSERVATION_UNAVAILABLE".into()),
                Some(&WaitExit::Failed)
            )
            .unwrap()
            .1,
            "WAIT_OBSERVATION_UNAVAILABLE after HTTP 503 WORKER_OBSERVATION_UNAVAILABLE"
        );
        assert_eq!(
            classify("submit", None, Some(&Error::Submit("secret".into())))
                .unwrap()
                .1,
            "SUBMIT_VALIDATION"
        );
        assert_eq!(classify("wait", None, None), None);
    }
}

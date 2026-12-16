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
        let message = match (event, err) {
            (Some(msg), _) => msg,
            (None, Some(e)) => match e.downcast_ref::<Error>() {
                Some(Error::Http(f)) => format!("HTTP {} {}", f.status, code(&f.error_code)),
                Some(Error::Transport) => "transport failure".into(),
                _ => "non-zero exit".into(),
            },
            _ => return,
        };
        let (seen, observed) = self.signals.context.lock().unwrap().clone();
        let r = Report {
            kind: "bug".into(),
            message,
            version: env!("CARGO_PKG_VERSION").into(),
            command: Some(command.into()),
            run: seen.or(run),
            executor: observed.or(backend),
        };
        let _ = self.feedback(r, true);
    }
}

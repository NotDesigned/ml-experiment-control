//! Logs and metrics as a consumed read-only continuation. Saved state follows
//! its exact Preparation/Submission; only an unsaved request may resolve the
//! current Attempt once. No continuation can switch to another Attempt.
use crate::{
    Client, Error,
    observation::{self, Reference, Selection},
};
use ml_exp_core::identity::validate_attempt;
use serde::Deserialize;
use serde_json::{Value, json};

const LOG_LINE_RANGE: std::ops::RangeInclusive<i64> = 1..=10_000;
pub(crate) const LOG_LINE_RANGE_ERROR: &str =
    "--lines and --head take 1 to 10000 lines; --all reads the whole log";

/// Check the requested count before expanding a grep window or resolving a Submission.
pub fn validate_log_lines(lines: i64) -> Result<(), Error> {
    if LOG_LINE_RANGE.contains(&lines) {
        Ok(())
    } else {
        Err(Error::Submit(LOG_LINE_RANGE_ERROR.into()))
    }
}

/// Inputs to the pure read plan. Query values are encoded once, not interpreted
/// as an API path or transformed into a different metric schema.
#[derive(Clone, Deserialize)]
#[serde(tag = "view", rename_all = "lowercase", deny_unknown_fields)]
pub enum View {
    Logs {
        stream: String,
        lines: i64,
        #[serde(default)]
        head: bool,
    },
    Metrics {
        max_points: i64,
        names: Option<Vec<String>>,
    },
}

pub enum Step {
    Read(Read),
    Complete(Value),
}
pub struct Read {
    path: String,
    pending: Pending,
}
enum Pending {
    Identity {
        read: Box<observation::Read>,
        view: View,
        saved: bool,
    },
    Current {
        reference: Box<Reference>,
        query: Query,
    },
    Preparation {
        reference: Box<Reference>,
        missing: Box<ml_exp_core::diagnostic::HttpFailure>,
    },
    Attempt {
        project: String,
        run: String,
        attempt: String,
    },
}
struct Query {
    view: &'static str,
    encoded: String,
}
fn fail(message: &'static str) -> Error {
    Error::Observation(message)
}

// Form encoding over RFC3986 unreserved bytes: '*' is escaped and '~' is kept.
// Arbitrary Unicode metric names reach the server exactly once encoded.
fn quote_plus(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::new();
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"_.-~".contains(&byte) {
            encoded.push(char::from(byte));
        } else if byte == b' ' {
            encoded.push('+');
        } else {
            encoded.push('%');
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 15)]));
        }
    }
    encoded
}
fn query(view: View) -> Result<Query, Error> {
    let (view, pairs) = match view {
        View::Logs {
            stream,
            lines,
            head,
        } => {
            if !matches!(stream.as_str(), "both" | "stdout" | "stderr")
                || !LOG_LINE_RANGE.contains(&lines)
            {
                return Err(fail("logs require stdout/stderr/both and 1..10000 lines"));
            }
            let mut pairs = vec![("stream", stream), ("lines", lines.to_string())];
            if head {
                pairs.push(("head", "1".into()));
            }
            ("logs", pairs)
        }
        View::Metrics { max_points, names } => {
            if max_points <= 0 {
                return Err(fail("max-points must be positive"));
            }
            let selected = names.unwrap_or_default();
            if selected.len() > 256
                || selected.iter().any(|name| {
                    name.trim().is_empty()
                        || name.chars().count() > 128
                        || name.chars().any(|c| u32::from(c) < 32)
                })
            {
                return Err(fail("name filters must be valid metric names"));
            }
            let mut pairs = vec![("max_points", max_points.to_string())];
            pairs.extend(selected.into_iter().map(|name| ("name", name)));
            ("metrics", pairs)
        }
    };
    Ok(Query {
        view,
        encoded: pairs
            .into_iter()
            .map(|(key, value)| format!("{key}={}", quote_plus(&value)))
            .collect::<Vec<_>>()
            .join("&"),
    })
}
fn attempt_read(reference: Reference, attempt: String, query: Query) -> Result<Step, Error> {
    validate_attempt(&attempt).map_err(|_| fail("choose an exact attempt-NNN identity"))?;
    let path = format!(
        "/api/attempts/{}/{}/{}?{}",
        observation::segment(&reference.project)?,
        observation::segment(&format!("{}::{attempt}", reference.run_id))?,
        query.view,
        query.encoded
    );
    Ok(Step::Read(Read {
        path,
        pending: Pending::Attempt {
            project: reference.project,
            run: reference.run_id,
            attempt,
        },
    }))
}
fn preparing_logs(reference: &Reference, preparation: &Value) -> Option<Step> {
    if let Some(stopped) = observation::stopped_preparation(reference, preparation) {
        return Some(Step::Complete(json!({
            "project":reference.project, "run_id":reference.run_id, "attempt_id":null,
            "state":stopped.state, "reason":stopped.note, "streams":{}, "availability":"NO_ATTEMPT"
        })));
    }
    // Only a saved preparation has an exact ID verified by observation::Read.
    // Run discovery must preserve the original 404 for inactive preparations.
    let state = if reference.preparation.is_some() {
        let classified = observation::classify_unbound_preparation(reference, preparation)?;
        if matches!(classified.state, "FAILED" | "NOT_SUBMITTED")
            && (preparation["abandoned"] == true
                || preparation["cancelled"] == true
                || preparation["scheduler_submitted"] != false
                || preparation["phase"] == "SUBMISSION_PREPARED"
                || preparation["training_authorized"] == true)
        {
            return None;
        }
        match classified.state {
            "FAILED" if preparation["auto_submitted"] == false => {
                // The classifier's note can contain raw build stderr.
                return Some(Step::Complete(json!({
                    "project":reference.project, "run_id":reference.run_id, "attempt_id":null,
                    "state":"FAILED", "reason":classified.phase_label.unwrap_or("image build failed"),
                    "streams":{}, "availability":"NO_ATTEMPT"
                })));
            }
            "NOT_SUBMITTED" => {
                match (
                    preparation.get("auto_submit"),
                    preparation.get("auto_submitted"),
                ) {
                    (Some(Value::Bool(false)), Some(Value::Bool(false))) => {}
                    // Slurm omits both auto-submit flags for existing runtimes.
                    (None, None)
                        if preparation["phase"] == "ENVIRONMENT_PREPARATION"
                            && preparation["runtime"]["status"] == "EXISTING"
                            && preparation["training_authorized"] == false => {}
                    _ => return None,
                }
                classified.state
            }
            "PREPARING_IMAGE" | "AWAITING_SUBMISSION" => classified.state,
            _ => return None,
        }
    } else {
        observation::pending_preparation(reference, preparation)?
    };
    Some(Step::Complete(json!({
        "project":reference.project, "run_id":reference.run_id, "attempt_id":null,
        "state":state, "streams":{}, "availability":"NO_ATTEMPT",
        "auto_submit":preparation["auto_submit"].as_bool()
    })))
}

fn identified(step: observation::Step, view: View, saved: bool) -> Result<Step, Error> {
    match step {
        observation::Step::Read(read) => Ok(Step::Read(Read {
            path: read.path().into(),
            pending: Pending::Identity {
                read: Box::new(read),
                view,
                saved,
            },
        })),
        observation::Step::Complete(reference) => {
            let query = query(view)?;
            if saved && reference.attempt_id.is_none() {
                if query.view == "logs" {
                    if let Some(step) = reference
                        .preparation
                        .as_ref()
                        .and_then(|prep| preparing_logs(&reference, prep))
                    {
                        return Ok(step);
                    }
                }
                return Err(fail(
                    "saved state has no bound Attempt yet; use run status --state to inspect preparation",
                ));
            }
            if let Some(attempt) = reference.attempt_id.clone() {
                attempt_read(reference, attempt, query)
            } else {
                Ok(Step::Read(Read {
                    path: format!(
                        "/api/runs/{}/{}/attempts",
                        observation::segment(&reference.project)?,
                        observation::segment(&reference.run_id)?
                    ),
                    pending: Pending::Current {
                        reference: Box::new(reference),
                        query,
                    },
                }))
            }
        }
    }
}

/// Build a pure GET plan. Saved state never falls back to a current/latest
/// Attempt; an unsaved selection resolves current once and then pins its ID.
pub fn begin(
    base: &str,
    saved: Option<&Value>,
    selection: Selection<'_>,
    view: View,
) -> Result<Step, Error> {
    identified(
        observation::begin(base, saved, selection)?,
        view,
        saved.is_some(),
    )
}
impl Read {
    pub fn path(&self) -> &str {
        &self.path
    }
    /// Only a missing current Run for logs can trigger preparation discovery;
    /// response identities must match the original selected Run and Attempt.
    pub fn accept(self, response: Result<Value, Error>) -> Result<Step, Error> {
        match self.pending {
            Pending::Identity { read, view, saved } => {
                identified(read.accept(response?)?, view, saved)
            }
            Pending::Preparation { reference, missing } => match response {
                Ok(value) => preparing_logs(&reference, &value).ok_or(Error::Http(missing)),
                Err(Error::Http(error)) if error.status == 404 => Err(Error::Http(missing)),
                Err(error) => Err(error),
            },
            Pending::Current { reference, query } => {
                let value = match response {
                    Err(Error::Http(missing))
                        if query.view == "logs"
                            && missing.status == 404
                            && missing.error_code == "EXPERIMENT_NOT_FOUND" =>
                    {
                        return Ok(Step::Read(Read {
                            path: format!(
                                "/api/runs/{}/{}/preparation",
                                observation::segment(&reference.project)?,
                                observation::segment(&reference.run_id)?
                            ),
                            pending: Pending::Preparation { reference, missing },
                        }));
                    }
                    other => other?,
                };
                observation::bound_response(
                    &value,
                    &[
                        ("project", json!(reference.project)),
                        ("run_id", json!(reference.run_id)),
                    ],
                    "Attempt listing differs from the requested Run",
                )?;
                let attempt = value
                    .get("current_attempt_id")
                    .and_then(Value::as_str)
                    .filter(|value| validate_attempt(value).is_ok())
                    .ok_or_else(|| fail("choose an exact attempt-NNN identity"))?
                    .to_owned();
                let identity = format!("{}::{attempt}", reference.run_id);
                let matches = value
                    .get("attempts")
                    .and_then(Value::as_array)
                    .map(|rows| {
                        rows.iter()
                            .filter(|row| {
                                row.get("attempt_id").and_then(Value::as_str) == Some(&attempt)
                                    && row.get("identity").and_then(Value::as_str)
                                        == Some(&identity)
                            })
                            .count()
                    })
                    .unwrap_or(0);
                if matches == 0 {
                    return Err(fail("current Attempt is absent from the Run listing"));
                }
                if matches != 1 {
                    return Err(fail("Run listing contains duplicate exact Attempts"));
                }
                attempt_read(*reference, attempt, query)
            }
            Pending::Attempt {
                project,
                run,
                attempt,
            } => {
                let value = response?;
                observation::bound_response(
                    &value,
                    &[
                        ("project", json!(project)),
                        ("run_id", json!(run)),
                        ("attempt_id", json!(attempt)),
                    ],
                    "read response differs from the requested exact Run/Attempt",
                )?;
                Ok(Step::Complete(value))
            }
        }
    }
}
/// The only effect shell in this module: bounded authenticated GETs, using the
/// existing transport's no-redirect/no-retry policy. Metrics/logs stay intact.
/// An explicit provider read for one Attempt; ordinary status and logs never do this.
pub fn provider_diagnostics(
    client: &Client,
    saved: Option<&Value>,
    selection: Selection<'_>,
    lines: u32,
) -> Result<Value, Error> {
    if !(1..=2000).contains(&lines) {
        return Err(fail("diagnose requires 1..2000 lines"));
    }
    let mut step = observation::begin(client.base_url(), saved, selection)?;
    let reference = loop {
        match step {
            observation::Step::Complete(reference) => break reference,
            observation::Step::Read(read) => {
                let value = client.get(read.path())?;
                step = read.accept(value)?;
            }
        }
    };
    let project = observation::segment(&reference.project)?;
    let run = observation::segment(&reference.run_id)?;
    let attempt = match reference.attempt_id {
        Some(attempt) => attempt,
        None => client.get(&format!("/api/runs/{project}/{run}"))?["current_attempt_id"]
            .as_str()
            .ok_or_else(|| fail("this Run has no current Attempt to diagnose"))?
            .to_owned(),
    };
    let attempt = observation::segment(&attempt)?;
    client.post(
        &format!(
            "/api/runs/{project}/{run}/attempts/{attempt}/provider-diagnostics/refresh?lines={lines}"
        ),
        &serde_json::json!({}),
    )
}
pub fn observe(
    client: &Client,
    saved: Option<&Value>,
    selection: Selection<'_>,
    view: View,
) -> Result<Value, Error> {
    let mut step = begin(client.base_url(), saved, selection, view)?;
    loop {
        match step {
            Step::Complete(value) => return Ok(value),
            Step::Read(read) => {
                let result = client.get(read.path());
                step = read.accept(result)?;
            }
        }
    }
}

#[cfg(test)]
mod pending_tests;

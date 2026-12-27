//! Multi-run condition waiting with optional scheduler refresh.
use crate::{Client, Error, observation::Selection, presentation, read, status, submissions};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

mod polling;
pub use polling::run;

pub const CONDITIONS: &str = "running, terminal, succeeded, results-ready, or step>=N";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitUntil {
    Running,
    Terminal,
    Succeeded,
    ResultsReady,
    StepAtLeast(i64),
}

impl WaitUntil {
    pub fn parse(raw: &str) -> Result<Self, Error> {
        let invalid = || Error::Submit(format!("invalid --until '{raw}': expected {CONDITIONS}"));
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "running" => Ok(Self::Running),
            "terminal" | "done" | "finished" => Ok(Self::Terminal),
            "succeeded" | "success" | "ok" => Ok(Self::Succeeded),
            "results-ready" => Ok(Self::ResultsReady),
            _ => {
                if let Some(rest) = s
                    .strip_prefix("step>=")
                    .or_else(|| s.strip_prefix("step:"))
                    .or_else(|| s.strip_prefix("step="))
                {
                    let n: i64 = rest.trim().parse().map_err(|_| invalid())?;
                    if n < 0 {
                        return Err(Error::Submit(format!(
                            "invalid --until '{raw}': step must be >= 0"
                        )));
                    }
                    Ok(Self::StepAtLeast(n))
                } else {
                    Err(invalid())
                }
            }
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Running => "running".into(),
            Self::Terminal => "terminal".into(),
            Self::Succeeded => "succeeded".into(),
            Self::ResultsReady => "results-ready".into(),
            Self::StepAtLeast(n) => format!("step>={n}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaitTarget {
    pub project: String,
    pub run_id: String,
    pub attempt: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunOutcome {
    Pending,
    Satisfied,
    FailedEarly,
}

fn scheduler_state(val: &Value) -> String {
    let raw = val["run_state"]
        .as_str()
        .or_else(|| val["scheduler"]["state"].as_str())
        .or_else(|| val["status"].as_str())
        .unwrap_or("UNKNOWN");
    if !raw.is_empty() && !matches!(raw, "NOT_OBSERVED" | "NOT_SUBMITTED" | "UNKNOWN") {
        return raw.to_owned();
    }
    let prep = &val["preparation"];
    if prep.is_object() {
        let prep_status = prep["status"].as_str().unwrap_or("");
        if matches!(
            prep_status,
            "PREPARED"
                | "PREPARING"
                | "AWAITING_CONFIRMATION"
                | "BUILDING"
                | "READY"
                | "ABANDONED"
                | "FAILED"
                | "BLOCKED"
        ) || prep["abandoned"] == true
            || val["preparation_id"].is_string()
        {
            if let Some(classified) = crate::observation::pending_status(val) {
                return classified.state.to_owned();
            }
        }
    }
    raw.to_owned()
}

fn current_step(val: &Value) -> Option<i64> {
    let step = val
        .pointer("/model/step")
        .or_else(|| val.pointer("/model/detail/step"))?;
    step.as_i64()
        .or_else(|| step.as_u64().and_then(|u| i64::try_from(u).ok()))
        .or_else(|| step.as_f64().map(|f| f.floor() as i64))
}

fn is_terminal(state: &str) -> bool {
    matches!(
        state,
        "SUCCEEDED" | "FAILED" | "CANCELLED" | "PREEMPTED" | "TIMEOUT" | "UNVERIFIED"
    )
}

fn is_failure(state: &str) -> bool {
    matches!(
        state,
        "FAILED" | "CANCELLED" | "PREEMPTED" | "TIMEOUT" | "UNVERIFIED"
    )
}

pub fn evaluate_run(val: &Value, until: WaitUntil) -> RunOutcome {
    let state_str = scheduler_state(val);
    let state = state_str.as_str();
    match until {
        WaitUntil::Running => {
            if state == "RUNNING" || state == "SUCCEEDED" {
                RunOutcome::Satisfied
            } else if is_failure(state) {
                RunOutcome::FailedEarly
            } else {
                RunOutcome::Pending
            }
        }
        WaitUntil::Terminal => {
            if is_terminal(state) {
                if is_failure(state) {
                    RunOutcome::FailedEarly
                } else {
                    RunOutcome::Satisfied
                }
            } else {
                RunOutcome::Pending
            }
        }
        WaitUntil::Succeeded => {
            if state == "SUCCEEDED" {
                RunOutcome::Satisfied
            } else if is_failure(state) {
                RunOutcome::FailedEarly
            } else {
                RunOutcome::Pending
            }
        }
        WaitUntil::ResultsReady => {
            if is_failure(state)
                || matches!(
                    val["publication"]["status"].as_str(),
                    Some("RELEASING" | "RELEASED")
                )
            {
                RunOutcome::FailedEarly
            } else if state == "SUCCEEDED"
                && val["attempt_id"].is_string()
                && val["publication"]["download_available"] == true
            {
                RunOutcome::Satisfied
            } else {
                RunOutcome::Pending
            }
        }
        WaitUntil::StepAtLeast(target) => {
            // A failure after the target step is still a failure the caller must see.
            if is_failure(state) {
                RunOutcome::FailedEarly
            } else if current_step(val).is_some_and(|s| s >= target) || state == "SUCCEEDED" {
                RunOutcome::Satisfied
            } else {
                RunOutcome::Pending
            }
        }
    }
}

/// As [`evaluate_run`], for a target that follows the current Attempt. The server sends the
/// next Attempt of some ended Runs by itself, and such a Run goes on. A caller that chose the
/// Attempt, or waits for its results, still learns of its end.
fn evaluate_target(target: &WaitTarget, val: &Value, until: WaitUntil) -> RunOutcome {
    let goes_on = val["continuation_pending"] == true
        && target.attempt.is_none()
        && until != WaitUntil::ResultsReady;
    match evaluate_run(val, until) {
        RunOutcome::FailedEarly if goes_on => RunOutcome::Pending,
        outcome => outcome,
    }
}

/// Decide `(done_ok, done_fail)` for the current batch of `RunOutcome`s.
/// Under `--any --until terminal`, ANY terminal state (including `FAILED`, `CANCELLED`,
/// `PREEMPTED`, or `TIMEOUT`) satisfies the "a watched Run became terminal" wakeup condition
/// immediately without waiting for sibling still-running jobs to finish.
pub fn decide_batch(until: WaitUntil, any: bool, outcomes: &[RunOutcome]) -> (bool, bool) {
    let satisfied_count = outcomes
        .iter()
        .filter(|&&o| o == RunOutcome::Satisfied)
        .count();
    let has_failed = outcomes.contains(&RunOutcome::FailedEarly);
    let all_done = outcomes.iter().all(|&o| o != RunOutcome::Pending);

    let done_ok = if any {
        match until {
            WaitUntil::Terminal => satisfied_count > 0 && !has_failed,
            _ => satisfied_count > 0,
        }
    } else {
        satisfied_count == outcomes.len()
    };

    let done_fail = if any {
        match until {
            WaitUntil::Terminal => has_failed,
            _ => !done_ok && all_done && has_failed,
        }
    } else {
        all_done && has_failed
    };

    (done_ok, done_fail)
}

pub struct Options {
    pub until: WaitUntil,
    pub any: bool,
    pub timeout: Duration,
    pub interval: Duration,
    pub tail_lines: i64,
}

#[derive(Debug)]
pub struct WaitResult {
    pub value: Value,
    pub exit_ok: bool,
}

#[derive(Debug, thiserror::Error)]
#[error("{exit}")]
pub(crate) struct FailedWait {
    #[source]
    exit: crate::feedback::WaitExit,
    pub(crate) states: String,
    pub(crate) busy: String,
}

impl WaitResult {
    pub fn failure(&self) -> Option<Box<dyn std::error::Error>> {
        use crate::feedback::WaitExit;
        if self.exit_ok {
            return None;
        }
        if self.value["status"] == "TIMEOUT" {
            return Some(WaitExit::Timeout.into());
        }

        // Only fixed labels from failed rows may reach feedback. A batch can
        // include successful and still pending siblings as well.
        let mut states = std::collections::BTreeSet::new();
        let mut busy = std::collections::BTreeSet::new();
        for row in self.value["runs"].as_array().into_iter().flatten() {
            if let Some(reads) = row["submission_busy"].as_object() {
                let role = if row["outcome"] == "FAILED" {
                    "FAILED_TARGET"
                } else {
                    "SIBLING"
                };
                for op in [
                    "RUN",
                    "ATTEMPTS",
                    "ATTEMPT",
                    "COLLECTION",
                    "TRACKING",
                    "PREPARATION",
                    "SUBMISSIONS",
                    "PROGRESS",
                    "STATUS",
                    "LOOKUP",
                    "REFRESH",
                    "LOGS",
                ] {
                    let recovery = match reads.get(op).and_then(Value::as_str) {
                        Some("RECOVERED") => "RECOVERED",
                        Some("UNCONFIRMED") => "UNCONFIRMED",
                        _ => continue,
                    };
                    busy.insert(format!("{role} {op} {recovery}"));
                }
            }
            if row["outcome"] != "FAILED" {
                continue;
            }
            states.insert(match row["state"].as_str() {
                Some("FAILED") => "FAILED",
                Some("CANCELLED") => "CANCELLED",
                Some("PREEMPTED") => "PREEMPTED",
                Some("TIMEOUT") => "TIMEOUT",
                Some("UNVERIFIED") => "UNVERIFIED",
                _ if matches!(
                    row["publication"]["status"].as_str(),
                    Some("RELEASING" | "RELEASED")
                ) =>
                {
                    "RESULTS_UNAVAILABLE"
                }
                _ => "UNKNOWN",
            });
        }
        if states.is_empty() {
            return Some(WaitExit::Failed.into());
        }
        Some(
            FailedWait {
                exit: WaitExit::Failed,
                states: states.into_iter().collect::<Vec<_>>().join(","),
                busy: busy.into_iter().collect::<Vec<_>>().join(","),
            }
            .into(),
        )
    }
}

/// Maximum consecutive transient API/gateway failures tolerated by `ml-exp wait`
/// before giving up (~105s total exponential backoff window across reverse-proxy
/// reloads, brief `HTTP 502/503/504` blips, or transient network drops).
const MAX_TRANSIENT_POLL_ERRORS: u32 = 10;

fn transient_poll_backoff(consecutive_errors: u32) -> Duration {
    match consecutive_errors {
        0 | 1 => Duration::from_secs(1),
        2 => Duration::from_secs(2),
        3 => Duration::from_secs(4),
        4 => Duration::from_secs(8),
        _ => Duration::from_secs(15),
    }
}

fn refresh_submission(
    cache: &mut Option<Option<String>>,
    target: &WaitTarget,
    get: impl FnOnce(&str) -> Result<Value, Error>,
) -> Option<String> {
    if let Some(cached) = cache {
        return cached.clone();
    }
    let path = format!("/api/runs/{}/{}/submission", target.project, target.run_id);
    let found = match get(&path) {
        // Leave the lookup pending for the next normal poll. Never replay a submission.
        Err(err) if crate::transport::is_transient_poll_error(&err) => return None,
        Ok(value)
            if value["project"] == target.project
                && value["run_id"] == target.run_id
                && target
                    .attempt
                    .as_deref()
                    .is_none_or(|id| value["attempt_id"] == id) =>
        {
            value["submission_id"]
                .as_str()
                .filter(|id| ml_exp_core::operations::validate_action_id(id).is_ok())
                .map(str::to_owned)
        }
        _ => None,
    };
    *cache = Some(found.clone());
    found
}

#[cfg(test)]
mod tests;

#[cfg(test)]
fn busy_error() -> Error {
    use ml_exp_core::diagnostic::HttpFailure;
    let failure = HttpFailure::from_response(503, Some("SUBMISSION_BUSY"), None, b"", "", 0);
    Error::Http(Box::new(failure))
}

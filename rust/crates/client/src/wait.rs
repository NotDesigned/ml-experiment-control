//! Multi-run condition waiting with optional scheduler refresh.
use crate::{Client, Error, observation::Selection, presentation, read, status, submissions};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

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

pub fn run(
    client: &Client,
    health: &Value,
    targets: &[WaitTarget],
    options: &Options,
    mut on_event: impl FnMut(&str),
) -> Result<WaitResult, Error> {
    if targets.is_empty() {
        return Err(Error::Submit(
            "specify at least one Run: `ml-exp wait <RUN>...`".into(),
        ));
    }
    let mut targets = targets.to_vec();
    let started = Instant::now();
    let interval = options.interval.max(Duration::from_secs(2));
    let mut last_line: Vec<String> = vec![String::new(); targets.len()];
    let mut latest_status: Vec<Value> = vec![Value::Null; targets.len()];
    let mut outcomes: Vec<RunOutcome> = vec![RunOutcome::Pending; targets.len()];

    let can_refresh = health
        .get("capabilities")
        .and_then(Value::as_array)
        .is_some_and(|caps| caps.iter().any(|v| v == "native-scheduler-observation.v1"));
    let mut submission_ids: Vec<Option<Option<String>>> = vec![None; targets.len()];
    let mut poll_round: u64 = 0;
    // Per Run, so a healthy sibling cannot hide one that never recovers.
    let mut transient_errors: Vec<u32> = vec![0; targets.len()];

    let mut refresh_target = |idx: usize, target: &WaitTarget| -> bool {
        if !can_refresh || (options.until == WaitUntil::ResultsReady && target.attempt.is_none()) {
            return false;
        }
        let Some(id) =
            refresh_submission(&mut submission_ids[idx], target, |path| client.get(path))
        else {
            return false;
        };
        let Ok(plan) = submissions::plan(submissions::Command::Refresh { submission: &id }) else {
            return false;
        };
        submissions::execute(client, &plan, health).is_ok()
    };

    loop {
        let mut transient_retry_scheduled = false;
        for (idx, target) in targets.iter_mut().enumerate() {
            if outcomes[idx] != RunOutcome::Pending {
                continue;
            }
            let waiting_for_publication = options.until == WaitUntil::ResultsReady
                && scheduler_state(&latest_status[idx]) == "SUCCEEDED";
            if poll_round > 0 && !waiting_for_publication {
                let _ = refresh_target(idx, target);
            }
            let sel = Selection {
                project: Some(target.project.as_str()),
                run: Some(target.run_id.as_str()),
                attempt: target.attempt.as_deref(),
            };
            let mut val = match status::observe(client, health, None, sel, false) {
                Ok(val) => {
                    if transient_errors[idx] > 0 {
                        on_event(&format!(
                            "[wait] API connection recovered after {} transient error(s)",
                            transient_errors[idx]
                        ));
                        transient_errors[idx] = 0;
                    }
                    val
                }
                Err(err) => {
                    let within_timeout =
                        options.timeout == Duration::ZERO || started.elapsed() < options.timeout;
                    if crate::transport::is_transient_poll_error(&err)
                        && transient_errors[idx] < MAX_TRANSIENT_POLL_ERRORS
                        && within_timeout
                    {
                        transient_errors[idx] += 1;
                        let raw_backoff = transient_poll_backoff(transient_errors[idx]);
                        let sleep_for = if options.timeout > Duration::ZERO {
                            options
                                .timeout
                                .saturating_sub(started.elapsed())
                                .min(raw_backoff)
                        } else {
                            raw_backoff
                        };
                        on_event(&format!(
                            "[wait] transient API error ({err}); retrying in {}s ({}/{MAX_TRANSIENT_POLL_ERRORS})...",
                            sleep_for.as_secs().max(1),
                            transient_errors[idx]
                        ));
                        if !sleep_for.is_zero() {
                            std::thread::sleep(sleep_for);
                        }
                        transient_retry_scheduled = true;
                        break;
                    }
                    return Err(err);
                }
            };
            // Keep subsequent polls and failure logs on the first observed Attempt.
            if options.until == WaitUntil::ResultsReady && target.attempt.is_none() {
                target.attempt = val["attempt_id"].as_str().map(str::to_owned);
            }
            // If cached status is UNKNOWN on the first poll (e.g. immediately
            // after cancel while the backend was still Stopping), trigger one
            // read-only scheduler refresh and re-read before printing/waiting.
            if poll_round == 0 && scheduler_state(&val) == "UNKNOWN" && refresh_target(idx, target)
            {
                let sel_again = Selection {
                    project: Some(target.project.as_str()),
                    run: Some(target.run_id.as_str()),
                    attempt: target.attempt.as_deref(),
                };
                if let Ok(refreshed) = status::observe(client, health, None, sel_again, false) {
                    val = refreshed;
                }
            }
            let state = scheduler_state(&val);
            let step_str = current_step(&val)
                .map(|s| format!(" step={s}"))
                .unwrap_or_default();
            let publication = if options.until == WaitUntil::ResultsReady {
                format!(
                    " download_available={}",
                    val["publication"]["download_available"] == true
                )
            } else {
                String::new()
            };
            let summary_line =
                format!("[wait] {} -> {state}{step_str}{publication}", target.run_id);
            if summary_line != last_line[idx] {
                on_event(&summary_line);
                last_line[idx] = summary_line;
            }
            outcomes[idx] = evaluate_run(&val, options.until);
            latest_status[idx] = val;
        }
        if transient_retry_scheduled {
            continue;
        }
        poll_round = poll_round.saturating_add(1);

        let (done_ok, done_fail) = decide_batch(options.until, options.any, &outcomes);
        let timed_out = !done_ok
            && !done_fail
            && options.timeout > Duration::ZERO
            && started.elapsed() >= options.timeout;

        if done_ok || done_fail || timed_out {
            let mut rows = Vec::with_capacity(targets.len());
            for (idx, target) in targets.iter().enumerate() {
                let st = &latest_status[idx];
                let state = scheduler_state(st);
                let mut row = json!({
                    "project": target.project,
                    "run_id": target.run_id,
                    "attempt_id": st["attempt_id"],
                    "state": state.as_str(),
                    "step": current_step(st),
                    "outcome": match outcomes[idx] {
                        RunOutcome::Satisfied => "SATISFIED",
                        RunOutcome::FailedEarly => "FAILED",
                        RunOutcome::Pending if timed_out => "TIMEOUT",
                        RunOutcome::Pending => "PENDING",
                    },
                });
                if options.until == WaitUntil::ResultsReady {
                    row["publication"] = st["publication"].clone();
                }
                if outcomes[idx] == RunOutcome::FailedEarly && options.tail_lines > 0 {
                    let sel = Selection {
                        project: Some(target.project.as_str()),
                        run: Some(target.run_id.as_str()),
                        attempt: target.attempt.as_deref(),
                    };
                    if let Ok(logs) = read::observe(
                        client,
                        None,
                        sel,
                        read::View::Logs {
                            stream: "both".into(),
                            lines: options.tail_lines,
                            head: false,
                        },
                    ) {
                        let mut rendered = presentation::logs(&logs, "both");
                        if rendered.trim().is_empty() && logs["launch_error"].is_object() {
                            rendered = presentation::empty_logs_hint(&logs, "both", None);
                        }
                        if !rendered.trim().is_empty() {
                            on_event(&format!(
                                "[wait] {} failed ({state}); tail logs:\n{rendered}",
                                target.run_id
                            ));
                            row["tail_logs"] = json!(rendered);
                        }
                    }
                }
                rows.push(row);
            }
            let reason = if done_ok {
                "SATISFIED"
            } else if done_fail {
                "FAILED"
            } else {
                "TIMEOUT"
            };
            return Ok(WaitResult {
                value: json!({
                    "until": options.until.label(),
                    "any": options.any,
                    "status": reason,
                    "elapsed_seconds": started.elapsed().as_secs(),
                    "runs": rows,
                }),
                exit_ok: done_ok,
            });
        }

        let sleep_for = if options.timeout > Duration::ZERO {
            options
                .timeout
                .saturating_sub(started.elapsed())
                .min(interval)
        } else {
            interval
        };
        std::thread::sleep(sleep_for);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_lookup_allows_scheduler_refresh_on_next_poll() {
        let target = WaitTarget {
            project: "sample".into(),
            run_id: "trial".into(),
            attempt: None,
        };
        let mut cache = None;
        let busy = ml_exp_core::diagnostic::HttpFailure::from_response(
            503,
            Some("SUBMISSION_BUSY"),
            None,
            b"",
            "",
            0,
        );
        assert_eq!(
            refresh_submission(&mut cache, &target, |_| Err(Error::Http(Box::new(busy)))),
            None
        );
        assert!(cache.is_none());

        let id = "action-0123456789abcdef";
        let response = json!({
            "project":"sample", "run_id":"trial", "attempt_id":"attempt-001", "submission_id":id
        });
        let recovered = refresh_submission(&mut cache, &target, |path| {
            assert_eq!(path, "/api/runs/sample/trial/submission");
            Ok(response.clone())
        });
        assert_eq!(recovered.as_deref(), Some(id));
        assert_eq!(
            refresh_submission(&mut cache, &target, |_| panic!("unexpected lookup")),
            recovered
        );

        let exact = WaitTarget {
            attempt: Some("attempt-002".into()),
            ..target
        };
        assert_eq!(
            refresh_submission(&mut None, &exact, |_| Ok(response)),
            None
        );
    }

    #[test]
    fn parses_until_conditions() {
        assert_eq!(WaitUntil::parse("running").unwrap(), WaitUntil::Running);
        assert_eq!(WaitUntil::parse("terminal").unwrap(), WaitUntil::Terminal);
        assert_eq!(
            WaitUntil::parse("step>=500").unwrap(),
            WaitUntil::StepAtLeast(500)
        );
        assert_eq!(
            WaitUntil::parse("step>=0").unwrap(),
            WaitUntil::StepAtLeast(0)
        );
        assert!(WaitUntil::parse("step>=-1").is_err());
        assert!(WaitUntil::parse("bogus").is_err());
    }

    #[test]
    fn wait_does_not_finish_on_slurm_success_alone() {
        for until in [
            WaitUntil::Succeeded,
            WaitUntil::Terminal,
            WaitUntil::StepAtLeast(99),
        ] {
            let mut v = json!({"scheduler":{"state":"SUCCEEDED"}, "run_state":"FINALIZING"});
            assert_eq!(evaluate_run(&v, until), RunOutcome::Pending);
            v["run_state"] = json!("UNVERIFIED");
            assert_eq!(evaluate_run(&v, until), RunOutcome::FailedEarly);
            v["run_state"] = json!("SUCCEEDED");
            assert_eq!(evaluate_run(&v, until), RunOutcome::Satisfied);
        }
    }

    #[test]
    fn evaluates_run_outcomes_correctly() {
        let queued = json!({"scheduler": {"state": "QUEUED"}, "model": {"step": null}});
        let running_100 = json!({"scheduler": {"state": "RUNNING"}, "model": {"step": 100}});
        let running_500 = json!({"scheduler": {"state": "RUNNING"}, "model": {"step": 500}});
        let failed = json!({"scheduler": {"state": "FAILED"}, "model": {"step": 120}});
        let succeeded = json!({"scheduler": {"state": "SUCCEEDED"}, "model": {"step": 1000}});

        assert_eq!(
            evaluate_run(&queued, WaitUntil::Running),
            RunOutcome::Pending
        );
        assert_eq!(
            evaluate_run(&running_100, WaitUntil::Running),
            RunOutcome::Satisfied
        );
        assert_eq!(
            evaluate_run(&failed, WaitUntil::Running),
            RunOutcome::FailedEarly
        );

        assert_eq!(
            evaluate_run(&running_100, WaitUntil::StepAtLeast(500)),
            RunOutcome::Pending
        );
        assert_eq!(
            evaluate_run(&running_500, WaitUntil::StepAtLeast(500)),
            RunOutcome::Satisfied
        );
        assert_eq!(
            evaluate_run(&failed, WaitUntil::StepAtLeast(500)),
            RunOutcome::FailedEarly
        );
        let mut failed_past_target = running_500.clone();
        failed_past_target["run_state"] = json!("FAILED");
        assert_eq!(
            evaluate_run(&failed_past_target, WaitUntil::StepAtLeast(500)),
            RunOutcome::FailedEarly
        );

        assert_eq!(
            evaluate_run(&running_500, WaitUntil::Terminal),
            RunOutcome::Pending
        );
        assert_eq!(
            evaluate_run(&succeeded, WaitUntil::Terminal),
            RunOutcome::Satisfied
        );
        assert_eq!(
            evaluate_run(&failed, WaitUntil::Terminal),
            RunOutcome::FailedEarly
        );
        let timed_out_run = json!({"scheduler": {"state": "TIMEOUT"}, "model": {"step": 80}});
        assert_eq!(
            evaluate_run(&timed_out_run, WaitUntil::Terminal),
            RunOutcome::FailedEarly
        );
        let image_failed = json!({
            "scheduler": {"state": "NOT_SUBMITTED"},
            "preparation": {
                "status": "PREPARED",
                "runtime": {
                    "status": "RECONCILE_REQUIRED",
                    "build_error": {"code": "PAI_DSW_BUILD_FAILED"}
                }
            }
        });
        assert_eq!(
            evaluate_run(&image_failed, WaitUntil::Terminal),
            RunOutcome::FailedEarly
        );
    }

    #[test]
    fn results_ready_respects_run_and_retention_state() {
        let until = WaitUntil::parse("results-ready").unwrap();
        let mut status = json!({"run_state":"SUCCEEDED"});
        assert_eq!(evaluate_run(&status, until), RunOutcome::Pending);
        for phase in ["RELEASING", "RELEASED"] {
            status["publication"] = json!({"status":phase,"download_available":false});
            assert_eq!(evaluate_run(&status, until), RunOutcome::FailedEarly);
        }
        status["publication"] = json!({"status":"AVAILABLE","download_available":true});
        status["run_state"] = json!("FINALIZING");
        assert_eq!(evaluate_run(&status, until), RunOutcome::Pending);
        status["run_state"] = json!("FAILED");
        assert_eq!(evaluate_run(&status, until), RunOutcome::FailedEarly);
    }

    #[test]
    fn waiting_for_all_keeps_unfinished_siblings_after_a_failure() {
        use RunOutcome::{FailedEarly, Pending, Satisfied};
        for until in [WaitUntil::Terminal, WaitUntil::Succeeded] {
            assert_eq!(
                decide_batch(until, false, &[FailedEarly, Pending]),
                (false, false)
            );
            assert_eq!(
                decide_batch(until, false, &[FailedEarly, Satisfied]),
                (false, true)
            );
        }
    }

    #[test]
    fn any_until_terminal_returns_immediately_when_a_subtask_fails() {
        // One sub-task FAILED while two long training jobs remain RUNNING:
        // `--any --until terminal` must wake up immediately with `done_fail = true`.
        let outcomes = [
            RunOutcome::Pending,
            RunOutcome::Pending,
            RunOutcome::FailedEarly,
        ];
        assert_eq!(
            decide_batch(WaitUntil::Terminal, true, &outcomes),
            (false, true)
        );

        // One sub-task SUCCEEDED while others remain RUNNING:
        let ok_outcomes = [
            RunOutcome::Pending,
            RunOutcome::Satisfied,
            RunOutcome::Pending,
        ];
        assert_eq!(
            decide_batch(WaitUntil::Terminal, true, &ok_outcomes),
            (true, false)
        );

        // Under `--any --until succeeded`, one early failure does NOT abort while sibling candidates run,
        // unless all candidates fail.
        assert_eq!(
            decide_batch(WaitUntil::Succeeded, true, &outcomes),
            (false, false)
        );
        assert_eq!(
            decide_batch(
                WaitUntil::Succeeded,
                true,
                &[RunOutcome::FailedEarly, RunOutcome::FailedEarly]
            ),
            (false, true)
        );
    }

    #[test]
    fn wait_rides_through_sustained_503_outage_beyond_single_get_retries() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let server_reqs = Arc::clone(&requests);

        let server = std::thread::spawn(move || {
            // Serve 4 consecutive 503s (exceeds Client::get's 1 + 2 = 3 attempts,
            // forcing status::observe to return Err(Http(503)) into wait::run),
            // then serve RUNNING on poll 1 after recovery, then SUCCEEDED on poll 2.
            loop {
                let Ok((mut socket, _)) = listener.accept() else {
                    break;
                };
                let idx = server_reqs.fetch_add(1, Ordering::SeqCst);
                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                while !buf.ends_with(b"\r\n\r\n") && socket.read(&mut byte).unwrap_or(0) == 1 {
                    buf.push(byte[0]);
                    if buf.len() > 8192 {
                        break;
                    }
                }
                let req_line = String::from_utf8_lossy(&buf);
                let first_line = req_line.lines().next().unwrap_or("");
                if idx < 4 {
                    let body = br#"<html>503 Service Temporarily Unavailable</html>"#;
                    let _ = write!(
                        socket,
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = socket.write_all(body);
                    continue;
                }
                // After idx >= 4, first 3 GETs form poll round 0 (RUNNING), next 3 GETs form poll round 1 (SUCCEEDED).
                let state = if idx < 7 { "RUNNING" } else { "SUCCEEDED" };
                let json_body = if first_line.contains("/attempts/attempt-001/collection") {
                    json!({"project":"p","run_id":"r","attempt_id":"attempt-001","status":"NOT_OBSERVED"})
                } else if first_line.contains("/attempts ") {
                    json!({
                        "project":"p",
                        "run_id":"r",
                        "current_attempt_id":"attempt-001",
                        "attempts":[{"attempt_id":"attempt-001","identity":"r::attempt-001","state":state}]
                    })
                } else {
                    json!({
                        "project":"p",
                        "run_id":"r",
                        "evidence":{"scheduler":{"attempt_id":"attempt-001","state":state}}
                    })
                };
                let encoded = serde_json::to_vec(&json_body).unwrap();
                let _ = write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    encoded.len()
                );
                let _ = socket.write_all(&encoded);
                if idx >= 9 {
                    break;
                }
            }
        });

        let client = Client::new(&base, "test-wait-token".into()).unwrap();
        let targets = vec![WaitTarget {
            project: "p".into(),
            run_id: "r".into(),
            attempt: None,
        }];
        let opts = Options {
            until: WaitUntil::Terminal,
            any: false,
            timeout: Duration::from_secs(30),
            interval: Duration::from_secs(2),
            tail_lines: 0,
        };
        let mut events = Vec::new();
        let res = run(&client, &json!({}), &targets, &opts, |e| {
            events.push(e.to_owned())
        })
        .unwrap();
        assert!(res.exit_ok, "expected exit_ok=true, got: {:?}", res.value);
        assert_eq!(res.value["status"], "SATISFIED");
        assert!(
            events.iter().any(|e| e.contains("transient API error")),
            "expected transient retry notice in events: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| e.contains("API connection recovered")),
            "expected recovery notice in events: {events:?}"
        );
        server.join().unwrap();
    }

    #[test]
    fn a_healthy_sibling_does_not_hide_a_run_that_never_recovers() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        // Detached: it serves until the test process ends.
        std::thread::spawn(move || {
            while let Ok((mut socket, _)) = listener.accept() {
                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                while !buf.ends_with(b"\r\n\r\n") && socket.read(&mut byte).unwrap_or(0) == 1 {
                    buf.push(byte[0]);
                }
                let request = String::from_utf8_lossy(&buf);
                let line = request.lines().next().unwrap_or("");
                let (status, body) = if line.contains("broken") {
                    ("503 Service Unavailable", json!({}))
                } else if line.contains("/collection") {
                    (
                        "200 OK",
                        json!({"project":"p","run_id":"healthy","attempt_id":"attempt-001","status":"NOT_OBSERVED"}),
                    )
                } else if line.contains("/attempts ") {
                    (
                        "200 OK",
                        json!({"project":"p","run_id":"healthy","current_attempt_id":"attempt-001",
                            "attempts":[{"attempt_id":"attempt-001","identity":"healthy::attempt-001","state":"RUNNING"}]}),
                    )
                } else {
                    (
                        "200 OK",
                        json!({"project":"p","run_id":"healthy",
                            "evidence":{"scheduler":{"attempt_id":"attempt-001","state":"RUNNING"}}}),
                    )
                };
                let body = body.to_string();
                let _ = write!(
                    socket,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });

        let client = Client::new(&base, "test-wait-token".into()).unwrap();
        let target = |run: &str| WaitTarget {
            project: "p".into(),
            run_id: run.into(),
            attempt: None,
        };
        let opts = Options {
            until: WaitUntil::Terminal,
            any: false,
            timeout: Duration::from_secs(20),
            interval: Duration::from_secs(2),
            tail_lines: 0,
        };
        let mut retries = Vec::new();
        let _ = run(
            &client,
            &json!({}),
            &[target("healthy"), target("broken")],
            &opts,
            |e| {
                assert!(!e.contains("recovered"), "{e}");
                if e.contains("transient API error") {
                    retries.push(e.to_owned());
                }
            },
        );
        assert!(retries[1].contains("(2/"), "{retries:?}");
    }
}

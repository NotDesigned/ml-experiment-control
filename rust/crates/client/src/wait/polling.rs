//! Poll the targets until the condition holds.
use super::*;

pub fn run(
    client: &Client,
    health: &Value,
    targets: &[WaitTarget],
    options: &Options,
    on_event: impl FnMut(&str),
) -> Result<WaitResult, Error> {
    let started = Instant::now();
    poll(
        health,
        targets,
        options,
        on_event,
        |request| match request {
            Request::Lookup(path) => client.get(path),
            Request::Refresh(plan) => submissions::execute(client, plan, health),
            Request::Status(sel) => status::observe(client, health, None, sel, false),
            Request::Logs(sel) => read::observe(
                client,
                None,
                sel,
                read::View::Logs {
                    stream: "both".into(),
                    lines: options.tail_lines,
                    head: false,
                },
            ),
        },
        || started.elapsed(),
        std::thread::sleep,
    )
}

enum Request<'a> {
    Lookup(&'a str),
    Refresh(&'a submissions::Plan),
    Status(Selection<'a>),
    Logs(Selection<'a>),
}

fn poll(
    health: &Value,
    targets: &[WaitTarget],
    options: &Options,
    mut on_event: impl FnMut(&str),
    request: impl Fn(Request<'_>) -> Result<Value, Error>,
    elapsed: impl Fn() -> Duration,
    sleep: impl Fn(Duration),
) -> Result<WaitResult, Error> {
    if targets.is_empty() {
        return Err(Error::Submit(
            "specify at least one Run: `ml-exp wait <RUN>...`".into(),
        ));
    }
    let mut targets = targets.to_vec();
    let interval = options.interval.max(Duration::from_secs(2));
    let mut last_line: Vec<String> = vec![String::new(); targets.len()];
    let mut latest_status: Vec<Value> = vec![Value::Null; targets.len()];
    let mut outcomes: Vec<RunOutcome> = vec![RunOutcome::Pending; targets.len()];

    let can_refresh = crate::session::offers(health, "native-scheduler-observation.v1");
    let mut refreshes: Vec<Option<Option<Refresh>>> = vec![None; targets.len()];
    let mut poll_round: u64 = 0;
    // Per Run, so a healthy sibling cannot hide one that never recovers.
    let mut transient_errors: Vec<u32> = vec![0; targets.len()];

    let refresh_target = |cache: &mut Option<Option<Refresh>>, target: &WaitTarget| -> bool {
        if !can_refresh || (options.until == WaitUntil::ResultsReady && target.attempt.is_none()) {
            return false;
        }
        let Some(id) = refresh_submission(cache, target, |path| request(Request::Lookup(path)))
        else {
            return false;
        };
        let Ok(plan) = submissions::plan(submissions::Command::Refresh { submission: &id }) else {
            return false;
        };
        cache
            .as_mut()
            .and_then(Option::as_mut)
            .is_some_and(|entry| entry.record(target, request(Request::Refresh(&plan))))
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
                let _ = refresh_target(&mut refreshes[idx], target);
            }
            let sel = Selection {
                project: Some(target.project.as_str()),
                run: Some(target.run_id.as_str()),
                attempt: target.attempt.as_deref(),
            };
            let mut val = match request(Request::Status(sel)) {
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
                        options.timeout == Duration::ZERO || elapsed() < options.timeout;
                    if crate::transport::is_transient_poll_error(&err)
                        && transient_errors[idx] < MAX_TRANSIENT_POLL_ERRORS
                        && within_timeout
                    {
                        transient_errors[idx] += 1;
                        let raw_backoff = transient_poll_backoff(transient_errors[idx]);
                        let sleep_for = if options.timeout > Duration::ZERO {
                            options.timeout.saturating_sub(elapsed()).min(raw_backoff)
                        } else {
                            raw_backoff
                        };
                        on_event(&format!(
                            "[wait] transient API error ({err}); retrying in {}s ({}/{MAX_TRANSIENT_POLL_ERRORS})...",
                            sleep_for.as_secs().max(1),
                            transient_errors[idx]
                        ));
                        if !sleep_for.is_zero() {
                            sleep(sleep_for);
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
            if poll_round == 0
                && scheduler_state(&val) == "UNKNOWN"
                && refresh_target(&mut refreshes[idx], target)
            {
                let sel_again = Selection {
                    project: Some(target.project.as_str()),
                    run: Some(target.run_id.as_str()),
                    attempt: target.attempt.as_deref(),
                };
                if let Ok(refreshed) = request(Request::Status(sel_again)) {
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
            outcomes[idx] = evaluate_target(target, &val, options.until);
            let goes_on = if outcomes[idx] == RunOutcome::Pending && is_failure(&state) {
                "; the server sends the next Attempt"
            } else {
                ""
            };
            let summary_line = format!(
                "[wait] {} -> {state}{step_str}{publication}{goes_on}",
                target.run_id
            );
            if summary_line != last_line[idx] {
                on_event(&summary_line);
                last_line[idx] = summary_line;
            }
            // A Run may continue on a different Attempt between refresh and status.
            match &refreshes[idx] {
                Some(Some(entry)) if val["attempt_id"] != entry.attempt => refreshes[idx] = None,
                Some(None) if val["attempt_id"] != latest_status[idx]["attempt_id"] => {
                    refreshes[idx] = None
                }
                _ => {}
            }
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
            && elapsed() >= options.timeout;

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
                    if let Ok(logs) = request(Request::Logs(sel)) {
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
                if let Some(Some(entry)) = &refreshes[idx] {
                    entry.annotate(&mut row);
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
                    "elapsed_seconds": elapsed().as_secs(),
                    "runs": rows,
                }),
                exit_ok: done_ok,
            });
        }

        let sleep_for = if options.timeout > Duration::ZERO {
            options.timeout.saturating_sub(elapsed()).min(interval)
        } else {
            interval
        };
        sleep(sleep_for);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_core::state::RunState;
    use std::cell::{Cell, RefCell};

    // Start with an accepted worker sample and a running scheduler record.
    // Only a scheduler probe can advance the record read by the status GET.
    fn wait_with_outage(recovers: bool, finishes: bool) -> WaitResult {
        let clock = Cell::new(Duration::ZERO);
        let scheduler = Cell::new(RunState::Running);
        let verified = Cell::new(false);
        let reads = RefCell::new(Vec::new());
        let target = WaitTarget {
            project: "sample".into(),
            run_id: "trial".into(),
            attempt: None,
        };
        let binding = json!({
            "project":"sample", "run_id":"trial", "attempt_id":"attempt-001",
            "submission_id":"action-0123456789abcdef"
        });
        let options = Options {
            until: WaitUntil::Succeeded,
            any: false,
            interval: Duration::from_secs(2),
            timeout: Duration::from_secs(5),
            tail_lines: 0,
        };
        let result = poll(
            &json!({"capabilities":["native-scheduler-observation.v1"]}),
            &[target],
            &options,
            |_| {},
            |request| match request {
                Request::Lookup(path) => {
                    assert_eq!(path, "/api/runs/sample/trial/submission");
                    Ok(binding.clone())
                }
                Request::Refresh(plan) => {
                    assert_eq!(
                        plan.path(),
                        "/api/submissions/action-0123456789abcdef/refresh"
                    );
                    let recovered = recovers && clock.get().as_secs() >= 4;
                    ml_exp_core::polling::refresh_slurm(
                        Some(scheduler.get()),
                        true,
                        || {
                            if recovered && finishes {
                                scheduler.set(RunState::Succeeded);
                            }
                            Ok(ml_exp_core::polling::JobProbe::ActiveOrFinished)
                        },
                        || panic!("already running"),
                        || {
                            if !recovered {
                                let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
                                    503,
                                    Some("WORKER_OBSERVATION_UNAVAILABLE"),
                                    None,
                                    b"",
                                    "",
                                    0,
                                );
                                return Err(Error::Http(Box::new(failure)));
                            }
                            verified.set(finishes);
                            Ok(binding.clone())
                        },
                    )
                }
                Request::Status(sel) => {
                    assert_eq!(sel.project, Some("sample"));
                    assert_eq!(sel.run, Some("trial"));
                    let state = match scheduler.get() {
                        RunState::Succeeded if verified.get() => "SUCCEEDED",
                        RunState::Succeeded => "FINALIZING",
                        _ => "RUNNING",
                    };
                    reads.borrow_mut().push((clock.get().as_secs(), state));
                    let mut status = binding.clone();
                    status["run_state"] = json!(state);
                    Ok(status)
                }
                Request::Logs(_) => panic!("no failed training"),
            },
            || clock.get(),
            |delay| {
                assert!(!delay.is_zero());
                clock.set(clock.get() + delay);
                assert!(clock.get() <= options.timeout);
            },
        )
        .unwrap();
        let mut expected = vec![(0, "RUNNING"), (2, "RUNNING")];
        if recovers && finishes {
            expected.push((4, "SUCCEEDED"));
        } else {
            expected.extend([(4, "RUNNING"), (5, "RUNNING")]);
        }
        assert_eq!(reads.into_inner(), expected);
        assert_eq!(result.value["runs"][0]["attempt_id"], "attempt-001");
        result
    }

    #[test]
    fn refresh_after_503_advances_the_same_attempt_to_verified_success() {
        let result = wait_with_outage(true, true);
        assert!(result.exit_ok);
        assert_eq!(result.value["status"], "SATISFIED");
        assert_eq!(result.value["elapsed_seconds"], 4);
        let row = &result.value["runs"][0];
        assert_eq!(row["state"], "SUCCEEDED");
        assert_eq!(row["outcome"], "SATISFIED");
        assert_eq!(row["observation_refresh"]["count"], 1);
        assert_eq!(row["observation_refresh"]["recovered"], true);
    }

    #[test]
    fn cached_running_and_refresh_recovery_do_not_extend_the_deadline() {
        for recovers in [false, true] {
            let result = wait_with_outage(recovers, false);
            assert!(!result.exit_ok);
            assert_eq!(result.value["status"], "TIMEOUT");
            assert_eq!(result.value["elapsed_seconds"], 5);
            let row = &result.value["runs"][0];
            assert_eq!(row["state"], "RUNNING");
            assert_eq!(row["outcome"], "TIMEOUT");
            assert_eq!(
                row["observation_refresh"]["count"],
                if recovers { 1 } else { 3 }
            );
            assert_eq!(row["observation_refresh"]["recovered"], recovers);
            let summary = presentation::wait_summary(&result.value);
            assert!(summary.contains("503 WORKER_OBSERVATION_UNAVAILABLE"));
            assert!(summary.contains(if recovers {
                "a later refresh succeeded"
            } else {
                "no later refresh confirmed"
            }));
        }
    }
}

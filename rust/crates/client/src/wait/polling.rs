//! Poll the targets until the condition holds.
use super::*;

fn needs_refresh(target: &WaitTarget, previous: &Value, current: &Value, until: WaitUntil) -> bool {
    if previous.is_null() {
        return scheduler_state(current) == "UNKNOWN";
    }
    // The pre-poll refresh used the previous Attempt. Observe the new one
    // before testing the deadline, even if its cached state is still queued.
    target.attempt.is_none()
        && current["attempt_id"].is_string()
        && current["attempt_id"] != previous["attempt_id"]
        && evaluate_target(target, current, until) == RunOutcome::Pending
}

fn poll_target(
    target: &mut WaitTarget,
    previous: &Value,
    until: WaitUntil,
    poll_round: u64,
    mut refresh: impl FnMut(&WaitTarget, &Value) -> bool,
    mut observe: impl FnMut(&WaitTarget) -> Result<Value, Error>,
) -> Result<Value, Error> {
    let waiting_for_publication =
        until == WaitUntil::ResultsReady && scheduler_state(previous) == "SUCCEEDED";
    if poll_round > 0 && !waiting_for_publication {
        refresh(target, previous);
    }
    let mut val = observe(target)?;
    // Keep subsequent polls and failure logs on the first observed Attempt.
    if until == WaitUntil::ResultsReady && target.attempt.is_none() {
        target.attempt = val["attempt_id"].as_str().map(str::to_owned);
    }
    if needs_refresh(target, previous, &val, until) && refresh(target, &val) {
        if let Ok(refreshed) = observe(target) {
            val = refreshed;
        }
    }
    Ok(val)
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

    let can_refresh = crate::session::offers(health, "native-scheduler-observation.v1");
    let mut submission_ids: Vec<Option<RefreshLookup>> = (0..targets.len()).map(|_| None).collect();
    let mut poll_round: u64 = 0;
    // Per Run, so a healthy sibling cannot hide one that never recovers.
    let mut transient_errors: Vec<u32> = vec![0; targets.len()];

    let mut refresh_target = |idx: usize, target: &WaitTarget, status: &Value| -> bool {
        if !can_refresh {
            return false;
        }
        let Some(bound) = refresh_target_for_status(target, status) else {
            return false;
        };
        let Some(id) =
            refresh_submission(&mut submission_ids[idx], &bound, |path| client.get(path))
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
            let val = match poll_target(
                target,
                &latest_status[idx],
                options.until,
                poll_round,
                |target, status| refresh_target(idx, target, status),
                |target| {
                    let sel = Selection {
                        project: Some(target.project.as_str()),
                        run: Some(target.run_id.as_str()),
                        attempt: target.attempt.as_deref(),
                    };
                    status::observe(client, health, None, sel, false)
                },
            ) {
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
    fn retry_submission_missing_on_switch_is_refreshed_on_next_poll() {
        use std::cell::Cell;

        let mut target = WaitTarget {
            project: "sample".into(),
            run_id: "trial".into(),
            attempt: None,
        };
        let until = WaitUntil::Terminal;
        let first = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
            "scheduler":{"state":"PREEMPTED"},"continuation_pending":true});
        let next = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-002",
            "scheduler":{"state":"NOT_SUBMITTED"}});
        let new_id = "action-fedcba9876543210";
        let mut cache = None;
        let lookups = Cell::new(0);
        let refreshed = Cell::new(false);
        let mut refresh = |target: &WaitTarget, status: &Value| {
            let bound = refresh_target_for_status(target, status).unwrap();
            let id = refresh_submission(&mut cache, &bound, |_| {
                if status["attempt_id"] == "attempt-001" {
                    let mut old = status.clone();
                    old["submission_id"] = json!("action-0123456789abcdef");
                    return Ok(old);
                }
                lookups.set(lookups.get() + 1);
                if lookups.get() == 1 {
                    let missing = ml_exp_core::diagnostic::HttpFailure::from_response(
                        404,
                        Some("CLOUD_SUBMISSION_NOT_FOUND"),
                        None,
                        b"",
                        "",
                        0,
                    );
                    return Err(Error::Http(Box::new(missing)));
                }
                let mut saved = next.clone();
                saved["submission_id"] = json!(new_id);
                Ok(saved)
            });
            if id.as_deref() == Some(new_id) {
                refreshed.set(true);
            }
            id.is_some()
        };
        let observe = |_: &WaitTarget| {
            let mut status = next.clone();
            if refreshed.get() {
                status["scheduler"]["state"] = json!("SUCCEEDED");
            }
            Ok(status)
        };

        let pending = poll_target(&mut target, &first, until, 1, &mut refresh, observe).unwrap();
        assert_eq!(lookups.get(), 1);
        assert!(!refreshed.get());
        assert_eq!(
            evaluate_target(&target, &pending, until),
            RunOutcome::Pending
        );

        let terminal = poll_target(&mut target, &pending, until, 2, refresh, observe).unwrap();
        assert_eq!(lookups.get(), 2);
        assert!(refreshed.get());
        assert_eq!(scheduler_state(&terminal), "SUCCEEDED");
        let outcome = evaluate_target(&target, &terminal, until);
        assert_eq!(decide_batch(until, false, &[outcome]), (true, false));
    }

    #[test]
    fn continued_run_refreshes_the_new_attempt_before_the_deadline() {
        let target = WaitTarget {
            project: "sample".into(),
            run_id: "trial".into(),
            attempt: None,
        };
        let until = WaitUntil::Terminal;
        let first = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
            "scheduler":{"state":"PREEMPTED"},"continuation_pending":true});
        let mut next = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-002",
            "scheduler":{"state":"QUEUED"}});
        let old = refresh_target_for_status(&target, &first).unwrap();
        let mut cache = None;
        let mut lookup = first.clone();
        lookup["submission_id"] = json!("action-0123456789abcdef");
        assert!(refresh_submission(&mut cache, &old, |_| Ok(lookup.clone())).is_some());
        assert_eq!(evaluate_target(&target, &first, until), RunOutcome::Pending);
        assert!(refresh_target_for_status(&old, &next).is_none());
        assert!(!needs_refresh(&target, &next, &next, until));

        assert!(needs_refresh(&target, &first, &next, until));
        let bound = refresh_target_for_status(&target, &next).unwrap();
        // A stale lookup must neither reuse the old action nor cache a miss.
        assert!(refresh_submission(&mut cache, &bound, |_| Ok(lookup.clone())).is_none());
        let new_id = "action-fedcba9876543210";
        lookup["attempt_id"] = next["attempt_id"].clone();
        lookup["submission_id"] = json!(new_id);
        let id = refresh_submission(&mut cache, &bound, |_| Ok(lookup)).unwrap();
        assert_eq!(id, new_id);

        // The scheduler now reports that the new job itself timed out.
        next["scheduler"]["state"] = json!("TIMEOUT");
        let outcome = evaluate_target(&target, &next, until);
        assert_eq!(decide_batch(until, false, &[outcome]), (false, true));
    }
}

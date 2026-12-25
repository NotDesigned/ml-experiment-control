//! Poll the targets until the condition holds.
use super::*;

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

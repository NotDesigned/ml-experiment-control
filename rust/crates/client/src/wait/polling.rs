//! Poll the targets until the condition holds.
use super::*;

#[derive(Clone, Default)]
struct ObservationWarnings(std::collections::BTreeSet<&'static str>);

impl ObservationWarnings {
    fn record(&mut self, err: &Error) {
        let Error::Http(failure) = err else { return };
        if failure.status != 503 {
            return;
        }
        match failure.error_code.as_str() {
            "SUBMISSION_BUSY" => self.0.insert("SUBMISSION_BUSY"),
            "WORKER_OBSERVATION_UNAVAILABLE" => self.0.insert("WORKER_OBSERVATION_UNAVAILABLE"),
            _ => false,
        };
    }

    fn attach(&self, row: &mut Value) {
        if !self.0.is_empty() {
            row["observation_503"] = json!(self.0);
        }
    }
}

fn failure_logs<'a>(target: &'a WaitTarget, status: &'a Value) -> Option<Selection<'a>> {
    let attempt = status["attempt_id"].as_str()?;
    if status["project"] != target.project
        || status["run_id"] != target.run_id
        || target.attempt.as_deref().is_some_and(|id| id != attempt)
        || ml_exp_core::identity::validate_attempt(attempt).is_err()
    {
        return None;
    }
    Some(Selection {
        project: Some(&target.project),
        run: Some(&target.run_id),
        attempt: Some(attempt),
    })
}

fn observe_round(
    target: &WaitTarget,
    refresh: bool,
    warnings: &mut ObservationWarnings,
    refresh_target: impl FnOnce(&mut ObservationWarnings) -> bool,
    observe: impl FnOnce(Selection<'_>) -> Result<Value, Error>,
) -> Result<Value, Error> {
    if refresh {
        let _ = refresh_target(warnings);
    }
    observe(Selection {
        project: Some(&target.project),
        run: Some(&target.run_id),
        attempt: target.attempt.as_deref(),
    })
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
    let mut submission_ids: Vec<Option<Option<String>>> = vec![None; targets.len()];
    let mut poll_round: u64 = 0;
    // Per Run, so a healthy sibling cannot hide one that never recovers.
    let mut transient_errors: Vec<u32> = vec![0; targets.len()];

    let mut warnings = vec![ObservationWarnings::default(); targets.len()];
    let mut refresh_target = |idx: usize,
                              target: &WaitTarget,
                              seen: &mut ObservationWarnings|
     -> bool {
        if !can_refresh || (options.until == WaitUntil::ResultsReady && target.attempt.is_none()) {
            return false;
        }
        let Some(id) = refresh_submission(&mut submission_ids[idx], target, |path| {
            client.get(path).inspect_err(|err| seen.record(err))
        }) else {
            return false;
        };
        let Ok(plan) = submissions::plan(submissions::Command::Refresh { submission: &id }) else {
            return false;
        };
        submissions::execute(client, &plan, health)
            .inspect_err(|err| seen.record(err))
            .is_ok()
    };

    loop {
        let mut transient_retry_scheduled = false;
        for (idx, target) in targets.iter_mut().enumerate() {
            if outcomes[idx] != RunOutcome::Pending {
                continue;
            }
            let waiting_for_publication = options.until == WaitUntil::ResultsReady
                && scheduler_state(&latest_status[idx]) == "SUCCEEDED";
            let mut val = match observe_round(
                target,
                poll_round > 0 && !waiting_for_publication,
                &mut warnings[idx],
                |seen| refresh_target(idx, target, seen),
                |sel| status::observe(client, health, None, sel, false),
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
                    warnings[idx].record(&err);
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
            if poll_round == 0
                && scheduler_state(&val) == "UNKNOWN"
                && refresh_target(idx, target, &mut warnings[idx])
            {
                let sel_again = Selection {
                    project: Some(target.project.as_str()),
                    run: Some(target.run_id.as_str()),
                    attempt: target.attempt.as_deref(),
                };
                if let Ok(refreshed) = status::observe(client, health, None, sel_again, false)
                    .inspect_err(|err| warnings[idx].record(err))
                {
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
                warnings[idx].attach(&mut row);
                if options.until == WaitUntil::ResultsReady {
                    row["publication"] = st["publication"].clone();
                }
                if outcomes[idx] == RunOutcome::FailedEarly && options.tail_lines > 0 {
                    let Some(sel) = failure_logs(target, st) else {
                        rows.push(row);
                        continue;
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
    fn worker_unavailable_is_poll_history_even_when_the_run_fails() {
        let mut seen = ObservationWarnings::default();
        for code in [
            "WORKER_OBSERVATION_UNAVAILABLE",
            "WORKER_OBSERVATION_UNAVAILABLE",
            "SUBMISSION_BUSY",
            "OTHER_ERROR",
        ] {
            let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
                503,
                Some(code),
                None,
                br#"{"detail":"synthetic detail"}"#,
                "",
                0,
            );
            seen.record(&Error::Http(Box::new(failure)));
        }
        let mut sibling = json!({"run_id":"other"});
        ObservationWarnings::default().attach(&mut sibling);
        assert!(sibling.get("observation_503").is_none());
        let until = WaitUntil::Terminal;
        for (state, outcome, expected) in [
            ("FAILED", "FAILED", (false, true)),
            ("SUCCEEDED", "SATISFIED", (true, false)),
        ] {
            let observed = evaluate_run(&json!({"run_state":state}), until);
            assert_eq!(decide_batch(until, false, &[observed]), expected);
            let mut row = json!({"run_id":"trial","state":state,"outcome":outcome});
            seen.attach(&mut row);
            assert_eq!(
                row["observation_503"],
                json!(["SUBMISSION_BUSY", "WORKER_OBSERVATION_UNAVAILABLE"])
            );
            let summary =
                presentation::wait_summary(&json!({"status":outcome,"runs":[row,sibling]}));
            assert!(summary.contains(&format!("trial: {outcome} ({state})")));
            assert_eq!(
                summary
                    .matches("During polling: HTTP 503 WORKER_OBSERVATION_UNAVAILABLE")
                    .count(),
                1
            );
            assert!(!summary.contains("synthetic detail"));
        }
    }

    #[test]
    fn slurm_receipt_arriving_between_reads_after_worker_503_decides_wait() {
        let target = WaitTarget {
            project: "sample".into(),
            run_id: "trial".into(),
            attempt: None,
        };
        let until = WaitUntil::Terminal;
        let mut warnings = ObservationWarnings::default();
        let mut poll = |refresh: bool,
                        verdict: &str,
                        training: &str,
                        exit: i32,
                        submission: &str| {
            let status = observe_round(
                &target,
                refresh,
                &mut warnings,
                |seen| {
                    let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
                        503, Some("WORKER_OBSERVATION_UNAVAILABLE"), None, b"", "", 0,
                    );
                    seen.record(&Error::Http(Box::new(failure)));
                    false
                },
                |selection| {
                    let mut step = status::begin("", &json!({}), None, selection, false)?;
                    let mut scheduler = json!({"attempt_id":"attempt-001","state":"SUCCEEDED",
                        "detail":{"backend":"slurm","backend_job_id":"42","raw_state":"COMPLETED",
                            "submission_id":"action-0123456789abcdef",
                            "run_state":if refresh {"UNVERIFIED"} else {"FINALIZING"}}});
                    let run = json!({"project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
                        "evidence":{"scheduler":scheduler}});
                    let listing = json!({"project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
                        "attempts":[{"attempt_id":"attempt-001","identity":"trial::attempt-001"}]});
                    scheduler["detail"]["run_state"] = json!(verdict);
                    scheduler["detail"]["submission_id"] = json!(submission);
                    let collection = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
                        "run_state":verdict,"status":"NOT_OBSERVED","download_available":false,
                        "training":{"status":training,"exit_code":exit},
                        "evidence":{"scheduler":scheduler,
                            "worker":{"attempt_id":"attempt-001","state":if refresh {"FINISHED"} else {"STARTED"}},
                            "process":{"attempt_id":"attempt-001","state":training}}});
                    for response in [run, listing, collection] {
                        let status::Step::Read(read) = step else { panic!("missing read") };
                        step = read.accept(Ok(response))?;
                    }
                    let status::Step::Complete(value) = step else { panic!("incomplete status") };
                    Ok(value)
                },
            ).unwrap();
            let outcome = evaluate_target(&target, &status, until);
            (
                scheduler_state(&status),
                decide_batch(until, false, &[outcome]),
            )
        };
        let id = "action-0123456789abcdef";
        assert_eq!(
            poll(false, "FINALIZING", "UNKNOWN", 0, id),
            ("FINALIZING".into(), (false, false))
        );
        assert_eq!(
            poll(true, "SUCCEEDED", "COMPLETED", 0, id),
            ("SUCCEEDED".into(), (true, false))
        );
        assert_eq!(
            poll(true, "FAILED", "FAILED", 1, id),
            ("FAILED".into(), (false, true))
        );
        assert_eq!(
            poll(true, "SUCCEEDED", "COMPLETED", 1, id),
            ("UNVERIFIED".into(), (false, true))
        );
        assert_eq!(
            poll(true, "SUCCEEDED", "COMPLETED", 0, "action-fedcba9876543210"),
            ("UNVERIFIED".into(), (false, true))
        );
        assert!(warnings.0.contains("WORKER_OBSERVATION_UNAVAILABLE"));
    }

    #[test]
    fn failure_tail_never_resolves_a_new_current_attempt() {
        let mut target = WaitTarget {
            project: "sample".into(),
            run_id: "trial".into(),
            attempt: None,
        };
        let status = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001","run_state":"FAILED"});
        let sel = failure_logs(&target, &status).unwrap();
        assert_eq!(sel.attempt, Some("attempt-001"));
        for field in ["project", "run_id", "attempt_id"] {
            let mut invalid = status.clone();
            invalid[field] = Value::Null;
            assert!(failure_logs(&target, &invalid).is_none());
        }
        target.attempt = Some("attempt-002".into());
        assert!(failure_logs(&target, &status).is_none());
    }
}

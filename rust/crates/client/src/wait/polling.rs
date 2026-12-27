//! Poll the targets until the condition holds.
use super::*;

// Keep only the latest busy request per operation on each target. The exact
// request key stays local, even when the target starts another Attempt.
#[derive(Default, Clone)]
pub(super) struct BusyReads(std::collections::BTreeMap<&'static str, (String, bool)>);

impl BusyReads {
    fn record<T>(
        &mut self,
        operation: &'static str,
        key: &str,
        result: Result<T, Error>,
    ) -> Result<T, Error> {
        match &result {
            Err(Error::Http(f)) if f.status == 503 && f.error_code == "SUBMISSION_BUSY" => {
                self.0.insert(operation, (key.to_owned(), false));
            }
            Ok(_) => {
                if let Some((request, recovered)) = self.0.get_mut(operation) {
                    if request.as_str() == key {
                        *recovered = true;
                    }
                }
            }
            _ => {}
        }
        result
    }

    fn status(&mut self, path: &str, result: Result<Value, Error>) -> Result<Value, Error> {
        if result.is_ok() && self.0.is_empty() {
            return result;
        }
        let route = path.split('?').next().unwrap_or_default();
        let operation = match route.split('/').collect::<Vec<_>>().as_slice() {
            ["", "api", "runs", _, _] => "RUN",
            [.., "collection"] => "COLLECTION",
            [.., "attempts"] => "ATTEMPTS",
            [.., "show"] => "ATTEMPT",
            [.., "tracking"] => "TRACKING",
            [.., "preparation"] => "PREPARATION",
            [.., "submissions"] => "SUBMISSIONS",
            [.., "progress"] => "PROGRESS",
            _ => "STATUS",
        };
        self.record(operation, path, result)
    }

    fn annotate(&self, row: &mut Value) {
        for (operation, (_, recovered)) in &self.0 {
            row["submission_busy"][*operation] = json!(if *recovered {
                "RECOVERED"
            } else {
                "UNCONFIRMED"
            });
        }
    }
}

pub fn run(
    client: &Client,
    health: &Value,
    targets: &[WaitTarget],
    options: &Options,
    on_event: impl FnMut(&str),
) -> Result<WaitResult, Error> {
    let can_refresh = crate::session::offers(health, "native-scheduler-observation.v1");
    let mut submission_ids = vec![None; targets.len()];
    let started = Instant::now();
    poll(
        targets,
        options,
        on_event,
        |target, busy| {
            status::observe_with(
                client.base_url(),
                health,
                None,
                selection(target),
                false,
                |path| busy.status(path, client.get(path)),
            )
        },
        |idx, target, busy| {
            if !can_refresh
                || (options.until == WaitUntil::ResultsReady && target.attempt.is_none())
            {
                return false;
            }
            let Some(id) = refresh_submission(&mut submission_ids[idx], target, |path| {
                busy.record("LOOKUP", path, client.get(path))
            }) else {
                return false;
            };
            let Ok(plan) = submissions::plan(submissions::Command::Refresh { submission: &id })
            else {
                return false;
            };
            busy.record("REFRESH", &id, submissions::execute(client, &plan, health))
                .is_ok()
        },
        |target| {
            read::observe(
                client,
                None,
                selection(target),
                read::View::Logs {
                    stream: "both".into(),
                    lines: options.tail_lines,
                    head: false,
                },
            )
        },
        (|| started.elapsed(), std::thread::sleep),
    )
}

fn selection(target: &WaitTarget) -> Selection<'_> {
    Selection {
        project: Some(&target.project),
        run: Some(&target.run_id),
        attempt: target.attempt.as_deref(),
    }
}

pub(super) fn poll(
    targets: &[WaitTarget],
    options: &Options,
    mut on_event: impl FnMut(&str),
    mut observe: impl FnMut(&WaitTarget, &mut BusyReads) -> Result<Value, Error>,
    mut refresh: impl FnMut(usize, &WaitTarget, &mut BusyReads) -> bool,
    mut logs: impl FnMut(&WaitTarget) -> Result<Value, Error>,
    (elapsed, mut sleep): (impl Fn() -> Duration, impl FnMut(Duration)),
) -> Result<WaitResult, Error> {
    if targets.is_empty() {
        return Err(Error::Submit(
            "specify at least one Run: `ml-exp wait <RUN>...`".into(),
        ));
    }
    let mut targets = targets.to_vec();
    let mut next_poll = vec![Duration::ZERO; targets.len()];
    let interval = options.interval.max(Duration::from_secs(2));
    let mut last_line: Vec<String> = vec![String::new(); targets.len()];
    let mut latest_status: Vec<Value> = vec![Value::Null; targets.len()];
    let mut outcomes: Vec<RunOutcome> = vec![RunOutcome::Pending; targets.len()];
    let mut busy = vec![BusyReads::default(); targets.len()];
    // Per Run, so a healthy sibling cannot hide one that never recovers.
    let mut transient_errors: Vec<u32> = vec![0; targets.len()];

    let mut round = elapsed();
    let mut deadline_pass = false;
    let mut retry_error = None;
    loop {
        let mut read_error = None;
        for (idx, target) in targets.iter_mut().enumerate() {
            // Freeze the schedule across both passes. Only skipped targets get a final GET.
            let due = next_poll[idx] <= round;
            if outcomes[idx] != RunOutcome::Pending || due == deadline_pass {
                continue;
            }
            let waiting_for_publication = options.until == WaitUntil::ResultsReady
                && scheduler_state(&latest_status[idx]) == "SUCCEEDED";
            let first = latest_status[idx].is_null();
            if due && !first && !waiting_for_publication && transient_errors[idx] == 0 {
                refresh(idx, target, &mut busy[idx]);
            }
            let observation = observe(target, &mut busy[idx]).and_then(|val| {
                // Pin the Attempt before refreshing or retrying a results read.
                if options.until == WaitUntil::ResultsReady && target.attempt.is_none() {
                    target.attempt = val["attempt_id"].as_str().map(str::to_owned);
                }
                if due
                    && first
                    && scheduler_state(&val) == "UNKNOWN"
                    && refresh(idx, target, &mut busy[idx])
                {
                    // A retry must only repeat the GET, even if it still sees UNKNOWN.
                    latest_status[idx] = val;
                    return observe(target, &mut busy[idx]);
                }
                Ok(val)
            });
            let val = match observation {
                Ok(val) => {
                    if transient_errors[idx] > 0 {
                        on_event(&format!(
                            "[wait] target {} status: API connection recovered after {} transient error(s)",
                            idx + 1,
                            transient_errors[idx]
                        ));
                        transient_errors[idx] = 0;
                    }
                    val
                }
                Err(err) if crate::transport::is_transient_poll_error(&err) => {
                    if deadline_pass || transient_errors[idx] >= MAX_TRANSIENT_POLL_ERRORS {
                        retry_error.get_or_insert(err);
                    } else {
                        transient_errors[idx] += 1;
                        on_event(&format!(
                            "[wait] target {} status: transient API error ({err}) ({}/{MAX_TRANSIENT_POLL_ERRORS})",
                            idx + 1,
                            transient_errors[idx]
                        ));
                        read_error.get_or_insert(err);
                    }
                    continue;
                }
                Err(err) => return Err(err),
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
        if !deadline_pass && !options.timeout.is_zero() && elapsed() >= options.timeout {
            retry_error = retry_error.or(read_error);
            deadline_pass = true;
            continue;
        }
        let (done_ok, done_fail) = decide_batch(options.until, options.any, &outcomes);
        if let Some(err) = retry_error.take().filter(|_| !done_ok && !done_fail) {
            return Err(err);
        }
        let timed_out = deadline_pass && !done_ok && !done_fail;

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
                    let mut exact = target.clone();
                    if let Some(id) = st["attempt_id"].as_str() {
                        exact.attempt = Some(id.to_owned());
                    }
                    if let Ok(logs) = busy[idx].record(
                        "LOGS",
                        exact.attempt.as_deref().unwrap_or_default(),
                        logs(&exact),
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
                busy[idx].annotate(&mut row);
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
        // Schedule only targets polled this round. Keep siblings on their
        // original deadlines even when a status retry wakes us early.
        let now = elapsed();
        let mut wake = if options.timeout.is_zero() {
            Duration::MAX
        } else {
            options.timeout
        };
        for (idx, due) in next_poll.iter_mut().enumerate() {
            if outcomes[idx] != RunOutcome::Pending {
                continue;
            }
            if *due <= round {
                let delay = match transient_errors[idx] {
                    0 => interval,
                    errors => transient_poll_backoff(errors),
                };
                *due = now.saturating_add(delay);
            }
            wake = wake.min(*due);
        }
        sleep(wake.saturating_sub(now));
        round = elapsed();
    }
}

#[cfg(test)]
mod refresh_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn scenario(runs: &[&str], any: bool, after_busy: &str) -> WaitResult {
        let targets: Vec<_> = runs
            .iter()
            .map(|run| WaitTarget {
                project: "sample".into(),
                run_id: (*run).into(),
                attempt: None,
            })
            .collect();
        let options = Options {
            until: WaitUntil::Terminal,
            any,
            timeout: Duration::ZERO,
            interval: Duration::from_secs(60),
            tail_lines: 0,
        };
        let clock = std::cell::Cell::new(Duration::ZERO);
        let mut refreshes = Vec::new();
        let mut sent_busy = false;
        let healthy = runs.contains(&"healthy");
        let mut sleeps = match (healthy, any) {
            (true, _) => vec![1, 59],
            (false, true) => vec![],
            (false, false) => vec![1],
        }
        .into_iter();
        let result = poll(
            &targets,
            &options,
            |_| {},
            |target, busy| {
                let run = target.run_id.as_str();
                let attempt = "attempt-001";
                let state = match run {
                    "healthy" if clock.get().is_zero() => "RUNNING",
                    "busy" => {
                        if sent_busy {
                            assert_eq!(clock.get(), Duration::from_secs(1));
                        }
                        after_busy
                    }
                    "failed" => "FAILED",
                    _ => "SUCCEEDED",
                };
                status::observe_with("", &json!({}), None, selection(target), false, |path| {
                    let mut body = json!({"project":"sample","run_id":run});
                    let response = if path.ends_with("/attempts") {
                        body["current_attempt_id"] = json!(attempt);
                        body["attempts"] = json!([{"attempt_id":attempt,
                            "identity":format!("{run}::{attempt}"),"state":state}]);
                        Ok(body)
                    } else if path.ends_with("/collection") {
                        body["attempt_id"] = json!(attempt);
                        Ok(body)
                    } else if run == "busy" && !sent_busy {
                        sent_busy = true;
                        Err(busy_error())
                    } else {
                        assert_eq!(path, format!("/api/runs/sample/{run}"));
                        body["evidence"] =
                            json!({"scheduler":{"attempt_id":attempt,"state":state}});
                        Ok(body)
                    };
                    busy.status(path, response)
                })
            },
            |idx, _, _| {
                refreshes.push((runs[idx], clock.get().as_secs()));
                true
            },
            |_| panic!("unexpected log read"),
            (
                || clock.get(),
                |delay| {
                    assert_eq!(Some(delay), sleeps.next().map(Duration::from_secs));
                    clock.set(clock.get() + delay);
                },
            ),
        )
        .unwrap();
        assert!(sent_busy);
        assert_eq!(sleeps.next(), None);
        if healthy {
            assert_eq!(refreshes, [("healthy", 60)]);
        }
        result
    }

    #[test]
    fn busy_retry_does_not_advance_a_healthy_siblings_refresh() {
        for runs in [["healthy", "busy"], ["busy", "healthy"]] {
            let result = scenario(&runs, false, "SUCCEEDED");
            assert!(result.exit_ok);
            assert_eq!(result.value["elapsed_seconds"], 60);
        }
    }

    #[test]
    fn busy_get_recovers_before_the_run_verdict() {
        for state in ["SUCCEEDED", "FAILED"] {
            let result = scenario(&["busy"], false, state);
            let row = &result.value["runs"][0];
            assert_eq!(row["submission_busy"]["RUN"], "RECOVERED");
            assert_eq!(row["state"], state);
            assert_eq!(result.exit_ok, state == "SUCCEEDED");
            if state == "FAILED" {
                let error = result.failure().unwrap();
                let failure = error.downcast_ref::<FailedWait>().unwrap();
                assert_eq!(failure.busy, "FAILED_TARGET RUN RECOVERED");
            }
        }
    }

    #[test]
    fn any_terminal_decides_before_a_busy_siblings_later_failure() {
        for runs in [["ready", "busy"], ["busy", "ready"]] {
            let result = scenario(&runs, true, "FAILED");
            assert!(result.exit_ok);
            for row in result.value["runs"].as_array().unwrap() {
                if row["run_id"] == "busy" {
                    assert_eq!(row["outcome"], "PENDING");
                    assert_eq!(row["submission_busy"]["RUN"], "UNCONFIRMED");
                } else {
                    assert_eq!(row["outcome"], "SATISFIED");
                    assert!(row.get("submission_busy").is_none());
                }
            }
        }
        let failed = scenario(&["busy", "failed"], true, "SUCCEEDED");
        assert!(!failed.exit_ok);
        assert_eq!(failed.value["runs"][1]["outcome"], "FAILED");
    }

    #[test]
    fn all_preserves_failure_when_another_target_recovers() {
        let result = scenario(&["failed", "busy"], false, "SUCCEEDED");
        assert!(!result.exit_ok);
        assert_eq!(result.value["runs"][1]["outcome"], "SATISFIED");
        let error = result.failure().unwrap();
        let failure = error.downcast_ref::<FailedWait>().unwrap();
        assert_eq!(failure.busy, "SIBLING RUN RECOVERED");
    }
}

use super::*;

// Each scripted GET specifies its start time, completion time and response.
type Read = (u64, u64, &'static str);

fn simulate(
    scripts: &[&[Read]],
    until: WaitUntil,
    any: bool,
    timeout: u64,
    expected_refreshes: &[usize],
) -> Result<WaitResult, Error> {
    let targets: Vec<_> = (0..scripts.len())
        .map(|i| WaitTarget {
            project: "sample".into(),
            run_id: format!("trial-{i}"),
            attempt: None,
        })
        .collect();
    let options = Options {
        until,
        any,
        timeout: Duration::from_secs(timeout),
        interval: Duration::from_secs(120),
        tail_lines: 0,
    };
    let clock = std::cell::Cell::new(Duration::ZERO);
    let mut remaining = scripts.to_vec();
    let mut refreshes = Vec::new();
    let result = poll(
        &targets,
        &options,
        |_| {},
        |target, busy| {
            let i = targets
                .iter()
                .position(|t| t.run_id == target.run_id)
                .unwrap();
            let (read, rest) = remaining[i].split_first().expect("unexpected GET");
            if until == WaitUntil::ResultsReady {
                let pinned = remaining[i].len() < scripts[i].len();
                assert_eq!(target.attempt.as_deref(), pinned.then_some("attempt-001"));
            }
            remaining[i] = rest;
            let &(start, end, state) = read;
            assert_eq!(clock.get(), Duration::from_secs(start));
            clock.set(Duration::from_secs(end));
            let response = match state {
                "BUSY" => Err(busy_error()),
                _ => Ok(json!({"run_state":state,"attempt_id":"attempt-001"})),
            };
            let op = if target.attempt.is_some() {
                "ATTEMPT"
            } else {
                "RUN"
            };
            busy.record(op, "attempt-001", response)
        },
        |i, target, _| {
            if until == WaitUntil::ResultsReady {
                assert_eq!(target.attempt.as_deref(), Some("attempt-001"));
            }
            refreshes.push(i);
            true
        },
        |_| panic!("unexpected logs"),
        (|| clock.get(), |delay| clock.set(clock.get() + delay)),
    );
    assert!(remaining.iter().all(|s| s.is_empty()));
    assert_eq!(refreshes, expected_refreshes);
    result
}

fn check(result: Result<WaitResult, Error>, expected: &str) {
    if expected == "BUSY" {
        assert!(matches!(result, Err(Error::Http(f))
            if f.status == 503 && f.error_code == "SUBMISSION_BUSY"));
    } else {
        let result = result.unwrap();
        assert_eq!(result.value["status"], expected);
        assert_eq!(result.exit_ok, expected == "SATISFIED");
    }
}

#[test]
fn deadline_reads_pending_status_without_an_early_refresh() {
    for (state, expected) in [
        ("SUCCEEDED", "SATISFIED"),
        ("FAILED", "FAILED"),
        ("RUNNING", "TIMEOUT"),
        ("BUSY", "BUSY"),
    ] {
        let reads = [(0, 0, "RUNNING"), (10, 10, state)];
        let result = simulate(&[&reads], WaitUntil::Terminal, false, 10, &[]);
        if let Ok(wait) = &result {
            assert_eq!(wait.value["runs"][0]["state"], state);
            assert_eq!(wait.value["runs"][0]["outcome"], expected);
        }
        check(result, expected);
    }
}

#[test]
fn slow_busy_retry_crossing_deadline_checks_skipped_targets_once() {
    for (any, state, recovered, expected) in [
        (false, "SUCCEEDED", "SUCCEEDED", "SATISFIED"),
        (false, "FAILED", "SUCCEEDED", "FAILED"),
        (false, "RUNNING", "SUCCEEDED", "TIMEOUT"),
        (false, "SUCCEEDED", "RUNNING", "TIMEOUT"),
        (true, "FAILED", "SUCCEEDED", "FAILED"),
    ] {
        let steady: &[Read] = &[(0, 0, "RUNNING"), (11, 11, state)];
        let busy: &[Read] = &[
            (0, 0, "BUSY"),
            (1, 1, "BUSY"),
            (3, 3, "BUSY"),
            (7, 11, recovered),
        ];
        for scripts in [[steady, busy], [busy, steady]] {
            let result = simulate(&scripts, WaitUntil::Terminal, any, 10, &[]);
            assert_eq!(result.as_ref().unwrap().value["elapsed_seconds"], 11);
            check(result, expected);
        }
    }
}

#[test]
fn busy_status_after_unknown_refresh_and_exhaustion_preserve_deadline_errors() {
    let refresh = [(0, 0, "UNKNOWN"), (0, 6, "BUSY")];
    check(
        simulate(&[&refresh], WaitUntil::Terminal, false, 5, &[0]),
        "BUSY",
    );
    let mut exhausted: Vec<Read> = [0, 1, 3, 7, 15, 30, 45, 60, 75, 90]
        .map(|t| (t, t, "BUSY"))
        .into();
    exhausted.push((105, 107, "BUSY"));
    assert_eq!(exhausted.len(), MAX_TRANSIENT_POLL_ERRORS as usize + 1);
    for (state, expected) in [
        ("RUNNING", "BUSY"),
        ("SUCCEEDED", "SATISFIED"),
        ("FAILED", "FAILED"),
    ] {
        let sibling = [(6, 6, state)];
        let result = simulate(&[&refresh, &sibling], WaitUntil::Terminal, true, 5, &[0]);
        if let Ok(wait) = &result {
            let row = &wait.value["runs"][0];
            assert_eq!(row["outcome"], "PENDING");
            assert_eq!(row["submission_busy"]["RUN"], "UNCONFIRMED");
        }
        check(result, expected);
        let steady = [(0, 0, "RUNNING"), (107, 107, state)];
        check(
            simulate(&[&exhausted, &steady], WaitUntil::Terminal, true, 106, &[]),
            expected,
        );
    }
}

#[test]
fn retry_after_refresh_keeps_attempt_and_reports_observed_failure() {
    let reads = [(0, 0, "UNKNOWN"), (0, 0, "BUSY"), (1, 1, "FAILED")];
    let result = simulate(&[&reads], WaitUntil::ResultsReady, false, 10, &[0]).unwrap();
    assert_eq!(result.value["status"], "FAILED");
    let error = result.failure().unwrap();
    let failure = error.downcast_ref::<FailedWait>().unwrap();
    assert_eq!(failure.states, "FAILED");
    assert_eq!(failure.busy, "FAILED_TARGET ATTEMPT RECOVERED");
}

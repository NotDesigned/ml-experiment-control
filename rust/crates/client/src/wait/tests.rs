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
fn busy_refresh_rechecks_unknown_before_timeout() {
    let target = WaitTarget {
        project: "sample".into(),
        run_id: "trial".into(),
        attempt: Some("attempt-002".into()),
    };
    let cached = json!({"scheduler":{"state":"UNKNOWN"}});
    let failure = |status, code| {
        let error = ml_exp_core::diagnostic::HttpFailure::from_response(
            status,
            Some(code),
            None,
            b"",
            "",
            0,
        );
        Some(Err(Error::Http(Box::new(error))))
    };
    let seen = initial_status(
        &target,
        cached.clone(),
        || failure(503, "SUBMISSION_BUSY"),
        |selection| {
            assert_eq!(selection.project, Some("sample"));
            assert_eq!(selection.run, Some("trial"));
            assert_eq!(selection.attempt, Some("attempt-002"));
            Ok(json!({"attempt_id":"attempt-002","run_state":"SUCCEEDED"}))
        },
    );
    assert_eq!(
        evaluate_target(&target, &seen, WaitUntil::Terminal),
        RunOutcome::Satisfied
    );
    let unchanged = initial_status(
        &target,
        cached.clone(),
        || failure(503, "SUBMISSION_BUSY"),
        |_| Err(Error::Transport),
    );
    assert_eq!(unchanged, cached);
    for (status, code) in [(503, "AGENT_OFFLINE"), (403, "SUBMISSION_BUSY")] {
        let seen = initial_status(
            &target,
            cached.clone(),
            || failure(status, code),
            |_| panic!("unexpected status read"),
        );
        assert_eq!(seen, cached);
    }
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

#[test]
fn the_end_of_an_attempt_that_the_server_continues_is_not_the_end_of_the_run() {
    let mut target = WaitTarget {
        project: "sample".into(),
        run_id: "trial".into(),
        attempt: None,
    };
    let mut seen = json!({"attempt_id":"attempt-001","scheduler":{"state":"PREEMPTED"},
        "continuation_pending":true});
    for until in [
        WaitUntil::Running,
        WaitUntil::Terminal,
        WaitUntil::Succeeded,
        WaitUntil::StepAtLeast(9),
    ] {
        assert_eq!(evaluate_target(&target, &seen, until), RunOutcome::Pending);
    }
    // The results of this Attempt will never come.
    let ready = WaitUntil::ResultsReady;
    assert_eq!(
        evaluate_target(&target, &seen, ready),
        RunOutcome::FailedEarly
    );
    target.attempt = Some("attempt-001".into());
    let until = WaitUntil::Terminal;
    assert_eq!(
        evaluate_target(&target, &seen, until),
        RunOutcome::FailedEarly
    );
    target.attempt = None;
    seen["continuation_pending"] = Value::Null;
    assert_eq!(
        evaluate_target(&target, &seen, until),
        RunOutcome::FailedEarly
    );
}

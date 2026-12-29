use super::*;
use std::io::Write;
use std::net::TcpListener;

mod wire;

fn archive_error(status: u16, code: &str) -> Error {
    Error::Http(Box::new(
        ml_exp_core::diagnostic::HttpFailure::from_response(status, Some(code), None, b"{}", "", 0),
    ))
}

#[test]
fn exec_with_published_code_retries_only_unsent_connections() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Offline(AtomicUsize);
    impl reqwest::dns::Resolve for Offline {
        fn resolve(&self, _: reqwest::dns::Name) -> reqwest::dns::Resolving {
            self.0.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Err(std::io::Error::other("synthetic DNS failure").into()) })
        }
    }

    let (_, plan) = crate::config::synthetic_connection();
    let offline = Arc::new(Offline(AtomicUsize::new(0)));
    let mut client = Client::new(&plan.base_url, "synthetic".into()).unwrap();
    client.http = reqwest::blocking::Client::builder()
        .no_proxy()
        .retry(reqwest::retry::never())
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(offline.clone())
        .build()
        .unwrap();
    let body = serde_json::json!({
        "executor": "synthetic", "code_source_id": "source.synthetic",
        "gpus": 4, "max_time_seconds": 120
    });
    let mut delays = Vec::new();
    let err = client
        .start_exec_with_sleep(&body, |delay| delays.push(delay))
        .unwrap_err();
    assert_eq!(offline.0.load(Ordering::SeqCst), 3);
    assert_eq!(
        delays,
        [Duration::from_millis(250), Duration::from_millis(750)]
    );
    assert!(matches!(err, Error::ExecConnectExhausted));
    let doc = crate::error_document(&err);
    assert_eq!(doc["error"]["code"], "HTTP_TRANSPORT_FAILED");
    assert!(doc["error"].get("status").is_none());
    assert!(!doc.to_string().contains("source.synthetic"));
}

#[test]
fn exec_with_published_code_waits_for_slurm_and_never_replays_on_disconnect() {
    for (seconds, expected) in [(1, 60), (120, 150), (u64::MAX, 330)] {
        let body = serde_json::json!({
            "max_time_seconds": seconds,
            "code_source_id": "source.synthetic",
            "gpus": 4
        });
        let mut calls = 0;
        let err = start_exec_once(&body, |payload, timeout| {
            calls += 1;
            assert_eq!(
                &serde_json::from_slice::<serde_json::Value>(&payload).unwrap(),
                &body
            );
            assert_eq!(timeout, Duration::from_secs(expected));
            Err(Error::Transport)
        })
        .unwrap_err();
        assert_eq!(calls, 1);
        let doc = crate::error_document(&err);
        assert_eq!(doc["error"]["code"], "HTTP_TRANSPORT_FAILED");
        assert_eq!(doc["error"]["status"], "UNCONFIRMED");
        assert!(err.to_string().contains("may have run"));
        assert!(!doc.to_string().contains("source.synthetic"));
    }
}

#[test]
fn exec_preserves_gateway_details_and_definitive_rejections() {
    let body = serde_json::json!({"max_time_seconds": 120});
    let err =
        start_exec_once(&body, |_, _| Err(archive_error(504, "GATEWAY_TIMEOUT"))).unwrap_err();
    let doc = crate::error_document(&err);
    assert_eq!(doc["error"]["status"], "UNCONFIRMED");
    assert_eq!(doc["error"]["http_status"], 504);
    assert_eq!(doc["error"]["code"], "GATEWAY_TIMEOUT");
    let rejected = start_exec_once(&body, |_, _| {
        Err(archive_error(422, "INVALID_EXEC_REQUEST"))
    });
    assert!(matches!(rejected, Err(Error::Http(_))));
}

#[test]
fn exec_preflight_and_clock_rejection_never_poll() {
    let body = serde_json::json!({"max_time_seconds":120,"script":"x".repeat(8 * 1024 * 1024 + 1)});
    let oversized = start_exec_once(&body, |_, _| panic!("unexpected send"));
    assert!(matches!(oversized, Err(Error::Response)));
    let body = serde_json::json!({"max_time_seconds":120});
    let rejected = start_exec_once(&body, |_, _| Err(archive_error(503, "CLOCK_UNAVAILABLE")));
    let err = recover_exec(
        rejected,
        &body,
        "unused",
        || panic!("unexpected read"),
        |_| unreachable!(),
    )
    .unwrap_err();
    assert!(matches!(err, Error::Http(_)));
    assert_eq!(
        crate::error_document(&err)["error"]["code"],
        "CLOCK_UNAVAILABLE"
    );
}

fn slurm_success() -> serde_json::Value {
    serde_json::json!({
        "kind":"slurm-ssh", "executor":"synthetic", "exec_id":"b".repeat(32),
        "state":"SUCCEEDED", "exit_code":0, "logs":[]
    })
}

type Reply = Result<serde_json::Value, Error>;

fn receipt(result: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"request_id":"a".repeat(32), "result":result})
}

fn simulate_recovery(
    post: Reply,
    reads: impl IntoIterator<Item = Reply>,
    delays: &[u128],
) -> Reply {
    let body = serde_json::json!({
        "executor": "synthetic", "code_source_id": "source.synthetic",
        "gpus": 4, "max_time_seconds": 120
    });
    let mut posts = 0;
    let initial = start_exec_once(&body, |_, _| {
        posts += 1;
        post
    });
    assert!(matches!(&initial, Err(Error::ExecOutcomeUnknown(_))));
    let mut reads = reads.into_iter();
    let mut waits = Vec::new();
    let outcome = recover_exec(
        initial,
        &body,
        &"a".repeat(32),
        || reads.next().expect("unexpected receipt read"),
        |delay| waits.push(delay.as_millis()),
    );
    assert_eq!(posts, 1);
    assert!(reads.next().is_none());
    assert_eq!(waits, delays);
    outcome
}

#[test]
fn incomplete_exec_post_recovers_only_a_consistent_slurm_result() {
    let valid = slurm_success();
    let mut missing = valid.clone();
    missing.as_object_mut().unwrap().remove("exit_code");
    let mut invalid = vec![serde_json::json!({}), missing];
    for (field, value) in [
        ("state", serde_json::json!("FAILED")),
        ("state", serde_json::json!("TIMEOUT")),
        ("exit_code", serde_json::json!(7)),
        ("logs", serde_json::json!([42])),
        ("executor", serde_json::json!("other")),
        ("exec_id", serde_json::json!("short")),
        ("kind", serde_json::json!("other")),
    ] {
        let mut doc = valid.clone();
        doc[field] = value;
        invalid.push(doc);
    }
    for malformed in invalid {
        for result in [&malformed, &valid] {
            let outcome = simulate_recovery(Ok(malformed.clone()), [Ok(receipt(result))], &[]);
            if result == &valid {
                assert_eq!(outcome.unwrap(), valid);
            } else {
                let err = outcome.unwrap_err();
                let doc = crate::error_document(&err);
                assert_eq!(doc["error"]["status"], "UNCONFIRMED");
                assert_eq!(doc["error"]["code"], "INVALID_API_RESPONSE");
                assert!(!doc.to_string().contains("source.synthetic"));
            }
        }
    }
}

#[test]
fn exec_start_distinguishes_cloud_handles_from_slurm_results() {
    let body = serde_json::json!({"executor":null, "max_time_seconds":120});
    for (kind, state, job) in [
        ("agent", "QUEUED", None),
        ("pai-dlc", "STARTING", Some("synthetic-job")),
    ] {
        let mut doc = serde_json::json!({
            "kind":kind, "executor":"synthetic", "exec_id":"c".repeat(32),
            "state":state, "job_id":job, "exit_code":null, "logs":[]
        });
        assert_eq!(start_exec_once(&body, |_, _| Ok(doc.clone())).unwrap(), doc);
        for field in doc.as_object().unwrap().keys() {
            let mut incomplete = doc.clone();
            incomplete.as_object_mut().unwrap().remove(field);
            assert!(matches!(
                start_exec_once(&body, |_, _| Ok(incomplete)),
                Err(Error::ExecOutcomeUnknown(_))
            ));
        }
        doc["state"] = "FAILED".into();
        doc["exit_code"] = 0.into();
        assert!(matches!(
            start_exec_once(&body, |_, _| Ok(doc)),
            Err(Error::ExecOutcomeUnknown(_))
        ));
    }
}

#[test]
fn exec_gateway_unavailable_retries_only_receipt_reads_until_success_or_exhaustion() {
    let unavailable = || Err(archive_error(503, "GATEWAY_UNAVAILABLE"));
    let result = slurm_success();
    let reads = [unavailable(), Ok(receipt(&result))];
    assert_eq!(
        simulate_recovery(unavailable(), reads, &[250]).unwrap(),
        result
    );

    let reads = (0..=READ_GET_RETRIES).map(|_| unavailable());
    let err = simulate_recovery(unavailable(), reads, &[250, 750]).unwrap_err();
    assert!(matches!(err, Error::ExecOutcomeUnknown(_)));
    let doc = crate::error_document(&err);
    assert_eq!(doc["error"]["status"], "UNCONFIRMED");
    assert_eq!(doc["error"]["code"], "GATEWAY_UNAVAILABLE");
    assert_eq!(doc["error"]["http_status"], 503);
}

#[test]
fn published_code_recovers_only_the_matching_slurm_result_after_gateway_loss() {
    let result = serde_json::json!({"kind":"slurm-ssh","executor":"synthetic","exec_id":"b".repeat(32),
            "state":"FAILED","exit_code":7,"logs":["synthetic output"]});
    for failure in [Error::Transport, archive_error(504, "GATEWAY_TIMEOUT")] {
        let reads = [
            Err(Error::Transport),
            Ok(receipt(&serde_json::Value::Null)),
            Ok(receipt(&result)),
        ];
        let recovered = simulate_recovery(Err(failure), reads, &[250, 2000]).unwrap();
        assert_eq!(recovered, result);
    }
    let other = serde_json::json!({"request_id":"other","result":result});
    let wrong = simulate_recovery(Err(Error::Transport), [Ok(other)], &[]);
    assert!(matches!(wrong, Err(Error::ExecOutcomeUnknown(_))));
}

#[test]
fn archive_open_recovers_from_control_timeout_before_streaming() {
    let mut responses = [
        Err(archive_error(503, "ARTIFACT_CONTROL_TIMEOUT")),
        Err(archive_error(503, "ARTIFACT_CONTROL_INCOMPLETE")),
        Ok(b"archive"),
    ]
    .into_iter();
    let mut delays = Vec::new();
    let stream =
        open_archive_with_retry(|| responses.next().unwrap(), |delay| delays.push(delay)).unwrap();
    assert_eq!(stream, b"archive");
    assert_eq!(
        delays,
        [Duration::from_millis(250), Duration::from_millis(750)]
    );
}

#[test]
fn archive_open_retries_unavailable_only_for_503_and_stops_at_the_limit() {
    let mut responses = [
        Err(archive_error(503, "ARTIFACTS_UNAVAILABLE")),
        Ok(b"archive"),
    ]
    .into_iter();
    let mut delays = Vec::new();
    let stream =
        open_archive_with_retry(|| responses.next().unwrap(), |delay| delays.push(delay)).unwrap();
    assert_eq!(stream, b"archive");
    assert_eq!(delays, [Duration::from_millis(250)]);

    for (status, expected_attempts) in [(503, 3), (409, 1)] {
        let mut attempts = 0;
        let result = open_archive_with_retry(
            || {
                attempts += 1;
                Err::<(), _>(archive_error(status, "ARTIFACTS_UNAVAILABLE"))
            },
            |_| {},
        );
        assert_eq!(attempts, expected_attempts);
        assert!(matches!(result, Err(Error::Http(f))
                if f.status == status && f.error_code == "ARTIFACTS_UNAVAILABLE"));
    }
}

#[test]
fn results_can_open_a_digest_after_ten_minutes_without_restarting_the_stream() {
    use std::cell::Cell;

    for (budget, succeeds) in [(0, false), (180, false), (720, true)] {
        let elapsed = Cell::new(Duration::ZERO);
        let mut opens = 0;
        let result = open_result_archive(
            Duration::from_secs(budget),
            || elapsed.get(),
            |delay| {
                assert!(delay <= Duration::from_secs(30));
                elapsed.set(elapsed.get() + delay);
            },
            || {
                opens += 1;
                assert!(opens < 30);
                if elapsed.get() < Duration::from_secs(600) {
                    Err(archive_error(503, "ARTIFACTS_UNAVAILABLE"))
                } else {
                    Ok(b"archive")
                }
            },
        );
        if succeeds {
            assert_eq!(result.unwrap(), b"archive");
            assert!(elapsed.get() <= Duration::from_secs(budget));
        } else {
            assert_eq!(elapsed.get(), Duration::from_secs(budget.max(1)));
            assert!(matches!(result, Err(Error::Http(f))
                if f.status == 503 && f.error_code == "ARTIFACTS_UNAVAILABLE"));
        }
    }
}

#[test]
fn publication_probe_only_follows_the_exact_unavailable_error() {
    let budget = Duration::from_secs(720);
    for error in [
        archive_error(409, "ARTIFACTS_UNAVAILABLE"),
        archive_error(503, "ARTIFACT_CONTROL_TIMEOUT"),
        Error::Transport,
    ] {
        let result = poll_archive::<()>(
            Err(error),
            budget,
            || Duration::ZERO,
            |_| panic!("unexpected wait"),
            || panic!("unexpected read"),
        );
        assert!(result.is_err());
    }
    let mut reads = [Ok(None), Ok(Some("published"))].into_iter();
    let result = poll_archive(
        Err(archive_error(503, "ARTIFACTS_UNAVAILABLE")),
        budget,
        || Duration::ZERO,
        |_| {},
        || reads.next().unwrap(),
    );
    assert_eq!(result.unwrap(), "published");
    assert_eq!(reads.len(), 0);

    let result = poll_archive::<()>(
        Err(archive_error(503, "ARTIFACTS_UNAVAILABLE")),
        budget,
        || Duration::ZERO,
        |_| {},
        || Err(archive_error(410, "ARTIFACTS_RELEASED")),
    );
    assert!(matches!(result, Err(Error::Http(f)) if f.status == 410));
}

#[test]
fn archive_open_limits_retries_and_preserves_the_failure() {
    let mut attempts = 0;
    let mut delays = Vec::new();
    let result = open_archive_with_retry(
        || {
            attempts += 1;
            assert!(attempts <= 3);
            Err::<(), _>(archive_error(503, "ARTIFACT_CONTROL_TIMEOUT"))
        },
        |delay| delays.push(delay),
    );
    assert_eq!(attempts, 3);
    assert_eq!(
        delays,
        [Duration::from_millis(250), Duration::from_millis(750)]
    );
    assert!(matches!(result, Err(Error::Http(f))
            if f.status == 503 && f.error_code == "ARTIFACT_CONTROL_TIMEOUT"));

    for error in [
        archive_error(503, "ARTIFACT_STREAM_UNAVAILABLE"),
        archive_error(409, "ARTIFACT_CONTROL_TIMEOUT"),
        archive_error(409, "ARTIFACT_CONTROL_INCOMPLETE"),
        Error::Response,
        Error::Transport,
    ] {
        let mut once = Some(error);
        let result = open_archive_with_retry(
            || Err::<(), _>(once.take().unwrap()),
            |_| panic!("unexpected archive retry"),
        );
        assert!(result.is_err());
    }
}

#[test]
fn submit_failure_keeps_compatibility_advice_on_each_response() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("x-ml-exp-client-min", "0.39.0".parse().unwrap());
    headers.insert("x-ml-exp-client-max", "0.39.0".parse().unwrap());
    for _ in 0..2 {
        let error = http_error(503, &headers, b"", "", 0, Some("0.38.0"));
        let message = error.to_string();
        assert!(message.contains("Client 0.38.0 outside server range 0.39.0..=0.39.0"));
        assert!(message.contains("ml-exp update --version 0.39.0"));
        assert!(message.contains("HTTP 503 API_ERROR"));
        let doc = crate::error_document(&error);
        assert_eq!(doc["error"]["message"], message);
        assert_eq!(doc["error"]["http_status"], 503);
        assert_eq!(doc["error"]["code"], "API_ERROR");
        let wrapped = Error::SubmissionOutcomeUnknown(Box::new(error));
        let doc = crate::error_document(&wrapped);
        assert_eq!(doc["error"]["http_code"], "API_ERROR");
        assert!(wrapped.to_string().contains(&message));
    }
}

//! Categories of automatic feedback.
use super::*;
#[test]
fn exec_errors_preserve_specialized_causes_and_hide_command_text() {
    let generic = Error::Submit("sample".into());
    assert_eq!(
        classify("exec", Some("HTTP 503 API_ERROR".into()), Some(&generic))
            .unwrap()
            .1,
        "EXEC_ERROR after HTTP 503 API_ERROR"
    );
    let failed = Error::Submit("ephemeral exec secret exited with code 2 (FAILED)".into());
    assert_eq!(
        classify("exec", None, Some(&failed)).unwrap().1,
        "EXEC_COMMAND_FAILED"
    );
    let specific = Error::Submit("invalid or reserved environment".into());
    assert_eq!(
        classify("exec", None, Some(&specific)).unwrap().1,
        "SUBMIT_ENV_INVALID"
    );
}

#[test]
fn cat_errors_hide_paths_and_preserve_prior_events() {
    let invalid = Error::Submit("invalid relative path for cat: ../sample".into());
    assert_eq!(
        classify("cat", None, Some(&invalid)),
        Some(("friction", "RESULT_PATH_INVALID".into()))
    );

    let missing = Error::Submit(
        "file '--resume-from' not found in verified archive. Available: sample.txt".into(),
    );
    assert_eq!(
        classify("cat", Some("HTTP 503 API_ERROR".into()), Some(&missing)),
        Some((
            "friction",
            "RESULT_FILE_NOT_FOUND after HTTP 503 API_ERROR".into()
        ))
    );
    let unpublished = "results are not archived on the server yet; wait for completion";
    for (command, label) in [
        ("cat", "RESULTS_NOT_ARCHIVED"),
        ("results", "RESULTS_NOT_ARCHIVED"),
        ("state", "RESULTS_NOT_ARCHIVED"),
        ("logs", "LOGS_ERROR"),
    ] {
        assert_eq!(validation_label(command, unpublished), label);
    }
    assert_eq!(validation_label("cat", "sample"), "CAT_ERROR");
}

#[test]
fn non_submit_validation_keeps_the_originating_command() {
    assert_eq!(
        validation_label("not/a/canonical/name", "secret"),
        "CLIENT_VALIDATION"
    );
    for (command, label) in [
        ("reconcile", "RECONCILE_ERROR"),
        ("attach-eval", "ATTACH_EVAL_ERROR"),
        ("data", "DATA_ERROR"),
    ] {
        let err = Error::Submit("private path /tmp/data/--resume-from".into());
        assert_eq!(
            classify(command, None, Some(&err)),
            Some(("friction", label.into()))
        );
    }
}

#[test]
fn classify_results_errors_by_command() {
    let sample = Error::Submit("sample".into());
    assert_eq!(
        classify("results", None, Some(&sample)),
        Some(("friction", "RESULTS_ERROR".into()))
    );
    assert_eq!(
        classify("submit", None, Some(&sample)).unwrap().1,
        "SUBMIT_VALIDATION"
    );
    let sample = Error::Submit("sample --resume-from".into());
    let event = Some("HTTP 503 API_ERROR".to_owned());
    assert_eq!(
        classify("results", event, Some(&sample)).unwrap().1,
        "RESULTS_ERROR after HTTP 503 API_ERROR"
    );
    assert_eq!(
        classify("submit", None, Some(&sample)).unwrap().1,
        "SUBMIT_RESUME_INVALID"
    );
}

#[test]
fn submit_validation_names_the_option_and_hides_its_value() {
    for (detail, label) in [
        (
            "--min-gpus (4) must be between 1 and --gpus minus 1 (3)",
            "SUBMIT_VALIDATION: --min-gpus",
        ),
        (
            "invalid --group `my secret` (use letters)",
            "SUBMIT_VALIDATION: --group",
        ),
        ("--priority", "SUBMIT_VALIDATION: --priority"),
        (
            "unknown profile 'secret --gpus' (hint)",
            "SUBMIT_VALIDATION",
        ),
        ("-- secret", "SUBMIT_VALIDATION"),
    ] {
        assert_eq!(validation_label("submit", detail), label);
    }
    // Other commands name it too.
    for (command, detail, label) in [
        (
            "logs",
            "--lines and --head take 1 to 10000",
            "LOGS_ERROR: --lines",
        ),
        ("data", "--oss names oss://secret/", "DATA_ERROR: --oss"),
        ("wait", "invalid --until 'secret'", "WAIT_ERROR: --until"),
        (
            "data",
            "data sync secret failed (secret)",
            "DATA_SYNC_FAILED",
        ),
    ] {
        assert_eq!(validation_label(command, detail), label);
    }
    for (detail, label) in [
        (
            "timed out waiting for verified result publication (secret)",
            "RESULTS_WAIT_TIMEOUT",
        ),
        (
            "confirm with --confirmation 'secret'; nothing was sent",
            "RESULTS_CONFIRMATION_REQUIRED",
        ),
    ] {
        assert_eq!(validation_label("results", detail), label);
        assert_eq!(validation_label("cat", detail), "CAT_ERROR");
    }
}

#[test]
fn a_rejected_submit_without_an_option_still_has_a_cause() {
    for (detail, label) in [
        (
            "nothing says what to run: put the command after `--`",
            "SUBMIT_SETTING_MISSING",
        ),
        (
            "no executor named secret; `ml-exp backend` lists them",
            "SUBMIT_EXECUTOR_NOT_FOUND",
        ),
        (
            "executor 'secret' is currently OFFLINE (gateway unreachable)",
            "SUBMIT_EXECUTOR_OFFLINE",
        ),
        (
            "/home/secret needs a Dockerfile starting with FROM IMAGE@sha256:DIGEST",
            "SUBMIT_DOCKERFILE_MISSING",
        ),
        (
            "dataset `secret` (asset.1) was not found; available: none",
            "SUBMIT_DATASET_NOT_FOUND",
        ),
        (
            "dataset `secret` (asset.1) is UPLOADING, but submit requires a usable archive; available: none",
            "SUBMIT_DATASET_NOT_READY",
        ),
        (
            "the image build failed: secret. No training job was submitted",
            "SUBMIT_PREPARATION_FAILED",
        ),
        ("another secret", "SUBMIT_VALIDATION"),
    ] {
        assert_eq!(validation_label("submit", detail), label);
    }
}

#[test]
fn wait_busy_preserves_observed_failure_without_assuming_recovery() {
    use crate::wait::WaitResult;
    #[derive(Debug, thiserror::Error)]
    #[error("{0}")]
    struct Printed(#[source] Box<dyn std::error::Error>);

    let busy = || Some("HTTP 503 SUBMISSION_BUSY".to_owned());
    assert_eq!(
        classify("wait", busy(), None).unwrap().1,
        "WAIT_SATISFIED with HTTP 503 SUBMISSION_BUSY"
    );
    let mut result = WaitResult {
        exit_ok: false,
        value: serde_json::json!({"status":"FAILED","runs":[
            {"outcome":"FAILED","state":"FAILED","tail_logs":"private"},
            {"outcome":"PENDING","state":"RUNNING"}
        ]}),
    };
    let failed = result.failure().unwrap();
    assert_eq!(
        classify("wait", busy(), Some(failed.as_ref())),
        Some((
            "friction",
            "WAIT_RUN_FAILED (FAILED) with HTTP 503 SUBMISSION_BUSY".into()
        ))
    );
    assert_eq!(
        classify("wait", None, Some(failed.as_ref())).unwrap().1,
        "WAIT_RUN_FAILED"
    );
    result.value["runs"][0]["submission_busy"] = serde_json::json!({"RUN":"RECOVERED"});
    let failed = result.failure();
    let message = classify("wait", busy(), failed.as_deref()).unwrap().1;
    assert_eq!(
        message,
        "WAIT_RUN_FAILED (FAILED) with HTTP 503 SUBMISSION_BUSY (FAILED_TARGET RUN RECOVERED)"
    );
    let event = Some("HTTP 502 API_ERROR".into());
    assert_eq!(
        classify("wait", event, failed.as_deref()).unwrap().1,
        format!("{message} after HTTP 502 API_ERROR")
    );
    result.value["runs"] = serde_json::json!([
        {"outcome":"FAILED","state":"TIMEOUT"},
        {"outcome":"FAILED","state":"CANCELLED"},
        {"outcome":"FAILED","state":"private"},
        {"outcome":"FAILED","state":"SUCCEEDED","publication":{"status":"RELEASED"}}
    ]);
    let printed = Printed(result.failure().unwrap());
    assert_eq!(
        classify("wait", busy(), Some(&printed)).unwrap().1,
        "WAIT_RUN_FAILED (CANCELLED,RESULTS_UNAVAILABLE,TIMEOUT,UNKNOWN) with HTTP 503 SUBMISSION_BUSY"
    );
    result.value["status"] = serde_json::json!("TIMEOUT");
    assert_eq!(
        classify("wait", busy(), result.failure().as_deref())
            .unwrap()
            .1,
        "WAIT_TIMEOUT after HTTP 503 SUBMISSION_BUSY"
    );
}

#[test]
fn classify_final_outcome_without_forwarding_details() {
    let event = Some("HTTP 503 API_ERROR".to_owned());
    assert_eq!(
        classify("wait", event.clone(), None).unwrap().1,
        "recovered: HTTP 503 API_ERROR"
    );
    assert_eq!(
        classify("wait", event, Some(&WaitExit::Timeout)).unwrap().1,
        "WAIT_TIMEOUT after HTTP 503 API_ERROR"
    );
    assert_eq!(
        classify("wait", None, Some(&WaitExit::Failed)).unwrap().1,
        "WAIT_RUN_FAILED"
    );
    assert_eq!(
        classify("submit", None, Some(&Error::Submit("secret".into())))
            .unwrap()
            .1,
        "SUBMIT_VALIDATION"
    );
    assert_eq!(classify("wait", None, None), None);
}

#[test]
fn an_observation_keeps_its_fixed_cause_and_a_missing_result_is_no_bug() {
    let error = Error::Observation("this Run has no results yet");
    assert_eq!(
        classify("cat", Some("HTTP 503 API_ERROR".into()), Some(&error)),
        Some((
            "bug",
            "OBSERVATION_ERROR: this Run has no results yet after HTTP 503 API_ERROR".into()
        ))
    );
    for (status, code, kind) in [
        (409, "ARTIFACTS_NOT_READY", "friction"),
        (409, "ARTIFACT_NOT_PUBLISHED", "friction"),
        (409, "RUN_ALREADY_EXISTS", "friction"),
        (409, "SHARED_DATASET_NOT_FOUND", "friction"),
        (404, "EXPERIMENT_NOT_FOUND", "friction"),
        (503, "EXPERIMENT_NOT_FOUND", "bug"),
        (409, "CLOUD_EVIDENCE_UNAVAILABLE", "bug"),
        (409, "SUBMISSION_CONFLICT", "bug"),
    ] {
        let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
            status,
            Some(code),
            None,
            b"{}",
            "",
            0,
        );
        assert_eq!(
            classify("results", None, Some(&Error::Http(Box::new(failure)))),
            Some((kind, format!("HTTP {status} {code}")))
        );
    }
}

#[test]
fn attach_eval_causes_have_their_own_category_and_hide_the_file() {
    for (detail, label) in [
        (
            "evaluation finished with exit code 0, but no numeric metrics were found in /home/me",
            "ATTACH_EVAL_NO_METRICS",
        ),
        (
            "evaluation produced 129 metric records (limit 128)",
            "ATTACH_EVAL_METRIC_LIMIT",
        ),
        (
            "derived evaluation batch exceeds 2 MiB limit",
            "ATTACH_EVAL_BATCH_TOO_LARGE",
        ),
        (
            "invalid JSON on line 3 of /home/me/results.json: expected value",
            "ATTACH_EVAL_METRICS_FILE_INVALID",
        ),
        (
            "exec 0123 was still waiting for a machine",
            "ATTACH_EVAL_NO_MACHINE",
        ),
        (
            "stopped waiting for exec 0123, which is still RUNNING",
            "ATTACH_EVAL_STILL_RUNNING",
        ),
        (
            "--metrics-file /home/me/results.json is empty",
            "ATTACH_EVAL_METRICS_FILE_EMPTY",
        ),
        (
            "cannot read --metrics-file /home/me/results.json: denied",
            "ATTACH_EVAL_METRICS_FILE_READ",
        ),
        ("anything else about /home/me", "ATTACH_EVAL_ERROR"),
    ] {
        let error = Error::Submit(detail.into());
        let (kind, message) = classify("attach-eval", None, Some(&error)).unwrap();
        assert_eq!((kind, message.as_str()), ("friction", label));
    }
}

#[test]
fn classify_reported_submit_and_cancel_outcomes() {
    let submit = std::io::Error::other("one or more batch Runs failed to submit");
    assert_eq!(
        classify("submit", None, Some(&submit)).unwrap(),
        ("bug", "SUBMIT_BATCH_FAILED".into())
    );
    let cancel = std::io::Error::other("cancel could not be confirmed on remote backend");
    assert_eq!(
        classify("cancel", None, Some(&cancel)).unwrap(),
        ("bug", "CANCEL_DELIVERY_UNCERTAIN".into())
    );
}

#[test]
fn a_name_that_looks_like_an_option_never_reaches_a_category() {
    for detail in [
        "--secret is not a valid Run name",
        "--secret is not a valid name",
    ] {
        let error = Error::Submit(detail.into());
        for command in ["submit", "logs"] {
            let (_, message) = classify(command, None, Some(&error)).unwrap();
            assert!(!message.contains("secret"), "{message}");
        }
    }
    let waiting = "still preparing, and no training job was submitted. Run this command again";
    let (_, message) = classify("submit", None, Some(&Error::Submit(waiting.into()))).unwrap();
    assert_ne!(message, "SUBMIT_PREPARATION_FAILED");
}

/// A failure that comes after a complete JSON document is the same failure as in text mode.
#[test]
fn a_failure_after_its_output_keeps_the_category_of_its_cause() {
    #[derive(Debug, thiserror::Error)]
    #[error("{0}")]
    struct Printed(#[source] Box<dyn std::error::Error>);
    let category = |command: &str, cause: Box<dyn std::error::Error>| {
        classify(command, None, Some(&Printed(cause))).unwrap()
    };
    let failed = Error::Submit("ephemeral exec secret exited with code 2 (FAILED)".into());
    assert_eq!(
        category("exec", failed.into()),
        ("friction", "EXEC_COMMAND_FAILED".into())
    );
    assert_eq!(
        category("wait", WaitExit::Failed.into()),
        ("friction", "WAIT_RUN_FAILED".into())
    );
    assert_eq!(
        category("cancel", "secret".into()),
        ("bug", "COMMAND_FAILED".into())
    );
    let collector = Error::Submit("the collector job ended FAILED (secret)".into());
    assert_eq!(
        category("results", collector.into()).1,
        "RESULTS_COLLECTOR_FAILED"
    );
}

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
        Some(("friction", "CAT_PATH_INVALID".into()))
    );

    let archived = Error::Submit(
        "results are not archived on the server yet; wait for completion or run `ml-exp results <RUN> --collect` first (live PAI CPFS is not mounted on the API host)".into(),
    );
    assert_eq!(
        classify("cat", None, Some(&archived)),
        Some(("friction", "CAT_RESULTS_NOT_ARCHIVED".into()))
    );

    let generic = Error::Submit("unexpected archive failure".into());
    assert_eq!(
        classify("cat", None, Some(&generic)),
        Some(("friction", "CAT_ERROR".into()))
    );

    let missing = Error::Submit(
        "file '--resume-from' not found in verified archive. Available: sample.txt".into(),
    );
    assert_eq!(
        classify("cat", Some("HTTP 503 API_ERROR".into()), Some(&missing)),
        Some((
            "friction",
            "CAT_FILE_NOT_FOUND after HTTP 503 API_ERROR".into()
        ))
    );
}

#[test]
fn cat_categories_are_stable_and_redacted_for_synthetic_details() {
    for (detail, label) in [
        (
            "invalid relative path for cat: synthetic/private/input.txt",
            "CAT_PATH_INVALID",
        ),
        (
            "results are not archived on the server yet; synthetic advice",
            "CAT_RESULTS_NOT_ARCHIVED",
        ),
        (
            "file 'synthetic/private/missing.txt' not found in verified archive. Available: synthetic.txt",
            "CAT_FILE_NOT_FOUND",
        ),
    ] {
        let classified = classify("cat", None, Some(&Error::Submit(detail.into()))).unwrap();
        assert_eq!(classified.0, "friction");
        assert_eq!(classified.1, label);
        assert!(!classified.1.contains("synthetic"));
    }

    let unknown = classify(
        "cat",
        Some("HTTP 503 API_ERROR".into()),
        Some(&Error::Submit("synthetic archive failure".into())),
    )
    .unwrap();
    assert_eq!(
        unknown,
        ("friction", "CAT_ERROR after HTTP 503 API_ERROR".into())
    );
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
    for (code, kind) in [
        ("ARTIFACTS_NOT_READY", "friction"),
        ("ARTIFACT_NOT_PUBLISHED", "friction"),
        ("SUBMISSION_CONFLICT", "bug"),
    ] {
        let failure = ml_exp_core::diagnostic::HttpFailure::from_response(
            409,
            Some(code),
            None,
            b"{}",
            "",
            0,
        );
        assert_eq!(
            classify("results", None, Some(&Error::Http(Box::new(failure)))),
            Some((kind, format!("HTTP 409 {code}")))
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

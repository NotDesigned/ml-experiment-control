use super::*;
use crate::{presentation, status};

fn missing() -> Error {
    Error::Http(Box::new(
        ml_exp_core::diagnostic::HttpFailure::from_response(
            404,
            Some("EXPERIMENT_NOT_FOUND"),
            None,
            b"",
            "",
            0,
        ),
    ))
}

fn selection() -> Selection<'static> {
    Selection {
        project: Some("demo"),
        run: Some("image-test"),
        attempt: None,
    }
}

fn preparation() -> Value {
    json!({
        "project":"demo", "run_id":"image-test", "attempt_id":null,
        "preparation_id":format!("preparation-{}", "a".repeat(32)),
        "status":"PREPARING", "phase":"ENVIRONMENT_PREPARATION",
        "submission":null, "auto_submit":true, "auto_submitted":false,
        "runtime":{"status":"EXECUTING"}
    })
}

fn logs() -> View {
    View::Logs {
        stream: "both".into(),
        lines: 20,
        head: false,
    }
}

#[test]
fn saved_logs_report_unsubmitted_and_failed_image_without_build_output() {
    let saved = json!({
        "config_sha256":"c".repeat(64),
        "preparation": preparation()
    });
    let observe_saved = |response| {
        let Step::Read(read) = begin("", Some(&saved), selection(), logs()).unwrap() else {
            panic!()
        };
        read.accept(Ok(response))
    };
    let mut prep = preparation();
    prep["scheduler_submitted"] = json!(false);
    prep["auto_submit"] = json!(false);
    prep["status"] = json!("PREPARED");
    prep["runtime"] = json!({"status":"EXISTING"});
    let Step::Complete(doc) = observe_saved(prep.clone()).unwrap() else {
        panic!()
    };
    assert_eq!(doc["state"], "NOT_SUBMITTED");
    assert_eq!(doc["availability"], "NO_ATTEMPT");
    assert!(presentation::empty_logs_hint(&doc, "both", None).contains("NOT_SUBMITTED"));

    prep["status"] = json!("PREPARING");
    prep["auto_submit"] = json!(true);
    prep["runtime"] = json!({"status":"RECONCILE_REQUIRED","build_error":{
        "code":"PAI_DSW_BUILD_FAILED","stderr":"synthetic-build-output"
    }});
    let Step::Complete(doc) = observe_saved(prep.clone()).unwrap() else {
        panic!()
    };
    assert_eq!(doc["state"], "FAILED");
    assert_eq!(doc["availability"], "NO_ATTEMPT");
    assert!(doc["attempt_id"].is_null());
    assert_eq!(doc["streams"], json!({}));
    assert!(!doc.to_string().contains("synthetic-build-output"));
    let summary = presentation::logs_summary_structured("sample", None, &doc, None, &[]);
    assert!(
        summary["summary"]
            .as_str()
            .unwrap()
            .contains("image build failed")
    );

    for (key, value) in [
        (
            "preparation_id",
            json!(format!("preparation-{}", "b".repeat(32))),
        ),
        ("run_id", json!("other")),
        ("project", json!("other")),
        ("attempt_id", json!("attempt-002")),
        ("scheduler_submitted", json!(true)),
        ("auto_submitted", json!(true)),
    ] {
        let mut invalid = prep.clone();
        invalid[key] = value;
        assert!(matches!(observe_saved(invalid), Err(Error::Observation(_))));
    }
}

#[test]
fn saved_slurm_logs_accept_existing_runtime_without_auto_submit_fields() {
    let id = format!("preparation-{}", "a".repeat(32));
    let mut prep = json!({
        "project":"demo", "run_id":"image-test", "preparation_id":id,
        "attempt_id":null, "submission":null, "status":"PREPARED",
        "phase":"ENVIRONMENT_PREPARATION", "confirmation":format!("PREPARE {id}"),
        "runtime":{"runtime_id":format!("runtime.{}", "1".repeat(64)), "status":"EXISTING"},
        "scheduler_submitted":false, "training_authorized":false,
        "frozen":{"executor":"sample", "gpus":1, "cpus":2, "memory_gb":4, "max_gpu_hours":1.0}
    });
    let saved = json!({"config_sha256":"c".repeat(64), "preparation":prep});
    let observe = |response| {
        let Step::Read(read) = begin("", Some(&saved), selection(), logs()).unwrap() else {
            panic!()
        };
        assert_eq!(
            read.path(),
            format!("/api/projects/demo/experiment-preparations/{id}")
        );
        read.accept(Ok(response))
    };
    for status in ["PREPARED", "PREPARING"] {
        prep["status"] = json!(status);
        let Step::Complete(doc) = observe(prep.clone()).unwrap() else {
            panic!()
        };
        assert_eq!(doc["state"], "NOT_SUBMITTED");
        assert_eq!(doc["availability"], "NO_ATTEMPT");
        assert!(doc["attempt_id"].is_null());
        assert!(doc["auto_submit"].is_null());
        assert_eq!(doc["streams"], json!({}));
        assert!(
            matches!(discover().accept(Ok(prep.clone())), Err(Error::Http(e)) if e.status == 404)
        );
    }
    for (key, value) in [
        (
            "preparation_id",
            json!(format!("preparation-{}", "b".repeat(32))),
        ),
        ("project", json!("other")),
        ("run_id", json!("other")),
        ("attempt_id", json!("attempt-001")),
        ("submission", json!({})),
        ("phase", json!("SUBMISSION_PREPARED")),
        ("training_authorized", json!(true)),
        ("scheduler_submitted", json!(true)),
        ("scheduler_submitted", Value::Null),
        ("auto_submitted", json!(true)),
        ("auto_submitted", json!(false)),
        ("auto_submit", json!(false)),
        ("cancelled", json!(true)),
        ("abandoned", json!(true)),
    ] {
        let mut invalid = prep.clone();
        invalid[key] = value;
        assert!(
            matches!(observe(invalid), Err(Error::Observation(_))),
            "{key}"
        );
    }
}

fn discover() -> Read {
    let Step::Read(list) = begin("", None, selection(), logs()).unwrap() else {
        panic!()
    };
    assert_eq!(list.path(), "/api/runs/demo/image-test/attempts");
    let Step::Read(read) = list.accept(Err(missing())).unwrap() else {
        panic!()
    };
    assert_eq!(read.path(), "/api/runs/demo/image-test/preparation");
    read
}

fn discovered_status(prep: &Value) -> Value {
    let health = json!({"capabilities":["native-experiment-preparations.v1"]});
    let status::Step::Read(run) = status::begin("", &health, None, selection(), false).unwrap()
    else {
        panic!()
    };
    let status::Step::Read(read) = run.accept(Err(missing())).unwrap() else {
        panic!()
    };
    assert_eq!(read.path(), "/api/runs/demo/image-test/preparation");
    let status::Step::Complete(value) = read.accept(Ok(prep.clone())).unwrap() else {
        panic!()
    };
    value
}

#[test]
fn stopped_preparations_have_a_reason_and_never_wait_for_an_image() {
    use crate::wait::{RunOutcome, WaitUntil, evaluate_run};
    for (cancelled, state, reason) in [
        (
            false,
            "FAILED",
            "RUN_CREATION_REJECTED: unsupported restore",
        ),
        (true, "CANCELLED", "cancelled before submission"),
    ] {
        let mut prep = preparation();
        prep["status"] = json!("ABANDONED");
        prep["abandoned"] = json!(true);
        prep["cancelled"] = json!(cancelled);
        prep["abandoned_reason"] = json!(reason);
        prep["runtime"]["status"] = json!("EXISTING");
        let value = discovered_status(&prep);
        assert_eq!(value["run_state"], state);
        assert_eq!(
            evaluate_run(&value, WaitUntil::Succeeded),
            RunOutcome::FailedEarly
        );
        let concise = presentation::concise_status_for(&value, false).unwrap();
        assert!(concise.contains(reason), "{concise}");
        assert!(
            presentation::status_summary_for(&value, false)
                .unwrap()
                .contains(reason)
        );
        let Step::Complete(doc) = discover().accept(Ok(prep)).unwrap() else {
            panic!()
        };
        assert_eq!(doc["state"], state);
        assert!(presentation::empty_logs_hint(&doc, "both", None).contains(reason));
    }
}

#[test]
fn prepared_submission_is_no_longer_waiting_for_an_image() {
    let mut prep = preparation();
    prep["status"] = json!("READY");
    prep["phase"] = json!("SUBMISSION_PREPARED");
    prep["runtime"]["status"] = json!("READY");
    prep["attempt_id"] = json!("attempt-001");
    prep["submission"] = json!({"submission_id":format!("submission-{}", "b".repeat(32))});
    prep["scheduler_submitted"] = json!(false);
    let value = discovered_status(&prep);
    assert_eq!(value["preparation"]["auto_submit"], true);
    assert_eq!(value["preparation"]["auto_submitted"], false);
    assert_eq!(value["preparation"]["pending_image"], false);
    assert!(value["preparation"].get("submission").is_none());
    assert_eq!(value["scheduler"]["state"], "NOT_SUBMITTED");
    assert_ne!(value["run_state"], "PREPARING_IMAGE");
    let concise = presentation::concise_status_for(&value, false).unwrap();
    assert!(concise.contains("State: NOT_SUBMITTED"), "{concise}");
    assert!(!concise.contains("PREPARING_IMAGE"));
    assert!(!concise.contains("awaiting auto-submit"));
    assert!(
        matches!(discover().accept(Ok(prep)), Err(Error::Http(e)) if e.error_code == "EXPERIMENT_NOT_FOUND")
    );
}

#[test]
fn managed_build_and_armed_handoff_agree_across_views() {
    for runtime in ["EXECUTING", "READY"] {
        let mut prep = preparation();
        prep["runtime"]["status"] = json!(runtime);
        let value = discovered_status(&prep);
        assert_eq!(value["scheduler"]["state"], "NOT_SUBMITTED");
        assert_eq!(value["preparation"]["auto_submit"], true);
        let expected = if runtime == "READY" {
            "AWAITING_SUBMISSION"
        } else {
            "PREPARING_IMAGE"
        };
        assert_eq!(value["run_state"], expected);
        assert_eq!(value["preparation"]["pending_image"], runtime != "READY");
        assert!(
            presentation::status_summary_for(&value, false)
                .unwrap()
                .contains(&format!("State: {expected}"))
        );
        let concise = presentation::concise_status_for(&value, false).unwrap();
        assert!(concise.contains(if runtime == "READY" {
            "awaiting auto-submit"
        } else {
            "building image on DSW"
        }));
        let Step::Complete(doc) = discover().accept(Ok(prep)).unwrap() else {
            panic!()
        };
        assert_eq!(doc["state"], value["run_state"]);
        assert!(doc["attempt_id"].is_null());
        assert_eq!(doc["streams"], json!({}));
        let hint = presentation::empty_logs_hint(&doc, "both", None);
        assert!(hint.contains(expected));
        assert_eq!(
            presentation::logs_summary_structured("image-test", None, &doc, None, &[])["summary"],
            hint
        );
    }
}

#[test]
fn missing_logs_require_an_exact_active_preparation() {
    for (key, value) in [
        ("project", json!("other")),
        ("run_id", json!("other")),
        ("attempt_id", json!("attempt-001")),
        ("submission", json!({})),
        ("abandoned", json!(true)),
        ("auto_submitted", json!(true)),
        (
            "runtime",
            json!({"status":"RECONCILE_REQUIRED","build_error":{"code":"PAI_DSW_BUILD_FAILED"}}),
        ),
    ] {
        let mut prep = preparation();
        prep[key] = value;
        assert!(
            matches!(discover().accept(Ok(prep)), Err(Error::Http(e)) if e.error_code == "EXPERIMENT_NOT_FOUND")
        );
    }
    let exact = Selection {
        attempt: Some("attempt-001"),
        ..selection()
    };
    for (target, view) in [
        (exact, logs()),
        (
            selection(),
            View::Metrics {
                max_points: 10,
                names: None,
            },
        ),
    ] {
        let Step::Read(read) = begin("", None, target, view).unwrap() else {
            panic!()
        };
        assert!(matches!(read.accept(Err(missing())), Err(Error::Http(_))));
    }
}

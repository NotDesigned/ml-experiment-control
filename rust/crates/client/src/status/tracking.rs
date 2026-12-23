//! Attach W&B and MLflow publication state.
use super::*;

// Join only the requested Attempt. A publishing outage must not hide training.
pub(super) fn attach_tracking(value: &mut Value, tracking: &Value) {
    if tracking["project"] != value["project"] || tracking["run_id"] != value["run_id"] {
        value["tracking"] = json!({"status":"UNAVAILABLE"});
        return;
    }
    let Some(scope) = tracking["scopes"]
        .as_array()
        .and_then(|a| a.iter().find(|s| s["attempt"] == value["attempt_id"]))
    else {
        value["tracking"] = json!({"status":"NOT_STARTED"});
        return;
    };
    value["metrics"] = scope["metrics"].clone();
    let mut view = json!({});
    for (name, state, route) in [
        ("wandb", scope, &tracking["wandb"]),
        ("mlflow", &scope["mlflow"], &tracking["wandb"]["mlflow"]),
    ] {
        if route["enabled"] != true {
            view[name] = json!({"status":"DISABLED","reason":route["reason"]});
            continue;
        }
        let mut target = json!({});
        for field in [
            "status",
            "error",
            "confirmed",
            "total",
            "pending",
            "last_confirmed_at",
            "skipped_points",
            "skipped_names",
            "skipped_params",
            "url",
        ] {
            if !state[field].is_null() {
                target[field] = state[field].clone();
            }
        }
        if target["status"].is_null() {
            target["status"] = json!("UNAVAILABLE");
        }
        view[name] = target;
    }
    value["tracking"] = view;
}

#[test]
fn unknown_run_with_empty_discovery_explains_only_exact_confirmation_evidence() {
    for timing_attempt in [json!("attempt-001"), json!("attempt-002"), Value::Null] {
        let mut step = begin(
            "",
            &json!({"capabilities":["execution-progress.v1"]}),
            None,
            Selection {
                project: Some("sample"),
                run: Some("example"),
                attempt: None,
            },
            false,
        )
        .unwrap();
        for (path, mut response) in [
            (
                "/api/runs/sample/example",
                json!({
                    "evidence":{"scheduler":{"state":"UNKNOWN","attempt_id":"attempt-001"}},
                    "timing":{"attempt_id":timing_attempt,"confirmation_wait_seconds":960,
                        "confirmation_reason":"MISSING_SLURM_PREPARATION"}
                }),
            ),
            (
                "/api/runs/sample/example/attempts",
                json!({
                    "current_attempt_id":"attempt-001",
                    "attempts":[{"attempt_id":"attempt-001","identity":"example::attempt-001"}]
                }),
            ),
            (
                "/api/experiments/sample/example/submissions",
                json!({"submissions":[]}),
            ),
            (
                "/api/runs/sample/example/attempts/attempt-001/collection",
                json!({"attempt_id":"attempt-001"}),
            ),
        ] {
            let Step::Read(read) = step else {
                panic!("missing observation")
            };
            assert_eq!(read.path(), path);
            response["project"] = json!("sample");
            response["run_id"] = json!("example");
            step = read.accept(Ok(response)).unwrap();
        }
        let Step::Complete(mut value) = step else {
            panic!("unexpected extra observation")
        };
        attach_tracking(
            &mut value,
            &json!({"project":"sample","run_id":"example","scopes":[]}),
        );
        assert_eq!(value["tracking"]["status"], "NOT_STARTED");
        assert_eq!(value["progress"]["diagnostic"], "NO_EXACT_SUBMISSION");
        let rendered = crate::presentation::concise_status_for(&value, false).unwrap();
        assert!(rendered.contains("State: UNKNOWN"));
        let exact = timing_attempt == "attempt-001";
        assert_eq!(rendered.contains("reconciliation is blocked"), exact);
        assert_eq!(
            rendered.contains("Waiting for submission confirmation"),
            exact
        );
    }
}

#[test]
fn fractional_progress_warning_clears_in_status_and_list_on_resume() {
    for (step, minutes) in [(1.0, Some(60)), (1.5, None), (1.5, Some(14)), (1.75, None)] {
        let progress = json!({"no_progress_minutes":minutes,"traceback_seen":minutes == Some(60)});
        let mut status = json!({"project":"demo","run_id":"fractional","attempt_id":"attempt-002",
            "scheduler":{"state":"RUNNING"}});
        attach_tracking(
            &mut status,
            &json!({"project":"demo","run_id":"fractional",
            "scopes":[{"attempt":"attempt-001","metrics":{"progress":{"no_progress_minutes":99}}},
            {"attempt":"attempt-002","metrics":{"records":4,"latest_step":step,"progress":progress}}]}),
        );
        let list = json!({"project":"demo","total_matched":1,"runs":[
            {"run_id":"fractional","state":"RUNNING","metric_progress":progress}]});
        for rendered in [
            crate::presentation::concise_status_for(&status, false).unwrap(),
            crate::presentation::status_summary(&status).unwrap(),
            crate::presentation::compact_status_table(std::slice::from_ref(&status)),
            crate::presentation::run_list_with_options(&list, false, false),
        ] {
            assert_eq!(rendered.contains("Traceback seen"), minutes == Some(60));
            assert_eq!(rendered.contains("no progress"), minutes == Some(60));
            if let Some(n) = minutes.filter(|n| *n >= 15) {
                assert!(
                    rendered.contains(&format!("no progress for {n} min")),
                    "{rendered}"
                );
            }
        }
        status["scheduler"]["state"] = json!("FAILED");
        let failed = crate::presentation::status_summary(&status).unwrap();
        assert!(!failed.contains("no progress"));
    }
}

#[test]
fn tracking_follows_the_selected_attempt_and_disabled_route() {
    let mut v = json!({"project":"p","run_id":"r","attempt_id":"attempt-002"});
    attach_tracking(
        &mut v,
        &json!({"project":"p","run_id":"r","wandb":{"enabled":false,"mlflow":{"enabled":true}},
        "scopes":[{"attempt":"attempt-001","metrics":{"records":100}},{"attempt":"attempt-002","metrics":{"records":3},"mlflow":{"status":"MLFLOW_SYNCED","confirmed":6,"total":6}}]}),
    );
    assert_eq!(v["metrics"]["records"], 3);
    assert_eq!(v["tracking"]["wandb"]["status"], "DISABLED");
    assert_eq!(v["tracking"]["mlflow"]["confirmed"], 6);
}

#[test]
fn metric_warnings_and_independent_provider_cursors_are_visible() {
    let doc = json!({"project":"p","run_id":"r","attempt_id":"attempt-001",
        "metrics":{"records":14,"invalid":2,"issues":[{"name":"train/loss","reason":"UNIT_MISMATCH","count":2}]},
        "tracking":{"wandb":{"status":"RETRY_PENDING","confirmed":7,"total":19},
                    "mlflow":{"status":"MLFLOW_SYNCED","confirmed":19,"total":19}}});
    for rendered in [
        crate::presentation::concise_status_for(&doc, false).unwrap(),
        crate::presentation::status_summary(&doc).unwrap(),
    ] {
        assert!(
            rendered.contains("UNIT_MISMATCH")
                && rendered.contains("7/19")
                && rendered.contains("19/19"),
            "{rendered}"
        );
    }
}

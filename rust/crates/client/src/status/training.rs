//! Combine scheduler, worker and publication evidence.
use super::*;

pub(super) fn annotate_publication(v: &mut Value, collection: &Value) {
    if v["run_state"] != "SUCCEEDED"
        || v["publication"]["diagnostic"] != "ARTIFACT_PUBLICATION_NOT_OBSERVED"
        || collection["status"] != "NOT_OBSERVED"
        || collection["verification"] != "PENDING"
        || collection["download_available"] != false
        || ["project", "run_id", "attempt_id"]
            .iter()
            .any(|&key| collection[key] != v[key])
    {
        return;
    }
    let (Some(project), Some(run), Some(attempt)) = (
        v["project"].as_str(),
        v["run_id"].as_str(),
        v["attempt_id"].as_str(),
    ) else {
        return;
    };
    if ml_exp_core::identity::validate_id(project).is_err()
        || ml_exp_core::identity::validate_id(run).is_err()
        || validate_attempt(attempt).is_err()
    {
        return;
    }
    let (state, reason) = match collection["background_collection"].as_str() {
        Some("RETRIES_EXHAUSTED") => (
            "RETRIES_EXHAUSTED",
            "automatic collection retries exhausted",
        ),
        Some("LAST_BUSY") => (
            "LAST_BUSY",
            "last automatic collection was busy, queue status unknown",
        ),
        Some("LAST_FAILED") => (
            "LAST_FAILED",
            "last automatic collection failed, queue status unknown",
        ),
        Some("LAST_SUCCEEDED") => (
            "LAST_SUCCEEDED",
            "last collection reported success but publication is still unverified",
        ),
        Some("NO_SAMPLE") => (
            "NO_SAMPLE",
            "no automatic collection recorded, queue status unknown",
        ),
        _ if v["scheduler"]["native_state"] == "COMPLETED" => {
            ("UNCONFIRMED", "collection queue status unknown")
        }
        _ => return,
    };
    let recovery = format!(
        "Publication not observed ({reason}). To collect and list this attempt, use `ml-exp results {project}/{run} --attempt {attempt} --collect --list`."
    );
    v["publication"]["background_collection"] = json!(state);
    v["publication"]["recovery"] = json!(recovery);
}

pub(super) fn annotate_training(v: &mut Value) {
    if v["scheduler"]["state"] == "SUCCEEDED"
        && v["worker"]["state"] != "FINISHED"
        && v["training"]["status"] == "UNKNOWN"
        && v["publication"]["download_available"] != true
    {
        v["training"]["diagnostic"] = json!("SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT");
    } else if v["scheduler"]["state"] == "FAILED"
        && v["worker"]["state"] == "PREPARED"
        && v["training"]["status"] == "UNKNOWN"
    {
        v["training"]["diagnostic"] = json!("WORKER_FAILED_BEFORE_START_RECEIPT");
    }
}

#[test]
fn cloud_success_without_verdict_requires_training_receipt() {
    let mut v = json!({
        "project": "demo",
        "run_id": "sample",
        "scheduler": {"state": "SUCCEEDED", "native_state": "Succeeded"},
        "worker": {"state": "STARTED"},
        "training": {"status": "UNKNOWN"},
        "publication": {"download_available": false}
    });
    apply_run_state(&mut v, &Value::Null);
    assert_eq!(v["run_state"], "UNVERIFIED");
    assert_eq!(v["scheduler"]["state"], "SUCCEEDED");
    assert_eq!(
        v["training"]["diagnostic"],
        "SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT"
    );
    let rendered = crate::presentation::concise_status_for(&v, false).unwrap();
    assert!(rendered.contains("State: UNVERIFIED"));
    assert!(!rendered.contains("State: SUCCEEDED"));
    assert!(!rendered.contains("Slurm"));
    assert_eq!(
        crate::wait::evaluate_run(&v, crate::wait::WaitUntil::Succeeded),
        crate::wait::RunOutcome::FailedEarly
    );
    v["worker"]["state"] = json!("FINISHED");
    v["training"] = json!({"status":"COMPLETED","exit_code":0});
    apply_run_state(&mut v, &Value::Null);
    assert_eq!(v["run_state"], "SUCCEEDED");
}

#[test]
fn slurm_success_waits_for_exact_receipt_independently_of_publication() {
    let mut v = json!({"project":"p","run_id":"r","scheduler":{"state":"SUCCEEDED","native_state":"COMPLETED"},"worker":{"state":"STARTED"},"training":{"status":"UNKNOWN"},"publication":{"download_available":true}});
    apply_run_state(&mut v, &Value::Null);
    assert_eq!(v["run_state"], "FINALIZING");
    assert_eq!(v["scheduler"]["state"], "SUCCEEDED");
    let rendered = crate::presentation::concise_status_for(&v, false).unwrap();
    assert!(rendered.contains("State: FINALIZING"));
    assert!(!rendered.contains("State: SUCCEEDED"));
    assert_eq!(
        crate::presentation::compact_status_json(&v)["run_state"],
        "FINALIZING"
    );
    apply_run_state(&mut v, &json!("UNVERIFIED"));
    assert_eq!(v["run_state"], "UNVERIFIED");
    v["worker"]["state"] = json!("FINISHED");
    v["training"] = json!({"status":"COMPLETED","exit_code":0});
    v["publication"]["download_available"] = json!(false);
    apply_run_state(&mut v, &json!("SUCCEEDED"));
    assert_eq!(v["run_state"], "SUCCEEDED");
    v["training"] = json!({"status":"FAILED","exit_code":1});
    apply_run_state(&mut v, &json!("FAILED"));
    assert_eq!(v["run_state"], "FAILED");
}

#[test]
fn cloud_collection_reconciles_a_late_receipt_before_wait_decides() {
    let scheduler = json!({"attempt_id":"attempt-002","state":"SUCCEEDED",
        "detail":{"backend":"pai-test","backend_job_id":"job-2",
            "raw_state":"Succeeded","run_state":"UNVERIFIED"}});
    let observe_from = |collection: Value, initial: &str| {
        let mut scheduler = scheduler.clone();
        scheduler["detail"]["run_state"] = json!(initial);
        let worker = if initial == "SUCCEEDED" {
            "FINISHED"
        } else {
            "STARTED"
        };
        let flow = Flow {
            reference: Reference {
                server: String::new(),
                project: "demo".into(),
                run_id: "trial".into(),
                attempt_id: Some("attempt-002".into()),
                saved: Value::Null,
                preparation: None,
                submission: None,
            },
            attempt: Some("attempt-002".into()),
            evidence: Map::new(),
            preparation: json!({}),
            run: json!({"run_state":initial,"evidence":{"scheduler":scheduler,
                "worker":{"attempt_id":"attempt-002","state":worker},
                "model":{"attempt_id":"attempt-002","detail":{"step":256}}}}),
            listing: json!({}),
            materialized: true,
            progress: json!({}),
            collection: Value::Null,
            collection_error: None,
            progress_enabled: false,
            preparations_enabled: false,
            details: false,
            saved: false,
        };
        let Step::Read(read) = flow.collection().unwrap() else {
            panic!("expected collection")
        };
        let Step::Complete(value) = read.accept(Ok(collection)).unwrap() else {
            panic!("expected status")
        };
        value
    };
    let observe = |collection| observe_from(collection, "UNVERIFIED");
    let mut collection = json!({"project":"demo","run_id":"trial","attempt_id":"attempt-002",
        "status":"NOT_OBSERVED","verification":"PENDING","download_available":false,
        "run_state":"SUCCEEDED","training":{"status":"COMPLETED","exit_code":0},
        "evidence":{"scheduler":scheduler,
            "worker":{"attempt_id":"attempt-002","state":"FINISHED"},
            "process":{"attempt_id":"attempt-002","state":"COMPLETED"}}});
    collection["evidence"]["scheduler"]["detail"]["run_state"] = json!("SUCCEEDED");
    let status = observe(collection.clone());
    assert_eq!(status["run_state"], "SUCCEEDED");
    assert_eq!(status["worker"]["state"], "FINISHED");
    assert_eq!(status["training"]["process_state"], "COMPLETED");
    assert_eq!(
        crate::wait::evaluate_run(&status, crate::wait::WaitUntil::Succeeded),
        crate::wait::RunOutcome::Satisfied
    );
    assert_eq!(status["publication"]["download_available"], false);
    assert!(status["training"]["diagnostic"].is_null());
    let mut silent = collection.clone();
    silent["evidence"]["scheduler"]["detail"]["training_diagnostic"] = json!("EMPTY_TRAINING_LOGS");
    let compact = crate::presentation::compact_status_json(&observe(silent.clone()));
    assert_eq!(compact["scheduler"]["state"], "SUCCEEDED");
    assert_eq!(compact["run_state"], "SUCCEEDED");
    assert_eq!(compact["training"]["diagnostic"], "EMPTY_TRAINING_LOGS");
    for diagnostic in [
        "REQUIRED_METRICS_UNVERIFIED",
        "TRAINING_LOG_HASH_MISMATCH",
        "EMPTY_TRAINING_LOGS",
        "CONFLICTING_PROCESS_EXIT",
    ] {
        let mut late = silent.clone();
        late["run_state"] = json!("UNVERIFIED");
        let detail = &mut late["evidence"]["scheduler"]["detail"];
        detail["run_state"] = json!("UNVERIFIED");
        detail["training_diagnostic"] = json!(diagnostic);
        for initial in ["SUCCEEDED", "UNVERIFIED"] {
            let updated = observe_from(late.clone(), initial);
            let compact = crate::presentation::compact_status_json(&updated);
            assert_eq!(compact["scheduler"]["state"], "SUCCEEDED");
            assert_eq!(compact["run_state"], "UNVERIFIED");
            assert_eq!(compact["training"]["diagnostic"], diagnostic);
            assert_eq!(updated["training"]["exit_code"], 0);
            assert_eq!(
                crate::wait::evaluate_run(&updated, crate::wait::WaitUntil::Succeeded),
                crate::wait::RunOutcome::FailedEarly
            );
        }
        for (path, replacement) in [
            ("/evidence/scheduler/detail/backend_job_id", json!("job-1")),
            ("/evidence/process/attempt_id", json!("attempt-001")),
            ("/evidence/worker/attempt_id", json!("attempt-001")),
        ] {
            let mut unrelated = late.clone();
            *unrelated.pointer_mut(path).unwrap() = replacement;
            let unchanged = observe_from(unrelated, "SUCCEEDED");
            assert_eq!(unchanged["run_state"], "SUCCEEDED");
            assert!(unchanged["training"]["diagnostic"].is_null());
        }
        late["training"]["exit_code"] = json!(1);
        let inconsistent = observe_from(late, "SUCCEEDED");
        assert_ne!(inconsistent["training"]["diagnostic"], diagnostic);
        assert_ne!(inconsistent["run_state"], "SUCCEEDED");
    }
    silent["evidence"]["scheduler"]["attempt_id"] = json!("attempt-001");
    assert_eq!(
        observe(silent)["training"]["diagnostic"],
        "SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT"
    );
    for (path, replacement) in [
        ("/evidence/worker/attempt_id", json!("attempt-001")),
        ("/evidence/scheduler/detail/backend_job_id", json!("job-1")),
        ("/training/exit_code", json!(1)),
        ("/evidence/worker/state", json!("STARTED")),
        ("/evidence/scheduler/detail/run_state", json!("UNVERIFIED")),
    ] {
        let mut incomplete = collection.clone();
        *incomplete.pointer_mut(path).unwrap() = replacement;
        assert_eq!(observe(incomplete)["run_state"], "UNVERIFIED");
    }
    collection["run_state"] = json!("FAILED");
    collection["evidence"]["scheduler"]["detail"]["run_state"] = json!("FAILED");
    collection["evidence"]["process"]["state"] = json!("FAILED");
    collection["training"] = json!({"status":"FAILED","exit_code":1});
    assert_eq!(observe(collection)["run_state"], "FAILED");
}

#[test]
fn completed_slurm_attempt_keeps_publication_recovery_separate() {
    let finish = |collection: Value| {
        Flow {
            reference: Reference {
                server: String::new(),
                project: "demo".into(),
                run_id: "trial".into(),
                attempt_id: Some("attempt-002".into()),
                saved: Value::Null,
                preparation: None,
                submission: None,
            },
            attempt: Some("attempt-002".into()),
            evidence: Map::new(),
            preparation: json!({}),
            run: json!({"evidence":{
                "scheduler":{"attempt_id":"attempt-002","state":"SUCCEEDED",
                    "detail":{"raw_state":"COMPLETED","run_state":"SUCCEEDED"}},
                "worker":{"attempt_id":"attempt-002","state":"FINISHED"}
            }}),
            listing: json!({}),
            materialized: true,
            progress: json!({}),
            collection,
            collection_error: None,
            progress_enabled: false,
            preparations_enabled: false,
            details: false,
            saved: false,
        }
        .finish()
    };
    let mut collection = json!({"project":"demo","run_id":"trial","attempt_id":"attempt-002",
        "training":{"status":"COMPLETED","exit_code":0},
        "status":"NOT_OBSERVED","phase":"NOT_OBSERVED","verification":"PENDING",
        "download_available":false,"diagnostic":"ARTIFACT_PUBLICATION_NOT_OBSERVED",
        "background_collection":"RETRIES_EXHAUSTED"});
    let v = finish(collection.clone());
    assert_eq!(v["run_state"], "SUCCEEDED");
    assert_eq!(v["publication"]["download_available"], false);
    assert_eq!(
        crate::presentation::compact_status_json(&v)["publication"]["background_collection"],
        "RETRIES_EXHAUSTED"
    );
    for rendered in [
        crate::presentation::concise_status_for(&v, false).unwrap(),
        crate::presentation::status_summary(&v).unwrap(),
    ] {
        assert!(
            rendered.contains("automatic collection retries exhausted"),
            "{rendered}"
        );
        assert!(
            rendered.contains("ml-exp results demo/trial --attempt attempt-002 --collect --list")
        );
    }
    collection["background_collection"] = json!("NO_SAMPLE");
    assert!(
        finish(collection.clone())["publication"]["recovery"]
            .as_str()
            .unwrap()
            .contains("queue status unknown")
    );
    collection["attempt_id"] = json!("attempt-001");
    assert!(finish(collection.clone())["publication"]["recovery"].is_null());
    collection["attempt_id"] = json!("attempt-002");
    collection["status"] = json!("AVAILABLE");
    collection["verification"] = json!("SHA256_VERIFIED");
    collection["download_available"] = json!(true);
    collection["diagnostic"] = Value::Null;
    use crate::wait::{RunOutcome, WaitUntil, evaluate_run};
    let until = WaitUntil::parse("results-ready").unwrap();
    assert_eq!(until.label(), "results-ready");
    assert_eq!(
        evaluate_run(&v, WaitUntil::Succeeded),
        RunOutcome::Satisfied
    );
    assert_eq!(evaluate_run(&v, until), RunOutcome::Pending);
    let mut unverified = collection.clone();
    unverified["verification"] = json!("PENDING");
    assert_eq!(
        evaluate_run(&finish(unverified), until),
        RunOutcome::Pending
    );
    let ready = finish(collection);
    assert_eq!(evaluate_run(&ready, until), RunOutcome::Satisfied);
    assert!(ready["publication"]["recovery"].is_null());
    assert_eq!(ready["publication"]["download_available"], true);
}

#[test]
fn terminal_scheduler_state_does_not_prove_training_success() {
    let mut v = json!({"scheduler":{"state":"SUCCEEDED"},"worker":{"state":"STARTED"},"training":{"status":"UNKNOWN"}});
    annotate_training(&mut v);
    assert_eq!(
        v["training"]["diagnostic"],
        "SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT"
    );
    assert_eq!(v["scheduler"]["state"], "SUCCEEDED");
    let mut v = json!({"scheduler":{"state":"FAILED"},"worker":{"state":"PREPARED"},"training":{"status":"UNKNOWN"}});
    annotate_training(&mut v);
    assert_eq!(
        v["training"]["diagnostic"],
        "WORKER_FAILED_BEFORE_START_RECEIPT"
    );
}

/// Explicit effect shell: every planned operation is a GET. No provider refresh,
/// result collection, retry, cancellation or acknowledgement is dispatched.
pub fn observe(
    client: &Client,
    health: &Value,
    saved: Option<&Value>,
    selection: Selection<'_>,
    details: bool,
) -> Result<Value, Error> {
    let mut step = begin(client.base_url(), health, saved, selection, details)?;
    loop {
        step = match step {
            Step::Complete(mut value) => {
                if crate::session::offers(health, "metric-health.v1")
                    && value["attempt_id"].is_string()
                {
                    let path = format!(
                        "/api/runs/{}/{}/tracking",
                        observation::segment(value["project"].as_str().ok_or(Error::Response)?)?,
                        observation::segment(value["run_id"].as_str().ok_or(Error::Response)?)?
                    );
                    match client.get(&path) {
                        Ok(doc) => attach_tracking(&mut value, &doc),
                        Err(_) => value["tracking"] = json!({"status":"UNAVAILABLE"}),
                    }
                }
                return Ok(value);
            }
            Step::Read(read) => {
                let response = client.get(read.path());
                read.accept(response)?
            }
        };
    }
}

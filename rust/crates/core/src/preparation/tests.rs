use super::*;
fn request() -> Request {
    serde_json::from_value(json!({"request_id":"a".repeat(32),"run":{"run_id":"trial","runtime_id":format!("runtime.{}","1".repeat(64)),"executor":"dlc","command":["train"],"resources":{"gpus":1,"cpus":2,"memory_gb":4},"walltime_seconds":300,"seed":42},"approval":{"max_gpu_hours":1.0,"reason":"test"}})).unwrap()
}
#[test]
fn prepare_allows_optional_cost_metadata_and_refuses_runtime_ambiguity() {
    let mut a = request();
    assert!(a.validate("demo").is_ok());
    a.approval.max_gpu_hours = 0.;
    assert!(a.validate("demo").is_ok());
    a = request();
    let id = a.id("demo").unwrap();
    a.run.insert("seed".into(), json!(43));
    assert_eq!(id, a.id("demo").unwrap()); // same recovery slot, shell detects payload conflict
    assert_ne!(id, a.id("other").unwrap());
    a.runtime = Some(crate::cloud::build::Definition {
        source_id: format!("source.{}", "2".repeat(64)),
        executor: "dlc".into(),
        base_image: format!("registry.example/base@sha256:{}", "3".repeat(64)),
        dockerfile: "Dockerfile".into(),
    });
    assert!(a.validate("demo").is_err());
    a.run.remove("runtime_id");
    assert!(a.validate("demo").is_ok());
}
#[test]
fn matrix_has_stable_independent_children_and_rejects_unbounded_or_duplicate_choices() {
    let mut b = Batch {
        request_id: "b".repeat(32),
        experiment: request(),
        parameters: std::collections::BTreeMap::from([(
            "lr".into(),
            vec![json!(0.01), json!(0.02)],
        )]),
        seeds: vec![42, 43],
    };
    let children = b.expand("demo").unwrap();
    assert_eq!(children.len(), 4);
    assert_eq!(json!(children), json!(b.expand("demo").unwrap()));
    assert_eq!(
        children
            .iter()
            .map(|c| c.id("demo").unwrap())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        4
    );
    assert_eq!(children[0].run["parameters"]["lr"], 0.01);
    assert_eq!(children[1].run["seed"], 43);
    b.seeds = vec![42, 42];
    assert!(b.expand("demo").is_err());
    b.seeds = vec![42];
    b.parameters.insert("lr".into(), vec![json!(1), json!(1)]);
    assert!(b.expand("demo").is_err());
    b.parameters
        .insert("lr".into(), (0..257).map(|n| json!(n)).collect());
    assert!(b.expand("demo").is_err());
}
#[test]
fn scheduling_slots_follow_scheduler_evidence_and_reserve_unknown_effects() {
    assert!(!occupied(&json!({"status":"PREPARING","submission":null})));
    assert!(occupied(&json!({"status":"UNKNOWN"})));
    assert!(!occupied(&json!({"submission":{"status":"PREPARED"}})));
    assert!(occupied(
        &json!({"submission":{"status":"RECONCILE_REQUIRED"}})
    ));
    assert!(occupied(
        &json!({"submission":{"status":"VERIFIED","training":"COMPLETED","execution":{"result":{"observation":{"status":{"state":"RUNNING"}}}}}})
    ));
    for terminal in ["SUCCEEDED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED"] {
        assert!(!occupied(
            &json!({"submission":{"status":"VERIFIED","cloud_observation":{"observation":{"state":terminal}}}})
        ));
        assert!(!occupied(
            &json!({"submission":{"status":"VERIFIED","execution":{"result":{"observation":{"status":{"state":terminal}}}}}})
        ));
    }
}

#[test]
fn classify_pending_separates_active_builds_failures_and_abandoned_preparations() {
    // Active OCI -> SIF conversion stays PREPARING_IMAGE regardless of age.
    let converting = json!({
        "status": "PREPARING",
        "phase": "ENVIRONMENT_PREPARATION",
        "auto_submit": false,
        "runtime": {
            "status": "EXECUTING",
            "build_error": {"code": "OCI_TO_SIF_EXECUTING", "phase": "OCI_TO_SIF"}
        }
    });
    let s = classify_pending(&converting, Some(3600));
    assert_eq!(s.state, "PREPARING_IMAGE");
    assert_eq!(s.note, "converting OCI -> SIF");

    // Reconciled-back-to-PREPARED DSW failure (like df-step-v1) is FAILED, never PREPARING_IMAGE.
    let reconciled_fail = json!({
        "status": "PREPARING",
        "phase": "ENVIRONMENT_PREPARATION",
        "auto_submit": false,
        "runtime": {
            "status": "PREPARED",
            "phase": "PREPARED",
            "build_error": {
                "code": "BUILD_RECEIPT_MISSING",
                "retry_safe": true,
                "build_failure": {
                    "code": "PAI_DSW_BUILD_FAILED",
                    "details": {"phase": "BUILDING_ON_DSW", "reason": "DSW_WORKER_FAILED"}
                }
            }
        }
    });
    let s = classify_pending(&reconciled_fail, Some(500_000));
    assert_eq!(s.state, "FAILED");
    assert_eq!(s.note, "image build failed: DSW_WORKER_FAILED");
    assert_eq!(s.image_error_code.as_deref(), Some("PAI_DSW_BUILD_FAILED"));

    // Ready image whose client abandoned before execute is NOT_SUBMITTED after grace window.
    let ready_abandoned = json!({
        "status": "PREPARING",
        "phase": "ENVIRONMENT_PREPARATION",
        "auto_submit": false,
        "runtime": {"status": "READY", "phase": "READY", "build_error": null}
    });
    assert_eq!(
        classify_pending(&ready_abandoned, Some(60)).state,
        "PREPARING_IMAGE"
    );
    let stale = classify_pending(&ready_abandoned, Some(3600));
    assert_eq!(stale.state, "NOT_SUBMITTED");
    assert_eq!(stale.note, "prepared; not submitted");

    // Never-dispatched build without auto_submit is NOT_SUBMITTED after grace window.
    let not_dispatched = json!({
        "status": "PREPARING",
        "phase": "ENVIRONMENT_PREPARATION",
        "auto_submit": false,
        "runtime": {
            "status": "PREPARED",
            "build_error": {"code": "NATIVE_BUILD_NOT_DISPATCHED"}
        }
    });
    let nd = classify_pending(&not_dispatched, Some(900));
    assert_eq!(nd.state, "NOT_SUBMITTED");
    assert_eq!(nd.note, "build not dispatched");

    // A ready runtime waiting for submission is not an image build.
    let armed = json!({
        "status": "PREPARING",
        "phase": "ENVIRONMENT_PREPARATION",
        "auto_submit": true,
        "auto_submitted": false,
        "runtime": {"status": "READY"}
    });
    let armed_s = classify_pending(&armed, Some(3600));
    assert_eq!(armed_s.state, "AWAITING_SUBMISSION");
    for (runtime, expected) in [
        ("EXISTING", "AWAITING_SUBMISSION"),
        ("EXECUTING", "PREPARING_IMAGE"),
        ("PREPARED", "PREPARING_IMAGE"),
    ] {
        let mut prep = armed.clone();
        prep["runtime"]["status"] = json!(runtime);
        assert_eq!(classify_pending(&prep, Some(3600)).state, expected);
    }
    assert_eq!(armed_s.note, "awaiting auto-submit");
}

#[test]
fn an_armed_build_without_a_known_result_is_still_being_prepared() {
    let armed = |build_error: Value| {
        json!({"status":"PREPARING","auto_submit":true,"auto_submitted":false,
            "runtime":{"status":"RECONCILE_REQUIRED","build_error":build_error}})
    };
    let dropped = json!({"code":"OCI_TO_SIF_UNCONFIRMED","phase":"OCI_TO_SIF",
        "process":{"exit_code":255,"timed_out":false}});
    let timed_out = json!({"code":"OCI_TO_SIF_UNCONFIRMED","phase":"OCI_TO_SIF",
        "process":{"exit_code":null,"timed_out":true}});
    let refused = json!({"code":"OCI_TO_SIF_UNCONFIRMED","phase":"OCI_TO_SIF",
        "stderr":"disk full","process":{"exit_code":1,"timed_out":false}});
    for (error, expected) in [
        (json!({"code":"BUILD_RECEIPT_MISSING"}), "PREPARING_IMAGE"),
        (
            json!({"code":"BUILD_RECOVERY_UNCHECKED"}),
            "PREPARING_IMAGE",
        ),
        (
            json!({"code":"NATIVE_BUILD_RPC_UNCERTAIN"}),
            "PREPARING_IMAGE",
        ),
        (
            json!({"code":"BUILD_RECEIPT_MISSING","build_failure":{"code":"NATIVE_BUILD_RPC_UNCERTAIN"}}),
            "PREPARING_IMAGE",
        ),
        (dropped.clone(), "PREPARING_IMAGE"),
        (timed_out, "PREPARING_IMAGE"),
        (
            json!({"code":"BUILD_RECEIPT_MISSING","build_failure":{"code":"PAI_DSW_BUILD_FAILED"}}),
            "FAILED",
        ),
        (json!({"code":"PAI_DSW_BUILD_FAILED"}), "FAILED"),
        (refused, "FAILED"),
    ] {
        let prep = armed(error.clone());
        assert_eq!(classify_pending(&prep, None).state, expected, "{error}");
    }

    // Nobody asks again for a preparation that is not armed, or was given up.
    for (key, value) in [("auto_submit", json!(false)), ("abandoned", json!(true))] {
        let mut prep = armed(dropped.clone());
        prep[key] = value;
        assert_eq!(classify_pending(&prep, None).state, "FAILED", "{key}");
    }
    // The builder has proven that nothing is left of this one.
    let mut proven = armed(json!({"code":"BUILD_RECEIPT_MISSING","retry_safe":true}));
    proven["runtime"]["status"] = json!("PREPARED");
    assert_eq!(classify_pending(&proven, None).state, "FAILED");
}

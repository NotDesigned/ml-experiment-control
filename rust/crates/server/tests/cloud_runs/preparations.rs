//! Preparations keep one recovery slot for each exact request.
use super::*;

/// Returns the preparation that is later found through the server.
pub(super) fn one_slot_owns_a_request(fixture: &Fixture, service: &Service) -> Value {
    let Fixture { runs, runtime, .. } = fixture;
    // One recovery slot owns the exact request. Preparing or reading it cannot
    // allocate a provider job, silently accept a changed payload or create a Run.
    let setup: ml_exp_core::preparation::Request = serde_json::from_value(json!({
        "request_id":"a".repeat(32), "run": {"run_id":"setup-only", "runtime_id":runtime.runtime_id,
        "executor":"pai-h200", "command":["python","train.py"], "resources":{"gpus":1,"cpus":8,"memory_gb":64},
        "walltime_seconds":300,"seed":42}, "approval":{"max_gpu_hours":1.0}
    })).unwrap();
    let setup_view = service
        .experiment_prepare("demo", setup.clone(), None)
        .unwrap();
    let setup_id = setup_view["preparation_id"].as_str().unwrap();
    assert_eq!(setup_view["status"], "PREPARED");
    assert_eq!(setup_view["scheduler_submitted"], false);
    assert_eq!(
        service
            .experiment_prepare("demo", setup.clone(), None)
            .unwrap(),
        setup_view
    );
    assert_eq!(
        service.experiment_status("demo", setup_id).unwrap(),
        setup_view
    );
    assert_eq!(
        service.experiment_for_run("demo", "setup-only").unwrap(),
        Some(setup_view.clone())
    );
    assert_eq!(
        service.experiment_for_run("demo", "not-prepared").unwrap(),
        None
    );
    assert_eq!(
        service
            .experiment_status("demo", &format!("preparation-{}", "9".repeat(32)))
            .unwrap_err()
            .http_status,
        Some(404)
    );
    let mut discover_setup = setup.clone();
    discover_setup.request_id = "d".repeat(32);
    discover_setup
        .run
        .insert("run_id".into(), json!("discover-only"));
    let discover_view = service
        .experiment_prepare("demo", discover_setup, None)
        .unwrap();
    let mut changed_setup = setup.clone();
    changed_setup.run.insert("seed".into(), json!(43));
    assert!(
        service
            .experiment_prepare("demo", changed_setup, None)
            .is_err()
    );
    // A Slurm-only or absent source has no cloud attempt. Reject before
    // reserving the setup, rather than retrying a generic 404 forever.
    for field in ["mount_runs", "resume_state_from"] {
        let mut invalid = setup.clone();
        invalid.request_id = "8".repeat(32);
        invalid.run.insert(
            field.into(),
            if field == "mount_runs" {
                json!([{"name":"state","run_id":"slurm-only","attempt_id":"attempt-001"}])
            } else {
                json!({"run_id":"slurm-only","attempt_id":"attempt-001"})
            },
        );
        let id = invalid.id("demo").unwrap();
        let error = service
            .experiment_prepare("demo", invalid, None)
            .unwrap_err();
        assert_eq!(error.code, "STATE_SOURCE_NOT_MOUNTABLE");
        assert_eq!(error.http_status, Some(422));
        assert!(service.experiment_status("demo", &id).is_err());
    }
    let mut oversized = setup.clone();
    oversized.request_id = "b".repeat(32);
    oversized.run.insert(
        "resources".into(),
        json!({"gpus":9,"cpus":8,"memory_gb":64}),
    );
    let error = service
        .experiment_prepare("demo", oversized.clone(), None)
        .unwrap_err();
    assert_eq!(error.http_status, Some(422));
    assert!(
        service
            .experiment_status("demo", &oversized.id("demo").unwrap())
            .is_err()
    );
    assert!(!runs.join("setup-only").exists());
    // Research parameters need not fit an invented half-package estimate.
    // Preparing persists the same identity but creates no Run or provider job.
    let mut metadata = setup.clone();
    metadata.request_id = "c".repeat(32);
    metadata.run.insert(
        "parameters".into(),
        json!({"description":"x".repeat(40 * 1024)}),
    );
    let value = service
        .experiment_prepare("demo", metadata.clone(), None)
        .unwrap();
    assert_eq!(value["status"], "PREPARED");
    assert_eq!(value["scheduler_submitted"], false);
    assert_eq!(
        service.experiment_prepare("demo", metadata, None).unwrap(),
        value
    );
    assert_eq!(
        service
            .experiment_status("demo", value["preparation_id"].as_str().unwrap())
            .unwrap(),
        value
    );
    assert!(!runs.join("setup-only").exists());
    discover_view
}

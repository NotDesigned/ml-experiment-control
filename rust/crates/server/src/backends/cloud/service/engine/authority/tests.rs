use super::*;
use ml_exp_core::cloud::launch;
#[test]
fn dataset_manifests_over_their_budget_are_a_typed_refusal_not_missing_evidence() {
    let refused = planning_error(ml_exp_core::cloud::Error(
        ml_exp_core::datasets::ManifestsTooLarge::CAUSE,
    ));
    assert_eq!(refused.code, "DATASET_MANIFESTS_TOO_LARGE");
    assert_eq!(refused.http_status, Some(422));
    assert!(!refused.uncertain);
    let public = crate::error::Error::from(refused);
    assert_eq!(
        (public.status, public.code),
        (422, "DATASET_MANIFESTS_TOO_LARGE")
    );
    assert_eq!(
        planning_error(ml_exp_core::cloud::Error("cloud dataset scope")).code,
        "CLOUD_DATASET_SCOPE_MISMATCH"
    );
    assert_eq!(
        planning_error(ml_exp_core::cloud::Error("cloud checkpoint scope")).code,
        "CLOUD_CHECKPOINT_SCOPE_MISMATCH"
    );
    assert_eq!(
        planning_error(ml_exp_core::cloud::Error(
            "cloud Run authority or unsupported input"
        ))
        .code,
        cloud::Error::evidence().code
    );
}
/// Request, manifest and receipt bounds keep an ordinary Run far below 8 MiB, so
/// this compiles the oversized package directly rather than through a Run.
#[test]
fn a_package_over_its_download_budget_is_a_typed_refusal_not_missing_evidence() {
    let mut package = launch::compile(launch::Input {
        root: "/mnt/workspace/runs",
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: "/workspace",
        argv: &["train".into()],
        timeout_seconds: 300,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: launch::StorageLayout {
            mount: "/mnt/workspace".into(),
            runs: "/mnt/workspace/runs".into(),
            datasets: "/mnt/workspace/datasets".into(),
        },
        channel: ml_exp_core::cloud::exchange::Channel {
            url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    package.validate().unwrap();
    package.artifacts = Some(ml_exp_core::artifacts::publication::Policy {
        required_files: (0..20_000)
            .map(|i| format!("{}/{i:05}", "x".repeat(500)))
            .collect(),
    });
    assert!(
        serde_json::to_vec(&package).unwrap().len() > launch::MAX_PACKAGE_BYTES,
        "the fixture must exceed the budget"
    );
    let refused = launch_error(package.validate().unwrap_err());
    assert_eq!(refused.code, "LAUNCH_METADATA_TOO_LARGE");
    assert_eq!(refused.http_status, Some(422));
    assert!(!refused.uncertain);
    let command = package.download_command("/worker").err().unwrap();
    assert_eq!(launch_error(command).code, "LAUNCH_METADATA_TOO_LARGE");
    let public = crate::error::Error::from(refused);
    assert_eq!(
        (public.status, public.code),
        (422, "LAUNCH_METADATA_TOO_LARGE")
    );
    // Any other compile failure stays the generic evidence refusal.
    assert_eq!(
        launch_error(ml_exp_core::cloud::Error("cloud storage binding")).code,
        cloud::Error::evidence().code
    );
}

#[test]
fn bind_frozen_prebuilt_runtime_preserves_existing_run_across_worker_upgrade_and_rejects_real_drift()
 {
    let old_worker = format!("sha256:{}", "1".repeat(64));
    let new_worker = format!("sha256:{}", "2".repeat(64));
    let authored =
        ml_exp_core::cloud::agent::prebuilt_runtime("local-5090", "rgdn", Some(&old_worker), false)
            .unwrap();
    let authored_sha = canonical::digest(&json!(authored)).unwrap();
    let existing_run = json!({
        "native_creation": {
            "runtime_sha256": authored_sha,
        },
        "native_cloud": {
            "worker_sha256": old_worker,
        }
    });

    // Upgrade `builds.worker_sha256` to `new_worker` and flip `default` -> restores exact authored Runtime!
    let mut upgraded =
        ml_exp_core::cloud::agent::prebuilt_runtime("local-5090", "rgdn", Some(&new_worker), true)
            .unwrap();
    assert_ne!(canonical::digest(&json!(upgraded)).unwrap(), authored_sha);
    bind_frozen_prebuilt_runtime(&mut upgraded, &existing_run);
    assert_eq!(json!(upgraded), json!(authored));
    assert_eq!(canonical::digest(&json!(upgraded)).unwrap(), authored_sha);

    // Real runtime drift (different runtime name/image) is never masked!
    let mut wrong_rt =
        ml_exp_core::cloud::agent::prebuilt_runtime("local-5090", "host", Some(&new_worker), true)
            .unwrap();
    bind_frozen_prebuilt_runtime(&mut wrong_rt, &existing_run);
    assert_ne!(canonical::digest(&json!(wrong_rt)).unwrap(), authored_sha);
}

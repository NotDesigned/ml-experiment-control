use super::*;
use crate::backends::cloud;
#[test]
fn disabled_dataset_transfer_is_not_an_unknown_write() {
    use crate::backends::slurm::service::Error as E;
    let disabled = Error::from(E::DatasetUnsupported);
    assert_eq!(disabled.status, 422);
    assert_eq!(disabled.code, "DATASET_UPLOAD_UNSUPPORTED");
    assert_eq!(Error::from(E::DatasetUnavailable).status, 503);
}
#[test]
fn public_failures_keep_actionable_types_and_never_echo_untrusted_codes() {
    for (code, status) in [
        ("INPUT_NOT_READY", 409),
        ("EXEC_CONFIG_TOO_LARGE", 422),
        ("EXEC_IMAGE_REQUIRED", 422),
        ("EXEC_CANCEL_UNSUPPORTED", 422),
        ("LAUNCH_METADATA_TOO_LARGE", 422),
        ("DATASET_NOT_FOUND", 404),
        ("DATASET_MANIFESTS_TOO_LARGE", 422),
        ("CODE_SOURCE_TOO_LARGE", 422),
        ("CODE_DELIVERY_UNSUPPORTED", 422),
        ("CODE_DELIVERY_WORKER_OUTDATED", 422),
        ("WORKER_BINARY_UNAVAILABLE", 409),
        ("DEBUG_MACHINE_LIMIT", 409),
        ("ARTIFACTS_ADMINISTRATIVELY_REMOVED", 410),
        ("ARTIFACT_NOT_PUBLISHED", 409),
        ("OSS_DATASET_SCOPE_DENIED", 422),
        ("OSS_LISTING_UNSUPPORTED", 501),
        ("OSS_LISTING_PAGE_INVALID", 422),
        ("OSS_LISTING_DENIED", 403),
        ("OSS_DIRECTORY_NOT_FOUND", 404),
        ("OSS_LISTING_UNAVAILABLE", 503),
        ("SHARED_DATASET_NOT_FOUND", 409),
        ("SHARED_DATASET_NAMES_COLLIDE", 422),
        ("DERIVED_RUN_NOT_ENDED", 409),
        ("DERIVED_METRIC_NAME_CONFLICT", 409),
        ("DERIVED_BATCH_TOO_LARGE", 413),
        ("DERIVED_METRICS_INVALID", 422),
        ("WANDB_REBUILD_PUBLICATION_NOT_FINISHED", 409),
        ("WANDB_REBUILD_RUN_NOT_ENDED", 409),
        ("WANDB_REBUILD_LIST_TOO_LARGE", 413),
        ("WANDB_REBUILD_NAMES_INVALID", 422),
        ("OSS_DATASET_READ_FAILED", 503),
        ("OSS_DATASET_VERIFICATION_FAILED", 422),
        ("STATE_SOURCE_NOT_MOUNTABLE", 422),
        ("STATE_SOURCE_PURGED", 422),
        ("NO_CHECKPOINT_TO_CONTINUE", 422),
        ("OVERRIDE_NOT_READ", 422),
        ("CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED", 409),
        ("RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE", 409),
        ("CLOUD_CHECKPOINT_SCOPE_MISMATCH", 409),
        ("CLOUD_CHECKPOINT_RESTORE_INVALID", 409),
        ("CLOUD_DATASET_SCOPE_MISMATCH", 409),
        ("CLOUD_STORAGE_LOW", 409),
        ("CHECKPOINT_ARCHIVE_UNAVAILABLE", 409),
        ("CHECKPOINT_ARCHIVE_MISMATCH", 409),
        ("RUN_ALREADY_EXISTS", 409),
    ] {
        let public = Error::from(cloud::Error {
            code: code.into(),
            http_status: None,
            uncertain: false,
        });
        assert_eq!(public.code, code);
        assert_eq!(public.status, status);
    }
    let unpublished = Error::from(cloud::Error {
        code: "ARTIFACT_NOT_PUBLISHED".into(),
        http_status: None,
        uncertain: false,
    });
    assert_eq!(unpublished.status, 409);
    assert_eq!(unpublished.code, "ARTIFACT_NOT_PUBLISHED");
    assert!(unpublished.detail.contains("ml-exp results RUN --collect"));

    let public = Error::from(cloud::Error {
        code: "untrusted-secret-provider-error".into(),
        http_status: Some(422),
        uncertain: false,
    });
    assert_eq!(public.status, 422);
    assert!(!public.detail.contains("secret"));
    // A possible effect always takes precedence over a convenient status.
    let public = Error::from(cloud::Error {
        code: "LAUNCH_METADATA_TOO_LARGE".into(),
        http_status: Some(422),
        uncertain: true,
    });
    assert_eq!(public.status, 500);
    assert_eq!(public.code, "CLOUD_OPERATION_UNCERTAIN");
}

#[test]
fn artifact_not_ready_errors_explain_collection_command() {
    let pending = Error::from(crate::backends::slurm::service::Error::ArtifactsPending);
    assert_eq!(pending.status, 409);
    assert_eq!(pending.code, "ARTIFACTS_NOT_READY");
    assert_eq!(
        pending.detail,
        "the results have not been published. Once the job has ended, `ml-exp results RUN --collect` publishes them"
    );
}

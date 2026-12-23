//! The one error an HTTP handler returns: a status, a stable code and fixed text.
//! Every domain error converts here, so a handler's `?` picks the public answer.
//! No conversion echoes provider or request text. Mappings that depend on the
//! operation stay at their call site: `creation_failure` in `submission_http`, the
//! refresh remap `slurm_failure` in `runs`, and the exact Submission lookup in `api`.
use crate::{experiments, read_model};

#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("{code}")]
pub struct Error {
    pub status: u16,
    pub code: &'static str,
    pub detail: &'static str,
}
pub(crate) fn error(status: u16, code: &'static str, detail: &'static str) -> Error {
    Error {
        status,
        code,
        detail,
    }
}
impl From<crate::projects::Error> for Error {
    fn from(value: crate::projects::Error) -> Self {
        use crate::projects::Error as E;
        match value {
            E::Busy => error(
                503,
                "PROJECT_REGISTRY_BUSY",
                "project registry is busy; no operation was dispatched",
            ),
            E::EffectUncertain => error(
                500,
                "PROJECT_OPERATION_UNCERTAIN",
                "project state may have changed; query the lifecycle ledger before retry",
            ),
            E::Binding => error(
                409,
                "PROJECT_SOURCE_BINDING_MISMATCH",
                "registered Project identity differs from approved source configuration",
            ),
            E::Transition(ml_exp_core::projects::Error::UnknownProject) => {
                error(404, "UNKNOWN_PROJECT", "registered Project is unavailable")
            }
            _ => error(
                409,
                "PROJECT_LIFECYCLE_BLOCKED",
                "project lifecycle or its durable evidence cannot be validated",
            ),
        }
    }
}
impl From<experiments::DiscoveryError> for Error {
    fn from(value: experiments::DiscoveryError) -> Self {
        use experiments::DiscoveryError as E;
        match value {
            E::Depth => error(
                413,
                "EXPERIMENT_DISCOVERY_LIMIT",
                "canonical Run discovery exceeds its depth",
            ),
            E::UnknownProject => error(
                404,
                "EXPERIMENT_NOT_FOUND",
                "the Project is not configured for discovery",
            ),
            E::DuplicateRun | E::OverlappingRoots => error(
                409,
                "EXPERIMENT_DISCOVERY_AMBIGUOUS",
                "approved roots do not establish unique canonical Runs",
            ),
            _ => error(
                409,
                "EXPERIMENT_DISCOVERY_UNAVAILABLE",
                "canonical Run discovery encountered changed, unsafe or unavailable evidence",
            ),
        }
    }
}
impl From<experiments::Error> for Error {
    fn from(value: experiments::Error) -> Self {
        match value {
            experiments::Error::UnknownProject | experiments::Error::Missing => error(
                404,
                "EXPERIMENT_NOT_FOUND",
                "the configured experiment or manifest is unavailable",
            ),
            experiments::Error::Binding => error(
                422,
                "INVALID_EXPERIMENT_IDENTITY",
                "invalid configured experiment identity",
            ),
            _ => error(
                409,
                "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                "experiment evidence changed, was deleted or cannot be validated",
            ),
        }
    }
}
impl From<read_model::Error> for Error {
    fn from(value: read_model::Error) -> Self {
        match value {
            read_model::Error::Query(_) => {
                error(422, "INVALID_READ_QUERY", "invalid experiment read query")
            }
            read_model::Error::UnknownAttempt => {
                error(404, "ATTEMPT_NOT_FOUND", "the exact Attempt is unavailable")
            }
            read_model::Error::OutputLimit => error(
                413,
                "READ_RESPONSE_LIMIT",
                "experiment read exceeds the response limit",
            ),
            _ => error(
                409,
                "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                "experiment evidence cannot be projected safely",
            ),
        }
    }
}
impl From<crate::backends::slurm::service::Error> for Error {
    fn from(error: crate::backends::slurm::service::Error) -> Self {
        use crate::backends::slurm::service::Error as E;
        let (status, code, detail) = match error {
            E::Missing | E::Action(crate::operations::Error::NotFound) => (
                404,
                "SUBMISSION_NOT_FOUND",
                "the original preparation is unavailable; no new identity was created",
            ),
            E::DerivedRunNotEnded => (
                409,
                "DERIVED_RUN_NOT_ENDED",
                "derived metrics need an Attempt whose Run has ended and drained its metrics; nothing was stored",
            ),
            E::ObservationConflict => (
                409,
                "WORKER_OBSERVATION_CONFLICT",
                "remote worker state or accepted metric history changed; previous evidence is retained and no provider mutation was issued",
            ),
            E::ArtifactNeedsReconciliation => (409,"RECONCILE_REQUIRED","Slurm has not confirmed this submission. Use ml-exp reconcile PROJECT/RUN to inspect the original request. Do not resubmit."),
            E::ArtifactsPending => (409,"ARTIFACTS_NOT_READY","No archive has been published for this attempt. Check status or collect results after completion."),
            E::ArtifactTimeout => (503,"ARTIFACT_CONTROL_TIMEOUT","Timed out waiting for the archive helper. Retry the read."),
            E::ArtifactIncomplete => (503,"ARTIFACT_CONTROL_INCOMPLETE","The archive helper disconnected before sending a complete response. Retry the read."),
            E::ArtifactTransport => (503,"ARTIFACT_TRANSPORT_FAILED","Could not open the SSH archive stream. Retry the read."),
            E::ArtifactsUnavailable => (
                503,
                "ARTIFACTS_UNAVAILABLE",
                "backend archive cannot be collected, verified or streamed; original outputs and checkpoints are retained",
            ),
            E::ArtifactsReleased => (
                410,
                "ARTIFACTS_RELEASED",
                "the generated archive was released after a verified download; checkpoints and original outputs are retained",
            ),
            E::CheckpointUnavailable => (
                503,
                "CHECKPOINT_VERIFICATION_UNAVAILABLE",
                "backend checkpoint ready marker or generation could not be verified; no scheduler operation was requested",
            ),
            E::CheckpointMissing => (
                404,
                "CHECKPOINT_NOT_FOUND",
                "the exact registered checkpoint is unavailable",
            ),
            E::DatasetMissing => (
                404,
                "DATASET_NOT_FOUND",
                "dataset not found for this project and executor. Check --project and --executor",
            ),
            E::DatasetUnsupported => (
                422,
                "DATASET_UPLOAD_UNSUPPORTED",
                "this executor has no configured dataset helper. Check --executor or ask the operator to enable dataset uploads",
            ),
            E::DatasetUnavailable => (
                503,
                "DATASET_TRANSFER_UNCONFIRMED",
                "dataset transfer or verification is unconfirmed; resume the same asset identity; no scheduler operation was issued",
            ),
            E::CheckpointConflict => (
                409,
                "CHECKPOINT_EVIDENCE_UNAVAILABLE",
                "checkpoint identity or immutable registry evidence cannot be validated",
            ),
            E::ObservationUnavailable => (
                503,
                "WORKER_OBSERVATION_UNAVAILABLE",
                "worker evidence is unavailable; the last accepted sample is retained and no provider mutation was issued",
            ),
            E::Busy => (
                503,
                "SUBMISSION_BUSY",
                "preparation is busy; query the same Run before retrying",
            ),
            E::Disabled => (
                403,
                "SUBMISSION_DISABLED",
                "scheduler execution is disabled by the operator",
            ),
            E::RunCreationDisabled => (
                403,
                "RUN_CREATION_DISABLED",
                "native Run creation is not enabled for this Project",
            ),
            E::Admission(cause) if cause.0 == ml_exp_core::datasets::ManifestsTooLarge::CAUSE => (
                422,
                "DATASET_MANIFESTS_TOO_LARGE",
                "the Run's dataset manifests exceed their 256 KiB budget; use fewer inputs or package many small files into fewer",
            ),
            E::Admission(cause)
                if cause.0 == ml_exp_core::first_submission::native::creation::CODE_DELIVERY_UNSUPPORTED =>
            {
                (422, "CODE_DELIVERY_UNSUPPORTED", cause.0)
            }
            E::Admission(cause) => (422, "SUBMISSION_ADMISSION_REJECTED", cause.0),
            E::DeliveryGateway(reason @ ml_exp_core::slurm::delivery::DeliveryFailure::CheckpointRestore) =>
                (409, reason.code(), reason.detail()),
            E::DeliveryGateway(reason) => (503, reason.code(), reason.detail()),
            E::DeliveryUnavailable => (
                503,
                "SLURM_DELIVERY_UNCONFIRMED",
                "the worker or code this Run froze is not confirmed on the cluster's shared storage; execute again; no scheduler operation was issued",
            ),
            E::DeliveryRefused => (
                409,
                "SLURM_DELIVERY_REFUSED",
                "a worker or code copy on the cluster's shared storage differs from its frozen identity and is never overwritten; see the server log for the file, and have an operator move it aside; no scheduler operation was issued",
            ),
            E::WorkerUnavailable => (
                409,
                "WORKER_BINARY_UNAVAILABLE",
                "this server does not hold the worker this Run froze, or its copy differs; check builds.worker_store",
            ),
            E::Authority | E::Conflict | E::Configuration => (
                409,
                "SUBMISSION_EVIDENCE_UNAVAILABLE",
                "frozen submission authority changed or cannot be validated; no replay is permitted",
            ),
            E::Action(crate::operations::Error::Decision(_))
            | E::Runner(crate::backends::slurm::action::Error::Action(
                crate::operations::Error::Decision(_),
            )) => (
                409,
                "SUBMISSION_STATE_CONFLICT",
                "the requested transition or confirmation does not match the original Action",
            ),
            _ => (
                500,
                "SUBMISSION_OPERATION_UNCERTAIN",
                "submission state may have changed; query the same Run or Submission and reconcile before deciding any further action",
            ),
        };
        Error {
            status,
            code,
            detail,
        }
    }
}
impl From<crate::backends::cloud::Error> for Error {
    fn from(error: crate::backends::cloud::Error) -> Self {
        let (status, code, detail) = if error.uncertain {
            (
                500,
                "CLOUD_OPERATION_UNCERTAIN",
                "cloud operation may have started; query and reconcile the original identity; do not replay",
            )
        } else {
            match (error.code.as_str(), error.http_status) {
                ("DATASET_NOT_FOUND", _) => (
                    404,
                    "DATASET_NOT_FOUND",
                    "dataset not found for this project and executor. Check --project and --executor",
                ),
                ("OSS_DATASET_SCOPE_DENIED", _) => (
                    422,
                    "OSS_DATASET_SCOPE_DENIED",
                    "dataset object is outside the configured personal or public dataset prefixes",
                ),
                ("OSS_DATASET_READ_FAILED", _) => (
                    503,
                    "OSS_DATASET_READ_FAILED",
                    "the configured OSS dataset object could not be read; no dataset was published",
                ),
                ("OSS_DATASET_VERIFICATION_FAILED", _) => (
                    422,
                    "OSS_DATASET_VERIFICATION_FAILED",
                    "OSS dataset tar, archive SHA256, byte count or member inventory is invalid",
                ),
                ("DATASET_PART_NOT_STORED", _) => (
                    409,
                    "DATASET_PART_NOT_STORED",
                    "the object store has no such part yet; repeat the same upload",
                ),
                ("DATASET_PART_REJECTED", _) => (
                    409,
                    "DATASET_PART_REJECTED",
                    "a stored part differs from what was claimed, so the archive was not accepted and that part was removed; repeat the same upload to send it again",
                ),
                ("DATASET_ARCHIVE_REFUSED", _) => (
                    409,
                    "DATASET_ARCHIVE_REFUSED",
                    "every part matches its record but the archive does not match this asset, so it was not accepted; the uploaded parts are wrong as a whole, and changing any file makes a new asset",
                ),
                ("INPUT_NOT_READY", _) => (
                    409,
                    "INPUT_NOT_READY",
                    "the original input asset has not reached verified READY; inspect its delivery record",
                ),
                ("EXEC_CONFIG_TOO_LARGE", _) => (
                    422,
                    "EXEC_CONFIG_TOO_LARGE",
                    "PAI exec exceeds the 32 KiB UserCommand budget including the launcher, shell quoting and code delivery metadata after optional script compression. Reduce the inline script, command or environment, or move script content into --with-code",
                ),
                ("LAUNCH_METADATA_TOO_LARGE", _) => (
                    422,
                    "LAUNCH_METADATA_TOO_LARGE",
                    "the worker launch package exceeds its 8 MiB download budget; reduce its input or restore metadata",
                ),
                ("DATASET_MANIFESTS_TOO_LARGE", _) => (
                    422,
                    "DATASET_MANIFESTS_TOO_LARGE",
                    "the Run's dataset manifests exceed their 256 KiB budget; use fewer inputs or package many small files into fewer",
                ),
                ("CODE_SOURCE_TOO_LARGE", _) => (
                    422,
                    "CODE_SOURCE_TOO_LARGE",
                    "the code exceeds 64 MiB, 20000 entries or the length of its listing; move large files to data with `ml-exp data upload`",
                ),
                ("CHECKPOINT_MANAGEMENT_REQUIRED", _) => (
                    422,
                    "CHECKPOINT_MANAGEMENT_REQUIRED",
                    "cloud training Runs require checkpoint lifecycle management: set `--checkpoint-glob <pattern>` (in CLI or `ml-exp.toml`, e.g. `work/train/checkpoints/step_*.pt`) so checkpoints archive to OSS and CPFS `state/` can auto-purge, or pass `--no-checkpoints` for eval/diagnostic jobs that produce no checkpoints",
                ),
                ("KEEP_STATE_QUOTA_EXCEEDED", _) => (
                    422,
                    "KEEP_STATE_QUOTA_EXCEEDED",
                    "this Project has reached its limit of unpurged `--keep-state` Attempts on shared storage; inspect with `ml-exp storage --live` and purge old Runs before pinning new ones",
                ),
                ("CODE_DELIVERY_WORKER_OUTDATED", _) => (
                    422,
                    "CODE_DELIVERY_WORKER_OUTDATED",
                    "this Runtime's worker is not the current one, and may not know how to fetch delivered code; build the Runtime again",
                ),
                ("WORKER_BINARY_UNAVAILABLE", _) => (
                    409,
                    "WORKER_BINARY_UNAVAILABLE",
                    "this server does not hold the worker this Attempt froze, or its copy differs; check builds.worker_store",
                ),
                ("CODE_DELIVERY_UNSUPPORTED", _) => (
                    422,
                    "CODE_DELIVERY_UNSUPPORTED",
                    ml_exp_core::first_submission::native::creation::CODE_DELIVERY_UNSUPPORTED,
                ),
                ("DEBUG_MACHINE_LIMIT", _) => (
                    409,
                    "DEBUG_MACHINE_LIMIT",
                    "the configured active debug machine limit has been reached",
                ),
                ("ARTIFACTS_ADMINISTRATIVELY_REMOVED", _) => (
                    410,
                    "ARTIFACTS_ADMINISTRATIVELY_REMOVED",
                    "result objects were administratively removed; collection cannot recreate them",
                ),
                ("ARTIFACT_NOT_PUBLISHED", _) => (
                    409,
                    "ARTIFACT_NOT_PUBLISHED",
                    "the submission exists but its result archive has not been published",
                ),
                ("SYNC_RETRY_NOT_ELIGIBLE", _) => (
                    409,
                    "SYNC_RETRY_NOT_ELIGIBLE",
                    "CPU recovery requires the exact failed synchronization job and terminal training evidence",
                ),
                ("RETRY_SOURCE_NOT_THIS_ATTEMPT", _) => (
                    409,
                    "RETRY_SOURCE_NOT_THIS_ATTEMPT",
                    "a retry continues the Attempt it retries, from a checkpoint that Attempt registered; this checkpoint or Attempt is another one",
                ),
                ("STATE_SOURCE_NOT_MOUNTABLE", _) => (
                    422,
                    "STATE_SOURCE_NOT_MOUNTABLE",
                    "--mount-run and --fork-state require an existing attempt on the same storage. Check the source or use --resume-from RUN:CHECKPOINT with a verified OSS archive",
                ),
                ("STATE_SOURCE_PURGED", _) => (
                    422,
                    "STATE_SOURCE_PURGED",
                    "the source state is purged or being purged. Use --resume-from RUN:CHECKPOINT with a verified OSS archive",
                ),
                ("CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED", _) => (
                    409,
                    "CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED",
                    "cross-executor --resume-from requires an OSS-archived checkpoint and OSS artifacts enabled on the server; this checkpoint does not have a verified OSS archive receipt yet",
                ),
                ("RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE", _) => (
                    409,
                    "RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE",
                    "resuming from an OSS-archived or cross-executor checkpoint requires the target Run to support OSS checkpoint restore (enable OSS artifacts and use an archive-capable worker or agent)",
                ),
                ("CLOUD_CHECKPOINT_SCOPE_MISMATCH", _) => (
                    409,
                    "CLOUD_CHECKPOINT_SCOPE_MISMATCH",
                    "checkpoint storage scope does not match the target executor; cross-executor --resume-from requires a verified OSS archive receipt",
                ),
                ("CLOUD_CHECKPOINT_RESTORE_INVALID", _) => (
                    409,
                    "CLOUD_CHECKPOINT_RESTORE_INVALID",
                    "checkpoint restore evidence is missing or inconsistent with the requested --resume-from reference",
                ),
                ("CLOUD_DATASET_SCOPE_MISMATCH", _) => (
                    409,
                    "CLOUD_DATASET_SCOPE_MISMATCH",
                    "one or more requested datasets do not belong to the target executor's storage scope",
                ),
                ("CLOUD_STORAGE_LOW", _) => (
                    409,
                    "CLOUD_STORAGE_LOW",
                    "target executor shared storage has critically low free space (< 20 GiB); inspect with `ml-exp storage --live` or purge old Runs before submitting",
                ),
                ("CHECKPOINT_ARCHIVE_UNAVAILABLE", _) => (
                    409,
                    "CHECKPOINT_ARCHIVE_UNAVAILABLE",
                    "checkpoint OSS archive is unavailable for this Attempt or server (check OSS artifacts configuration and archive receipt)",
                ),
                ("CHECKPOINT_ARCHIVE_MISMATCH", _) => (
                    409,
                    "CHECKPOINT_ARCHIVE_MISMATCH",
                    "checkpoint OSS archive parts or checksums do not match the registered checkpoint manifest",
                ),
                ("DIAGNOSTIC_PARENT_NOT_TERMINAL", _) => (
                    409,
                    "DIAGNOSTIC_PARENT_NOT_TERMINAL",
                    "the original CPU job has not been confirmed terminal; no diagnostic was submitted",
                ),
                ("READONLY_DIAGNOSTIC_UNSUPPORTED", _) => (
                    422,
                    "READONLY_DIAGNOSTIC_UNSUPPORTED",
                    "read-only CPU diagnostics currently require PAI with personal CPFS",
                ),
                ("READONLY_DIAGNOSTIC_STORAGE_REQUIRED", _) => (
                    422,
                    "READONLY_DIAGNOSTIC_STORAGE_REQUIRED",
                    "configure personal CPFS before creating this read-only diagnostic",
                ),
                ("DATA_COPY_IDENTITY_CONFLICT", _) => (
                    409,
                    "DATA_COPY_IDENTITY_CONFLICT",
                    "observe the original dataset copy request and Runtime; another copy was not created",
                ),
                ("DATA_COPY_REQUEST_SUPERSEDED", _) => (
                    409,
                    "DATA_COPY_REQUEST_SUPERSEDED",
                    "a newer request replaced this dataset copy request; another copy was not created",
                ),
                ("DATA_COPY_RUNTIME_REQUIRED", _) => (
                    422,
                    "DATA_COPY_RUNTIME_REQUIRED",
                    "PAI data publication requires an existing READY Runtime",
                ),
                ("DERIVED_RUN_NOT_ENDED", _) => (
                    409,
                    "DERIVED_RUN_NOT_ENDED",
                    "derived metrics need an Attempt whose Run has ended and drained its metrics; nothing was stored",
                ),
                ("DERIVED_METRIC_NAME_CONFLICT", _) => (
                    409,
                    "DERIVED_METRIC_NAME_CONFLICT",
                    "a derived metric reuses a training-time metric name of this Attempt; rename it, nothing was stored",
                ),
                ("DERIVED_BATCH_TOO_LARGE", _) => (
                    413,
                    "DERIVED_BATCH_TOO_LARGE",
                    "a derived batch holds at most 5000 records and 2 MiB; split the file",
                ),
                ("DERIVED_METRICS_INVALID", _) => (
                    422,
                    "DERIVED_METRICS_INVALID",
                    "every nonblank line must be one JSON metric record with name, value and unit; nothing was stored",
                ),
                ("WANDB_REBUILD_PUBLICATION_NOT_FINISHED", _) => (
                    409,
                    "WANDB_REBUILD_PUBLICATION_NOT_FINISHED",
                    "a W&B rebuild needs an Attempt whose W&B Run holds every record and is finished; nothing was changed",
                ),
                ("WANDB_REBUILD_RUN_NOT_ENDED", _) => (
                    409,
                    "WANDB_REBUILD_RUN_NOT_ENDED",
                    "a W&B rebuild needs an Attempt whose Run has ended; nothing was changed",
                ),
                ("WANDB_REBUILD_LIST_TOO_LARGE", _) => (
                    413,
                    "WANDB_REBUILD_LIST_TOO_LARGE",
                    "an exclusion list holds at most 5000 names and 256 KiB",
                ),
                ("WANDB_REBUILD_NAMES_INVALID", _) => (
                    422,
                    "WANDB_REBUILD_NAMES_INVALID",
                    "an exclusion list is UTF-8 text with one full metric name per line and at least one name; nothing was changed",
                ),
                ("PREPARATION_ID_REQUIRED", _) => (
                    409,
                    "PREPARATION_ID_REQUIRED",
                    "multiple preparations refer to this Run; query the exact saved preparation identity",
                ),
                ("SHARED_DATASET_NOT_FOUND", _) => (
                    409,
                    "SHARED_DATASET_NOT_FOUND",
                    "one or more requested --shared-data names are not registered on the target executor; inspect `ml-exp data ls --shared`",
                ),
                ("RUN_ALREADY_EXISTS", _) => (
                    409,
                    "RUN_ALREADY_EXISTS",
                    "a Run with this name already exists in the Project with a different frozen configuration (code, resources, walltime, or flags changed); choose a new Run name (e.g. `<run>-v2`) or use `ml-exp resume <run> --update-code`",
                ),
                (_, Some(422)) => (
                    422,
                    "INVALID_CLOUD_REQUEST",
                    "cloud request violates the configured resource or protocol limits",
                ),
                ("BACKEND_RETIRED", _) => (
                    410,
                    "BACKEND_RETIRED",
                    "this Run was made on SenseCore, whose support was removed; its registry record stays readable, but the service no longer acts on it",
                ),
                (_, Some(410)) => (
                    410,
                    "CLOUD_OBJECT_GONE",
                    "the original cloud object has been released or retired",
                ),
                (_, Some(401)) => (
                    401,
                    "WORKER_AUTH_REQUIRED",
                    "Attempt worker authentication required",
                ),
                (_, Some(403)) => (
                    403,
                    "CLOUD_OPERATION_DISABLED",
                    "the operator has disabled this operation",
                ),
                (_, Some(404)) => (
                    404,
                    "CLOUD_SUBMISSION_NOT_FOUND",
                    "the original cloud submission is unavailable",
                ),
                // The effects journal lock: kept as CLOUD_RUN_BUSY for clients,
                // told apart from the cloud run lock by this detail.
                // A failed Slurm SIF conversion is not a busy lock; the build
                // record keeps the gateway process diagnostic.
                ("OCI_TO_SIF_UNCONFIRMED", _) => (
                    503,
                    "OCI_TO_SIF_UNCONFIRMED",
                    "the Slurm image conversion on the gateway did not finish; see `ml-exp env show` for the gateway output, then run `ml-exp env materialize` for this Runtime",
                ),
                ("CLOUD_EFFECT_BUSY", _) => (
                    503,
                    "CLOUD_RUN_BUSY",
                    "the cloud effects journal is busy with a provider call; repeat the same query",
                ),
                (_, Some(503)) => (
                    503,
                    "CLOUD_RUN_BUSY",
                    "the original cloud operation is busy",
                ),
                _ => (
                    409,
                    "CLOUD_EVIDENCE_UNAVAILABLE",
                    "cloud configuration, frozen authority or provider evidence cannot be validated",
                ),
            }
        };
        Error {
            status,
            code,
            detail,
        }
    }
}

#[cfg(test)]
mod tests {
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
}

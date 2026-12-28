//! Public answers for cloud errors.
use super::*;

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
                ("OSS_LISTING_UNSUPPORTED", _) => (
                    501,
                    "OSS_LISTING_UNSUPPORTED",
                    "this server has no Alibaba Cloud OSS bucket configured, so there is nothing to list",
                ),
                ("OSS_LISTING_PAGE_INVALID", _) => (
                    422,
                    "OSS_LISTING_PAGE_INVALID",
                    "the page token is not one that this listing gave; start again without it",
                ),
                ("OSS_LISTING_DENIED", _) => (
                    403,
                    "OSS_LISTING_DENIED",
                    "the server's OSS key may not list this directory; ask the operator to allow it",
                ),
                ("OSS_DIRECTORY_NOT_FOUND", _) => (
                    404,
                    "OSS_DIRECTORY_NOT_FOUND",
                    "nothing exists below this OSS address; a file is shown in the listing of its directory",
                ),
                ("SHARED_DATASET_NAMES_COLLIDE", _) => (
                    422,
                    "SHARED_DATASET_NAMES_COLLIDE",
                    "two --shared-data names give the same ML_EXP_SHARED_ variable, because only letters and digits count in it; use one of them",
                ),
                ("DEVICE_ENVIRONMENT_RESERVED", _) => (
                    422,
                    "DEVICE_ENVIRONMENT_RESERVED",
                    "CUDA_VISIBLE_DEVICES, NVIDIA_VISIBLE_DEVICES and NVIDIA_DRIVER_CAPABILITIES are set by the machine that runs the job; remove that --env entry and submit again",
                ),
                ("OSS_LISTING_UNAVAILABLE", _) => (
                    503,
                    "OSS_LISTING_UNAVAILABLE",
                    "the OSS bucket did not answer a directory listing; nothing was changed, try again",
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
                ("OSS_IMPORT_TOO_LARGE", _) => (
                    422,
                    "OSS_IMPORT_TOO_LARGE",
                    "an OSS import takes an archive of at most 337 GiB, which is what one job can copy and check in 24 hours; split the archive, nothing was started",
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
                ("EXEC_CANCEL_UNSUPPORTED", _) => (
                    422,
                    "EXEC_CANCEL_UNSUPPORTED",
                    "only an exec job on PAI can be stopped; one on an agent ends at its time limit",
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
                ("NO_CHECKPOINT_TO_CONTINUE", _) => (
                    422,
                    "NO_CHECKPOINT_TO_CONTINUE",
                    "no Attempt of this Run registered a checkpoint, and another executor cannot read its state/. Continue on the same executor, or start again with `ml-exp submit`",
                ),
                ("OVERRIDE_NOT_READ", _) => (
                    422,
                    "OVERRIDE_NOT_READ",
                    crate::runs::continuation::INLINE_SCRIPT,
                ),
                ("ATTEMPT_NOT_TERMINAL", _) => (409, "ATTEMPT_NOT_TERMINAL", ATTEMPT_NOT_TERMINAL),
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
                ("DATA_COPY_FAILED", _) => (
                    409,
                    "DATA_COPY_FAILED",
                    "every copy of a dataset that this preparation started has failed; find the cause with `ml-exp data diagnose`, then submit again under a new Run name, which starts a new copy",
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
                    "a --shared-data name is neither registered on the executor nor a public OSS directory that it can mount; see `ml-exp data ls --shared` and `ml-exp data ls --oss`",
                ),
                ("RUN_ALREADY_EXISTS", _) => (
                    409,
                    "RUN_ALREADY_EXISTS",
                    "a Run with this name already exists in the Project and has succeeded or has a different frozen configuration (code, resources, walltime, or flags changed); choose a new Run name (e.g. `<run>-v2`) or use `ml-exp resume <run> --update-code`",
                ),
                ("EXEC_IMAGE_REQUIRED", _) => (
                    422,
                    "EXEC_IMAGE_REQUIRED",
                    "no earlier Run on this executor names an image to start from; pass --image NAME@sha256:DIGEST, or --mount-run RUN to use the image of that Run",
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
                ("OBJECT_STORE_UNAVAILABLE", _) => (
                    503,
                    "OBJECT_STORE_UNAVAILABLE",
                    "the object store did not answer; repeat the same request",
                ),
                ("CLOUD_EFFECT_BUSY", _) => (
                    503,
                    "CLOUD_RUN_BUSY",
                    "the cloud effects journal is busy with a provider call; repeat the same query",
                ),
                ("CLOUD_JOB_UNREAD", _) => (
                    503,
                    "CLOUD_RUN_BUSY",
                    "the provider did not answer for the original job; nothing was created, repeat the same request",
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

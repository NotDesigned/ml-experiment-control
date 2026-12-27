//! The one error an HTTP handler returns: a status, a stable code and fixed text.
//! Every domain error converts here, so a handler's `?` picks the public answer.
//! No conversion echoes provider or request text. Mappings that depend on the
//! operation stay at their call site: `creation_failure` in `submission_http`, the
//! refresh remap `slurm_failure` in `runs`, and the exact Submission lookup in `api`.
use crate::{experiments, read_model};

mod cloud;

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
pub(crate) const NOT_SENT: &str = "this job was never sent to its scheduler, so there is nothing to stop; the server does not send it by itself any more";
const ATTEMPT_NOT_TERMINAL: &str = "the job of this Run has not ended, and nothing else stands in the way; stop it with `ml-exp cancel`, or let `ml-exp resume` do that";
impl From<crate::backends::slurm::service::Error> for Error {
    fn from(error: crate::backends::slurm::service::Error) -> Self {
        use crate::backends::slurm::service::Error as E;
        let (status, code, detail) = match error {
            E::Missing | E::Action(crate::operations::Error::NotFound) => (
                404,
                "SUBMISSION_NOT_FOUND",
                "the original preparation is unavailable; no new identity was created",
            ),
            E::NotTerminal => (409, "ATTEMPT_NOT_TERMINAL", ATTEMPT_NOT_TERMINAL),
            E::NotSent => (409, "SUBMISSION_NOT_SENT", NOT_SENT),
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
            E::ArtifactsPending => (409,"ARTIFACTS_NOT_READY","the results have not been published. Once the job has ended, `ml-exp results RUN --collect` publishes them"),
            E::ArtifactTimeout => (503,"ARTIFACT_CONTROL_TIMEOUT","Timed out waiting for the archive helper. Retry the read."),
            E::ArtifactIncomplete => (503,"ARTIFACT_CONTROL_INCOMPLETE","The archive helper disconnected before sending a complete response. Retry the read."),
            E::ArtifactTransport => (503,"ARTIFACT_TRANSPORT_FAILED","Could not open the SSH archive stream. Retry the read."),
            E::CollectionTimeout => (
                503,
                "ARTIFACT_COLLECTION_TIMEOUT",
                "The archive helper deadline elapsed. Check publication for the same submission before retrying collection.",
            ),
            E::CollectionSsh => (
                503,
                "ARTIFACT_COLLECTION_SSH_FAILED",
                "The SSH command for archive collection failed. Check publication for the same submission before retrying collection.",
            ),
            E::CollectionIncomplete => (
                503,
                "ARTIFACT_COLLECTION_INCOMPLETE",
                "The archive helper exchange was incomplete. Check publication for the same submission before retrying collection.",
            ),
            E::CollectionUnavailable => (
                503,
                "ARTIFACT_COLLECTION_UNAVAILABLE",
                "The helper could not verify or store the archive. Check the worker exit receipt and backend storage before retrying collection.",
            ),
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
            E::CapacityFull => (
                503,
                "EXECUTOR_CAPACITY_FULL",
                "the host has fewer free devices than the Run asks for; nothing was submitted; execute again when devices are free",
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

#[cfg(test)]
mod tests;

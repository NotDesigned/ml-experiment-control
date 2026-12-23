//! Native helper metadata and decisions. This module never opens a path,
//! invokes a tool, reads a clock, or proves that a scheduler owns a job.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{JobId, component, scheduler_job_name};
use crate::{
    canonical,
    identity::{submission_marker, validate_attempt, validate_id},
};

mod reply;
mod request;
#[cfg(test)]
use reply::encode;
pub use reply::{
    LedgerPhase, LedgerRecord, SubmitDecision, decode_reply, decode_request, encode_reply,
    encode_request, ledger_outcome, submission_gate,
};
pub use request::{Rejection, Reply, ReplyOutcome, RequestIdentity, UnknownReason};

pub const PROTOCOL_VERSION: u16 = 1;
pub const MAX_METADATA_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_FRAME_BYTES: usize = MAX_METADATA_BYTES + 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid Slurm helper protocol identity")]
    Identity,
    #[error("unsupported Slurm helper protocol version")]
    Version,
    #[error("invalid Slurm helper metadata frame")]
    Frame,
    #[error("invalid or unsupported Slurm helper metadata")]
    Metadata,
    #[error("Slurm helper metadata exceeds its bounded control-message limit")]
    TooLarge,
    #[error("Slurm helper frozen content differs")]
    Content,
}
pub type Result<T> = std::result::Result<T, Error>;

pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}
pub fn valid_digest(value: &str) -> bool {
    value
        .strip_prefix("sha256:")
        .is_some_and(canonical::valid_hex_sha256)
}
fn digest<T: Serialize>(value: &T) -> Result<String> {
    let value = serde_json::to_value(value).map_err(|_| Error::Metadata)?;
    canonical::protocol_identity(&value).map_err(|_| Error::Metadata)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub backend_id: String,
    pub profile_sha256: String,
    pub storage_scope: String,
}
impl Target {
    pub fn validate(&self) -> Result<()> {
        if !component(&self.backend_id)
            || !valid_digest(&self.profile_sha256)
            || !valid_digest(&self.storage_scope)
        {
            return Err(Error::Identity);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scope {
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
}
impl Scope {
    pub fn validate(&self) -> Result<()> {
        validate_id(&self.project).map_err(|_| Error::Identity)?;
        validate_id(&self.run_id).map_err(|_| Error::Identity)?;
        validate_attempt(&self.attempt_id).map_err(|_| Error::Identity)?;
        Ok(())
    }
    pub fn digest(&self) -> Result<String> {
        self.validate()?;
        digest(self)
    }
}

// Deliberately no Debug: a token identifies an approved scheduler effect.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenIntent {
    pub target: Target,
    pub scope: Scope,
    pub staging: super::staging::Requirement,
    pub submission_token: String,
    pub scheduler_name: String,
    pub manifest_sha256: String,
    pub script_sha256: String,
}
impl FrozenIntent {
    pub fn validate(&self) -> Result<()> {
        self.target.validate()?;
        self.scope.validate()?;
        self.staging.validate()?;
        submission_marker(&self.submission_token).map_err(|_| Error::Identity)?;
        if scheduler_job_name(&self.scope.run_id, &self.scope.attempt_id)
            .map_err(|_| Error::Identity)?
            != self.scheduler_name
            || !valid_digest(&self.manifest_sha256)
            || !valid_digest(&self.script_sha256)
        {
            return Err(Error::Identity);
        }
        Ok(())
    }
    pub fn digest(&self) -> Result<String> {
        self.validate()?;
        digest(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationTag {
    PrepareSubmission,
    Submit,
    InspectSubmission,
    ObserveJob,
    ObserveWorker,
    ReadMetricHistory,
    ObserveCheckpoint,
    Artifacts,
    CancelJob,
}

// Never debug-format a manifest, script or request frame.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    PrepareSubmission {
        manifest: String,
        script: String,
    },
    Submit,
    InspectSubmission,
    ObserveJob {
        job_id: String,
    },
    ObserveWorker {
        job_id: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        include_inodes: bool,
    },
    ReadMetricHistory {
        job_id: String,
        cursor: Option<crate::managed::history::Cursor>,
    },
    ObserveCheckpoint {
        job_id: String,
    },
    Artifacts {
        job_id: String,
        command: crate::artifacts::publication::Command,
    },
    CancelJob {
        job_id: String,
    },
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    version: u16,
    intent: FrozenIntent,
    operation: Operation,
}

#[cfg(test)]
mod tests;

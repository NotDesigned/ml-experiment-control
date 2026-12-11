//! Pure supervised-process evidence and bounded remote observation contracts.
use crate::launch;
use serde::{Deserialize, Serialize};
pub const CONTRACT: &str = "rust-managed-launch.v1";
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Phase {
    Prepared,
    Started,
    Finished,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
    pub stage: String,
    pub code: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessEvidence {
    pub exit_code: Option<i32>,
    pub termination_signal: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub error: Option<Diagnostic>,
    /// Hashes of the logs as retained: their start, a seam line if anything was
    /// dropped, and their end.
    pub stdout_sha256: Option<String>,
    pub stderr_sha256: Option<String>,
    /// Output a log no longer holds. A marker, not a failure.
    pub stdout_dropped_bytes: u64,
    pub stderr_dropped_bytes: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Training {
    Completed,
    Failed,
    TimedOut,
    Cancelled,
    Unknown,
}
pub fn training(process: &ProcessEvidence) -> Training {
    if process.timed_out {
        Training::TimedOut
    } else if process.cancelled {
        Training::Cancelled
    } else if process.exit_code == Some(0) && process.error.is_none() {
        Training::Completed
    } else if process.exit_code.is_some()
        || process.termination_signal.is_some()
        || process.error.is_some()
    {
        Training::Failed
    } else {
        Training::Unknown
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub contract: String,
    pub identity: launch::Identity,
    pub manifest_sha256: String,
    pub process: ProcessEvidence,
    pub training: Training,
    pub download_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_environment_sha256: Option<String>,
}
impl Receipt {
    /// Success covers the supervised local process and verified captured logs,
    /// whether or not those logs dropped output. It makes no assertion that
    /// outputs were archived, uploaded or published.
    pub fn succeeded(&self) -> bool {
        self.training == Training::Completed
            && self.process.error.is_none()
            && self.process.stdout_sha256.is_some()
            && self.process.stderr_sha256.is_some()
    }
}
#[derive(Clone, Debug, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub contract: String,
    pub identity: launch::Identity,
    pub manifest_sha256: String,
    pub phase: Phase,
    /// Even PREPARED is not a statement authorizing automatic replay.
    pub safe_to_retry: bool,
    pub receipt: Option<Receipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_environment_sha256: Option<String>,
    /// Best-effort byte size of `$STATE_DIR` observed by the worker on backend storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_bytes: Option<u64>,
    /// Best-effort entry count inside `$STATE_DIR` observed by the worker on backend storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_files: Option<u64>,
    /// Best-effort free bytes on the filesystem backing `$STATE_DIR` (e.g. CPFS `/mnt/workspace`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fs_avail_bytes: Option<u64>,
    /// Best-effort total bytes on the filesystem backing `$STATE_DIR`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fs_total_bytes: Option<u64>,
}
impl Observation {
    /// What a launch command exits with, on every backend. No receipt, no success.
    pub fn succeeded(&self) -> bool {
        self.receipt.as_ref().is_some_and(Receipt::succeeded)
    }
    /// Immutable terminal worker identity & receipt equality (ignores live storage
    /// telemetry like `state_bytes`, `state_files`, `fs_avail_bytes`, `fs_total_bytes`
    /// which naturally fluctuate across repeated reads of a finished job).
    pub fn same_terminal_evidence(&self, other: &Self) -> bool {
        self.contract == other.contract
            && self.identity == other.identity
            && self.manifest_sha256 == other.manifest_sha256
            && self.phase == other.phase
            && self.safe_to_retry == other.safe_to_retry
            && self.receipt == other.receipt
            && self.runtime_environment_sha256 == other.runtime_environment_sha256
    }
}

impl PartialEq for Observation {
    /// Compare attempt-owned worker evidence (excludes host-wide `statvfs` free-space
    /// telemetry `fs_avail_bytes`/`fs_total_bytes`, which fluctuates concurrently with
    /// unrelated jobs sharing the same filesystem).
    fn eq(&self, other: &Self) -> bool {
        self.same_terminal_evidence(other)
            && self.state_bytes == other.state_bytes
            && self.state_files == other.state_files
    }
}

//! Sealed local managed execution for already-staged code and inputs.
//!
//! Trusted private configuration fixes the launch digest, identity and paths.
//! There is no manifest fetch, remote command RPC, provider call or upload in
//! this slice. Unsupported managed I/O is refused before the durable start.
pub use ml_exp_core::managed::Config;
use ml_exp_core::{launch, managed::absolute};
use ml_exp_io::directory::{Directory, FileLock, LockOptions};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs::File,
    io::{Read, Seek, SeekFrom},
    os::unix::fs::MetadataExt,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const LOCK: &str = ".managed-launch.lock";
const MANIFEST: &str = "launch-manifest.json";
pub(crate) const RECEIPT: &str = "managed-receipt.json";

/// Turns an underlying error into `Error::Storage`, naming this place and the cause.
macro_rules! storage_failure {
    () => {
        |cause| $crate::managed::Error::storage(concat!(file!(), ":", line!()), &cause)
    };
}
pub(crate) use storage_failure;
/// `Error::Storage` for a check that failed without an underlying error.
macro_rules! storage_refused {
    ($why:literal) => {
        $crate::managed::Error::Storage {
            at: concat!(file!(), ":", line!()),
            cause: $why.to_owned(),
        }
    };
}
pub(crate) use storage_refused;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid private managed launch configuration")]
    Configuration,
    #[error("sealed launch identity, checksum or encoding is invalid")]
    Manifest,
    #[error(
        "cloud package download failed at {operation} (http_status={http_status:?}); training was not started"
    )]
    PackageDownload {
        operation: &'static str,
        http_status: Option<u16>,
    },
    #[error("worker bootstrap failed: {0}; training was not started")]
    Bootstrap(String),
    #[error(
        "managed input, checkpoint, record or publication I/O has not been ported; no process started"
    )]
    Unsupported,
    #[error("managed launch storage failed at {at}: {cause}")]
    Storage { at: &'static str, cause: String },
    #[error("managed launch identity differs from its frozen configuration")]
    Binding,
    #[error("managed launch is already being observed or executed")]
    Busy,
    #[error("managed launch may already have started; inspect without replay")]
    Uncertain,
    #[error("managed launch was cancelled before execution")]
    Cancelled,
    #[error(
        "startup storage failed at {stage} (errno={errno:?}{detail}); inspect retained state before retry"
    )]
    Startup {
        stage: &'static str,
        errno: Option<i32>,
        detail: String,
    },
    #[error("checkpoint restore failed: {code}; training was not started")]
    CheckpointRestore { code: &'static str },
    #[error(
        "data preparation failed: {code} (exit_code={exit_code:?}, errno={errno:?}); training was not started"
    )]
    DataPreparation {
        code: &'static str,
        exit_code: Option<i32>,
        errno: Option<i32>,
    },
}
impl Error {
    /// The cause is bounded and redacted: it reaches the job's logs and then the client.
    pub fn storage(at: &'static str, cause: &impl std::fmt::Debug) -> Self {
        let cause = experiment_redact::redact_line(&format!("{cause:?}"));
        Self::Storage {
            at,
            cause: cause.chars().take(300).collect(),
        }
    }
}
pub type Result<T> = std::result::Result<T, Error>;

impl From<ml_exp_core::managed::Error> for Error {
    fn from(_: ml_exp_core::managed::Error) -> Self {
        Self::Configuration
    }
}
/// What the command's surroundings say while it runs.
#[derive(Clone, Debug, Default)]
pub struct Supervision {
    /// Set when the command should save and stop, because its machine is about to go.
    pub drain: Option<Arc<AtomicBool>>,
    /// When the scheduler began to count the time limit. The command starts later, after
    /// its code, data and checkpoints have arrived.
    pub job_started: Option<SystemTime>,
}
impl Supervision {
    /// For a job that its scheduler stops at the time limit. Slurm says when the job
    /// started. Elsewhere this process is the first one of the job's container.
    pub fn scheduled() -> Self {
        let slurm = std::env::var("SLURM_JOB_START_TIME")
            .ok()
            .and_then(|seconds| seconds.parse::<u64>().ok())
            .and_then(|seconds| UNIX_EPOCH.checked_add(Duration::from_secs(seconds)));
        Self {
            drain: None,
            job_started: slurm
                .or_else(|| SystemTime::now().checked_sub(ml_exp_io::process::age()?)),
        }
    }
}
/// The shell reads private bytes; identity and configuration decisions are pure.
pub fn load_config(path: &Path, expected_sha256: Option<&str>) -> Result<Config> {
    let bytes = private_file(path, 1024 * 1024).map_err(|_| Error::Configuration)?;
    if expected_sha256.is_some_and(|value| !hex(value) || sha(&bytes) != value) {
        return Err(Error::Binding);
    }
    let config: Config = serde_json::from_value(serde_json::Value::Object(
        ml_exp_core::json::mapping(&bytes).map_err(|_| Error::Configuration)?,
    ))
    .map_err(|_| Error::Configuration)?;
    config.validate()?;
    Ok(config)
}

pub use ml_exp_core::managed::evidence::*;
#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    contract: String,
    phase: Phase,
    binding_sha256: String,
    receipt_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    runtime_environment_sha256: Option<String>,
}
impl From<crate::Execution> for ProcessEvidence {
    fn from(value: crate::Execution) -> Self {
        Self {
            exit_code: value.exit_code,
            termination_signal: value.termination_signal,
            timed_out: value.timed_out,
            cancelled: value.cancelled,
            error: value.error.map(|error| Diagnostic {
                stage: error.stage.into(),
                code: error.code.into(),
            }),
            stdout_sha256: value.stdout_sha256,
            stderr_sha256: value.stderr_sha256,
            stdout_dropped_bytes: value.stdout_dropped_bytes,
            stderr_dropped_bytes: value.stderr_dropped_bytes,
        }
    }
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn private_bytes(root: &Directory, name: &OsStr, maximum: u64) -> Result<Vec<u8>> {
    root.require_private()
        .map_err(crate::managed::storage_failure!())?;
    let mut file = root
        .open_regular_read(name)
        .map_err(crate::managed::storage_failure!())?;
    let metadata = file
        .metadata()
        .map_err(crate::managed::storage_failure!())?;
    if metadata.mode() & 0o077 != 0 || metadata.len() > maximum {
        return Err(storage_refused!("a private file is too open or too large"));
    }
    let mut bytes = Vec::new();
    (&mut file)
        .take(maximum + 1)
        .read_to_end(&mut bytes)
        .map_err(crate::managed::storage_failure!())?;
    if bytes.len() as u64 != metadata.len() {
        return Err(storage_refused!("a private file changed while being read"));
    }
    Ok(bytes)
}
fn private_file(path: &Path, maximum: u64) -> Result<Vec<u8>> {
    if !absolute(path) {
        return Err(Error::Configuration);
    }
    let root = Directory::open(path.parent().ok_or(Error::Configuration)?, false)
        .map_err(crate::managed::storage_failure!())?;
    private_bytes(
        &root,
        path.file_name().ok_or(Error::Configuration)?,
        maximum,
    )
}
fn verified(
    config: &Config,
    bytes: &[u8],
) -> Result<(launch::Binding, launch::Manifest, BTreeMap<String, String>)> {
    config.validate()?;
    let target = config.binding()?;
    let manifest = launch::verify_binding(bytes, &target).map_err(|_| Error::Manifest)?;
    let values = ml_exp_core::managed::execution_environment(config, &manifest).map_err(
        |error| match error {
            ml_exp_core::managed::AdmissionError::Configuration => Error::Configuration,
            ml_exp_core::managed::AdmissionError::Binding => Error::Binding,
            ml_exp_core::managed::AdmissionError::Unsupported => Error::Unsupported,
        },
    )?;
    Ok((target, manifest, values))
}

pub(crate) struct Held {
    root: Directory,
    file: File,
    /// None for `sample`, which observes the ledger without taking the lock.
    _lock: Option<FileLock>,
    binding: String,
}

#[cfg(test)]
mod runtime_path_tests;

mod holding;
mod jit_cache;
mod running;
mod search_path;
pub(crate) use holding::{hold_unstarted, sample_with_storage};
pub use holding::{initialize, initialize_with_environment, inspect, sample};
use running::prepend_path_entry;
#[cfg(test)]
use running::{check_workspace, mounted_workspace, start_config};
pub use running::{run, run_supervised};
use search_path::normalize_runtime_path;

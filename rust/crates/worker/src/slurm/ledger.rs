#![forbid(unsafe_code)]
mod artifacts;
mod checkpoints;
mod history;
mod jobs;
mod observation;
mod staging;
use ml_exp_core::identity::submission_marker;
use ml_exp_core::slurm::{
    helper::{
        self, FrozenIntent, LedgerPhase, LedgerRecord, OperationTag, Rejection, Reply,
        ReplyOutcome, Request, SubmitDecision, Target, UnknownReason,
    },
    parse_submit_response,
};
use ml_exp_io::{
    directory::{Directory, FileLock, LockOptions, Wait},
    process,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs::File,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use super::{Error, Result};

mod operations;
mod submission;

const ROOT_MARKER: &str = "root.json";
const REGISTRY: &str = "registry.json";
const LOCK: &str = ".slurm-helper.lock";
const STATE: &str = "state.json";
const INTENT: &str = "intent.json";
const MANIFEST: &str = "manifest.json";
const SCRIPT: &str = "job.sbatch";
const START: &str = "submit.started.json";
const RECEIPT: &str = "receipt.json";

// No Debug: trusted environment may contain operator credentials. The protocol
// cannot select or override any executable, path, environment or time budget.
pub struct HelperConfig {
    pub root: PathBuf,
    pub shared_run_root: Option<PathBuf>,
    pub target: Target,
    pub sbatch_program: PathBuf,
    pub environment: BTreeMap<String, String>,
    pub lock_timeout: Duration,
    pub execution_timeout: Duration,
    pub scheduler: Option<SchedulerTools>,
    pub data_preparer: Option<PathBuf>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerTools {
    pub sacct_program: PathBuf,
    pub squeue_program: PathBuf,
    pub scancel_program: PathBuf,
    #[serde(default)]
    pub scontrol_program: Option<PathBuf>,
    pub partition: String,
}
impl SchedulerTools {
    fn validate(&self) -> Result<()> {
        if [
            &self.sacct_program,
            &self.squeue_program,
            &self.scancel_program,
        ]
        .into_iter()
        .chain(self.scontrol_program.iter())
        .any(|path| {
            !path.is_absolute()
                || path
                    .to_str()
                    .is_none_or(|s| s.len() > 4096 || s.chars().any(char::is_control))
        }) || self.partition.is_empty()
            || self.partition.len() > 128
            || !self
                .partition
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        {
            return Err(Error::Configuration);
        }
        Ok(())
    }
}
impl HelperConfig {
    /// Pure trusted-configuration checks. This does not open paths, inspect
    /// process environment, read a clock, or initialize/repair helper state.
    pub fn validate(&self) -> Result<()> {
        if self
            .data_preparer
            .as_ref()
            .is_some_and(|p| !ml_exp_core::managed::absolute(p))
        {
            return Err(Error::Configuration);
        }
        self.target.validate()?;
        if let Some(root) = &self.shared_run_root {
            let root = root.to_str().ok_or(Error::Configuration)?;
            ml_exp_core::slurm::staging::validate_runs_root(root)?;
            let helper_root = self.root.to_str().ok_or(Error::Configuration)?;
            if ml_exp_core::slurm::path_within(root, helper_root)
                || ml_exp_core::slurm::path_within(helper_root, root)
            {
                return Err(Error::Configuration);
            }
        }
        if let Some(scheduler) = &self.scheduler {
            scheduler.validate()?;
        }
        if !self.root.is_absolute()
            || !self.sbatch_program.is_absolute()
            || self.lock_timeout.is_zero()
            || self.lock_timeout > Duration::from_secs(30)
            || self.execution_timeout.is_zero()
            || self.execution_timeout > Duration::from_secs(300)
            || self
                .sbatch_program
                .to_str()
                .is_none_or(|v| v.contains(['\0', '\n', '\r']))
        {
            return Err(Error::Configuration);
        }
        let environment_bytes = self
            .environment
            .iter()
            .try_fold(0usize, |total, (key, value)| {
                total
                    .checked_add(key.len())?
                    .checked_add(value.len())?
                    .checked_add(2)
            });
        if self.environment.len() > 128
            || environment_bytes.is_none_or(|bytes| bytes > 65536)
            || self.environment.iter().any(|(key, value)| {
                !key.as_bytes()
                    .first()
                    .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
                    || !key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                    || value.contains('\0')
                    // sbatch environment flags can override the frozen script
                    // resource budget or silently target another cluster.
                    || ["SBATCH_", "SQUEUE_", "SACCT_", "SCANCEL_"].iter().any(|prefix| key.starts_with(prefix))
                    || matches!(key.as_str(), "SLURM_CLUSTERS" | "SLURM_CONF" | "SLURM_CONF_SERVER")
            })
        {
            return Err(Error::Configuration);
        }
        Ok(())
    }
}
pub struct Helper {
    config: HelperConfig,
    root: Directory,
    shared: Option<Directory>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RootMarker {
    version: u16,
    target: Target,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shared_storage: Option<staging::StorageBinding>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry {
    version: u16,
    claims: BTreeMap<String, String>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Started {
    version: u16,
    intent_sha256: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    version: u16,
    intent_sha256: String,
    job_id: String,
}

/// Proof that the caller holds `.slurm-helper.lock`.
type Lock = FileLock;

struct Snapshot {
    directory: Directory,
    record: LedgerRecord,
    start_exists: bool,
    receipt: Option<Receipt>,
}
enum ReadLedger {
    Missing,
    Unknown(UnknownReason),
    Conflict,
    Found(Snapshot),
}

fn json<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(value)?)
}
fn read_json<T: serde::de::DeserializeOwned>(directory: &Directory, name: &str) -> Result<T> {
    Ok(serde_json::from_slice(&directory.read_regular(
        OsStr::new(name),
        helper::MAX_METADATA_BYTES as u64,
    )?)?)
}

impl Helper {
    /// Operator bootstrap only. Refuse every nonempty root, including a marker
    /// with a missing lock; RPC requests can never initialize/repair this state.
    pub fn initialize(config: HelperConfig) -> Result<Self> {
        config.validate()?;
        let shared = staging::open_root(&config)?;
        let root = Directory::open(&config.root, true)?;
        root.require_private()?;
        if !root.entry_names()?.is_empty() {
            return Err(Error::Bootstrap);
        }
        let lock = Self::acquire(&root, true, config.lock_timeout, &AtomicBool::new(false))?;
        let names = root.entry_names()?;
        if names != [std::ffi::OsString::from(LOCK)] {
            return Err(Error::Bootstrap);
        }
        root.publish_new(
            OsStr::new(ROOT_MARKER),
            &json(&RootMarker {
                version: helper::PROTOCOL_VERSION,
                target: config.target.clone(),
                shared_storage: staging::binding(shared.as_ref())?,
            })?,
        )?;
        root.publish_new(
            OsStr::new(REGISTRY),
            &json(&Registry {
                version: helper::PROTOCOL_VERSION,
                claims: BTreeMap::new(),
            })?,
        )?;
        drop(lock);
        Ok(Self {
            config,
            root,
            shared,
        })
    }
    pub fn open(config: HelperConfig) -> Result<Self> {
        config.validate()?;
        let shared = staging::open_root(&config)?;
        let root = Directory::open(&config.root, false)?;
        let result = Self {
            config,
            root,
            shared,
        };
        let lock = result.lock(&AtomicBool::new(false))?;
        result.verify_root()?;
        drop(lock);
        Ok(result)
    }
    fn verify_root(&self) -> Result<()> {
        let marker: RootMarker = read_json(&self.root, ROOT_MARKER)?;
        if marker.version != helper::PROTOCOL_VERSION
            || marker.target != self.config.target
            || marker.shared_storage != staging::binding(self.shared.as_ref())?
        {
            return Err(Error::Bootstrap);
        }
        self.registry()?;
        Ok(())
    }
    fn registry(&self) -> Result<Registry> {
        let registry: Registry = read_json(&self.root, REGISTRY)?;
        if registry.version != helper::PROTOCOL_VERSION
            || registry.claims.iter().any(|(scope, intent)| {
                !helper::valid_digest(scope) || !helper::valid_digest(intent)
            })
        {
            return Err(Error::Bootstrap);
        }
        Ok(registry)
    }
    fn verify_issued(&self, intent: &FrozenIntent) -> Result<()> {
        self.verify_root()?;
        let registry = self.registry()?;
        if registry.claims.get(&intent.scope.digest()?) != Some(&intent.digest()?) {
            return Err(Error::Bootstrap);
        }
        Ok(())
    }
    fn acquire(
        directory: &Directory,
        create: bool,
        timeout: Duration,
        cancelled: &AtomicBool,
    ) -> Result<Lock> {
        Ok(directory
            .lock(
                OsStr::new(LOCK),
                LockOptions {
                    create,
                    wait: Wait::Until {
                        deadline: Instant::now() + timeout,
                        cancelled: Some(cancelled),
                    },
                    ..Default::default()
                },
            )
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::WouldBlock {
                    std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "helper metadata lock unavailable",
                    )
                } else {
                    error
                }
            })?)
    }
    fn lock(&self, cancelled: &AtomicBool) -> Result<Lock> {
        let lock = Self::acquire(&self.root, false, self.config.lock_timeout, cancelled)?;
        self.verify_root()?;
        Ok(lock)
    }
    fn run(&self, intent: &FrozenIntent, create: bool) -> Result<Directory> {
        Ok(self
            .root
            .child(OsStr::new(&intent.scope.project), create)?
            .child(OsStr::new("runs"), create)?
            .child(OsStr::new(&intent.scope.run_id), create)?)
    }
    fn claim_name(intent: &FrozenIntent) -> String {
        format!(".submission-{}", intent.scope.attempt_id)
    }
}

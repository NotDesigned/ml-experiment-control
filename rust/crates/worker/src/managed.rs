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
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

const LOCK: &str = ".managed-launch.lock";
const MANIFEST: &str = "launch-manifest.json";
const RECEIPT: &str = "managed-receipt.json";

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
impl Held {
    fn open(config: &Config, exclusive: bool) -> Result<Self> {
        config.validate()?;
        let root = Directory::open(&config.attempt_root, false)
            .map_err(crate::managed::storage_failure!())?;
        // The phase ledger: it is never created here, because a recreated
        // ledger reads as unstarted and could re-run training.
        let lock = root
            .lock(
                OsStr::new(LOCK),
                LockOptions {
                    shared: !exclusive,
                    write: true,
                    ..Default::default()
                },
            )
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::WouldBlock {
                    Error::Busy
                } else {
                    Error::storage(concat!(file!(), ":", line!()), &e)
                }
            })?;
        Ok(Self {
            root,
            file: lock
                .try_clone()
                .map_err(crate::managed::storage_failure!())?,
            _lock: Some(lock),
            binding: config.digest()?,
        })
    }
    fn state(&mut self) -> Result<Record> {
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(crate::managed::storage_failure!())?;
        let mut bytes = Vec::new();
        self.file
            .read_to_end(&mut bytes)
            .map_err(crate::managed::storage_failure!())?;
        if !bytes.ends_with(b"\n") {
            return Err(Error::Uncertain);
        }
        let lines = bytes[..bytes.len() - 1]
            .split(|c| *c == b'\n')
            .collect::<Vec<_>>();
        if !(1..=3).contains(&lines.len()) {
            return Err(Error::Uncertain);
        }
        let mut last: Option<Record> = None;
        for (line, phase) in
            lines
                .into_iter()
                .zip([Phase::Prepared, Phase::Started, Phase::Finished])
        {
            let record: Record = serde_json::from_slice(line).map_err(|_| Error::Uncertain)?;
            if record.contract != CONTRACT || record.binding_sha256 != self.binding {
                return Err(Error::Binding);
            }
            if last.as_ref().is_some_and(|previous| {
                previous.runtime_environment_sha256 != record.runtime_environment_sha256
            }) || record
                .runtime_environment_sha256
                .as_ref()
                .is_some_and(|value| !hex(value))
                || record.phase != phase
                || (phase == Phase::Finished)
                    != record.receipt_sha256.as_ref().is_some_and(|v| hex(v))
                || phase != Phase::Finished && record.receipt_sha256.is_some()
            {
                return Err(Error::Uncertain);
            }
            last = Some(record);
        }
        last.ok_or(Error::Uncertain)
    }
    fn append(
        &self,
        phase: Phase,
        receipt: Option<String>,
        runtime_sha256: Option<String>,
    ) -> Result<()> {
        let record = Record {
            contract: CONTRACT.into(),
            phase,
            binding_sha256: self.binding.clone(),
            receipt_sha256: receipt,
            runtime_environment_sha256: runtime_sha256,
        };
        let mut bytes = serde_json::to_vec(&record).map_err(crate::managed::storage_failure!())?;
        bytes.push(b'\n');
        self.root
            .append_regular(OsStr::new(LOCK), &bytes)
            .map_err(crate::managed::storage_failure!())
    }
    fn runtime(&mut self, config: &Config) -> Result<BTreeMap<String, String>> {
        let record = self.state()?;
        if config.runtime_environment.is_empty() {
            if record.runtime_environment_sha256.is_some() {
                return Err(Error::Binding);
            }
            return Ok(BTreeMap::new());
        }
        let bytes = private_bytes(
            &self.root,
            OsStr::new("runtime-environment.json"),
            128 * 1024,
        )?;
        if record.runtime_environment_sha256.as_deref() != Some(sha(&bytes).as_str()) {
            return Err(Error::Binding);
        }
        let values: BTreeMap<String, String> = serde_json::from_value(serde_json::Value::Object(
            ml_exp_core::json::mapping(&bytes).map_err(|_| Error::Binding)?,
        ))
        .map_err(|_| Error::Binding)?;
        config.validate_runtime(&values)?;
        Ok(values)
    }
    fn observe(&mut self, config: &Config) -> Result<Observation> {
        self.observe_with_storage(config).map(|(worker, _)| worker)
    }

    fn observe_with_storage(&mut self, config: &Config) -> Result<StorageObservation> {
        let record = self.state()?;
        self.runtime(config)?;
        let bytes = private_bytes(&self.root, OsStr::new(MANIFEST), launch::MAX_BYTES as u64)?;
        let (target, _, _) = verified(config, &bytes)?;
        let receipt = if record.phase == Phase::Finished {
            let bytes = private_bytes(&self.root, OsStr::new(RECEIPT), 64 * 1024)?;
            if record.receipt_sha256.as_deref() != Some(sha(&bytes).as_str()) {
                return Err(Error::Uncertain);
            }
            let value: Receipt = serde_json::from_slice(&bytes).map_err(|_| Error::Uncertain)?;
            if value.contract != CONTRACT
                || value.identity != target.identity
                || value.manifest_sha256 != target.sha256
                || value.download_available
                || value.runtime_environment_sha256 != record.runtime_environment_sha256
                || value.training != training(&value.process)
                || value
                    .process
                    .stdout_sha256
                    .as_ref()
                    .is_some_and(|v| !hex(v))
                || value
                    .process
                    .stderr_sha256
                    .as_ref()
                    .is_some_and(|v| !hex(v))
            {
                return Err(Error::Uncertain);
            }
            Some(value)
        } else {
            None
        };
        let (state_bytes, state_files, fs_avail_bytes, fs_total_bytes, inodes) =
            if record.phase == Phase::Prepared {
                (None, None, None, None, None)
            } else {
                let state_dir = config
                    .attempt_root
                    .parent()
                    .map(|p| p.join("state"))
                    .filter(|p| p.is_dir())
                    .unwrap_or_else(|| config.attempt_root.join("state"));
                let (sb, sf) = match measure_state_usage(&state_dir) {
                    Some((bytes, files)) => (Some(bytes), Some(files)),
                    None => (None, None),
                };
                let capacity = measure_fs_capacity(&state_dir)
                    .or_else(|| measure_fs_capacity(&config.attempt_root));
                let available = capacity.map(|s| s.available);
                let total = capacity.map(|s| s.total);
                (sb, sf, available, total, capacity.and_then(|s| s.inodes))
            };
        let worker = Observation {
            contract: CONTRACT.into(),
            identity: target.identity,
            manifest_sha256: target.sha256,
            phase: record.phase,
            safe_to_retry: false,
            receipt,
            runtime_environment_sha256: record.runtime_environment_sha256,
            state_bytes,
            state_files,
            fs_avail_bytes,
            fs_total_bytes,
        };
        Ok((worker, inodes))
    }
}

#[derive(Clone, Copy)]
struct FsSample {
    available: u64,
    total: u64,
    inodes: Option<(u64, u64)>,
}

/// Fast O(1) `statvfs` sample of available and total bytes on the backing filesystem
/// (e.g. CPFS `/mnt/workspace`), reported to the control plane so `ml-exp backend`
/// can display live CPFS free space and low-water warnings.
#[allow(clippy::unnecessary_cast)]
fn measure_fs_capacity(path: &Path) -> Option<FsSample> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `cpath` is NUL-terminated and `stat` is a valid writable `statvfs` buffer.
    if unsafe { libc::statvfs(cpath.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    let unit = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    let avail = (stat.f_bavail as u64).saturating_mul(unit);
    let total = (stat.f_blocks as u64).saturating_mul(unit);
    (total > 0 && avail <= total).then_some(FsSample {
        available: avail,
        total,
        inodes: (stat.f_files > 0 && stat.f_favail <= stat.f_files)
            .then_some((stat.f_favail as u64, stat.f_files as u64)),
    })
}

/// Fast, bounded recursive walk of `state/` (<= 100ms, <= 200k entries, never follows symlinks)
/// so the worker can report live backend storage usage without ever stalling training.
fn measure_state_usage(root: &Path) -> Option<(u64, u64)> {
    if !root.is_dir() {
        return None;
    }
    let deadline = std::time::Instant::now() + Duration::from_millis(100);
    let mut stack = vec![root.to_path_buf()];
    let mut bytes = 0u64;
    let mut files = 0u64;
    const MAX_ENTRIES: u64 = 200_000;
    while let Some(dir) = stack.pop() {
        if files >= MAX_ENTRIES || std::time::Instant::now() >= deadline {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            files = files.saturating_add(1);
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(entry.path());
            } else if meta.is_file() {
                bytes = bytes.saturating_add(meta.len());
            }
            if files >= MAX_ENTRIES {
                break;
            }
        }
    }
    Some((bytes, files))
}

/// The launch lock, for work that must not overlap a start: nothing may have started,
/// and nothing can start until this is dropped. `run` takes the same lock afterwards.
pub(crate) fn hold_unstarted(config: &Config) -> Result<Held> {
    let mut held = Held::open(config, true)?;
    if held.observe(config)?.phase != Phase::Prepared {
        return Err(Error::Uncertain);
    }
    Ok(held)
}

/// Explicit bootstrap of one fresh, dedicated Attempt root. Existing paths are
/// never adopted, reset or repaired. Its frozen OUTPUT_DIR fixes this location.
pub fn initialize(config: &Config) -> Result<Observation> {
    initialize_with_environment(config, &BTreeMap::new())
}

/// The caller selects the approved runtime variables. Their values are sealed
/// once, never inherited again during inspect/restart or silently reinterpreted.
pub fn initialize_with_environment(
    config: &Config,
    runtime: &BTreeMap<String, String>,
) -> Result<Observation> {
    config.validate()?;
    config.validate_runtime(runtime)?;
    let bytes = private_file(&config.manifest_path, launch::MAX_BYTES as u64)?;
    verified(config, &bytes)?;
    // Code delivered into the Attempt root cannot exist before that root does. Its
    // arrival is checked by `run`, before anything starts.
    if !config.workdir.starts_with(&config.attempt_root) {
        Directory::open(&config.workdir, false).map_err(crate::managed::storage_failure!())?;
    }
    let parent = Directory::open(
        config.attempt_root.parent().ok_or(Error::Configuration)?,
        false,
    )
    .map_err(crate::managed::storage_failure!())?;
    let root = parent
        .create_new_child(
            config
                .attempt_root
                .file_name()
                .ok_or(Error::Configuration)?,
        )
        .map_err(crate::managed::storage_failure!())?;
    root.publish_new(OsStr::new(MANIFEST), &bytes)
        .map_err(crate::managed::storage_failure!())?;
    let lock = root
        .lock(
            OsStr::new(LOCK),
            LockOptions {
                create: true,
                ..Default::default()
            },
        )
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::WouldBlock {
                Error::Busy
            } else {
                Error::storage(concat!(file!(), ":", line!()), &e)
            }
        })?;
    let mut held = Held {
        root,
        file: lock
            .try_clone()
            .map_err(crate::managed::storage_failure!())?,
        _lock: Some(lock),
        binding: config.digest()?,
    };
    let runtime_sha256 = if config.runtime_environment.is_empty() {
        None
    } else {
        let bytes = serde_json::to_vec(runtime).map_err(|_| Error::Configuration)?;
        held.root
            .publish_new(OsStr::new("runtime-environment.json"), &bytes)
            .map_err(crate::managed::storage_failure!())?;
        Some(sha(&bytes))
    };
    held.append(Phase::Prepared, None, runtime_sha256)?;
    held.observe(config)
}

/// Observe existing durable state only. STARTED is possible/unknown execution,
/// never evidence that the process is currently alive or safe to replay.
pub fn inspect(config: &Config) -> Result<Observation> {
    Held::open(config, false)?.observe(config)
}

/// Read a stable point-in-time ledger while execution owns its exclusive lock.
/// The descriptor is read-only and no lock/phase is mutated. STARTED proves
/// possible execution only; torn or changing records yield uncertainty.
pub fn sample(config: &Config) -> Result<Observation> {
    sample_with_storage(config).map(|(worker, _)| worker)
}

pub(crate) type StorageObservation = (Observation, Option<(u64, u64)>);

pub(crate) fn sample_with_storage(config: &Config) -> Result<StorageObservation> {
    config.validate()?;
    let root =
        Directory::open(&config.attempt_root, false).map_err(crate::managed::storage_failure!())?;
    let file = root
        .open_regular_read(OsStr::new(LOCK))
        .map_err(crate::managed::storage_failure!())?;
    let mut held = Held {
        root,
        file,
        _lock: None,
        binding: config.digest()?,
    };
    let before = held.state()?;
    let value = held.observe_with_storage(config)?;
    if held.state()? != before {
        return Err(Error::Uncertain);
    }
    Ok(value)
}

/// Start at most once for this frozen Attempt root. A lost reply can be
/// inspected; STARTED, damaged state, or missing locks never trigger a replay.
pub fn run(config: &Config, cancelled: &AtomicBool) -> Result<Observation> {
    let mut held = Held::open(config, true)?;
    let initial = held.observe(config)?;
    if initial.phase == Phase::Finished {
        return Ok(initial);
    }
    if initial.phase != Phase::Prepared {
        return Err(Error::Uncertain);
    }
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    let output_path = config.output_path();
    let output_parent = Directory::open(output_path.parent().ok_or(Error::Configuration)?, false)
        .map_err(crate::managed::storage_failure!())?;
    if output_parent
        .entry_exists(output_path.file_name().ok_or(Error::Configuration)?)
        .map_err(crate::managed::storage_failure!())?
        || held
            .root
            .entry_exists(OsStr::new(RECEIPT))
            .map_err(crate::managed::storage_failure!())?
    {
        return Err(Error::Uncertain);
    }
    // Code a Slurm job reads from shared storage: every file against its frozen source,
    // before the working directory is opened and before anything starts.
    if let Some(source) = &config.code_source_id {
        crate::cloud_code::require_shared(&config.workdir, source, true)?;
    }
    Directory::open(&config.workdir, false).map_err(crate::managed::storage_failure!())?;
    // flock does not exclude across every shared filesystem, so a tree that another
    // node has been working on is refused here, under the last check before the start.
    if config.workdir.starts_with(&config.attempt_root) {
        crate::cloud_code::require_published(&held.root, &config.attempt_root, &config.workdir)?;
    }
    let bytes = private_bytes(&held.root, OsStr::new(MANIFEST), launch::MAX_BYTES as u64)?;
    let (target, manifest, mut environment) = verified(config, &bytes)?;
    if let Some(plan) = &config.data_preparation {
        let location = crate::data_preparation::prepare(plan, false, cancelled)?;
        if environment.get("DATA_DIR") != Some(&location) {
            return Err(Error::Binding);
        }
    }
    environment.extend(held.runtime(config)?);
    normalize_runtime_path(
        &mut environment,
        !Path::new(&manifest.argv[0]).is_absolute(),
    );
    if !ml_exp_core::managed::environment(&environment) {
        return Err(Error::Configuration);
    }
    // Isolate Triton/TorchInductor JIT caches on local `/tmp` by default so tens of
    // thousands of tiny JIT files never exhaust shared CPFS inode/directory quotas.
    // Explicit user-supplied values always win.
    let local_cache_root = format!(
        "/tmp/ml-exp-cache/{}-{}-{}",
        target.identity.project, target.identity.run_id, target.identity.attempt_id
    );
    for (var, sub) in [
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ] {
        let dir = environment
            .entry(var.into())
            .or_insert_with(|| format!("{local_cache_root}/{sub}"));
        if !dir.is_empty() {
            let _ = std::fs::create_dir_all(dir.as_str());
        }
    }
    if let Some(cache_dir) = environment.get("PROJECT_CACHE_DIR") {
        let cache_path = std::path::Path::new(cache_dir);
        if !ml_exp_core::managed::absolute(cache_path) {
            return Err(Error::Configuration);
        }
        std::fs::create_dir_all(cache_path).map_err(crate::managed::storage_failure!())?;
    }
    if let Some(document) = &config.checkpoint_restore {
        let (_, manifest) = ml_exp_core::checkpoints::validate_document(document, None, None)
            .map_err(|_| Error::Binding)?;
        // The Attempt's own delivered copy when the frozen RESUME_DIR names it, else the
        // original's. `environment` was checked against both just above.
        let plan =
            ml_exp_core::checkpoints::restore_plan(document, None).map_err(|_| Error::Binding)?;
        let state_root = ml_exp_core::checkpoints::archive::resume_state_root(
            &plan,
            config.checkpoint_attempt_root(),
            environment.get("RESUME_DIR").ok_or(Error::Binding)?,
        )
        .map_err(|_| Error::Binding)?;
        let root = Directory::open(std::path::Path::new(&state_root), false)
            .map_err(crate::managed::storage_failure!())?;
        ml_exp_io::checkpoints::verify_sealed(&root, &manifest).map_err(|_| Error::Binding)?;
    }
    for dataset in &config.datasets {
        let root = Directory::open(std::path::Path::new(&dataset.receipt.root), false)
            .map_err(crate::managed::storage_failure!())?;
        // A READY tree had every byte hashed when it was published, once per store.
        // Rereading a large dataset at each job start held GPUs idle.
        if config.verify_dataset_contents {
            ml_exp_io::datasets::verify(&root, &dataset.receipt.definition, true)
        } else {
            ml_exp_io::datasets::verify_file_sizes(&root, &dataset.receipt.definition)
        }
        .map_err(|_| Error::Binding)?;
    }
    let frozen_config = config;
    let config = start_config(
        &held,
        config,
        &manifest.environment,
        &environment,
        initial.runtime_environment_sha256.clone(),
    )?;
    // Keep the SDK private to this Attempt, outside frozen source and results.
    // The signed launch manifest keeps the transport path for the worker.
    if let Some(path) = environment.remove("METRICS_PATH") {
        let sdk = held
            .root
            .create_new_child(OsStr::new("python-sdk"))
            .map_err(crate::managed::storage_failure!())?;
        sdk.publish_new(
            OsStr::new("ml_exp.py"),
            ml_exp_core::records::PYTHON_SDK.as_bytes(),
        )
        .map_err(crate::managed::storage_failure!())?;
        sdk.create_lock_file(OsStr::new("metrics.lock"))
            .map_err(crate::managed::storage_failure!())?;
        environment.insert(
            "ML_EXP_METRICS_LOCK".into(),
            config
                .attempt_root
                .join("python-sdk")
                .join("metrics.lock")
                .to_string_lossy()
                .into_owned(),
        );
        let mut search = config
            .attempt_root
            .join("python-sdk")
            .to_string_lossy()
            .into_owned();
        if let Some(previous) = environment.get("PYTHONPATH").filter(|s| !s.is_empty()) {
            search.push(':');
            search.push_str(previous);
        }
        environment.insert("PYTHONPATH".into(), search);
        environment.insert("ML_EXP_METRICS_FILE".into(), path);
    }
    let execution = crate::process::execute_explicit(
        &config.workdir,
        &output_path,
        &manifest.argv,
        Duration::from_secs(manifest.timeout_seconds),
        cancelled,
        &environment,
    )
    .map_err(|_| Error::Uncertain)?;
    Directory::open(&output_path, false).map_err(|_| Error::Uncertain)?;
    let process = ProcessEvidence::from(execution);
    let receipt = Receipt {
        contract: CONTRACT.into(),
        identity: target.identity,
        manifest_sha256: target.sha256,
        training: training(&process),
        process,
        download_available: false,
        runtime_environment_sha256: initial.runtime_environment_sha256.clone(),
    };
    let bytes = serde_json::to_vec(&receipt).map_err(|_| Error::Uncertain)?;
    held.root
        .publish_new(OsStr::new(RECEIPT), &bytes)
        .map_err(|_| Error::Uncertain)?;
    held.append(
        Phase::Finished,
        Some(sha(&bytes)),
        initial.runtime_environment_sha256,
    )
    .map_err(|_| Error::Uncertain)?;
    // The FINISHED line must read back from the ledger this run has held.
    let finished = held.observe(frozen_config)?;
    if finished.phase != Phase::Finished {
        return Err(Error::Uncertain);
    }
    Ok(finished)
}

fn start_config<'a>(
    held: &Held,
    config: &'a Config,
    manifest_env: &BTreeMap<String, String>,
    environment: &BTreeMap<String, String>,
    runtime_sha256: Option<String>,
) -> Result<std::borrow::Cow<'a, Config>> {
    use std::borrow::Cow;
    let plan = match (
        &config.code_source_id,
        manifest_env.get("MOUNTED_RUNS_JSON"),
    ) {
        (Some(_), Some(raw)) => Some(check_workspace(&held.root, &config.workdir, raw)?),
        _ => None,
    };
    // Fsync before creating any links or attempting a spawn. Failures after
    // this point must leave the attempt non-replayable.
    held.append(Phase::Started, None, runtime_sha256)?;
    if let Some(plan) = plan {
        let workdir = mounted_workspace(&held.root, &config.attempt_root, &config.workdir, plan)?;
        return Ok(Cow::Owned(Config {
            workdir,
            ..config.clone()
        }));
    }
    if config.code_source_id.is_none() {
        link_workspace_inputs(&config.workdir, environment);
    }
    Ok(Cow::Borrowed(config))
}

struct WorkspacePlan {
    mounts: BTreeMap<String, String>,
    names: Vec<std::ffi::OsString>,
}

fn check_workspace(root: &Directory, source: &Path, raw: &str) -> Result<WorkspacePlan> {
    let mounts: BTreeMap<String, String> = serde_json::from_str(raw).map_err(|_| Error::Binding)?;
    if mounts.is_empty() || mounts.len() > 16 {
        return Err(Error::Binding);
    }
    for (alias, target) in &mounts {
        if ml_exp_core::identity::validate_id(alias).is_err() || !absolute(Path::new(target)) {
            return Err(Error::Binding);
        }
        Directory::open(Path::new(target), false).map_err(storage_failure!())?;
    }
    let tree = Directory::open(source, false).map_err(storage_failure!())?;
    let names = tree
        .entry_names_limited(ml_exp_core::artifacts::MAX_FILES)
        .map_err(storage_failure!())?;
    if names.iter().any(|name| name == "mounted_runs") {
        return Err(Error::Binding);
    }
    if root
        .entry_exists(OsStr::new("workspace"))
        .map_err(storage_failure!())?
    {
        return Err(Error::Binding);
    }
    Ok(WorkspacePlan { mounts, names })
}

/// Project the verified shared source into a fresh, attempt-private cwd.
/// Only the cwd changes. SOURCE_DIR and the ledger binding keep the sealed tree.
fn mounted_workspace(
    root: &Directory,
    attempt: &Path,
    source: &Path,
    WorkspacePlan { mounts, names }: WorkspacePlan,
) -> Result<std::path::PathBuf> {
    use std::os::unix::fs::symlink;
    let workspace = root
        .create_new_child(OsStr::new("workspace"))
        .map_err(storage_failure!())?;
    let cwd = attempt.join("workspace");
    let aliases = workspace
        .create_new_child(OsStr::new("mounted_runs"))
        .map_err(storage_failure!())?;
    for (alias, target) in mounts {
        symlink(target, cwd.join("mounted_runs").join(alias)).map_err(storage_failure!())?;
    }
    for name in names {
        symlink(source.join(&name), cwd.join(name)).map_err(storage_failure!())?;
    }
    aliases.source_mode(true).map_err(storage_failure!())?;
    workspace.source_mode(true).map_err(storage_failure!())?;
    Ok(cwd)
}

#[cfg(unix)]
fn link_workspace_inputs(workdir: &Path, environment: &BTreeMap<String, String>) {
    use std::os::unix::fs::PermissionsExt;

    let parse_non_empty = |key: &str| -> Option<BTreeMap<String, String>> {
        let raw = environment.get(key)?;
        let map: BTreeMap<String, String> = serde_json::from_str(raw).ok()?;
        (!map.is_empty()).then_some(map)
    };
    let ds_map = parse_non_empty("DATASETS_JSON");
    let mr_map = parse_non_empty("MOUNTED_RUNS_JSON");
    if ds_map.is_none() && mr_map.is_none() {
        return;
    }
    let Ok(work_meta) = std::fs::metadata(workdir) else {
        return;
    };
    if !work_meta.is_dir() {
        return;
    }
    let orig_work_mode = work_meta.permissions().mode();
    if orig_work_mode & 0o200 == 0 {
        let _ = std::fs::set_permissions(
            workdir,
            std::fs::Permissions::from_mode(orig_work_mode | 0o200),
        );
    }
    for (subdir, maybe_map) in [("data", ds_map), ("mounted_runs", mr_map)] {
        let Some(map) = maybe_map else {
            continue;
        };
        let parent = workdir.join(subdir);
        let existed = match std::fs::symlink_metadata(&parent) {
            Ok(m) if m.is_dir() => true,
            Ok(_) => continue,
            Err(_) => false,
        };
        let orig_sub_mode = if existed {
            std::fs::metadata(&parent)
                .ok()
                .map(|m| m.permissions().mode())
        } else {
            if std::fs::create_dir(&parent).is_err() {
                continue;
            }
            None
        };
        if let Some(m) = orig_sub_mode {
            if m & 0o200 == 0 {
                let _ =
                    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(m | 0o200));
            }
        }
        for (name, target) in &map {
            if name.is_empty() || name.contains('/') || name == "." || name == ".." {
                continue;
            }
            let dst = parent.join(name);
            if dst
                .symlink_metadata()
                .ok()
                .is_some_and(|m| !m.file_type().is_symlink() && m.is_dir())
                && std::fs::read_dir(&dst).is_ok_and(|mut it| it.next().is_none())
            {
                let _ = std::fs::remove_dir(&dst);
            }
            if dst.symlink_metadata().is_err() {
                let _ = std::os::unix::fs::symlink(target, dst);
            }
        }
        let restore_sub = orig_sub_mode.unwrap_or(orig_work_mode & 0o777 & !0o222);
        let _ = std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(restore_sub));
        // Inside containers where `/` is writable, also expose mounted runs at fixed
        // `/ml-exp/mounts/<alias>` so scripts never need to parse `MOUNTED_RUNS_JSON`
        // or depend on cwd. Silently skipped on non-root hosts where `/` is read-only.
        if subdir == "mounted_runs" && std::fs::create_dir_all("/ml-exp/mounts").is_ok() {
            let fixed_root = Path::new("/ml-exp/mounts");
            for (name, target) in &map {
                if name.is_empty() || name.contains('/') || name == "." || name == ".." {
                    continue;
                }
                let dst = fixed_root.join(name);
                if dst.symlink_metadata().is_ok() {
                    let _ = std::fs::remove_file(&dst);
                }
                let _ = std::os::unix::fs::symlink(target, dst);
            }
        }
    }
    let _ = std::fs::set_permissions(workdir, std::fs::Permissions::from_mode(orig_work_mode));
}

fn prepend_path_entry(path: &mut String, entry: &str) {
    let trimmed = entry.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return;
    }
    let rest: Vec<&str> = path
        .split(':')
        .filter(|seg| !seg.is_empty() && *seg != trimmed)
        .collect();
    if rest.is_empty() {
        *path = trimmed.to_owned();
    } else {
        *path = format!("{trimmed}:{}", rest.join(":"));
    }
}

fn normalize_runtime_path(environment: &mut BTreeMap<String, String>, relative_argv0: bool) {
    if relative_argv0 && !environment.contains_key("PATH") {
        environment.insert(
            "PATH".into(),
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
        );
    }
    for prefix_var in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
        if let Some(prefix) = environment
            .get(prefix_var)
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let bin = format!("{}/bin", prefix.trim_end_matches('/'));
            let mut current = environment.get("PATH").cloned().unwrap_or_default();
            prepend_path_entry(&mut current, &bin);
            if !current.is_empty() {
                environment.insert("PATH".into(), current);
            }
        }
    }
    // Written last, so directories the user named lead even an active environment.
    if let Some(prepend_raw) = environment.get("ML_EXP_PATH_PREPEND").cloned() {
        let mut current = environment.get("PATH").cloned().unwrap_or_default();
        let entries: Vec<&str> = prepend_raw
            .split(':')
            .filter(|s| !s.trim().is_empty())
            .collect();
        for entry in entries.into_iter().rev() {
            prepend_path_entry(&mut current, entry);
        }
        if !current.is_empty() {
            environment.insert("PATH".into(), current);
        }
    }
}

#[cfg(test)]
mod runtime_path_tests {
    use super::*;

    #[test]
    fn shared_code_mounts_are_private_to_each_attempt() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let source = base.join("code");
        let tree = Directory::open(&source, true).unwrap();
        tree.publish_new(OsStr::new("model.py"), b"model").unwrap();
        tree.source_mode(true).unwrap();
        for id in ["attempt-001", "attempt-002"] {
            let attempt = base.join(id).join("worker");
            let root = Directory::open(&attempt, true).unwrap();
            let state = base
                .join("training")
                .join("attempts")
                .join(id)
                .join("state");
            let checkpoints = state.join("outputs/full/checkpoints");
            let config: Config = serde_json::from_value(serde_json::json!({
                "manifest_path": attempt.join(MANIFEST),
                "attempt_root": attempt,
                "workdir": source,
                "maximum_timeout_seconds": 60,
                "code_source_id": format!("source.{}", sha(b"model")),
            }))
            .unwrap();
            let lock = root
                .lock(
                    OsStr::new(LOCK),
                    LockOptions {
                        create: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut held = Held {
                file: lock.try_clone().unwrap(),
                _lock: Some(lock),
                binding: config.digest().unwrap(),
                root,
            };
            held.append(Phase::Prepared, None, None).unwrap();
            let env = BTreeMap::from([(
                "MOUNTED_RUNS_JSON".into(),
                serde_json::json!({"state": state}).to_string(),
            )]);
            let invalid = serde_json::json!({"../escape": state}).to_string();
            assert!(start_config(&held, &config, &env, &env, None).is_err());
            assert_eq!(held.state().unwrap().phase, Phase::Prepared);
            Directory::open(&checkpoints, true).unwrap();
            assert!(check_workspace(&held.root, &source, &invalid).is_err());
            let conflict = base.join(id).join("other-code");
            Directory::open(&conflict.join("mounted_runs"), true).unwrap();
            let conflicting = Config {
                workdir: conflict,
                ..config.clone()
            };
            assert!(matches!(
                start_config(&held, &conflicting, &env, &env, None),
                Err(Error::Binding)
            ));
            assert_eq!(held.state().unwrap().phase, Phase::Prepared);
            assert!(!held.root.entry_exists(OsStr::new("workspace")).unwrap());
            let duplicate =
                check_workspace(&held.root, &source, &env["MOUNTED_RUNS_JSON"]).unwrap();
            let launch = start_config(&held, &config, &env, &env, None).unwrap();
            assert_eq!(held.state().unwrap().phase, Phase::Started);
            assert_eq!(
                held.state().unwrap().binding_sha256,
                config.digest().unwrap()
            );
            assert_eq!(config.workdir, source);
            let cwd = launch.workdir.clone();
            assert_eq!(cwd, attempt.join("workspace"));
            assert_eq!(
                cwd.join("mounted_runs/state/outputs/full/checkpoints")
                    .canonicalize()
                    .unwrap(),
                checkpoints
            );
            assert_eq!(
                cwd.join("model.py").canonicalize().unwrap(),
                source.join("model.py")
            );
            assert!(!tree.entry_exists(OsStr::new("mounted_runs")).unwrap());
            assert_eq!(tree.mode().unwrap() & 0o222, 0);
            assert!(mounted_workspace(&held.root, &attempt, &source, duplicate).is_err());
            for dir in [cwd.join("mounted_runs"), cwd] {
                Directory::open(&dir, false)
                    .unwrap()
                    .source_mode(false)
                    .unwrap();
            }
        }
        tree.source_mode(false).unwrap();
    }

    #[test]
    fn virtual_env_and_path_prepend_preserve_host_path_with_user_entries_first() {
        let mut env = BTreeMap::from([
            ("PATH".into(), "/usr/local/cuda/bin:/usr/bin:/bin".into()),
            (
                "ML_EXP_PATH_PREPEND".into(),
                "/opt/venv/bin:/custom/bin".into(),
            ),
            ("CONDA_PREFIX".into(), "/home/u/miniconda3/envs/base".into()),
            ("VIRTUAL_ENV".into(), "/home/u/work/R-GDN/.venv".into()),
        ]);
        normalize_runtime_path(&mut env, true);
        assert_eq!(
            env["PATH"],
            "/opt/venv/bin:/custom/bin:/home/u/work/R-GDN/.venv/bin:/home/u/miniconda3/envs/base/bin:/usr/local/cuda/bin:/usr/bin:/bin"
        );
    }
}

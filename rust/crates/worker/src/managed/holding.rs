//! Hold, initialize and sample an Attempt.
use super::*;

impl Held {
    pub(super) fn open(config: &Config, exclusive: bool) -> Result<Self> {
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
    pub(super) fn state(&mut self) -> Result<Record> {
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
    pub(super) fn append(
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
    pub(super) fn runtime(&mut self, config: &Config) -> Result<BTreeMap<String, String>> {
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
    pub(super) fn observe(&mut self, config: &Config) -> Result<Observation> {
        self.observe_with_storage(config).map(|(worker, _)| worker)
    }

    pub(super) fn observe_with_storage(&mut self, config: &Config) -> Result<StorageObservation> {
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
pub(super) struct FsSample {
    pub(super) available: u64,
    pub(super) total: u64,
    pub(super) inodes: Option<(u64, u64)>,
}

/// Fast O(1) `statvfs` sample of available and total bytes on the backing filesystem
/// (e.g. CPFS `/mnt/workspace`), reported to the control plane so `ml-exp backend`
/// can display live CPFS free space and low-water warnings.
#[allow(clippy::unnecessary_cast)]
pub(super) fn measure_fs_capacity(path: &Path) -> Option<FsSample> {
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
pub(super) fn measure_state_usage(root: &Path) -> Option<(u64, u64)> {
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

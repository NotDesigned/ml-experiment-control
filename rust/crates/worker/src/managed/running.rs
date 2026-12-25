//! Start the command in its prepared workspace.
use super::*;

/// Start at most once for this frozen Attempt root. A lost reply can be
/// inspected; STARTED, damaged state, or missing locks never trigger a replay.
pub fn run(config: &Config, cancelled: &AtomicBool) -> Result<Observation> {
    run_supervised(config, cancelled, &Supervision::default())
}

/// As `run`, for a job that something outside this worker can end.
pub fn run_supervised(
    config: &Config,
    cancelled: &AtomicBool,
    supervision: &Supervision,
) -> Result<Observation> {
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
    let uid = ml_exp_io::directory::effective_uid();
    let local_cache_root = jit_cache::directory(Path::new("/tmp"), uid).map(|root| {
        let of = &target.identity;
        format!("{root}/{}-{}-{}", of.project, of.run_id, of.attempt_id)
    });
    for (var, sub) in [
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ] {
        if let Some(root) = &local_cache_root {
            environment
                .entry(var.into())
                .or_insert_with(|| format!("{root}/{sub}"));
        }
        if let Some(dir) = environment.get(var).filter(|dir| !dir.is_empty()) {
            let _ = std::fs::create_dir_all(dir);
        }
    }
    if let Some(cache_dir) = environment.get("PROJECT_CACHE_DIR") {
        let cache_path = std::path::Path::new(cache_dir);
        if !ml_exp_core::managed::absolute(cache_path) {
            return Err(Error::Configuration);
        }
        std::fs::create_dir_all(cache_path).map_err(crate::managed::storage_failure!())?;
    }
    let mut own_copy = None;
    if let Some(document) = &config.checkpoint_restore {
        let (_, manifest) = ml_exp_core::checkpoints::validate_document(document, None, None)
            .map_err(|_| Error::Binding)?;
        // The Attempt's own delivered copy when the frozen RESUME_DIR names it, else the
        // original's. `environment` was checked against both just above.
        let plan =
            ml_exp_core::checkpoints::restore_plan(document, None).map_err(|_| Error::Binding)?;
        let mut state_root = ml_exp_core::checkpoints::archive::resume_state_root(
            &plan,
            config.checkpoint_attempt_root(),
            environment.get("RESUME_DIR").ok_or(Error::Binding)?,
        )
        .map_err(|_| Error::Binding)?;
        if !plan.is_legacy() && state_root == plan.state_root {
            let copy = crate::cloud_checkpoints::copy_in_place(
                config.checkpoint_attempt_root(),
                document,
                cancelled,
            )?;
            state_root = copy.to_str().ok_or(Error::Binding)?.to_owned();
            environment.insert("RESUME_DIR".into(), plan.resume_dir(&state_root));
            own_copy = Some(copy);
        }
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
        supervision,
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
    // Only this start read the copy, and on Slurm nothing else removes it.
    if let Some(copy) = own_copy {
        let _ = crate::checkpoint_scanner::remove_readonly_tree(&copy);
    }
    Ok(finished)
}

pub(super) fn start_config<'a>(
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

pub(super) struct WorkspacePlan {
    pub(super) mounts: BTreeMap<String, String>,
    pub(super) names: Vec<std::ffi::OsString>,
}

pub(super) fn check_workspace(root: &Directory, source: &Path, raw: &str) -> Result<WorkspacePlan> {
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
pub(super) fn mounted_workspace(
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
pub(super) fn link_workspace_inputs(workdir: &Path, environment: &BTreeMap<String, String>) {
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

pub(super) fn prepend_path_entry(path: &mut String, entry: &str) {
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

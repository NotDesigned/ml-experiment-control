//! The work directory, child processes and cleanup.
use super::*;

/// Derive `PATH`, `VIRTUAL_ENV`, and `CONDA_PREFIX` overlays for a named host Python runtime.
pub fn runtime_env_overlay(python: &Path, ambient_path: &str) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let Some(bin_dir) = python.parent() else {
        return env;
    };
    let bin_str = bin_dir.to_string_lossy();
    if !bin_str.is_empty() {
        let rest: Vec<&str> = ambient_path
            .split(':')
            .filter(|p| !p.is_empty() && *p != bin_str.as_ref())
            .collect();
        let new_path = if rest.is_empty() {
            bin_str.into_owned()
        } else {
            format!("{bin_str}:{}", rest.join(":"))
        };
        env.insert("PATH".into(), new_path);
    }
    if let Some(prefix) = bin_dir.parent() {
        if prefix.join("pyvenv.cfg").exists() {
            env.insert("VIRTUAL_ENV".into(), prefix.to_string_lossy().into_owned());
        } else if prefix.join("conda-meta").is_dir() {
            env.insert("CONDA_PREFIX".into(), prefix.to_string_lossy().into_owned());
            if let Some(name) = prefix.file_name().and_then(|s| s.to_str()) {
                env.insert("CONDA_DEFAULT_ENV".into(), name.to_owned());
            }
        }
    }
    env
}

pub(super) fn prepare_work_root(raw: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(raw)
        .map_err(|e| format!("failed to create work_root {}: {e}", raw.display()))?;
    fs::set_permissions(raw, fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("failed to chmod 0700 {}: {e}", raw.display()))?;
    let canonical = fs::canonicalize(raw)
        .map_err(|e| format!("failed to canonicalize {}: {e}", raw.display()))?;
    let runs = canonical.join("runs");
    fs::create_dir_all(&runs)
        .map_err(|e| format!("failed to create runs dir {}: {e}", runs.display()))?;
    fs::set_permissions(&runs, fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("failed to chmod 0700 {}: {e}", runs.display()))?;
    Ok(canonical)
}

/// Two agents of one executor on one machine would end each other's jobs. Returns the lock
/// that this process keeps until it ends or becomes the upgraded agent.
pub(super) fn only_agent(
    work_root: &Path,
    executor: &str,
) -> Result<Option<ml_exp_io::directory::FileLock>, String> {
    // The machines of a pool may share one work root on network storage.
    let machine = probe_hostname().replace(|c: char| !c.is_ascii_alphanumeric(), "-");
    let name = OsString::from(format!(".agent-{executor}-{machine}.lock"));
    let options = ml_exp_io::directory::LockOptions {
        create: true,
        ..Default::default()
    };
    let lock = ml_exp_io::directory::Directory::open(work_root, false)
        .and_then(|directory| directory.lock(&name, options));
    match lock {
        Ok(lock) => Ok(Some(lock)),
        Err(err) if err.kind() == io::ErrorKind::WouldBlock => Err(format!(
            "an agent of executor '{executor}' already runs in {}; stop it first",
            work_root.display()
        )),
        // A file system without locks must not keep the agent away.
        Err(err) => {
            eprintln!("ml-exp-agent: cannot lock {}: {err}", work_root.display());
            Ok(None)
        }
    }
}

/// Keep what belongs to the agent itself from the processes of its users.
pub(super) fn hide_own_environment(command: &mut Command, token: &str) {
    command.env_remove(DEADLINE_ENV);
    for (name, value) in std::env::vars_os() {
        if value.to_str().is_some_and(|value| value.trim() == token) {
            command.env_remove(name);
        }
    }
}

pub(super) fn signal_process_group(pid: u32, sig: libc::c_int) {
    if pid > 0 {
        unsafe {
            let _ = libc::kill(-(pid as libc::pid_t), sig);
        }
    }
}

pub(super) fn pid_is_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

/// How long a stopped job may take to end. Once its receipt is there, training is over and
/// the worker delivers the results and the last checkpoint, which on a rented machine have
/// no other copy.
pub(super) fn stop_grace(work_root: &Path, job: &RunningJob) -> Duration {
    let receipt = work_root
        .join("runs")
        .join(&job.project)
        .join(&job.run_id)
        .join(&job.attempt_id)
        .join(crate::managed::RECEIPT);
    if receipt.exists() {
        Duration::from_secs(30 * 60)
    } else {
        Duration::from_secs(15)
    }
}

pub(super) fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        }
    }
    total
}

/// Prune completed attempt directories when age (`--gc-older-than`), total `runs/` footprint
/// (`--max-work-gb`), or free disk (`--min-free-disk-gb`) thresholds are exceeded, always
/// preserving active attempts, `.code-cache/`, `.exec/`, and `datasets/`.
pub fn gc_completed_runs(
    work_root: &Path,
    policy: &GcPolicy,
    active_rel_paths: &BTreeSet<PathBuf>,
) {
    if !policy.is_enabled() {
        return;
    }
    let runs_dir = work_root.join("runs");
    let Ok(projects) = fs::read_dir(&runs_dir) else {
        return;
    };
    let now = SystemTime::now();
    let mut candidates: Vec<(SystemTime, PathBuf)> = Vec::new();
    for proj_entry in projects.flatten() {
        let proj_name = proj_entry.file_name();
        if proj_name.to_string_lossy().starts_with('.') {
            continue;
        }
        let Ok(runs) = fs::read_dir(proj_entry.path()) else {
            continue;
        };
        for run_entry in runs.flatten() {
            let Ok(items) = fs::read_dir(run_entry.path()) else {
                continue;
            };
            for item in items.flatten() {
                let path = item.path();
                if !path.is_dir() {
                    continue;
                }
                let fname = item.file_name();
                if !fname.to_string_lossy().starts_with("attempt-") {
                    continue;
                }
                if let Ok(rel) = path.strip_prefix(&runs_dir) {
                    if active_rel_paths.contains(rel) {
                        continue;
                    }
                }
                let mtime = item
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                if policy.grace_secs > 0
                    && now
                        .duration_since(mtime)
                        .is_ok_and(|age| age < Duration::from_secs(policy.grace_secs))
                {
                    continue;
                }
                candidates.push((mtime, path));
            }
        }
    }
    candidates.sort_by_key(|(t, _)| *t);

    let remove_attempt = |path: &Path, reason: &str| {
        if fs::remove_dir_all(path).is_ok() {
            eprintln!(
                "ml-exp-agent: GC pruned attempt {} ({reason})",
                path.display()
            );
            if let Some(run_dir) = path.parent() {
                if fs::read_dir(run_dir).is_ok_and(|mut d| d.next().is_none()) {
                    let _ = fs::remove_dir(run_dir);
                    if let Some(proj_dir) = run_dir.parent() {
                        if proj_dir != runs_dir
                            && fs::read_dir(proj_dir).is_ok_and(|mut d| d.next().is_none())
                        {
                            let _ = fs::remove_dir(proj_dir);
                        }
                    }
                }
            }
        }
    };

    // Pass 1: age-based GC (`--gc-older-than`).
    let mut remaining = Vec::with_capacity(candidates.len());
    if let Some(max_age) = policy.max_age_secs {
        let cutoff = Duration::from_secs(max_age);
        for (mtime, path) in candidates {
            if now.duration_since(mtime).is_ok_and(|age| age >= cutoff) {
                remove_attempt(&path, "older-than");
            } else {
                remaining.push((mtime, path));
            }
        }
    } else {
        remaining = candidates;
    }

    // Pass 2: total `runs/` byte cap (`--max-work-gb`).
    if let Some(max_bytes) = policy.max_work_bytes {
        let mut sized: Vec<(SystemTime, PathBuf, u64)> = remaining
            .into_iter()
            .map(|(t, p)| {
                let sz = dir_size_bytes(&p);
                (t, p, sz)
            })
            .collect();
        let mut total_bytes: u64 = sized.iter().map(|(_, _, sz)| *sz).sum();
        let mut kept = Vec::with_capacity(sized.len());
        for (t, p, sz) in sized.drain(..) {
            if total_bytes > max_bytes {
                remove_attempt(&p, "max-work-gb");
                total_bytes = total_bytes.saturating_sub(sz);
            } else {
                kept.push((t, p));
            }
        }
        remaining = kept;
    }

    // Pass 3: minimum free filesystem space (`--min-free-disk-gb`).
    if policy.min_free_bytes > 0 {
        let (_, avail) = probe_disk_bytes(work_root);
        if avail < policy.min_free_bytes {
            for (_, path) in remaining {
                remove_attempt(&path, "min-free-disk-gb");
                let (_, now_avail) = probe_disk_bytes(work_root);
                if now_avail >= policy.min_free_bytes {
                    break;
                }
            }
        }
    }
}

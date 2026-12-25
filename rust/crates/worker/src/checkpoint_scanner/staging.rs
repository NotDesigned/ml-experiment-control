//! Hash, stage and publish one checkpoint.
use super::*;

/// Automatically discover small companion metadata files (`latest.txt`, `config.yaml`,
/// `metrics.jsonl`, etc.) in the checkpoint's parent directory and (when that parent is
/// named `checkpoints` / `ckpt` / `ckpts`) its immediate parent directory.
pub(super) fn discover_companions(
    state_dir: &Path,
    primary_paths: &[String],
    exclude_glob: Option<&str>,
) -> Vec<String> {
    let mut dirs = BTreeSet::new();
    for rel in primary_paths {
        let p = Path::new(rel);
        if let Some(parent) = p.parent() {
            dirs.insert(parent.to_path_buf());
            if let Some(base) = parent.file_name().and_then(|n| n.to_str()) {
                if matches!(
                    base.to_ascii_lowercase().as_str(),
                    "checkpoints" | "checkpoint" | "ckpt" | "ckpts"
                ) {
                    if let Some(grandparent) = parent.parent() {
                        dirs.insert(grandparent.to_path_buf());
                    }
                }
            }
        }
    }
    let primary_set: BTreeSet<&str> = primary_paths.iter().map(String::as_str).collect();
    let mut found = BTreeSet::new();
    let mut total_bytes = 0u64;
    for rel_dir in dirs {
        let abs_dir = if rel_dir.as_os_str().is_empty() {
            state_dir.to_path_buf()
        } else {
            state_dir.join(&rel_dir)
        };
        let Ok(entries) = fs::read_dir(&abs_dir) else {
            continue;
        };
        let mut names: Vec<_> = entries.flatten().collect();
        names.sort_by_key(|e| e.file_name());
        for entry in names {
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if !is_companion_metadata_file(name) {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            if meta.len() > MAX_COMPANION_FILE_BYTES
                || total_bytes.saturating_add(meta.len()) > MAX_COMPANION_TOTAL_BYTES
            {
                continue;
            }
            let Ok(rel_os) = path.strip_prefix(state_dir) else {
                continue;
            };
            let Some(rel) = rel_os.to_str() else {
                continue;
            };
            if primary_set.contains(rel)
                || exclude_glob.is_some_and(|pat| glob_matches(pat, rel))
                || checkpoints::safe_relative_path(rel).is_err()
            {
                continue;
            }
            // Never mix legacy `checkpoints/<gen>/...` with outside files.
            if rel.starts_with("checkpoints/") {
                continue;
            }
            if found.insert(rel.to_owned()) {
                total_bytes = total_bytes.saturating_add(meta.len());
            }
        }
    }
    found.into_iter().collect()
}

pub(super) fn open_relative(root: &Directory, rel_path: &str) -> io::Result<File> {
    let mut parts: Vec<&str> = rel_path.split('/').collect();
    let name = parts
        .pop()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "empty path"))?;
    let mut dir = root.clone();
    for part in parts {
        dir = dir.child(OsStr::new(part), false)?;
    }
    dir.open_regular_read(OsStr::new(name))
}

pub(super) fn ensure_parent(root: &Directory, rel_path: &str) -> io::Result<(Directory, String)> {
    let mut parts: Vec<&str> = rel_path.split('/').collect();
    let name = parts
        .pop()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "empty path"))?
        .to_owned();
    let mut dir = root.clone();
    for part in parts {
        dir = dir.child(OsStr::new(part), true)?;
        dir.source_mode(false)?;
    }
    Ok((dir, name))
}

pub(super) enum HashOutcome {
    Stable { bytes: u64, sha256: String },
    Vanished,
    Changed,
}

pub(crate) fn matches_record(
    root: &Directory,
    path: &str,
    expected: &checkpoints::FileRecord,
) -> io::Result<bool> {
    Ok(
        matches!(hash_stable_file(root, path)?, HashOutcome::Stable { bytes, sha256 }
        if bytes == expected.bytes && sha256 == expected.sha256),
    )
}

pub(super) fn hash_stable_file(root: &Directory, rel_path: &str) -> io::Result<HashOutcome> {
    let mut file = match open_relative(root, rel_path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(HashOutcome::Vanished),
        Err(e) => return Err(e),
    };
    let before = file.metadata()?;
    if !before.is_file() {
        return Ok(HashOutcome::Vanished);
    }
    let mut digest = Sha256::new();
    let mut total = 0u64;
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    let after = file.metadata()?;
    if before.ino() != after.ino()
        || before.len() != after.len()
        || before.mtime() != after.mtime()
        || before.mtime_nsec() != after.mtime_nsec()
        || total != before.len()
    {
        return Ok(HashOutcome::Changed);
    }
    Ok(HashOutcome::Stable {
        bytes: total,
        sha256: format!("{:x}", digest.finalize()),
    })
}

/// Snapshot a small companion file into `.checkpoint-staging/<gen>/<rel_path>` (sealed `0400`)
/// and return its `(bytes, sha256)` computed directly from the staged snapshot. A snapshot
/// that is there already stays: it may be the registered one, which is not in the object
/// store yet, and a second scan of the same generation must find the same bytes.
pub(super) fn stage_and_hash_companion(
    state_root: &Directory,
    staging_gen: &Directory,
    rel_path: &str,
) -> io::Result<Option<(u64, String)>> {
    let (parent, name) = ensure_parent(staging_gen, rel_path)?;
    let staged = parent.entry_exists(OsStr::new(&name))?;
    let src = if staged {
        parent.open_regular_read(OsStr::new(&name))?
    } else {
        match open_relative(state_root, rel_path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        }
    };
    let mut data = Vec::new();
    src.take(MAX_COMPANION_FILE_BYTES + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > MAX_COMPANION_FILE_BYTES {
        return Ok(None);
    }
    if !staged {
        let partial = format!(".{name}.staging");
        let _ = parent.remove_staged_regular(OsStr::new(&partial));
        let mut dst = parent.create_new_regular(OsStr::new(&partial))?;
        dst.write_all(&data)?;
        dst.sync_all()?;
        seal_regular(&dst, false)?;
        drop(dst);
        parent.publish_regular_as(OsStr::new(&partial), OsStr::new(&name))?;
    }
    let sha = format!("{:x}", Sha256::digest(&data));
    Ok(Some((data.len() as u64, sha)))
}

/// Best-effort cleanup of `.checkpoint-staging/<generation>` after archive verification or skip.
pub fn cleanup_staging(state_dir: &Path, generation: &str) {
    if generation.is_empty() || generation.contains('/') || generation == "." || generation == ".."
    {
        return;
    }
    let target = state_dir
        .join(checkpoints::STAGING_DIRECTORY)
        .join(generation);
    if target.is_dir() {
        let _ = remove_readonly_tree(&target);
    }
}

pub(super) fn remove_readonly_tree(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            let _ = remove_readonly_tree(&path);
        } else {
            let _ = fs::remove_file(&path);
        }
    }
    fs::remove_dir(dir)
}

/// Hash, stage companions, and atomically publish `$STATE_DIR/checkpoint.ready.json`.
/// Returns `Ok(true)` if published, `Ok(false)` if a primary file vanished or was still changing.
pub fn publish_checkpoint(
    state_dir: &Path,
    step: u64,
    primary_paths: &[String],
    companion_paths: &[String],
) -> io::Result<bool> {
    let Some(ready) = build_manifest(state_dir, step, primary_paths, companion_paths)? else {
        return Ok(false);
    };
    let state_root = Directory::open(state_dir, false)?;
    let bytes = serde_json::to_vec(&ready)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    state_root.replace_regular(OsStr::new("checkpoint.ready.json"), &bytes)?;
    eprintln!(
        "ML_EXPD_CHECKPOINT_SCAN=READY step={step} files={} primary={}",
        ready["files"].as_array().map_or(0, Vec::len),
        primary_paths[0]
    );
    Ok(true)
}

pub(super) fn build_manifest(
    state_dir: &Path,
    step: u64,
    primary_paths: &[String],
    companion_paths: &[String],
) -> io::Result<Option<serde_json::Value>> {
    if primary_paths.is_empty() {
        return Ok(None);
    }
    let is_legacy = primary_paths.iter().all(|p| p.starts_with("checkpoints/"));
    let generation = if is_legacy {
        match checkpoints::safe_relative_path(&primary_paths[0]) {
            Ok(Some(gen_name)) => gen_name.to_owned(),
            _ => return Ok(None),
        }
    } else {
        format!("step-{step}")
    };

    let state_root = Directory::open(state_dir, false)?;
    let mut records = Vec::with_capacity(primary_paths.len() + companion_paths.len());

    // Hash primary checkpoint files directly in `$STATE_DIR` (never copy multi-GB weights).
    for rel in primary_paths {
        if checkpoints::safe_relative_path(rel).is_err() {
            return Ok(None);
        }
        match hash_stable_file(&state_root, rel)? {
            HashOutcome::Stable { bytes, sha256 } => {
                records.push(json!({"path": rel, "bytes": bytes, "sha256": sha256}));
            }
            HashOutcome::Vanished => {
                eprintln!("ML_EXPD_CHECKPOINT_SCAN=SKIPPED_VANISHED step={step} path={rel}");
                return Ok(None);
            }
            HashOutcome::Changed => {
                return Ok(None);
            }
        }
    }

    // For flexible (non-legacy) layouts, snapshot small mutable companion metadata files
    // into `.checkpoint-staging/<generation>/` so ongoing training appends/overwrites
    // never invalidate the registered SHA256 before OSS upload finishes.
    if !is_legacy && !companion_paths.is_empty() {
        let staging_parent = state_root.child(OsStr::new(checkpoints::STAGING_DIRECTORY), true)?;
        let staging_gen = staging_parent.child(OsStr::new(&generation), true)?;
        staging_gen.source_mode(false)?;
        for rel in companion_paths {
            if checkpoints::safe_relative_path(rel).is_err() || rel.starts_with("checkpoints/") {
                continue;
            }
            if let Ok(Some((bytes, sha256))) =
                stage_and_hash_companion(&state_root, &staging_gen, rel)
            {
                records.push(json!({"path": rel, "bytes": bytes, "sha256": sha256}));
            }
        }
    }

    let ready = json!({
        "step": step,
        "files": records,
    });
    if checkpoints::manifest(&ready).is_err() {
        cleanup_staging(state_dir, &generation);
        return Ok(None);
    }
    Ok(Some(ready))
}

/// A gateway process lasts one request. The server supplies the durable cursor
/// (all registered paths) so reconnects never skip older generations or
/// rewrite a previous companion snapshot. Do not touch an explicit ready marker.
pub(crate) fn scan_slurm(
    state: &Directory,
    pattern: &str,
    registered: &BTreeSet<String>,
    next_step: u64,
) -> io::Result<Option<serde_json::Value>> {
    let root = state.path();
    let known = |path: &str| {
        registered.contains(path) || {
            let prefix = format!("{path}/");
            registered
                .range(prefix.clone()..)
                .next()
                .is_some_and(|p| p.starts_with(&prefix))
        }
    };
    let Some(candidate) = discover_candidates(&root, pattern)
        .into_iter()
        .filter(|c| !known(&c.rel_path))
        .max_by_key(|c| {
            (
                infer_step(&c.rel_path, next_step),
                c.fingerprint.max_mtime_sec,
                c.rel_path.clone(),
            )
        })
    else {
        return Ok(None);
    };
    // Require a second independent observation, then hash stable handles.
    std::thread::sleep(DEFAULT_SETTLE_WINDOW);
    let unchanged = || {
        discover_candidates(&root, pattern).into_iter().any(|c| {
            c.rel_path == candidate.rel_path
                && c.is_dir == candidate.is_dir
                && c.fingerprint == candidate.fingerprint
        })
    };
    if !unchanged() {
        return Err(io::ErrorKind::WouldBlock.into());
    }
    let step = infer_step(&candidate.rel_path, next_step);
    let primary = if candidate.is_dir {
        collect_regular_files_under(&root, &candidate.rel_path)?
    } else {
        vec![candidate.rel_path.clone()]
    };
    let legacy = primary.iter().all(|p| p.starts_with("checkpoints/"));
    let companions = if legacy {
        Vec::new()
    } else {
        discover_companions(&root, &primary, Some(pattern))
    };
    let ready =
        build_manifest(&root, step, &primary, &companions)?.ok_or(io::ErrorKind::WouldBlock)?;
    if !unchanged() {
        return Err(io::ErrorKind::WouldBlock.into());
    }
    if legacy {
        let manifest = checkpoints::manifest(&ready).map_err(|_| io::ErrorKind::InvalidData)?;
        ml_exp_io::checkpoints::verify(state, &manifest, true)
            .map_err(|_| io::ErrorKind::InvalidData)?;
    }
    Ok(Some(ready))
}

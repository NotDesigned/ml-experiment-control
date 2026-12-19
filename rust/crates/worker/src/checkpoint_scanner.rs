//! Background sidecar checkpoint discovery, companion metadata snapshotting, and
//! off-thread SHA256 registration for `$STATE_DIR`.
//!
//! Avoids stalling training threads on multi-GB SHA256 hashing while supporting
//! arbitrary `$STATE_DIR`-relative checkpoint layouts (such as
//! `work/train/checkpoints/step_0010000.pt`) plus sibling small metadata files
//! (`latest.txt`, `config.yaml`, `metrics.jsonl`).
use ml_exp_core::{checkpoints, cloud::launch::Package};
use ml_exp_io::directory::{Directory, seal_regular};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    fs::{self, File},
    io::{self, Read, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Maximum single companion metadata file size copied into `.checkpoint-staging/`.
const MAX_COMPANION_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum combined companion metadata bytes per checkpoint generation.
const MAX_COMPANION_TOTAL_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum recursion depth when walking `$STATE_DIR`.
const MAX_WALK_DEPTH: usize = 16;
/// Maximum entries examined per scan pass so pathological trees cannot wedge the sidecar.
const MAX_WALK_ENTRIES: usize = 50_000;
/// Stability window required before hashing a newly observed candidate while training runs.
const DEFAULT_SETTLE_WINDOW: Duration = Duration::from_secs(if cfg!(test) { 0 } else { 5 });

/// Queued asynchronous registration written by `ml-exp-worker-rs checkpoint-register --async`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegisterRequest {
    pub step: u64,
    pub paths: Vec<String>,
    #[serde(default = "default_true")]
    pub include_companions: bool,
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Fingerprint {
    file_count: usize,
    total_bytes: u64,
    max_mtime_sec: i64,
    max_mtime_nsec: i64,
}

#[derive(Clone, Debug)]
struct Candidate {
    rel_path: String,
    is_dir: bool,
    fingerprint: Fingerprint,
}

/// Pure segment-aware glob matcher supporting `*`, `?`, and `**`.
pub fn glob_matches(pattern: &str, path: &str) -> bool {
    let pat_parts: Vec<&str> = pattern.split('/').collect();
    let path_parts: Vec<&str> = path.split('/').collect();
    match_segments(&pat_parts, &path_parts)
}

fn match_segments(pat: &[&str], path: &[&str]) -> bool {
    if pat.is_empty() {
        return path.is_empty();
    }
    if pat[0] == "**" {
        if match_segments(&pat[1..], path) {
            return true;
        }
        return !path.is_empty() && match_segments(pat, &path[1..]);
    }
    if path.is_empty() {
        return false;
    }
    wildcard_match(pat[0], path[0]) && match_segments(&pat[1..], &path[1..])
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Reject hidden files and common in-progress/temporary suffixes.
pub fn is_temp_or_hidden(name: &str) -> bool {
    if name.is_empty() || name.starts_with('.') || name.ends_with('~') {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    [
        ".tmp",
        ".part",
        ".partial",
        ".bak",
        ".swp",
        ".swo",
        ".lock",
        ".incomplete",
        ".ml-exp-partial",
    ]
    .iter()
    .any(|suffix| lower.ends_with(suffix))
}

fn is_companion_metadata_file(name: &str) -> bool {
    if is_temp_or_hidden(name) || name == "checkpoint.ready.json" {
        return false;
    }
    let Some(ext) = Path::new(name).extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "txt" | "yaml" | "yml" | "json" | "jsonl" | "toml" | "cfg" | "ini"
    )
}

/// Extract a training step number from a relative checkpoint path, falling back to
/// `fallback` if no step/number token is present.
pub fn infer_step(rel_path: &str, fallback: u64) -> u64 {
    let leaf = rel_path.rsplit('/').next().unwrap_or(rel_path);
    let stem = Path::new(leaf)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(leaf);
    let lower = stem.to_ascii_lowercase();
    // Prefer an explicit `step[_-]?<digits>` token.
    let bytes = lower.as_bytes();
    let mut i = 0;
    let mut best_step = None;
    while i + 4 < bytes.len() {
        if &bytes[i..i + 4] == b"step" {
            let mut j = i + 4;
            if j < bytes.len() && matches!(bytes[j], b'_' | b'-') {
                j += 1;
            }
            let start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > start {
                if let Ok(parsed) = lower[start..j].parse::<u64>() {
                    best_step = Some(parsed);
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    if let Some(step) = best_step {
        return step;
    }
    // Otherwise use the last contiguous digit group in the stem.
    let mut last_num = None;
    let mut j = 0;
    while j < bytes.len() {
        if bytes[j].is_ascii_digit() {
            let start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if let Ok(parsed) = lower[start..j].parse::<u64>() {
                last_num = Some(parsed);
            }
        } else {
            j += 1;
        }
    }
    last_num.unwrap_or(fallback)
}

fn dir_fingerprint(dir: &Path, depth: usize, budget: &mut usize) -> Option<Fingerprint> {
    if depth > MAX_WALK_DEPTH || *budget > MAX_WALK_ENTRIES {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    let mut file_count = 0usize;
    let mut total_bytes = 0u64;
    let mut max_mtime_sec = i64::MIN;
    let mut max_mtime_nsec = i64::MIN;
    for entry in entries.flatten() {
        *budget += 1;
        if *budget > MAX_WALK_ENTRIES {
            return None;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if is_temp_or_hidden(name) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(entry.path()) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if let Some(sub) = dir_fingerprint(&entry.path(), depth + 1, budget) {
                file_count = file_count.saturating_add(sub.file_count);
                total_bytes = total_bytes.saturating_add(sub.total_bytes);
                if (sub.max_mtime_sec, sub.max_mtime_nsec) > (max_mtime_sec, max_mtime_nsec) {
                    max_mtime_sec = sub.max_mtime_sec;
                    max_mtime_nsec = sub.max_mtime_nsec;
                }
            }
        } else if meta.is_file() {
            file_count += 1;
            total_bytes = total_bytes.saturating_add(meta.len());
            if (meta.mtime(), meta.mtime_nsec()) > (max_mtime_sec, max_mtime_nsec) {
                max_mtime_sec = meta.mtime();
                max_mtime_nsec = meta.mtime_nsec();
            }
        }
    }
    (file_count > 0 && total_bytes > 0).then_some(Fingerprint {
        file_count,
        total_bytes,
        max_mtime_sec,
        max_mtime_nsec,
    })
}

fn discover_candidates(state_dir: &Path, pattern: &str) -> Vec<Candidate> {
    fn walk(
        base: &Path,
        cur: &Path,
        pattern: &str,
        depth: usize,
        budget: &mut usize,
        out: &mut Vec<Candidate>,
    ) {
        if depth > MAX_WALK_DEPTH || *budget > MAX_WALK_ENTRIES {
            return;
        }
        let Ok(entries) = fs::read_dir(cur) else {
            return;
        };
        for entry in entries.flatten() {
            *budget += 1;
            if *budget > MAX_WALK_ENTRIES {
                return;
            }
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if is_temp_or_hidden(name) || name == "checkpoint.ready.json" {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            let Ok(rel_os) = path.strip_prefix(base) else {
                continue;
            };
            let Some(rel) = rel_os.to_str() else {
                continue;
            };
            if meta.is_file() {
                if meta.len() > 0 && glob_matches(pattern, rel) {
                    out.push(Candidate {
                        rel_path: rel.to_owned(),
                        is_dir: false,
                        fingerprint: Fingerprint {
                            file_count: 1,
                            total_bytes: meta.len(),
                            max_mtime_sec: meta.mtime(),
                            max_mtime_nsec: meta.mtime_nsec(),
                        },
                    });
                }
            } else if meta.is_dir() {
                if glob_matches(pattern, rel) {
                    if let Some(fp) = dir_fingerprint(&path, depth + 1, budget) {
                        out.push(Candidate {
                            rel_path: rel.to_owned(),
                            is_dir: true,
                            fingerprint: fp,
                        });
                    }
                } else {
                    walk(base, &path, pattern, depth + 1, budget, out);
                }
            }
        }
    }
    let mut out = Vec::new();
    let mut budget = 0usize;
    walk(state_dir, state_dir, pattern, 0, &mut budget, &mut out);
    out
}

fn collect_regular_files_under(base: &Path, rel_dir: &str) -> io::Result<Vec<String>> {
    fn walk(
        base: &Path,
        cur: &Path,
        depth: usize,
        budget: &mut usize,
        out: &mut Vec<String>,
    ) -> io::Result<()> {
        if depth > MAX_WALK_DEPTH || *budget > checkpoints::MAX_FILES {
            return Ok(());
        }
        for entry in fs::read_dir(cur)? {
            let entry = entry?;
            *budget += 1;
            if *budget > checkpoints::MAX_FILES {
                return Ok(());
            }
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if is_temp_or_hidden(name) || name == "checkpoint.ready.json" {
                continue;
            }
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)?;
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                walk(base, &path, depth + 1, budget, out)?;
            } else if meta.is_file() {
                if let Some(rel) = path.strip_prefix(base).ok().and_then(|p| p.to_str()) {
                    if checkpoints::safe_relative_path(rel).is_ok() {
                        out.push(rel.to_owned());
                    }
                }
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    let mut budget = 0usize;
    walk(base, &base.join(rel_dir), 0, &mut budget, &mut out)?;
    out.sort();
    Ok(out)
}

/// Automatically discover small companion metadata files (`latest.txt`, `config.yaml`,
/// `metrics.jsonl`, etc.) in the checkpoint's parent directory and (when that parent is
/// named `checkpoints` / `ckpt` / `ckpts`) its immediate parent directory.
fn discover_companions(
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

fn open_relative(root: &Directory, rel_path: &str) -> io::Result<File> {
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

fn ensure_parent(root: &Directory, rel_path: &str) -> io::Result<(Directory, String)> {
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

enum HashOutcome {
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

fn hash_stable_file(root: &Directory, rel_path: &str) -> io::Result<HashOutcome> {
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
/// and return its `(bytes, sha256)` computed directly from the staged snapshot.
fn stage_and_hash_companion(
    state_root: &Directory,
    staging_gen: &Directory,
    rel_path: &str,
) -> io::Result<Option<(u64, String)>> {
    let src = match open_relative(state_root, rel_path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut data = Vec::new();
    src.take(MAX_COMPANION_FILE_BYTES + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > MAX_COMPANION_FILE_BYTES {
        return Ok(None);
    }
    let (parent, name) = ensure_parent(staging_gen, rel_path)?;
    let partial = format!(".{name}.staging");
    let _ = parent.remove_staged_regular(OsStr::new(&partial));
    if parent.entry_exists(OsStr::new(&name))? {
        let _ = parent.remove_staged_regular(OsStr::new(&name));
    }
    let mut dst = parent.create_new_regular(OsStr::new(&partial))?;
    dst.write_all(&data)?;
    dst.sync_all()?;
    seal_regular(&dst, false)?;
    drop(dst);
    parent.publish_regular_as(OsStr::new(&partial), OsStr::new(&name))?;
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

fn remove_readonly_tree(dir: &Path) -> io::Result<()> {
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

fn build_manifest(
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

/// Queue an asynchronous checkpoint registration request in `$STATE_DIR/.checkpoint-register-queue/`.
/// Completes in `< 1 ms` without hashing on the caller's thread.
pub fn enqueue_async(state_dir: &Path, request: &RegisterRequest) -> io::Result<PathBuf> {
    if request.paths.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "at least one checkpoint path is required",
        ));
    }
    for rel in &request.paths {
        checkpoints::safe_relative_path(rel)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid checkpoint path"))?;
    }
    let state_root = Directory::open(state_dir, false)?;
    let queue_dir = state_root.child(OsStr::new(checkpoints::REGISTER_QUEUE_DIRECTORY), true)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let name = format!(
        "{nanos:020}-step-{:010}-{}.json",
        request.step,
        std::process::id()
    );
    let bytes = serde_json::to_vec(request)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    queue_dir.publish_new(OsStr::new(&name), &bytes)?;
    Ok(state_dir
        .join(checkpoints::REGISTER_QUEUE_DIRECTORY)
        .join(name))
}

/// Background sidecar scanner state kept across polls in `beside_training`.
pub struct Scanner {
    observed: BTreeMap<String, (Fingerprint, Instant)>,
    published: BTreeSet<(String, Fingerprint)>,
    next_fallback_step: u64,
    settle_window: Duration,
}

impl Default for Scanner {
    fn default() -> Self {
        Self::new(DEFAULT_SETTLE_WINDOW)
    }
}

impl Scanner {
    pub fn new(settle_window: Duration) -> Self {
        Self {
            observed: BTreeMap::new(),
            published: BTreeSet::new(),
            next_fallback_step: 1,
            settle_window,
        }
    }

    /// Process any queued async registrations and scan `checkpoint_glob` once.
    /// Returns `true` if a new `checkpoint.ready.json` was published.
    pub fn poll(&mut self, state_dir: &Path, glob: Option<&str>, final_pass: bool) -> bool {
        let mut published_any = false;
        if self.drain_queue(state_dir, glob) {
            published_any = true;
        }
        if let Some(pattern) = glob {
            if self.scan_glob(state_dir, pattern, final_pass) {
                published_any = true;
            }
        }
        published_any
    }

    fn drain_queue(&mut self, state_dir: &Path, glob: Option<&str>) -> bool {
        let queue_dir = state_dir.join(checkpoints::REGISTER_QUEUE_DIRECTORY);
        let Ok(entries) = fs::read_dir(&queue_dir) else {
            return false;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .collect();
        files.sort();
        let mut published = false;
        for file_path in files {
            let Ok(bytes) = fs::read(&file_path) else {
                continue;
            };
            let _ = fs::remove_file(&file_path);
            let Ok(req) = serde_json::from_slice::<RegisterRequest>(&bytes) else {
                continue;
            };
            let mut primary = Vec::new();
            for rel in &req.paths {
                let abs = state_dir.join(rel);
                if abs.is_dir() {
                    if let Ok(expanded) = collect_regular_files_under(state_dir, rel) {
                        primary.extend(expanded);
                    }
                } else {
                    primary.push(rel.clone());
                }
            }
            primary.sort();
            primary.dedup();
            if primary.is_empty() {
                continue;
            }
            let is_legacy = primary.iter().all(|p| p.starts_with("checkpoints/"));
            let companions = if !is_legacy && req.include_companions {
                discover_companions(state_dir, &primary, glob)
            } else {
                Vec::new()
            };
            if let Ok(true) = publish_checkpoint(state_dir, req.step, &primary, &companions) {
                self.next_fallback_step = self.next_fallback_step.max(req.step.saturating_add(1));
                published = true;
            }
        }
        published
    }

    fn scan_glob(&mut self, state_dir: &Path, pattern: &str, final_pass: bool) -> bool {
        let candidates = discover_candidates(state_dir, pattern);
        let current_paths: BTreeSet<&str> =
            candidates.iter().map(|c| c.rel_path.as_str()).collect();
        self.observed
            .retain(|k, _| current_paths.contains(k.as_str()));

        let now = Instant::now();
        let mut ready = Vec::new();
        for cand in candidates {
            if self
                .published
                .contains(&(cand.rel_path.clone(), cand.fingerprint.clone()))
            {
                continue;
            }
            let first_seen = match self.observed.get_mut(&cand.rel_path) {
                Some((prev_fp, seen_at)) if *prev_fp == cand.fingerprint => *seen_at,
                _ => {
                    self.observed
                        .insert(cand.rel_path.clone(), (cand.fingerprint.clone(), now));
                    now
                }
            };
            if final_pass || now.saturating_duration_since(first_seen) >= self.settle_window {
                let step = infer_step(&cand.rel_path, self.next_fallback_step);
                ready.push((step, cand));
            }
        }
        if ready.is_empty() {
            return false;
        }
        // Always prioritize the newest checkpoint (highest step, then newest mtime).
        ready.sort_by(|(step_a, a), (step_b, b)| {
            (
                *step_a,
                a.fingerprint.max_mtime_sec,
                a.fingerprint.max_mtime_nsec,
                &a.rel_path,
            )
                .cmp(&(
                    *step_b,
                    b.fingerprint.max_mtime_sec,
                    b.fingerprint.max_mtime_nsec,
                    &b.rel_path,
                ))
        });
        let (step, chosen) = ready.pop().expect("non-empty ready list");
        let primary = if chosen.is_dir {
            match collect_regular_files_under(state_dir, &chosen.rel_path) {
                Ok(v) if !v.is_empty() => v,
                _ => return false,
            }
        } else {
            vec![chosen.rel_path.clone()]
        };
        let is_legacy = primary.iter().all(|p| p.starts_with("checkpoints/"));
        let companions = if !is_legacy {
            discover_companions(state_dir, &primary, Some(pattern))
        } else {
            Vec::new()
        };
        match publish_checkpoint(state_dir, step, &primary, &companions) {
            Ok(true) => {
                self.published.insert((chosen.rel_path, chosen.fingerprint));
                self.next_fallback_step = self.next_fallback_step.max(step.saturating_add(1));
                true
            }
            Ok(false) => false,
            Err(err) => {
                eprintln!("ML_EXPD_CHECKPOINT_SCAN=DEFERRED {err}");
                false
            }
        }
    }
}

/// Run one immediate final scan pass after training has exited (no settle wait).
pub fn scan_final(package: &Package) -> bool {
    let Some(context) = &package.checkpoint_context else {
        return false;
    };
    let state_dir = Path::new(&context.state_root);
    if !state_dir.is_dir() {
        return false;
    }
    let mut scanner = Scanner::new(Duration::ZERO);
    scanner.poll(state_dir, package.checkpoint_glob.as_deref(), true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn glob_matches_wildcards_and_double_star() {
        assert!(glob_matches(
            "work/train/checkpoints/step_*.pt",
            "work/train/checkpoints/step_0010000.pt"
        ));
        assert!(!glob_matches(
            "work/train/checkpoints/step_*.pt",
            "work/train/checkpoints/latest.txt"
        ));
        assert!(glob_matches("**/step_*.pt", "a/b/c/step_100.pt"));
        assert!(glob_matches("**/step_*.pt", "step_100.pt"));
        assert!(glob_matches("ckpt_?.bin", "ckpt_1.bin"));
        assert!(!glob_matches("ckpt_?.bin", "ckpt_12.bin"));
    }

    #[test]
    fn infers_step_from_common_checkpoint_names() {
        assert_eq!(
            infer_step("work/train/checkpoints/step_0010000.pt", 1),
            10000
        );
        assert_eq!(infer_step("checkpoints/step-42/model.pt", 1), 1);
        assert_eq!(infer_step("work/ckpt_step-500.safetensors", 1), 500);
        assert_eq!(infer_step("work/model_0008000.pt", 1), 8000);
        assert_eq!(infer_step("work/final.pt", 7), 7);
    }

    #[test]
    fn sidecar_discovers_checkpoint_stages_companions_and_survives_companion_mutation() {
        let temp = tempfile::tempdir().unwrap();
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let ckpt_dir = temp.path().join("work/train/checkpoints");
        fs::create_dir_all(&ckpt_dir).unwrap();
        fs::write(ckpt_dir.join("step_0001000.pt"), b"weights-1000").unwrap();
        fs::write(ckpt_dir.join("step_0002000.pt.tmp"), b"in-progress").unwrap();
        fs::write(ckpt_dir.join("latest.txt"), b"step_0001000.pt\n").unwrap();
        fs::write(temp.path().join("work/train/config.yaml"), b"lr: 3e-4\n").unwrap();
        fs::write(
            temp.path().join("work/train/metrics.jsonl"),
            b"{\"step\":1000,\"loss\":2.9}\n",
        )
        .unwrap();

        let mut scanner = Scanner::new(Duration::ZERO);
        assert!(scanner.poll(temp.path(), Some("work/train/checkpoints/step_*.pt"), false));
        let ready_bytes = fs::read(temp.path().join("checkpoint.ready.json")).unwrap();
        let ready: serde_json::Value = serde_json::from_slice(&ready_bytes).unwrap();
        let manifest = checkpoints::manifest(&ready).unwrap();
        assert_eq!(manifest.step, 1000);
        assert!(!manifest.is_legacy());
        let paths: Vec<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "work/train/checkpoints/latest.txt",
                "work/train/checkpoints/step_0001000.pt",
                "work/train/config.yaml",
                "work/train/metrics.jsonl",
            ]
        );

        // Training continues appending metrics.jsonl and overwriting latest.txt!
        // Staged snapshots ensure `ml_exp_io::checkpoints::verify` STILL passes!
        fs::write(ckpt_dir.join("latest.txt"), b"step_0002000.pt\n").unwrap();
        fs::write(
            temp.path().join("work/train/metrics.jsonl"),
            b"{\"step\":1000,\"loss\":2.9}\n{\"step\":1010,\"loss\":2.8}\n",
        )
        .unwrap();
        let state_root = Directory::open(temp.path(), false).unwrap();
        ml_exp_io::checkpoints::verify(&state_root, &manifest, true).unwrap();

        // Training files remain writable (never chmod 0400/0500 in place).
        assert_ne!(
            fs::metadata(&ckpt_dir).unwrap().permissions().mode() & 0o200,
            0
        );
        // Polling again with no new file does not republish.
        assert!(!scanner.poll(temp.path(), Some("work/train/checkpoints/step_*.pt"), false));
    }

    #[test]
    fn async_queue_registers_checkpoint_off_thread() {
        let temp = tempfile::tempdir().unwrap();
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let ckpt_dir = temp.path().join("work/train/checkpoints");
        fs::create_dir_all(&ckpt_dir).unwrap();
        fs::write(ckpt_dir.join("step_0005000.pt"), b"weights-5000").unwrap();
        fs::write(ckpt_dir.join("latest.txt"), b"step_0005000.pt\n").unwrap();

        enqueue_async(
            temp.path(),
            &RegisterRequest {
                step: 5000,
                paths: vec!["work/train/checkpoints/step_0005000.pt".into()],
                include_companions: true,
            },
        )
        .unwrap();

        let mut scanner = Scanner::new(Duration::ZERO);
        assert!(scanner.poll(temp.path(), None, false));
        let ready: serde_json::Value =
            serde_json::from_slice(&fs::read(temp.path().join("checkpoint.ready.json")).unwrap())
                .unwrap();
        let manifest = checkpoints::manifest(&ready).unwrap();
        assert_eq!(manifest.step, 5000);
        assert_eq!(manifest.files.len(), 2);
    }
}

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

mod scanner;
mod staging;
pub use scanner::{Scanner, enqueue_async, scan_final};
use staging::discover_companions;
pub use staging::{cleanup_staging, publish_checkpoint};
pub(crate) use staging::{matches_record, scan_slurm};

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

#[cfg(test)]
mod tests;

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
pub use staging::cleanup_staging;
pub(crate) use staging::{
    HashOutcome, hash_stable_file, matches_record, remove_readonly_tree, scan_slurm,
};
use staging::{Outcome, discover_companions, publish_checkpoint};

/// In `$STATE_DIR` while files that should be registered are not, with the reason. The
/// exchange then reports a checkpoint problem, and the server keeps `state/`.
pub(crate) const UNREGISTERED: &str = ".checkpoint-unregistered";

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
impl Fingerprint {
    const EMPTY: Self = Self {
        file_count: 0,
        total_bytes: 0,
        max_mtime_sec: i64::MIN,
        max_mtime_nsec: i64::MIN,
    };
    fn add(&mut self, meta: &fs::Metadata) {
        self.file_count += 1;
        self.total_bytes = self.total_bytes.saturating_add(meta.len());
        (self.max_mtime_sec, self.max_mtime_nsec) =
            (self.max_mtime_sec, self.max_mtime_nsec).max((meta.mtime(), meta.mtime_nsec()));
    }
}

/// The files of one checkpoint, or why it can never be registered as it lies there.
type Primary = Result<Vec<String>, String>;

#[derive(Clone, Debug)]
struct Candidate {
    rel_path: String,
    step: Option<u64>,
    is_dir: bool,
    fingerprint: Fingerprint,
    files: Primary,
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
    name.starts_with('.') || is_temp(name)
}

/// An unfinished file, or what a filesystem or this worker keeps of a removed one.
fn is_temp(name: &str) -> bool {
    if name.is_empty()
        || name.ends_with('~')
        || name.starts_with(".nfs")
        || name.starts_with(".ml-exp")
    {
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
    ml_exp_core::checkpoints::is_companion(name)
}

/// The step of a match, from its own name, else from the directory that the only wildcard
/// of the glob stands for, as in `checkpoint-*/model.pt`. Other globs can find several files
/// in one such directory. Each of them is a checkpoint, so each needs a number of its own.
fn step_of(pattern: &str, rel_path: &str) -> Option<u64> {
    let leaf = rel_path.rsplit('/').next()?;
    let stem = Path::new(leaf)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(leaf);
    let mut wild = pattern
        .rsplit('/')
        .enumerate()
        .filter(|(_, part)| part.contains(['*', '?']));
    let only = match (wild.next(), wild.next()) {
        (Some((place, part)), None) if part != "**" => rel_path.rsplit('/').nth(place),
        _ => None,
    };
    step_in_name(stem).or_else(|| step_in_directory(only?))
}

/// `checkpoint-500` and `iter_0001000` name a step. `seed42` and `0` do not say what they
/// count.
fn step_in_directory(name: &str) -> Option<u64> {
    let lower = name.to_ascii_lowercase();
    let word = lower.trim_end_matches(|c: char| c.is_ascii_digit());
    let number = &lower[word.len()..];
    let word = word.trim_end_matches(['_', '-', '=']);
    let names_step = ["step", "checkpoint", "ckpt", "epoch", "iter", "iteration"]
        .iter()
        .any(|unit| word.ends_with(unit));
    number.parse().ok().filter(|_| names_step)
}

fn step_in_name(name: &str) -> Option<u64> {
    let lower = name.to_ascii_lowercase();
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
    if best_step.is_some() {
        return best_step;
    }
    // Otherwise use the last contiguous digit group.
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
    last_num
}

/// The next match to register. A step in the name comes first, the highest before all
/// others, so the latest weights never wait. Files without a number get rising steps,
/// so there the oldest file comes first.
fn next_match(waiting: &[Candidate]) -> Option<usize> {
    let age = |c: &Candidate| {
        let print = &c.fingerprint;
        (
            print.max_mtime_sec,
            print.max_mtime_nsec,
            c.rel_path.clone(),
        )
    };
    let numbered = waiting
        .iter()
        .enumerate()
        .filter_map(|(index, c)| Some((c.step?, age(c), index)))
        .max();
    match numbered {
        Some((_, _, index)) => Some(index),
        None => (0..waiting.len()).min_by_key(|index| age(&waiting[*index])),
    }
}

/// Whether a registered file is this match, or lies in this matched directory.
fn is_registered(registered: &BTreeSet<String>, rel_path: &str) -> bool {
    let inside = format!("{rel_path}/");
    registered.contains(rel_path)
        || registered
            .range(inside.clone()..)
            .next()
            .is_some_and(|path| path.starts_with(&inside))
}

/// Every regular file below one directory. A checkpoint without one of its files looks
/// whole and cannot be loaded, so a file that the list cannot name refuses all of it.
fn list_directory(
    base: &Path,
    rel_dir: &str,
    budget: &mut usize,
) -> io::Result<(Fingerprint, Primary)> {
    fn walk(
        base: &Path,
        cur: &Path,
        depth: usize,
        budget: &mut usize,
        print: &mut Fingerprint,
        files: &mut Vec<String>,
    ) -> io::Result<Option<String>> {
        let mut refused = None;
        for entry in fs::read_dir(cur)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if is_temp(&name) || name == "checkpoint.ready.json" {
                continue;
            }
            let path = entry.path();
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error),
            };
            if !meta.is_dir() && !meta.is_file() {
                continue;
            }
            let rel = path.strip_prefix(base).unwrap_or(&path);
            *budget += 1;
            if depth > MAX_WALK_DEPTH
                || *budget > MAX_WALK_ENTRIES
                || files.len() >= checkpoints::MAX_FILES
            {
                return Ok(Some(format!(
                    "it has too many files or directories, at {}",
                    rel.display()
                )));
            }
            if meta.is_dir() && !name.starts_with('.') {
                let below = walk(base, &path, depth + 1, budget, print, files)?;
                refused = refused.or(below);
                continue;
            }
            print.add(&meta);
            match rel.to_str() {
                Some(rel) if meta.is_file() && checkpoints::safe_relative_path(rel).is_ok() => {
                    files.push(rel.to_owned());
                }
                _ if refused.is_none() => {
                    refused = Some(format!(
                        "it holds the hidden or unsupported name {}",
                        rel.display()
                    ));
                }
                _ => {}
            }
        }
        Ok(refused)
    }
    let mut print = Fingerprint::EMPTY;
    let mut files = Vec::new();
    let refused = walk(base, &base.join(rel_dir), 0, budget, &mut print, &mut files)?;
    files.sort();
    Ok((print, refused.map_or(Ok(files), Err)))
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
                    let mut fingerprint = Fingerprint::EMPTY;
                    fingerprint.add(&meta);
                    let files = match checkpoints::safe_relative_path(rel) {
                        Ok(_) => Ok(vec![rel.to_owned()]),
                        Err(_) => Err("a file here needs its own directory, as in \
                                       checkpoints/GENERATION/FILE"
                            .into()),
                    };
                    out.push(Candidate {
                        rel_path: rel.to_owned(),
                        step: step_of(pattern, rel),
                        is_dir: false,
                        fingerprint,
                        files,
                    });
                }
            } else if meta.is_dir() {
                if glob_matches(pattern, rel) {
                    let (fingerprint, files) = match list_directory(base, rel, budget) {
                        Ok(listed) => listed,
                        Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                        Err(error) => (Fingerprint::EMPTY, Err(error.to_string())),
                    };
                    if fingerprint.total_bytes > 0 || files.is_err() {
                        out.push(Candidate {
                            rel_path: rel.to_owned(),
                            step: step_of(pattern, rel),
                            is_dir: true,
                            fingerprint,
                            files,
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

#[cfg(test)]
mod tests;

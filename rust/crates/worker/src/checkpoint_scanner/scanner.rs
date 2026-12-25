//! The background scanner.
use super::*;
use crate::cloud_exchange::{self, Marker};
use ml_exp_core::checkpoints::FileRecord;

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

/// What the current ready marker was written for.
enum Marked {
    Request(PathBuf),
    Match(String, Fingerprint),
}

/// Background sidecar scanner state kept across polls in `beside_training`, and by the
/// scans after training. One ready marker names one checkpoint, so every poll publishes at
/// most one, and [`Scanner::free`] says when the marker may be replaced.
pub struct Scanner {
    pub(super) observed: BTreeMap<String, (Fingerprint, Instant)>,
    pub(super) published: BTreeSet<(String, Fingerprint)>,
    pub(super) next_fallback_step: u64,
    pub(super) settle_window: Duration,
    marked: Option<Marked>,
    /// Matches that can never be registered as they are, and why.
    refused: BTreeMap<(String, Fingerprint), String>,
    /// The same for a request of `checkpoint-register`.
    refused_request: Option<String>,
    /// Files that an earlier process registered. None until the server has named them.
    registered: Option<BTreeSet<String>>,
    /// The same files with their size and hash, one record for each checkpoint they are in.
    contents: Vec<FileRecord>,
    /// The last scan left matches that are not registered, or not known to be.
    waiting: bool,
    newest_only: bool,
    /// When training started. Older files came with the state of an earlier Attempt.
    since: Option<(i64, i64)>,
    /// The latest checkpoint is named, so only files of this training count from now on.
    rest: bool,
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
            marked: None,
            refused: BTreeMap::new(),
            refused_request: None,
            registered: Some(BTreeSet::new()),
            contents: Vec::new(),
            waiting: false,
            newest_only: false,
            since: None,
            rest: false,
        }
    }

    /// A scanner for a process that did not watch the training. Its first scan names only
    /// the latest step. The others wait for [`Scanner::know_registered`]. When only the
    /// newest one counts, they do not matter.
    pub fn after_restart(newest_only: bool) -> Self {
        Self {
            registered: None,
            newest_only,
            ..Self::new(Duration::ZERO)
        }
    }

    /// Whether matches wait for the list of what is registered.
    pub fn needs_registered(&self) -> bool {
        self.waiting && self.registered.is_none()
    }

    /// Whether another scan could still find something to register.
    pub fn may_find_more(&self) -> bool {
        self.waiting || self.registered.is_some()
    }

    /// Whether everything that the last scan found is registered.
    pub fn is_complete(&self) -> bool {
        !self.waiting && self.refused.is_empty() && self.refused_request.is_none()
    }

    fn is_own(&self, print: &Fingerprint) -> bool {
        self.since
            .is_none_or(|since| (print.max_mtime_sec, print.max_mtime_nsec) >= since)
    }

    pub fn know_registered(&mut self, files: Vec<FileRecord>, highest_step: u64) {
        self.registered = Some(files.iter().map(|file| file.path.clone()).collect());
        self.contents = files;
        self.next_fallback_step = self.next_fallback_step.max(highest_step.saturating_add(1));
    }

    /// Whether an earlier process registered this match. One step is one checkpoint, so with
    /// a step the path says it. A file such as `last.pt` is written again for every save,
    /// so there the bytes do.
    fn is_known(&self, state_dir: &Path, cand: &Candidate) -> bool {
        let named = self
            .registered
            .as_ref()
            .is_some_and(|paths| is_registered(paths, &cand.rel_path));
        if !named || cand.step.is_some() {
            return named;
        }
        let (Ok(root), Ok(files)) = (Directory::open(state_dir, false), &cand.files) else {
            return false;
        };
        files
            .iter()
            .all(|path| match hash_stable_file(&root, path) {
                Ok(HashOutcome::Stable { bytes, sha256 }) => self.contents.contains(&FileRecord {
                    path: path.clone(),
                    bytes,
                    sha256,
                }),
                _ => false,
            })
    }

    /// Whether the ready marker may name another checkpoint: `marker` tells what became of
    /// the current one, and this keeps the answer.
    pub fn free(&mut self, marker: impl FnOnce() -> Marker) -> bool {
        let Some(marked) = self.marked.take() else {
            return true;
        };
        let failed = match marker() {
            Marker::Unsent => {
                self.marked = Some(marked);
                return false;
            }
            Marker::Sent => false,
            Marker::Failed => true,
        };
        let why = "its files did not verify".to_owned();
        match marked {
            Marked::Request(file) => {
                let _ = fs::remove_file(file);
                if failed {
                    self.refused_request = Some(format!("a requested checkpoint: {why}"));
                }
            }
            Marked::Match(path, print) if failed => self.refuse((path, print), why),
            Marked::Match(path, print) => {
                self.published.insert((path, print));
            }
        }
        true
    }

    /// Publish the next checkpoint: a queued registration, else a match of `checkpoint_glob`.
    /// Returns `true` if a new `checkpoint.ready.json` was published.
    pub fn poll(&mut self, state_dir: &Path, glob: Option<&str>, final_pass: bool) -> bool {
        self.waiting = false;
        let published = self.drain_queue(state_dir, glob, final_pass)
            || glob.is_some_and(|pattern| self.scan_glob(state_dir, pattern, final_pass));
        self.note(state_dir);
        published
    }

    fn drain_queue(&mut self, state_dir: &Path, glob: Option<&str>, final_pass: bool) -> bool {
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
        let count = files.len();
        for (index, file_path) in files.into_iter().enumerate() {
            let Ok(bytes) = fs::read(&file_path) else {
                continue;
            };
            let outcome = serde_json::from_slice::<RegisterRequest>(&bytes)
                .map_err(io::Error::from)
                .and_then(|request| publish_request(state_dir, &request, glob));
            match outcome {
                Ok(Outcome::Ready(step)) => {
                    self.next_fallback_step = self.next_fallback_step.max(step.saturating_add(1));
                    self.marked = Some(Marked::Request(file_path));
                    // The requests behind this one, the matches of the glob, and after a
                    // restart everything until the server has named what it has.
                    self.waiting = final_pass
                        && (index + 1 < count || glob.is_some() || self.registered.is_none());
                    return true;
                }
                Ok(Outcome::Later) => {
                    eprintln!("ML_EXPD_CHECKPOINT_SCAN=REQUEST_DROPPED its files changed");
                }
                Ok(Outcome::Never(why)) => {
                    eprintln!("ML_EXPD_CHECKPOINT_SCAN=NOT_REGISTERED {why}");
                    self.refused_request = Some(why);
                }
                Err(err) => eprintln!("ML_EXPD_CHECKPOINT_SCAN=REQUEST_DROPPED {err}"),
            }
            let _ = fs::remove_file(&file_path);
        }
        false
    }

    pub(super) fn scan_glob(&mut self, state_dir: &Path, pattern: &str, final_pass: bool) -> bool {
        let candidates = discover_candidates(state_dir, pattern);
        let current: BTreeMap<&str, &Fingerprint> = candidates
            .iter()
            .map(|c| (c.rel_path.as_str(), &c.fingerprint))
            .collect();
        self.observed
            .retain(|path, _| current.contains_key(path.as_str()));
        self.refused
            .retain(|(path, print), _| current.get(path.as_str()) == Some(&print));

        let now = Instant::now();
        let mut ready = Vec::new();
        for cand in candidates {
            if self.rest && !self.is_own(&cand.fingerprint) {
                continue;
            }
            let key = (cand.rel_path.clone(), cand.fingerprint.clone());
            let marked = matches!(&self.marked, Some(Marked::Match(path, print))
                if *path == key.0 && *print == key.1);
            if marked || self.published.contains(&key) || self.refused.contains_key(&key) {
                continue;
            }
            if self.is_known(state_dir, &cand) {
                self.published.insert(key);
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
                match cand.files.as_ref().err().cloned() {
                    Some(why) => self.refuse(key, why),
                    None => ready.push(cand),
                }
            }
        }
        // Without the list from the server, a name without a step can be a checkpoint that
        // is registered already.
        let mut unsure = self.registered.is_none();
        let mut published = false;
        let mut failed = false;
        while let Some(index) = next_match(&ready) {
            let chosen = ready.swap_remove(index);
            if unsure && chosen.step.is_none() {
                failed = true;
                break;
            }
            unsure = false;
            match self.publish_match(state_dir, pattern, &chosen) {
                Outcome::Ready(step) => {
                    self.marked = Some(Marked::Match(chosen.rel_path, chosen.fingerprint));
                    self.next_fallback_step = self.next_fallback_step.max(step.saturating_add(1));
                    published = true;
                    break;
                }
                Outcome::Never(why) => self.refuse((chosen.rel_path, chosen.fingerprint), why),
                Outcome::Later => {
                    failed = true;
                    if !final_pass {
                        break;
                    }
                }
            }
        }
        let left = !self.newest_only && ready.iter().any(|c| self.is_own(&c.fingerprint));
        self.waiting = final_pass && (failed || left);
        published
    }

    fn publish_match(&self, state_dir: &Path, pattern: &str, chosen: &Candidate) -> Outcome<u64> {
        let Ok(primary) = &chosen.files else {
            return Outcome::Later;
        };
        let step = chosen.step.unwrap_or(self.next_fallback_step);
        let is_legacy = primary.iter().all(|p| p.starts_with("checkpoints/"));
        let companions = if !is_legacy {
            discover_companions(state_dir, primary, Some(pattern))
        } else {
            Vec::new()
        };
        publish_checkpoint(state_dir, step, primary, &companions).unwrap_or_else(|err| {
            eprintln!("ML_EXPD_CHECKPOINT_SCAN=DEFERRED {err}");
            Outcome::Later
        })
    }

    fn refuse(&mut self, key: (String, Fingerprint), why: String) {
        let why = format!("{}: {why}", key.0);
        eprintln!("ML_EXPD_CHECKPOINT_SCAN=NOT_REGISTERED {why}");
        self.refused.insert(key, why);
    }

    /// Keep [`UNREGISTERED`] in step with what this scanner knows.
    fn note(&self, state_dir: &Path) {
        let why = self
            .refused
            .values()
            .chain(&self.refused_request)
            .map(String::as_str)
            .next()
            .or(self
                .waiting
                .then_some("not every checkpoint is registered yet"));
        let Ok(root) = Directory::open(state_dir, false) else {
            return;
        };
        let name = OsStr::new(UNREGISTERED);
        let noted = root.read_whole(name).ok();
        let kept = match why {
            Some(why) if noted.as_deref() != Some(why.as_bytes()) => {
                root.replace_regular(name, why.as_bytes())
            }
            None if noted.is_some() => root.remove_staged_regular(name),
            _ => Ok(()),
        };
        if let Err(err) = kept {
            eprintln!("ML_EXPD_CHECKPOINT_SCAN=NOTE_FAILED {err}");
        }
    }
}

fn publish_request(
    state_dir: &Path,
    request: &RegisterRequest,
    glob: Option<&str>,
) -> io::Result<Outcome<u64>> {
    let mut primary = Vec::new();
    for rel in &request.paths {
        if !state_dir.join(rel).is_dir() {
            primary.push(rel.clone());
            continue;
        }
        match list_directory(state_dir, rel, &mut 0)?.1 {
            Ok(files) => primary.extend(files),
            Err(why) => return Ok(Outcome::Never(format!("{rel}: {why}"))),
        }
    }
    primary.sort();
    primary.dedup();
    let is_legacy = primary.iter().all(|p| p.starts_with("checkpoints/"));
    let companions = if !is_legacy && request.include_companions {
        discover_companions(state_dir, &primary, glob)
    } else {
        Vec::new()
    };
    publish_checkpoint(state_dir, request.step, &primary, &companions)
}

/// The first scan after training. Its checkpoint goes out with the end of the Run, so a
/// marker that the server does not have yet gives way, and is written again later.
pub fn scan_final(package: &Package, scanner: &mut Scanner) -> bool {
    let Some(context) = &package.checkpoint_context else {
        return false;
    };
    let state_dir = Path::new(&context.state_root);
    if !state_dir.is_dir() {
        return false;
    }
    if !scanner.free(|| cloud_exchange::marker(package)) {
        scanner.marked = None;
    }
    // The worker writes the SDK right before it starts the training. Without one, no
    // training wrote these files.
    let sdk = package.config.attempt_root.join("python-sdk/ml_exp.py");
    scanner.since =
        Some(fs::metadata(sdk).map_or((i64::MAX, 0), |meta| (meta.mtime(), meta.mtime_nsec())));
    let published = scanner.poll(state_dir, package.checkpoint_glob.as_deref(), true);
    scanner.rest = true;
    published
}

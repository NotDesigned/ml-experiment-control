//! The background scanner.
use super::*;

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
    pub(super) observed: BTreeMap<String, (Fingerprint, Instant)>,
    pub(super) published: BTreeSet<(String, Fingerprint)>,
    pub(super) next_fallback_step: u64,
    pub(super) settle_window: Duration,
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

    pub(super) fn drain_queue(&mut self, state_dir: &Path, glob: Option<&str>) -> bool {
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

    pub(super) fn scan_glob(&mut self, state_dir: &Path, pattern: &str, final_pass: bool) -> bool {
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

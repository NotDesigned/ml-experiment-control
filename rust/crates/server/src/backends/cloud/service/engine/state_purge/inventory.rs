//! The storage inventory and the background purger.
use super::*;

impl Service {
    /// Summarize backend `state/` storage status across Projects and Attempts from
    /// local server evidence (zero scheduler calls): distinguishes `ACTIVE`, `LIVE`
    /// (ended, still occupying shared storage), `PURGE_PENDING` (with retry count),
    /// and `PURGED`, along with worker-reported `state_bytes`, pins, and `checkpoint_glob`.
    pub fn storage_inventory(
        &self,
        project_filter: Option<&str>,
        live_only: bool,
    ) -> cloud::Result<Value> {
        if let Some(p) = project_filter {
            ml_exp_core::identity::validate_id(p).map_err(why!(cloud::Error::configuration()))?;
        }
        #[derive(Default)]
        struct ProjStats {
            total: u64,
            active: u64,
            live: u64,
            purge_pending: u64,
            purged: u64,
            pinned: u64,
            known_state_bytes: u64,
        }
        let registry = crate::checkpoints::Store::open_existing(&self.settings.registry_root).ok();
        let mut by_project: BTreeMap<String, ProjStats> = BTreeMap::new();
        let mut attempts: Vec<Value> = Vec::new();
        for name in self.slots.entry_names().map_err(io)? {
            let Some(slot_name) = name.to_str() else {
                continue;
            };
            if !super::super::super::observer::preparation_slot(slot_name) {
                continue;
            }
            let Some(meta) = self.load_slot_meta(slot_name) else {
                continue;
            };
            if project_filter.is_some_and(|filter| meta.project != filter) {
                continue;
            }
            // Keep inventory ownership checks separate from pinned-state admission.
            if Self::attempt_slot(&meta.project, &meta.run_id, &meta.attempt_id)
                .ok()
                .as_deref()
                != Some(slot_name)
            {
                continue;
            }
            let (state_storage, purge_attempts, purged_at, purge_submitted_at, purge_waiting_since) =
                if let Some((att, comp, sub)) = meta.purged {
                    ("PURGED", att, comp, sub, None)
                } else {
                    match self.read_purge_raw(slot_name) {
                        Some(p) if p.completed_at.is_some() || p.receipt.is_some() => {
                            self.cache_purged(
                                slot_name,
                                p.job_attempt,
                                p.completed_at.clone(),
                                p.submitted_at.clone(),
                            );
                            (
                                "PURGED",
                                p.job_attempt,
                                p.completed_at,
                                p.submitted_at,
                                None,
                            )
                        }
                        Some(p) if p.submitted_at.is_some() => (
                            "PURGE_PENDING",
                            p.job_attempt,
                            None,
                            p.submitted_at,
                            p.eligible_at,
                        ),
                        other => {
                            let waiting_since = other.and_then(|p| p.eligible_at);
                            let is_terminal = self
                                .outbox
                                .optional_status(&meta.job)
                                .ok()
                                .and_then(|s| ended(s).ok().flatten())
                                .is_some();
                            let label = if is_terminal { "LIVE" } else { "ACTIVE" };
                            (label, 0, None, None, waiting_since)
                        }
                    }
                };

            let outbox_status = if state_storage == "PURGED" {
                None
            } else {
                self.outbox.optional_status(&meta.job).ok().flatten()
            };
            let run_state = outbox_status
                .as_ref()
                .and_then(|s| s["observation"]["state"].as_str())
                .map(str::to_owned);
            let ended_at = outbox_status
                .as_ref()
                .and_then(|s| {
                    s["observation"]["ended_at"]
                        .as_str()
                        .or_else(|| s["observation"]["observed_at"].as_str())
                        .or_else(|| s["updated_at"].as_str())
                })
                .map(str::to_owned);
            let (state_bytes, state_files, worker_phase) = if state_storage == "PURGED" {
                (None, None, None)
            } else {
                let exchange_file = format!("{slot_name}.exchange.json");
                let raw = self
                    .slots
                    .entry_exists(OsStr::new(&exchange_file))
                    .ok()
                    .filter(|&ok| ok)
                    .and_then(|_| read(&self.slots, &exchange_file).ok());
                let worker = raw
                    .as_ref()
                    .and_then(|v| v.get("evidence"))
                    .and_then(|v| v.get("worker"));
                (
                    worker
                        .and_then(|w| w.get("state_bytes"))
                        .and_then(Value::as_u64),
                    worker
                        .and_then(|w| w.get("state_files"))
                        .and_then(Value::as_u64),
                    worker
                        .and_then(|w| w.get("phase"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                )
            };
            let keep_state = if state_storage == "PURGED" {
                false
            } else {
                self.keep_state_fast(slot_name, meta.manifest_keep_state)
            };

            let stats = by_project.entry(meta.project.clone()).or_default();
            stats.total += 1;
            match state_storage {
                "ACTIVE" => stats.active += 1,
                "LIVE" => stats.live += 1,
                "PURGE_PENDING" => stats.purge_pending += 1,
                "PURGED" => stats.purged += 1,
                _ => {}
            }
            if state_storage != "PURGED" {
                if keep_state {
                    stats.pinned += 1;
                }
                if let Some(bytes) = state_bytes {
                    stats.known_state_bytes = stats.known_state_bytes.saturating_add(bytes);
                }
            }

            if live_only && state_storage == "PURGED" {
                continue;
            }
            let prepared = self
                .saved_attempt(&meta.project, &meta.run_id, &meta.attempt_id)
                .ok()
                .flatten();
            let active_dependents = prepared
                .as_ref()
                .filter(|_| state_storage != "PURGED")
                .and_then(|prepared| self.active_mount_consumers(prepared).ok())
                .unwrap_or_default();
            let verified_archive_bytes = registry.as_ref().and_then(|store| {
                let context = self.checkpoint_context(prepared.as_ref()?).ok()?;
                if context.project != meta.project
                    || context.run_id != meta.run_id
                    || context.attempt_id != meta.attempt_id
                {
                    return None;
                }
                store.verified_archive_bytes(&context).ok().flatten()
            });
            attempts.push(json!({
                "project": meta.project,
                "verified_archive_bytes": verified_archive_bytes,
                "run_id": meta.run_id,
                "attempt_id": meta.attempt_id,
                "executor": meta.executor,
                "state_storage": state_storage,
                "run_state": run_state,
                "ended_at": ended_at,
                "state_bytes": state_bytes,
                "state_files": state_files,
                "worker_phase": worker_phase,
                "keep_state": keep_state,
                "checkpoint_glob": meta.checkpoint_glob,
                "active_dependents": active_dependents,
                "purge_attempts": purge_attempts,
                "purge_waiting_since": purge_waiting_since,
                "purge_submitted_at": purge_submitted_at,
                "purged_at": purged_at,
            }));
        }

        // Order attempts: LIVE first, then PURGE_PENDING, ACTIVE, PURGED; largest known bytes first.
        let rank = |s: &str| match s {
            "LIVE" => 0u8,
            "PURGE_PENDING" => 1,
            "ACTIVE" => 2,
            _ => 3,
        };
        attempts.sort_by(|a, b| {
            let ra = rank(a["state_storage"].as_str().unwrap_or(""));
            let rb = rank(b["state_storage"].as_str().unwrap_or(""));
            let ba = a["state_bytes"].as_u64().unwrap_or(0);
            let bb = b["state_bytes"].as_u64().unwrap_or(0);
            ra.cmp(&rb)
                .then_with(|| bb.cmp(&ba))
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
                .then_with(|| a["run_id"].as_str().cmp(&b["run_id"].as_str()))
                .then_with(|| a["attempt_id"].as_str().cmp(&b["attempt_id"].as_str()))
        });

        let mut projects: Vec<Value> = by_project
            .into_iter()
            .map(|(project, s)| {
                json!({
                    "project": project,
                    "total_attempts": s.total,
                    "active": s.active,
                    "live": s.live,
                    "purge_pending": s.purge_pending,
                    "purged": s.purged,
                    "pinned": s.pinned,
                    "known_state_bytes": s.known_state_bytes,
                })
            })
            .collect();
        projects.sort_by(|a, b| {
            let ua = a["live"].as_u64().unwrap_or(0) + a["purge_pending"].as_u64().unwrap_or(0);
            let ub = b["live"].as_u64().unwrap_or(0) + b["purge_pending"].as_u64().unwrap_or(0);
            ub.cmp(&ua)
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
        });

        Ok(json!({
            "projects": projects,
            "attempts": attempts,
            "archive": {
                "automatic_purge": self.archive.automatic_purge,
                "purge_delay_seconds": self.archive.purge_delay_seconds,
                "unfinished_purge_delay_seconds": self.archive.unfinished_purge_delay_seconds,
                "policy": self.archive.policy,
            }
        }))
    }

    /// One thread that looks for eligible Attempts, when the automatic purge is on. The
    /// leader lock is tried on every pass, so a second server takes over when the first
    /// stops, and only the holder purges.
    pub fn start_purger(self: Arc<Self>) -> Option<crate::background::Worker> {
        if !self.enabled || !self.archive.automatic_purge || !self.has_collectors() {
            return None;
        }
        crate::background::Worker::spawn("native-state-purge", move |stop| {
            let mut leader = None;
            let mut done = std::collections::BTreeSet::new();
            while !stop.requested() {
                // Also before the first pass: right after a start, readers come first.
                for _ in 0..PASS_SECONDS {
                    if !stop.pause() {
                        return;
                    }
                }
                if leader.is_none() {
                    leader = self
                        .directory
                        .lock(
                            OsStr::new(LEADER),
                            LockOptions {
                                create: true,
                                ..Default::default()
                            },
                        )
                        .ok();
                }
                if leader.is_some() {
                    if let Ok((now, _)) = crate::projects::transition_context() {
                        self.purge_pass(&now, &mut done);
                    }
                }
            }
        })
        .ok()
    }
}

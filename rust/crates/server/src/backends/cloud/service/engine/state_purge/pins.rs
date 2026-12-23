//! Checkpoint policy, pins and mounted consumers.
use super::*;

impl Service {
    /// Enforce server-configured checkpoint lifecycle governance at Run creation /
    /// preflight time so GPU training jobs cannot silently accumulate unbounded
    /// unarchived `state/` on shared storage.
    pub(in super::super) fn enforce_checkpoint_policy(
        &self,
        project: &str,
        request: &run::Create,
    ) -> cloud::Result<()> {
        let policy = &self.archive.policy;
        if !policy.enforce {
            return Ok(());
        }
        if policy.require_glob_for_keep_state
            && request.keep_state
            && request.checkpoint_glob.is_none()
        {
            return Err(cloud::Error {
                code: "CHECKPOINT_MANAGEMENT_REQUIRED".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        let is_agent_archive_off = request.checkpoint_archive
            == Some(ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::Off)
            && self
                .try_backend(&request.executor)
                .is_some_and(|b| b.adapter.profile.is_agent());
        let requires_mgmt = request.resources.gpus >= policy.min_gpus
            && request.walltime_seconds >= policy.min_walltime_seconds;
        if requires_mgmt
            && request.checkpoint_glob.is_none()
            && !request.no_checkpoints
            && !is_agent_archive_off
        {
            return Err(cloud::Error {
                code: "CHECKPOINT_MANAGEMENT_REQUIRED".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        if request.keep_state && policy.max_keep_state_per_project > 0 {
            let unpurged_pinned = self.count_unpurged_keep_state(project);
            if unpurged_pinned >= policy.max_keep_state_per_project {
                return Err(cloud::Error {
                    code: "KEEP_STATE_QUOTA_EXCEEDED".into(),
                    http_status: Some(422),
                    uncertain: false,
                });
            }
        }
        Ok(())
    }

    pub(super) fn load_slot_meta(&self, slot_name: &str) -> Option<CachedSlotMeta> {
        if let Some(cached) = self
            .storage_slot_cache
            .lock()
            .ok()
            .and_then(|guard| guard.get(slot_name).cloned())
        {
            return Some(cached);
        }
        let prepared = read(&self.slots, slot_name)
            .and_then(|v| serde_json::from_value::<Prepared>(v).map_err(io_json))
            .ok()?;
        let job = prepared.execution.job.clone();
        let checkpoint_glob = prepared
            .execution
            .package()
            .ok()
            .and_then(|p| p.checkpoint_glob);
        let manifest_keep_state = self
            .authority(&job.project, &job.run_id)
            .ok()
            .filter(|root| root.entry_exists(OsStr::new(&job.run_id)).unwrap_or(false))
            .and_then(|root| root.child(OsStr::new(&job.run_id), false).ok())
            .and_then(|dir| read(&dir, "manifest.json").ok())
            .is_some_and(|m| m["native_cloud"]["keep_state"] == true);
        let purged = self.read_purge_raw(slot_name).and_then(|p| {
            (p.completed_at.is_some() || p.receipt.is_some()).then_some((
                p.job_attempt,
                p.completed_at,
                p.submitted_at,
            ))
        });
        let meta = CachedSlotMeta {
            project: job.project.clone(),
            run_id: job.run_id.clone(),
            attempt_id: job.attempt_id.clone(),
            executor: prepared.execution.backend_id,
            checkpoint_glob,
            manifest_keep_state,
            job,
            purged,
        };
        if let Ok(mut guard) = self.storage_slot_cache.lock() {
            guard.insert(slot_name.to_owned(), meta.clone());
        }
        Some(meta)
    }

    pub(super) fn read_purge_raw(&self, slot_name: &str) -> Option<Purge> {
        let purge_file = format!("{slot_name}.state-purge.json");
        if !self.slots.entry_exists(OsStr::new(&purge_file)).ok()? {
            return None;
        }
        serde_json::from_value(read(&self.slots, &purge_file).ok()?).ok()
    }

    pub(super) fn cache_purged(
        &self,
        slot_name: &str,
        attempts: u32,
        completed_at: Option<String>,
        submitted_at: Option<String>,
    ) {
        let Ok(mut guard) = self.storage_slot_cache.lock() else {
            return;
        };
        if let Some(entry) = guard.get_mut(slot_name) {
            entry.purged = Some((attempts, completed_at, submitted_at));
        }
    }

    pub(super) fn keep_state_fast(&self, slot_name: &str, manifest_keep_state: bool) -> bool {
        let override_file = format!("{slot_name}.keep-state.json");
        if self
            .slots
            .entry_exists(OsStr::new(&override_file))
            .unwrap_or(false)
        {
            return read(&self.slots, &override_file)
                .ok()
                .is_some_and(|v| v["keep_state"] == true);
        }
        manifest_keep_state
    }

    pub(super) fn active_mount_consumers_for(&self, slot_name: &str, project: &str) -> Vec<String> {
        let pin_file = format!("{slot_name}.mounted-by.json");
        if !self
            .slots
            .entry_exists(OsStr::new(&pin_file))
            .unwrap_or(false)
        {
            return Vec::new();
        }
        let Ok(raw) = read(&self.slots, &pin_file) else {
            return Vec::new();
        };
        let consumers: Vec<String> =
            serde_json::from_value(raw["consumers"].clone()).unwrap_or_default();
        let mut active = Vec::new();
        for entry in consumers {
            let (c_proj, c_run) = match entry.split_once('/') {
                Some((p, r)) => (p, r),
                None => (project, entry.as_str()),
            };
            let Ok(Some(consumer_prepared)) = self.saved(c_proj, c_run) else {
                continue;
            };
            if self
                .outbox
                .optional_status(&consumer_prepared.execution.job)
                .ok()
                .and_then(|s| ended(s).ok().flatten())
                .is_none()
            {
                active.push(entry);
            }
        }
        active
    }

    pub(super) fn count_unpurged_keep_state(&self, project: &str) -> u32 {
        let Ok(names) = self.slots.entry_names() else {
            return 0;
        };
        let mut count = 0u32;
        for name in names {
            let Some(slot_name) = name.to_str() else {
                continue;
            };
            if !super::super::super::observer::preparation_slot(slot_name) {
                continue;
            }
            let Some(meta) = self.load_slot_meta(slot_name) else {
                continue;
            };
            if meta.project != project || meta.purged.is_some() {
                continue;
            }
            if let Some(p) = self
                .read_purge_raw(slot_name)
                .filter(|p| p.completed_at.is_some() || p.receipt.is_some())
            {
                self.cache_purged(slot_name, p.job_attempt, p.completed_at, p.submitted_at);
                continue;
            }
            if self.keep_state_fast(slot_name, meta.manifest_keep_state) {
                count = count.saturating_add(1);
            }
        }
        count
    }
}

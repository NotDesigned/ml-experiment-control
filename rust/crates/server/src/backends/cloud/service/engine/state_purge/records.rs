//! Saved purge, pin and synchronization records.
use super::*;

impl Service {
    pub fn set_keep_state(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        keep_state: bool,
        now: &str,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        self.require_live(project, run)?;
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or_else(missing)?;
        let _lock = self.lock("state_purge.set_keep_state")?;
        let name = Self::keep_state_name(&prepared)?;
        let payload = json!({
            "project": project,
            "run_id": run,
            "attempt_id": attempt,
            "keep_state": keep_state,
            "updated_at": now,
        });
        self.slots
            .replace_regular(OsStr::new(&name), &encode(&payload)?)
            .map_err(io)?;
        Ok(payload)
    }

    pub(super) fn syncs_saved(&self, prepared: &Prepared) -> cloud::Result<Syncs> {
        let name = Self::syncs_name(prepared)?;
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(Syncs::default());
        }
        let saved: Syncs = serde_json::from_value(read(&self.slots, &name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        let parent = &prepared.execution.job;
        if saved.jobs.iter().any(|job| {
            job.project != parent.project
                || job.attempt_id != parent.attempt_id
                || !job.run_id.starts_with("sync-")
        }) {
            return Err(cloud::Error::evidence());
        }
        Ok(saved)
    }

    pub(super) fn syncs_save(&self, prepared: &Prepared, saved: &Syncs) -> cloud::Result<()> {
        self.slots
            .replace_regular(OsStr::new(&Self::syncs_name(prepared)?), &encode(saved)?)
            .map_err(io)
    }

    /// Kept before a sync job is asked for, under the service lock, so a purge can see
    /// every sync of the Attempt.
    pub(in super::super) fn record_sync_job(
        &self,
        prepared: &Prepared,
        job: &Job,
    ) -> cloud::Result<()> {
        let mut saved = self.syncs_saved(prepared)?;
        if !saved.jobs.contains(job) {
            saved.jobs.push(job.clone());
            self.syncs_save(prepared, &saved)?;
        }
        Ok(())
    }

    /// Called under the artifact lock. Recheck the evidence behind the saved
    /// report, including any checkpoints registered since it was accepted.
    pub(in super::super) fn unfinished_artifact_sync(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<bool> {
        if self
            .syncs_saved(prepared)?
            .unfinished_delivered_at
            .is_none()
        {
            return Ok(false);
        }
        Ok(accepts_unfinished_sync(
            ended(self.outbox.optional_status(&prepared.execution.job)?)?.is_some(),
            self.archive_rows(prepared)?
                .iter()
                .all(|(_, receipt)| receipt.is_some()),
        ))
    }

    /// A sync of an Attempt whose worker never reported its end delivered the current
    /// state and has a verified copy of every checkpoint. Kept only after training ended.
    pub(in super::super) fn record_unfinished_sync(
        &self,
        prepared: &Prepared,
        now: &str,
    ) -> cloud::Result<Value> {
        let _lock = self.lock("state_purge.record_unfinished_sync")?;
        let terminal = ended(self.outbox.optional_status(&prepared.execution.job)?)?.is_some();
        let archived = self
            .archive_rows(prepared)?
            .iter()
            .all(|(_, receipt)| receipt.is_some());
        if !accepts_unfinished_sync(terminal, archived) {
            return Ok(json!({"recorded": false}));
        }
        let mut saved = self.syncs_saved(prepared)?;
        saved.unfinished_delivered_at = Some(now.into());
        self.syncs_save(prepared, &saved)?;
        Ok(json!({"recorded": true}))
    }

    pub(in super::super) fn purge_saved(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<Option<Purge>> {
        let name = Self::purge_name(prepared)?;
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(None);
        }
        let saved: Purge = serde_json::from_value(read(&self.slots, &name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        if saved.contract != CONTRACT
            || saved.plan != self.purge_plan(prepared)?
            || saved.plan.config != package.config
            || saved
                .receipt
                .as_ref()
                .is_some_and(|r| saved.plan.receipt().ok().as_ref() != Some(r))
        {
            return Err(cloud::Error::evidence());
        }
        Ok(Some(saved))
    }

    pub(super) fn purge_save(&self, prepared: &Prepared, saved: &Purge) -> cloud::Result<()> {
        self.slots
            .replace_regular(OsStr::new(&Self::purge_name(prepared)?), &encode(saved)?)
            .map_err(why!(cloud::Error {
                code: "STATE_PURGE_COMMIT_UNCERTAIN".into(),
                http_status: None,
                uncertain: true,
            }))
    }

    pub(super) fn purge_plan(&self, prepared: &Prepared) -> cloud::Result<Plan> {
        let job = &prepared.execution.job;
        let request =
            canonical::digest(&json!([CONTRACT, job.project, job.run_id, job.attempt_id]))
                .map_err(why!(cloud::Error::evidence()))?;
        let plan = Plan {
            contract: "native-storage-maintenance.v1".into(),
            config: prepared
                .execution
                .package()
                .map_err(why!(cloud::Error::evidence()))?
                .config,
            selection: Selection::State,
            request_id: request[..32].into(),
        };
        plan.validate().map_err(why!(cloud::Error::evidence()))?;
        Ok(plan)
    }

    pub(super) fn purge_job_state(
        &self,
        prepared: &Prepared,
        saved: &Purge,
    ) -> cloud::Result<Option<Value>> {
        if let Some(backend) = self.try_backend(&prepared.execution.backend_id) {
            if backend.collector.is_none() && backend.adapter.profile.is_agent() {
                let exec_id = Self::agent_maintenance_exec_id(&saved.plan, saved.job_attempt)?;
                return Ok(self.agent_broker.get_exec(&exec_id, 100).and_then(|v| {
                    let st = v["state"].as_str()?;
                    let mapped = match st {
                        "SUCCEEDED" => "SUCCEEDED",
                        "FAILED" => "FAILED",
                        "CANCELLED" => "CANCELLED",
                        "TIMEOUT" => "TIMEOUT",
                        _ => return None,
                    };
                    Some(json!({
                        "handle": {"job_id": exec_id},
                        "observation": {
                            "job_id": exec_id,
                            "provider_state": st,
                            "state": mapped,
                            "queue": Value::Null,
                        },
                        "diagnostic": Value::Null,
                    }))
                }));
            }
        }
        self.sync_outbox.optional_status(&self.maintenance_job(
            &prepared.execution,
            &saved.plan,
            saved.job_attempt,
        )?)
    }

    pub(super) fn is_offline_ephemeral_agent(&self, backend_id: &str) -> bool {
        let Some(backend) = self.try_backend(backend_id) else {
            return false;
        };
        match backend.adapter.profile {
            crate::backends::cloud::adapter::Profile::Agent(ref p) if p.ephemeral => {
                !self.agent_broker.exec_online_status(backend_id).0
            }
            _ => false,
        }
    }

    pub(super) fn is_offline_persistent_agent(&self, backend_id: &str) -> bool {
        let Some(backend) = self.try_backend(backend_id) else {
            return false;
        };
        if backend.collector.is_some() {
            return false;
        }
        match backend.adapter.profile {
            crate::backends::cloud::adapter::Profile::Agent(ref p) if !p.ephemeral => {
                let (any_online, any_exec) = self.agent_broker.exec_online_status(backend_id);
                !any_online || !any_exec
            }
            _ => false,
        }
    }

    pub(super) fn complete_ephemeral_purge(
        &self,
        prepared: &Prepared,
        mut record: Purge,
        now: &str,
    ) -> cloud::Result<()> {
        let receipt = record
            .plan
            .receipt()
            .map_err(why!(cloud::Error::evidence()))?;
        record.eligible_at.get_or_insert_with(|| now.into());
        record.submitted_at.get_or_insert_with(|| now.into());
        record.receipt = Some(receipt);
        record.completed_at = Some(now.into());
        self.purge_save(prepared, &record)
    }

    pub(super) fn sync_effect_stale(
        directory: &std::path::Path,
        slot: &str,
        stale_limit: u64,
    ) -> bool {
        let file_name = if slot.ends_with(".json") {
            slot.to_owned()
        } else {
            format!("{slot}.json")
        };
        let effect_path = directory.join("sync-effects").join(file_name);
        std::fs::metadata(&effect_path)
            .and_then(|m| m.modified())
            .and_then(|mtime| mtime.elapsed().map_err(|_| std::io::Error::other("clock")))
            .is_ok_and(|age| age.as_secs() >= stale_limit)
    }

    pub(super) fn sync_job_active(&self, job: &Job, discard: bool) -> cloud::Result<bool> {
        let Some(status) = self.sync_outbox.optional_status(job)? else {
            return Ok(false);
        };
        if ended(Some(status.clone()))?.is_some() {
            return Ok(false);
        }
        if discard && (status["cancellation_started"] == true || !status["diagnostic"].is_null()) {
            return Ok(false);
        }
        let stale_limit = if discard && status["observation"].is_null() {
            60
        } else {
            SYNC_LEASE_STALE_SECONDS
        };
        if let Some(slot) = status["slot"].as_str() {
            if Self::sync_effect_stale(&self.directory.path(), slot, stale_limit) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Best-effort reconciliation + cancellation of in-flight CPU sync jobs when an
    /// operator explicitly requests `PurgeMode::Discard` (`ml-exp purge --force`) on a
    /// proven-terminal Attempt with zero active mounting dependents.
    pub(super) fn stop_active_sync_jobs_for_discard(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<()> {
        let Some(backend) = self.try_backend(&prepared.execution.backend_id) else {
            return Ok(());
        };
        let Some(collector) = backend.collector.as_ref() else {
            return Ok(());
        };
        let syncs = self.syncs_saved(prepared)?;
        if syncs.jobs.is_empty() {
            return Ok(());
        }
        let job_ref = &prepared.execution.job;
        let Ok(guard) = self
            .fence
            .existing_observation_guard(&job_ref.project, &job_ref.run_id)
        else {
            return Ok(());
        };
        let check = || self.still_live(&guard, &job_ref.project, &job_ref.run_id);
        let cancelled = AtomicBool::new(false);
        let alloc = ml_exp_core::cloud::pai::Allocation::Guaranteed;
        for job in &syncs.jobs {
            let Ok(Some(st)) = self.sync_outbox.optional_status(job) else {
                continue;
            };
            if ended(Some(st.clone())).ok().flatten().is_some() {
                continue;
            }
            let reconciled = self
                .sync_outbox
                .reconcile(collector, job, alloc, &check, &cancelled)
                .ok();
            let now_status = reconciled.or(Some(st));
            if ended(now_status.clone()).ok().flatten().is_some() {
                continue;
            }
            if now_status
                .as_ref()
                .is_some_and(|v| !v["handle"].is_null() && v["cancellation_started"] != true)
            {
                let _ = self
                    .sync_outbox
                    .stop(collector, job, alloc, &check, &cancelled);
            }
        }
        Ok(())
    }

    pub(super) fn auto_purge_on_success_enabled(&self, prepared: &Prepared) -> bool {
        let b = &prepared.execution.binding;
        self.authority(&b.project, &b.run_id)
            .ok()
            .and_then(|root| root.child(OsStr::new(&b.run_id), false).ok())
            .and_then(|dir| read(&dir, "manifest.json").ok())
            .is_some_and(|m| m["native_cloud"]["auto_purge_state_on_success"] == true)
    }
}

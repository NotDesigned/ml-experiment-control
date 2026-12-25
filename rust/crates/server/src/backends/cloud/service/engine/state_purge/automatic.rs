//! Purge without a request, and accept the worker's receipt.
use super::*;

impl Service {
    /// One look at one Attempt by the automatic purge. Conditions are read without the
    /// service lock; it is taken only to write the record. Returns `true` when an
    /// unfinished Attempt is permanently settled and needs no further pass.
    pub(super) fn purge_automatically(
        &self,
        prepared: &Prepared,
        now: &str,
    ) -> cloud::Result<bool> {
        let saved = self.purge_saved(prepared)?;
        if let Some(saved) = saved.as_ref().filter(|s| s.submitted_at.is_some()) {
            if saved.receipt.is_some() {
                return Ok(true);
            }
            if self.is_offline_ephemeral_agent(&prepared.execution.backend_id) {
                let _lock = self.lock("state_purge.auto_ephemeral_complete")?;
                if let Some(cur) = self.purge_saved(prepared)? {
                    if cur.receipt.is_none() {
                        self.complete_ephemeral_purge(prepared, cur, now)?;
                    }
                }
                return Ok(true);
            }
            if self.is_offline_persistent_agent(&prepared.execution.backend_id) {
                return Ok(false);
            }
            // If prior attempts failed using the legacy baked-in image worker (before
            // worker bootstrap existed), grant one automatic bootstrapped follow-up job
            // so quota-deadlocked PENDING purges self-heal without manual intervention.
            let has_worker_store = self
                .builds
                .as_ref()
                .and_then(|b| b.worker_store.as_ref())
                .is_some();
            let is_legacy = has_worker_store
                && self
                    .maintenance_job_resolved(&prepared.execution, &saved.plan, saved.job_attempt)
                    .is_ok_and(|(_, legacy)| legacy);
            let limit = if is_legacy {
                AUTOMATIC_JOBS
                    .max(saved.job_attempt.saturating_add(2))
                    .min(EXPLICIT_JOBS)
            } else {
                AUTOMATIC_JOBS
            };
            self.purge_follow_up(prepared, limit)?;
            return Ok(false);
        }
        let (blocked, checkpoints) = self.purge_blocked(prepared, false, PurgeMode::Standard)?;
        let eligible_at = saved
            .as_ref()
            .and_then(|s| s.eligible_at.as_deref())
            .map(seconds)
            .transpose()?;
        let effective_delay = purge_delay(
            self.auto_purge_on_success_enabled(prepared),
            ended(self.outbox.optional_status(&prepared.execution.job)?)?,
            self.archive.purge_delay_seconds,
        );
        match automatic(
            !blocked.is_empty(),
            eligible_at,
            seconds(now)?,
            effective_delay,
        ) {
            Automatic::Nothing => {
                if let Some(delay) = self.archive.unfinished_purge_delay_seconds {
                    return self.purge_unfinished_automatically(prepared, now, delay);
                }
                Ok(false)
            }
            Automatic::ResetEligible => {
                let _lock = self.lock("state_purge.purge_automatically")?;
                if let Some(mut current) = self.purge_saved(prepared)? {
                    if current.submitted_at.is_none() {
                        current.eligible_at = None;
                        self.purge_save(prepared, &current)?;
                    }
                }
                Ok(false)
            }
            step @ (Automatic::StartDelay | Automatic::Submit) => {
                let lock = self.lock("state_purge.purge_automatically")?;
                let mut record = match self.purge_saved(prepared)? {
                    Some(record) if record.submitted_at.is_some() => return Ok(false),
                    Some(record) => record,
                    None => Purge {
                        contract: CONTRACT.into(),
                        plan: self.purge_plan(prepared)?,
                        trigger: "automatic".into(),
                        eligible_at: None,
                        checkpoints: Vec::new(),
                        submitted_at: None,
                        job_attempt: 0,
                        receipt: None,
                        completed_at: None,
                    },
                };
                record.eligible_at.get_or_insert_with(|| now.into());
                record.checkpoints = checkpoints;
                if step == Automatic::StartDelay {
                    self.purge_save(prepared, &record)?;
                    return Ok(false);
                }
                record.submitted_at = Some(now.into());
                self.purge_save(prepared, &record)?;
                drop(lock);
                self.purge_submit(prepared, &record)?;
                Ok(false)
            }
        }
    }

    /// After `unfinished_purge_delay_seconds` in a terminal state, an Attempt whose
    /// worker never reported its end runs at most one automatic sync job to archive any
    /// ready checkpoint to OSS, then purges `state/` once synced.
    pub(super) fn purge_unfinished_automatically(
        &self,
        prepared: &Prepared,
        now: &str,
        delay_seconds: u64,
    ) -> cloud::Result<bool> {
        let exchange = self.exchange_saved(prepared)?;
        let worker_finished = exchange.as_ref().is_some_and(|s| {
            s.evidence.worker.phase == ml_exp_core::managed::evidence::Phase::Finished
                && s.evidence.worker.receipt.is_some()
        });
        if worker_finished || self.keep_state_enabled(prepared)? {
            return Ok(false);
        }
        let (blocked, checkpoints) = self.purge_blocked(prepared, true, PurgeMode::Unfinished)?;
        if blocked.contains(&"CHECKPOINT_ARCHIVE_NOT_ENABLED") {
            return Ok(true);
        }
        // A job that reads this `state/` may be stopped to start again from it, so the whole
        // delay counts from its end as well. An outstanding sync does not wait for that.
        if blocked.contains(&"ATTEMPT_NOT_TERMINAL") || blocked == ["MOUNTED_BY_ACTIVE_RUN"] {
            if self
                .syncs_saved(prepared)?
                .unfinished_terminal_since
                .is_some()
            {
                let _lock = self.lock("state_purge.reset_unfinished_since")?;
                let mut cur = self.syncs_saved(prepared)?;
                cur.unfinished_terminal_since = None;
                self.syncs_save(prepared, &cur)?;
            }
            return Ok(false);
        }
        let syncs = self.syncs_saved(prepared)?;
        let since = match &syncs.unfinished_terminal_since {
            Some(ts) => ts.clone(),
            None => {
                let _lock = self.lock("state_purge.unfinished_since")?;
                let mut cur = self.syncs_saved(prepared)?;
                let ts = cur
                    .unfinished_terminal_since
                    .get_or_insert_with(|| now.into())
                    .clone();
                self.syncs_save(prepared, &cur)?;
                ts
            }
        };
        let delay = delay_seconds.min(i64::MAX as u64) as i64;
        if seconds(now)? < seconds(&since)?.saturating_add(delay) {
            return Ok(false);
        }
        if blocked.is_empty() {
            let lock = self.lock("state_purge.submit_unfinished")?;
            let mut record = match self.purge_saved(prepared)? {
                Some(record) if record.submitted_at.is_some() => return Ok(false),
                Some(record) => record,
                None => Purge {
                    contract: CONTRACT.into(),
                    plan: self.purge_plan(prepared)?,
                    trigger: "automatic_unfinished".into(),
                    eligible_at: None,
                    checkpoints: Vec::new(),
                    submitted_at: None,
                    job_attempt: 0,
                    receipt: None,
                    completed_at: None,
                },
            };
            record.eligible_at.get_or_insert(since);
            record.checkpoints = checkpoints;
            record.submitted_at = Some(now.into());
            self.purge_save(prepared, &record)?;
            drop(lock);
            self.purge_submit(prepared, &record)?;
            return Ok(false);
        }
        if blocked.contains(&"LAST_CHECKPOINT_UNVERIFIED") {
            return Ok(true);
        }
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?;
        if self.actions.observe(action).map_err(op)?["execution"]["status"] != "VERIFIED" {
            return Ok(true);
        }
        let req_id = canonical::digest(&json!(["native-auto-unfinished-sync.v2", action]))
            .map_err(why!(cloud::Error::evidence()))?[..32]
            .to_owned();
        if let Some(existing_req) = syncs.automatic_sync_request {
            let job = self.sync_recovery_job(prepared, action, &existing_req)?;
            if ended(self.sync_outbox.optional_status(&job)?)?.is_none() {
                let request = ml_exp_core::cloud::exchange::Sync {
                    request_id: existing_req,
                    confirmation: format!("SYNC {action}"),
                };
                self.synchronize(action, &request, now, &AtomicBool::new(false))?;
                return Ok(false);
            }
            if existing_req == req_id {
                return Ok(true);
            }
        }
        if blocked.contains(&"SYNC_IN_PROGRESS") {
            return Ok(false);
        }
        {
            let _lock = self.lock("state_purge.record_auto_sync")?;
            let mut cur = self.syncs_saved(prepared)?;
            if cur.automatic_sync_request.as_deref() != Some(req_id.as_str()) {
                cur.automatic_sync_request = Some(req_id.clone());
                self.syncs_save(prepared, &cur)?;
            }
        }
        let request = ml_exp_core::cloud::exchange::Sync {
            request_id: req_id,
            confirmation: format!("SYNC {action}"),
        };
        self.synchronize(action, &request, now, &AtomicBool::new(false))?;
        Ok(false)
    }

    /// Every Attempt whose Run copies checkpoints, looked at once. One Attempt's error
    /// never stops the others; its record says how far it got. `done` keeps the slots
    /// that need no further look: a Run that does not copy, or a purge with its receipt.
    pub fn purge_pass(&self, now: &str, done: &mut std::collections::BTreeSet<String>) {
        if !self.enabled || !self.archive.automatic_purge || !self.has_collectors() {
            return;
        }
        let Ok(names) = self.slots.entry_names() else {
            return;
        };
        for name in names {
            let Some(name) = name.to_str() else {
                continue;
            };
            if done.contains(name) || !super::super::super::observer::preparation_slot(name) {
                continue;
            }
            let Ok(prepared) = read(&self.slots, name)
                .and_then(|v| serde_json::from_value::<Prepared>(v).map_err(io_json))
            else {
                continue;
            };
            let b = &prepared.execution.binding;
            // The same checks `saved_attempt` makes, without reading the slot again.
            if Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)
                .ok()
                .as_deref()
                != Some(name)
                || action::validate(&prepared.plan, &prepared.execution).is_err()
                || prepared.plan["native_cloud"]["approval"] != json!(prepared.approval)
            {
                continue;
            }
            let has_submitted_unconfirmed_purge = self
                .read_purge_raw(name)
                .is_some_and(|p| p.submitted_at.is_some() && p.receipt.is_none());
            if !has_submitted_unconfirmed_purge
                && (!prepared
                    .execution
                    .package()
                    .is_ok_and(|p| p.checkpoint_archive)
                    || self
                        .try_backend(&prepared.execution.backend_id)
                        .is_none_or(|b| b.collector.is_none() || b.adapter.profile.is_agent()))
            {
                done.insert(name.to_owned());
                continue;
            }
            if self.require_live(&b.project, &b.run_id).is_err() {
                continue;
            }
            match self.purge_automatically(&prepared, now) {
                Ok(settled) => {
                    if settled
                        || self
                            .purge_saved(&prepared)
                            .is_ok_and(|s| s.is_some_and(|s| s.receipt.is_some()))
                    {
                        done.insert(name.to_owned());
                    }
                }
                Err(error) => eprintln!(
                    "automatic state purge of {}/{}/{} deferred: {}",
                    b.project, b.run_id, b.attempt_id, error.code
                ),
            }
        }
    }

    /// The receipt of a purge job, if this Attempt's purge plan is the one it names.
    pub fn receive_purge(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
        receipt: &Value,
        now: &str,
    ) -> cloud::Result<Option<Value>> {
        let Some(prepared) = self.saved_attempt(project, run, attempt)? else {
            return Ok(None);
        };
        let Some(saved) = self.purge_saved(&prepared)? else {
            return Ok(None);
        };
        let id = saved.plan.id().map_err(why!(cloud::Error::evidence()))?;
        if receipt["plan_id"] != id.as_str() {
            return Ok(None);
        }
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?;
        self.maintenance_auth(action, &saved.plan, token)?;
        if saved
            .plan
            .receipt()
            .map_err(why!(cloud::Error::evidence()))?
            != *receipt
        {
            return Err(cloud::Error::evidence());
        }
        let _lock = self.lock("state_purge.receive_purge")?;
        let mut saved = self
            .purge_saved(&prepared)?
            .ok_or_else(cloud::Error::evidence)?;
        if saved.receipt.is_none() {
            saved.receipt = Some(receipt.clone());
            saved.completed_at = Some(now.into());
            self.purge_save(&prepared, &saved)?;
        }
        Ok(Some(json!({"plan_id": id, "status": "RECEIVED"})))
    }
}

//! Refuse, show or submit a purge.
use super::*;

impl Service {
    /// Everything that still stands in the way, and the checkpoints whose verified
    /// copies the purge relies on. Only local evidence is read. The automatic purge
    /// stops at the first obstacle, so an Attempt still training costs one read.
    pub(super) fn purge_blocked(
        &self,
        prepared: &Prepared,
        explicit: bool,
        mode: PurgeMode,
    ) -> cloud::Result<(Vec<&'static str>, Vec<String>)> {
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        // Only a Run that copies checkpoints is purged automatically or under standard/unfinished modes.
        let archive_enabled = package.checkpoint_archive && package.checkpoint_context.is_some();
        let keep_state = if explicit {
            false
        } else {
            self.keep_state_enabled(prepared)?
        };
        let training_ended =
            ended(self.outbox.optional_status(&prepared.execution.job)?)?.is_some();
        let first = blocked_by_mode(
            &Evidence::first(archive_enabled, training_ended, keep_state),
            explicit,
            mode,
        );
        if !explicit && !first.is_empty() {
            return Ok((first, Vec::new()));
        }
        // A sync may still register and copy the last ready generation (unless its
        // lease expired with no status updates for >10m).
        let syncs = self.syncs_saved(prepared)?;
        let mut sync_running = false;
        let is_discard = explicit && mode == PurgeMode::Discard;
        for job in &syncs.jobs {
            if self.sync_job_active(job, is_discard)? {
                sync_running = true;
                break;
            }
        }
        let exchange = self.exchange_saved(prepared)?;
        let worker = exchange.as_ref().map(|s| &s.evidence.worker);
        // A worker that never reported its end, as after a preemption, may have written
        // a generation it never registered.
        let worker_finished = worker.is_some_and(|w| {
            w.phase == ml_exp_core::managed::evidence::Phase::Finished && w.receipt.is_some()
        });
        let completed = worker
            .and_then(|w| w.receipt.as_ref())
            .is_some_and(|r| r.training == ml_exp_core::managed::evidence::Training::Completed);
        let results_pending = package.result_upload
            && completed
            && !self
                .artifact_saved(prepared)?
                .is_some_and(|s| s.state.is_some() || s.administrative_release.is_some());
        let active_dependents = self.active_mount_consumers(prepared)?;
        let mut evidence = Evidence {
            archive_enabled,
            training_ended,
            sync_running,
            worker_finished,
            unfinished_sync_delivered: syncs.unfinished_delivered_at.is_some(),
            last_checkpoint_unverified: exchange
                .as_ref()
                .is_some_and(|s| s.checkpoint_error.is_some()),
            results_pending,
            checkpoint_unarchived: false,
            keep_state,
            active_dependent: !active_dependents.is_empty(),
        };
        let blocked = blocked_by_mode(&evidence, explicit, mode);
        if !explicit && !blocked.is_empty() {
            return Ok((blocked, Vec::new()));
        }
        let rows = if package.checkpoint_context.is_some() {
            self.archive_rows(prepared)?
        } else {
            Vec::new()
        };
        evidence.checkpoint_unarchived = rows.iter().any(|(_, receipt)| receipt.is_none());
        let blocked = blocked_by_mode(&evidence, explicit, mode);
        let checkpoints = rows
            .iter()
            .filter(|(_, receipt)| mode != PurgeMode::Discard || receipt.is_some())
            .map(|(document, _)| {
                document["checkpoint_id"]
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(cloud::Error::evidence)
            })
            .collect::<cloud::Result<Vec<_>>>()?;
        Ok((blocked, checkpoints))
    }

    pub(super) fn purge_view(&self, prepared: &Prepared, blocked: &[&str]) -> cloud::Result<Value> {
        let job = &prepared.execution.job;
        let saved = self.purge_saved(prepared)?;
        let status = match &saved {
            Some(s) if s.receipt.is_some() => "PURGED",
            Some(s) if s.submitted_at.is_some() => {
                match ended(self.purge_job_state(prepared, s)?)? {
                    Some(state) if state != RunState::Succeeded => "PURGE_JOB_FAILED",
                    _ => "PURGING",
                }
            }
            Some(s) if blocked.is_empty() && s.eligible_at.is_some() => "WAITING",
            _ if blocked.is_empty() => "ELIGIBLE",
            _ => "BLOCKED",
        };
        let active_dependents = self.active_mount_consumers(prepared).unwrap_or_default();
        Ok(json!({
            "project": job.project,
            "run_id": job.run_id,
            "attempt_id": job.attempt_id,
            "status": status,
            "blocked_by": blocked,
            "active_dependents": active_dependents,
            "purge_delay_seconds": self.archive.purge_delay_seconds,
            "path": "state",
            "plan_id": saved.as_ref().map(|s| s.plan.id()).transpose().map_err(why!(cloud::Error::evidence()))?,
            "job_attempt": saved.as_ref().map(|s| s.job_attempt),
            "trigger": saved.as_ref().map(|s| s.trigger.clone()),
            "eligible_at": saved.as_ref().and_then(|s| s.eligible_at.clone()),
            "submitted_at": saved.as_ref().and_then(|s| s.submitted_at.clone()),
            "completed_at": saved.as_ref().and_then(|s| s.completed_at.clone()),
            "checkpoints_on_object_store": saved.as_ref().map(|s| s.checkpoints.clone()),
            "receipt": saved.as_ref().and_then(|s| s.receipt.clone()),
            "outputs_removed": false,
            "checkpoint_records_preserved": true,
        }))
    }

    /// The purge record of one Attempt, if it has one, for its checkpoint listing.
    pub(in super::super) fn purge_summary(&self, prepared: &Prepared) -> cloud::Result<Value> {
        Ok(match self.purge_saved(prepared)? {
            None => Value::Null,
            Some(s) => json!({
                "status": if s.receipt.is_some() { "PURGED" } else if s.submitted_at.is_some() { "PURGING" } else if s.eligible_at.is_some() { "WAITING" } else { "BLOCKED" },
                "plan_id": s.plan.id().map_err(why!(cloud::Error::evidence()))?,
                "trigger": s.trigger,
                "eligible_at": s.eligible_at,
                "submitted_at": s.submitted_at,
                "job_attempt": s.job_attempt,
                "completed_at": s.completed_at,
            }),
        })
    }

    /// Ask for the record's job, or observe it. Repeating it is safe: the outbox sends
    /// a job that was never sent and otherwise reconciles the one there is.
    pub(super) fn purge_submit(&self, prepared: &Prepared, saved: &Purge) -> cloud::Result<()> {
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?;
        self.maintenance_execute_attempt(action, &saved.plan, saved.job_attempt)
            .map(|_| ())
    }

    /// A record that asked for a job and has no receipt: observe the job, and after one
    /// that is proven to have failed, run the same plan in a further job.
    pub(super) fn purge_follow_up(&self, prepared: &Prepared, limit: u32) -> cloud::Result<()> {
        let Some(saved) = self.purge_saved(prepared)? else {
            return Ok(());
        };
        if saved.receipt.is_some() || saved.submitted_at.is_none() {
            return Ok(());
        }
        // A crash between the record and the request leaves no job: this sends it.
        self.purge_submit(prepared, &saved)?;
        match after_job(
            ended(self.purge_job_state(prepared, &saved)?)?,
            saved.job_attempt,
            limit,
        ) {
            AfterJob::Observe | AfterJob::GiveUp => Ok(()),
            AfterJob::Further => {
                let lock = self.lock("state_purge.purge_follow_up")?;
                let Some(mut current) = self.purge_saved(prepared)? else {
                    return Ok(());
                };
                if current.job_attempt != saved.job_attempt || current.receipt.is_some() {
                    return Ok(());
                }
                current.job_attempt += 1;
                self.purge_save(prepared, &current)?;
                drop(lock);
                self.purge_submit(prepared, &current)
            }
        }
    }

    /// `ml-exp run purge-state`: the same conditions as the automatic purge, without its
    /// delay. A blocked request changes nothing and says what blocks it. Only
    /// `accept_unfinished` lets it purge an Attempt whose worker never reported its end.
    pub fn purge_state(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        accept_unfinished: bool,
        now: &str,
    ) -> cloud::Result<Value> {
        self.purge_state_mode(
            project,
            run,
            attempt,
            if accept_unfinished {
                PurgeMode::Unfinished
            } else {
                PurgeMode::Standard
            },
            now,
        )
    }

    /// Explicit purge with full mode control (`Standard`, `Unfinished`, or `Discard`).
    /// `PurgeMode::Discard` (`PURGE DISCARD P/R/A` / `ml-exp purge --force`) allows
    /// urgent CPFS quota recovery on ended Runs even when unsynced/unarchived, while
    /// still refusing active training jobs (`ATTEMPT_NOT_TERMINAL`) and active sync jobs
    /// (`SYNC_IN_PROGRESS`).
    pub fn purge_state_mode(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        mode: PurgeMode,
        now: &str,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or_else(missing)?;
        self.require_live(project, run)?;
        if let Some(saved) = self.purge_saved(&prepared)? {
            if saved.receipt.is_some() {
                return self.purge_view(&prepared, &[]);
            }
            if saved.submitted_at.is_some() {
                if self.is_offline_ephemeral_agent(&prepared.execution.backend_id) {
                    let _lock = self.lock("state_purge.ephemeral_complete")?;
                    if let Some(cur) = self.purge_saved(&prepared)? {
                        if cur.receipt.is_none() {
                            self.complete_ephemeral_purge(&prepared, cur, now)?;
                        }
                    }
                    return self.purge_view(&prepared, &[]);
                }
                if self.is_offline_persistent_agent(&prepared.execution.backend_id) {
                    return self.purge_view(&prepared, &["AGENT_OFFLINE"]);
                }
                self.purge_follow_up(&prepared, EXPLICIT_JOBS)?;
                return self.purge_view(&prepared, &[]);
            }
        }
        if mode == PurgeMode::Discard {
            let pre_check = self.purge_blocked(&prepared, true, mode)?;
            if pre_check.0.as_slice() == ["SYNC_IN_PROGRESS"] {
                let _ = self.stop_active_sync_jobs_for_discard(&prepared);
            }
        }
        let lock = self.lock("state_purge.purge_state")?;
        let (blocked, checkpoints) = self.purge_blocked(&prepared, true, mode)?;
        if !blocked.is_empty() {
            drop(lock);
            return self.purge_view(&prepared, &blocked);
        }
        if self.is_offline_persistent_agent(&prepared.execution.backend_id) {
            drop(lock);
            return self.purge_view(&prepared, &["AGENT_OFFLINE"]);
        }
        let mut record = match self.purge_saved(&prepared)? {
            Some(record) if record.submitted_at.is_some() => {
                drop(lock);
                return self.purge_view(&prepared, &[]);
            }
            Some(record) => record,
            None => Purge {
                contract: CONTRACT.into(),
                plan: self.purge_plan(&prepared)?,
                trigger: if mode == PurgeMode::Discard {
                    "explicit_discard".into()
                } else {
                    "explicit".into()
                },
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
        if self.is_offline_ephemeral_agent(&prepared.execution.backend_id) {
            self.complete_ephemeral_purge(&prepared, record, now)?;
            drop(lock);
            return self.purge_view(&prepared, &[]);
        }
        record.submitted_at = Some(now.into());
        self.purge_save(&prepared, &record)?;
        drop(lock);
        self.purge_submit(&prepared, &record)?;
        self.purge_view(&prepared, &[])
    }
}

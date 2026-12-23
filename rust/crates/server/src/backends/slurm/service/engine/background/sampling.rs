//! Choose and sample one Attempt.
use super::*;

impl Service {
    pub(in super::super) fn background_candidates(&self) -> Result<BTreeSet<String>> {
        let mut actions = BTreeSet::new();
        for project in self
            .settings
            .known_projects()
            .map_err(why!(Error::Authority))?
        {
            if !project.discovery_enabled() {
                continue;
            }
            if self.lifecycle.as_ref().is_some_and(|service| {
                service
                    .active_projects()
                    .is_ok_and(|active| !active.contains(&project.project))
            }) {
                continue;
            }
            let discovery = self
                .evidence
                .discover(&project.project)
                .map_err(why!(Error::Authority))?;
            for run in discovery.runs {
                let snapshot = self
                    .evidence
                    .snapshot_metadata(&run.reference)
                    .map_err(why!(Error::Authority))?;
                for attempt in snapshot.attempts {
                    let key = (
                        project.project.clone(),
                        snapshot.run_id.clone(),
                        attempt.attempt_id.clone(),
                    );
                    if self
                        .settled_attempts
                        .lock()
                        .is_ok_and(|guard| guard.contains(&key))
                    {
                        continue;
                    }
                    let Some(prepared) = self.saved_attempt(
                        &project.project,
                        &snapshot.run_id,
                        &attempt.attempt_id,
                    )?
                    else {
                        continue;
                    };
                    let action = prepared.plan["action_id"]
                        .as_str()
                        .ok_or(Error::Authority)?;
                    // A terminal scheduler receipt is independent of process and
                    // history completion. Check local settled files BEFORE opening
                    // SQLite via actions.observe to avoid scanning historical actions
                    // on every 30-second discovery pass.
                    let scheduler = self.scheduler_observation(&prepared)?;
                    let terminal = scheduler
                        .as_ref()
                        .is_some_and(|saved| saved.observation.status.state.is_terminal());
                    let succeeded = scheduler.as_ref().is_some_and(|saved| {
                        saved.observation.status.state == ml_exp_core::state::RunState::Succeeded
                    });
                    let finished = self.observation(&prepared)?.is_some_and(|saved| {
                        saved.evidence.worker.phase
                            == ml_exp_core::managed::evidence::Phase::Finished
                    });
                    if terminal
                        || scheduler.as_ref().is_some_and(|s| {
                            s.observation.status.state == ml_exp_core::state::RunState::Running
                        })
                        || finished
                    {
                        self.schedule_checkpoint_sync(&prepared);
                    }
                    if terminal
                        && if finished {
                            self.results_settled(&prepared)?
                                && ((self.history_complete(&prepared)?
                                    && self.journal_terminal_recorded(&prepared))
                                    || self.polling_samples(&prepared)?.exhausted("History", 8))
                        } else {
                            self.polling_samples(&prepared)?
                                .stop_without_receipt(succeeded)
                        }
                    {
                        if let Ok(mut guard) = self.settled_attempts.lock() {
                            guard.insert(key);
                        }
                        continue;
                    }
                    if self.actions.observe(action)?["execution"]["status"] != "VERIFIED" {
                        continue;
                    }
                    Self::background_admitted(&prepared)?;
                    actions.insert(action.into());
                }
            }
        }
        Ok(actions)
    }

    pub(super) fn background_sample(
        &self,
        action: &str,
        phase: Phase,
        now: &str,
        cancelled: &AtomicBool,
        timeout: std::time::Duration,
    ) -> Result<Value> {
        let prepared = self.load(action)?;
        Self::background_admitted(&prepared)?;
        match phase {
            Phase::Scheduler => {
                let value =
                    self.refresh_scheduler_with_limit(action, now, cancelled, Some(timeout))?;
                let _ = self.maybe_fallback_queued_gpus(action, now, cancelled);
                Ok(value)
            }
            Phase::Worker => self.refresh_with_limit(action, now, cancelled, Some(timeout)),
            Phase::History => self.ingest_history_with_limit(action, cancelled, Some(timeout)),
        }
    }

    pub(super) fn background_work(
        &self,
        action: &str,
        phase: Phase,
        confirmed_pending: bool,
    ) -> Result<Work> {
        if phase == Phase::Scheduler {
            return Ok(Work::Probe);
        }
        let prepared = self.load(action)?;
        Self::background_admitted(&prepared)?;
        let Some(saved) = self.scheduler_observation(&prepared)? else {
            return Ok(Work::Probe);
        };
        let status = saved.observation.status;
        let worker = if (confirmed_pending
            && status.state == RunState::Queued
            && status.raw_state == "PENDING")
            || (phase == Phase::History && status.state.is_terminal())
        {
            self.observation(&prepared)?
                .map(|saved| saved.evidence.worker.phase)
        } else {
            None
        };
        let work = evidence_work(
            phase,
            status.state,
            &status.raw_state,
            worker,
            confirmed_pending,
        );
        if work == Work::Collect && self.results_settled(&prepared)? {
            return Ok(Work::Probe);
        }
        Ok(work)
    }

    pub(super) fn results_settled(&self, prepared: &Prepared) -> Result<bool> {
        if self.artifact_saved(prepared)?.is_some() {
            return Ok(true);
        }
        Ok(self
            .polling_samples(prepared)?
            .exhausted("Collection", COLLECT_TRIES))
    }

    /// A job that already terminated in Slurm (e.g. failed in 1s before launching
    /// the container) may never produce a worker receipt or metrics history. After
    /// repeated History/Worker polling failures on a terminal job, settle it so the
    /// background observer stops hammering SSH and holding `.submissions.lock` forever.
    pub(in super::super) fn receipt_exhausted(&self, prepared: &Prepared) -> Result<bool> {
        Ok(self.polling_samples(prepared)?.stop_without_receipt(true))
    }

    pub(super) fn background_admitted(prepared: &Prepared) -> Result<()> {
        let (manifest, _) = prepared
            .request
            .prepared_content()
            .ok_or(Error::Authority)?;
        ml_exp_core::slurm::staging::admit(prepared.request.intent(), manifest.as_bytes())
            .map_err(why!(Error::Authority))?;
        Ok(())
    }

    pub(in super::super) fn observation_ssh(
        backend: &Backend,
        limit: Option<std::time::Duration>,
    ) -> SshConfig {
        let mut ssh = backend.ssh.clone();
        if let Some(limit) = limit {
            ssh.budget.timeout = ssh.budget.timeout.min(limit);
            ssh.budget.connect_timeout_seconds = ssh
                .budget
                .connect_timeout_seconds
                .min(ssh.budget.timeout.as_secs().max(1) as u32);
        }
        ssh
    }
}

impl Samples {
    pub(super) const TERMINAL_POLL_TRIES: u32 = 5;

    // A saved sample describes the last probe, never a live queue position.
    pub(super) fn collection_status(&self) -> &'static str {
        match self.phases.get("Collection") {
            None => "NO_SAMPLE",
            Some(_) if self.exhausted("Collection", COLLECT_TRIES) => "RETRIES_EXHAUSTED",
            Some(sample) if sample.error.as_deref() == Some("BUSY") => "LAST_BUSY",
            Some(sample) if sample.error.is_some() => "LAST_FAILED",
            Some(_) => "LAST_SUCCEEDED",
        }
    }
    pub(super) fn exhausted(&self, phase: &str, limit: u32) -> bool {
        self.phases.get(phase).is_some_and(|s| s.failures >= limit)
    }
    pub(super) fn stop_without_receipt(&self, succeeded: bool) -> bool {
        // A long job may have no metrics. History failures before COMPLETED
        // must never exhaust its opportunity to fetch a training receipt.
        if succeeded {
            return self.receipt_misses >= Self::TERMINAL_POLL_TRIES;
        }
        self.phases
            .get("History")
            .is_some_and(|s| s.failures >= Self::TERMINAL_POLL_TRIES)
            || self
                .phases
                .get("Worker")
                .is_some_and(|s| s.failures >= Self::TERMINAL_POLL_TRIES)
    }
}

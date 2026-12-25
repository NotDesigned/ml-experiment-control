//! Choose and sample one Attempt.
use super::*;
use ml_exp_core::records::RunKind;

/// How long the server itself looks for a submission whose answer it never got.
const LOOK_WITHIN: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

/// Whether nobody knows what became of this execution, because the server stopped before the
/// answer or the answer was lost, and it is time to look. Each look holds the service lock,
/// so the pause between two looks grows with the age of the claim.
fn look_due(execution: &Value) -> bool {
    let at = |name: &str| {
        let rfc3339 = &time::format_description::well_known::Rfc3339;
        time::OffsetDateTime::parse(execution[name].as_str()?, rfc3339).ok()
    };
    let unanswered = matches!(
        execution["status"].as_str(),
        Some("EXECUTING" | "RECONCILE_REQUIRED")
    );
    let (now, last) = (time::OffsetDateTime::now_utc(), at("last_reconciled_at"));
    unanswered
        && at("started_at").is_some_and(|claimed| {
            now - claimed <= LOOK_WITHIN
                && last.is_none_or(|last| now - last >= (now - claimed) / 8_i32)
        })
}

/// One record that cannot be read says nothing about the jobs of all the others.
fn readable<T>(result: Result<T>, of: &str) -> Option<T> {
    result
        .inspect_err(|error| {
            let cause = format!("{of} is not watched: {error}");
            crate::why::record(file!(), line!(), &cause);
        })
        .ok()
}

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
            let discovery = self.evidence.discover(&project.project);
            let discovery = discovery.map_err(why!(Error::Authority));
            let Some(discovery) = readable(discovery, &project.project) else {
                continue;
            };
            for run in discovery.runs {
                // Only a Run this service created can have a preparation here.
                if run.kind != RunKind::Slurm {
                    continue;
                }
                // Taken before the read, so a change during it shows on the next pass.
                let stamp = self
                    .evidence
                    .run_list_fingerprint(&run.reference)
                    .map(|(stamp, _)| stamp);
                let run_key = (project.project.clone(), run.reference.run_id.clone());
                if stamp.is_some()
                    && self
                        .settled_runs
                        .lock()
                        .is_ok_and(|guard| guard.get(&run_key).copied() == stamp)
                {
                    continue;
                }
                let of = format!("{}/{}", project.project, run.reference.run_id);
                let snapshot = self.evidence.snapshot_metadata(&run.reference);
                let snapshot = snapshot.map_err(why!(Error::Authority));
                let Some(snapshot) = readable(snapshot, &of) else {
                    continue;
                };
                let mut settled = true;
                for attempt in snapshot.attempts {
                    let key = (
                        project.project.clone(),
                        snapshot.run_id.clone(),
                        attempt.attempt_id,
                    );
                    let of = format!("{of}/{}", key.2);
                    let action = readable(self.background_candidate(key.clone()), &of);
                    actions.extend(action.flatten());
                    // One that failed to read, or whose preparation may still come, is not in it.
                    settled &= self
                        .settled_attempts
                        .lock()
                        .is_ok_and(|guard| guard.contains(&key));
                }
                if let (true, Some(stamp), Ok(mut guard)) =
                    (settled, stamp, self.settled_runs.lock())
                {
                    guard.insert(run_key, stamp);
                }
            }
        }
        Ok(actions)
    }

    /// The Action of this Attempt, while its job needs a look.
    fn background_candidate(&self, key: (String, String, String)) -> Result<Option<String>> {
        if self
            .settled_attempts
            .lock()
            .is_ok_and(|guard| guard.contains(&key))
        {
            return Ok(None);
        }
        let Some(prepared) = self.saved_attempt(&key.0, &key.1, &key.2)? else {
            return Ok(None);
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
            saved.evidence.worker.phase == ml_exp_core::managed::evidence::Phase::Finished
        });
        if terminal
            || scheduler.as_ref().is_some_and(|s| {
                s.observation.status.state == ml_exp_core::state::RunState::Running
            })
            || finished
        {
            self.schedule_checkpoint_sync(&prepared, !terminal);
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
            return Ok(None);
        }
        let snapshot = self.actions.observe(action)?;
        let execution = &snapshot["execution"];
        // What the dispatch queue still holds is not over.
        if execution["status"] != "VERIFIED"
            && (!look_due(execution) || self.dispatch_phase(action).is_some())
        {
            return Ok(None);
        }
        Self::background_admitted(&prepared)?;
        Ok(Some(action.into()))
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
            // Only the original submission can answer here. Nothing is sent again. While its own
            // data script runs the answer is busy, perhaps for hours, so that waits longer too.
            Phase::Scheduler if !self.answered(action)? => {
                match self.reconcile_with_limit(action, now, cancelled, Some(timeout)) {
                    Ok(seen) if seen["status"] == "VERIFIED" => Ok(seen),
                    _ => Err(Error::ObservationUnavailable),
                }
            }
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
            // Without a known job there is no worker to read.
            return Ok(if self.answered(action)? {
                Work::Probe
            } else {
                Work::Skip
            });
        };
        let status = saved.observation.status;
        let worker = if (confirmed_pending && status.is_pending())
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

    fn answered(&self, action: &str) -> Result<bool> {
        Ok(self.actions.observe(action)?["execution"]["status"] == "VERIFIED")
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

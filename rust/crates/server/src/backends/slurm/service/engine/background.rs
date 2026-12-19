//! Opt-in background sampling shares the explicit read-only effect paths.
//! Each tick performs at most one bounded RPC and releases the execution lock.
use super::*;
use crate::background::{Polled, Worker};
use ml_exp_core::polling::{Phase, Policy};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const COLLECT_TRIES: u32 = 5;

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Samples {
    request_sha256: String,
    phases: BTreeMap<String, Sample>,
    // Count post-success worker probes only, including readable but stale STARTED.
    #[serde(default)]
    receipt_misses: u32,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    at: String,
    error: Option<String>,
    failures: u32,
    last_success_at: Option<String>,
}

/// Slurm's side of the observer: it applies the RPC time limit, treats a busy
/// service as a retry of the same phase and reports each result in `observer.json`.
struct Polling {
    service: Arc<Service>,
    _checkpoints: Worker,
    limit: std::time::Duration,
}
impl Polled for Polling {
    fn discover(&self) -> Option<BTreeSet<String>> {
        match self.service.background_candidates() {
            Ok(found) => {
                if found.is_empty() {
                    let _ = self.service.background_report(None, None, Ok(()));
                }
                Some(found)
            }
            Err(error) => {
                let _ = self.service.background_report(None, None, Err(&error));
                None
            }
        }
    }
    fn sample(&self, action: &str, phase: Phase, stop: &AtomicBool) -> crate::background::Sample {
        let Ok((now, _)) = crate::projects::transition_context() else {
            return crate::background::Sample::Failed;
        };
        // Keep the one-RPC budget. Give a terminal worker a separate collection
        // turn even if its metrics history could not be read.
        let mut label = format!("{phase:?}");
        let outcome = if phase == Phase::History {
            self.service.collection_due(action).and_then(|due| {
                if due {
                    label = "Collection".into();
                    self.service.collect_artifacts(action, stop)
                } else {
                    self.service
                        .background_sample(action, phase, &now, stop, self.limit)
                }
            })
        } else {
            self.service
                .background_sample(action, phase, &now, stop, self.limit)
        };
        let _ = self.service.background_report(
            Some(action),
            Some(&label),
            outcome.as_ref().map(|_| ()),
        );
        match outcome {
            Ok(value)
                if phase == Phase::Scheduler
                    && value["scheduler_observation"]["status"]["state"] == "SUCCEEDED"
                    && self
                        .service
                        .load(action)
                        .and_then(|p| self.service.completion_state(&p))
                        .is_ok_and(|state| state == "FINALIZING") =>
            {
                crate::background::Sample::WorkerNext
            }
            Ok(_) => crate::background::Sample::Done,
            Err(Error::Busy) => crate::background::Sample::Busy,
            Err(_) => crate::background::Sample::Failed,
        }
    }
    fn started(&self) {
        let _ = self.service.background_report(None, None, Ok(()));
    }
    fn stopped(&self) {
        let _ = self.service.background_stopped();
    }
}

impl Service {
    pub fn start_observer(self: Arc<Self>, policy: Policy) -> Result<Worker> {
        if !policy.enabled || !policy.validate() {
            return Err(Error::Configuration);
        }
        let leader = self.background_leader()?;
        let limit = std::time::Duration::from_secs(policy.rpc_timeout_seconds);
        let polling = Polling {
            _checkpoints: self.start_checkpoint_sync()?,
            service: self,
            limit,
        };
        crate::background::observe("native-observer", polling, policy, leader)
            .map_err(why!(Error::Configuration))
    }
    fn background_leader(&self) -> Result<FileLock> {
        self.directory
            .lock(
                OsStr::new(".observer.lock"),
                LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .map_err(why_lock!(Error::Busy, Error::Authority))
    }
    fn background_report(
        &self,
        action: Option<&str>,
        phase: Option<&str>,
        result: std::result::Result<(), &Error>,
    ) -> Result<()> {
        let (at, _) = crate::projects::transition_context().map_err(why!(Error::Configuration))?;
        let code = result.err().map(|error| match error {
            Error::Busy => "BUSY",
            Error::ObservationUnavailable => "OBSERVATION_UNAVAILABLE",
            Error::ObservationConflict => "OBSERVATION_CONFLICT",
            _ => "OBSERVATION_REJECTED",
        });
        if let (Some(action), Some(phase)) = (action, phase) {
            let prepared = self.load(action)?;
            let name = Self::polling_name(&prepared)?;
            let mut samples = self.polling_samples(&prepared)?;
            if phase == "Worker"
                && !matches!(result, Err(Error::Busy))
                && self.scheduler_observation(&prepared)?.is_some_and(|s| {
                    s.observation.status.state == ml_exp_core::state::RunState::Succeeded
                })
            {
                let finished = self.observation(&prepared)?.is_some_and(|s| {
                    s.evidence.worker.phase == ml_exp_core::managed::evidence::Phase::Finished
                });
                samples.receipt_misses = if finished {
                    0
                } else {
                    samples.receipt_misses.saturating_add(1)
                };
            }
            let previous = samples.phases.get(phase);
            let failures = if code.is_none() {
                0
            } else if matches!(result, Err(Error::Busy)) {
                previous.map_or(0, |sample| sample.failures)
            } else {
                previous.map_or(1, |sample| sample.failures.saturating_add(1))
            };
            let last_success_at = if code.is_none() {
                Some(at.clone())
            } else {
                previous.and_then(|sample| sample.last_success_at.clone())
            };
            samples.phases.insert(
                phase.to_string(),
                Sample {
                    at: at.clone(),
                    error: code.map(str::to_owned),
                    failures,
                    last_success_at,
                },
            );
            self.slots
                .replace_regular(
                    OsStr::new(&name),
                    &serde_json::to_vec(&samples).map_err(why!(Error::Configuration))?,
                )
                .map_err(why!(Error::Uncertain))?;
        }
        self.directory.replace_regular(OsStr::new("observer.json"),&serde_json::to_vec(&json!({"status":if code.is_some(){"RETRY_PENDING"}else if action.is_some(){"OBSERVING"}else{"IDLE"},"at":at,"submission_id":action,"phase":phase,"error":code,"provider_mutations":false,"heartbeat_proven":false})).map_err(why!(Error::Configuration))?).map_err(why!(Error::Uncertain))
    }
    fn background_stopped(&self) -> Result<()> {
        let (at, _) = crate::projects::transition_context().map_err(why!(Error::Configuration))?;
        self.directory.replace_regular(OsStr::new("observer.json"),&serde_json::to_vec(&json!({"status":"STOPPED","at":at,"provider_mutations":false,"heartbeat_proven":false})).map_err(why!(Error::Configuration))?).map_err(why!(Error::Uncertain))
    }
    fn polling_name(prepared: &Prepared) -> Result<String> {
        Ok(format!(
            "{}.polling.json",
            native::attempt_slot(
                &prepared.binding.project,
                &prepared.binding.run_id,
                &prepared.binding.attempt_id
            )?
        ))
    }
    fn polling_samples(&self, prepared: &Prepared) -> Result<Samples> {
        let name = Self::polling_name(prepared)?;
        let request_sha256 = prepared
            .request
            .identity()
            .map_err(why!(Error::Authority))?
            .request_sha256;
        if !self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            return Ok(Samples {
                request_sha256,
                ..Default::default()
            });
        }
        let bytes = self
            .slots
            .read_whole(OsStr::new(&name))
            .map_err(why!(Error::Authority))?;
        let samples: Samples = serde_json::from_value(Value::Object(
            ml_exp_core::json::own_mapping(&bytes).map_err(why!(Error::Authority))?,
        ))
        .map_err(why!(Error::Authority))?;
        if samples.request_sha256 != request_sha256
            || samples.phases.len() > 4
            || samples.phases.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "Scheduler" | "Worker" | "History" | "Collection"
                )
            })
        {
            return Err(Error::Authority);
        }
        Ok(samples)
    }
    pub(super) fn polling_status(&self, prepared: &Prepared) -> Result<Value> {
        let samples = self.polling_samples(prepared)?;
        Ok(json!({"phases":samples.phases,"provider_mutations":false,
            "collection":samples.collection_status()}))
    }
    pub fn background_status(&self) -> Result<Value> {
        let name = OsStr::new("observer.json");
        if !self
            .directory
            .entry_exists(name)
            .map_err(why!(Error::Authority))?
        {
            return Ok(json!({"status":"NOT_STARTED"}));
        }
        let bytes = self
            .directory
            .read_whole(name)
            .map_err(why!(Error::Authority))?;
        Ok(Value::Object(
            ml_exp_core::json::own_mapping(&bytes).map_err(why!(Error::Authority))?,
        ))
    }
    fn background_candidates(&self) -> Result<BTreeSet<String>> {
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
    fn background_sample(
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
    fn collection_due(&self, action: &str) -> Result<bool> {
        let prepared = self.load(action)?;
        Self::background_admitted(&prepared)?;
        Ok(self
            .scheduler_observation(&prepared)?
            .is_some_and(|saved| saved.observation.status.state.is_terminal())
            && self.observation(&prepared)?.is_some_and(|saved| {
                saved.evidence.worker.phase == ml_exp_core::managed::evidence::Phase::Finished
            })
            && !self.results_settled(&prepared)?)
    }
    fn results_settled(&self, prepared: &Prepared) -> Result<bool> {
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
    pub(super) fn receipt_exhausted(&self, prepared: &Prepared) -> Result<bool> {
        Ok(self.polling_samples(prepared)?.stop_without_receipt(true))
    }
    fn background_admitted(prepared: &Prepared) -> Result<()> {
        let (manifest, _) = prepared
            .request
            .prepared_content()
            .ok_or(Error::Authority)?;
        ml_exp_core::slurm::staging::admit(prepared.request.intent(), manifest.as_bytes())
            .map_err(why!(Error::Authority))?;
        Ok(())
    }
    pub(super) fn observation_ssh(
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
    const TERMINAL_POLL_TRIES: u32 = 5;

    // A saved sample describes the last probe, never a live queue position.
    fn collection_status(&self) -> &'static str {
        match self.phases.get("Collection") {
            None => "NO_SAMPLE",
            Some(_) if self.exhausted("Collection", COLLECT_TRIES) => "RETRIES_EXHAUSTED",
            Some(sample) if sample.error.as_deref() == Some("BUSY") => "LAST_BUSY",
            Some(sample) if sample.error.is_some() => "LAST_FAILED",
            Some(_) => "LAST_SUCCEEDED",
        }
    }
    fn exhausted(&self, phase: &str, limit: u32) -> bool {
        self.phases.get(phase).is_some_and(|s| s.failures >= limit)
    }
    fn stop_without_receipt(&self, succeeded: bool) -> bool {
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

#[cfg(test)]
mod terminal_settle_tests {
    use super::*;

    fn sample(failures: u32) -> Sample {
        Sample {
            at: "2026-12-06T17:00:00Z".into(),
            error: (failures > 0).then(|| "OBSERVATION_UNAVAILABLE".into()),
            failures,
            last_success_at: None,
        }
    }

    #[test]
    fn terminal_attempt_with_repeated_history_or_worker_failures_settles() {
        let mut s = Samples::default();
        assert!(!s.stop_without_receipt(false));
        s.phases.insert("History".into(), sample(4));
        assert!(!s.stop_without_receipt(false));
        s.phases.insert("History".into(), sample(5));
        assert!(s.stop_without_receipt(false));
        assert!(!s.stop_without_receipt(true));
        s.receipt_misses = 5;
        assert!(s.stop_without_receipt(true));
        assert!(!s.exhausted("Collection", 5));
        assert_eq!(s.collection_status(), "NO_SAMPLE");
        s.phases.insert("Collection".into(), sample(4));
        assert_eq!(s.collection_status(), "LAST_FAILED");
        s.phases.insert("Collection".into(), sample(5));
        assert!(s.exhausted("Collection", 5));
        assert_eq!(s.collection_status(), "RETRIES_EXHAUSTED");
        assert!(!s.exhausted("History", 8));

        let mut w = Samples::default();
        w.phases.insert("Worker".into(), sample(5));
        assert!(w.stop_without_receipt(false));
    }
}

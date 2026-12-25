//! Opt-in background sampling shares the explicit read-only effect paths.
//! Each tick performs at most one bounded RPC and releases the execution lock.
use super::*;
use crate::background::{Polled, Worker};
use ml_exp_core::{
    managed::evidence::Phase as WorkerPhase,
    polling::{Phase, Policy, Schedule},
    state::RunState,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const COLLECT_TRIES: u32 = 5;

#[cfg(test)]
mod model_tests;

mod sampling;

#[cfg(test)]
pub(super) fn model_receipt_exhausted(receipt_misses: u32) -> bool {
    Samples {
        receipt_misses,
        ..Samples::default()
    }
    .stop_without_receipt(true)
}

#[derive(Debug, PartialEq, Eq)]
enum Work {
    Probe,
    Skip,
    Collect,
}

// The observer interleaves actions on one thread. A saved scheduler observation
// survives failed refreshes, so it cannot establish freshness on its own.
#[derive(Default)]
struct PendingRounds(std::cell::RefCell<BTreeSet<String>>);

impl PendingRounds {
    fn begin_phase(&self, action: &str, phase: Phase) -> bool {
        match phase {
            Phase::Scheduler => {
                self.0.borrow_mut().remove(action);
                false
            }
            Phase::Worker | Phase::History => self.0.borrow().contains(action),
        }
    }

    fn record(&self, action: &str, phase: Phase, outcome: &Result<Value>) {
        let (Phase::Scheduler, Ok(value)) = (phase, outcome) else {
            return;
        };
        let status = &value["scheduler_observation"]["status"];
        if status["state"] == "QUEUED" && status["raw_state"] == "PENDING" {
            self.0.borrow_mut().insert(action.to_owned());
        }
    }
}

fn evidence_work(
    phase: Phase,
    state: RunState,
    raw: &str,
    worker: Option<WorkerPhase>,
    confirmed_pending: bool,
) -> Work {
    // A requeue also normalizes to Queued. Keep probing if execution was observed.
    if matches!(phase, Phase::Worker | Phase::History)
        && state == RunState::Queued
        && confirmed_pending
        && raw == "PENDING"
        && worker.is_none()
    {
        Work::Skip
    } else if phase == Phase::History
        && state.is_terminal()
        && worker == Some(WorkerPhase::Finished)
    {
        Work::Collect
    } else {
        Work::Probe
    }
}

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
    pending: PendingRounds,
    _checkpoints: [Worker; 2],
    limit: std::time::Duration,
}
impl Polled for Polling {
    fn schedule(&self) -> Schedule {
        Schedule::slurm()
    }

    fn discover(&self) -> Option<BTreeSet<String>> {
        match self.service.background_candidates() {
            Ok(found) => {
                self.pending
                    .0
                    .borrow_mut()
                    .retain(|action| found.contains(action));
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
        let confirmed_pending = self.pending.begin_phase(action, phase);
        let Ok((now, _)) = crate::projects::transition_context() else {
            return crate::background::Sample::Failed;
        };
        // Keep the one-RPC budget. Give a terminal worker a separate collection
        // turn even if its metrics history could not be read.
        let mut label = format!("{phase:?}");
        let outcome = match self
            .service
            .background_work(action, phase, confirmed_pending)
        {
            Ok(Work::Skip) => return crate::background::Sample::Skipped,
            Ok(Work::Collect) => {
                label = "Collection".into();
                self.service.collect_artifacts(action, stop)
            }
            Ok(Work::Probe) => self
                .service
                .background_sample(action, phase, &now, stop, self.limit),
            Err(error) => Err(error),
        };
        self.pending.record(action, phase, &outcome);
        let _ = self.service.background_report(
            Some(action),
            Some(&label),
            outcome.as_ref().map(|_| ()),
        );
        let ended = |value: &Value| {
            serde_json::from_value(value["scheduler_observation"]["status"]["state"].clone())
                .is_ok_and(RunState::is_terminal)
        };
        match outcome {
            // The receipt and the last log lines explain the end, so they come next.
            Ok(value)
                if phase == Phase::Scheduler
                    && ended(&value)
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
            pending: PendingRounds::default(),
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
            let reads_worker = matches!(phase, "Worker" | "History");
            let ended = if reads_worker {
                self.scheduler_observation(&prepared)?
                    .map(|saved| saved.observation.status.state)
                    .filter(|state| state.is_terminal())
            } else {
                None
            };
            if phase == "Worker"
                && !matches!(result, Err(Error::Busy))
                && ended == Some(RunState::Succeeded)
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
            // These failures settle an ended Attempt. While the job runs they are normal: it may
            // write no metrics at all, and the read after its end is the one that counts.
            let failures = if code.is_none() || (reads_worker && ended.is_none()) {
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
}

#[cfg(test)]
mod terminal_settle_tests;

#[cfg(test)]
mod unconfirmed_tests;

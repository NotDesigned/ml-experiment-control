//! Explicit read-only provider sampling and bounded local observation cache.
//! Frozen manifests, submission Actions and provider resources are never changed.
use super::*;
use crate::backends::slurm::{CallOutcome, call};
use crate::experiments::Snapshot;
use ml_exp_core::managed::{
    evidence::{Phase as WorkerPhase, Receipt, Training},
    remote::Evidence,
};
use serde::{Deserialize, Serialize};

mod listing;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Saved {
    request_sha256: String,
    observed_at: String,
    pub(super) evidence: Evidence,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) stdout_head: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) stderr_head: Vec<String>,
}
// A Slurm exit status is evidence about the batch job. Training success also
// requires an exact, validated worker receipt; publication has its own state.
fn completion(
    finished: bool,
    training: Option<Training>,
    verified: bool,
    exhausted: bool,
) -> &'static str {
    if !finished {
        return if exhausted {
            "UNVERIFIED"
        } else {
            "FINALIZING"
        };
    }
    match training {
        Some(Training::Completed) if verified => "SUCCEEDED",
        Some(Training::Failed) => "FAILED",
        Some(Training::TimedOut) => "TIMEOUT",
        Some(Training::Cancelled) => "CANCELLED",
        _ => "UNVERIFIED",
    }
}

fn receipt_completion(finished: bool, receipt: Option<&Receipt>, exhausted: bool) -> &'static str {
    completion(
        finished,
        receipt.map(|r| r.training),
        receipt.is_some_and(|r| r.succeeded() && r.process.exit_code == Some(0)),
        exhausted,
    )
}

fn listed_state(
    state: Option<&str>,
    worker: impl FnOnce() -> Result<&'static str>,
) -> Option<&str> {
    match state {
        Some("SUCCEEDED") => Some(worker().unwrap_or("UNVERIFIED")),
        _ => state,
    }
}

fn elapsed_seconds(raw: &str) -> Option<u64> {
    // squeue %M omits the hour for short jobs.
    if let Some((minutes, seconds)) = raw.split_once(':') {
        if !seconds.contains(':') {
            if !(1..=2).contains(&minutes.len())
                || seconds.len() != 2
                || !minutes
                    .bytes()
                    .chain(seconds.bytes())
                    .all(|b| b.is_ascii_digit())
            {
                return None;
            }
            let minutes = minutes.parse::<u64>().ok()?;
            let seconds = seconds.parse::<u64>().ok()?;
            return (minutes < 60 && seconds < 60).then_some(minutes * 60 + seconds);
        }
    }
    if raw == "00:00:00" {
        return Some(0);
    }
    ml_exp_core::slurm::walltime_seconds(raw).ok()
}

impl Service {
    pub(super) fn completion_state(&self, prepared: &Prepared) -> Result<&'static str> {
        self.completion_with_action(prepared, None)
    }

    fn completion_with_action(
        &self,
        prepared: &Prepared,
        action: Option<&Value>,
    ) -> Result<&'static str> {
        let saved = self.observation_with_action(prepared, action)?;
        let worker = saved.as_ref().map(|s| &s.evidence.worker);
        let finished = worker.is_some_and(|w| w.phase == WorkerPhase::Finished);
        let receipt = worker.and_then(|w| w.receipt.as_ref());
        Ok(receipt_completion(
            finished,
            receipt,
            !finished && self.receipt_exhausted(prepared)?,
        ))
    }

    fn observation_name(prepared: &Prepared) -> Result<String> {
        Ok(format!(
            "{}.observation.json",
            native::attempt_slot(
                &prepared.binding.project,
                &prepared.binding.run_id,
                &prepared.binding.attempt_id
            )?
        ))
    }
    pub(super) fn observation(&self, prepared: &Prepared) -> Result<Option<Saved>> {
        self.observation_with_action(prepared, None)
    }

    fn observation_with_action(
        &self,
        prepared: &Prepared,
        action: Option<&Value>,
    ) -> Result<Option<Saved>> {
        let name = Self::observation_name(prepared)?;
        if !self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            return Ok(None);
        }
        let identity = self
            .slots
            .regular_identity(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
            .ok_or(Error::Authority)?;
        if !identity.is_private_for(effective_uid()) || identity.mode & 0o077 != 0 {
            return Err(Error::Authority);
        }
        let bytes = self
            .slots
            .read_whole(OsStr::new(&name))
            .map_err(why!(Error::Authority))?;
        let saved: Saved = serde_json::from_slice(&bytes).map_err(why!(Error::Authority))?;
        if saved.request_sha256
            != prepared
                .request
                .identity()
                .map_err(why!(Error::Authority))?
                .request_sha256
        {
            return Err(Error::Authority);
        }
        time::OffsetDateTime::parse(
            &saved.observed_at,
            &time::format_description::well_known::Rfc3339,
        )
        .map_err(why!(Error::Authority))?;
        self.validate_observation(prepared, &saved.evidence, action)?;
        Ok(Some(saved))
    }
    // The list already read this immutable plan and committed execution.
    // Reuse it only within this row. Other reads still observe independently.
    pub(super) fn row_action<'a>(
        &self,
        prepared: &Prepared,
        cached: Option<&'a Value>,
    ) -> Result<std::borrow::Cow<'a, Value>> {
        let id = prepared.plan["action_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        match cached {
            Some(s) if s["action_id"] == id => Ok(std::borrow::Cow::Borrowed(s)),
            Some(_) => Err(Error::Authority),
            None => Ok(std::borrow::Cow::Owned(self.actions.observe(id)?)),
        }
    }

    fn validate_observation(
        &self,
        prepared: &Prepared,
        evidence: &Evidence,
        action: Option<&Value>,
    ) -> Result<()> {
        let snapshot = self.row_action(prepared, action)?;
        let job = snapshot["execution"]["result"]["submission"]["backend_job_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        if snapshot["execution"]["status"] != "VERIFIED" {
            return Err(Error::Conflict);
        }
        evidence
            .validate_scope(&prepared.request.intent().scope, job)
            .map_err(why!(Error::Authority))?;
        let (manifest, _) = prepared
            .request
            .prepared_content()
            .ok_or(Error::Authority)?;
        let plan =
            ml_exp_core::slurm::staging::admit(prepared.request.intent(), manifest.as_bytes())
                .map_err(why!(Error::Authority))?;
        let package = plan.managed;
        evidence
            .validate_config(&package.config)
            .map_err(why!(Error::Authority))
    }
    /// Refresh the already-owned exact job. No prepare, submit, cancel, claim,
    /// Action recovery or reconciliation is reachable from this operation.
    ///
    /// A job that waits in the queue has no worker to read. The scheduler answers for it.
    pub fn refresh(&self, action: &str, now: &str, cancelled: &AtomicBool) -> Result<Value> {
        let prepared = self.load(action)?;
        let has_worker = self.observation(&prepared)?.is_some();
        let scheduler = self
            .scheduler_observation(&prepared)?
            .map(|s| s.observation.status.state);
        ml_exp_core::polling::refresh_slurm(
            scheduler,
            has_worker,
            || {
                use ml_exp_core::polling::JobProbe;
                if self
                    .sample_scheduler(action, cancelled, Some(super::preparation::READ_WAIT))?
                    .is_none()
                {
                    return Ok(JobProbe::Unavailable(Error::SchedulerUnavailable {
                        worker_refreshed: has_worker,
                    }));
                }
                let saved = self
                    .scheduler_observation(&prepared)?
                    .ok_or(Error::Authority)?;
                Ok(if saved.observation.status.is_pending() {
                    JobProbe::Pending
                } else {
                    JobProbe::ActiveOrFinished
                })
            },
            || self.get(action, now),
            || self.refresh_with_limit(action, now, cancelled, Some(super::preparation::READ_WAIT)),
        )
    }
    pub(super) fn refresh_with_limit(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
        limit: Option<std::time::Duration>,
    ) -> Result<Value> {
        let observed =
            time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                .map_err(why!(Error::Configuration))?;
        let _lock = self.lock()?;
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let snapshot = self.actions.observe(action)?;
        if snapshot["execution"]["status"] != "VERIFIED" {
            return Err(Error::Conflict);
        }
        let job = snapshot["execution"]["result"]["submission"]["backend_job_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        let request =
            helper::Request::observe_worker(prepared.request.intent().clone(), job.into())
                .map_err(why!(Error::Authority))?;
        let (executor, backend) = self
            .backends
            .iter()
            .find(|(_, b)| b.profile.target == request.intent().target)
            .ok_or(Error::Authority)?;
        let ssh = Self::observation_ssh(backend, limit);
        let outcome = if backend.profile.kind.is_baremetal() {
            call(&ssh, &request, cancelled)
        } else {
            // Older helpers reject the extended read-only request before dispatch.
            let started = std::time::Instant::now();
            match call(&ssh, &request.clone().with_inodes(), cancelled) {
                Ok(CallOutcome::Uncertain {
                    reason:
                        crate::backends::slurm::Uncertainty::SshExit {
                            diagnostic: crate::backends::slurm::SshDiagnostic::Unclassified,
                        },
                    local,
                }) if local.stdout_bytes == 0
                    && local.exit_code.is_some_and(|code| (1..255).contains(&code))
                    && !cancelled.load(std::sync::atomic::Ordering::Relaxed) =>
                {
                    let remaining = ssh
                        .budget
                        .timeout
                        .checked_sub(started.elapsed())
                        .ok_or(Error::ObservationUnavailable)?;
                    call(
                        &Self::observation_ssh(backend, Some(remaining)),
                        &request,
                        cancelled,
                    )
                }
                result => result,
            }
        }
        .map_err(why!(Error::ObservationUnavailable))?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let reply = outcome.reply().ok_or(Error::ObservationUnavailable)?;
        let (mut evidence, inodes) = match reply.outcome {
            helper::ReplyOutcome::WorkerObserved { evidence } => (evidence, None),
            helper::ReplyOutcome::WorkerObservedWithStorage {
                evidence,
                fs_avail_inodes,
                fs_total_inodes,
            } => (evidence, Some((fs_avail_inodes, fs_total_inodes))),
            _ => return Err(Error::ObservationUnavailable),
        };
        self.validate_observation(&prepared, &evidence, None)?;
        let (prev_out_head, prev_err_head) = if let Some(previous) = self.observation(&prepared)? {
            evidence
                .follows(&previous.evidence)
                .map_err(why!(Error::ObservationConflict))?;
            evidence.retain_windows(&previous.evidence);
            (previous.stdout_head, previous.stderr_head)
        } else {
            (Vec::new(), Vec::new())
        };
        let stdout_head = crate::read_model::update_pinned_head(&prev_out_head, &evidence.stdout);
        let stderr_head = crate::read_model::update_pinned_head(&prev_err_head, &evidence.stderr);
        let saved = Saved {
            request_sha256: prepared
                .request
                .identity()
                .map_err(why!(Error::Authority))?
                .request_sha256,
            observed_at: now.into(),
            evidence: *evidence,
            stdout_head,
            stderr_head,
        };
        let bytes = serde_json::to_vec(&saved).map_err(why!(Error::Authority))?;
        let name = Self::observation_name(&prepared)?;
        if self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            self.slots
                .replace_regular(OsStr::new(&name), &bytes)
                .map_err(why!(Error::Uncertain))?;
        } else {
            self.slots
                .publish_new(OsStr::new(&name), &bytes)
                .map_err(why!(Error::Uncertain))?;
        }
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        if !backend.profile.kind.is_baremetal()
            && prepared.plan["preflight_summary"]["backend"].as_str() == Some(executor.as_str())
        {
            let worker = &saved.evidence.worker;
            let bytes = worker.fs_avail_bytes.zip(worker.fs_total_bytes);
            let clock = time::OffsetDateTime::now_utc;
            super::capacity::cache_shared_storage(
                &self.slots,
                executor,
                observed,
                bytes,
                inodes,
                clock,
            );
        }
        let mut lifecycle = json!({"phase":saved.evidence.worker.phase,"state":match saved.evidence.worker.phase {
            ml_exp_core::managed::evidence::Phase::Prepared => "STARTING",
            ml_exp_core::managed::evidence::Phase::Started => "RUNNING",
            ml_exp_core::managed::evidence::Phase::Finished => "DRAINING_METRICS",
        }});
        if matches!(saved.evidence.worker.phase, WorkerPhase::Started)
            && [&saved.evidence.stdout, &saved.evidence.stderr]
                .iter()
                .any(|w| w.text.contains("Traceback (most recent call last):"))
        {
            lifecycle["traceback_seen"] = json!(true);
        }
        self.journal_lifecycle(&prepared, lifecycle)?;
        if self.history_complete(&prepared)? {
            if let Some(receipt) = &saved.evidence.worker.receipt {
                self.journal_training_end(&prepared, receipt)?;
            }
        }
        let mut response = self.public(snapshot, now)?;
        response["worker_observation"] = json!({"status":"OBSERVED","phase":saved.evidence.worker.phase,"received_at":saved.observed_at,"provider_mutations":false,"source":"native-worker-observation"});
        Ok(response)
    }
}

#[cfg(test)]
mod completion_tests;

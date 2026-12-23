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
    pub fn refresh(&self, action: &str, now: &str, cancelled: &AtomicBool) -> Result<Value> {
        self.refresh_with_limit(action, now, cancelled, None)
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
        let CallOutcome::Receipt { reply, .. } = outcome else {
            return Err(Error::ObservationUnavailable);
        };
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
    /// GET projects only a previously accepted sample, never makes an RPC.
    pub fn apply_observation(&self, snapshot: &mut Snapshot) -> Result<()> {
        let ids: Vec<_> = snapshot
            .attempts
            .iter()
            .map(|v| v.attempt_id.clone())
            .collect();
        for id in ids {
            let Some(prepared) = self.saved_attempt(&snapshot.project, &snapshot.run_id, &id)?
            else {
                continue;
            };
            let Some(saved) = self.observation(&prepared)? else {
                continue;
            };
            crate::read_model::project_worker_with_heads(
                snapshot,
                &prepared.binding,
                &saved.evidence,
                &saved.stdout_head,
                &saved.stderr_head,
                prepared.plan["action_id"]
                    .as_str()
                    .ok_or(Error::Authority)?,
                &saved.observed_at,
            )
            .map_err(why!(Error::Authority))?;
        }
        Ok(())
    }

    /// Fast local-only metadata for project-wide Run listing (`ml-exp list`).
    /// Makes zero SSH/provider requests.
    pub fn run_list_meta(
        &self,
        project: &str,
        run: &str,
        attempt: Option<&str>,
    ) -> Result<Option<Value>> {
        self.run_list_meta_filtered(project, run, attempt, None)
    }

    pub fn run_list_meta_filtered(
        &self,
        project: &str,
        run: &str,
        attempt: Option<&str>,
        executor: Option<&str>,
    ) -> Result<Option<Value>> {
        let prepared = match attempt {
            Some(a) => self.saved_attempt(project, run, a)?,
            None => self.saved(project, run)?,
        };
        let Some(prepared) = prepared else {
            // A committed claim survives loss of the preparation slot. It can
            // explain uncertainty but cannot authorize execution or recovery.
            let Some(attempt) = attempt else {
                return Ok(None);
            };
            let Some(plan) = self.actions.pending_slurm_plan(project, run, attempt)? else {
                return Ok(None);
            };
            let Ok(facts) = self.facts(project, run) else {
                return Ok(None);
            };
            if facts.binding.attempt_id != attempt
                || executor.is_some_and(|wanted| wanted != facts.backend)
                || !matches!(facts.scheduler_state.as_str(), "UNKNOWN" | "NOT_SUBMITTED")
            {
                return Ok(None);
            }
            if plan["native_admission"]["binding"] != json!(facts.binding)
                || plan["execution_campaign_sha256"] != facts.binding.run_sha256
                || plan["preflight_summary"]["backend"] != facts.backend
                || self.saved_attempt(project, run, attempt)?.is_some()
            {
                return Ok(None);
            }
            return Ok(Some(json!({
                "attempt_id": attempt,
                "backend_id": facts.backend,
                "gpus": plan["preflight_summary"]["resources"]["gpus"],
                "created_at": plan["created_at"],
                "started_at": plan["execution"]["started_at"],
                "run_state": "UNCONFIRMED",
                "confirmation_reason": "MISSING_SLURM_PREPARATION"
            })));
        };
        let Some(action_id) = prepared.plan["action_id"].as_str() else {
            return Ok(None);
        };
        let backend_id = prepared
            .plan
            .pointer("/preflight_summary/backend")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if executor.is_some_and(|wanted| Some(wanted) != backend_id.as_deref()) {
            return Ok(None);
        }
        let action_doc = self.actions.observe(action_id).ok();
        let unconfirmed = action_doc.as_ref().is_some_and(|doc| {
            doc["action_id"] == action_id
                && doc["scope"]["project"] == project
                && doc["run_id"] == run
                && doc["attempt_id"] == prepared.binding.attempt_id
                && doc["operation"] == "SUBMIT_RUN"
                && matches!(
                    doc["execution"]["status"].as_str(),
                    Some("EXECUTING" | "RECONCILE_REQUIRED")
                )
        });
        let created_at = prepared
            .plan
            .get("created_at")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let started_at = action_doc
            .as_ref()
            .and_then(|d| d["execution"]["started_at"].as_str())
            .map(str::to_owned);
        let gpus = prepared
            .plan
            .pointer("/preflight_summary/resources/gpus")
            .and_then(Value::as_u64);

        let cancel_obs = self
            .cancellation_state(&prepared)
            .ok()
            .flatten()
            .filter(|c| c.termination_verified)
            .and_then(|c| c.observation);
        let sched_obs = self
            .scheduler_with_action(&prepared, action_doc.as_ref())
            .ok()
            .flatten()
            .map(|s| s.observation);
        let status_val = if let Some(c) = cancel_obs {
            serde_json::to_value(c.status).ok()
        } else if let Some(s) = sched_obs {
            serde_json::to_value(s.status).ok()
        } else {
            action_doc
                .as_ref()
                .and_then(|d| d.pointer("/execution/result/observation/status"))
                .cloned()
        };

        let state = status_val
            .as_ref()
            .and_then(|s| s["state"].as_str())
            .map(str::to_owned);
        let raw_state = status_val
            .as_ref()
            .and_then(|s| s["raw_state"].as_str())
            .map(str::to_owned);
        let partition = status_val
            .as_ref()
            .and_then(|s| s["partition"].as_str())
            .map(str::to_owned);
        let queue_note = status_val.as_ref().and_then(|s| {
            let reason = s
                .pointer("/queue/reason")
                .and_then(Value::as_str)
                .or_else(|| s["reason"].as_str());
            let pos = s.pointer("/queue/position").and_then(Value::as_u64);
            let tot = s.pointer("/queue/pending_total").and_then(Value::as_u64);
            let pos_prefix = match (pos, tot) {
                (Some(p), Some(t)) => Some(format!("pos {p}/{t}")),
                (Some(p), None) => Some(format!("pos {p}")),
                _ => None,
            };
            match (pos_prefix, reason) {
                (Some(px), Some(r)) => Some(format!("{px}: {r}")),
                (Some(px), None) => Some(px),
                (None, Some(r)) => Some(r.to_owned()),
                (None, None) => None,
            }
        });
        let elapsed = status_val
            .as_ref()
            .and_then(|s| s["elapsed"].as_str())
            .and_then(elapsed_seconds);
        // Keep scheduler state separate from a claim with no scheduler receipt.
        let phase = self.dispatch_phase(action_id).filter(|_| {
            status_val.is_none()
                && action_doc.as_ref().is_some_and(|d| {
                    matches!(
                        d["execution"]["status"].as_str(),
                        Some("PREPARED" | "EXECUTING")
                    )
                })
        });
        let run_state = if phase.is_some() {
            Some("SUBMITTING")
        } else if unconfirmed && status_val.is_none() {
            Some("UNCONFIRMED")
        } else {
            listed_state(state.as_deref(), || {
                self.completion_with_action(&prepared, action_doc.as_ref())
            })
        };

        Ok(Some(json!({
            "attempt_id": prepared.binding.attempt_id,
            "backend_id": backend_id,
            "partition": partition,
            "gpus": gpus,
            "state": state,
            "raw_state": raw_state,
            "queue_reason": phase.map(|p|p.label().to_owned()).or(queue_note),
            "created_at": created_at,
            "started_at": started_at,
            "run_state": run_state,
            "elapsed_seconds": elapsed,
        })))
    }
}

#[cfg(test)]
mod completion_tests {
    use super::*;

    #[test]
    fn model_completion_decisions() {
        use ml_exp_core::managed::evidence::{self, ProcessEvidence};
        for case in crate::model::graph("Completion") {
            let succeeded = case.state["schedulerOK"].as_bool().unwrap();
            let scheduler = if succeeded { "SUCCEEDED" } else { "RUNNING" };
            let misses = serde_json::from_value(case.state["misses"].clone()).unwrap();
            let exhausted = background::model_receipt_exhausted(misses);
            let worker = case.state["worker"].as_str().unwrap();
            if worker == "Missing" {
                assert_eq!(case.allows("WorkerMiss"), !exhausted, "{case:?}");
            }
            let mut receipt = Receipt {
                contract: evidence::CONTRACT.into(),
                identity: ml_exp_core::launch::Identity {
                    project: "demo".into(),
                    run_id: "train".into(),
                    attempt_id: "attempt-001".into(),
                },
                manifest_sha256: "a".repeat(64),
                process: ProcessEvidence {
                    exit_code: Some(0),
                    termination_signal: None,
                    timed_out: false,
                    cancelled: false,
                    error: None,
                    stdout_sha256: Some("b".repeat(64)),
                    stderr_sha256: Some("c".repeat(64)),
                    stdout_dropped_bytes: 0,
                    stderr_dropped_bytes: 0,
                },
                training: Training::Completed,
                download_available: false,
                runtime_environment_sha256: None,
            };
            match worker {
                "Missing" | "Clean" => (),
                "Failed" => receipt.process.exit_code = Some(7),
                "TimedOut" => receipt.process.timed_out = true,
                "Cancelled" => receipt.process.cancelled = true,
                "Invalid" => receipt.process.stdout_sha256 = None,
                _ => panic!("unknown worker evidence {worker}"),
            }
            receipt.training = evidence::training(&receipt.process);
            let check = |r: Option<&Receipt>| {
                let actual = listed_state(Some(scheduler), || {
                    Ok(receipt_completion(r.is_some(), r, exhausted))
                });
                assert_eq!(actual, case.state["display"].as_str(), "{case:?}");
            };
            check((worker != "Missing").then_some(&receipt));
            if worker == "Invalid" {
                // A nominally completed receipt with both logs still needs exit 0.
                receipt.process.stdout_sha256 = Some("b".repeat(64));
                receipt.process.exit_code = Some(7);
                check(Some(&receipt));
            }
        }
    }

    #[test]
    fn scheduler_success_requires_verified_training_and_preserves_failures() {
        assert_eq!(completion(false, None, false, false), "FINALIZING");
        assert_eq!(completion(false, None, false, true), "UNVERIFIED");
        assert_eq!(completion(true, None, false, false), "UNVERIFIED");
        assert_eq!(
            completion(true, Some(Training::Completed), false, false),
            "UNVERIFIED"
        );
        assert_eq!(
            completion(true, Some(Training::Failed), false, false),
            "FAILED"
        );
        assert_eq!(
            completion(true, Some(Training::TimedOut), false, false),
            "TIMEOUT"
        );
        assert_eq!(
            completion(true, Some(Training::Cancelled), false, false),
            "CANCELLED"
        );
        assert_eq!(
            completion(true, Some(Training::Completed), true, true),
            "SUCCEEDED"
        );
    }

    #[test]
    fn slurm_elapsed_excludes_observer_lag() {
        assert_eq!(elapsed_seconds("00:00:54"), Some(54));
        assert_eq!(elapsed_seconds("00:00:47"), Some(47));
        assert_eq!(elapsed_seconds("0:47"), Some(47));
        assert_eq!(elapsed_seconds("00:00"), Some(0));
        assert_eq!(elapsed_seconds("14:13"), Some(853));
        assert_eq!(elapsed_seconds("00:60"), None);
        assert_eq!(elapsed_seconds("0:7"), None);
        assert_eq!(elapsed_seconds("1-01:02:03"), Some(90123));
        assert_eq!(elapsed_seconds("00:00:00"), Some(0));
        assert_eq!(elapsed_seconds("Unknown"), None);
    }
}

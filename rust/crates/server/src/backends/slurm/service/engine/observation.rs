//! Explicit read-only provider sampling and bounded local observation cache.
//! Frozen manifests, submission Actions and provider resources are never changed.
use super::*;
use crate::backends::slurm::{CallOutcome, call};
use crate::experiments::Snapshot;
use ml_exp_core::managed::remote::Evidence;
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
impl Service {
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
        self.validate_observation(prepared, &saved.evidence)?;
        Ok(Some(saved))
    }
    fn validate_observation(&self, prepared: &Prepared, evidence: &Evidence) -> Result<()> {
        let snapshot = self.actions.observe(
            prepared.plan["action_id"]
                .as_str()
                .ok_or(Error::Authority)?,
        )?;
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
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == request.intent().target)
            .ok_or(Error::Authority)?;
        let outcome = call(&Self::observation_ssh(backend, limit), &request, cancelled)
            .map_err(why!(Error::ObservationUnavailable))?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let CallOutcome::Receipt { reply, .. } = outcome else {
            return Err(Error::ObservationUnavailable);
        };
        let helper::ReplyOutcome::WorkerObserved { mut evidence } = reply.outcome else {
            return Err(Error::ObservationUnavailable);
        };
        self.validate_observation(&prepared, &evidence)?;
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
        self.journal_lifecycle(
            &prepared,
            json!({"phase":saved.evidence.worker.phase,"state":match saved.evidence.worker.phase {
                ml_exp_core::managed::evidence::Phase::Prepared => "STARTING",
                ml_exp_core::managed::evidence::Phase::Started => "RUNNING",
                ml_exp_core::managed::evidence::Phase::Finished => "DRAINING_METRICS",
            }}),
        )?;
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
        let prepared = match attempt {
            Some(a) => self.saved_attempt(project, run, a)?,
            None => self.saved(project, run)?,
        };
        let Some(prepared) = prepared else {
            return Ok(None);
        };
        let Some(action_id) = prepared.plan["action_id"].as_str() else {
            return Ok(None);
        };
        let action_doc = self.actions.observe(action_id).ok();
        let created_at = prepared
            .plan
            .get("created_at")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let started_at = action_doc
            .as_ref()
            .and_then(|d| d["execution"]["started_at"].as_str())
            .map(str::to_owned);
        let backend_id = prepared
            .plan
            .pointer("/preflight_summary/backend")
            .and_then(Value::as_str)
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
            .scheduler_observation(&prepared)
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
        let worker_observed_at = self
            .observation(&prepared)
            .ok()
            .flatten()
            .map(|w| w.observed_at);

        Ok(Some(json!({
            "attempt_id": prepared.binding.attempt_id,
            "backend_id": backend_id,
            "partition": partition,
            "gpus": gpus,
            "state": state,
            "raw_state": raw_state,
            "queue_reason": queue_note,
            "created_at": created_at,
            "started_at": started_at,
            "worker_observed_at": worker_observed_at,
        })))
    }
}

//! Observed states for Run lists.
use super::*;

impl Service {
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

use super::*;
use ml_exp_core::records::{ActionKind, RunKind};
use std::collections::BTreeSet;

/// Normalize retained provider evidence to the shared status contract. A read
/// cannot infer an observation time or worker/process completion from it.
fn scheduler_evidence(observation: &Value, backend: &str, attempt: &str) -> Value {
    let mut detail = observation.clone();
    detail["backend"] = json!(backend);
    detail["backend_job_id"] = observation["job_id"].clone();
    detail["raw_state"] = observation["provider_state"].clone();
    json!({"state":observation["state"],"attempt_id":attempt,"detail":detail,
        "source":"native-cloud-outbox","as_of":null,"stale":null,"freshness":"UNKNOWN"})
}

use ml_exp_core::managed::remote::{Evidence, Problem, Window};

pub(super) fn log_mismatch(window: &Window, hash: &str) -> bool {
    let hex = hash.strip_prefix("sha256:").unwrap_or(hash);
    window.problem == Some(Problem::HashMismatch)
        || !canonical::valid_hex_sha256(hex)
        || (window.problem.is_none() && helper::sha256_bytes(window.text.as_bytes())[7..] != *hex)
}

fn receipt_diagnostic(e: &Evidence) -> Option<&'static str> {
    let receipt = e.worker.receipt.as_ref()?;
    let p = &receipt.process;
    if !receipt.succeeded() || p.exit_code != Some(0) {
        return None;
    }
    if p.termination_signal.is_some() {
        return Some("CONFLICTING_PROCESS_EXIT");
    }
    let empty_hash = helper::sha256_bytes(b"");
    let mut empty = p.stdout_dropped_bytes == 0 && p.stderr_dropped_bytes == 0;
    for (window, hash) in [
        (&e.stdout, p.stdout_sha256.as_deref()?),
        (&e.stderr, p.stderr_sha256.as_deref()?),
    ] {
        if log_mismatch(window, hash) {
            return Some("TRAINING_LOG_HASH_MISMATCH");
        }
        empty &= empty_hash[7..] == *hash.strip_prefix("sha256:").unwrap_or(hash);
    }
    empty.then_some("EMPTY_TRAINING_LOGS")
}

// Cloud observations are retired at provider termination. A missing receipt
// cannot promise another poll. A later exchange may still provide evidence.
fn cloud_verdict(
    state: &str,
    provider: &str,
    exchange: Option<(&Evidence, u64)>,
) -> Option<&'static str> {
    use ml_exp_core::managed::evidence::{Phase, Training};
    if state != "SUCCEEDED" || !matches!(provider, "Succeeded" | "SucceededReserving") {
        return None;
    }
    let Some((evidence, metric_records)) = exchange else {
        return Some("UNVERIFIED");
    };
    if evidence.worker.phase != Phase::Finished {
        return Some("UNVERIFIED");
    }
    let Some(receipt) = &evidence.worker.receipt else {
        return Some("UNVERIFIED");
    };
    Some(match receipt.training {
        Training::Completed if receipt.succeeded() && receipt.process.exit_code == Some(0) => {
            match receipt_diagnostic(evidence) {
                None => "SUCCEEDED",
                Some("EMPTY_TRAINING_LOGS") if metric_records > 0 => "SUCCEEDED",
                _ => "UNVERIFIED",
            }
        }
        Training::Cancelled => "CANCELLED",
        Training::TimedOut => "TIMEOUT",
        Training::Failed => "FAILED",
        _ => "UNVERIFIED",
    })
}

impl Service {
    pub fn apply_observation(
        &self,
        snapshot: &mut crate::experiments::Snapshot,
    ) -> cloud::Result<()> {
        // The caller holds the deletion guard, and this is the Run it already read.
        if RunKind::of(&snapshot.run.metadata) != RunKind::Cloud {
            return Ok(());
        }
        let attempts = snapshot
            .attempts
            .iter()
            .map(|a| a.attempt_id.clone())
            .collect::<Vec<_>>();
        for attempt in attempts {
            let Some(prepared) =
                self.saved_attempt(&snapshot.project, &snapshot.run_id, &attempt)?
            else {
                continue;
            };
            if let Some(saved) = self.exchange_saved(&prepared)? {
                crate::read_model::project_worker_with_heads(
                    snapshot,
                    &prepared.execution.binding,
                    &saved.evidence,
                    &saved.stdout_head,
                    &saved.stderr_head,
                    prepared.plan["action_id"]
                        .as_str()
                        .ok_or_else(cloud::Error::evidence)?,
                    &saved.observed_at,
                )
                .map_err(why!(cloud::Error::evidence()))?;
            }
        }
        self.apply_artifacts(snapshot)?;
        Ok(())
    }
    pub fn action_kind(&self, action: &str) -> cloud::Result<ActionKind> {
        Ok(ActionKind::of(&self.actions.observe(action).map_err(op)?))
    }
    pub fn handles_action(&self, action: &str) -> cloud::Result<bool> {
        Ok(self.action_kind(action)? == ActionKind::Cloud)
    }
    pub(super) fn view(
        &self,
        prepared: &Prepared,
        snapshot: Value,
        now: &str,
    ) -> cloud::Result<Value> {
        let mut result = ml_exp_core::operations::submission_view(&snapshot, now)
            .map_err(why!(cloud::Error::evidence()))?;
        if let Some(state) = self.outbox.optional_status(&prepared.execution.job)? {
            result["cloud_observation"] = state;
        }
        crate::renewal::decorate(&self.slots, result).map_err(io)
    }
    pub fn get(&self, action: &str, now: &str) -> cloud::Result<Value> {
        let prepared = self.load(action)?;
        self.view(&prepared, self.actions.observe(action).map_err(op)?, now)
    }
    /// Worker-reported evidence retained for one Submission. No provider request.
    /// `None` means the Action belongs to another backend service.
    pub fn submission_progress(&self, action: &str) -> cloud::Result<Option<Value>> {
        if !self.handles_action(action)? {
            return Ok(None);
        }
        let prepared = self.load(action)?;
        let binding = &prepared.execution.binding;
        let mut value = json!({"submission_id":action,"project":binding.project,
            "run_id":binding.run_id,"attempt_id":binding.attempt_id,"availability":"NOT_REPORTED"});
        if let Some(saved) = self.exchange_saved(&prepared)? {
            let inputs: Vec<Value> = saved.inputs.iter().map(|record| json!(record)).collect();
            // A failure outranks later progress; READY rows are the least informative.
            let selected = inputs
                .iter()
                .find(|row| row["phase"] == "FAILED")
                .or_else(|| inputs.iter().find(|row| row["phase"] != "READY"))
                .or_else(|| inputs.first());
            value["availability"] = json!("AVAILABLE");
            value["worker_phase"] =
                json!({"phase":saved.evidence.worker.phase,"observed_at":saved.observed_at});
            value["input_delivery"] = selected.cloned().unwrap_or(Value::Null);
            value["inputs"] = Value::Array(inputs);
        }
        if let Some(failure) = self.startup_failure(&prepared)? {
            value["startup_failure"] = failure;
        }
        Ok(Some(value))
    }
    /// The Submission of this Attempt, or of the current one, as a listing for clients
    /// without saved state.
    pub fn submissions_for_attempt(
        &self,
        project: &str,
        run: &str,
        attempt: Option<&str>,
    ) -> cloud::Result<Vec<Value>> {
        self.authority(project, run)?;
        Ok(match attempt {
            Some(id) => self.saved_attempt(project, run, id)?,
            None => self.saved(project, run)?,
        }
        .into_iter()
        .map(|prepared| {
            json!({"project":project,"run_id":run,
                    "attempt_id":prepared.execution.binding.attempt_id,
                    "submission_id":prepared.plan["action_id"]})
        })
        .collect())
    }
    pub fn for_run(&self, project: &str, run: &str, now: &str) -> cloud::Result<Value> {
        self.authority(project, run)?;
        let prepared = self.saved(project, run)?.ok_or_else(missing)?;
        self.get(
            prepared.plan["action_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?,
            now,
        )
    }
    /// Project accepted cached scheduler evidence only. Terminal scheduler state
    /// never manufactures training completion, metrics or downloadable results.
    pub fn project_view(
        &self,
        mut value: Value,
        project: &str,
        run: &str,
        attempt: Option<&str>,
        now: &str,
    ) -> cloud::Result<Value> {
        let selected = attempt
            .map(str::to_owned)
            .unwrap_or(self.current_attempt(project, run)?);
        let Some(prepared) = self.saved_attempt(project, run, &selected)? else {
            return Ok(value);
        };
        let submission = self.get(
            prepared.plan["action_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?,
            now,
        )?;
        value["native_submission"] = json!({"submission_id":submission["submission_id"],"status":submission["status"],"source":"native-cloud-action","next_action":submission["next_action"]});
        let (exchange, history) = self.observed_history(&prepared)?;
        if let Some(saved) = &exchange {
            value["worker_observation"] = json!({"status":"OBSERVED","phase":saved.evidence.worker.phase,"received_at":saved.observed_at,"source":"native-cloud-exchange","sequence":saved.sequence,"metrics_complete":history.complete,"metrics_invalid_lines":history.counts.invalid_lines,"checkpoint_diagnostic":saved.checkpoint_error});
            value["input_delivery"] = json!(saved.inputs);
        }
        let observation = &submission["cloud_observation"]["observation"];
        if observation.is_object() {
            value["evidence"]["scheduler"] =
                scheduler_evidence(observation, &prepared.execution.backend_id, &selected);
            if let Some(verdict) = cloud_verdict(
                observation["state"].as_str().unwrap_or_default(),
                observation["provider_state"].as_str().unwrap_or_default(),
                exchange
                    .as_ref()
                    .map(|s| (&s.evidence, history.counts.records)),
            ) {
                if let Some(code) = exchange
                    .as_ref()
                    .and_then(|s| receipt_diagnostic(&s.evidence))
                {
                    value["evidence"]["scheduler"]["detail"]["training_diagnostic"] = json!(code);
                }
                value["run_state"] = json!(verdict);
                value["evidence"]["scheduler"]["detail"]["run_state"] = json!(verdict);
            }
            if attempt.is_none() {
                if self.sends_the_next(&prepared, &submission["cloud_observation"]) {
                    value["native_submission"]["continuation_pending"] = json!(true);
                }
                value["scheduler_state"] = observation["state"].clone();
                value["is_terminal"] = json!(
                    serde_json::from_value::<ml_exp_core::state::RunState>(
                        observation["state"].clone()
                    )
                    .is_ok_and(|s| s.is_terminal())
                );
            } else if value["attempt"].is_object() {
                value["attempt"]["state"] = observation["state"].clone();
                value["attempt"]["backend_job_id"] = observation["job_id"].clone();
            }
        } else if matches!(
            submission["status"].as_str(),
            Some("EXECUTING" | "RECONCILE_REQUIRED")
        ) {
            value["evidence"]["scheduler"] = json!({"state":"UNKNOWN","attempt_id":selected,"diagnostic":"SUBMISSION_UNCERTAIN","source":"native-cloud-action","as_of":null,"stale":null,"freshness":"UNKNOWN"});
        }
        Ok(value)
    }

    /// Whether the observer is about to send the next Attempt after this ended one. This
    /// asks for the lists that the observer itself works from. A job of an agent can stand
    /// there too, but nothing ever follows it by itself.
    fn sends_the_next(&self, prepared: &Prepared, state: &Value) -> bool {
        let action = prepared.plan["action_id"].as_str().unwrap_or_default();
        let listed = |found: cloud::Result<BTreeSet<String>>| {
            found.is_ok_and(|actions| actions.contains(action))
        };
        has_ended(state)
            && state["observation"]["state"] != "SUCCEEDED"
            && !self.is_agent(prepared)
            && (listed(self.pending_continuations()) || listed(self.pending_preempt_retries()))
    }
    fn is_agent(&self, prepared: &Prepared) -> bool {
        self.try_backend(&prepared.execution.backend_id)
            .is_some_and(|b| b.adapter.profile.is_agent())
    }

    /// Fast local-only metadata for project-wide Run listing (`ml-exp list`).
    /// Makes zero external provider requests.
    pub fn run_list_meta(
        &self,
        project: &str,
        run: &str,
        attempt: Option<&str>,
    ) -> cloud::Result<Option<Value>> {
        self.run_list_meta_inner(project, run, attempt, true, None)
    }

    /// Without the Action's status, which is slow to read for hundreds of Runs.
    pub fn run_list_meta_filtered(
        &self,
        project: &str,
        run: &str,
        attempt: Option<&str>,
        executor: Option<&str>,
    ) -> cloud::Result<Option<Value>> {
        self.run_list_meta_inner(project, run, attempt, false, executor)
    }

    fn run_list_meta_inner(
        &self,
        project: &str,
        run: &str,
        attempt: Option<&str>,
        include_action: bool,
        executor: Option<&str>,
    ) -> cloud::Result<Option<Value>> {
        let selected = match attempt {
            Some(a) => a.to_owned(),
            None => match self.current_attempt(project, run) {
                Ok(a) => a,
                Err(_) => return Ok(None),
            },
        };
        let Some(prepared) = self.saved_attempt(project, run, &selected)? else {
            return Ok(None);
        };
        if executor.is_some_and(|wanted| wanted != prepared.execution.backend_id.as_str()) {
            return Ok(None);
        }
        let action_doc = if include_action {
            let action_id = prepared.plan["action_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?;
            self.actions.observe(action_id).ok()
        } else {
            None
        };
        let created_at = prepared
            .plan
            .get("created_at")
            .and_then(Value::as_str)
            .or_else(|| {
                action_doc
                    .as_ref()
                    .and_then(|d| d["execution"]["started_at"].as_str())
            })
            .map(str::to_owned);
        let exec_started = action_doc
            .as_ref()
            .and_then(|d| d["execution"]["started_at"].as_str())
            .map(str::to_owned);
        let outbox = self.outbox.optional_status(&prepared.execution.job)?;
        let obs = outbox.as_ref().map(|o| &o["observation"]);
        let state = obs.and_then(|o| o["state"].as_str()).map(str::to_owned);
        let provider_state = obs
            .and_then(|o| o["provider_state"].as_str())
            .map(str::to_owned);
        let queue_reason = obs
            .and_then(|o| {
                let q = &o["queue"];
                q["reason_code"]
                    .as_str()
                    .or_else(|| q["reason"].as_str())
                    .or_else(|| q["sub_status"].as_str())
                    .or_else(|| q["status"].as_str())
            })
            .map(str::to_owned);
        let (exchange, history) = self.observed_history(&prepared)?;
        let run_state = cloud_verdict(
            state.as_deref().unwrap_or_default(),
            provider_state.as_deref().unwrap_or_default(),
            exchange
                .as_ref()
                .map(|s| (&s.evidence, history.counts.records)),
        );
        let worker_observed_at = exchange.as_ref().map(|s| s.observed_at.clone());
        let worker_phase = exchange
            .as_ref()
            .and_then(|s| serde_json::to_value(s.evidence.worker.phase).ok());
        let startup_failure = self
            .startup_failure(&prepared)?
            .and_then(|v| v["message"].as_str().map(str::to_owned));
        let is_agent = self.is_agent(&prepared);
        let clock = self.clock(&prepared.execution.job);
        let allocation = if is_agent {
            "agent"
        } else {
            prepared.execution.allocation.name()
        };
        Ok(Some(json!({
            "attempt_id": selected,
            "agent_timing": if is_agent && include_action {self.agent_broker.attempt_timing(&prepared.execution.job)}else{None},
            "allocation": allocation,
            "gpus": prepared.execution.job.gpus,
            "backend_id": prepared.execution.backend_id,
            "state": state,
            "provider_state": provider_state,
            "run_state":run_state,
            "metrics_complete":history.complete,
            "metrics_invalid_lines":exchange.as_ref().map(|_| history.counts.invalid_lines),
            "queue_reason": queue_reason,
            "startup_failure": startup_failure,
            "created_at": created_at,
            "started_at": exec_started,
            "running_at": clock.running_at,
            "finished_at": clock.finished_at,
            "worker_observed_at": worker_observed_at,
            "worker_phase": worker_phase,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_success_without_a_receipt_has_no_promised_followup_poll() {
        for native in ["Succeeded", "SucceededReserving"] {
            assert_eq!(cloud_verdict("SUCCEEDED", native, None), Some("UNVERIFIED"));
        }
        assert_eq!(cloud_verdict("SUCCEEDED", "", None), None);
        assert_eq!(cloud_verdict("RUNNING", "Running", None), None);
    }

    #[test]
    fn silent_cloud_success_distinguishes_empty_missing_and_conflicting_logs() {
        let empty = json!({"text":"","offset_bytes":0,"total_bytes":0,"problem":null});
        let digest = helper::sha256_bytes(b"")[7..].to_owned();
        let identity = json!({"project":"demo","run_id":"trial","attempt_id":"attempt-001"});
        let contract = ml_exp_core::managed::evidence::CONTRACT;
        let mut e: Evidence = serde_json::from_value(json!({
            "contract":ml_exp_core::managed::remote::OBSERVATION_CONTRACT,
            "config_sha256":digest,"job_id":"job-1","stdout":empty,"stderr":empty,"metrics":empty,
            "worker":{"contract":contract,"identity":identity,"manifest_sha256":digest,
                "phase":"FINISHED","safe_to_retry":false,
                "receipt":{"contract":contract,"identity":identity,"manifest_sha256":digest,
                    "training":"COMPLETED","download_available":false,
                    "process":{"exit_code":0,"termination_signal":null,"timed_out":false,
                        "cancelled":false,"error":null,"stdout_sha256":digest,"stderr_sha256":digest,
                        "stdout_dropped_bytes":0,"stderr_dropped_bytes":0}}}
        })).unwrap();
        let verdict = |e: &Evidence| cloud_verdict("SUCCEEDED", "Succeeded", Some((e, 1)));
        let silent = cloud_verdict("SUCCEEDED", "Succeeded", Some((&e, 0)));
        assert_eq!(silent, Some("UNVERIFIED"));
        assert_eq!(verdict(&e), Some("SUCCEEDED"));
        assert_eq!(receipt_diagnostic(&e), Some("EMPTY_TRAINING_LOGS"));
        for problem in [Problem::Missing, Problem::Unavailable, Problem::Changed] {
            let mut next = e.clone();
            next.stderr.problem = Some(problem);
            next.follows(&e).unwrap();
            let state = cloud_verdict("SUCCEEDED", "Succeeded", Some((&next, 0)));
            assert_eq!(state, Some("UNVERIFIED"));
            assert_eq!(receipt_diagnostic(&next), Some("EMPTY_TRAINING_LOGS"));
            assert_eq!(verdict(&next), Some("SUCCEEDED"));
        }
        e.stderr.problem = Some(Problem::HashMismatch);
        assert_eq!(verdict(&e), Some("UNVERIFIED"));
        assert_eq!(receipt_diagnostic(&e), Some("TRAINING_LOG_HASH_MISMATCH"));
        e.stderr.problem = None;
        e.stdout.text = "x".into();
        e.stdout.total_bytes = 1;
        assert_eq!(verdict(&e), Some("UNVERIFIED"));
        let p = &mut e.worker.receipt.as_mut().unwrap().process;
        p.stdout_sha256 = Some(helper::sha256_bytes(b"x")[7..].to_owned());
        assert_eq!(verdict(&e), Some("SUCCEEDED"));
        assert_eq!(receipt_diagnostic(&e), None);
        let p = &mut e.worker.receipt.as_mut().unwrap().process;
        p.termination_signal = Some(15);
        assert_eq!(verdict(&e), Some("UNVERIFIED"));
    }

    #[test]
    fn cloud_scheduler_summary_retains_job_native_state_and_queue_without_worker_claims() {
        let observation = json!({"job_id":"dlc123","provider_state":"EnvPreparing","state":"STARTING",
            "queue":{"code":"roleMaximumResource","reason":"GPU allowance exhausted"}});
        let layer = scheduler_evidence(&observation, "pai-cpu", "attempt-002");
        assert_eq!(layer["attempt_id"], "attempt-002");
        assert_eq!(layer["detail"]["backend"], "pai-cpu");
        assert_eq!(layer["detail"]["backend_job_id"], "dlc123");
        assert_eq!(layer["detail"]["raw_state"], "EnvPreparing");
        assert_eq!(layer["detail"]["queue"], observation["queue"]);
        assert!(layer["as_of"].is_null());
        assert!(layer["stale"].is_null());
        assert_eq!(layer["freshness"], "UNKNOWN");
        assert!(layer.get("worker").is_none());
        assert!(layer.get("process").is_none());
    }
}

//! Build the status document and apply late delivery evidence.
use super::*;

pub(super) fn training_diagnostic(detail: &Value) -> Option<&str> {
    let code = detail["training_diagnostic"].as_str()?;
    match code {
        "EMPTY_TRAINING_LOGS" if detail["run_state"] == "SUCCEEDED" => Some(code),
        "EMPTY_TRAINING_LOGS"
        | "TRAINING_LOG_HASH_MISMATCH"
        | "CONFLICTING_PROCESS_EXIT"
        | "REQUIRED_METRICS_UNVERIFIED"
            if detail["run_state"] == "UNVERIFIED" =>
        {
            Some(code)
        }
        _ => None,
    }
}

impl Flow {
    pub(super) fn finish(self) -> Value {
        let (scheduler, process, worker) = self.receipt_layers();
        let model = self.layer("model");
        let scheduler_detail = mapping(&scheduler["detail"]);
        let scheduler_unknown = json!(if self.materialized {
            "UNKNOWN"
        } else {
            "NOT_SUBMITTED"
        });
        let queue = otherwise(
            &mapping(&self.progress["queue"]),
            mapping(&scheduler_detail["queue"]),
        );
        let training = mapping(&self.collection["training"]);
        let mut model_view = json!({"state":model["state"],"step":mapping(&model["detail"])["step"],"last_metric":otherwise(&model["detail"],Value::Null),
            "observed_at":model["as_of"],"stale":get_or(&model,"stale",json!(true)),
            "metric_record":if truth(&model["detail"]){json!({"source":if model.get("freshness").is_some(){otherwise(&model["source"],json!("indexed-model"))}else{json!("indexed-model")},"sequence":null,"event_id":null})}else{Value::Null}});
        let metric = mapping(&self.progress["last_metric"]);
        let observation = mapping(&metric["observation"]);
        if model["state"].is_null() && truth(&observation) {
            let step = &observation["step"];
            let timestamp = &observation["timestamp"];
            model_view = json!({"state":if step.is_null(){"present".into()}else{format!("step {}",ml_exp_core::metrics::json_text(step))},"step":step,
                "last_metric":observation,"metric_record":{"sequence":metric["sequence"],"event_id":metric["event_id"],"source":metric["source"]},
                "observed_at":timestamp,"stale":if timestamp.is_null(){json!(true)}else{Value::Null}});
        }
        let progress_keys = [
            "availability",
            "phase",
            "message",
            "phase_started_at",
            "last_progress_unix",
            "seconds_since_progress",
            "no_progress_warning",
            "diagnostic",
            "error",
        ];
        let progress = Value::Object(
            progress_keys
                .into_iter()
                .filter_map(|key| self.progress.get(key).map(|v| (key.to_owned(), v.clone())))
                .collect(),
        );
        let mut value = json!({"project":self.reference.project,"run_id":self.reference.run_id,"attempt_id":self.attempt,"preparation":self.preparation,
            "scheduler":{"state":otherwise(&scheduler["state"],scheduler_unknown),
                "backend":scheduler_detail["backend"],"job_id":scheduler_detail["backend_job_id"],"native_state":scheduler_detail["raw_state"],
                "observed_at":scheduler["as_of"],"stale":get_or(&scheduler,"stale",json!(true)),"reason":otherwise(&queue["reason"],otherwise(&scheduler_detail["reason"],scheduler_detail["pending_reason"].clone()))},
            "training":{"status":get_or(&training,"status",json!("UNKNOWN")),"exit_code":training["exit_code"],"process_state":process["state"],"observed_at":process["as_of"],"stale":get_or(&process,"stale",json!(true))},
            "publication":{"status":get_or(&self.collection,"status",json!("NOT_OBSERVED")),"phase":self.collection["phase"],"download_available":self.collection["status"]=="AVAILABLE"&&self.collection["verification"]=="SHA256_VERIFIED"&&self.collection["download_available"]==true,
                "diagnostic":self.collection["diagnostic"],"error":self.collection_error},
            "verification":{"status":get_or(&self.collection,"verification",json!("NOT_OBSERVED"))},"progress":progress,
            "queue":otherwise(&queue,Value::Null),"worker":{"state":worker["state"],"observed_at":worker["as_of"],"stale":get_or(&worker,"stale",json!(true))},
            "model":model_view,"input_delivery":self.progress["input_delivery"],"worker_phase":self.progress["worker_phase"]});
        if let Some(code) = scheduler_detail["exit_code"].as_str() {
            value["scheduler"]["exit_code"] = json!(code);
        }
        let launch_error = [
            &training["launch_error"],
            &self.collection["process"]["launch_error"],
            &process["detail"]["launch_error"],
        ]
        .into_iter()
        .find(|v| v.is_object())
        .cloned();
        if let Some(err_obj) = launch_error {
            if value["training"]["status"] == "UNKNOWN" {
                value["training"]["status"] = json!("FAILED");
            }
            value["training"]["launch_error"] = err_obj;
            let run_meta = &self.run["manifest"]["metadata"];
            let cmd_opt = training["launch_command"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| {
                    let is_tr = run_meta["native_cloud"]["torchrun"] == true
                        || run_meta["native_creation"]["torchrun"] == true;
                    if is_tr {
                        Some("torchrun".into())
                    } else {
                        run_meta["command"]
                            .as_array()
                            .and_then(|a| a.first())
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                    }
                });
            if let Some(cmd) = cmd_opt {
                value["training"]["launch_command"] = json!(cmd);
            }
        }
        if let Some(sig) = self.collection["process"]["termination_signal"]
            .as_i64()
            .or_else(|| process["detail"]["termination_signal"].as_i64())
        {
            value["training"]["termination_signal"] = json!(sig);
        }
        // Only a worker that never reported says this, so it is no Run state.
        if self.progress["startup_failure"].is_object() {
            value["startup_failure"] = self.progress["startup_failure"].clone();
        }
        // What the frozen Run says it was made from, for telling results apart.
        let run = &self.run["manifest"]["metadata"];
        if run["source_id"].is_string() {
            let mut identity = json!({"environment_source_id":run["source_id"],
                "runtime_id":run["container"]["runtime_id"],"image_id":run["image_id"]});
            if let Some(mounts) = run["native_cloud"]["oss_mounts"].as_object() {
                identity["oss_datasets"] = json!(mounts.keys().collect::<Vec<_>>());
            }
            if run["code_source_id"].is_string() {
                identity["code_source_id"] = run["code_source_id"].clone();
            }
            value["identity"] = identity;
        }
        if self.run.get("shape").is_some_and(Value::is_object) {
            value["shape"] = self.run["shape"].clone();
        }
        if self.run.get("timing").is_some_and(Value::is_object)
            && (self.run["timing"]["attempt_id"].is_null()
                || self.run["timing"]["attempt_id"] == value["attempt_id"])
        {
            value["timing"] = self.run["timing"].clone();
            if value["attempt_id"].is_null() || value["timing"]["attempt_id"] != value["attempt_id"]
            {
                if let Some(timing) = value["timing"].as_object_mut() {
                    timing.remove("confirmation_reason");
                    timing.remove("confirmation_wait_seconds");
                }
            }
            if let Some(reason) = value["timing"]
                .as_object_mut()
                .and_then(|t| t.remove("agent_reason"))
                .filter(Value::is_string)
            {
                value["scheduler"]["reason"] = reason;
            }
        }
        annotate_submission(&mut value, &self.run);
        if self.run["native_submission"]["continuation_pending"] == true
            && current_submission(&self.run, &value["attempt_id"]).is_some()
        {
            value["continuation_pending"] = json!(true);
        }
        apply_delivery_failure(&self.run, &mut value);
        annotate_training(&mut value);
        apply_run_state(&mut value, &scheduler_detail["run_state"]);
        if value["run_state"] == scheduler_detail["run_state"] {
            if let Some(code) = training_diagnostic(&scheduler_detail) {
                value["training"]["diagnostic"] = json!(code);
            }
        }
        if let Some(prep) = self.evidence.get("preparation") {
            let pending = observation::pending_preparation(&self.reference, prep)
                .filter(|_| !self.materialized && self.attempt.is_none() && !truth(&self.run));
            // Preserve the eligibility decision without exposing the Submission payload.
            value["preparation"]["pending_preparation"] = json!(pending.is_some());
            value["preparation"]["pending_image"] = json!(pending == Some("PREPARING_IMAGE"));
            if let Some(state) = pending {
                value["run_state"] = json!(state);
            } else if let Some(stopped) = observation::stopped_preparation(&self.reference, prep)
                .filter(|_| !self.materialized && self.attempt.is_none() && !truth(&self.run))
            {
                value["run_state"] = json!(stopped.state);
            }
        }
        annotate_publication(&mut value, &self.collection);
        if self
            .run
            .get("eval_metrics")
            .and_then(Value::as_object)
            .is_some_and(|m| !m.is_empty())
        {
            value["eval_metrics"] = self.run["eval_metrics"].clone();
            if let Some(rules) = self.run.get("display") {
                value["display"] = rules.clone();
            }
        }
        if self.details {
            value["evidence"] = Value::Object(self.evidence);
        }
        value
    }
}

pub(super) fn apply_delivery_failure(run: &Value, value: &mut Value) {
    let native = &run["native_submission"];
    if native["status"] != "PREPARED"
        || native["source"] != "native-action-commit"
        || native["submission_id"]
            .as_str()
            .is_none_or(|id| ml_exp_core::operations::validate_action_id(id).is_err())
        || run["project"] != value["project"]
        || run["run_id"] != value["run_id"]
        || !value["attempt_id"].is_string()
        || run["current_attempt_id"] != value["attempt_id"]
        || !matches!(
            value["scheduler"]["state"].as_str(),
            Some("NOT_SUBMITTED" | "UNKNOWN")
        )
    {
        return;
    }
    if let Ok(reason) = serde_json::from_value::<ml_exp_core::slurm::delivery::DeliveryFailure>(
        native["delivery_failure"].clone(),
    ) {
        value["delivery_failure"] =
            json!({"code":reason.code(),"reason":reason,"detail":reason.detail()});
    }
}

#[test]
fn prepared_delivery_failure_survives_status_without_changing_scheduler_state() {
    let run = json!({"project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
        "evidence":{"scheduler":{"state":"NOT_SUBMITTED"}}});
    let mut submission = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
        "submission_id":"action-0123456789abcdef","operation":"SUBMIT_RUN",
        "status":"PREPARED","execution":{"status":"PREPARED"},"delivery_failure":"CONNECTION_FAILED"});
    let projected =
        ml_exp_core::first_submission::native::project_run(run.clone(), &submission).unwrap();
    let original = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
        "scheduler":{"state":"NOT_SUBMITTED"}});
    let mut status = original.clone();
    apply_delivery_failure(&projected, &mut status);
    assert_eq!(status["scheduler"], original["scheduler"]);
    assert_eq!(
        crate::presentation::compact_status_json(&status)["delivery_failure"]["code"],
        "SLURM_DELIVERY_UNCONFIRMED"
    );
    let rendered = crate::presentation::concise_status_for(&status, true).unwrap();
    assert!(rendered.contains("SSH connection to the Slurm gateway failed"));
    for (attempt, state) in [("attempt-002", "NOT_SUBMITTED"), ("attempt-001", "RUNNING")] {
        let mut other = original.clone();
        other["attempt_id"] = json!(attempt);
        other["scheduler"]["state"] = json!(state);
        apply_delivery_failure(&projected, &mut other);
        assert!(other.get("delivery_failure").is_none());
    }
    let mut invalid = projected;
    invalid["native_submission"]["submission_id"] = json!("invalid");
    let mut other = original.clone();
    apply_delivery_failure(&invalid, &mut other);
    assert!(other.get("delivery_failure").is_none());

    submission["delivery_failure"] = json!("UNCONFIRMED");
    let generic =
        ml_exp_core::first_submission::native::project_run(run.clone(), &submission).unwrap();
    apply_delivery_failure(&generic, &mut other);
    let rendered = crate::presentation::concise_status_for(&other, true).unwrap();
    assert!(rendered.contains("SLURM_DELIVERY_UNCONFIRMED"));
    assert!(!rendered.contains("SSH connection"));
    assert_eq!(other["scheduler"], original["scheduler"]);

    submission["delivery_failure"] = json!("untrusted text");
    let rejected = ml_exp_core::first_submission::native::project_run(run, &submission).unwrap();
    assert!(
        rejected["native_submission"]
            .get("delivery_failure")
            .is_none()
    );
}

// Use only a server-confirmed binding. The last submission for a run can be
// from an earlier attempt, even when the current attempt has no submission.
pub(super) fn annotate_submission(value: &mut Value, run: &Value) {
    if value["project"] != run["project"] || value["run_id"] != run["run_id"] {
        return;
    }
    let native = &run["native_submission"];
    if let Some(phase) = serde_json::from_value::<ml_exp_core::slurm::delivery::DispatchPhase>(
        native["dispatch_phase"].clone(),
    )
    .ok()
    .filter(|_| {
        native["source"] == "native-action-commit"
            && current_submission(run, &value["attempt_id"]).is_some()
            && native["next_action"] == "WAIT"
            && matches!(native["status"].as_str(), Some("PREPARED" | "EXECUTING"))
    }) {
        value["dispatch_phase"] = json!(phase);
        value["submission_status"] = json!("SUBMITTING");
    } else if let Some(id) = reconcile_submission(run, &value["attempt_id"]) {
        value["reconcile_submission"] = json!(id);
    } else if let Some(id) = current_submission(run, &value["attempt_id"]) {
        if native["status"] == "EXECUTING" {
            // The server may have stopped before it saved the reply. Then only a
            // reconciliation finds the job.
            value["submission_status"] = json!("EXECUTING");
            value["reconcile_submission"] = json!(id);
        } else if native["source"] == "native-action-commit"
            && native["status"] == "PREPARED"
            && native["next_action"] == "EXECUTE"
        {
            value["submission_status"] = json!("PREPARED");
        }
    }
}

pub(super) fn reconcile_submission<'a>(run: &'a Value, attempt: &Value) -> Option<&'a str> {
    if run["native_submission"]["status"] != "RECONCILE_REQUIRED" {
        return None;
    }
    current_submission(run, attempt)
}

pub(super) fn current_submission<'a>(run: &'a Value, attempt: &Value) -> Option<&'a str> {
    if !attempt.is_string() || run["current_attempt_id"] != *attempt {
        return None;
    }
    run["native_submission"]["submission_id"]
        .as_str()
        .filter(|id| ml_exp_core::operations::validate_action_id(id).is_ok())
}

#[test]
fn ready_preparation_does_not_hide_slurm_submission_during_an_outage() {
    use crate::presentation::concise_status_for;
    use ml_exp_core::first_submission::native::project_run;

    for (status, expected) in [
        ("PREPARED", "SUBMISSION_PREPARED"),
        ("EXECUTING", "SUBMITTING"),
        ("RECONCILE_REQUIRED", "UNKNOWN"),
    ] {
        let run = project_run(
            json!({"project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
                "evidence":{"scheduler":{"attempt_id":"attempt-001","state":"NOT_SUBMITTED"}}}),
            &json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
                "operation":"SUBMIT_RUN","submission_id":"action-0123456789abcdef",
                "status":status,"execution":{"status":status},
                "next_action":if status == "PREPARED" {"EXECUTE"} else {"WAIT"}}),
        )
        .unwrap();
        let mut value = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
            "scheduler":run["evidence"]["scheduler"],
            "preparation":{"status":"READY","phase":"SUBMISSION_PREPARED",
                "runtime":{"status":"EXISTING"}}});
        for key in ["project", "run_id", "attempt_id"] {
            let mut other = value.clone();
            other[key] = json!("other");
            annotate_submission(&mut other, &run);
            assert!(other.get("submission_status").is_none());
            assert!(other.get("reconcile_submission").is_none());
        }

        annotate_submission(&mut value, &run);
        let shown = concise_status_for(&value, false).unwrap();
        assert!(shown.contains(&format!("State: {expected}")), "{shown}");
        assert!(shown.contains("before resubmitting"), "{shown}");
        assert_eq!(shown.contains("reconcile"), status != "PREPARED");
        value["scheduler"] = json!({"state":"SUCCEEDED","job_id":"42"});
        let done = concise_status_for(&value, false).unwrap();
        assert!(done.contains("State: SUCCEEDED"));
        assert!(!done.contains("resubmitting"));
    }
}

#[test]
fn reconciliation_requires_an_uncertain_current_attempt() {
    let mut run = json!({"current_attempt_id":"attempt-002","native_submission":{"status":"RECONCILE_REQUIRED","submission_id":"action-0123456789abcdef"}});
    assert_eq!(
        reconcile_submission(&run, &json!("attempt-002")),
        Some("action-0123456789abcdef")
    );
    assert_eq!(reconcile_submission(&run, &json!("attempt-001")), None);
    run["native_submission"]["status"] = json!("VERIFIED");
    assert_eq!(reconcile_submission(&run, &json!("attempt-002")), None);
}

// The scheduler layer is exact-attempt scoped. Never take a verdict from a
// different attempt or infer training success from downloadable artifacts.
pub(super) fn apply_run_state(v: &mut Value, verdict: &Value) {
    if v["scheduler"]["state"] != "SUCCEEDED"
        || (verdict.is_null()
            && v["scheduler"]["native_state"] != "COMPLETED"
            && !matches!(
                v["scheduler"]["native_state"].as_str(),
                Some("Succeeded" | "SucceededReserving")
            ))
    {
        return;
    }
    let state = match verdict.as_str() {
        Some("FAILED" | "CANCELLED" | "TIMEOUT" | "UNVERIFIED" | "FINALIZING") => verdict.clone(),
        _ if v["training"]["status"] == "FAILED" => json!("FAILED"),
        _ if v["training"]["status"] == "TIMED_OUT" => json!("TIMEOUT"),
        _ if v["training"]["status"] == "CANCELLED" => json!("CANCELLED"),
        _ if v["worker"]["state"] == "FINISHED"
            && v["training"]["status"] == "COMPLETED"
            && v["training"]["exit_code"] == 0 =>
        {
            json!("SUCCEEDED")
        }
        // Legacy cloud servers have no bounded receipt poll after termination.
        _ if matches!(
            v["scheduler"]["native_state"].as_str(),
            Some("Succeeded" | "SucceededReserving")
        ) =>
        {
            json!("UNVERIFIED")
        }
        // Older servers omit the verdict. Separate GETs can also straddle the receipt.
        _ => json!("FINALIZING"),
    };
    if state == "FINALIZING" || state == "UNVERIFIED" {
        v["training"]["diagnostic"] = json!("SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT");
    }
    v["run_state"] = state;
}

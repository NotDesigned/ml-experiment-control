//! Bind a reply to the submission that was asked for.
use super::*;

/// Whether the plan leaves an Attempt for the server to choose.
pub(super) fn leaves_attempt(plan: &Plan) -> bool {
    match &plan.expected {
        Expected::Checkpoints { attempt, .. } => attempt.is_none(),
        Expected::Retry { request, .. } => request.unresolved(),
        Expected::Creation { request, .. } => request
            .resume_from
            .as_ref()
            .is_some_and(ml_exp_core::checkpoints::Reference::unresolved),
        _ => false,
    }
}

pub fn response(plan: &Plan, value: Value) -> Result<Value, Error> {
    if let Expected::Diagnostic(lineage) = &plan.expected {
        return diagnostic_response(value, lineage);
    }
    if let Expected::Discovery { project, run } = &plan.expected {
        if !value["preparation_id"].is_null() {
            let id = value["preparation_id"].as_str().ok_or(Error::Response)?;
            if value["project"] != *project
                || value["run_id"] != *run
                || !id.strip_prefix("preparation-").is_some_and(|s| {
                    s.len() == 32
                        && s.bytes()
                            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                })
                || value["confirmation"] != format!("PREPARE {id}")
                || value["training_authorized"] != false
                || value["scheduler_submitted"] != false
            {
                return Err(Error::Response);
            }
            return Ok(value);
        }
    }
    if let Expected::Synchronization {
        submission,
        request_id,
        failed_job,
    } = &plan.expected
    {
        let sync = &value["synchronization"];
        if value["submission_id"] != *submission
            || sync["request_id"] != *request_id
            || !cpu_only_job(sync)
            || sync["training_replayed"] != false
            || sync["retry_limit"] != 1
            || failed_job
                .as_ref()
                .is_some_and(|id| sync["retry"]["expected_failed_job_id"] != *id)
        {
            return Err(Error::Response);
        }
        return Ok(value);
    }
    if let Expected::Tracking { project, run } = &plan.expected {
        if value["project"] != *project
            || value["run_id"] != *run
            || !value["scopes"].is_array()
            || !value["wandb"]["enabled"].is_boolean()
        {
            return Err(Error::Response);
        }
        return Ok(value);
    }
    if plan.path.ends_with("/history") {
        if !matches!(&plan.expected,Expected::Submission(id) if value["submission_id"]==*id)
            || !matches!(value["status"].as_str(), Some("PARTIAL" | "COMPLETE"))
            || value["scheduler_mutation_performed"] != false
            || value["source"] != "native-shared-metric-history"
            || ["received_bytes", "records", "invalid_lines"]
                .iter()
                .any(|k| value[k].as_u64().is_none())
        {
            return Err(Error::Response);
        }
        return Ok(value);
    }
    if let Expected::Retry { parent, request } = &plan.expected {
        let request = resolved_retry(request, &value)?;
        let request_sha256 = request.identity(parent).map_err(|_| Error::Response)?;
        let (run, attempt) = request.parent().map_err(|_| Error::Response)?;
        let next = ml_exp_core::first_submission::native::retry::next(attempt)
            .map_err(|_| Error::Response)?;
        if value["parent_submission_id"] != *parent
            || value["run_id"] != run
            || value["attempt_id"] != next
            || value["request_sha256"] != request_sha256
            || value["resume_from"] != json!(request.resume_from)
            || value["restart_from"] != json!(request.restart_from)
            || value["max_gpu_hours"] != request.max_gpu_hours
            || value["retry_state"] != "CREATED"
            || value["scheduler_mutation_performed"] != false
            || value["next_action"] != "PREPARE_NEW_ACTION"
            || !value["reused"].is_boolean()
            || value["project"]
                .as_str()
                .is_none_or(|v| identity::validate_id(v).is_err())
            || value["reserved_gpu_seconds"].as_u64().is_none()
            || ["run_sha256", "attempt_sha256"].iter().any(|k| {
                value[k]
                    .as_str()
                    .is_none_or(|v| !ml_exp_core::slurm::helper::valid_digest(v))
            })
        {
            return Err(Error::Response);
        }
        return Ok(value);
    }
    if let Expected::Checkpoints {
        project,
        run,
        attempt,
        checkpoint,
    } = &plan.expected
    {
        // Named by the Run alone, the answer names the Attempt the server chose.
        let attempt = match attempt {
            Some(attempt) => attempt.as_str(),
            None => value["attempt_id"].as_str().ok_or(Error::Response)?,
        };
        identity::validate_attempt(attempt).map_err(|_| Error::Response)?;
        if value["project"] != *project || value["run_id"] != *run || value["attempt_id"] != attempt
        {
            return Err(Error::Response);
        }
        let rows = if checkpoint.is_some() {
            vec![&value]
        } else {
            value["checkpoints"]
                .as_array()
                .ok_or(Error::Response)?
                .iter()
                .collect()
        };
        for row in rows {
            let (context, _) =
                ml_exp_core::checkpoints::validate_document(row, None, checkpoint.as_deref())
                    .map_err(|_| Error::Response)?;
            if context.project != *project
                || context.run_id != *run
                || context.attempt_id != *attempt
                || row["status"] != "REGISTERED"
            {
                return Err(Error::Response);
            }
        }
        return Ok(value);
    }
    if plan.checkpoint {
        ml_exp_core::checkpoints::validate_document(&value["checkpoint"], None, None)
            .map_err(|_| Error::Response)?;
        if !matches!(&plan.expected,Expected::Submission(id) if value["submission_id"]==*id)
            || value["checkpoint"]["status"] != "REGISTERED"
            || value["scheduler_mutation_performed"] != false
        {
            return Err(Error::Response);
        }
        return Ok(value);
    }
    if let Expected::Creation {
        project,
        run,
        runtime,
        request,
    } = &plan.expected
    {
        let request_sha256 = resolved_creation(request, &value)?
            .identity(project)
            .map_err(|_| Error::Response)?;
        if value["project"] != *project
            || value["run_id"] != *run
            || value["attempt_id"] != "attempt-001"
            || value["runtime_id"] != *runtime
            || value["source_id"]
                .as_str()
                .is_none_or(|id| ml_exp_core::sources::validate_source_id(id).is_err())
            || value["request_sha256"] != request_sha256
            || value["creation_state"] != "CREATED"
            || value["scheduler_mutation_performed"] != false
            || !value["reused"].is_boolean()
            || !["run_sha256", "attempt_sha256", "protocol_id"]
                .iter()
                .all(|key| {
                    value[key]
                        .as_str()
                        .is_some_and(ml_exp_core::slurm::helper::valid_digest)
                })
        {
            return Err(Error::Response);
        }
        return Ok(value);
    }
    // Input preparation can need a CPU job before a training Action exists.
    // This response is valid only for the explicit Run prepare request and
    // cannot be used as execute evidence for a Submission.
    if value["operation"] == "PREPARE_INPUT" {
        let Expected::Run { project, run } = &plan.expected else {
            return Err(Error::Response);
        };
        if plan.body.is_none()
            || value["project"] != *project
            || value["run_id"] != *run
            || value["attempt_id"] != "attempt-001"
            || value["phase"] != "DATA_PREPARATION"
            || !value["submission_id"].is_null()
            || value["scheduler_submitted"] != false
            || value["training_authorized"] != false
            || !matches!(
                value["status"].as_str(),
                Some("PREPARED" | "PREPARING" | "FAILED" | "RECONCILE_REQUIRED")
            )
        {
            return Err(Error::Response);
        }
        return Ok(value);
    }
    let id = value["submission_id"].as_str().ok_or(Error::Response)?;
    validate_action_id(id).map_err(|_| Error::Response)?;
    let project = value["project"].as_str().ok_or(Error::Response)?;
    let run = value["run_id"].as_str().ok_or(Error::Response)?;
    identity::validate_id(project).map_err(|_| Error::Response)?;
    identity::validate_id(run).map_err(|_| Error::Response)?;
    if value["attempt_id"]
        .as_str()
        .is_none_or(|v| ml_exp_core::first_submission::native::retry::number(v).is_err())
        || value["operation"] != "SUBMIT_RUN"
        || value["confirmation"] != format!("EXECUTE {id}")
        || value["execution"]["status"] != value["status"]
        || !matches!(
            value["status"].as_str(),
            Some("PREPARED" | "EXECUTING" | "RECONCILE_REQUIRED" | "VERIFIED" | "BLOCKED")
        )
        || value["execution"]["revision"]
            .as_i64()
            .is_none_or(|revision| revision < 0)
    {
        return Err(Error::Response);
    }
    if let Expected::Renewal {
        original,
        request_id,
    } = &plan.expected
    {
        if id == original
            || value["renewed_from"] != *original
            || value["renewal_request_id"] != *request_id
            || value["scheduler_mutation_performed"] != false
        {
            return Err(Error::Response);
        }
    }
    match &plan.expected {
        Expected::Run {
            project: expected,
            run: expected_run,
        }
        | Expected::Discovery {
            project: expected,
            run: expected_run,
        } if project != expected || run != expected_run => return Err(Error::Response),
        Expected::Submission(expected) if id != expected => return Err(Error::Response),
        _ => {}
    }
    // Only Slurm keeps a cancellation record. A cloud job reports through its observation.
    if plan.path.ends_with("/cancel") && value["cloud_observation"].is_null() {
        let state: ml_exp_core::slurm::cancellation::State =
            serde_json::from_value(value["cancellation"].clone()).map_err(|_| Error::Response)?;
        state.validate().map_err(|_| Error::Response)?;
        if value["execution"]["result"]["submission"]["backend_job_id"] != state.job_id {
            return Err(Error::Response);
        }
    }
    if plan.path.ends_with("/sync") {
        let request: ml_exp_core::cloud::exchange::Sync =
            serde_json::from_slice(plan.body.as_deref().ok_or(Error::Response)?)
                .map_err(|_| Error::Response)?;
        if value["synchronization"]["request_id"] != request.request_id
            || !cpu_only_job(&value["synchronization"])
            || value["synchronization"]["training_replayed"] != false
        {
            return Err(Error::Response);
        }
    }
    Ok(value)
}

pub(crate) fn dispatch_phase(value: &Value) -> Option<ml_exp_core::slurm::delivery::DispatchPhase> {
    if value["next_action"] != "WAIT"
        || value["ready"] != false
        || !matches!(value["status"].as_str(), Some("PREPARED" | "EXECUTING"))
        || value["status"] != value["execution"]["status"]
    {
        return None;
    }
    serde_json::from_value(value.get("dispatch_phase")?.clone()).ok()
}

/// Bind both the operation response and any recovery read to the original Attempt.
pub(crate) fn observe_operation(
    client: &Client,
    command: Command<'_>,
    current: &Value,
    health: &Value,
) -> Result<Value, Error> {
    observe_with(command, current, |request| execute(client, request, health))
}

pub(super) fn observe_with(
    command: Command<'_>,
    current: &Value,
    send: impl FnMut(&Plan) -> Result<Value, Error>,
) -> Result<Value, Error> {
    observe_inner(command, current, send, std::thread::sleep, false)
}

pub(crate) fn observe_polling(
    command: Command<'_>,
    current: &Value,
    send: impl FnMut(&Plan) -> Result<Value, Error>,
    wait: impl FnMut(std::time::Duration),
) -> Result<Value, Error> {
    observe_inner(command, current, send, wait, true)
}

fn observe_inner(
    command: Command<'_>,
    current: &Value,
    mut send: impl FnMut(&Plan) -> Result<Value, Error>,
    wait: impl FnMut(std::time::Duration),
    recover_lost_reply: bool,
) -> Result<Value, Error> {
    let (submission, executing) = match &command {
        Command::Execute { submission, .. } => (*submission, true),
        Command::Reconcile { submission } => (*submission, false),
        _ => return Err(invalid()),
    };
    if current["submission_id"] != submission {
        return Err(Error::Response);
    }
    let lookup = plan(Command::Show { submission })?;
    let response = send(&plan(command)?);
    if executing
        && !recover_lost_reply
        && matches!(response, Err(Error::SubmissionOutcomeUnknown(_)))
    {
        return response;
    }
    // Recovery owns only the exact read. It cannot choose another command or replay the write.
    observe_ledger(
        submission,
        executing,
        current,
        response,
        || send(&lookup),
        wait,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Recovery {
    Once,
    Execution,
    LostReply,
    Delivery,
    Claim,
}

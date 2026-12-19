//! Request and response planning with bounded ledger reads after uncertain operations.
//! Never replay an execute. Only reconcile a matching pending submission.
use crate::{Client, Error, session};
use ml_exp_core::{identity, operations::validate_action_id};
use serde_json::{Value, json};

/// The server fills in an Attempt a request leaves out; the same name as the server's.
pub const RUN_CENTRIC: &str = "run-centric-attempts.v1";

pub enum Command<'a> {
    Renew {
        submission: &'a str,
        request_id: &'a str,
        confirmation: &'a str,
    },
    Sync {
        submission: &'a str,
        request_id: &'a str,
        confirmation: &'a str,
    },
    SyncStatus {
        submission: &'a str,
        request_id: &'a str,
    },
    SyncDiagnostic {
        submission: &'a str,
        request_id: &'a str,
        status: bool,
    },
    SyncRetry {
        submission: &'a str,
        request_id: &'a str,
        request: ml_exp_core::cloud::exchange::SyncRetry,
    },
    Discovery {
        project: &'a str,
        run: &'a str,
    },
    Tracking {
        project: &'a str,
        run: &'a str,
    },
    Retry {
        submission: &'a str,
        request: &'a ml_exp_core::first_submission::native::retry::Request,
    },
    Create {
        project: &'a str,
        request: &'a ml_exp_core::first_submission::native::creation::Request,
    },
    Prepare {
        project: &'a str,
        run: &'a str,
        max_gpu_hours: f64,
        reason: &'a str,
    },
    Existing {
        project: &'a str,
        run: &'a str,
    },
    Show {
        submission: &'a str,
    },
    Execute {
        submission: &'a str,
        confirmation: &'a str,
        reason: &'a str,
    },
    Cancel {
        submission: &'a str,
        confirmation: &'a str,
    },
    History {
        submission: &'a str,
    },
    Refresh {
        submission: &'a str,
    },
    Checkpoint {
        submission: &'a str,
    },
    /// Without an Attempt: the Run's current one, or the one holding `checkpoint`.
    Checkpoints {
        project: &'a str,
        run: &'a str,
        attempt: Option<&'a str>,
        checkpoint: Option<&'a str>,
    },
    Reconcile {
        submission: &'a str,
    },
}
enum Expected {
    Diagnostic(Value),
    Discovery {
        project: String,
        run: String,
    },
    Synchronization {
        submission: String,
        request_id: String,
        failed_job: Option<String>,
    },
    Renewal {
        original: String,
        request_id: String,
    },
    Tracking {
        project: String,
        run: String,
    },
    /// A request that left its Attempt out is checked once the answer names it.
    Retry {
        parent: String,
        request: ml_exp_core::first_submission::native::retry::Request,
    },
    Checkpoints {
        project: String,
        run: String,
        attempt: Option<String>,
        checkpoint: Option<String>,
    },
    Creation {
        project: String,
        run: String,
        runtime: String,
        request: Box<ml_exp_core::first_submission::native::creation::Request>,
    },
    Run {
        project: String,
        run: String,
    },
    Submission(String),
}
pub struct Plan {
    path: String,
    body: Option<Vec<u8>>,
    expected: Expected,
    executes: bool,
    refreshes: bool,
    checkpoint: bool,
}
impl Plan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn body(&self) -> Option<&[u8]> {
        self.body.as_deref()
    }
    pub fn is_mutation(&self) -> bool {
        self.body.is_some()
    }
}
fn invalid() -> Error {
    Error::Observation(
        "invalid submission identity, numeric metadata, reason or execution confirmation; no request sent",
    )
}
fn reason(value: &str) -> Result<(), Error> {
    if value.chars().count() > 4000 || value.chars().any(char::is_control) {
        Err(invalid())
    } else {
        Ok(())
    }
}
pub fn plan(command: Command<'_>) -> Result<Plan, Error> {
    if let Command::SyncDiagnostic {
        submission,
        request_id,
        status,
    } = &command
    {
        ml_exp_core::cloud::exchange::Sync {
            request_id: (*request_id).into(),
            confirmation: format!("SYNC {submission}"),
        }
        .validate(submission)
        .map_err(|_| invalid())?;
        return Ok(Plan {
            path: format!("/api/submissions/{submission}/sync/{request_id}/diagnostic"),
            body: if *status { None } else { Some(b"{}".to_vec()) },
            expected: Expected::Diagnostic(json!({"action":submission,"request_id":request_id})),
            executes: !*status,
            refreshes: false,
            checkpoint: false,
        });
    }
    if let Command::Discovery { project, run } = &command {
        identity::validate_id(project)
            .and_then(|_| identity::validate_id(run))
            .map_err(|_| invalid())?;
        return Ok(Plan {
            path: format!("/api/runs/{project}/{run}/preparation"),
            body: None,
            expected: Expected::Discovery {
                project: (*project).into(),
                run: (*run).into(),
            },
            executes: false,
            refreshes: false,
            checkpoint: false,
        });
    }
    if let Command::SyncStatus {
        submission,
        request_id,
    }
    | Command::SyncRetry {
        submission,
        request_id,
        ..
    } = &command
    {
        ml_exp_core::cloud::exchange::Sync {
            request_id: (*request_id).into(),
            confirmation: format!("SYNC {submission}"),
        }
        .validate(submission)
        .map_err(|_| invalid())?;
        let retry = match &command {
            Command::SyncRetry { request, .. } => {
                request
                    .validate(submission, request_id)
                    .map_err(|_| invalid())?;
                Some(request)
            }
            _ => None,
        };
        return Ok(Plan {
            path: format!(
                "/api/submissions/{submission}/sync/{request_id}{}",
                if retry.is_some() { "/retry" } else { "" }
            ),
            body: retry
                .map(|r| serde_json::to_vec(r).map_err(|_| invalid()))
                .transpose()?,
            expected: Expected::Synchronization {
                submission: (*submission).into(),
                request_id: (*request_id).into(),
                failed_job: retry.map(|r| r.expected_failed_job_id.clone()),
            },
            executes: retry.is_some(),
            refreshes: false,
            checkpoint: false,
        });
    }
    if let Command::Renew {
        submission,
        request_id,
        confirmation,
    } = &command
    {
        let request = ml_exp_core::renewal::Request {
            request_id: (*request_id).into(),
            confirmation: (*confirmation).into(),
        };
        request.validate(submission).map_err(|_| invalid())?;
        return Ok(Plan {
            path: format!("/api/submissions/{submission}/renew"),
            body: Some(serde_json::to_vec(&request).map_err(|_| invalid())?),
            expected: Expected::Renewal {
                original: (*submission).into(),
                request_id: (*request_id).into(),
            },
            executes: false,
            refreshes: false,
            checkpoint: false,
        });
    }
    if let Command::Tracking { project, run } = &command {
        identity::validate_id(project).map_err(|_| invalid())?;
        identity::validate_id(run).map_err(|_| invalid())?;
        return Ok(Plan {
            path: format!("/api/runs/{project}/{run}/tracking"),
            body: None,
            expected: Expected::Tracking {
                project: (*project).into(),
                run: (*run).into(),
            },
            executes: false,
            refreshes: false,
            checkpoint: false,
        });
    }
    let refreshes = matches!(
        &command,
        Command::History { .. } | Command::Refresh { .. } | Command::Checkpoint { .. }
    );
    let checkpoint = matches!(&command, Command::Checkpoint { .. });
    if let Command::Retry {
        submission,
        request,
    } = &command
    {
        request
            .validate_received(submission)
            .map_err(|_| invalid())?;
        return Ok(Plan {
            path: format!("/api/submissions/{submission}/retry"),
            body: Some(serde_json::to_vec(request).map_err(|_| invalid())?),
            expected: Expected::Retry {
                parent: (*submission).into(),
                request: (*request).clone(),
            },
            executes: false,
            refreshes: false,
            checkpoint: false,
        });
    }
    if let Command::Checkpoints {
        project,
        run,
        attempt,
        checkpoint,
    } = &command
    {
        identity::validate_id(project).map_err(|_| invalid())?;
        identity::validate_id(run).map_err(|_| invalid())?;
        if let Some(attempt) = attempt {
            identity::validate_attempt(attempt).map_err(|_| invalid())?;
        }
        if let Some(id) = checkpoint {
            ml_exp_core::checkpoints::validate_checkpoint_id(id).map_err(|_| invalid())?;
        }
        return Ok(Plan {
            path: format!(
                "/api/runs/{project}/{run}{}/checkpoints{}",
                attempt
                    .map(|attempt| format!("/attempts/{attempt}"))
                    .unwrap_or_default(),
                checkpoint.map(|id| format!("/{id}")).unwrap_or_default()
            ),
            body: None,
            expected: Expected::Checkpoints {
                project: (*project).into(),
                run: (*run).into(),
                attempt: attempt.map(str::to_owned),
                checkpoint: checkpoint.map(str::to_owned),
            },
            executes: false,
            refreshes: false,
            checkpoint: false,
        });
    }
    if let Command::Create { project, request } = &command {
        request
            .identity(project)
            .map_err(|_| Error::Observation("invalid Run creation request; no request sent"))?;
        return Ok(Plan {
            path: format!("/api/projects/{project}/runs"),
            body: Some(serde_json::to_vec(request).map_err(|_| invalid())?),
            expected: Expected::Creation {
                project: (*project).into(),
                run: request.run_id.clone(),
                runtime: request.runtime_id.clone(),
                request: Box::new((*request).clone()),
            },
            executes: false,
            refreshes,
            checkpoint,
        });
    }
    let (project, run, body) = match command {
        Command::Prepare {
            project,
            run,
            max_gpu_hours,
            reason: value,
        } => {
            if !max_gpu_hours.is_finite() {
                return Err(invalid());
            }
            reason(value)?;
            (
                project,
                run,
                Some(json!({"max_gpu_hours":max_gpu_hours,"reason":value})),
            )
        }
        Command::Existing { project, run } => (project, run, None),
        command => {
            let (id, suffix, body, executes) = match command {
                Command::Sync {
                    submission,
                    request_id,
                    confirmation,
                } => {
                    let request = ml_exp_core::cloud::exchange::Sync {
                        request_id: request_id.into(),
                        confirmation: confirmation.into(),
                    };
                    request.validate(submission).map_err(|_| invalid())?;
                    (submission, "/sync", Some(json!(request)), true)
                }
                Command::Cancel {
                    submission,
                    confirmation,
                } => {
                    if confirmation != format!("CANCEL {submission}") {
                        return Err(invalid());
                    }
                    (
                        submission,
                        "/cancel",
                        Some(json!({"confirmation":confirmation})),
                        true,
                    )
                }
                Command::Show { submission } => (submission, "", None, false),
                Command::Execute {
                    submission,
                    confirmation,
                    reason: value,
                } => {
                    if confirmation != format!("EXECUTE {submission}") {
                        return Err(invalid());
                    }
                    reason(value)?;
                    (
                        submission,
                        "/execute",
                        Some(json!({"confirmation":confirmation,"reason":value})),
                        true,
                    )
                }
                Command::History { submission } => (submission, "/history", Some(json!({})), false),
                Command::Refresh { submission } => (submission, "/refresh", Some(json!({})), false),
                Command::Checkpoint { submission } => {
                    (submission, "/checkpoint", Some(json!({})), false)
                }
                Command::Reconcile { submission } => {
                    (submission, "/reconcile", Some(json!({})), false)
                }
                _ => unreachable!(),
            };
            validate_action_id(id).map_err(|_| invalid())?;
            return Ok(Plan {
                path: format!("/api/submissions/{id}{suffix}"),
                body: body
                    .map(|v| serde_json::to_vec(&v).map_err(|_| invalid()))
                    .transpose()?,
                expected: Expected::Submission(id.into()),
                executes,
                refreshes,
                checkpoint,
            });
        }
    };
    identity::validate_id(project).map_err(|_| invalid())?;
    identity::validate_id(run).map_err(|_| invalid())?;
    let suffix = if body.is_some() {
        "submissions"
    } else {
        "submission"
    };
    Ok(Plan {
        path: format!("/api/runs/{project}/{run}/{suffix}"),
        body: body
            .map(|v| serde_json::to_vec(&v).map_err(|_| invalid()))
            .transpose()?,
        expected: Expected::Run {
            project: project.into(),
            run: run.into(),
        },
        executes: false,
        refreshes,
        checkpoint,
    })
}
/// The server configures a CPU job's size and limit, so only their shape is checked.
/// That the job holds no GPU is the part a client can rely on.
fn cpu_only_job(sync: &Value) -> bool {
    let positive = |value: &Value| value.as_u64().is_some_and(|n| n > 0);
    sync["resources"]["gpus"] == 0
        && positive(&sync["resources"]["cpus"])
        && positive(&sync["resources"]["memory_gb"])
        && positive(&sync["max_time_seconds"])
}
pub fn diagnostic_response(value: Value, lineage: &Value) -> Result<Value, Error> {
    if value["contract"] != "readonly-diagnostic.v1"
        || value["lineage"] != *lineage
        || value["resources"] != json!({"gpus":0,"cpus":2,"memory_gb":4})
        || value["max_time_seconds"] != 300
        || value["storage_read_only"] != true
        || value["training_replayed"] != false
    {
        return Err(Error::Response);
    }
    Ok(value)
}
/// The reference a request left its Attempt out of, as the answer says it was frozen:
/// the same Run and checkpoint with a valid Attempt. A named Attempt stays as it was.
fn resolved_reference(
    sent: &ml_exp_core::checkpoints::Reference,
    frozen: &Value,
) -> Result<ml_exp_core::checkpoints::Reference, Error> {
    if !sent.unresolved() {
        return Ok(sent.clone());
    }
    let attempt = frozen["attempt_id"].as_str().ok_or(Error::Response)?;
    if frozen["run_id"] != sent.run_id.as_str()
        || frozen["checkpoint_id"] != sent.checkpoint_id.as_str()
        || identity::validate_attempt(attempt).is_err()
    {
        return Err(Error::Response);
    }
    Ok(ml_exp_core::checkpoints::Reference {
        attempt_id: attempt.into(),
        ..sent.clone()
    })
}
fn resolved_retry(
    sent: &ml_exp_core::first_submission::native::retry::Request,
    value: &Value,
) -> Result<ml_exp_core::first_submission::native::retry::Request, Error> {
    let mut request = sent.clone();
    if let Some(reference) = &sent.resume_from {
        request.resume_from = Some(resolved_reference(reference, &value["resume_from"])?);
    }
    if let Some(start) = request
        .restart_from
        .as_mut()
        .filter(|start| start.attempt_id.is_empty())
    {
        if value["restart_from"]["run_id"] != start.run_id.as_str() {
            return Err(Error::Response);
        }
        start.attempt_id = value["restart_from"]["attempt_id"]
            .as_str()
            .ok_or(Error::Response)?
            .into();
    }
    Ok(request)
}
fn resolved_creation(
    sent: &ml_exp_core::first_submission::native::creation::Request,
    value: &Value,
) -> Result<ml_exp_core::first_submission::native::creation::Request, Error> {
    let mut request = sent.clone();
    if let Some(reference) = &sent.resume_from {
        request.resume_from = Some(resolved_reference(reference, &value["resume_from"])?);
    }
    Ok(request)
}
/// Whether the plan leaves an Attempt for the server to choose.
fn leaves_attempt(plan: &Plan) -> bool {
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
/// Bind both the operation response and any recovery read to the original Attempt.
pub(crate) fn observe_operation(
    client: &Client,
    command: Command<'_>,
    current: &Value,
    health: &Value,
) -> Result<Value, Error> {
    observe_with(command, current, |request| execute(client, request, health))
}

fn observe_with(
    command: Command<'_>,
    current: &Value,
    send: impl FnMut(&Plan) -> Result<Value, Error>,
) -> Result<Value, Error> {
    observe_polling(command, current, send, std::thread::sleep)
}

// The outbox can acquire a job before the Action records its submission.
// A slot may gain a handle, but neither identity can disappear or change.
fn consistent_cloud_job(previous: &Value, snapshot: &Value) -> bool {
    let cloud = &snapshot["cloud_observation"];
    if cloud.is_null() {
        return previous.is_null();
    }
    let handle = &cloud["handle"];
    let binding = &snapshot["execution"]["result"]["submission"];
    cloud["slot"].as_str().is_some_and(|slot| !slot.is_empty())
        && (previous.is_null() || previous["slot"] == cloud["slot"])
        && (previous["handle"].is_null() || previous["handle"] == *handle)
        && ["project", "run_id", "attempt_id"]
            .iter()
            .all(|key| cloud[*key] == snapshot[*key])
        && if handle.is_null() {
            cloud["phase"] != "OWNED"
        } else {
            cloud["phase"] == "OWNED"
                && handle["job_id"].as_str().is_some_and(|id| !id.is_empty())
                && (binding.is_null() || binding["backend_job_id"] == handle["job_id"])
                && (cloud["observation"].is_null()
                    || cloud["observation"]["job_id"] == handle["job_id"])
        }
}

// A receipt alone does not establish ownership. Check the observation from
// the original Action or its bound cloud outbox before accepting a recovery GET.
fn confirmed_job(current: &Value, snapshot: &Value) -> bool {
    use ml_exp_core::{cloud::JobObservation, slurm::StatusObservation, state::RunState};
    let result = &snapshot["execution"]["result"];
    let binding = &result["submission"];
    let original = &current["execution"]["result"]["submission"];
    let Some(job) = binding["backend_job_id"]
        .as_str()
        .filter(|id| !id.is_empty())
    else {
        return false;
    };
    if binding["backend"].as_str().is_none_or(str::is_empty)
        || (!original.is_null() && original != binding)
    {
        return false;
    }
    let cloud = &snapshot["cloud_observation"];
    let previous = &current["cloud_observation"];
    let refresh = current["status"] == "VERIFIED";
    if cloud.is_null() {
        let (Some(run), Some(attempt)) =
            (current["run_id"].as_str(), current["attempt_id"].as_str())
        else {
            return false;
        };
        let Ok(expected_name) = ml_exp_core::slurm::scheduler_job_name(run, attempt) else {
            return false;
        };
        return !refresh
            && previous.is_null()
            && !job.contains('_')
            && serde_json::from_value::<StatusObservation>(result["observation"].clone())
                .is_ok_and(|obs| {
                    !obs.retained_previous
                        && obs.checked_at == obs.status.observed_at
                        && obs.status.job_id.as_str() == job
                        && obs.status.scheduler_name == expected_name
                        && obs.status.state != RunState::Unknown
                        && obs.status.validate().is_ok()
                });
    }
    if cloud["phase"] != "OWNED"
        || cloud["handle"]["job_id"] != job
        || ["project", "run_id", "attempt_id"]
            .iter()
            .any(|key| cloud[*key] != snapshot[*key])
        || (!previous["handle"].is_null() && previous["handle"] != cloud["handle"])
        || result["observation"]["job_id"] != job
    {
        return false;
    }
    let Ok(obs) = serde_json::from_value::<JobObservation>(cloud["observation"].clone()) else {
        return false;
    };
    if obs.job_id != job
        || obs.provider_state.is_empty()
        || matches!(
            obs.state,
            RunState::Unknown | RunState::NotSubmitted | RunState::Created | RunState::Submitting
        )
    {
        return false;
    }
    // Refreshing a verified Action updates only the outbox. A different
    // queue diagnostic alone cannot confirm a state transition.
    !refresh
        || (original == binding
            && previous["phase"] == "OWNED"
            && previous["handle"] == cloud["handle"]
            && previous["slot"].is_string()
            && previous["slot"] == cloud["slot"]
            && ["project", "run_id", "attempt_id"]
                .iter()
                .all(|key| previous[*key] == current[*key])
            && serde_json::from_value::<JobObservation>(previous["observation"].clone()).is_ok_and(
                |old| old.job_id == job && old.state != obs.state && old.state.allows(obs.state),
            ))
}

fn observe_polling(
    command: Command<'_>,
    current: &Value,
    mut send: impl FnMut(&Plan) -> Result<Value, Error>,
    mut wait: impl FnMut(std::time::Duration),
) -> Result<Value, Error> {
    let (submission, executing) = match &command {
        Command::Execute { submission, .. } => (*submission, true),
        Command::Reconcile { submission } => (*submission, false),
        _ => return Err(invalid()),
    };
    if current["submission_id"] != submission {
        return Err(Error::Response);
    }
    let with_source = |detail, source| Error::SubmissionUnconfirmed {
        submission: submission.to_owned(),
        detail,
        source,
    };
    let unconfirmed = |detail| with_source(detail, None);
    let failed = |context: &str, error: Error| {
        with_source(format!("{context} ({error})"), Some(Box::new(error)))
    };
    let (mut initial, recovery_error) = match send(&plan(command)?) {
        Ok(value) => (Some(value), None),
        Err(Error::Http(failure))
            if (failure.status == 500
                && failure.error_code == "SUBMISSION_OPERATION_UNCERTAIN")
                || (executing
                    && current["status"] == "PREPARED"
                    && failure.status == 503
                    && failure.error_code == "SLURM_DELIVERY_UNCONFIRMED") =>
        {
            (None, Some(Error::Http(failure)))
        }
        Err(error)
            if !executing
                && matches!(
                    current["status"].as_str(),
                    Some("EXECUTING" | "RECONCILE_REQUIRED")
                ) =>
        {
            return Err(failed(
                &format!("ledger status {}, reconciliation failed", current["status"]),
                error,
            ));
        }
        Err(error) => return Err(error),
    };
    let revision = |value: &Value| {
        value["execution"]["revision"]
            .as_u64()
            .ok_or_else(|| unconfirmed("invalid ledger revision".into()))
    };
    // Delivery or reconciliation can outlast the response. Poll only the
    // original ledger entry while a claim or known job may still settle.
    let delivery_failed = recovery_error
        .as_ref()
        .and_then(Error::http)
        .is_some_and(|failure| failure.status == 503);
    let mut binding = current["execution"]["result"]["submission"].clone();
    let mut cloud = current["cloud_observation"].clone();
    let mut delays = [3, 6, 9].into_iter();
    let mut previous = revision(current)?;
    let mut prior_status = current["status"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    loop {
        let snapshot = match initial.take() {
            Some(value) => value,
            None => match send(&plan(Command::Show { submission })?) {
                Ok(value) => value,
                Err(error) if error.http().is_some() => {
                    return Err(failed("ledger read failed", error));
                }
                Err(error) => {
                    return Err(failed(
                        "ledger read failed",
                        recovery_error.unwrap_or(error),
                    ));
                }
            },
        };
        if ["submission_id", "project", "run_id", "attempt_id"]
            .iter()
            .any(|key| snapshot[*key] != current[*key])
        {
            return Err(with_source(
                "ledger identity mismatch".into(),
                recovery_error.map(Box::new),
            ));
        }
        let observed = revision(&snapshot)?;
        let status = snapshot["status"].as_str().ok_or(Error::Response)?;
        if observed < previous
            || (observed == previous && status != prior_status)
            || (prior_status == "EXECUTING" && status == "PREPARED")
        {
            return Err(with_source(
                "ledger revision conflict".into(),
                recovery_error.map(Box::new),
            ));
        }
        let observed_binding = &snapshot["execution"]["result"]["submission"];
        if recovery_error.is_some() && !binding.is_null() && &binding != observed_binding {
            return Err(with_source(
                "scheduler job identity mismatch".into(),
                recovery_error.map(Box::new),
            ));
        }
        if recovery_error.is_some()
            && (!consistent_cloud_job(&Value::Null, current)
                || !consistent_cloud_job(&cloud, &snapshot))
        {
            let detail = if prior_status == "VERIFIED" {
                "job was already VERIFIED, cloud job identity mismatch"
            } else {
                "cloud job identity mismatch"
            };
            return Err(with_source(detail.into(), recovery_error.map(Box::new)));
        }
        let pending = matches!(status, "EXECUTING" | "RECONCILE_REQUIRED");
        if recovery_error.is_some()
            && prior_status != "VERIFIED"
            && ((executing && status == "PREPARED")
                || status == "EXECUTING"
                // Interrupted claims can be reconciled from the original request
                // before the scheduler job has been bound to the ledger.
                || (status == "RECONCILE_REQUIRED"
                    && (!executing || (delivery_failed && !observed_binding.is_null()))))
        {
            if let Some(seconds) = delays.next() {
                binding = observed_binding.clone();
                cloud = snapshot["cloud_observation"].clone();
                previous = observed;
                prior_status = status.to_owned();
                wait(std::time::Duration::from_secs(seconds));
                continue;
            }
        }
        let verified = status == "VERIFIED";
        if recovery_error.is_some()
            && (verified || prior_status == "VERIFIED")
            && (!verified
                || (delivery_failed && !snapshot["cloud_observation"].is_null())
                || !confirmed_job(current, &snapshot))
        {
            let detail = if prior_status == "VERIFIED" {
                "job was already VERIFIED, reconciliation outcome unavailable"
            } else {
                "scheduler observation missing or inconsistent"
            };
            return Err(with_source(detail.into(), recovery_error.map(Box::new)));
        }
        if status == "PREPARED" && recovery_error.is_some() {
            if let Ok(reason) = serde_json::from_value::<
                ml_exp_core::slurm::delivery::DeliveryFailure,
            >(snapshot["delivery_failure"].clone())
            {
                return Err(with_source(
                    format!(
                        "ledger status PREPARED, scheduler outcome unavailable. Last recorded delivery failure ({}): {}",
                        reason.code(),
                        reason.detail()
                    ),
                    recovery_error.map(Box::new),
                ));
            }
        }
        if (recovery_error.is_some() && !verified && !pending)
            || ((!executing || delivery_failed) && pending)
        {
            return Err(with_source(
                format!("ledger status {status}, scheduler outcome unavailable"),
                recovery_error.map(Box::new),
            ));
        }
        return Ok(snapshot);
    }
}

pub fn reconcile_run(
    client: &Client,
    submission: &str,
    project: &str,
    run: &str,
    health: &Value,
) -> Result<Value, Error> {
    let current = execute(client, &plan(Command::Show { submission })?, health)?;
    if current["project"] != project || current["run_id"] != run {
        return Err(Error::Response);
    }
    observe_operation(client, Command::Reconcile { submission }, &current, health)
}

pub fn execute(client: &Client, plan: &Plan, health: &Value) -> Result<Value, Error> {
    session::validate_health(health)?;
    let creates = matches!(plan.expected, Expected::Creation { .. });
    let capability = if matches!(plan.expected, Expected::Tracking { .. }) {
        "native-tracking-status.v1"
    } else if plan.path.ends_with("/sync")
        || matches!(plan.expected, Expected::Synchronization { .. })
        || matches!(plan.expected, Expected::Diagnostic(_))
    {
        "native-cloud-sync.v1"
    } else if plan.path.ends_with("/history") {
        "native-metric-history.v1"
    } else if matches!(plan.expected, Expected::Retry { .. }) {
        "native-attempt-retry.v1"
    } else if plan.path.ends_with("/cancel") {
        "native-cancellation.v1"
    } else if creates {
        "native-run-creation.v1"
    } else if plan.checkpoint || matches!(plan.expected, Expected::Checkpoints { .. }) {
        "native-checkpoints.v1"
    } else if plan.refreshes {
        "native-worker-observation.v1"
    } else {
        "native-submissions.v1"
    };
    let scheduler_refresh = plan.path.ends_with("/refresh")
        && health["capabilities"]
            .as_array()
            .is_some_and(|caps| caps.iter().any(|v| v == "native-scheduler-observation.v1"));
    let checkpoint_read = matches!(plan.expected, Expected::Checkpoints { .. })
        && health["capabilities"]
            .as_array()
            .is_some_and(|caps| caps.iter().any(|v| v == "checkpoint-record-read.v1"));
    if !(health["capabilities"]
        .as_array()
        .is_some_and(|caps| caps.iter().any(|v| v == capability))
        || scheduler_refresh
        || checkpoint_read)
        || plan.executes && health["scheduler_mutations"] != true
    {
        return Err(Error::Observation(
            "daemon has not enabled this native submission operation; no request sent",
        ));
    }
    if leaves_attempt(plan)
        && !health["capabilities"]
            .as_array()
            .is_some_and(|caps| caps.iter().any(|v| v == RUN_CENTRIC))
    {
        return Err(Error::Observation(
            "this server cannot choose the Attempt; name it with --attempt or its attempt_id; no request sent",
        ));
    }
    client
        .send_submission(plan)
        .and_then(|value| response(plan, value))
        .map_err(|error| {
            if plan.is_mutation()
                && !plan.refreshes
                && matches!(error, Error::Transport | Error::Response)
            {
                if creates {
                    Error::RunCreationOutcomeUnknown(Box::new(error))
                } else {
                    Error::SubmissionOutcomeUnknown(Box::new(error))
                }
            } else {
                error
            }
        })
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    const ID: &str = "action-0123456789abcdef";

    fn snapshot(status: &str, revision: i64) -> Value {
        let mut value = json!({
            "submission_id": ID, "project": "demo", "run_id": "train",
            "attempt_id": "attempt-001", "operation": "SUBMIT_RUN",
            "confirmation": format!("EXECUTE {ID}"), "status": status,
            "execution": {"status": status, "revision": revision}
        });
        if status == "VERIFIED" {
            value["execution"]["result"] = json!({
                "submission":{"backend":"cluster","backend_job_id":"42"},
                "observation":{"retained_previous":false,"status":{
                    "ssh_alias":"gateway","partition":"compute","scheduler_name":"train--attempt-001",
                    "job_id":"42","state":"RUNNING","raw_state":"RUNNING","observation_source":"squeue"
                }}
            });
        }
        value
    }

    fn uncertain() -> Error {
        Error::Http(Box::new(
            ml_exp_core::diagnostic::HttpFailure::from_response(
                500,
                Some("SUBMISSION_OPERATION_UNCERTAIN"),
                None,
                b"{}",
                "",
                0,
            ),
        ))
    }

    #[test]
    fn uncertain_execute_accepts_only_the_original_verified_attempt() {
        let execute = |read: Result<Value, Error>| {
            let again = read.as_ref().ok().cloned();
            let mut read = Some(read);
            let mut calls = Vec::new();
            let result = observe_polling(
                Command::Execute {
                    submission: ID,
                    confirmation: &format!("EXECUTE {ID}"),
                    reason: "test",
                },
                &snapshot("PREPARED", 1),
                |request| {
                    calls.push(request.is_mutation());
                    if request.is_mutation() {
                        return Err(uncertain());
                    }
                    response(
                        request,
                        read.take().unwrap_or_else(|| Ok(again.clone().unwrap()))?,
                    )
                },
                |_| {},
            );
            assert!(matches!(
                calls.as_slice(),
                [true, false] | [true, false, false, false, false]
            ));
            result
        };
        let verified = snapshot("VERIFIED", 4);
        assert_eq!(execute(Ok(verified.clone())).unwrap(), verified);
        for state in ["EXECUTING", "RECONCILE_REQUIRED"] {
            let pending = snapshot(state, 2);
            assert_eq!(execute(Ok(pending.clone())).unwrap(), pending);
        }
        for key in ["submission_id", "project", "run_id", "attempt_id"] {
            for state in ["EXECUTING", "VERIFIED"] {
                let mut other = snapshot(state, 4);
                other[key] = json!(if key == "attempt_id" {
                    "attempt-002"
                } else {
                    "other"
                });
                assert!(matches!(
                    execute(Ok(other)),
                    Err(Error::SubmissionUnconfirmed { .. })
                ));
            }
        }
        for read in [
            Ok(snapshot("PREPARED", 1)),
            Ok(snapshot("BLOCKED", 2)),
            Err(Error::Transport),
        ] {
            let error = execute(read).unwrap_err();
            assert!(matches!(error, Error::SubmissionUnconfirmed { .. }));
            assert_eq!(error.http().unwrap().status, 500);
            assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
        }
    }

    #[test]
    fn uncertain_execution_polls_only_the_original_ledger_with_bounded_delays() {
        let poll = |reads: Vec<Value>, expected: &[u64]| {
            let mut reads = reads.into_iter();
            let mut delays = Vec::new();
            let mut writes = 0;
            let outcome = observe_polling(
                Command::Execute {
                    submission: ID,
                    confirmation: &format!("EXECUTE {ID}"),
                    reason: "test",
                },
                &snapshot("PREPARED", 1),
                |request| {
                    if request.is_mutation() {
                        writes += 1;
                        return Err(uncertain());
                    }
                    assert!(request.path().ends_with(ID));
                    response(request, reads.next().unwrap())
                },
                |delay| delays.push(delay.as_secs()),
            );
            assert_eq!(writes, 1);
            assert_eq!(delays, expected);
            assert!(reads.next().is_none());
            outcome
        };
        let verified = snapshot("VERIFIED", 4);
        assert_eq!(
            poll(
                vec![
                    snapshot("PREPARED", 1),
                    snapshot("EXECUTING", 2),
                    verified.clone()
                ],
                &[3, 6]
            )
            .unwrap(),
            verified
        );
        let pending = snapshot("EXECUTING", 3);
        assert_eq!(poll(vec![pending.clone(); 4], &[3, 6, 9]).unwrap(), pending);
        let error = poll(vec![snapshot("PREPARED", 1); 4], &[3, 6, 9]).unwrap_err();
        assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
        let mut other = verified;
        other["attempt_id"] = json!("attempt-002");
        for stale in [other, snapshot("VERIFIED", 2), snapshot("PREPARED", 4)] {
            assert!(matches!(
                poll(vec![pending.clone(), stale], &[3]),
                Err(Error::SubmissionUnconfirmed { .. })
            ));
        }
    }

    #[test]
    fn other_execute_failures_do_not_trigger_recovery() {
        for (status, code) in [(409, "SUBMISSION_STATE_CONFLICT"), (500, "OTHER_ERROR")] {
            let mut calls = 0;
            let result = observe_with(
                Command::Execute {
                    submission: ID,
                    confirmation: &format!("EXECUTE {ID}"),
                    reason: "test",
                },
                &snapshot("PREPARED", 1),
                |request| {
                    calls += 1;
                    assert!(request.is_mutation());
                    Err(Error::Http(Box::new(
                        ml_exp_core::diagnostic::HttpFailure::from_response(
                            status,
                            Some(code),
                            None,
                            b"{}",
                            "",
                            0,
                        ),
                    )))
                },
            );
            assert_eq!(calls, 1);
            assert_eq!(result.unwrap_err().code(), code);
        }
    }

    #[test]
    fn uncertain_execute_and_reconcile_stop_the_batch_on_untrusted_ledger_reads() {
        for (field, replacement, revision, reason) in [
            ("project", "other", 4, "identity mismatch"),
            ("run_id", "other", 4, "identity mismatch"),
            ("attempt_id", "attempt-002", 4, "identity mismatch"),
            ("", "", 4, "ledger read failed"),
            ("revision", "", 2, "revision conflict"),
            ("revision", "", 3, "revision conflict"),
            ("status", "RECONCILE_REQUIRED", 3, "RECONCILE_REQUIRED"),
        ] {
            let mut requests = Vec::new();
            let outcomes: Vec<_> = crate::submit::batch_outcomes(&[1, 2], |_| {
                let mut send = |request: &Plan| {
                    requests.push(request.path().rsplit('/').next().unwrap().to_owned());
                    if request.is_mutation() {
                        return Err(uncertain());
                    }
                    if requests.len() == 2 || field == "status" {
                        return response(request, snapshot("RECONCILE_REQUIRED", 3));
                    }
                    if field.is_empty() {
                        return Err(Error::Transport);
                    }
                    let mut observed = snapshot("VERIFIED", revision);
                    if field != "revision" {
                        observed[field] = json!(replacement);
                    }
                    response(request, observed)
                };
                let pending = observe_with(
                    Command::Execute {
                        submission: ID,
                        confirmation: &format!("EXECUTE {ID}"),
                        reason: "test",
                    },
                    &snapshot("PREPARED", 1),
                    &mut send,
                )?;
                observe_polling(
                    Command::Reconcile { submission: ID },
                    &pending,
                    send,
                    |_| {},
                )
            })
            .collect();
            if field == "status" {
                assert_eq!(requests, ["execute", ID, "reconcile", ID, ID, ID, ID]);
            } else {
                assert_eq!(requests, ["execute", ID, "reconcile", ID]);
            }
            assert_eq!(outcomes.len(), 1);
            let error = outcomes[0].1.as_ref().unwrap_err();
            let document = crate::error_document(error);
            assert_eq!(document["error"]["submission_id"], ID);
            assert_eq!(document["error"]["status"], "UNCONFIRMED");
            assert_eq!(document["error"]["code"], "SUBMISSION_OPERATION_UNCERTAIN");
            assert_eq!(
                document["error"]["http_code"],
                "SUBMISSION_OPERATION_UNCERTAIN"
            );
            assert_eq!(document["error"]["http_status"], 500);
            assert!(error.to_string().contains(reason));
        }
    }

    #[test]
    fn pending_reconciliation_preserves_http_diagnostics_and_stops_dispatch() {
        for (pending, status, code, retry, read_back) in [
            ("EXECUTING", 403, "FORBIDDEN", None, false),
            (
                "RECONCILE_REQUIRED",
                503,
                "SERVICE_BUSY",
                Some(17_u32),
                false,
            ),
            ("RECONCILE_REQUIRED", 429, "RATE_LIMITED", Some(9), false),
            ("RECONCILE_REQUIRED", 503, "LEDGER_BUSY", Some(23), true),
        ] {
            let mut requests = Vec::new();
            let outcomes: Vec<_> = crate::submit::batch_outcomes(&[1, 2], |_| {
                observe_with(
                    Command::Reconcile { submission: ID },
                    &snapshot(pending, 3),
                    |request| {
                        requests.push(request.is_mutation());
                        if read_back && request.is_mutation() {
                            return Err(uncertain());
                        }
                        let header = retry.map(|seconds| seconds.to_string());
                        Err(Error::Http(Box::new(
                            ml_exp_core::diagnostic::HttpFailure::from_response(
                                status,
                                Some(code),
                                header.as_deref(),
                                b"{}",
                                "",
                                0,
                            ),
                        )))
                    },
                )
            })
            .collect();
            assert_eq!(outcomes.len(), 1);
            if read_back {
                assert_eq!(requests, [true, false]);
            } else {
                assert_eq!(requests, [true]);
            }
            let error = outcomes[0].1.as_ref().unwrap_err();
            let failure = error.http().unwrap();
            assert_eq!(failure.status, status);
            assert_eq!(failure.error_code, code);
            assert_eq!(failure.retry_after, retry);
            let document = crate::error_document(error);
            let diagnostic = &document["error"];
            assert_eq!(diagnostic["submission_id"], ID);
            assert_eq!(diagnostic["status"], "UNCONFIRMED");
            assert_eq!(diagnostic["code"], code);
            assert_eq!(diagnostic["http_code"], code);
            assert_eq!(diagnostic["http_status"], status);
            assert_eq!(diagnostic["retry_after_seconds"], json!(retry));
        }
    }

    #[test]
    fn uncertain_reconciliation_cannot_confirm_a_refresh_from_cached_verification() {
        let mut current = snapshot("VERIFIED", 4);
        current["cloud_observation"] = json!({"observation":{"state":"RUNNING"}});
        let mut requests = Vec::new();
        let error = observe_with(Command::Reconcile { submission: ID }, &current, |request| {
            requests.push(request.is_mutation());
            if request.is_mutation() {
                Err(uncertain())
            } else {
                response(request, current.clone())
            }
        })
        .unwrap_err();
        assert_eq!(requests, [true, false]);
        let document = crate::error_document(&error);
        assert_eq!(document["error"]["submission_id"], ID);
        assert_eq!(document["error"]["http_status"], 500);
        assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
        assert!(error.to_string().contains("already VERIFIED"));
    }

    #[test]
    fn uncertain_prepared_execution_reports_only_known_delivery_failures() {
        for reason in ["CONNECTION_FAILED", "untrusted diagnostic"] {
            let mut prepared = snapshot("PREPARED", 1);
            prepared["delivery_failure"] = json!(reason);
            let mut requests = Vec::new();
            let error = observe_polling(
                Command::Execute {
                    submission: ID,
                    confirmation: &format!("EXECUTE {ID}"),
                    reason: "test",
                },
                &snapshot("PREPARED", 1),
                |request| {
                    requests.push(request.is_mutation());
                    if request.is_mutation() {
                        Err(uncertain())
                    } else {
                        response(request, prepared.clone())
                    }
                },
                |_| {},
            )
            .unwrap_err();
            assert_eq!(requests, [true, false, false, false, false]);
            assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
            let message = error.to_string();
            assert!(message.contains(ID));
            assert!(message.contains("PREPARED"));
            assert_eq!(
                message.contains("SSH connection"),
                reason == "CONNECTION_FAILED"
            );
            assert!(!message.contains("untrusted diagnostic"));
        }
    }

    #[test]
    fn delivery_failure_reads_only_the_original_submission() {
        let mut prepared = snapshot("PREPARED", 1);
        prepared["delivery_failure"] = json!("CONNECTION_FAILED");
        let verified = snapshot("VERIFIED", 4);
        let mut foreign = verified.clone();
        foreign["execution"]["result"]["observation"]["status"]["job_id"] = json!("43");
        let mut bound = snapshot("RECONCILE_REQUIRED", 3);
        bound["execution"]["result"]["submission"] =
            verified["execution"]["result"]["submission"].clone();
        let mut changed = verified.clone();
        changed["execution"]["result"]["submission"]["backend_job_id"] = json!("44");
        changed["execution"]["result"]["observation"]["status"]["job_id"] = json!("44");
        let mut other_attempt = verified.clone();
        other_attempt["attempt_id"] = json!("attempt-002");
        let mut stale = verified.clone();
        stale["execution"]["revision"] = json!(2);
        for (intermediate, last, conflict) in [
            (&prepared, prepared.clone(), None),
            (&prepared, foreign, None),
            (&prepared, verified.clone(), None),
            (&bound, changed, None),
            (&bound, other_attempt, Some("ledger identity mismatch")),
            (&bound, stale, Some("ledger revision conflict")),
        ] {
            let mut requests = Vec::new();
            let mut delays = Vec::new();
            let outcome = observe_polling(
                Command::Execute {
                    submission: ID,
                    confirmation: &format!("EXECUTE {ID}"),
                    reason: "test",
                },
                &prepared,
                |request| {
                    requests.push(request.is_mutation());
                    if request.is_mutation() {
                        return Err(Error::Http(Box::new(
                            ml_exp_core::diagnostic::HttpFailure::from_response(
                                503,
                                Some("SLURM_DELIVERY_UNCONFIRMED"),
                                None,
                                b"{}",
                                "",
                                0,
                            ),
                        )));
                    }
                    assert!(request.path().ends_with(ID));
                    response(
                        request,
                        if requests.len() == 5 {
                            last.clone()
                        } else {
                            intermediate.clone()
                        },
                    )
                },
                |delay| delays.push(delay.as_secs()),
            );
            assert_eq!(requests, [true, false, false, false, false]);
            assert_eq!(delays, [3, 6, 9]);
            if last == verified {
                assert_eq!(outcome.unwrap(), verified);
            } else {
                let error = outcome.unwrap_err();
                assert_eq!(error.code(), "SLURM_DELIVERY_UNCONFIRMED");
                assert_eq!(error.http().unwrap().status, 503);
                let document = crate::error_document(&error);
                assert_eq!(document["error"]["code"], "SLURM_DELIVERY_UNCONFIRMED");
                assert_eq!(document["error"]["http_code"], "SLURM_DELIVERY_UNCONFIRMED");
                assert_eq!(document["error"]["http_status"], 503);
                assert_eq!(document["error"]["status"], "UNCONFIRMED");
                assert_eq!(document["error"]["submission_id"], ID);
                if let Some(reason) = conflict {
                    assert!(error.to_string().contains(reason));
                }
                assert!(error.to_string().contains(ID));
                assert_eq!(
                    error.to_string().contains("SSH connection"),
                    last == prepared
                );
            }
        }
    }

    #[test]
    fn interrupted_reconciliation_polls_without_a_job_binding_until_verified_or_exhausted() {
        let pending = snapshot("RECONCILE_REQUIRED", 3);
        assert!(pending["execution"]["result"]["submission"].is_null());
        let verified = snapshot("VERIFIED", 4);
        for settles in [true, false] {
            let mut requests = Vec::new();
            let mut delays = Vec::new();
            let outcome = observe_polling(
                Command::Reconcile { submission: ID },
                &snapshot("EXECUTING", 2),
                |request| {
                    requests.push(request.is_mutation());
                    if request.is_mutation() {
                        assert!(request.path().ends_with("/reconcile"));
                        return Err(uncertain());
                    }
                    assert!(request.path().ends_with(ID));
                    if settles && requests.len() == 4 {
                        response(request, verified.clone())
                    } else {
                        response(request, pending.clone())
                    }
                },
                |delay| delays.push(delay.as_secs()),
            );
            if settles {
                assert_eq!(requests, [true, false, false, false]);
                assert_eq!(delays, [3, 6]);
                assert_eq!(outcome.unwrap(), verified);
            } else {
                assert_eq!(requests, [true, false, false, false, false]);
                assert_eq!(delays, [3, 6, 9]);
                let error = outcome.unwrap_err();
                assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
                assert_eq!(error.http().unwrap().status, 500);
                assert!(error.to_string().contains("RECONCILE_REQUIRED"));
                let document = crate::error_document(&error);
                assert_eq!(document["error"]["submission_id"], ID);
                assert_eq!(document["error"]["status"], "UNCONFIRMED");
            }
        }
    }

    #[test]
    fn uncertain_reconciliation_rejects_same_job_id_named_for_another_attempt() {
        let mut verified = snapshot("VERIFIED", 4);
        let mut pending = snapshot("RECONCILE_REQUIRED", 3);
        pending["execution"]["result"]["submission"] =
            verified["execution"]["result"]["submission"].clone();
        verified["execution"]["result"]["observation"]["status"]["scheduler_name"] =
            json!("train--attempt-002");
        let mut requests = Vec::new();
        let error = observe_polling(
            Command::Reconcile { submission: ID },
            &pending,
            |request| {
                requests.push(request.is_mutation());
                if request.is_mutation() {
                    return Err(uncertain());
                }
                assert!(request.path().ends_with(ID));
                response(request, verified.clone())
            },
            |_| panic!("inconsistent scheduler evidence must stop polling"),
        )
        .unwrap_err();
        assert_eq!(requests, [true, false]);
        let document = crate::error_document(&error);
        assert_eq!(document["error"]["submission_id"], ID);
        assert_eq!(document["error"]["status"], "UNCONFIRMED");
        assert_eq!(document["error"]["http_status"], 500);
        assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
    }

    #[test]
    fn uncertain_reconciliation_waits_for_owned_scheduler_evidence() {
        let verified = snapshot("VERIFIED", 4);
        let mut pending = snapshot("RECONCILE_REQUIRED", 3);
        pending["execution"]["result"]["submission"] =
            verified["execution"]["result"]["submission"].clone();
        for invalid in ["", "retained", "missing", "changed"] {
            let mut last = verified.clone();
            let result = &mut last["execution"]["result"];
            match invalid {
                "retained" => result["observation"]["retained_previous"] = json!(true),
                "missing" => result["observation"] = Value::Null,
                "changed" => result["submission"]["backend_job_id"] = json!("44"),
                _ => {}
            }
            let mut requests = Vec::new();
            let outcome = observe_polling(
                Command::Reconcile { submission: ID },
                &pending,
                |request| {
                    requests.push(request.is_mutation());
                    if request.is_mutation() {
                        return Err(uncertain());
                    }
                    assert!(request.path().ends_with(ID));
                    response(
                        request,
                        if requests.len() == 2 {
                            pending.clone()
                        } else {
                            last.clone()
                        },
                    )
                },
                |delay| assert_eq!(delay.as_secs(), 3),
            );
            assert_eq!(requests, [true, false, false]);
            if invalid.is_empty() {
                assert_eq!(outcome.unwrap(), verified);
            } else {
                assert!(matches!(outcome, Err(Error::SubmissionUnconfirmed { .. })));
                let error = outcome.unwrap_err();
                let document = crate::error_document(&error);
                assert_eq!(document["error"]["code"], "SUBMISSION_OPERATION_UNCERTAIN");
                assert_eq!(
                    document["error"]["http_code"],
                    "SUBMISSION_OPERATION_UNCERTAIN"
                );
                assert_eq!(document["error"]["http_status"], 500);
                assert_eq!(document["error"]["status"], "UNCONFIRMED");
            }
        }
    }

    #[test]
    fn uncertain_reconciliation_pins_cloud_ownership_before_submission_is_bound() {
        let current = snapshot("EXECUTING", 2);
        let mut pending = snapshot("RECONCILE_REQUIRED", 3);
        pending["cloud_observation"] = json!({
            "project":"demo","run_id":"train","attempt_id":"attempt-001",
            "slot":"slot-1","phase":"OWNED",
            "handle":{"job_id":"job-1","provider_uid":"uid-1"}
        });
        assert!(pending["execution"]["result"]["submission"].is_null());
        for (slot, job, uid, accepted) in [
            ("slot-1", "job-1", "uid-1", true),
            ("slot-1", "job-2", "uid-2", false),
            ("slot-2", "job-1", "uid-1", false),
            ("slot-1", "job-1", "uid-2", false),
        ] {
            let mut verified = snapshot("VERIFIED", 4);
            let observation = json!({"job_id":job,"state":"RUNNING","provider_state":"Running"});
            verified["execution"]["result"] = json!({
                "submission":{"backend":"cloud","backend_job_id":job},
                "observation":observation
            });
            verified["cloud_observation"] = pending["cloud_observation"].clone();
            let cloud = &mut verified["cloud_observation"];
            cloud["slot"] = json!(slot);
            cloud["handle"] = json!({"job_id":job,"provider_uid":uid});
            cloud["observation"] = observation;
            let mut requests = Vec::new();
            let outcome = observe_polling(
                Command::Reconcile { submission: ID },
                &current,
                |request| {
                    requests.push(request.is_mutation());
                    if request.is_mutation() {
                        return Err(uncertain());
                    }
                    assert!(request.path().ends_with(ID));
                    if requests.len() == 2 {
                        response(request, pending.clone())
                    } else {
                        response(request, verified.clone())
                    }
                },
                |delay| assert_eq!(delay.as_secs(), 3),
            );
            assert_eq!(requests, [true, false, false]);
            if accepted {
                assert_eq!(outcome.unwrap(), verified);
            } else {
                let error = outcome.unwrap_err();
                assert_eq!(error.code(), "SUBMISSION_OPERATION_UNCERTAIN");
                assert_eq!(error.http().unwrap().status, 500);
                assert_eq!(
                    crate::error_document(&error)["error"]["status"],
                    "UNCONFIRMED"
                );
            }
        }
    }

    #[test]
    fn verified_cloud_recovery_requires_a_new_state_for_the_same_owned_job() {
        let mut current = snapshot("VERIFIED", 4);
        let queued = json!({"job_id":"job-1","state":"QUEUED","provider_state":"Queued"});
        current["execution"]["result"] = json!({
            "submission":{"backend":"cloud","backend_job_id":"job-1"},
            "observation":queued
        });
        current["cloud_observation"] = json!({
            "project":"demo","run_id":"train","attempt_id":"attempt-001",
            "phase":"OWNED","slot":"slot-1","handle":{"job_id":"job-1"},"observation":queued
        });
        let mut updated = current.clone();
        updated["cloud_observation"]["observation"] =
            json!({"job_id":"job-1","state":"RUNNING","provider_state":"Running"});
        let mut other = updated.clone();
        other["cloud_observation"]["attempt_id"] = json!("attempt-002");
        for read in [&updated, &current, &other] {
            let mut requests = Vec::new();
            let outcome =
                observe_with(Command::Reconcile { submission: ID }, &current, |request| {
                    requests.push(request.is_mutation());
                    if request.is_mutation() {
                        Err(uncertain())
                    } else {
                        response(request, read.clone())
                    }
                });
            assert_eq!(requests, [true, false]);
            assert_eq!(outcome.is_ok(), read == &updated);
        }
    }

    #[test]
    fn uncertain_reconciliation_accepts_a_verified_original_attempt() {
        let mut writes = 0;
        let result = observe_with(
            Command::Reconcile { submission: ID },
            &snapshot("RECONCILE_REQUIRED", 3),
            |request| {
                if request.is_mutation() {
                    writes += 1;
                    Err(uncertain())
                } else {
                    response(request, snapshot("VERIFIED", 4))
                }
            },
        )
        .unwrap();
        assert_eq!(writes, 1);
        assert_eq!(result, snapshot("VERIFIED", 4));
    }
}

//! Validate a command and plan its request.
use super::*;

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
pub(super) fn cpu_only_job(sync: &Value) -> bool {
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
pub(super) fn resolved_reference(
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

pub(super) fn resolved_retry(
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

pub(super) fn resolved_creation(
    sent: &ml_exp_core::first_submission::native::creation::Request,
    value: &Value,
) -> Result<ml_exp_core::first_submission::native::creation::Request, Error> {
    let mut request = sent.clone();
    if let Some(reference) = &sent.resume_from {
        request.resume_from = Some(resolved_reference(reference, &value["resume_from"])?);
    }
    Ok(request)
}

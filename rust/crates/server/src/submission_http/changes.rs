//! Prepare, change and read submissions.
use super::*;

pub(crate) fn creation_failure(cause: slurm::Error) -> Error {
    let conflict_detail = match &cause {
        slurm::Error::Conflict => Some(
            "immutable Run creation evidence conflicts (name binding, canonical path, shared data, published content, or concurrent ownership); query the same Project/Run before retrying",
        ),
        slurm::Error::Authority => Some(
            "approved Run authority changed or cannot be validated; query the same Project/Run before retrying",
        ),
        _ => None,
    };
    let busy_detail = match &cause {
        slurm::Error::Busy => ml_exp_core::diagnostic::RUN_CREATION_LOCK,
        slurm::Error::DatasetUnavailable => ml_exp_core::diagnostic::RUN_CREATION_DATA,
        _ => "Run metadata creation is busy; query the same Project/Run before retrying",
    };
    let mut error = Error::from(cause);
    match error.status {
        // The caller can act on this one, so it keeps its own code.
        422 if matches!(
            error.code,
            "DATASET_MANIFESTS_TOO_LARGE" | "CODE_DELIVERY_UNSUPPORTED"
        ) => {}
        422 => {
            // The detail stays: which check refused it is the only thing to act on.
            error.code = "RUN_CREATION_REJECTED";
        }
        409 => {
            error.code = "RUN_CREATION_CONFLICT";
            error.detail = conflict_detail.unwrap_or(
                "existing Run or approved authority differs or cannot be validated; existing files were not repaired",
            );
        }
        500 => {
            error.code = "RUN_CREATION_UNCERTAIN";
            error.detail = "Run metadata may have been published; query the same Project/Run before deciding whether to repeat the request";
        }
        503 => {
            error.code = "RUN_CREATION_BUSY";
            error.detail = busy_detail;
        }
        _ => {}
    }
    error
}

pub(super) fn identities(project: &str, run: &str) -> Result<(), Error> {
    ml_exp_core::identity::validate_id(project)
        .and_then(|_| ml_exp_core::identity::validate_id(run))
        .map(|_| ())
        .map_err(|_| invalid())
}

pub(super) async fn existing(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> http_effect::Reply {
    let Path((project, run)) = path.map_err(|_| invalid())?;
    identities(&project, &run)?;
    api::no_parameters(raw.as_deref())?;
    http_effect::execute(state, OnTimeout::NoEffect, move |api, now| {
        let now = clock(now)?;
        match api.run_owner(&project, &run)? {
            Owner::Cloud(cloud) => cloud.for_run(&project, &run, &now).map_err(Into::into),
            Owner::Slurm(slurm) => slurm.for_run(&project, &run, &now).map_err(Into::into),
        }
    })
    .await
}

pub(super) async fn prepare(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> http_effect::Reply {
    let Path((project, run)) = path.map_err(|_| invalid())?;
    identities(&project, &run)?;
    api::no_parameters(raw.as_deref())?;
    let approval: Approval = decode(body)?;
    http_effect::execute(state, OnTimeout::Submission, move |api, now| {
        let now = clock(now)?;
        let expires = OffsetDateTime::parse(&now, &Rfc3339)
            .map_err(|_| invalid())?
            .checked_add(time::Duration::hours(1))
            .ok_or_else(invalid)?
            .format(&Rfc3339)
            .map_err(|_| invalid())?;
        let (_, identity) = crate::projects::transition_context().map_err(Error::from)?;
        match api.run_owner(&project, &run)? {
            Owner::Cloud(cloud) => cloud
                .prepare(&project, &run, approval, &now, &expires, &identity)
                .map_err(Into::into),
            Owner::Slurm(slurm) => slurm
                .prepare(
                    &project,
                    &run,
                    approval,
                    Context {
                        now: &now,
                        expires: &expires,
                        transition_id: &identity,
                    },
                )
                .map_err(Into::into),
        }
    })
    .await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Execute {
    pub(super) confirmation: String,
    #[serde(default)]
    pub(super) reason: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cancel {
    pub(super) confirmation: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Empty {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Part {
    pub(super) part: u64,
}

/// `NoEffect` tells the caller no provider action was sent. Cloud collect submits a
/// synchronization job and acknowledge-with-release deletes the generated archive,
/// so neither may say that once its deadline has passed.
pub(super) fn on_timeout(operation: &Operation) -> OnTimeout {
    match operation {
        Operation::History
        | Operation::Refresh
        | Operation::Checkpoint
        | Operation::DownloadTicket(_) => OnTimeout::NoEffect,
        Operation::Sync(_)
        | Operation::Renew(_)
        | Operation::Execute { .. }
        | Operation::Cancel(_)
        | Operation::Retry(_)
        | Operation::Reconcile
        | Operation::Collect
        | Operation::Acknowledge(_) => OnTimeout::Submission,
    }
}

pub(super) async fn change(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> http_effect::Reply {
    let Path((identity, operation)) = path.map_err(|_| invalid())?;
    if validate_action_id(&identity).is_err() {
        return Err(invalid());
    }
    api::no_parameters(raw.as_deref())?;
    let operation = match operation.as_str() {
        "download-ticket" => decode::<Part>(body).map(|r| Operation::DownloadTicket(r.part)),
        "sync" => decode::<ml_exp_core::cloud::exchange::Sync>(body).and_then(|r| {
            r.validate(&identity).map_err(|_| invalid())?;
            Ok(Operation::Sync(r))
        }),
        "retry" => {
            decode::<ml_exp_core::first_submission::native::retry::Request>(body).and_then(|r| {
                r.validate_received(&identity).map_err(|_| invalid())?;
                Ok(Operation::Retry(r))
            })
        }
        "cancel" => decode::<Cancel>(body).and_then(|r| {
            if r.confirmation == format!("CANCEL {identity}") {
                Ok(Operation::Cancel(r.confirmation))
            } else {
                Err(invalid())
            }
        }),
        "execute" => decode::<Execute>(body).and_then(|request| {
            if request.confirmation == format!("EXECUTE {identity}")
                && request.reason.chars().count() <= 4000
                && !request.reason.chars().any(char::is_control)
            {
                Ok(Operation::Execute {
                    confirmation: request.confirmation,
                    reason: request.reason,
                })
            } else {
                Err(invalid())
            }
        }),
        "renew" => decode::<ml_exp_core::renewal::Request>(body).and_then(|request| {
            request.validate(&identity).map_err(|_| invalid())?;
            Ok(Operation::Renew(request))
        }),
        "reconcile" => decode::<Empty>(body).map(|_| Operation::Reconcile),
        "refresh" => decode::<Empty>(body).map(|_| Operation::Refresh),
        "history" => decode::<Empty>(body).map(|_| Operation::History),
        "checkpoint" => decode::<Empty>(body).map(|_| Operation::Checkpoint),
        "collect" => decode::<Empty>(body).map(|_| Operation::Collect),
        "acknowledge" => decode::<Acknowledge>(body).map(Operation::Acknowledge),
        _ => Err(invalid()),
    };
    let operation = operation?;
    http_effect::execute_timeout(
        state,
        on_timeout(&operation),
        std::time::Duration::from_secs(120),
        move |api, now_unix| {
            let now = clock(now_unix)?;
            let (_, transition) = crate::projects::transition_context().map_err(Error::from)?;
            let expires = crate::renewal::expiry(&now)?;
            let owner = api.action_owner(&identity)?;
            let cancelling = matches!(operation, Operation::Cancel(_));
            if cancelling {
                crate::preparation_http::disarm(api, &identity, now_unix)?;
            }
            let result = runs::apply(
                owner,
                &identity,
                operation,
                Context {
                    now: &now,
                    expires: &expires,
                    transition_id: &transition,
                },
            );
            match result {
                Err(refused)
                    if cancelling
                        && refused.status == 409
                        // The server may still send a later Attempt of a change it began.
                        && api.submission(&identity, now_unix).is_ok_and(|current| {
                            current["status"] == "PREPARED"
                                && current["attempt_id"] == "attempt-001"
                        }) =>
                {
                    Err(Error {
                        status: 409,
                        code: "SUBMISSION_NOT_SENT",
                        detail: crate::error::NOT_SENT,
                    })
                }
                result => result,
            }
        },
    )
    .await
}

pub(super) async fn artifact_metadata(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> http_effect::Reply {
    let Path(identity) = path.map_err(|_| invalid())?;
    if validate_action_id(&identity).is_err() {
        return Err(invalid());
    }
    api::no_parameters(raw.as_deref())?;
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        match api.action_owner(&identity)? {
            Owner::Cloud(cloud) => cloud.artifacts(&identity).map_err(Into::into),
            Owner::Slurm(slurm) => slurm.artifacts(&identity).map_err(Into::into),
        }
    })
    .await
}

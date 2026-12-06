use crate::{
    AppState, api,
    backends::{
        cloud::service::{Continue, ExternalExecutors},
        slurm::service as slurm,
    },
    error::Error,
    http_effect::{self, OnTimeout},
    runs::{self, Owner},
};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, RawQuery, State},
    response::Response,
    routing::{get, post},
};
use serde_json::{Value, json};
use std::sync::Arc;
fn invalid() -> Error {
    Error {
        status: 422,
        code: "INVALID_EXPERIMENT_PREPARATION",
        detail: "invalid experiment configuration or exact preparation identity",
    }
}
fn external(slurm: &Option<Arc<slurm::Service>>) -> Option<ExternalExecutors> {
    slurm.as_deref().map(|service| ExternalExecutors {
        executors: service.executors(),
        code_delivery: service.code_executors(),
    })
}
pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/runs/{project}/{run}/preparation", get(discover))
        .route(
            "/api/projects/{project}/experiment-preparations",
            post(prepare),
        )
        .route(
            "/api/projects/{project}/experiment-preparations/{identity}",
            get(show),
        )
        .route(
            "/api/projects/{project}/experiment-preparations/{identity}/continue",
            post(advance),
        )
        .route(
            "/api/projects/{project}/experiment-preparations/{identity}/auto-submit",
            post(arm_auto_submit),
        )
        .layer(DefaultBodyLimit::max(128 * 1024))
}
async fn discover(
    State(state): State<Arc<AppState>>,
    Path((project, run)): Path<(String, String)>,
    RawQuery(query): RawQuery,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, now| {
        let preparation = match api.cloud() {
            Some(cloud) => cloud.experiment_for_run(&project, &run)?,
            None => match api.submissions() {
                Some(slurm) => slurm.experiment_for_run(&project, &run)?,
                None => None,
            },
        };
        if let Some(value) = preparation {
            return Ok(value);
        }
        let now = timestamp(now)?;
        match api.run_owner(&project, &run)? {
            Owner::Cloud(cloud) => cloud.for_run(&project, &run, &now).map_err(Into::into),
            Owner::Slurm(slurm) => slurm.for_run(&project, &run, &now).map_err(Into::into),
        }
    })
    .await
}
fn timestamp(now: f64) -> Result<String, Error> {
    time::OffsetDateTime::from_unix_timestamp(now as i64)
        .map_err(|_| invalid())?
        .format(&time::format_description::well_known::Rfc3339)
        .map_err(|_| invalid())
}
async fn prepare(
    State(state): State<Arc<AppState>>,
    Path(project): Path<String>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let request: ml_exp_core::preparation::Request = match ml_exp_core::json::mapping(&body)
        .ok()
        .and_then(|m| serde_json::from_value(Value::Object(m)).ok())
    {
        Some(r) => r,
        None => return http_effect::failure(invalid()),
    };
    if let Err(reason) = request.validate(&project) {
        return http_effect::failure(Error {
            status: 422,
            code: "INVALID_EXPERIMENT_PREPARATION",
            detail: reason,
        });
    }
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        if let Some(cloud) = api.cloud() {
            return cloud
                .experiment_prepare(&project, request, external(&api.submissions()).as_ref())
                .map_err(Into::into);
        }
        if request.runtime.is_none() {
            if let Some(slurm) = api.submissions() {
                return slurm
                    .experiment_prepare(&project, request)
                    .map_err(Into::into);
            }
        }
        api.cloud_only()?
            .experiment_prepare(&project, request, external(&api.submissions()).as_ref())
            .map_err(Into::into)
    })
    .await
}
async fn show(
    State(state): State<Arc<AppState>>,
    Path((project, id)): Path<(String, String)>,
    RawQuery(query): RawQuery,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        if let Some(cloud) = api.cloud() {
            return cloud.experiment_status(&project, &id).map_err(Into::into);
        }
        if let Some(slurm) = api.submissions() {
            return slurm.experiment_status(&project, &id).map_err(Into::into);
        }
        api.cloud_only()?
            .experiment_status(&project, &id)
            .map_err(Into::into)
    })
    .await
}
async fn advance(
    State(state): State<Arc<AppState>>,
    Path((project, id)): Path<(String, String)>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let confirmation = format!("PREPARE {id}");
    if ml_exp_core::json::mapping(&body).ok().map(Value::Object)
        != Some(json!({"confirmation":confirmation}))
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::RunCreate, move |api, _| {
        let (now, transition) = crate::projects::transition_context()?;
        let timestamp =
            time::OffsetDateTime::parse(&now, &time::format_description::well_known::Rfc3339)
                .map_err(|_| invalid())?;
        let expires = (timestamp + time::Duration::minutes(30))
            .format(&time::format_description::well_known::Rfc3339)
            .map_err(|_| invalid())?;
        let context = runs::Context {
            now: &now,
            expires: &expires,
            transition_id: &transition,
        };
        if api.cloud().is_none() {
            if let Some(slurm) = api.submissions() {
                return slurm
                    .experiment_continue(&project, &id, &confirmation, context)
                    .map_err(Into::into);
            }
        }
        let cloud = api.cloud_only()?;
        let slurm = api.submissions();
        match cloud.experiment_continue(
            &project,
            &id,
            &confirmation,
            external(&slurm).as_ref(),
            context,
        )? {
            Continue::View(view) => Ok(view),
            // No lock is held across these calls. A repeat reaches the same Run and
            // the same immutable Slurm slot, and `experiment_finish` refuses any other.
            Continue::SubmitElsewhere { run, approval } => {
                let slurm = api.slurm_only()?;
                let run_id = run.run_id.clone();
                slurm
                    .create_run(&project, *run, &now)
                    .map_err(crate::submission_http::creation_failure)?;
                let submission = slurm.prepare(&project, &run_id, approval, context)?;
                cloud
                    .experiment_finish(&project, &id, submission)
                    .map_err(Into::into)
            }
        }
    })
    .await
}

async fn arm_auto_submit(
    State(state): State<Arc<AppState>>,
    Path((project, id)): Path<(String, String)>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let confirmation = format!("AUTO_SUBMIT {id}");
    if ml_exp_core::json::mapping(&body).ok().map(Value::Object)
        != Some(json!({"confirmation": confirmation}))
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        api.cloud_only()?
            .arm_auto_submit(&project, &id, &confirmation)
            .map_err(Into::into)
    })
    .await
}

/// Advance armed preparations whose images finished building/converting and
/// execute their prepared Submission once through the idempotent `runs::apply`
/// path (never bypassing the sealed cloud outbox or Slurm ledger).
pub(crate) fn drive_auto_submit_once(api: &crate::api::Api) {
    let Some(cloud) = api.cloud() else {
        return;
    };
    let pending = cloud.pending_auto_submit_preparations();
    if pending.is_empty() {
        return;
    }
    for (project, prep_id, existing_sub) in pending {
        let Ok((now, transition)) = crate::projects::transition_context() else {
            return;
        };
        let Ok(ts) =
            time::OffsetDateTime::parse(&now, &time::format_description::well_known::Rfc3339)
        else {
            return;
        };
        let Ok(expires) = (ts + time::Duration::minutes(30))
            .format(&time::format_description::well_known::Rfc3339)
        else {
            return;
        };
        let context = runs::Context {
            now: &now,
            expires: &expires,
            transition_id: &transition,
        };
        let mut submission_id = existing_sub;
        if submission_id.is_none() {
            let Ok(view) = cloud.experiment_status(&project, &prep_id) else {
                continue;
            };
            // If the Run was already materialized (e.g. via a baremetal/external path or
            // prior attempt), stop retrying this preparation slot so it never loops forever.
            if view["run_id"]
                .as_str()
                .is_some_and(|run_id| api.run_exists(&project, run_id))
            {
                let _ = cloud.mark_auto_submitted(&project, &prep_id);
                continue;
            }
            let classified = ml_exp_core::preparation::classify_pending(&view, None);
            if classified.state == "FAILED" {
                let _ = cloud.abandon_preparation(&project, &prep_id, &classified.note);
                continue;
            }
            let runtime = &view["runtime"];
            let rt_status = runtime["status"].as_str().unwrap_or("");
            let rt_id = runtime["runtime_id"].as_str().unwrap_or("");
            if rt_status == "RECONCILE_REQUIRED" {
                if !runtime["build_error"].is_null() {
                    // Build/conversion failed terminally; abandon so shared runtime rebuilds never resurrect it.
                    let reason = runtime["build_error"]["stderr"]
                        .as_str()
                        .or_else(|| runtime["build_error"]["code"].as_str())
                        .unwrap_or("image build/conversion failed");
                    let _ = cloud.abandon_preparation(&project, &prep_id, reason);
                    continue;
                }
                if !rt_id.is_empty() {
                    let _ = cloud.reconcile_runtime(&project, rt_id);
                }
                continue;
            }
            if rt_status == "EXECUTING" {
                // If an OCI->SIF conversion is running on a Slurm gateway across an API
                // restart (not in local active_builds), reconcile checks the gateway receipt.
                if runtime["phase"] == "OCI_TO_SIF" && !rt_id.is_empty() {
                    let _ = cloud.reconcile_runtime(&project, rt_id);
                }
                continue;
            }
            if !matches!(rt_status, "READY" | "EXISTING") {
                continue;
            }
            let confirmation = format!("PREPARE {prep_id}");
            let slurm = api.submissions();
            let advanced = match cloud.experiment_continue(
                &project,
                &prep_id,
                &confirmation,
                external(&slurm).as_ref(),
                context,
            ) {
                Ok(Continue::View(v)) => v,
                Ok(Continue::SubmitElsewhere { run, approval }) => {
                    if let Ok(slurm) = api.slurm_only() {
                        let run_id = run.run_id.clone();
                        match slurm
                            .create_run(&project, *run, &now)
                            .map_err(crate::submission_http::creation_failure)
                            .and_then(|_| {
                                slurm
                                    .prepare(&project, &run_id, approval, context)
                                    .map_err(Error::from)
                            })
                            .and_then(|sub| {
                                cloud
                                    .experiment_finish(&project, &prep_id, sub)
                                    .map_err(Error::from)
                            }) {
                            Ok(v) => v,
                            Err(_) => continue,
                        }
                    } else {
                        continue;
                    }
                }
                Err(_) => continue,
            };
            submission_id = advanced["submission"]["submission_id"]
                .as_str()
                .map(str::to_owned);
        }
        let Some(sub_id) = submission_id else {
            continue;
        };
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let Ok(sub_view) = api.submission(&sub_id, now_unix) else {
            continue;
        };
        match sub_view["status"].as_str() {
            Some("PREPARED") => {
                if sub_view["next_action"] == "REPREPARE" {
                    // Gate expired or preparation became blocked; stop retrying forever.
                    let _ = cloud.mark_auto_submitted(&project, &prep_id);
                    continue;
                }
                let Ok(owner) = api.action_owner(&sub_id) else {
                    continue;
                };
                let op = runs::Operation::Execute {
                    confirmation: format!("EXECUTE {sub_id}"),
                    reason: "auto-submitted by server when image became READY".into(),
                };
                match runs::apply(owner, &sub_id, op, context) {
                    Ok(_) => {
                        let _ = cloud.mark_auto_submitted(&project, &prep_id);
                    }
                    Err(err) if (400..500).contains(&err.status) => {
                        // Permanent refusal (e.g. 409 SLURM_DELIVERY_REFUSED / expired gate /
                        // conflict): never loop forever holding backend locks every 10s.
                        eprintln!(
                            "auto-submit stopped for {project}/{prep_id} ({sub_id}): HTTP {} {}",
                            err.status, err.code
                        );
                        let _ = cloud.mark_auto_submitted(&project, &prep_id);
                    }
                    Err(_) => {
                        // Transient 5xx (e.g. 503 SUBMISSION_BUSY / gateway timeout): retry later.
                    }
                }
            }
            Some("EXECUTING") => {
                // In flight on another request; wait for it to settle.
            }
            Some(_) => {
                // Already VERIFIED / BLOCKED / settled.
                let _ = cloud.mark_auto_submitted(&project, &prep_id);
            }
            None => {}
        }
    }
}

pub fn start_auto_submit_worker(
    api: Arc<crate::api::Api>,
) -> std::io::Result<crate::background::Worker> {
    crate::background::Worker::spawn("native-auto-submit", move |stop| {
        while !stop.requested() {
            drive_auto_submit_once(&api);
            for _ in 0..10 {
                if !stop.pause() {
                    return;
                }
            }
        }
    })
}

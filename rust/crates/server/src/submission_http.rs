//! Narrow submission HTTP effects for either backend, which `runs` chooses between.
//! GET is local-only; reconcile observes the original provider identity, while only
//! execute can submit a new scheduler job.
use crate::{
    AppState, api,
    backends::slurm::service as slurm,
    error::Error,
    http_effect::{self, OnTimeout},
    runs::{self, Acknowledge, Context, Operation, Owner},
};
use axum::{
    Router,
    body::Bytes,
    extract::{
        DefaultBodyLimit, Path, RawQuery, State,
        rejection::{BytesRejection, PathRejection},
    },
    response::Response,
    routing::{get, post},
};
use ml_exp_core::{first_submission::native::Approval, operations::validate_action_id};
use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

mod changes;
pub(crate) use changes::creation_failure;
#[cfg(test)]
use changes::on_timeout;
use changes::{artifact_metadata, change, existing, identities, prepare};

const MAX_BODY: usize = 8 * 1024 * 1024;
pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/runs/{project}/{run}/submissions", post(prepare))
        .route("/api/runs/{project}/{run}/submission", get(existing))
        .route("/api/projects/{project}/runs", post(create))
        .route("/api/observer", get(observer))
        .route("/api/runs/{project}/{run}/tracking", get(tracking))
        .route(
            "/api/runs/{project}/{run}/workspace-sync",
            post(workspace_sync),
        )
        .route("/api/submissions/{identity}/{operation}", post(change))
        .route(
            "/api/runs/{project}/{run}/checkpoints",
            get(run_checkpoint_list),
        )
        .route(
            "/api/runs/{project}/{run}/checkpoints/{checkpoint}",
            get(run_checkpoint_read),
        )
        .route(
            "/api/runs/{project}/{run}/attempts/{attempt}/archive-final",
            post(archive_final),
        )
        .route(
            "/api/runs/{project}/{run}/attempts/{attempt}/checkpoints",
            get(checkpoint_list),
        )
        .route(
            "/api/runs/{project}/{run}/attempts/{attempt}/checkpoints/{checkpoint}",
            get(checkpoint_read),
        )
        .route(
            "/api/submissions/{identity}/artifacts",
            get(artifact_metadata),
        )
        .route(
            "/api/submissions/{identity}/artifacts/{sha256}",
            get(slurm::artifact_http::download),
        )
        .layer(DefaultBodyLimit::max(MAX_BODY))
}
async fn workspace_sync(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let Ok(Path((project, run))) = path else {
        return http_effect::failure(invalid());
    };
    if ml_exp_core::identity::validate_id(&project).is_err()
        || ml_exp_core::identity::validate_id(&run).is_err()
        || api::no_parameters(raw.as_deref()).is_err()
        || body
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            != Some(serde_json::json!({}))
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        let failure = || {
            crate::error::error(
                409,
                "WORKSPACE_UNAVAILABLE",
                "requires a W&B Run with confirmed, visible metrics",
            )
        };
        let store = crate::tracking::Source::tracking_journal(api, &project, &run)
            .map_err(|_| failure())?;
        crate::tracking::workspace::sync(&store, &project, &run).map_err(|_| failure())
    })
    .await
}
async fn tracking(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> Response {
    let Ok(Path((project, run))) = path else {
        return http_effect::failure(invalid());
    };
    if ml_exp_core::identity::validate_id(&project).is_err()
        || ml_exp_core::identity::validate_id(&run).is_err()
    {
        return http_effect::failure(invalid());
    }
    if let Err(error) = api::no_parameters(raw.as_deref()) {
        return http_effect::failure(error);
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let mut value = if let Some(value) = api.local_tracking_status(&project, &run)? {
            value
        } else {
            match api.run_owner(&project, &run)? {
                Owner::Cloud(cloud) => cloud.tracking_status(&project, &run)?,
                Owner::Slurm(slurm) => slurm.tracking_status(&project, &run)?,
            }
        };
        let store = crate::records::Store::read_only(api.periodic_root());
        if let Ok(guard) = store.guard(&project, &run) {
            if let Ok(Some(binding)) = store.binding(&guard) {
                if let Ok(Some(status)) = crate::tracking::workspace::status(&store, &binding) {
                    value["workspace"] = status;
                }
            }
        }
        Ok(value)
    })
    .await
}
async fn observer(State(state): State<Arc<AppState>>, RawQuery(raw): RawQuery) -> Response {
    if let Err(error) = api::no_parameters(raw.as_deref()) {
        return http_effect::failure(error);
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        api.slurm_only()?.background_status().map_err(Into::into)
    })
    .await
}
async fn archive_final(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Bytes,
) -> Response {
    let Ok(Path((project, run, attempt))) = path else {
        return http_effect::failure(invalid());
    };
    if identities(&project, &run).is_err()
        || ml_exp_core::identity::validate_attempt(&attempt).is_err()
        || api::no_parameters(raw.as_deref()).is_err()
        || ml_exp_core::json::mapping(&body).ok().map(Value::Object)
            != Some(
                serde_json::json!({"confirmation":format!("ARCHIVE FINAL {project}/{run}/{attempt}")}),
            )
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        match api.run_owner(&project, &run)? {
            Owner::Slurm(slurm) => slurm
                .archive_final(&project, &run, &attempt)
                .map_err(Into::into),
            Owner::Cloud(_) => Err(crate::error::error(
                422,
                "SLURM_BACKFILL_ONLY",
                "archive-final is only available for legacy managed Slurm attempts",
            )),
        }
    })
    .await
}
async fn checkpoint_list(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> Response {
    let Ok(Path((project, run, attempt))) = path else {
        return http_effect::failure(invalid());
    };
    if let Err(error) = api::no_parameters(raw.as_deref()) {
        return http_effect::failure(error);
    }
    checkpoint_get(state, project, run, attempt, None).await
}
async fn checkpoint_read(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> Response {
    let Ok(Path((project, run, attempt, id))) = path else {
        return http_effect::failure(invalid());
    };
    if let Err(error) = api::no_parameters(raw.as_deref()) {
        return http_effect::failure(error);
    }
    checkpoint_get(state, project, run, attempt, Some(id)).await
}
/// The Run's current Attempt's checkpoints, named by the Run alone.
async fn run_checkpoint_list(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> Response {
    let Ok(Path((project, run))) = path else {
        return http_effect::failure(invalid());
    };
    if let Err(error) = api::no_parameters(raw.as_deref()) {
        return http_effect::failure(error);
    }
    run_checkpoint_get(state, project, run, None).await
}
/// One checkpoint of the Run, in whichever Attempt registered it.
async fn run_checkpoint_read(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> Response {
    let Ok(Path((project, run, id))) = path else {
        return http_effect::failure(invalid());
    };
    if let Err(error) = api::no_parameters(raw.as_deref()) {
        return http_effect::failure(error);
    }
    run_checkpoint_get(state, project, run, Some(id)).await
}
async fn run_checkpoint_get(
    state: Arc<AppState>,
    project: String,
    run: String,
    id: Option<String>,
) -> Response {
    if identities(&project, &run).is_err()
        || id
            .as_ref()
            .is_some_and(|id| ml_exp_core::checkpoints::validate_checkpoint_id(id).is_err())
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        match api.run_owner(&project, &run)? {
            Owner::Cloud(cloud) => cloud
                .run_checkpoints(&project, &run, id.as_deref())
                .map_err(Into::into),
            Owner::Slurm(slurm) => slurm
                .run_checkpoints(&project, &run, id.as_deref())
                .map_err(Into::into),
        }
    })
    .await
}
async fn checkpoint_get(
    state: Arc<AppState>,
    project: String,
    run: String,
    attempt: String,
    id: Option<String>,
) -> Response {
    if ml_exp_core::identity::validate_id(&project).is_err()
        || ml_exp_core::identity::validate_id(&run).is_err()
        || ml_exp_core::identity::validate_attempt(&attempt).is_err()
        || id
            .as_ref()
            .is_some_and(|id| ml_exp_core::checkpoints::validate_checkpoint_id(id).is_err())
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        match api.run_owner(&project, &run)? {
            Owner::Cloud(cloud) => cloud
                .checkpoints(&project, &run, &attempt, id.as_deref())
                .map_err(Into::into),
            Owner::Slurm(slurm) => slurm
                .checkpoints(&project, &run, &attempt, id.as_deref())
                .map_err(Into::into),
        }
    })
    .await
}
fn invalid() -> Error {
    Error {
        status: 422,
        code: "INVALID_SUBMISSION_REQUEST",
        detail: "invalid native submission identity or request",
    }
}
fn decode<T: serde::de::DeserializeOwned>(body: Result<Bytes, BytesRejection>) -> Result<T, Error> {
    let bytes = body.map_err(|error| Error {
        status: if error.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
            413
        } else {
            422
        },
        code: "INVALID_SUBMISSION_BODY",
        detail: "submission body is invalid or exceeds 8 MiB",
    })?;
    let value = ml_exp_core::json::mapping(&bytes).map_err(|_| invalid())?;
    serde_json::from_value(Value::Object(value)).map_err(|_| invalid())
}
fn clock(now: f64) -> Result<String, Error> {
    if !now.is_finite() {
        return Err(invalid());
    }
    let value =
        OffsetDateTime::from_unix_timestamp_nanos((now * 1e9) as i128).map_err(|_| invalid())?;
    value.format(&Rfc3339).map_err(|_| invalid())
}
async fn create(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let Ok(Path(project)) = path else {
        return http_effect::failure(invalid());
    };
    if ml_exp_core::identity::validate_id(&project).is_err() {
        return http_effect::failure(invalid());
    }
    if let Err(error) = api::no_parameters(raw.as_deref()) {
        return http_effect::failure(error);
    }
    let request: ml_exp_core::first_submission::native::creation::Request = match decode(body) {
        Ok(value) => value,
        Err(error) => return http_effect::failure(error),
    };
    http_effect::execute(state, OnTimeout::RunCreate, move |api, now| {
        if let Some(cloud) = api.cloud() {
            if cloud.accepts(&request.executor) {
                return cloud
                    .create_run(&project, request, &clock(now)?)
                    .map_err(Into::into);
            }
        }
        api.slurm_only()?
            .create_run(&project, request, &clock(now)?)
            .map_err(creation_failure)
    })
    .await
}

#[cfg(test)]
mod tests;

use crate::{
    AppState, api,
    error::Error,
    http_effect::{self, OnTimeout},
};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, RawQuery, State},
    http::HeaderMap,
    response::Response,
    routing::{get, post},
};
use serde_json::{Value, json};
use std::sync::Arc;
fn invalid() -> Error {
    Error {
        status: 422,
        code: "INVALID_ADMINISTRATIVE_REQUEST",
        detail: "invalid administrative request or exact confirmation",
    }
}
fn service(api: &api::Api) -> Result<Arc<crate::administration::Service>, Error> {
    api.administration().ok_or(Error {
        status: 501,
        code: "ADMINISTRATION_DISABLED",
        detail: "administrative deletion is not configured",
    })
}
pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/admin/submissions/{action}/maintenance", post(prepare))
        .route("/api/admin/maintenance/{identity}", get(show))
        .route("/api/admin/maintenance/{identity}/execute", post(execute))
        .route("/api/admin/runs/{project}/{run}/retire", post(retire))
        .route(
            "/api/worker-exchange/{project}/{run}/{attempt}/maintenance",
            post(receive),
        )
        .layer(DefaultBodyLimit::max(262144))
}
async fn prepare(
    State(state): State<Arc<AppState>>,
    Path(action): Path<String>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let request = match ml_exp_core::json::object::<crate::administration::Request>(&body) {
        Some(r) => r,
        None => return http_effect::failure(invalid()),
    };
    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        std::time::Duration::from_secs(180),
        move |api, time| {
            service(api)?.prepare(&action, request, &http_effect::rfc3339(time, invalid())?)
        },
    )
    .await
}
async fn show(
    State(state): State<Arc<AppState>>,
    Path(identity): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        service(api)?.status(&identity)
    })
    .await
}
async fn execute(
    State(state): State<Arc<AppState>>,
    Path(identity): Path<String>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let confirmation = format!("DELETE {identity}");
    if ml_exp_core::json::mapping(&body).ok().map(Value::Object)
        != Some(json!({"confirmation":confirmation}))
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        std::time::Duration::from_secs(930),
        move |api, _| service(api)?.execute(&identity, &confirmation),
    )
    .await
}
async fn retire(
    State(state): State<Arc<AppState>>,
    Path((project, run)): Path<(String, String)>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let confirmation = format!("DELETE {project}/{run}");
    if ml_exp_core::json::mapping(&body).ok().map(Value::Object)
        != Some(json!({"confirmation":confirmation}))
    {
        return http_effect::failure(invalid());
    }
    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        std::time::Duration::from_secs(180),
        move |api, time| {
            service(api)?.retire(
                &project,
                &run,
                &confirmation,
                &http_effect::rfc3339(time, invalid())?,
            )
        },
    )
    .await
}
async fn receive(
    State(state): State<Arc<AppState>>,
    Path((project, run, attempt)): Path<(String, String, String)>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if api::no_parameters(query.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let Some(token) = http_effect::bearer(&headers).map(str::to_owned) else {
        return http_effect::failure(Error {
            status: 401,
            code: "WORKER_AUTH_REQUIRED",
            detail: "Attempt worker authentication required",
        });
    };
    let receipt = match ml_exp_core::json::mapping(&body) {
        Ok(m) => Value::Object(m),
        Err(_) => return http_effect::failure(invalid()),
    };
    http_effect::execute(state, OnTimeout::Effect, move |api, time| {
        // A state purge is the platform's own plan, kept beside its Attempt, and needs
        // no administration. Any other plan is an administrative one.
        // Its own failure never stops an administrative receipt: a purge receipt that
        // fails here is refused there too, and the purge runs its plan again.
        if let Some(cloud) = api.cloud() {
            if let Ok(Some(value)) = cloud.receive_purge(
                &project,
                &run,
                &attempt,
                &token,
                &receipt,
                &http_effect::rfc3339(time, invalid())?,
            ) {
                return Ok(value);
            }
        }
        service(api)?.receive(&project, &run, &attempt, &token, receipt)
    })
    .await
}

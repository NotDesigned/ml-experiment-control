//! Native HTTP boundary with isolated storage and explicitly configured effects.
#[macro_use]
mod why;

#[cfg(test)]
#[path = "../../../tests/support/model.rs"]
mod model;

pub mod administration;
mod administration_http;
pub mod api;
pub mod backends;
pub mod background;
mod capacity_http;
pub mod checkpoints;
mod data_delivery_http;
mod data_sync_http;
mod storage_http;
pub use data_sync_http::settle_interrupted_syncs;
mod dataset_http;
pub mod deletion;
pub mod deployment;
pub mod error;
mod exec_http;
pub mod experiments;
mod http_effect;
mod local_http;
mod native_contract;
pub mod objects;
pub mod operations;
pub mod periodic;
mod preparation_http;
#[doc(hidden)]
pub use preparation_http::AutoSubmit;
pub use preparation_http::start_auto_submit_worker;
pub mod projects;
pub mod read_config;
mod read_http;
pub mod read_model;
mod readiness;
pub mod records;
mod renewal;
pub mod runs;
pub mod sources;
pub mod storage;
mod submission_http;
pub mod tracking;
use axum::{
    Json, Router,
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use ml_exp_io::read_private;
use serde_json::json;
use std::{path::Path, sync::Arc};
use subtle::ConstantTimeEq;

mod routes;
mod schema;
pub use routes::app;
#[cfg(test)]
use schema::schema_document;
use schema::{schema, unavailable};

// No Debug implementation: credentials must not reach logs or error formatting.
pub struct Auth {
    token: String,
}
impl Auth {
    pub fn load(path: &Path) -> Result<Self, &'static str> {
        let bytes = read_private(path, 4096, true).map_err(why!(
            "invalid private daemon token file",
            "daemon token file unreadable"
        ))?;
        let token = String::from_utf8(bytes)
            .map_err(why!(
                "invalid daemon token encoding",
                "daemon token encoding invalid"
            ))?
            .trim()
            .to_owned();
        ml_exp_core::auth::validate_bearer(&token, 32, 4096).map_err(why!(
            "daemon token needs 32..4096 header-safe ASCII characters",
            "daemon token format invalid"
        ))?;
        Ok(Self { token })
    }
}

/// Pure HTTP-boundary policy. It never reads configuration or dispatches a request.
/// Exactly one Authorization header, compared in constant time.
fn authorized(token: &str, headers: &HeaderMap) -> bool {
    http_effect::bearer(headers)
        .is_some_and(|supplied| bool::from(supplied.as_bytes().ct_eq(token.as_bytes())))
}

pub(crate) struct AppState {
    auth: Auth,
    api: Option<Arc<api::Api>>,
    effect_slots: Arc<tokio::sync::Semaphore>,
    data_slots: Arc<tokio::sync::Semaphore>,
    /// Jobs fetching their worker and code, apart from dataset transfers. Each is streamed
    /// from a file through a small buffer, so even all of these cost the server little.
    download_slots: Arc<tokio::sync::Semaphore>,
    /// Commands and result downloads that run over SSH while the caller waits. One can last
    /// an hour, so they never hold a permit that a short request needs.
    gateway_slots: Arc<tokio::sync::Semaphore>,
}

/// A job that fails before its first report leaves no logs on some providers. These
/// lines show how far it got, and whether it said why it stopped: the path names only
/// the Attempt, and no credential.
fn worker_fetch(method: &Method, path: &str) -> Option<String> {
    let parts: Vec<_> = path.split('/').collect();
    (parts.len() == 7
        && parts[2] == "worker-exchange"
        && (*method == Method::GET && matches!(parts[6], "package" | "code" | "worker")
            || *method == Method::POST && parts[6] == "startup-failure"))
        .then(|| format!("{}/{}/{} {}", parts[3], parts[4], parts[5], parts[6]))
}

const MIN_CLIENT_VERSION: &str = "0.39.0";

async fn guard(State(state): State<Arc<AppState>>, request: Request, next: Next) -> Response {
    // Scoped agent data-plane routes enforce their own revocable `ml_exp_agt_...`
    // bearer token inside their handlers and never accept or grant admin access.
    if backends::cloud::service::is_agent_data_plane_route(request.method(), request.uri().path()) {
        return next.run(request).await;
    }
    // This route has separate, Attempt-scoped authentication in its handler.
    // A worker credential is never accepted by any ordinary API route.
    if request.method() == Method::POST
        && (request.uri().path().starts_with("/api/worker-exchange/")
            || request.uri().path().starts_with("/api/dataset-exchange/"))
        || request.method() == Method::GET && {
            let parts: Vec<_> = request.uri().path().split('/').collect();
            parts.len() == 7
                && parts[1] == "api"
                && parts[2] == "worker-exchange"
                && matches!(
                    parts[6],
                    "status" | "package" | "code" | "code-content" | "worker"
                )
        }
    {
        let fetch = worker_fetch(request.method(), request.uri().path());
        let response = next.run(request).await;
        if let Some(fetch) = fetch {
            eprintln!(
                "worker-fetch: {fetch} status={}",
                response.status().as_u16()
            );
        }
        return response;
    }
    if !authorized(&state.auth.token, request.headers()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"detail":"authentication required"})),
        )
            .into_response();
    }
    let mut response = next.run(request).await;
    if state.api.is_some() {
        response.headers_mut().insert(
            "x-ml-exp-feedback",
            axum::http::HeaderValue::from_static("1"),
        );
    }
    response.headers_mut().insert(
        "x-ml-exp-client-min",
        axum::http::HeaderValue::from_static(MIN_CLIENT_VERSION),
    );
    response.headers_mut().insert(
        "x-ml-exp-client-max",
        axum::http::HeaderValue::from_static(env!("CARGO_PKG_VERSION")),
    );
    response
}

/// Checkpoint reads by Run alone, and checkpoint references and retries whose
/// Attempt the server fills in. A client leaves the Attempt out only when this is listed.
pub const RUN_CENTRIC: &str = "run-centric-attempts.v1";
fn health_document(
    projects: usize,
    workspace_id: &str,
    reads: bool,
    lifecycle: bool,
    sources: Option<&sources::Service>,
    submissions: Option<&backends::slurm::service::Service>,
) -> serde_json::Value {
    let mut capabilities = vec!["bearer-auth.v1", "deployment-readiness.v1"];
    if reads {
        capabilities.push("feedback.v1");
        capabilities.push("metric-health.v1");
    }
    if lifecycle {
        capabilities.push("project-lifecycle.v1");
    }
    if sources.is_some() {
        capabilities.push("source-archive.v1");
    }
    if submissions.is_some() {
        capabilities.push("native-submissions.v1");
        capabilities.push("native-worker-observation.v1");
        capabilities.push("execution-progress.v1");
        capabilities.push("native-checkpoints.v1");
        capabilities.push("checkpoint-record-read.v1");
        capabilities.push(RUN_CENTRIC);
        capabilities.push("native-artifacts.v1");
        capabilities.push("native-cancellation.v1");
        capabilities.push("native-metric-history.v1");
        capabilities.push("native-tracking-status.v1");
        if submissions.is_some_and(backends::slurm::service::Service::can_create_runs) {
            capabilities.push("native-attempt-retry.v1");
        }
    }
    if submissions.is_some_and(backends::slurm::service::Service::can_create_runs) {
        capabilities.push("native-run-creation.v1");
    }
    if submissions.is_some_and(backends::slurm::service::Service::has_datasets) {
        capabilities.push("native-datasets.v1");
    }
    json!({
        "status":"ok", "server_version":env!("CARGO_PKG_VERSION"),
        "client_versions":{"min":MIN_CLIENT_VERSION,"max":env!("CARGO_PKG_VERSION")},
        "openapi_path":"/api/v2/openapi.json", "capabilities":capabilities,
        "projects":projects, "workspace_id":workspace_id, "local_reads_configured":reads,
        "source_archive_limits":sources.map(sources::Service::limits),
        "scheduler_mutations":submissions.is_some_and(backends::slurm::service::Service::enabled),
        "run_writes":submissions.is_some_and(backends::slurm::service::Service::can_create_runs),
        "deployment":readiness::observe(None)
    })
}

async fn health(State(state): State<Arc<AppState>>) -> crate::http_effect::Reply {
    if state.api.is_none() {
        return Ok(
            Json(health_document(0, "unconfigured", false, false, None, None)).into_response(),
        );
    }
    http_effect::execute(state, http_effect::OnTimeout::NoEffect, |api, _| {
        let mut document = health_document(
            api.active_project_count()?,
            api.workspace_id(),
            true,
            api.lifecycle().is_some(),
            api.sources().as_deref(),
            api.submissions().as_deref(),
        );
        document["deployment"] = readiness::observe(Some(api));
        let mut enabled = vec![
            "backend-catalogue.v1",
            "dataset-aliases.v1",
            "project-runs.v1",
            "native-active-runs.v1",
            "run-groups.v1",
        ];
        if api
            .lifecycle()
            .is_some_and(|lifecycle| lifecycle.supports_creation())
        {
            enabled.push("project-creation.v1");
        }
        if api.submissions().is_some() || api.cloud().is_some() {
            enabled.push("backend-capacity.v1");
            enabled.push("native-experiment-preparations.v1");
            enabled.push("ephemeral-exec.v1");
            enabled.push("exec-shared-data.v1");
            enabled.push("data-sync.v1");
        }
        if api.administration().is_some() {
            enabled.push("native-administration.v1");
        }
        if let Some(cloud) = api.cloud() {
            enabled.extend([
                "native-experiment-preparations.v1",
                "native-preparation-auto-submit.v1",
                "native-preparation-cancel.v1",
                "native-cloud-submissions.v1",
                "execution-progress.v1",
                "native-submissions.v1",
                "native-cancellation.v1",
                "native-scheduler-observation.v1",
                "native-agent-executors.v1",
                "checkpoint-record-read.v1",
                RUN_CENTRIC,
            ]);
            if cloud.can_create_runs() {
                enabled.extend(["native-run-creation.v1", "native-attempt-retry.v1"]);
            }
            if cloud.has_debug() {
                enabled.push("native-debug-machines.v1");
            }
            if cloud.has_builds() {
                enabled.push("native-runtime-builds.v1");
            }
            if cloud.has_datasets() {
                enabled.extend([
                    "native-datasets.v1",
                    "native-object-datasets.v1",
                    // v2: each part carries its CRC-64, and `complete` reads no byte.
                    // A v1 client finds no direct upload and sends through the server.
                    "native-dataset-direct-upload.v2",
                ]);
                if cloud.has_oss_import() {
                    enabled.push("native-oss-dataset-import.v2");
                }
            }
            if cloud.lists_oss() {
                enabled.push("oss-listing.v1");
            }
            if cloud.has_exchange() {
                enabled.extend([
                    "native-worker-observation.v1",
                    "native-metric-history.v1",
                    "native-checkpoints.v1",
                    "native-tracking-status.v1",
                ]);
            }
            if cloud.has_collectors() {
                enabled.push("native-cloud-sync.v1");
            }
            if cloud.has_artifacts() {
                enabled.push("native-artifacts.v1");
            }
            document["cloud_scheduler_mutations"] = json!(cloud.enabled());
            document["cloud_run_creation"] = json!(cloud.can_create_runs());
            document["scheduler_mutations"] =
                json!(cloud.enabled() || document["scheduler_mutations"] == true);
            document["run_writes"] =
                json!(cloud.can_create_runs() || document["run_writes"] == true);
        }
        if api.local_enabled() {
            enabled.extend([
                "native-local-metrics.v1",
                "native-metric-history.v1",
                "native-tracking-status.v1",
            ]);
            document["local_run_creation"] = json!(true);
        }
        let capabilities = document["capabilities"]
            .as_array_mut()
            .expect("capabilities");
        for capability in enabled {
            if !capabilities.iter().any(|value| value == capability) {
                capabilities.push(json!(capability));
            }
        }
        Ok(document)
    })
    .await
}
async fn readiness(State(state): State<Arc<AppState>>) -> crate::http_effect::Reply {
    if state.api.is_none() {
        return Ok(Json(readiness::observe(None)).into_response());
    }
    http_effect::execute(state, http_effect::OnTimeout::NoEffect, |api, _| {
        Ok(readiness::observe(Some(api)))
    })
    .await
}

#[cfg(test)]
mod worker_fetch_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod schema_tests;

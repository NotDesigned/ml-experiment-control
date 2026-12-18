//! HTTP endpoints for the reverse-pull Agent protocol (`/api/agent/v1/*`, scoped
//! agent bearer token) and operator agent administration (`/api/agents/*`, behind
//! the global operator auth guard).
use crate::{
    AppState,
    backends::cloud::service::engine::exchange::WorkerContent,
    error::{Error, error},
    http_effect::{self, OnTimeout},
};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use ml_exp_core::cloud::agent::{
    ClaimRequest, CreateAgentTokenRequest, ExecStateReport, HeartbeatRequest, JobStateReport,
    ProvisionerHeartbeatRequest, RegisterRequest,
};
use serde::Deserialize;
use std::{
    io,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

const MAX_AGENT_BODY_BYTES: usize = 512 * 1024;
const MAX_CLAIM_WAIT_SECONDS: u64 = 25;

pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        // Scoped agent data plane (bypasses global operator guard in lib.rs;
        // every handler enforces scoped `ml_exp_agt_...` bearer token).
        .route("/api/agent/v1/register", post(register))
        .route("/api/agent/v1/heartbeat", post(heartbeat))
        .route("/api/agent/v1/claim", post(claim))
        .route("/api/agent/v1/jobs/{job_id}/state", post(job_state))
        .route("/api/agent/v1/exec/{exec_id}/state", post(exec_state))
        .route("/api/agent/v1/worker-binary", get(worker_binary))
        // Operator administration plane (protected by global operator auth guard).
        .route("/api/agents", get(list_agents))
        .route("/api/agents/tokens", post(create_token).get(list_tokens))
        .route("/api/agents/tokens/{token_id}", delete(revoke_token))
        .route("/api/agents/{executor}/drain", post(drain_executor))
        .route("/api/agents/{executor}/upgrade", post(upgrade_executor))
        .route(
            "/api/agents/provisioner/heartbeat",
            post(provisioner_heartbeat),
        )
}

fn bearer_token(headers: &HeaderMap) -> Result<String, Error> {
    let values: Vec<_> = headers.get_all("authorization").iter().collect();
    if values.len() == 1 {
        if let Some(tok) = values[0]
            .to_str()
            .ok()
            .and_then(|s| s.strip_prefix("Bearer "))
        {
            return Ok(tok.to_owned());
        }
    }
    Err(error(
        401,
        "AGENT_AUTH_REQUIRED",
        "Scoped agent bearer authentication required",
    ))
}

fn parse_body<T: serde::de::DeserializeOwned>(bytes: &Bytes) -> Result<T, Error> {
    if bytes.len() > MAX_AGENT_BODY_BYTES {
        return Err(error(
            413,
            "AGENT_REQUEST_TOO_LARGE",
            "agent request body exceeds size limit",
        ));
    }
    serde_json::from_slice(bytes).map_err(|_| {
        error(
            422,
            "INVALID_AGENT_REQUEST",
            "invalid JSON payload for agent endpoint",
        )
    })
}

fn cloud_from_state(
    state: &Arc<AppState>,
) -> Result<Arc<crate::backends::cloud::service::Service>, Error> {
    state
        .api
        .as_ref()
        .ok_or_else(|| error(503, "API_UNAVAILABLE", "service not configured"))?
        .cloud_only()
}

// ---- Agent Data Plane ----

async fn register(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let token = match bearer_token(&headers) {
        Ok(t) => t,
        Err(e) => return http_effect::failure(e),
    };
    let req: RegisterRequest = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return http_effect::failure(e),
    };
    let cloud = match cloud_from_state(&state) {
        Ok(c) => c,
        Err(e) => return http_effect::failure(e),
    };
    match tokio::task::spawn_blocking(move || {
        let auth = cloud.agent_authenticate(&token)?;
        cloud.agent_register(&auth, req)
    })
    .await
    {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(err)) => http_effect::failure(err.into()),
        Err(_) => {
            http_effect::failure(error(500, "AGENT_INTERNAL", "agent register worker failed"))
        }
    }
}

async fn heartbeat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let token = match bearer_token(&headers) {
        Ok(t) => t,
        Err(e) => return http_effect::failure(e),
    };
    let req: HeartbeatRequest = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return http_effect::failure(e),
    };
    let cloud = match cloud_from_state(&state) {
        Ok(c) => c,
        Err(e) => return http_effect::failure(e),
    };
    match tokio::task::spawn_blocking(move || {
        let auth = cloud.agent_authenticate(&token)?;
        cloud.agent_heartbeat(&auth, req)
    })
    .await
    {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(err)) => http_effect::failure(err.into()),
        Err(_) => http_effect::failure(error(
            500,
            "AGENT_INTERNAL",
            "agent heartbeat worker failed",
        )),
    }
}

/// Long-poll claim handler: holds ZERO `effect_slots` while awaiting new jobs
/// via `tokio::sync::Notify`, so many concurrent Colab sessions idle safely.
async fn claim(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    let token = match bearer_token(&headers) {
        Ok(t) => t,
        Err(e) => return http_effect::failure(e),
    };
    let req: ClaimRequest = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return http_effect::failure(e),
    };
    let cloud = match cloud_from_state(&state) {
        Ok(c) => c,
        Err(e) => return http_effect::failure(e),
    };
    let wait_secs = req.wait_seconds.min(MAX_CLAIM_WAIT_SECONDS);

    let auth = match tokio::task::spawn_blocking({
        let cloud = cloud.clone();
        move || cloud.agent_authenticate(&token)
    })
    .await
    {
        Ok(Ok(a)) => a,
        Ok(Err(err)) => return http_effect::failure(err.into()),
        Err(_) => return http_effect::failure(error(500, "AGENT_INTERNAL", "agent auth failed")),
    };

    // Fast path: try immediate claim (exec or job).
    let first = tokio::task::spawn_blocking({
        let cloud = cloud.clone();
        let auth = auth.clone();
        let req = req.clone();
        move || cloud.agent_claim_next(&auth, &req)
    })
    .await;
    match first {
        Ok(Ok(resp)) if resp.job.is_some() || resp.exec.is_some() => {
            return (StatusCode::OK, Json(resp)).into_response();
        }
        Ok(Ok(_)) => {}
        Ok(Err(err)) => return http_effect::failure(err.into()),
        Err(_) => return http_effect::failure(error(500, "AGENT_INTERNAL", "agent claim failed")),
    }

    if wait_secs == 0 {
        return StatusCode::NO_CONTENT.into_response();
    }

    let executor_id = match cloud
        .agent_broker()
        .session_executor(&auth, &req.session_id)
    {
        Ok(id) => id,
        Err(err) => return http_effect::failure(err.into()),
    };

    let deadline = Instant::now() + Duration::from_secs(wait_secs);
    let notify = cloud.agent_broker().notifier(&executor_id);

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return StatusCode::NO_CONTENT.into_response();
        }
        // Register waiter BEFORE checking queue to prevent missed-wakeup races.
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let recheck = tokio::task::spawn_blocking({
            let cloud = cloud.clone();
            let auth = auth.clone();
            let req = req.clone();
            move || cloud.agent_claim_next(&auth, &req)
        })
        .await;
        match recheck {
            Ok(Ok(resp)) if resp.job.is_some() || resp.exec.is_some() => {
                return (StatusCode::OK, Json(resp)).into_response();
            }
            Ok(Ok(_)) => {}
            Ok(Err(err)) => return http_effect::failure(err.into()),
            Err(_) => {
                return http_effect::failure(error(500, "AGENT_INTERNAL", "agent claim failed"));
            }
        }

        if tokio::time::timeout(remaining, notified).await.is_err() {
            return StatusCode::NO_CONTENT.into_response();
        }
    }
}

async fn job_state(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let token = match bearer_token(&headers) {
        Ok(t) => t,
        Err(e) => return http_effect::failure(e),
    };
    let req: JobStateReport = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return http_effect::failure(e),
    };
    let cloud = match cloud_from_state(&state) {
        Ok(c) => c,
        Err(e) => return http_effect::failure(e),
    };
    match tokio::task::spawn_blocking(move || {
        let auth = cloud.agent_authenticate(&token)?;
        cloud.agent_report_state(&auth, &job_id, req)
    })
    .await
    {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(err)) => http_effect::failure(err.into()),
        Err(_) => http_effect::failure(error(500, "AGENT_INTERNAL", "agent job state failed")),
    }
}

async fn exec_state(
    State(state): State<Arc<AppState>>,
    Path(exec_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let token = match bearer_token(&headers) {
        Ok(t) => t,
        Err(e) => return http_effect::failure(e),
    };
    let req: ExecStateReport = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return http_effect::failure(e),
    };
    let cloud = match cloud_from_state(&state) {
        Ok(c) => c,
        Err(e) => return http_effect::failure(e),
    };
    match tokio::task::spawn_blocking(move || {
        let auth = cloud.agent_authenticate(&token)?;
        cloud.agent_report_exec_state(&auth, &exec_id, req)
    })
    .await
    {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err(err)) => http_effect::failure(err.into()),
        Err(_) => http_effect::failure(error(500, "AGENT_INTERNAL", "agent exec state failed")),
    }
}

struct ChunkStream(mpsc::Receiver<io::Result<Bytes>>);
impl futures_core::Stream for ChunkStream {
    type Item = io::Result<Bytes>;
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().0.poll_recv(cx)
    }
}

fn send_chunk(
    tx: &mpsc::Sender<io::Result<Bytes>>,
    mut item: io::Result<Bytes>,
    deadline: Instant,
) -> io::Result<()> {
    loop {
        match tx.try_send(item) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(io::Error::other(
                    "agent disconnected during binary download",
                ));
            }
            Err(mpsc::error::TrySendError::Full(back)) => {
                if Instant::now() >= deadline {
                    return Err(io::Error::other("agent binary download stalled"));
                }
                item = back;
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

async fn worker_binary(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let token = match bearer_token(&headers) {
        Ok(t) => t,
        Err(e) => return http_effect::failure(e),
    };
    let if_none_match = headers
        .get("if-none-match")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let cloud = match cloud_from_state(&state) {
        Ok(c) => c,
        Err(e) => return http_effect::failure(e),
    };
    let Ok(permit) = state.download_slots.clone().try_acquire_owned() else {
        return http_effect::failure(error(
            503,
            "WORKER_TRANSFER_BUSY",
            "too many concurrent worker binary downloads; retry shortly",
        ));
    };
    let fetched: Result<(String, WorkerContent), Error> =
        match tokio::task::spawn_blocking(move || {
            let _auth = cloud.agent_authenticate(&token)?;
            cloud.agent_worker_binary()
        })
        .await
        {
            Ok(Ok(pair)) => Ok(pair),
            Ok(Err(err)) => Err(err.into()),
            Err(_) => Err(error(500, "AGENT_INTERNAL", "worker binary lookup failed")),
        };
    let (worker_sha256, content) = match fetched {
        Ok(pair) => pair,
        Err(e) => return http_effect::failure(e),
    };
    let etag = format!("\"{worker_sha256}\"");
    if if_none_match.as_deref() == Some(etag.as_str()) {
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header("etag", etag)
            .header("x-ml-exp-worker-sha256", worker_sha256)
            .body(Body::empty())
            .expect("304 response");
    }
    let bytes_len = content.bytes;
    let (tx, rx) = mpsc::channel(8);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let deadline = Instant::now() + Duration::from_secs(180);
        if let Err(err) =
            content.each_chunk(|chunk| send_chunk(&tx, Ok(Bytes::from(chunk)), deadline))
        {
            let _ = send_chunk(&tx, Err(err), deadline);
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/octet-stream")
        .header("content-length", bytes_len.to_string())
        .header("etag", etag)
        .header("x-ml-exp-worker-sha256", worker_sha256)
        .body(Body::from_stream(ChunkStream(rx)))
        .expect("worker binary response")
}

// ---- Operator Admin Plane (behind global operator auth guard) ----

async fn list_agents(State(state): State<Arc<AppState>>) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, |api, _| {
        let cloud = api.cloud_only()?;
        let mut value = cloud.agent_list();
        if let Some(rows) = value["agents"].as_array_mut() {
            crate::capacity_http::apply_listing_preferences(rows);
        }
        Ok(value)
    })
    .await
}

async fn create_token(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: CreateAgentTokenRequest = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return http_effect::failure(e),
    };
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let cloud = api.cloud_only()?;
        cloud.agent_create_token(req).map_err(Into::into)
    })
    .await
}

async fn list_tokens(State(state): State<Arc<AppState>>) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, |api, _| {
        let cloud = api.cloud_only()?;
        cloud.agent_list_tokens().map_err(Into::into)
    })
    .await
}

async fn revoke_token(
    State(state): State<Arc<AppState>>,
    Path(token_id): Path<String>,
) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let cloud = api.cloud_only()?;
        cloud.agent_revoke_token(&token_id).map_err(Into::into)
    })
    .await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DrainBody {
    draining: bool,
}

async fn drain_executor(
    State(state): State<Arc<AppState>>,
    Path(executor): Path<String>,
    body: Bytes,
) -> Response {
    let req: DrainBody = if body.is_empty() {
        DrainBody { draining: true }
    } else {
        match parse_body(&body) {
            Ok(r) => r,
            Err(e) => return http_effect::failure(e),
        }
    };
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let cloud = api.cloud_only()?;
        cloud
            .agent_set_draining(&executor, req.draining)
            .map_err(Into::into)
    })
    .await
}

async fn upgrade_executor(
    State(state): State<Arc<AppState>>,
    Path(executor): Path<String>,
) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let cloud = api.cloud_only()?;
        cloud.agent_request_upgrade(&executor).map_err(Into::into)
    })
    .await
}

async fn provisioner_heartbeat(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: ProvisionerHeartbeatRequest = match parse_body(&body) {
        Ok(r) => r,
        Err(e) => return http_effect::failure(e),
    };
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let cloud = api.cloud_only()?;
        let resp = cloud.agent_provisioner_heartbeat(req)?;
        serde_json::to_value(resp)
            .map_err(|_| error(500, "AGENT_INTERNAL", "failed to serialize response"))
    })
    .await
}

/// Helper used by `lib.rs::guard` to allow ONLY the exact agent data-plane routes
/// through to scoped handler authentication.
pub(crate) fn is_agent_data_plane_route(method: &axum::http::Method, path: &str) -> bool {
    if *method == axum::http::Method::POST {
        if matches!(
            path,
            "/api/agent/v1/register" | "/api/agent/v1/heartbeat" | "/api/agent/v1/claim"
        ) {
            return true;
        }
        let parts: Vec<_> = path.split('/').collect();
        return parts.len() == 7
            && parts[1] == "api"
            && parts[2] == "agent"
            && parts[3] == "v1"
            && matches!(parts[4], "jobs" | "exec")
            && !parts[5].is_empty()
            && parts[6] == "state";
    }
    if *method == axum::http::Method::GET && path == "/api/agent/v1/worker-binary" {
        return true;
    }
    false
}

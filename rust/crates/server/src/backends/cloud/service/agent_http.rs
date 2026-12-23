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

mod administration;
pub(crate) use administration::is_agent_data_plane_route;
use administration::{
    create_token, drain_executor, list_agents, list_tokens, provisioner_heartbeat, revoke_token,
    upgrade_executor, worker_binary,
};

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

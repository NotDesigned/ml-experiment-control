//! Agent tokens, draining, upgrades and provisioners.
use super::*;

pub(super) async fn worker_binary(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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
            let _auth = cloud.agent_broker().authenticate_token(&token)?;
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

pub(super) async fn list_agents(State(state): State<Arc<AppState>>) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, |api, _| {
        let cloud = api.cloud_only()?;
        let mut value = cloud.agent_broker().list_agents_view();
        if let Some(rows) = value["agents"].as_array_mut() {
            crate::capacity_http::apply_listing_preferences(rows);
        }
        Ok(value)
    })
    .await
}

pub(super) async fn create_token(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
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

pub(super) async fn list_tokens(State(state): State<Arc<AppState>>) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, |api, _| {
        let cloud = api.cloud_only()?;
        cloud.agent_broker().list_tokens().map_err(Into::into)
    })
    .await
}

pub(super) async fn revoke_token(
    State(state): State<Arc<AppState>>,
    Path(token_id): Path<String>,
) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let cloud = api.cloud_only()?;
        cloud
            .agent_broker()
            .revoke_token(&token_id)
            .map_err(Into::into)
    })
    .await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DrainBody {
    pub(super) draining: bool,
}

pub(super) async fn drain_executor(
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
            .agent_broker()
            .set_executor_draining(&executor, req.draining)
            .map_err(Into::into)
    })
    .await
}

pub(super) async fn upgrade_executor(
    State(state): State<Arc<AppState>>,
    Path(executor): Path<String>,
) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let cloud = api.cloud_only()?;
        cloud.agent_request_upgrade(&executor).map_err(Into::into)
    })
    .await
}

pub(super) async fn provisioner_heartbeat(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Response {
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

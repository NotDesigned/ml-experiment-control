//! Worker routes for artifacts, checkpoints and packets.
use super::*;
use std::io::Read;

/// What a worker sends for its own Attempt: valid names, one token and one mapping.
fn packet<T: serde::de::DeserializeOwned>(
    (project, run, attempt): &Attempt,
    query: Option<&str>,
    headers: &HeaderMap,
    body: &[u8],
    invalid: Error,
) -> Result<(String, T), Error> {
    if api::no_parameters(query).is_err()
        || ml_exp_core::identity::validate_id(project).is_err()
        || ml_exp_core::identity::validate_id(run).is_err()
        || ml_exp_core::identity::validate_attempt(attempt).is_err()
    {
        return Err(invalid);
    }
    let token = worker_token(headers)?;
    Ok((token, ml_exp_core::json::object(body).ok_or(invalid)?))
}

pub(super) async fn artifact(
    State(state): State<Arc<AppState>>,
    Path(of): Path<Attempt>,
    RawQuery(raw): RawQuery,
    headers: HeaderMap,
    _: Admitted,
    body: Bytes,
) -> http_effect::Reply {
    let invalid = Error {
        status: 422,
        code: "INVALID_ARTIFACT_EXCHANGE",
        detail: "invalid cloud artifact request",
    };
    let (token, request): (_, ml_exp_core::cloud::exchange::ArtifactRequest) =
        packet(&of, raw.as_deref(), &headers, &body, invalid)?;
    let (project, run, attempt) = of;
    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        Duration::from_secs(3600),
        move |api, now| {
            let cloud = api.cloud_only()?;
            let now = http_effect::rfc3339(now, invalid)?;
            cloud
                .receive_artifacts(&project, &run, &attempt, &token, request, &now)
                .map_err(Into::into)
        },
    )
    .await
}

/// Object-store copies of this Attempt's registered checkpoints, and the restore of
/// the one it resumes from. Verification reads a whole copy, which takes a while.
pub(super) async fn checkpoint_archive(
    State(state): State<Arc<AppState>>,
    Path(of): Path<Attempt>,
    RawQuery(raw): RawQuery,
    headers: HeaderMap,
    _: Admitted,
    body: Bytes,
) -> http_effect::Reply {
    let invalid = Error {
        status: 422,
        code: "INVALID_CHECKPOINT_ARCHIVE_EXCHANGE",
        detail: "invalid checkpoint archive request",
    };
    let (token, request): (_, ml_exp_core::checkpoints::archive::Request) =
        packet(&of, raw.as_deref(), &headers, &body, invalid)?;
    let (project, run, attempt) = of;
    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        Duration::from_secs(4 * 3600),
        move |api, now| {
            let cloud = api.cloud_only()?;
            let now = http_effect::rfc3339(now, invalid)?;
            cloud
                .receive_checkpoint_archive(&project, &run, &attempt, &token, request, &now)
                .map_err(Into::into)
        },
    )
    .await
}

pub(super) async fn receive(
    State(state): State<Arc<AppState>>,
    Path(of): Path<Attempt>,
    RawQuery(raw): RawQuery,
    headers: HeaderMap,
    _: Admitted,
    body: Bytes,
) -> http_effect::Reply {
    let invalid = Error {
        status: 422,
        code: "INVALID_WORKER_EXCHANGE",
        detail: "invalid bounded worker packet",
    };
    let body = unpacked(&headers, body).ok_or(invalid)?;
    let (token, packet): (_, Packet) = packet(&of, raw.as_deref(), &headers, &body, invalid)?;
    let (project, run, attempt) = of;
    let mut response = http_effect::execute(state, OnTimeout::Effect, move |api, now| {
        let cloud = api.cloud_only()?;
        let now = http_effect::rfc3339(now, invalid)?;
        let ack = cloud.receive(&project, &run, &attempt, &token, &packet, &now)?;
        serde_json::to_value(ack).map_err(|_| invalid)
    })
    .await?;
    response
        .headers_mut()
        .insert(header::ACCEPT_ENCODING, HeaderValue::from_static("gzip"));
    Ok(response)
}

/// The packet as its worker wrote it. A worker sends gzip only after an answer said that this
/// server takes it. The size limit holds for the text too.
fn unpacked(headers: &HeaderMap, body: Bytes) -> Option<Bytes> {
    let Some(coding) = headers.get(header::CONTENT_ENCODING) else {
        return Some(body);
    };
    if coding != "gzip" {
        return None;
    }
    let mut text = Vec::new();
    flate2::read::GzDecoder::new(&body[..])
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut text)
        .ok()?;
    (text.len() <= MAX_BYTES).then(|| text.into())
}

/// A worker that could not start says why. The report is evidence only.
pub(super) async fn startup_failure(
    State(state): State<Arc<AppState>>,
    Path(of): Path<Attempt>,
    RawQuery(raw): RawQuery,
    headers: HeaderMap,
    _: Admitted,
    body: Bytes,
) -> http_effect::Reply {
    let invalid = Error {
        status: 422,
        code: "INVALID_STARTUP_FAILURE",
        detail: "invalid bounded startup failure report",
    };
    let (token, report): (_, startup::Report) =
        packet(&of, raw.as_deref(), &headers, &body, invalid)?;
    let (project, run, attempt) = of;
    http_effect::execute(state, OnTimeout::Effect, move |api, now| {
        let cloud = api.cloud_only()?;
        let now = http_effect::rfc3339(now, invalid)?;
        cloud
            .receive_startup_failure(&project, &run, &attempt, &token, &report, &now)
            .map_err(Into::into)
    })
    .await
}

pub(super) async fn dataset(
    State(state): State<Arc<AppState>>,
    Path((project, run, attempt, asset, part)): Path<(String, String, String, String, u64)>,
    RawQuery(raw): RawQuery,
    headers: HeaderMap,
    _: Admitted,
    body: Bytes,
) -> http_effect::Reply {
    let invalid = || Error {
        status: 422,
        code: "INVALID_DATA_TICKET",
        detail: "invalid exact input data ticket request",
    };
    if api::no_parameters(raw.as_deref()).is_err()
        || body.as_ref() != b"{}"
        || !ml_exp_core::datasets::asset_id(&asset)
    {
        return Err(invalid());
    }
    let token = worker_token(&headers)?;
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        api.cloud_only()?
            .dataset_ticket(&project, &run, &attempt, &token, &asset, part)
            .map_err(Into::into)
    })
    .await
}

pub(super) async fn exec_output(
    State(state): State<Arc<AppState>>,
    Path((project, run, attempt)): Path<(String, String, String)>,
    RawQuery(raw): RawQuery,
    headers: HeaderMap,
    _: Admitted,
    body: Bytes,
) -> http_effect::Reply {
    let invalid = || Error {
        status: 422,
        code: "INVALID_EXEC_OUTPUT",
        detail: "invalid ephemeral exec output payload",
    };
    if api::no_parameters(raw.as_deref()).is_err() {
        return Err(invalid());
    }
    let token = worker_token(&headers)?;
    let payload: serde_json::Value = serde_json::from_slice(&body).map_err(|_| invalid())?;
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        api.cloud_only()?
            .receive_exec_output(&project, &run, &attempt, &token, &payload)
            .map_err(Into::into)
    })
    .await
}

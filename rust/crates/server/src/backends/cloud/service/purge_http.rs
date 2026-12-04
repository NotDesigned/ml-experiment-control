//! `POST /api/runs/P/R/attempts/A/purge-state`: remove one ended Attempt's `state/`
//! on backend storage now, under the same conditions as the automatic purge. The
//! identity and confirmation are checked here, before any state is read.
use super::PurgeMode;
use crate::{
    AppState, api,
    error::Error,
    http_effect::{self, OnTimeout},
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
use serde::Deserialize;
use std::sync::Arc;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    confirmation: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KeepStateRequest {
    keep_state: bool,
}

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route(
            "/api/runs/{project}/{run}/attempts/{attempt}/purge-state",
            post(purge),
        )
        .route(
            "/api/runs/{project}/{run}/attempts/{attempt}/keep-state",
            post(keep_state),
        )
        .route("/api/runs/{project}/{run}/continue-run", post(continue_run))
        .route("/api/storage", get(storage_inventory))
        .layer(DefaultBodyLimit::max(16384))
}

fn invalid() -> Error {
    Error {
        status: 422,
        code: "INVALID_STATE_PURGE_REQUEST",
        detail: "send the exact Attempt and its confirmation: PURGE P/R/A, PURGE UNFINISHED P/R/A, or PURGE DISCARD P/R/A to force-discard unsynced state/ of an ended Attempt",
    }
}

/// The confirmation a client repeats to purge this exact Attempt's `state/`.
pub(crate) fn confirmation(project: &str, run: &str, attempt: &str) -> String {
    format!("PURGE {project}/{run}/{attempt}")
}
/// The same, accepting that the worker never reported its end (after sync).
pub(crate) fn unfinished_confirmation(project: &str, run: &str, attempt: &str) -> String {
    format!("PURGE UNFINISHED {project}/{run}/{attempt}")
}
/// Force-discard `state/` of an ended Attempt without waiting for sync or archive.
pub(crate) fn discard_confirmation(project: &str, run: &str, attempt: &str) -> String {
    format!("PURGE DISCARD {project}/{run}/{attempt}")
}

/// Which purge confirmation mode the request authorizes.
fn validate(project: &str, run: &str, attempt: &str, body: &[u8]) -> Result<PurgeMode, Error> {
    if ml_exp_core::identity::validate_id(project).is_err()
        || ml_exp_core::identity::validate_id(run).is_err()
        || ml_exp_core::identity::validate_attempt(attempt).is_err()
    {
        return Err(invalid());
    }
    let request: Request = ml_exp_core::json::mapping(body)
        .ok()
        .and_then(|mapping| serde_json::from_value(serde_json::Value::Object(mapping)).ok())
        .ok_or_else(invalid)?;
    if request.confirmation == confirmation(project, run, attempt) {
        Ok(PurgeMode::Standard)
    } else if request.confirmation == unfinished_confirmation(project, run, attempt) {
        Ok(PurgeMode::Unfinished)
    } else if request.confirmation == discard_confirmation(project, run, attempt) {
        Ok(PurgeMode::Discard)
    } else {
        Err(invalid())
    }
}

fn clock(now: f64) -> Result<String, Error> {
    time::OffsetDateTime::from_unix_timestamp(now as i64)
        .map_err(|_| invalid())?
        .format(&time::format_description::well_known::Rfc3339)
        .map_err(|_| invalid())
}

async fn purge(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let Ok(Path((project, run, attempt))) = path else {
        return http_effect::failure(invalid());
    };
    if api::no_parameters(raw.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    let Ok(body) = body else {
        return http_effect::failure(invalid());
    };
    let mode = match validate(&project, &run, &attempt, &body) {
        Ok(value) => value,
        Err(error) => return http_effect::failure(error),
    };
    // Repeating it is safe: the plan decides the job, so a second request observes it.
    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        std::time::Duration::from_secs(180),
        move |api, now| {
            api.cloud_only()?
                .purge_state_mode(&project, &run, &attempt, mode, &clock(now)?)
                .map_err(Into::into)
        },
    )
    .await
}

async fn keep_state(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let Ok(Path((project, run, attempt))) = path else {
        return http_effect::failure(invalid());
    };
    if api::no_parameters(raw.as_deref()).is_err() {
        return http_effect::failure(invalid());
    }
    if ml_exp_core::identity::validate_id(&project).is_err()
        || ml_exp_core::identity::validate_id(&run).is_err()
        || ml_exp_core::identity::validate_attempt(&attempt).is_err()
    {
        return http_effect::failure(invalid());
    }
    let Ok(body) = body else {
        return http_effect::failure(invalid());
    };
    let Some(req) = ml_exp_core::json::mapping(&body).ok().and_then(|m| {
        serde_json::from_value::<KeepStateRequest>(serde_json::Value::Object(m)).ok()
    }) else {
        return http_effect::failure(invalid());
    };
    http_effect::execute(state, OnTimeout::Effect, move |api, now| {
        api.cloud_only()?
            .set_keep_state(&project, &run, &attempt, req.keep_state, &clock(now)?)
            .map_err(Into::into)
    })
    .await
}

async fn continue_run(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let Ok(Path((project, run))) = path else {
        return http_effect::failure(invalid());
    };
    if api::no_parameters(raw.as_deref()).is_err()
        || ml_exp_core::identity::validate_id(&project).is_err()
        || ml_exp_core::identity::validate_id(&run).is_err()
    {
        return http_effect::failure(invalid());
    }
    let Ok(body) = body else {
        return http_effect::failure(invalid());
    };
    let Some(req) = ml_exp_core::json::mapping(&body).ok().and_then(|m| {
        serde_json::from_value::<super::engine::authorship::ContinueRequest>(
            serde_json::Value::Object(m),
        )
        .ok()
    }) else {
        return http_effect::failure(invalid());
    };
    http_effect::execute_timeout(
        state,
        OnTimeout::Effect,
        std::time::Duration::from_secs(60),
        move |api, now| {
            api.cloud_only()?
                .continue_run(&project, &run, req, &clock(now)?)
                .map_err(Into::into)
        },
    )
    .await
}

async fn storage_inventory(
    State(state): State<Arc<AppState>>,
    RawQuery(raw): RawQuery,
) -> Response {
    let params = match api::parameters(raw.as_deref()) {
        Ok(p) => p,
        Err(error) => return http_effect::failure(error),
    };
    let mut project: Option<String> = None;
    let mut live_only = false;
    for (key, value) in params {
        match key.as_str() {
            "project" if !value.is_empty() => {
                if ml_exp_core::identity::validate_id(&value).is_err() {
                    return http_effect::failure(Error {
                        status: 422,
                        code: "INVALID_QUERY",
                        detail: "invalid project identifier",
                    });
                }
                project = Some(value);
            }
            "live" => match value.as_str() {
                "1" | "true" | "yes" => live_only = true,
                "0" | "false" | "no" => live_only = false,
                _ => {
                    return http_effect::failure(Error {
                        status: 422,
                        code: "INVALID_QUERY",
                        detail: "`live` must be true or false",
                    });
                }
            },
            _ => {
                return http_effect::failure(Error {
                    status: 422,
                    code: "INVALID_QUERY",
                    detail: "unknown query parameter for /api/storage (supported: project, live)",
                });
            }
        }
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        api.cloud_only()?
            .storage_inventory(project.as_deref(), live_only)
            .map_err(Into::into)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_names_its_attempt_and_whether_its_worker_finished() {
        let body =
            |text: &str| serde_json::to_vec(&serde_json::json!({"confirmation":text})).unwrap();
        assert_eq!(
            validate(
                "demo",
                "train",
                "attempt-001",
                &body("PURGE demo/train/attempt-001")
            )
            .unwrap(),
            PurgeMode::Standard
        );
        assert_eq!(
            validate(
                "demo",
                "train",
                "attempt-001",
                &body("PURGE UNFINISHED demo/train/attempt-001")
            )
            .unwrap(),
            PurgeMode::Unfinished
        );
        assert_eq!(
            validate(
                "demo",
                "train",
                "attempt-001",
                &body("PURGE DISCARD demo/train/attempt-001")
            )
            .unwrap(),
            PurgeMode::Discard
        );
        assert!(
            validate(
                "demo",
                "train",
                "attempt-002",
                &body("PURGE demo/train/attempt-001")
            )
            .is_err()
        );
        assert!(validate("demo", "train", "attempt-001", b"{\"confirmation\":1}").is_err());
        assert!(
            validate(
                "../x",
                "train",
                "attempt-001",
                &body("PURGE ../x/train/attempt-001")
            )
            .is_err()
        );
    }
}

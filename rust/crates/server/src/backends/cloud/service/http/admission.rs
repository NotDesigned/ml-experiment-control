//! Who may send a body to a route that authenticates a job and not a user.
use super::*;
use axum::{extract::FromRequestParts, http::request::Parts};
use std::collections::HashMap;

/// The sender holds the token of the address it posts to. This server keeps a whole body in
/// memory, and axum reads it after every other argument of a handler. So a handler that
/// takes this argument keeps nothing for a stranger.
pub(crate) struct Admitted;

impl FromRequestParts<Arc<AppState>> for Admitted {
    type Rejection = Error;

    async fn from_request_parts(parts: &mut Parts, state: &Arc<AppState>) -> Result<Self, Error> {
        let uri = parts.uri.path().to_owned();
        let dataset = uri.starts_with("/api/dataset-exchange/");
        let denied = Error {
            status: 401,
            code: if dataset {
                "DATASET_AUTH_REQUIRED"
            } else {
                "WORKER_AUTH_REQUIRED"
            },
            detail: "the token of this exact job or dataset is required",
        };
        let token = http_effect::bearer(&parts.headers)
            .map(str::to_owned)
            .ok_or(denied)?;
        let Path(names) = Path::<HashMap<String, String>>::from_request_parts(parts, state)
            .await
            .map_err(|_| denied)?;
        let api = state.api.clone().ok_or(Error {
            status: 501,
            code: "LOCAL_SERVICES_NOT_CONFIGURED",
            detail: "local experiment services are not configured",
        })?;
        let cloud = api.cloud_only()?;
        // The token can only be derived from a saved record, so the check takes a slot as
        // any other local operation does.
        let slot = state
            .effect_slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error {
                status: 429,
                code: "LOCAL_OPERATION_BUSY",
                detail: "local operation concurrency limit reached",
            })?;
        let task = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            let name = |key: &str| names.get(key).map(String::as_str).unwrap_or_default();
            if dataset {
                let scope = (name("project"), name("executor"), name("asset"));
                cloud.holds_dataset_token(scope, name("operation"), &token)
            } else {
                let attempt = (name("project"), name("run"), name("attempt"));
                cloud.holds_worker_token(attempt, uri.ends_with("/exec-output"), &token)
            }
        });
        match tokio::time::timeout(Duration::from_secs(30), task).await {
            Ok(Ok(Ok(true))) => Ok(Self),
            Ok(Ok(Ok(false))) => Err(denied),
            Ok(Ok(Err(error))) => Err(error.into()),
            _ => Err(Error {
                status: 503,
                code: "TOKEN_CHECK_UNAVAILABLE",
                detail: "the token could not be checked yet; try again",
            }),
        }
    }
}

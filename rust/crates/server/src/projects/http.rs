//! Narrow lifecycle HTTP operations. Client paths are compared with approved
//! configuration by Service; requests cannot import arbitrary files or code.
use super::{Operation, Service, transition_context};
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
use serde_json::Value;
use std::sync::Arc;

const MAX_BODY: usize = 64 * 1024;

pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/project-lifecycle", get(list))
        .route("/api/project-lifecycle/register", post(register))
        .route(
            "/api/project-lifecycle/unregister-all",
            post(unregister_all),
        )
        .route("/api/project-lifecycle/{project}/{action}", post(action))
        .layer(DefaultBodyLimit::max(MAX_BODY))
}
fn invalid() -> Error {
    Error {
        status: 422,
        code: "INVALID_PROJECT_LIFECYCLE_REQUEST",
        detail: "invalid project lifecycle request",
    }
}
fn service(api: &api::Api) -> Result<Arc<Service>, Error> {
    api.lifecycle().ok_or(Error {
        status: 501,
        code: "PROJECT_LIFECYCLE_NOT_CONFIGURED",
        detail: "project lifecycle is not enabled",
    })
}
fn request<T: serde::de::DeserializeOwned>(
    body: Result<Bytes, BytesRejection>,
) -> Result<T, Error> {
    let bytes = body.map_err(|error| Error {
        status: if error.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
            413
        } else {
            422
        },
        code: "INVALID_PROJECT_LIFECYCLE_BODY",
        detail: "project lifecycle body is unavailable or exceeds its limit",
    })?;
    if bytes.len() > MAX_BODY {
        return Err(Error {
            status: 413,
            code: "PROJECT_LIFECYCLE_BODY_LIMIT",
            detail: "project lifecycle body exceeds 64 KiB",
        });
    }
    let value = ml_exp_core::json::mapping(&bytes).map_err(|_| invalid())?;
    serde_json::from_value(Value::Object(value)).map_err(|_| invalid())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LifecycleRequest {
    #[serde(default)]
    reason: String,
    expected_revision: Option<u64>,
}
impl LifecycleRequest {
    fn validate(&self) -> Result<(), Error> {
        if self.reason.chars().count() > 4000 {
            return Err(invalid());
        }
        Ok(())
    }
}
#[derive(Default, Deserialize)]
enum SourceKind {
    #[default]
    #[serde(rename = "daemon_path")]
    DaemonPath,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    #[serde(default)]
    kind: SourceKind,
    manifest_path: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegisterRequest {
    project_file: Option<String>,
    source: Option<Source>,
    expected_revision: Option<u64>,
}
impl RegisterRequest {
    fn path(self) -> Result<(String, Option<u64>), Error> {
        let path = match (self.project_file, self.source) {
            (Some(path), None) => path,
            (
                None,
                Some(Source {
                    kind: SourceKind::DaemonPath,
                    manifest_path,
                }),
            ) => manifest_path,
            _ => return Err(invalid()),
        };
        if path.is_empty() || path.chars().count() > 4096 || path.contains('\0') {
            return Err(invalid());
        }
        Ok((path, self.expected_revision))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateRequest {
    project: String,
    title: Option<String>,
}

pub(crate) async fn create_project(
    State(state): State<Arc<AppState>>,
    RawQuery(query): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let parsed = (|| {
        api::no_parameters(query.as_deref())?;
        request::<CreateRequest>(body)
    })();
    let request = match parsed {
        Ok(value) => value,
        Err(error) => return http_effect::failure(error),
    };
    http_effect::execute(state, OnTimeout::Project, move |api, _| {
        let service = service(api)?;
        let (now, id) = transition_context().map_err(Error::from)?;
        service.create_project(&request.project, request.title.as_deref(), &now, &id)
    })
    .await
}

async fn list(State(state): State<Arc<AppState>>, RawQuery(query): RawQuery) -> Response {
    if let Err(error) = api::no_parameters(query.as_deref()) {
        return http_effect::failure(error);
    }
    http_effect::execute(state, OnTimeout::NoEffect, |api, _| {
        api.project_lifecycle_read()
    })
    .await
}
async fn register(
    State(state): State<Arc<AppState>>,
    RawQuery(query): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let parsed = (|| {
        api::no_parameters(query.as_deref())?;
        request::<RegisterRequest>(body)?.path()
    })();
    let (path, revision) = match parsed {
        Ok(value) => value,
        Err(error) => return http_effect::failure(error),
    };
    http_effect::execute(state, OnTimeout::Project, move |api, _| {
        let service = service(api)?;
        let (now, id) = transition_context().map_err(Error::from)?;
        service
            .register(&path, &now, &id, revision)
            .map_err(Into::into)
    })
    .await
}
async fn unregister_all(
    State(state): State<Arc<AppState>>,
    RawQuery(query): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let parsed = (|| {
        api::no_parameters(query.as_deref())?;
        let request = request::<LifecycleRequest>(body)?;
        request.validate()?;
        Ok::<_, Error>(request)
    })();
    let request = match parsed {
        Ok(value) => value,
        Err(error) => return http_effect::failure(error),
    };
    http_effect::execute(state, OnTimeout::Project, move |api, _| {
        let service = service(api)?;
        let (now, id) = transition_context().map_err(Error::from)?;
        service
            .execute(
                Operation::UnregisterAll {
                    reason: request.reason,
                },
                &now,
                &id,
                request.expected_revision,
            )
            .map_err(Into::into)
    })
    .await
}
async fn action(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(query): RawQuery,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let parsed = (|| {
        let Path((project, action)) = path.map_err(|_| invalid())?;
        ml_exp_core::identity::validate_id(&project).map_err(|_| invalid())?;
        if !matches!(
            action.as_str(),
            "pause" | "resume" | "archive" | "restore" | "unregister"
        ) {
            return Err(invalid());
        }
        api::no_parameters(query.as_deref())?;
        let request = request::<LifecycleRequest>(body)?;
        request.validate()?;
        let operation = if action == "unregister" {
            Operation::Unregister {
                project,
                reason: request.reason,
            }
        } else {
            Operation::Action {
                project,
                action,
                reason: request.reason,
            }
        };
        Ok((operation, request.expected_revision))
    })();
    let (operation, revision) = match parsed {
        Ok(value) => value,
        Err(error) => return http_effect::failure(error),
    };
    http_effect::execute(state, OnTimeout::Project, move |api, _| {
        let service = service(api)?;
        let (now, id) = transition_context().map_err(Error::from)?;
        service
            .execute(operation, &now, &id, revision)
            .map_err(Into::into)
    })
    .await
}

#[cfg(test)]
mod tests;

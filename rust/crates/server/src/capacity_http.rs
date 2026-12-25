use crate::{
    AppState, api,
    error::Error,
    http_effect::{self, OnTimeout},
};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, RawQuery, State},
    routing::{get, post},
};
use std::sync::Arc;
pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/executors", get(list))
        .route("/api/backends/{executor}/capacity", get(show))
        .route("/api/backends/{executor}/capacity/refresh", post(refresh))
        .layer(DefaultBodyLimit::max(16))
}
/// Keep the complete catalogue available to submit, history and autoscaling.
pub(crate) fn apply_listing_preferences(rows: &mut [serde_json::Value]) {
    if let Ok(ids) = std::env::var("ML_EXPD_HIDDEN_EXECUTORS") {
        mark_hidden(rows, &ids);
    }
}

fn mark_hidden(rows: &mut [serde_json::Value], ids: &str) {
    for row in rows {
        if let Some(id) = row["executor_id"].as_str() {
            if ids.split(',').any(|entry| entry.trim() == id) {
                row["hidden_by_default"] = true.into();
            }
        }
    }
}

async fn list(State(state): State<Arc<AppState>>, RawQuery(query): RawQuery) -> http_effect::Reply {
    if api::no_parameters(query.as_deref()).is_err() {
        return Err(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        let mut rows = api.submissions().map(|s| s.catalogue()).unwrap_or_default();
        if let Some(cloud) = api.cloud() {
            cloud.refresh_public_directories();
            rows.extend(cloud.catalogue()?);
        }
        let mut names = std::collections::BTreeSet::new();
        if rows
            .iter()
            .any(|r| !names.insert(r["executor_id"].clone().to_string()))
        {
            return Err(invalid());
        }
        apply_listing_preferences(&mut rows);
        Ok(serde_json::json!({"executors":rows}))
    })
    .await
}
fn invalid() -> Error {
    Error {
        status: 422,
        code: "INVALID_CAPACITY_REQUEST",
        detail: "choose a configured backend and an empty refresh request",
    }
}
async fn show(
    State(state): State<Arc<AppState>>,
    Path(executor): Path<String>,
    RawQuery(query): RawQuery,
) -> http_effect::Reply {
    observe(state, executor, query, false).await
}
async fn refresh(
    State(state): State<Arc<AppState>>,
    Path(executor): Path<String>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> http_effect::Reply {
    if body.as_ref() != b"{}" {
        return Err(invalid());
    }
    observe(state, executor, query, true).await
}
async fn observe(
    state: Arc<AppState>,
    executor: String,
    query: Option<String>,
    refresh: bool,
) -> http_effect::Reply {
    if ml_exp_core::identity::validate_id(&executor).is_err()
        || api::no_parameters(query.as_deref()).is_err()
    {
        return Err(invalid());
    }
    http_effect::execute_timeout(
        state,
        OnTimeout::NoEffect,
        std::time::Duration::from_secs(120),
        move |api, _| {
            let (now, _) = crate::projects::transition_context()?;
            if let Some(cloud) = api.cloud() {
                if cloud.accepts(&executor) {
                    return cloud.capacity(&executor, refresh, &now).map_err(Into::into);
                }
            }
            if let Some(slurm) = api.submissions() {
                if slurm.accepts(&executor) {
                    return slurm.capacity(&executor, refresh, &now).map_err(Into::into);
                }
            }
            Err(Error {
                status: 404,
                code: "BACKEND_NOT_FOUND",
                detail: "backend is not configured",
            })
        },
    )
    .await
}

#[test]
fn operator_preferences_use_exact_ids_and_keep_all_rows() {
    use serde_json::json;
    let mut rows = [
        json!({"executor_id":"gpu"}),
        json!({"executor_id":"gpu-b","online":true}),
        json!({"executor_id":"idle","hidden_by_default":true}),
    ];
    mark_hidden(&mut rows, "other, gpu-b ");
    assert!(rows[0].get("hidden_by_default").is_none());
    assert_eq!(rows[1]["hidden_by_default"], true);
    assert_eq!(rows[1]["online"], true);
    assert_eq!(rows[2]["hidden_by_default"], true);
}

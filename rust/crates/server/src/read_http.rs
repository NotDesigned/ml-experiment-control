//! Authenticated observation routes. Every handler runs with `OnTimeout::NoEffect`.
use crate::{
    AppState,
    api::{self, Query, View},
    error::Error,
    http_effect::{OnTimeout, execute},
};
use axum::{
    Router,
    extract::{Path, RawQuery, State, rejection::PathRejection},
    routing::get,
};
use std::sync::Arc;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route(
            "/api/projects",
            get(projects).post(crate::projects::http::create_project),
        )
        .route("/api/runs/{project}", get(project_runs))
        .route("/api/active-runs", get(active_runs))
        .route("/api/runs/{project}/{run}", get(run))
        .route("/api/runs/{project}/{run}/attempts", get(attempts))
        .route("/api/submissions/{identity}", get(submission))
        .route(
            "/api/submissions/{identity}/progress",
            get(submission_progress),
        )
        .route(
            "/api/experiments/{project}/{run}/submissions",
            get(experiment_submissions),
        )
        .route(
            "/api/runs/{project}/{run}/attempts/{attempt}/collection",
            get(collection),
        )
        .route("/api/attempts/{project}/{identity}/{view}", get(attempt))
}
fn bad_path() -> Error {
    Error {
        status: 422,
        code: "INVALID_EXPERIMENT_IDENTITY",
        detail: "invalid experiment identity",
    }
}
async fn projects(
    State(state): State<Arc<AppState>>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    api::no_parameters(raw.as_deref())?;
    execute(state, OnTimeout::NoEffect, |api, now| api.projects(now)).await
}
async fn project_runs(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path(project) = path.map_err(|_| bad_path())?;
    let query = api::project_runs_query(raw.as_deref())?;
    crate::http_effect::execute_timeout(
        state,
        OnTimeout::NoEffect,
        std::time::Duration::from_secs(30),
        move |api, now| api.project_runs(&project, &query, now),
    )
    .await
}
async fn active_runs(
    State(state): State<Arc<AppState>>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let query = api::active_runs_query(raw.as_deref())?;
    crate::http_effect::execute_timeout(
        state,
        OnTimeout::NoEffect,
        std::time::Duration::from_secs(30),
        move |api, now| api.active_runs(&query, now),
    )
    .await
}
async fn submission(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path(identity) = path.map_err(|_| bad_path())?;
    api::no_parameters(raw.as_deref())?;
    execute(state, OnTimeout::NoEffect, move |api, now| {
        api.submission(&identity, now)
    })
    .await
}
async fn submission_progress(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path(identity) = path.map_err(|_| bad_path())?;
    api::no_parameters(raw.as_deref())?;
    execute(state, OnTimeout::NoEffect, move |api, now| {
        api.submission_progress(&identity, now)
    })
    .await
}
async fn experiment_submissions(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path((project, run)) = path.map_err(|_| bad_path())?;
    execute(state, OnTimeout::NoEffect, move |api, _| {
        api.experiment_submissions(&project, &run, raw.as_deref())
    })
    .await
}
async fn run(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path((project, run)) = path.map_err(|_| bad_path())?;
    api::no_parameters(raw.as_deref())?;
    execute(state, OnTimeout::NoEffect, move |api, now| {
        api.query(
            Query {
                project,
                run,
                view: View::Run,
            },
            now,
        )
    })
    .await
}
async fn attempts(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path((project, run)) = path.map_err(|_| bad_path())?;
    api::no_parameters(raw.as_deref())?;
    execute(state, OnTimeout::NoEffect, move |api, now| {
        api.query(
            Query {
                project,
                run,
                view: View::Attempts,
            },
            now,
        )
    })
    .await
}
async fn collection(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path((project, run, attempt)) = path.map_err(|_| bad_path())?;
    api::no_parameters(raw.as_deref())?;
    if ml_exp_core::identity::validate_attempt(&attempt).is_err() {
        return Err(bad_path());
    }
    execute(state, OnTimeout::NoEffect, move |api, now| {
        api.query(
            Query {
                project,
                run,
                view: View::Collection { attempt },
            },
            now,
        )
    })
    .await
}
async fn attempt(
    State(state): State<Arc<AppState>>,
    path: Result<Path<(String, String, String)>, PathRejection>,
    RawQuery(raw): RawQuery,
) -> crate::http_effect::Reply {
    let Path((project, identity, view)) = path.map_err(|_| bad_path())?;
    let (run, attempt) = api::exact_identity(&identity)?;
    let view = match view.as_str() {
        "show" => {
            api::no_parameters(raw.as_deref())?;
            View::Show { attempt }
        }
        "logs" => match api::log_query(raw.as_deref()) {
            Ok(query) => View::Logs { attempt, query },
            Err(e) => return Err(e),
        },
        "metrics" => match api::metric_query(raw.as_deref()) {
            Ok(query) => View::Metrics { attempt, query },
            Err(e) => return Err(e),
        },
        _ => {
            return Err(Error {
                status: 404,
                code: "UNKNOWN_ATTEMPT_VIEW",
                detail: "unknown Attempt view",
            });
        }
    };
    execute(state, OnTimeout::NoEffect, move |api, now| {
        api.query(Query { project, run, view }, now)
    })
    .await
}

//! Ephemeral 0-GPU diagnostic execution HTTP routes (`POST /api/exec`, `GET /api/exec/{id}`).
use crate::{
    AppState,
    backends::cloud::service::EphemeralExecRequest,
    backends::slurm::service::SlurmExecRequest,
    error::{Error, error},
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
use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecBody {
    #[serde(default)]
    executor: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    mount_runs: Vec<MountEntry>,
    #[serde(default)]
    command: Vec<String>,
    #[serde(default)]
    script: Option<String>,
    #[serde(default)]
    gpus: u32,
    #[serde(default)]
    allocation: Option<String>,
    #[serde(default = "default_cpus")]
    cpus: u32,
    #[serde(default = "default_memory_gb")]
    memory_gb: u32,
    #[serde(default = "default_timeout_secs")]
    max_time_seconds: u64,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    code_source_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MountEntry {
    Pair([String; 2]),
    Run(String),
}

fn default_cpus() -> u32 {
    4
}
fn default_memory_gb() -> u32 {
    8
}
fn default_timeout_secs() -> u64 {
    600
}

pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/exec", post(start_exec))
        .route("/api/exec/{exec_id}", get(poll_exec))
        .layer(DefaultBodyLimit::max(768 * 1024))
}

fn invalid(msg: &'static str) -> Error {
    error(422, "INVALID_EXEC_REQUEST", msg)
}

async fn start_exec(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let bytes = match body {
        Ok(b) => b,
        Err(_) => return http_effect::failure(invalid("invalid or oversized exec request body")),
    };
    let req: ExecBody = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(_) => return http_effect::failure(invalid("invalid JSON body for /api/exec")),
    };
    if req.command.is_empty() && req.script.is_none() {
        return http_effect::failure(invalid(
            "exec requires a command (`-- <cmd>`) or `--script`",
        ));
    }
    let mount_runs: Vec<(String, String)> = req
        .mount_runs
        .into_iter()
        .map(|m| match m {
            MountEntry::Pair([a, r]) => (a, r),
            MountEntry::Run(s) => match s.split_once('=') {
                Some((a, r)) => (a.to_owned(), r.to_owned()),
                None => {
                    let alias = s.rsplit('/').next().unwrap_or(&s).to_owned();
                    (alias, s)
                }
            },
        })
        .collect();

    let timeout = Duration::from_secs(req.max_time_seconds.clamp(30, 300) + 20);
    http_effect::execute_timeout(state, OnTimeout::Effect, timeout, move |api_svc, now_f| {
        let chosen_exec = req
            .executor
            .clone()
            .or_else(|| api_svc.cloud().and_then(|c| c.default_executor_id()));
        let Some(executor) = chosen_exec else {
            return Err(invalid("specify `--executor <name>`"));
        };
        let cancelled = AtomicBool::new(false);
        if let Some(cloud) = api_svc.cloud().filter(|c| c.has_executor(&executor)) {
            let now = time::OffsetDateTime::from_unix_timestamp(now_f as i64)
                .map_err(|_| error(500, "CLOCK_ERROR", "invalid clock timestamp"))?
                .format(&time::format_description::well_known::Rfc3339)
                .map_err(|_| error(500, "CLOCK_ERROR", "failed to format UTC clock"))?;
            let creq = EphemeralExecRequest {
                executor,
                project: req.project,
                mount_runs,
                command: req.command,
                script: req.script,
                gpus: req.gpus,
                allocation: req.allocation,
                cpus: req.cpus,
                memory_gb: req.memory_gb,
                max_time_seconds: req.max_time_seconds,
                image: req.image,
                env: req.env,
                code_source_id: req.code_source_id,
            };
            return cloud
                .start_ephemeral_exec(creq, &now, &cancelled)
                .map_err(Error::from);
        }
        if let Some(slurm) = api_svc.submissions().filter(|s| s.has_executor(&executor)) {
            let sreq = SlurmExecRequest {
                executor,
                project: req.project,
                mount_runs,
                command: req.command,
                script: req.script,
                max_time_seconds: req.max_time_seconds,
                env: req.env,
                code_source_id: req.code_source_id,
            };
            return slurm
                .run_ephemeral_exec(sreq, &cancelled)
                .map_err(Error::from);
        }
        Err(error(
            404,
            "EXECUTOR_NOT_FOUND",
            "executor is not configured for ephemeral exec",
        ))
    })
    .await
}

async fn poll_exec(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
    RawQuery(raw_query): RawQuery,
) -> Response {
    let Ok(Path(exec_id)) = path else {
        return http_effect::failure(invalid("invalid exec_id"));
    };
    let lines: u32 = raw_query
        .as_deref()
        .and_then(|q| {
            q.split('&')
                .find_map(|kv| kv.strip_prefix("lines="))
                .and_then(|v| v.parse::<u32>().ok())
        })
        .unwrap_or(2000);
    http_effect::execute_timeout(
        state,
        OnTimeout::NoEffect,
        Duration::from_secs(45),
        move |api_svc, _| {
            let Some(cloud) = api_svc.cloud() else {
                return Err(error(
                    501,
                    "EXEC_UNAVAILABLE",
                    "cloud backend not configured",
                ));
            };
            let cancelled = AtomicBool::new(false);
            cloud
                .poll_ephemeral_exec(&exec_id, lines, &cancelled)
                .map_err(Error::from)
        },
    )
    .await
}

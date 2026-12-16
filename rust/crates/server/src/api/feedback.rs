use super::Api;
use crate::{
    AppState,
    error::{Error, error},
    http_effect::{self, OnTimeout},
};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    response::Response,
    routing::get,
};
use ml_exp_core::feedback::Report;
use ml_exp_io::directory::{Directory, LockOptions, Wait};
use serde_json::{Value, json};
use std::{ffi::OsStr, sync::Arc};

pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/feedback", get(list).post(post))
        .layer(DefaultBodyLimit::max(16384))
}
async fn list(State(state): State<Arc<AppState>>) -> Response {
    http_effect::execute(state, OnTimeout::NoEffect, |api, _| {
        Ok(json!({"feedback":load(&api.registry)?}))
    })
    .await
}
async fn post(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let Some(report) = serde_json::from_slice::<Report>(&body)
        .ok()
        .and_then(|r| r.sanitize(&state.auth.token))
    else {
        return http_effect::failure(error(400, "INVALID_FEEDBACK", "Invalid feedback fields"));
    };
    http_effect::execute(state, OnTimeout::Effect, move |api: &Api, now| {
        record(&api.registry, report, now as i64)
    })
    .await
}
const FILE: &str = "client-feedback.json";
const MAX: u64 = 4 * 1024 * 1024;
fn unavailable() -> Error {
    error(
        503,
        "FEEDBACK_UNAVAILABLE",
        "Cannot access the feedback registry",
    )
}
fn load(dir: &Directory) -> Result<Vec<Value>, Error> {
    let name = OsStr::new(FILE);
    if !dir.entry_exists(name).map_err(|_| unavailable())? {
        return Ok(vec![]);
    }
    let data = dir.read_regular(name, MAX).map_err(|_| unavailable())?;
    serde_json::from_slice(&data).map_err(|_| unavailable())
}
fn record(dir: &Directory, r: Report, now: i64) -> Result<Value, Error> {
    let _lock = dir
        .lock(
            OsStr::new("client-feedback.lock"),
            LockOptions {
                create: true,
                wait: Wait::Block,
                ..Default::default()
            },
        )
        .map_err(|_| unavailable())?;
    let mut rows = load(dir)?;
    let sig = ml_exp_core::canonical::digest(&json!([
        r.kind,
        r.command,
        r.message.split_whitespace().collect::<Vec<_>>()
    ]))
    .map_err(|_| unavailable())?;
    let id = format!("FB-{}", &sig[..16]);
    let mut row = json!({"id":id,"count":1,"first_seen":now,"last_seen":now,"report":r});
    let mut contexts = Vec::new();
    if let Some(i) = rows.iter().position(|v| v["id"] == id) {
        let old = rows.remove(i);
        contexts = old["contexts"].as_array().cloned().unwrap_or_default();
        row["first_seen"] = old["first_seen"].clone();
        row["count"] = json!(
            old["count"]
                .as_u64()
                .ok_or_else(unavailable)?
                .saturating_add(1)
        );
    }
    // Bound cardinality without attributing historical totals to the latest sample.
    let mut bucket = json!({"version":r.version,"executor":r.executor,"sample_run":r.run,"count":1,"first_seen":now,"last_seen":now});
    if let Some(i) = contexts
        .iter()
        .position(|b| b["version"] == bucket["version"] && b["executor"] == bucket["executor"])
    {
        let old = contexts.remove(i);
        bucket["first_seen"] = old["first_seen"].clone();
        bucket["count"] = json!(
            old["count"]
                .as_u64()
                .ok_or_else(unavailable)?
                .saturating_add(1)
        );
    }
    contexts.insert(0, bucket);
    contexts.truncate(16);
    let tracked = contexts
        .iter()
        .filter_map(|c| c["count"].as_u64())
        .fold(0u64, u64::saturating_add);
    row["unattributed_count"] = json!(
        row["count"]
            .as_u64()
            .ok_or_else(unavailable)?
            .saturating_sub(tracked)
    );
    row["contexts"] = Value::Array(contexts);
    rows.insert(0, row.clone());
    let data = serde_json::to_vec(&rows).map_err(|_| unavailable())?;
    if data.len() as u64 > MAX {
        return Err(error(507, "FEEDBACK_FULL", "Feedback registry full"));
    }
    dir.replace_regular(OsStr::new(FILE), &data)
        .map_err(|_| unavailable())?;
    Ok(row)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn persistent_count_and_latest_context() {
        let temp = tempfile::tempdir().unwrap();
        let dir = Directory::open(temp.path(), false).unwrap();
        let mut r = Report {
            kind: "bug".into(),
            version: "0.36.0".into(),
            message: "failed".into(),
            executor: None,
            command: None,
            run: None,
        };
        let first = record(&dir, r.clone(), 1).unwrap();
        r.run = Some("test/run".into());
        r.executor = Some("polaris".into());
        let second = record(&dir, r.clone(), 2).unwrap();
        assert_eq!(second["contexts"][0]["count"], 1);
        assert_eq!(second["contexts"][1]["count"], 1);
        assert_eq!(first["id"], second["id"]);
        assert_eq!(second["count"], 2);
        assert_eq!(second["first_seen"], 1);
        assert_eq!(load(&dir).unwrap(), vec![second]);
        let third = record(&dir, r, 3).unwrap();
        assert_eq!(third["contexts"][0]["count"], 2);
        assert_eq!(third["unattributed_count"], 0);
    }
}

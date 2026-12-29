//! Local storage inventory across configured backends.
use crate::{
    AppState, api,
    error::Error,
    http_effect::{self, OnTimeout},
};
use axum::extract::{RawQuery, State};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc};

pub(crate) async fn storage_inventory(
    State(state): State<Arc<AppState>>,
    RawQuery(raw): RawQuery,
) -> http_effect::Reply {
    let params = api::parameters(raw.as_deref())?;
    let mut project: Option<String> = None;
    let mut live_only = false;
    for (key, value) in params {
        match key.as_str() {
            "project" if !value.is_empty() => {
                if ml_exp_core::identity::validate_id(&value).is_err() {
                    return Err(Error {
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
                    return Err(Error {
                        status: 422,
                        code: "INVALID_QUERY",
                        detail: "`live` must be true or false",
                    });
                }
            },
            _ => {
                return Err(Error {
                    status: 422,
                    code: "INVALID_QUERY",
                    detail: "unknown query parameter for /api/storage (supported: project, live)",
                });
            }
        }
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        inventory(api, project.as_deref(), live_only)
    })
    .await
}

pub(crate) fn inventory(
    api: &api::Api,
    project: Option<&str>,
    live_only: bool,
) -> Result<Value, Error> {
    let mut inventory = Inventory::default();
    let slurm = api.submissions();
    let cloud = if slurm.is_none() {
        Some(api.cloud_only()?)
    } else {
        api.cloud()
    };
    if let Some(service) = cloud {
        service.collect_storage(project, live_only, &mut inventory)?;
    }
    if let Some(service) = slurm {
        service.collect_storage(project, live_only, &mut inventory)?;
    }
    Ok(inventory.finish())
}

#[derive(Default)]
struct ProjStats {
    total: u64,
    active: u64,
    live: u64,
    purge_pending: u64,
    purged: u64,
    pinned: u64,
    known_state_bytes: u64,
}

#[derive(Default)]
pub(crate) struct Inventory {
    by_project: BTreeMap<String, ProjStats>,
    attempts: Vec<Value>,
    pub(crate) archive: Option<Value>,
    pub(crate) incomplete: bool,
}

impl Inventory {
    pub(crate) fn push(&mut self, row: Value, live_only: bool) {
        let state_storage = row["state_storage"].as_str().expect("storage status");
        let stats = self
            .by_project
            .entry(row["project"].as_str().expect("storage project").to_owned())
            .or_default();
        stats.total += 1;
        match state_storage {
            "ACTIVE" => stats.active += 1,
            "LIVE" => stats.live += 1,
            "PURGE_PENDING" => stats.purge_pending += 1,
            "PURGED" => stats.purged += 1,
            _ => {}
        }
        if state_storage != "PURGED" {
            if row["keep_state"] == true {
                stats.pinned += 1;
            }
            if let Some(bytes) = row["state_bytes"].as_u64() {
                stats.known_state_bytes = stats.known_state_bytes.saturating_add(bytes);
            }
        }
        if !live_only || state_storage != "PURGED" {
            self.attempts.push(row);
        }
    }

    pub(crate) fn finish(self) -> Value {
        let Self {
            by_project,
            mut attempts,
            archive,
            incomplete,
        } = self;
        // Order attempts: LIVE first, then PURGE_PENDING, ACTIVE, PURGED; largest known bytes first.
        let rank = |s: &str| match s {
            "LIVE" => 0u8,
            "PURGE_PENDING" => 1,
            "ACTIVE" => 2,
            _ => 3,
        };
        attempts.sort_by(|a, b| {
            let ra = rank(a["state_storage"].as_str().unwrap_or(""));
            let rb = rank(b["state_storage"].as_str().unwrap_or(""));
            let ba = a["state_bytes"].as_u64().unwrap_or(0);
            let bb = b["state_bytes"].as_u64().unwrap_or(0);
            ra.cmp(&rb)
                .then_with(|| bb.cmp(&ba))
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
                .then_with(|| a["run_id"].as_str().cmp(&b["run_id"].as_str()))
                .then_with(|| a["attempt_id"].as_str().cmp(&b["attempt_id"].as_str()))
        });

        let mut projects: Vec<Value> = by_project
            .into_iter()
            .map(|(project, s)| {
                json!({
                    "project": project,
                    "total_attempts": s.total,
                    "active": s.active,
                    "live": s.live,
                    "purge_pending": s.purge_pending,
                    "purged": s.purged,
                    "pinned": s.pinned,
                    "known_state_bytes": s.known_state_bytes,
                })
            })
            .collect();
        projects.sort_by(|a, b| {
            let ua = a["live"].as_u64().unwrap_or(0) + a["purge_pending"].as_u64().unwrap_or(0);
            let ub = b["live"].as_u64().unwrap_or(0) + b["purge_pending"].as_u64().unwrap_or(0);
            ub.cmp(&ua)
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
        });
        let mut result = json!({"projects":projects,"attempts":attempts});
        if incomplete {
            result["incomplete"] = json!(true);
        }
        if let Some(policy) = archive {
            result["archive"] = policy;
        }
        result
    }
}

//! Active Runs from the API or from each Project.
use super::*;

/// Read optional default experiment group from `ML_EXP_GROUP` environment variable.
pub(crate) fn env_group() -> Option<String> {
    std::env::var("ML_EXP_GROUP")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Query cross-project active (or filtered) Runs via `/api/active-runs`, falling back
/// to `/api/projects` + per-project `/api/runs/{project}` against older servers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fetch_active_runs(
    client: &Client,
    health: &serde_json::Value,
    limit: usize,
    state: Option<&str>,
    all_states: bool,
    include_expired: bool,
    project: Option<&str>,
    group: Option<&str>,
    executor: Option<&str>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    if let Some(p) = project {
        ml_exp_core::identity::validate_id(p)?;
    }
    if let Some(g) = group {
        ml_exp_core::identity::validate_id(g)?;
    }
    if let Some(e) = executor {
        ml_exp_core::identity::validate_id(e)?;
    }
    let cleaned_state = if let Some(st) = state {
        let parts: Vec<&str> = st
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty()
            || parts
                .iter()
                .any(|s| !s.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_'))
        {
            return Err("invalid --state filter".into());
        }
        Some(parts.join(","))
    } else {
        None
    };

    let has_native_active = health["capabilities"].as_array().is_some_and(|caps| {
        caps.iter()
            .any(|c| c.as_str() == Some("native-active-runs.v1"))
    });
    if has_native_active {
        let mut path = format!("/api/active-runs?limit={limit}");
        if all_states && cleaned_state.is_none() {
            path.push_str("&state=all");
            if !include_expired {
                path.push_str("&include_expired=false");
            }
        } else if let Some(ref st) = cleaned_state {
            path.push_str(&format!("&state={st}"));
        }
        if include_expired && !all_states && cleaned_state.is_none() {
            path.push_str("&include_expired=true");
        }
        if let Some(p) = project {
            path.push_str(&format!("&project={}", observation::segment(p)?));
        }
        if let Some(g) = group {
            path.push_str(&format!("&group={}", observation::segment(g)?));
        }
        if let Some(e) = executor {
            path.push_str(&format!("&executor={}", observation::segment(e)?));
        }
        return Ok(client.get(&path)?);
    }

    // Fallback for servers before v0.21.0: enumerate projects and query each one.
    let project_list: Vec<String> = if let Some(p) = project {
        vec![p.to_owned()]
    } else {
        client
            .get("/api/projects")?
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| {
                        v.get("project")
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| v.as_str())
                            .map(str::to_owned)
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let effective_state = if all_states && cleaned_state.is_none() {
        None
    } else {
        Some(cleaned_state.as_deref().unwrap_or(
            "running,starting,queued,building,preparing_image,finalizing,submitting,unconfirmed",
        ))
    };
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let projects_scanned = project_list.len();
    for proj in &project_list {
        let mut path = format!("/api/runs/{}?limit={limit}", observation::segment(proj)?);
        if let Some(st) = effective_state {
            path.push_str(&format!("&state={st}"));
        }
        if let Ok(doc) = client.get(&path) {
            if let Some(arr) = doc["runs"].as_array() {
                for r in arr {
                    if let Some(g) = group {
                        if r["group"].as_str() != Some(g) {
                            continue;
                        }
                    }
                    if let Some(e) = executor {
                        if r["executor"].as_str() != Some(e) {
                            continue;
                        }
                    }
                    rows.push(r.clone());
                }
            }
        }
    }
    let total_matched = rows.len();
    let mut by_executor: std::collections::BTreeMap<
        String,
        (u64, u64, std::collections::BTreeMap<String, u64>),
    > = std::collections::BTreeMap::new();
    let mut total_gpus: u64 = 0;
    for r in &rows {
        let exec = r["executor"].as_str().unwrap_or("unknown").to_owned();
        let gpus = if r["state"] == "UNCONFIRMED" {
            0
        } else {
            r["gpus"].as_u64().unwrap_or(0)
        };
        let alloc = r["allocation"].as_str().unwrap_or("default").to_owned();
        total_gpus = total_gpus.saturating_add(gpus);
        let e = by_executor
            .entry(exec)
            .or_insert_with(|| (0, 0, std::collections::BTreeMap::new()));
        e.0 += 1;
        e.1 = e.1.saturating_add(gpus);
        if gpus > 0 {
            *e.2.entry(alloc).or_insert(0) += gpus;
        }
    }
    let by_executor_json: serde_json::Map<String, serde_json::Value> = by_executor
        .into_iter()
        .map(|(k, (runs_n, gpus_n, allocs))| {
            (
                k,
                serde_json::json!({"runs": runs_n, "gpus": gpus_n, "by_allocation": allocs}),
            )
        })
        .collect();
    rows.truncate(limit);
    Ok(serde_json::json!({
        "runs": rows,
        "total_matched": total_matched,
        "projects_scanned": projects_scanned,
        "group": group,
        "executor": executor,
        "project": project,
        "summary": {
            "total_runs": total_matched,
            "total_gpus": total_gpus,
            "by_executor": by_executor_json,
        },
    }))
}

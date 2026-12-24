//! Active Runs of every Project.
use super::*;

/// Read optional default experiment group from `ML_EXP_GROUP` environment variable.
pub(crate) fn env_group() -> Option<String> {
    std::env::var("ML_EXP_GROUP")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Query active (or filtered) Runs of every Project.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fetch_active_runs(
    client: &Client,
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
    Ok(client.get(&path)?)
}

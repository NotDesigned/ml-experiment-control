//! Status of one or several Runs.
use super::*;
use std::time::Duration;

// A gateway reload can outlast all three GET attempts before polling even starts.
// Only repeat the validated health read, never the command that follows it.
pub(super) fn observation_health(
    mut health: impl FnMut() -> Result<serde_json::Value, ml_exp_client::Error>,
    sleep: impl FnOnce(Duration),
) -> Result<serde_json::Value, ml_exp_client::Error> {
    match health() {
        Err(ml_exp_client::Error::Http(failure))
            if failure.status == 503
                && failure.error_code == "API_ERROR"
                && failure.retry_after.is_none_or(|seconds| seconds <= 1) =>
        {
            sleep(Duration::from_secs(1));
            health()
        }
        result => result,
    }
}

pub(crate) fn handle(ctx: &Context<'_>, command: StatusArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let StatusArgs {
        runs_pos,
        target,
        details,
        verbose_json,
        all,
        wide,
        ..
    } = command;

    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let state_dir = submissions_directory(config);
    let default_proj = target
        .project
        .as_deref()
        .or(repo_cfg.project.as_deref())
        .or(settings.project.as_deref())
        .map(str::to_owned)
        .or_else(|| {
            ml_exp_client::submit::latest(&state_dir)
                .ok()
                .map(|l| l.project)
        });
    let health = observation_health(|| client.health(), std::thread::sleep)?;
    let mut cached_lists: std::collections::BTreeMap<(String, String), Vec<String>> =
        std::collections::BTreeMap::new();
    let mut resolved: Vec<(String, String)> = Vec::new();
    for raw in &runs_pos {
        let (inline_p, r_pat) = if let Some((p, r)) = raw.split_once('/') {
            (Some(p), r)
        } else {
            (None, raw.as_str())
        };
        let proj = inline_p
                            .or(default_proj.as_deref())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?
                            .to_owned();
        ml_exp_core::identity::validate_id(&proj)?;
        if r_pat.contains('*') || r_pat.contains('?') {
            let literal_prefix = r_pat
                .split(['*', '?'])
                .next()
                .filter(|p| {
                    !p.is_empty()
                        && p.len() <= 128
                        && p.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                })
                .unwrap_or("");
            let cache_key = (proj.clone(), literal_prefix.to_owned());
            let names = match cached_lists.get(&cache_key) {
                Some(list) => list.clone(),
                None => {
                    let mut path = format!("/api/runs/{}?limit=200", observation::segment(&proj)?);
                    if !literal_prefix.is_empty() {
                        path.push_str("&prefix=");
                        path.push_str(literal_prefix);
                    }
                    let list_val = client.get(&path)?;
                    let ids: Vec<String> = list_val["runs"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter(|r| {
                                    all || r.get("state").and_then(|v| v.as_str())
                                        != Some("NOT_SUBMITTED")
                                })
                                .filter_map(|r| {
                                    r.get("run_id").and_then(|v| v.as_str()).map(str::to_owned)
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    cached_lists.insert(cache_key, ids.clone());
                    ids
                }
            };
            for id in names {
                if presentation::glob_match(r_pat, &id) {
                    let pair = (proj.clone(), id);
                    if !resolved.contains(&pair) {
                        resolved.push(pair);
                    }
                }
            }
        } else {
            ml_exp_core::identity::validate_id(r_pat)?;
            let pair = (proj, r_pat.to_owned());
            if !resolved.contains(&pair) {
                resolved.push(pair);
            }
        }
    }
    Ok(if resolved.is_empty() {
        if ctx.json {
            Output::Json(serde_json::json!([]))
        } else {
            Output::Text("No Runs matched.".into())
        }
    } else {
        const MAX_MULTI_STATUS: usize = 30;
        const MAX_STATUS_CONCURRENCY: usize = 4;
        if resolved.len() > MAX_MULTI_STATUS {
            eprintln!(
                "note: showing first {MAX_MULTI_STATUS} of {} matched Runs",
                resolved.len()
            );
            resolved.truncate(MAX_MULTI_STATUS);
        }
        let total = resolved.len();
        let workers = total.min(MAX_STATUS_CONCURRENCY);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<Result<serde_json::Value, ml_exp_client::Error>>>> =
            (0..total).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let client_ref = client;
                let health_ref = &health;
                let resolved_ref = &resolved;
                let next_ref = &next_idx;
                let slots_ref = &slots;
                scope.spawn(move || {
                    loop {
                        let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= resolved_ref.len() {
                            break;
                        }
                        let (proj, run_id) = &resolved_ref[idx];
                        let sel = observation::Selection {
                            project: Some(proj.as_str()),
                            run: Some(run_id.as_str()),
                            attempt: None,
                        };
                        let res = ml_exp_client::status::observe(
                            client_ref, health_ref, None, sel, details,
                        );
                        if let Ok(mut guard) = slots_ref[idx].lock() {
                            *guard = Some(res);
                        }
                    }
                });
            }
        });
        let mut statuses = Vec::with_capacity(total);
        for slot in slots {
            let res = slot
                .into_inner()
                .ok()
                .flatten()
                .ok_or(ml_exp_client::Error::Response)?;
            statuses.push(res?);
        }
        if ctx.json {
            if verbose_json || details {
                Output::Json(serde_json::Value::Array(statuses))
            } else {
                Output::Json(serde_json::Value::Array(
                    statuses
                        .iter()
                        .map(presentation::compact_status_json)
                        .collect(),
                ))
            }
        } else {
            Output::Text(presentation::compact_status_table_with_options(
                &statuses, wide,
            ))
        }
    })
}

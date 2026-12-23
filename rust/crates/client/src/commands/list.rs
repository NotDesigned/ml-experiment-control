//! List Runs.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: ListArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let ListArgs {
        project,
        all_projects,
        group,
        all_groups,
        executor,
        limit,
        state,
        active,
        active_first,
        metric,
        all,
        wide,
    } = command;

    let limit = if all && limit == 20 { 100 } else { limit };
    if !(1..=500).contains(&limit) {
        return Err("list --limit must be 1..500".into());
    }
    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let effective_group = if all_groups {
        None
    } else {
        group.or_else(env_group).or(repo_cfg.group.clone())
    };
    if let Some(ref g) = effective_group {
        ml_exp_core::identity::validate_id(g)?;
    }
    if let Some(ref ex) = executor {
        ml_exp_core::identity::validate_id(ex)?;
    }
    Ok(if all_projects {
        let health = client.health()?;
        let value = fetch_active_runs(
            client,
            &health,
            limit,
            state.as_deref(),
            !active && state.is_none(),
            all,
            project.as_deref(),
            effective_group.as_deref(),
            executor.as_deref(),
        )?;
        if ctx.json {
            Output::Json(value)
        } else {
            Output::Text(presentation::active_runs_with_options(&value, wide))
        }
    } else {
        let project = project
                            .or(repo_cfg.project)
                            .or_else(|| settings.project.clone())
                            .or_else(|| {
                                ml_exp_client::submit::latest(&submissions_directory(config))
                                    .ok()
                                    .map(|l| l.project)
                            })
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?;
        ml_exp_core::identity::validate_id(&project)?;
        client.health()?;
        let mut path = format!(
            "/api/runs/{}?limit={limit}",
            observation::segment(&project)?
        );
        if all {
            path.push_str("&include_expired=true");
        } else if active {
            path.push_str("&include_expired=false");
        }
        let effective_state = if active {
            Some(
                "running,starting,queued,building,preparing_image,finalizing,submitting,unconfirmed",
            )
        } else {
            state.as_deref()
        };
        if let Some(st) = effective_state {
            let cleaned: Vec<&str> = st
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if cleaned.is_empty()
                || cleaned
                    .iter()
                    .any(|s| !s.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_'))
            {
                return Err("invalid --state filter".into());
            }
            path.push_str(&format!("&state={}", cleaned.join(",")));
        }
        if let Some(ref g) = effective_group {
            path.push_str(&format!("&group={}", observation::segment(g)?));
        }
        if let Some(ref ex) = executor {
            path.push_str(&format!("&executor={}", observation::segment(ex)?));
        }
        if active_first {
            path.push_str("&active_first=true");
        }
        let explicit_cols = !metric.is_empty();
        let wanted_metrics = if metric.is_empty() {
            repo_cfg.metrics
        } else {
            metric
        };
        let mut requested_cols: Vec<String> = Vec::new();
        for m in &wanted_metrics {
            let trimmed = m.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("step") {
                let mapped = match trimmed.to_ascii_lowercase().as_str() {
                    "tok/s" | "tps" | "tok_s" => "perf/tokens_per_sec",
                    _ => trimmed,
                };
                requested_cols.push(mapped.to_owned());
                let enc: String = url::form_urlencoded::byte_serialize(mapped.as_bytes()).collect();
                path.push_str(&format!("&metric={enc}"));
            }
        }
        let value = client.get(&path)?;
        if ctx.json {
            Output::Json(value)
        } else {
            let hide_unsubmitted = state.is_none() && !active && !all;
            if explicit_cols && !requested_cols.is_empty() {
                if let Some(runs) = value["runs"].as_array() {
                    let empty_cols: Vec<&str> = requested_cols
                        .iter()
                        .map(String::as_str)
                        .filter(|col| {
                            !runs.iter().any(|r| {
                                r.get("metrics")
                                    .and_then(|m| m.get(col))
                                    .is_some_and(|v| !v.is_null())
                            })
                        })
                        .collect();
                    if !empty_cols.is_empty() && !runs.is_empty() {
                        eprintln!(
                            "note: no values found for column(s) {} (common keys: val/loss, val/bpb, train/loss, perf/tokens_per_sec)",
                            empty_cols.join(", ")
                        );
                    }
                }
            }
            Output::Text(presentation::run_list_with_options(
                &value,
                hide_unsubmitted,
                wide,
            ))
        }
    })
}

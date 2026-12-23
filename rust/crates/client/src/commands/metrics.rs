//! Compare metrics by step.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: MetricsArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let MetricsArgs {
        runs_pos,
        runs_flag,
        project,
        keys,
        steps,
        rows,
        max_points,
    } = command;

    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = project
        .as_deref()
        .or(repo_cfg.project.as_deref())
        .or(settings.project.as_deref());
    let state_dir = submissions_directory(config);
    let mut raw_runs = runs_pos;
    raw_runs.extend(runs_flag);
    raw_runs.retain(|s| !s.trim().is_empty());
    if raw_runs.is_empty() {
        return Err("specify which Run(s) to compare: `ml-exp metrics <RUN>[,<RUN2>...]`".into());
    }
    let wanted_keys = if keys.is_empty() {
        repo_cfg.metrics
    } else {
        keys
    };
    let key_mult = (wanted_keys.len().clamp(1, 8)) as i64;
    let scaled_points = max_points.saturating_mul(key_mult).min(50_000);
    let effective_max_points = if steps.is_empty() {
        scaled_points
    } else {
        scaled_points.max(20_000)
    };
    client.health()?;
    let mut fetched: Vec<(String, serde_json::Value)> = Vec::with_capacity(raw_runs.len());
    for raw in &raw_runs {
        let (inline_p, r_name) = ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
        let proj = inline_p
                            .or(default_proj)
                            .map(str::to_owned)
                            .or_else(|| {
                                ml_exp_client::submit::latest(&state_dir)
                                    .ok()
                                    .map(|l| l.project)
                            })
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?;
        let sel = observation::Selection {
            project: Some(&proj),
            run: Some(r_name),
            attempt: None,
        };
        let payload = read::observe(
            client,
            None,
            sel,
            read::View::Metrics {
                max_points: effective_max_points,
                names: (!wanted_keys.is_empty()).then(|| wanted_keys.clone()),
            },
        )?;
        fetched.push((r_name.to_owned(), payload));
    }
    Ok(if ctx.json {
        if !steps.is_empty() {
            Output::Json(presentation::metrics_compare_at_steps_json(
                &fetched,
                &wanted_keys,
                &steps,
            ))
        } else if fetched.len() == 1 {
            Output::Json(fetched.remove(0).1)
        } else {
            let map: serde_json::Map<String, serde_json::Value> = fetched.into_iter().collect();
            Output::Json(serde_json::Value::Object(map))
        }
    } else {
        Output::Text(presentation::metrics_compare_at_steps(
            &fetched,
            &wanted_keys,
            &steps,
            rows,
        ))
    })
}

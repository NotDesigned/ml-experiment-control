//! Evaluate an ended Run.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: AttachEvalArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let AttachEvalArgs {
        run_pos,
        run,
        project,
        attempt,
        executor,
        gpus,
        allocation,
        cpus,
        memory,
        time,
        checkpoint,
        with_code,
        no_code,
        exclude,
        env,
        metric_prefix,
        step,
        metrics_file,
        dry_run,
        command,
    } = command;

    let raw_run = run_pos.or(run).ok_or_else(|| {
        ml_exp_client::Error::Submit(
            "specify which Run to evaluate: `ml-exp attach-eval <RUN> -- python ...`".into(),
        )
    })?;
    let default_proj = ctx.repo.project.as_deref().or(settings.project.as_deref());
    let (inline_p, r_name) =
        ml_exp_client::submit::split_project_run(project.as_deref(), &raw_run)?;
    let resolved_proj = inline_p
                        .or(default_proj)
                        .map(str::to_owned)
                        .or_else(|| {
                            ml_exp_client::submit::latest(&submissions_directory(config))
                                .ok()
                                .map(|l| l.project)
                        })
                        .ok_or(
                            "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                        )?;
    let mut merged_excludes = ctx.repo.exclude.clone();
    for pat in exclude {
        if !merged_excludes.contains(&pat) {
            merged_excludes.push(pat);
        }
    }
    let opts = ml_exp_client::attach_eval::AttachEvalOptions {
        project: resolved_proj,
        run_id: r_name.to_owned(),
        attempt_id: attempt,
        executor,
        gpus,
        allocation,
        cpus,
        memory_gb: memory,
        time_seconds: time,
        checkpoint,
        with_code,
        no_code,
        exclude: merged_excludes,
        env,
        metric_prefix,
        step_override: step,
        metrics_file,
        dry_run,
        json_mode: ctx.json,
        command,
    };
    let doc = ml_exp_client::attach_eval::execute(client, opts)?;
    Ok(if ctx.json {
        Output::Json(doc)
    } else if doc.get("dry_run") == Some(&serde_json::json!(true)) {
        Output::Text(serde_json::to_string_pretty(&doc)?)
    } else {
        let proj_s = doc["project"].as_str().unwrap_or("?");
        let run_s = doc["run_id"].as_str().unwrap_or("?");
        let att_s = doc["attempt_id"].as_str().unwrap_or("?");
        let count = doc["attached_count"].as_u64().unwrap_or(0);
        let step_part = doc["step"]
            .as_i64()
            .map(|s| format!(", step {s}"))
            .unwrap_or_default();
        let preview = doc["attached_metrics"]
            .as_object()
            .map(|m| {
                m.iter()
                    .take(8)
                    .map(|(k, v)| {
                        format!(
                            "{k}={}",
                            v.as_f64()
                                .map(|f| format!("{f:.4}"))
                                .unwrap_or_else(|| v.to_string())
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" · ")
            })
            .unwrap_or_default();
        Output::Text(format!(
            "Attached {count} evaluation metric(s) to {proj_s}/{run_s} ({att_s}{step_part}):\n  {preview}"
        ))
    })
}

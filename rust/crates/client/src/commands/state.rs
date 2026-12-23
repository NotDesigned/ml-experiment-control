//! List or copy retained state.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: StateCmd) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;

    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
    let state_dir = submissions_directory(config);
    let health = client.health()?;

    Ok(match command {
        StateCmd::Ls {
            run,
            project,
            collect,
            no_wait,
            timeout,
            all,
        } => {
            let chosen_dir = ml_exp_client::submit::sync_run_directory(
                client,
                &state_dir,
                project.as_deref(),
                default_proj,
                &run,
            )?;
            let latest = ml_exp_client::submit::latest(&chosen_dir)?;
            let submission = latest
                .submission_id
                .ok_or(ml_exp_client::Error::Observation(
                    "this Run has no submission yet",
                ))?;
            match artifacts::collect_files(
                client,
                &submission,
                &health,
                collect,
                (!no_wait).then_some(timeout),
                ctx.json,
            )? {
                artifacts::Collection::Published(listed) => {
                    if ctx.json {
                        Output::Json(listed)
                    } else {
                        Output::Text(presentation::archive_file_list(
                            &latest.project,
                            &latest.run_id,
                            &listed,
                            all,
                        ))
                    }
                }
                artifacts::Collection::Pending(summary) => {
                    let pending = serde_json::json!({
                        "project": latest.project,
                        "run_id": latest.run_id,
                        "submission_id": submission,
                        "status": if no_wait { "COLLECTING" } else { "UNPUBLISHED" },
                        "timed_out": !no_wait,
                        "collector": summary,
                    });
                    if ctx.json {
                        Output::Json(pending)
                    } else {
                        Output::Text(format!(
                            "{}/{}: archive unpublished ({}). {}",
                            latest.project,
                            latest.run_id,
                            if no_wait { "no wait" } else { "wait timed out" },
                            artifacts::collector_message(&summary)
                        ))
                    }
                }
            }
        }
        StateCmd::Pull {
            run,
            path,
            project,
            output,
            max_bytes,
            collect,
            timeout,
        } => {
            let chosen_dir = ml_exp_client::submit::sync_run_directory(
                client,
                &state_dir,
                project.as_deref(),
                default_proj,
                &run,
            )?;
            let latest = ml_exp_client::submit::latest(&chosen_dir)?;
            let submission = latest
                .submission_id
                .ok_or(ml_exp_client::Error::Observation(
                    "this Run has no submission yet",
                ))?;
            if collect {
                artifacts::collect_files(
                    client,
                    &submission,
                    &health,
                    true,
                    Some(timeout),
                    ctx.json,
                )?
                .require_archive()?;
            }
            if let Some(dest) = output {
                let val = artifacts::download_file(client, &submission, &path, &dest, &health)?;
                if ctx.json {
                    Output::Json(val)
                } else {
                    Output::Text(format!(
                        "Pulled {}/{} -> {}",
                        latest.run_id,
                        path,
                        dest.display()
                    ))
                }
            } else {
                let val = artifacts::cat_file(client, &submission, &path, max_bytes, &health)?;
                if ctx.json {
                    Output::Json(val)
                } else {
                    if val["truncated"] == true {
                        eprintln!(
                            "warning: truncated {} to {} of {} bytes (pass -o FILE or --max-bytes 0 for the full file)",
                            path, val["returned_bytes"], val["bytes"]
                        );
                    }
                    Output::Text(val["content"].as_str().unwrap_or_default().to_owned())
                }
            }
        }
    })
}

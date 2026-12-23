//! Print one result file.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: CatArgs) -> CommandResult {
    let Context {
        client,
        config,
        settings,
        ..
    } = *ctx;
    let CatArgs {
        run,
        path,
        project,
        max_bytes,
        no_limit,
        output,
        all,
    } = command;

    let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .unwrap_or_default();
    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
    let state_dir = submissions_directory(config);
    let health = client.health()?;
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
            "this Run is still being prepared, so it has no results yet",
        ))?;
    Ok(match path {
        None => {
            if output.is_some() {
                return Err(
                    "`-o/--output` requires `<PATH>` (`ml-exp cat <RUN> <PATH> -o FILE`)".into(),
                );
            }
            let listed = artifacts::files(client, &submission, &health)?;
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
        Some(rel_path) => {
            if let Some(dest) = output {
                let val = artifacts::download_file(client, &submission, &rel_path, &dest, &health)?;
                if ctx.json {
                    Output::Json(val)
                } else {
                    Output::Text(format!(
                        "Pulled {}/{} -> {}",
                        latest.run_id,
                        rel_path,
                        dest.display()
                    ))
                }
            } else {
                let effective_limit = if no_limit { 0 } else { max_bytes };
                let val =
                    artifacts::cat_file(client, &submission, &rel_path, effective_limit, &health)?;
                if ctx.json {
                    Output::Json(val)
                } else {
                    if val["truncated"] == true {
                        eprintln!(
                            "warning: truncated {} to {} of {} bytes (pass --no-limit, --max-bytes 0, or -o FILE for the full file)",
                            rel_path, val["returned_bytes"], val["bytes"]
                        );
                    }
                    Output::Text(val["content"].as_str().unwrap_or_default().to_owned())
                }
            }
        }
    })
}

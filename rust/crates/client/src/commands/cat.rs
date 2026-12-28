//! Print one result file.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: CatArgs) -> CommandResult {
    let client = ctx.client;
    let CatArgs {
        run,
        path,
        project,
        max_bytes,
        no_limit,
        output,
        all,
    } = command;

    let health = client.health()?;
    let chosen_dir = ctx.run_directory(project.as_deref(), &run)?;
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
            ctx.show(listed, |listed| {
                presentation::archive_file_list(&latest.project, &latest.run_id, listed, all)
            })
        }
        Some(rel_path) => {
            if let Some(dest) = output {
                let val =
                    artifacts::download_cat_file(client, &submission, &rel_path, &dest, &health)?;
                ctx.show(val, |_| {
                    format!(
                        "Pulled {}/{} -> {}",
                        latest.run_id,
                        rel_path,
                        dest.display()
                    )
                })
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

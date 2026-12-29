//! Download, list or print results.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: ResultsArgs) -> CommandResult {
    let Context { client, config, .. } = *ctx;
    let ResultsArgs {
        runs_pos,
        run,
        project,
        output,
        keep: _,
        attempt,
        purge_server,
        keep_state,
        collect,
        globs,
        list,
        cat_file,
        max_bytes,
        no_limit,
        timeout,
        quiet,
    } = command;

    let mut targets = runs_pos;
    targets.extend(run);
    targets.retain(|s| !s.trim().is_empty());
    if targets.is_empty() {
        return Err(
            "specify which Run's results to fetch: `ml-exp results <RUN> [<RUN2>...]`".into(),
        );
    }
    if cat_file.is_some() && targets.len() > 1 {
        return Err("--cat inspects a single Run: `ml-exp results <RUN> --cat <PATH>`".into());
    }
    let is_tar_output = output
        .as_ref()
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tar"));
    if targets.len() > 1 && is_tar_output && cat_file.is_none() {
        return Err(
            "--output *.tar can only be used with a single Run; pass a directory for multiple Runs"
                .into(),
        );
    }
    if !globs.is_empty() && is_tar_output {
        return Err(
                            "--glob selectively extracts matching files; pass an output directory rather than a .tar path"
                                .into(),
                        );
    }
    let default_proj = ctx.project();
    let state_dir = submissions_directory(config);
    let health = client.health()?;
    let wait_for_collection = |submission: &str, timeout_secs: u64| {
        artifacts::collect_files(
            client,
            submission,
            &health,
            false,
            Some(timeout_secs),
            ctx.json,
        )?
        .require_archive()
    };
    // Keep collection, state pins and any acknowledgement outside the retry loop.
    let read_window = if collect { 0 } else { timeout };
    Ok(if let Some(rel_path) = cat_file {
        let latest = ml_exp_client::submit::result_submission(
            client,
            &state_dir,
            project.as_deref(),
            default_proj.as_deref(),
            &targets[0],
            attempt.as_deref(),
        )?;
        let submission = latest
            .submission_id
            .ok_or(ml_exp_client::Error::Observation(
                "this Run is still being prepared, so it has no results yet",
            ))?;
        if collect {
            wait_for_collection(&submission, timeout)?;
        }
        if keep_state {
            ml_exp_client::purge_state::set_keep_state_for_submission(client, &submission, true)?;
        }
        if let Some(dest) = output {
            let val = artifacts::wait_for_result_read(read_window, quiet || ctx.json, || {
                artifacts::download_file(client, &submission, &rel_path, &dest, &health)
            })?;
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
            let val = artifacts::wait_for_result_read(read_window, quiet || ctx.json, || {
                artifacts::cat_file(client, &submission, &rel_path, effective_limit, &health)
            })?;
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
    } else {
        let multi = targets.len() > 1;
        let bare_collect = collect && !list && globs.is_empty() && output.is_none();
        let mut collected: Vec<(String, String, serde_json::Value)> =
            Vec::with_capacity(targets.len());
        for raw_target in &targets {
            let latest = ml_exp_client::submit::result_submission(
                client,
                &state_dir,
                project.as_deref(),
                default_proj.as_deref(),
                raw_target,
                attempt.as_deref(),
            )?;
            let submission = latest
                .submission_id
                .ok_or(ml_exp_client::Error::Observation(
                    "this Run is still being prepared, so it has no results yet",
                ))?;
            let val = if list {
                let mut listed = if collect {
                    wait_for_collection(&submission, timeout)?
                } else {
                    artifacts::wait_for_result_read(read_window, quiet || ctx.json, || {
                        artifacts::files(client, &submission, &health)
                    })?
                };
                if !globs.is_empty() {
                    if let Some(arr) = listed.get_mut("files").and_then(|v| v.as_array_mut()) {
                        arr.retain(|entry| {
                            let Some(raw_p) = entry.get("path").and_then(|v| v.as_str()) else {
                                return false;
                            };
                            let rel = raw_p.strip_prefix("outputs/").unwrap_or(raw_p);
                            let base = rel.rsplit('/').next().unwrap_or(rel);
                            globs.iter().any(|pat| {
                                presentation::glob_match(pat, rel)
                                    || (!pat.contains('/') && presentation::glob_match(pat, base))
                            })
                        });
                    }
                }
                listed
            } else if bare_collect {
                artifacts::observe(client, &submission, true, &health)?
            } else {
                if collect {
                    wait_for_collection(&submission, timeout)?;
                }
                if keep_state {
                    ml_exp_client::purge_state::set_keep_state_for_submission(
                        client,
                        &submission,
                        true,
                    )?;
                }
                let dest = match output.as_ref() {
                    Some(base) if multi => base.join(&latest.run_id),
                    Some(base) => base.clone(),
                    None => PathBuf::from("results").join(&latest.run_id),
                };
                let is_tar = dest
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("tar"));
                let mut downloaded = if is_tar {
                    artifacts::download(client, &submission, &dest, purge_server, &health)?
                } else if !globs.is_empty() {
                    artifacts::download_and_extract_filtered(
                        client,
                        &submission,
                        &dest,
                        &globs,
                        &health,
                    )?
                } else {
                    artifacts::download_and_extract(
                        client,
                        &submission,
                        &dest,
                        purge_server,
                        &health,
                    )?
                };
                if keep_state {
                    if let Some(obj) = downloaded.as_object_mut() {
                        obj.insert("keep_state".into(), serde_json::json!(true));
                    }
                }
                downloaded
            };
            collected.push((latest.project, latest.run_id, val));
        }
        let failed = collected
            .iter()
            .any(|(_, _, v)| v["collector"]["outcome"].is_string())
            .then(|| {
                ml_exp_client::Error::Submit(
                    "the collector job ended without publishing results".into(),
                )
            });
        let output = if ctx.json {
            if collected.len() == 1 {
                Output::Json(collected.remove(0).2)
            } else {
                let arr: Vec<_> = collected.into_iter().map(|(_, _, v)| v).collect();
                Output::Json(serde_json::json!({ "results": arr }))
            }
        } else if list {
            let blocks: Vec<String> = collected
                .iter()
                .map(|(p, r, v)| presentation::archive_file_list(p, r, v, true))
                .collect();
            Output::Text(blocks.join("\n\n"))
        } else if quiet || multi {
            let lines: Vec<String> = collected
                .iter()
                .map(|(_, r, v)| {
                    if let Some(dir) = v.get("extracted_dir").and_then(|x| x.as_str()) {
                        let count = v
                            .get("files_extracted")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(0);
                        format!("{r}: {count} files OK -> {dir}")
                    } else if let Some(arch) = v.get("local_archive").and_then(|x| x.as_str()) {
                        format!("{r}: verified -> {arch}")
                    } else {
                        let st = v
                            .get("status")
                            .and_then(|x| x.as_str())
                            .unwrap_or("collection requested");
                        if v["collector"]["outcome"].is_string() {
                            format!("{r}: {}", artifacts::collector_message(&v["collector"]))
                        } else if let Some(summary) = v.get("collector") {
                            format!("{r}: {st} ({})", artifacts::collector_message(summary))
                        } else {
                            format!("{r}: {st}")
                        }
                    }
                })
                .collect();
            Output::Text(lines.join("\n"))
        } else {
            let (p, r, v) = &collected[0];
            Output::Text(presentation::results(p, r, v))
        };
        finish(output, failed.map(Into::into))?
    })
}

//! Reclaim the state of ended Runs.
use super::*;

const FORCE_HINT: &str = "hint: use --discard (alias --force) for checkpoint_archive=off or other unsynced/unarchived state/; this immediately reclaims CPFS quota";

pub(crate) fn handle(ctx: &Context<'_>, command: PurgeArgs) -> CommandResult {
    let Context { client, config, .. } = *ctx;
    let PurgeArgs {
        runs,
        project,
        all_projects,
        attempt,
        usage,
        all,
        failed,
        cancelled,
        terminal,
        include_pinned,
        unpin,
        older_than,
        dry_run,
        unfinished,
        force,
    } = command;

    let default_proj = ctx.project();
    let state_dir = submissions_directory(config);
    client.health()?;
    let batch_filter = failed || cancelled || terminal || (unpin && runs.is_empty());
    Ok(if usage {
        let target_project = if all_projects {
            None
        } else {
            project.or_else(|| default_proj.clone())
        };
        let doc = ml_exp_client::purge_state::storage(client, target_project.as_deref(), !all)?;
        ctx.show(doc, |doc| {
            ml_exp_client::purge_state::render_storage(doc, all)
        })
    } else if batch_filter {
        let scope_project = if all_projects {
            None
        } else {
            // A broken ml-exp.toml must not widen the scope, so read it strictly here.
            let repo = ml_exp_client::repo_config::RepoConfig::discover(Path::new("."))?;
            Some(
                project
                    .or(repo.project)
                    .or(default_proj)
                    .ok_or("specify --project (or set project in ml-exp.toml / ml-exp config), or -A for every Project")?,
            )
        };
        let scope = scope_project.as_deref().map_or_else(
            || "all Projects".to_owned(),
            |project| format!("Project {project}"),
        );
        let inv = ml_exp_client::purge_state::storage(client, scope_project.as_deref(), true)?;
        let now_ts = time::OffsetDateTime::now_utc().unix_timestamp();
        let min_age = older_than.unwrap_or(0) as i64;
        let has_state_filter = failed || cancelled || terminal;
        let has_purge_mode = force || unfinished;
        let unpin_only = unpin && !has_purge_mode && !has_state_filter;
        let mut matched: Vec<(String, String, String, String, u64, bool)> = Vec::new();
        let mut skipped_pinned = 0usize;
        let mut skipped_active_deps = 0usize;
        let mut skipped_recent = 0usize;
        for entry in inv["attempts"].as_array().into_iter().flatten() {
            // Manual purge and unpin only address cloud Attempts.
            if entry["backend_kind"] == "slurm" {
                continue;
            }
            let storage_st = entry["state_storage"].as_str().unwrap_or("");
            if !matches!(storage_st, "LIVE" | "PURGE_PENDING") {
                continue;
            }
            let rstate = entry["run_state"].as_str().unwrap_or("");
            let is_any_terminal = matches!(
                rstate,
                "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED" | "SUCCEEDED"
            );
            let state_ok = ((unpin_only || terminal) && is_any_terminal)
                || (failed && rstate == "FAILED")
                || (cancelled && matches!(rstate, "CANCELLED" | "TIMEOUT" | "PREEMPTED"));
            if !state_ok {
                continue;
            }
            let has_active_deps = entry["active_dependents"]
                .as_array()
                .is_some_and(|arr| !arr.is_empty());
            if has_active_deps {
                skipped_active_deps += 1;
                continue;
            }
            let is_pinned = entry["keep_state"] == true;
            if unpin_only && !is_pinned {
                continue;
            }
            if is_pinned && !include_pinned && !unpin {
                skipped_pinned += 1;
                continue;
            }
            if min_age > 0 {
                let age_ok = entry["ended_at"]
                    .as_str()
                    .and_then(|s| {
                        time::OffsetDateTime::parse(
                            s,
                            &time::format_description::well_known::Rfc3339,
                        )
                        .ok()
                    })
                    .is_some_and(|t| now_ts.saturating_sub(t.unix_timestamp()) >= min_age);
                if !age_ok {
                    skipped_recent += 1;
                    continue;
                }
            }
            let p = entry["project"].as_str().unwrap_or("").to_owned();
            let r = entry["run_id"].as_str().unwrap_or("").to_owned();
            let a = entry["attempt_id"].as_str().unwrap_or("").to_owned();
            let bytes = entry["state_bytes"].as_u64().unwrap_or(0);
            if !p.is_empty() && !r.is_empty() && !a.is_empty() {
                matched.push((p, r, a, rstate.to_owned(), bytes, is_pinned));
            }
        }
        let total_bytes: u64 = matched.iter().map(|m| m.4).sum();
        let total_gib = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        if dry_run {
            if ctx.json {
                let arr: Vec<_> = matched
                    .iter()
                    .map(|(p, r, a, st, b, pinned)| {
                        serde_json::json!({
                            "project": p, "run_id": r, "attempt_id": a,
                            "run_state": st, "state_bytes": b, "keep_state": pinned,
                        })
                    })
                    .collect();
                Output::Json(serde_json::json!({
                    "dry_run": true,
                    "unpin_only": unpin_only,
                    "matched": arr,
                    "total_bytes": total_bytes,
                    "skipped_pinned": skipped_pinned,
                    "skipped_active_dependents": skipped_active_deps,
                    "skipped_recent": skipped_recent,
                }))
            } else {
                let action_word = if unpin_only { "unpin" } else { "purge" };
                let mut out = vec![format!(
                    "Dry-run in {scope}: {} run(s) eligible for {action_word} (~{total_gib:.2} GiB); skipped {} keep_state, {} active-mounted, {} newer than --older-than",
                    matched.len(),
                    skipped_pinned,
                    skipped_active_deps,
                    skipped_recent
                )];
                for (p, r, a, st, b, _) in &matched {
                    out.push(format!(
                        "  {p}/{r} ({a}) [{st}] {:.2} GiB",
                        *b as f64 / (1024.0 * 1024.0 * 1024.0)
                    ));
                }
                Output::Text(out.join("\n"))
            }
        } else if unpin && !force && !unfinished {
            let mut unpinned = Vec::with_capacity(matched.len());
            let mut error_list: Vec<(String, String, String, String)> = Vec::new();
            for (p, r, a, _, _, _) in &matched {
                match ml_exp_client::purge_state::set_keep_state(client, p, r, Some(a), false) {
                    Ok(val) => unpinned.push((p.clone(), r.clone(), val)),
                    Err(err) => error_list.push((p.clone(), r.clone(), a.clone(), err.to_string())),
                }
            }
            if ctx.json {
                let arr: Vec<_> = unpinned.into_iter().map(|(_, _, v)| v).collect();
                let errs: Vec<_> = error_list
                    .into_iter()
                    .map(|(p, r, a, e)| {
                        serde_json::json!({
                            "project": p, "run_id": r, "attempt_id": a, "error": e,
                        })
                    })
                    .collect();
                Output::Json(serde_json::json!({
                    "unpinned": arr,
                    "errors": errs,
                    "total_bytes": total_bytes,
                    "skipped_active_dependents": skipped_active_deps,
                    "skipped_recent": skipped_recent,
                }))
            } else {
                Output::Text(format!(
                    "Unpinned {} run(s) in {scope} (~{total_gib:.2} GiB eligible for automatic archive-verified purge; skipped {} active-mounted, {} errors).",
                    unpinned.len(),
                    skipped_active_deps,
                    error_list.len()
                ))
            }
        } else {
            let mut results_list = Vec::with_capacity(matched.len());
            let mut error_list: Vec<(String, String, String, String)> = Vec::new();
            for (p, r, a, _, _, is_pinned) in &matched {
                if *is_pinned && (unpin || include_pinned) {
                    let _ =
                        ml_exp_client::purge_state::set_keep_state(client, p, r, Some(a), false);
                }
                match ml_exp_client::purge_state::purge_auto(
                    client,
                    p,
                    r,
                    Some(a),
                    unfinished || !force,
                    force,
                ) {
                    Ok(val) => results_list.push((p.clone(), r.clone(), val)),
                    Err(err) => error_list.push((p.clone(), r.clone(), a.clone(), err.to_string())),
                }
            }
            if ctx.json {
                let arr: Vec<_> = results_list.into_iter().map(|(_, _, v)| v).collect();
                let errs: Vec<_> = error_list
                    .into_iter()
                    .map(|(p, r, a, e)| {
                        serde_json::json!({
                            "project": p,
                            "run_id": r,
                            "attempt_id": a,
                            "error": e,
                        })
                    })
                    .collect();
                Output::Json(serde_json::json!({
                    "purges": arr,
                    "errors": errs,
                    "total_bytes": total_bytes,
                    "skipped_pinned": skipped_pinned,
                    "skipped_recent": skipped_recent,
                }))
            } else if results_list.is_empty() && error_list.is_empty() {
                Output::Text(format!(
                    "No eligible runs to purge in {scope} (skipped {skipped_pinned} keep_state, {skipped_recent} newer than --older-than)."
                ))
            } else {
                let mut requested = 0usize;
                let mut blocked = 0usize;
                let mut out_lines = Vec::new();
                for (p, r, v) in &results_list {
                    let status = v["status"].as_str().unwrap_or("REQUESTED");
                    if status == "BLOCKED" {
                        blocked += 1;
                        let codes: Vec<&str> = v["blocked_by"]
                            .as_array()
                            .map(|b| b.iter().filter_map(|x| x.as_str()).collect())
                            .unwrap_or_default();
                        out_lines.push(format!("{p}/{r}: BLOCKED ({})", codes.join(", ")));
                    } else {
                        requested += 1;
                    }
                }
                for (p, r, a, err_msg) in &error_list {
                    out_lines.push(format!("{p}/{r} ({a}): SKIPPED ({err_msg})"));
                }
                let err_note = if error_list.is_empty() {
                    String::new()
                } else {
                    format!(", {} skipped on error", error_list.len())
                };
                out_lines.insert(
                                    0,
                                    format!(
                                        "Batch purge in {scope}: {requested} requested, {blocked} blocked{err_note} (~{total_gib:.2} GiB matched; skipped {skipped_pinned} keep_state, {skipped_recent} recent)"
                                    ),
                                );
                if blocked > 0 && !force {
                    out_lines.push(FORCE_HINT.into());
                }
                Output::Text(out_lines.join("\n"))
            }
        }
    } else if unpin && !force && !unfinished {
        let single_target = runs.len() == 1;
        let mut unpinned = Vec::with_capacity(runs.len());
        let mut multi_errors: Vec<(String, String)> = Vec::new();
        for raw in &runs {
            let (inline_p, r_name) =
                ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
            let proj = inline_p
                .or(default_proj.as_deref())
                .map(str::to_owned)
                .or_else(|| {
                    ml_exp_client::submit::latest(&state_dir)
                        .ok()
                        .map(|l| l.project)
                })
                .ok_or("pass --project or set `project` in ml-exp.toml")?;
            match ml_exp_client::purge_state::set_keep_state(
                client,
                &proj,
                r_name,
                attempt.as_deref(),
                false,
            ) {
                Ok(val) => unpinned.push((proj, r_name.to_owned(), val)),
                Err(err) if single_target => return Err(err.into()),
                Err(err) => {
                    multi_errors.push((format!("{proj}/{r_name}"), err.to_string()));
                }
            }
        }
        if ctx.json {
            if unpinned.len() == 1 && multi_errors.is_empty() {
                Output::Json(unpinned.remove(0).2)
            } else {
                let arr: Vec<_> = unpinned.into_iter().map(|(_, _, v)| v).collect();
                let errs: Vec<_> = multi_errors
                    .into_iter()
                    .map(|(t, e)| serde_json::json!({"target": t, "error": e}))
                    .collect();
                Output::Json(serde_json::json!({ "unpinned": arr, "errors": errs }))
            }
        } else {
            let mut lines: Vec<String> = unpinned
                .iter()
                .map(|(p, r, _)| format!("{p}/{r}: unpinned (keep_state = false)"))
                .collect();
            for (t, e) in &multi_errors {
                lines.push(format!("{t}: SKIPPED ({e})"));
            }
            Output::Text(lines.join("\n"))
        }
    } else {
        let single_target = runs.len() == 1;
        let mut results_list = Vec::with_capacity(runs.len());
        let mut multi_errors: Vec<(String, String)> = Vec::new();
        for raw in &runs {
            let (inline_p, r_name) =
                ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
            let proj = inline_p
                .or(default_proj.as_deref())
                .map(str::to_owned)
                .or_else(|| {
                    ml_exp_client::submit::latest(&state_dir)
                        .ok()
                        .map(|l| l.project)
                })
                .ok_or("pass --project or set `project` in ml-exp.toml")?;
            if unpin {
                let _ = ml_exp_client::purge_state::set_keep_state(
                    client,
                    &proj,
                    r_name,
                    attempt.as_deref(),
                    false,
                );
            }
            match ml_exp_client::purge_state::purge_auto(
                client,
                &proj,
                r_name,
                attempt.as_deref(),
                unfinished,
                force,
            ) {
                Ok(val) => results_list.push((proj, r_name.to_owned(), val)),
                Err(err) if single_target => return Err(err.into()),
                Err(err) => {
                    multi_errors.push((format!("{proj}/{r_name}"), err.to_string()));
                }
            }
        }
        if ctx.json {
            if results_list.len() == 1 && multi_errors.is_empty() {
                Output::Json(results_list.remove(0).2)
            } else {
                let arr: Vec<_> = results_list.into_iter().map(|(_, _, v)| v).collect();
                let errs: Vec<_> = multi_errors
                    .into_iter()
                    .map(|(t, e)| serde_json::json!({"target": t, "error": e}))
                    .collect();
                Output::Json(serde_json::json!({ "purges": arr, "errors": errs }))
            }
        } else {
            let mut any_force_hint = false;
            let mut lines: Vec<String> = results_list
                .iter()
                .map(|(p, r, v)| {
                    let status = v["status"].as_str().unwrap_or("REQUESTED");
                    let codes: Vec<&str> = v["blocked_by"]
                        .as_array()
                        .map(|b| b.iter().filter_map(|x| x.as_str()).collect())
                        .unwrap_or_default();
                    if !force
                        && status == "BLOCKED"
                        && !codes.contains(&"ATTEMPT_NOT_TERMINAL")
                        && !codes.contains(&"SYNC_IN_PROGRESS")
                        && !codes.contains(&"MOUNTED_BY_ACTIVE_RUN")
                        && !codes.is_empty()
                    {
                        any_force_hint = true;
                    }
                    let dependents: Vec<&str> = v["active_dependents"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                        .unwrap_or_default();
                    let dep_note = if dependents.is_empty() {
                        String::new()
                    } else {
                        format!("; active dependents: {}", dependents.join(", "))
                    };
                    let blocked = if codes.is_empty() {
                        String::new()
                    } else {
                        format!(" (blocked by: {}{dep_note})", codes.join(", "))
                    };
                    format!("{p}/{r}: state/ purge {status}{blocked}")
                })
                .collect();
            for (target_name, err_msg) in &multi_errors {
                lines.push(format!("{target_name}: SKIPPED ({err_msg})"));
            }
            let mut text = lines.join("\n");
            if any_force_hint {
                text.push('\n');
                text.push_str(FORCE_HINT);
            }
            Output::Text(text)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::FORCE_HINT;

    #[test]
    fn force_hint_names_archive_off_and_alias() {
        assert!(FORCE_HINT.contains("checkpoint_archive=off"));
        assert!(FORCE_HINT.contains("--discard (alias --force)"));
    }
}

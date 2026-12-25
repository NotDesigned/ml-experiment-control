//! Run a diagnostic command.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: ExecArgs) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
    let ExecArgs {
        executor,
        project,
        mount_runs,
        shared_data,
        script,
        with_code,
        exclude,
        gpus,
        cpus,
        memory,
        time,
        image,
        env,
        detach,
        cancel,
        command,
    } = command;
    if let Some(exec_id) = cancel {
        return Ok(ctx.show(client.cancel_exec(&exec_id)?, |value| {
            let state = value["state"].as_str().unwrap_or("UNKNOWN");
            format!("exec {exec_id}: stop requested (state {state})")
        }));
    }

    let inferred_mount_proj = mount_runs.iter().find_map(|raw| {
        let rhs = raw.split_once('=').map_or(raw.as_str(), |(_, r)| r);
        rhs.split_once('/').map(|(p, _)| p.to_owned())
    });
    let mut resolved_project = project
        .or_else(|| ctx.repo.project.clone())
        .or_else(|| settings.project.clone())
        .or(inferred_mount_proj);
    let resolved_executor = executor
        .or_else(|| ctx.repo.executor.clone())
        .or_else(|| settings.executor.clone());
    let script_text = match script {
        Some(path) => Some(std::fs::read_to_string(&path).map_err(|e| {
            ml_exp_client::Error::Submit(format!("failed to read --script {}: {e}", path.display()))
        })?),
        None => None,
    };
    if command.is_empty() && script_text.is_none() {
        return Err(ml_exp_client::Error::Submit(
            "specify a command after `--` or pass `--script <file>`".into(),
        )
        .into());
    }
    let code_source_id = if let Some(code_dir) = with_code {
        let health = client.health()?;
        let proj_for_code = resolved_project
            .clone()
            .unwrap_or_else(|| "ephemeral".to_owned());
        ml_exp_client::projects::ensure_exec_project(client, &proj_for_code, &health)?;
        let mut merged_excludes = ctx.repo.exclude.clone();
        for p in exclude {
            if !merged_excludes.contains(&p) {
                merged_excludes.push(p);
            }
        }
        let (sid, reused, archive) = ml_exp_client::sources::ensure_published_directory(
            client,
            &proj_for_code,
            &code_dir,
            &merged_excludes,
            &health,
        )?;
        if !ctx.json {
            if let Some(warn) =
                archive.large_bundle_warning(ml_exp_client::sources::LARGE_BUNDLE_WARN_BYTES)
            {
                eprintln!("[ml-exp exec] WARNING: {warn}");
            }
            if reused {
                eprintln!(
                    "[ml-exp exec] Code: reused existing {} (0 B uploaded, {} files)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len()
                );
            } else {
                eprintln!(
                    "[ml-exp exec] Code: uploaded {} ({} files, {:.2} MiB)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len(),
                    archive.bytes as f64 / (1024.0 * 1024.0)
                );
            }
        }
        resolved_project = Some(proj_for_code);
        Some(sid)
    } else {
        None
    };
    let env_map: serde_json::Map<String, serde_json::Value> = env
        .into_iter()
        .map(|(k, v)| (k, serde_json::Value::String(v)))
        .collect();
    let mut body = serde_json::json!({
        "executor": resolved_executor,
        "project": resolved_project,
        "mount_runs": mount_runs,
        "command": command,
        "script": script_text,
        "gpus": gpus,
        "cpus": cpus,
        "memory_gb": memory,
        "max_time_seconds": time,
        "image": image,
        "env": env_map,
        "code_source_id": code_source_id,
    });
    // Absent unless used, because an older server refuses a field that it does not know.
    if !shared_data.is_empty() {
        body["shared_data"] = serde_json::json!(shared_data);
    }
    let mut doc = client.start_exec(&body)?;
    let exec_id = doc["exec_id"].as_str().unwrap_or("").to_owned();
    let kind = doc["kind"].as_str().unwrap_or("pai-dlc").to_owned();
    let mut printed_lines = 0usize;
    let emit_new_lines = |d: &serde_json::Value, printed: &mut usize, json_mode: bool| {
        if json_mode {
            return;
        }
        if let Some(arr) = d.get("logs").and_then(|v| v.as_array()) {
            for line in arr.iter().skip(*printed) {
                if let Some(s) = line.as_str() {
                    println!("{s}");
                }
            }
            *printed = arr.len();
        }
    };
    if !ctx.json {
        let ex_name = doc["executor"].as_str().unwrap_or("?");
        let jid = doc["job_id"]
            .as_str()
            .map(|j| format!(" ({j})"))
            .unwrap_or_default();
        eprintln!("[ml-exp exec] {exec_id} on {ex_name}{jid} ({kind})");
    }
    emit_new_lines(&doc, &mut printed_lines, ctx.json);
    let is_terminal = |s: &str| {
        matches!(
            s,
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
        )
    };
    if !detach
        && matches!(kind.as_str(), "pai-dlc" | "agent")
        && !is_terminal(doc["state"].as_str().unwrap_or(""))
    {
        let poll_interval = if kind == "agent" {
            std::time::Duration::from_millis(500)
        } else {
            std::time::Duration::from_secs(2)
        };
        let deadline =
            std::time::Instant::now() + std::time::Duration::from_secs(time.saturating_add(120));
        while std::time::Instant::now() < deadline {
            std::thread::sleep(poll_interval);
            doc = client.get(&format!("/api/exec/{exec_id}?lines=4000"))?;
            emit_new_lines(&doc, &mut printed_lines, ctx.json);
            if is_terminal(doc["state"].as_str().unwrap_or("")) {
                break;
            }
        }
        if let Some(error) = client.abandon_exec(&doc) {
            return Err(error.into());
        }
    }
    Ok(if ctx.json {
        Output::Json(doc)
    } else {
        let state = doc["state"].as_str().unwrap_or("UNKNOWN");
        let exit_code = doc["exit_code"].as_i64();
        if !detach {
            eprintln!(
                "[ml-exp exec] finished state={state} exit_code={}",
                exit_code
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "?".into())
            );
        }
        if let Some(code) = exit_code.filter(|&c| c != 0) {
            return Err(ml_exp_client::Error::Submit(format!(
                "ephemeral exec {exec_id} exited with code {code} ({state})"
            ))
            .into());
        }
        Output::Text(String::new())
    })
}

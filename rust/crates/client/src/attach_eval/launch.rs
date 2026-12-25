//! Launch or import an evaluation and post its derived metrics.
use super::*;

/// Whether the executor lists every one of these datasets.
fn offers(executors: &Value, executor: &str, names: &[Value]) -> bool {
    let rows = executors["executors"].as_array().into_iter().flatten();
    let listed: Vec<&Value> = rows
        .filter(|row| row["executor_id"] == executor)
        .filter_map(|row| row["capabilities"]["shared_datasets"].as_array())
        .flatten()
        .map(|dataset| &dataset["name"])
        .collect();
    names.iter().all(|name| listed.contains(&name))
}

pub fn execute(client: &Client, opts: AttachEvalOptions) -> Result<Value, Error> {
    if opts.metrics_file.is_none() && opts.command.is_empty() {
        return Err(Error::Submit(
            "specify an evaluation command after `--` (`ml-exp attach-eval <RUN> -- python ...`) \
             or pass `--metrics-file <eval_results.json>`"
                .into(),
        ));
    }

    let health = client.health()?;
    let sel = Selection {
        project: Some(&opts.project),
        run: Some(&opts.run_id),
        attempt: opts.attempt_id.as_deref(),
    };
    let run_status = status::observe(client, &health, None, sel, false)?;
    let state = run_status["scheduler"]["state"]
        .as_str()
        .unwrap_or("UNKNOWN");
    if !matches!(
        state,
        "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
    ) {
        return Err(Error::Submit(format!(
            "Run '{}/{}' is currently {state}; wait until the training Attempt ends before attaching post-hoc evaluation metrics",
            opts.project, opts.run_id
        )));
    }
    let attempt_id = opts
        .attempt_id
        .clone()
        .or_else(|| run_status["attempt_id"].as_str().map(str::to_owned))
        .ok_or(Error::Observation("target Run has no Attempt"))?;
    let run_executor = run_status["scheduler"]["backend"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let resolved_executor = opts.executor.clone().or(run_executor.clone());
    let frozen_code_source = run_status
        .pointer("/identity/code_source_id")
        .and_then(Value::as_str)
        .or_else(|| {
            run_status
                .pointer("/identity/environment_source_id")
                .and_then(Value::as_str)
        })
        .filter(|s| s.starts_with("source."))
        .map(str::to_owned);
    let status_step = run_status
        .pointer("/model/step")
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)));

    let (training_names, history_step) =
        fetch_existing_training_metrics_and_step(client, &opts.project, &opts.run_id, &attempt_id);
    let effective_step = opts.step_override.or(status_step).or(history_step);

    // Mode A: Direct local `--metrics-file` ingestion without launching a remote job.
    if let Some(ref local_file) = opts.metrics_file {
        let raw_objs = parse_local_metrics_file(local_file)?;
        let (jsonl, summary) = normalize_eval_objects_to_derived_jsonl(
            &raw_objs,
            &opts.metric_prefix,
            effective_step,
            &training_names,
        )?;
        if opts.dry_run {
            return Ok(json!({
                "dry_run": true,
                "mode": "metrics_file",
                "project": opts.project,
                "run_id": opts.run_id,
                "attempt_id": attempt_id,
                "step": effective_step,
                "metrics_count": summary.len(),
                "metrics": summary.iter().map(|(k, v, s)| json!({"name": k, "value": v, "step": s})).collect::<Vec<_>>(),
            }));
        }
        return post_derived_jsonl(
            client,
            &opts.project,
            &opts.run_id,
            &attempt_id,
            &jsonl,
            &summary,
            None,
        );
    }

    // Mode B: Execute evaluation command mounting `<RUN>`'s `state/` & checkpoint, then attach metrics.
    let Some(target_executor) = resolved_executor else {
        return Err(Error::Submit(
            "could not infer target executor from Run; pass `--executor <NAME>`".into(),
        ));
    };
    let code_source_id = if opts.no_code {
        None
    } else if let Some(ref code_dir) = opts.with_code {
        if client
            .get(&format!(
                "/api/projects/{}",
                observation::segment(&opts.project)?
            ))
            .is_err()
        {
            let create = projects::plan(projects::Command::Create {
                project: &opts.project,
                title: None,
            })?;
            let _ = projects::execute(client, &create, &health);
        }
        let (sid, reused, archive) = sources::ensure_published_directory(
            client,
            &opts.project,
            code_dir,
            &opts.exclude,
            &health,
        )?;
        if !opts.json_mode {
            if let Some(warn) = archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES) {
                eprintln!("[attach-eval] WARNING: {warn}");
            }
            if reused {
                eprintln!(
                    "[attach-eval] Code: reused existing {} (0 B uploaded, {} files)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len()
                );
            } else {
                eprintln!(
                    "[attach-eval] Code: uploaded {} ({} files, {:.2} MiB)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len(),
                    archive.bytes as f64 / (1024.0 * 1024.0)
                );
            }
        }
        Some(sid)
    } else {
        frozen_code_source
    };

    if opts.dry_run {
        return Ok(json!({
            "dry_run": true,
            "mode": "remote_eval",
            "project": opts.project,
            "run_id": opts.run_id,
            "attempt_id": attempt_id,
            "executor": target_executor,
            "gpus": opts.gpus,
            "allocation": opts.allocation,
            "cpus": opts.cpus,
            "memory_gb": opts.memory_gb,
            "max_time_seconds": opts.time_seconds,
            "code_source_id": code_source_id,
            "checkpoint_hint": opts.checkpoint,
            "step": effective_step,
            "command": opts.command,
        }));
    }

    let mut env_map: Map<String, Value> = opts
        .env
        .into_iter()
        .map(|(k, v)| (k, Value::String(v)))
        .collect();
    let argv_json = serde_json::to_string(&opts.command).map_err(|_| Error::Response)?;
    env_map.insert(
        "ML_EXP_ATTACH_EVAL_ARGV_JSON".into(),
        Value::String(argv_json),
    );
    env_map.insert(
        "ML_EXP_ATTACH_EVAL_RUN".into(),
        Value::String(opts.run_id.clone()),
    );
    env_map.insert(
        "ML_EXP_ATTACH_EVAL_ATTEMPT".into(),
        Value::String(attempt_id.clone()),
    );
    if let Some(ref ckpt) = opts.checkpoint {
        env_map.insert(
            "ML_EXP_ATTACH_EVAL_CKPT_HINT".into(),
            Value::String(ckpt.clone()),
        );
    }

    let mut exec_body = json!({
        "executor": target_executor,
        "project": opts.project,
        "mount_runs": [format!("{}/{}", opts.project, opts.run_id)],
        "command": [],
        "script": build_attach_eval_python_wrapper(),
        "gpus": opts.gpus,
        "allocation": opts.allocation,
        "cpus": opts.cpus,
        "memory_gb": opts.memory_gb,
        "max_time_seconds": opts.time_seconds,
        "env": env_map,
        "code_source_id": code_source_id,
    });
    // CPFS is there in every job. An OSS directory is only where a job mounts it.
    if let Some(mounted) = run_status["identity"]["oss_datasets"].as_array() {
        if run_executor.as_ref() == Some(&target_executor)
            || offers(&client.get("/api/executors")?, &target_executor, mounted)
        {
            exec_body["shared_data"] = json!(mounted);
        } else {
            eprintln!(
                "[attach-eval] WARNING: {target_executor} cannot mount the OSS directories of this Run, so /mnt/oss is missing in this evaluation"
            );
        }
    }

    let mut doc = client.start_exec(&exec_body)?;
    let exec_id = doc["exec_id"].as_str().unwrap_or("").to_owned();
    let kind = doc["kind"].as_str().unwrap_or("pai-dlc").to_owned();
    if !opts.json_mode {
        let jid = doc["job_id"]
            .as_str()
            .map(|j| format!(" ({j})"))
            .unwrap_or_default();
        eprintln!(
            "[attach-eval] launched {exec_id} on {target_executor}{jid} ({kind}, gpus={}, mount={}/{})",
            opts.gpus, opts.project, opts.run_id
        );
    }

    let mut printed_lines = 0usize;
    let mut captured_json: Option<String> = None;
    let mut consume_logs = |d: &Value| {
        if let Some(arr) = d.get("logs").and_then(Value::as_array) {
            for line in arr.iter().skip(printed_lines) {
                if let Some(s) = line.as_str() {
                    if let Some(rest) = s.strip_prefix(ATTACH_EVAL_JSON_MARKER) {
                        captured_json = Some(rest.trim().to_owned());
                    } else if !opts.json_mode {
                        println!("{s}");
                    }
                }
            }
            printed_lines = arr.len();
        }
    };
    consume_logs(&doc);

    let is_terminal = |s: &str| {
        matches!(
            s,
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
        )
    };
    if matches!(kind.as_str(), "pai-dlc" | "agent")
        && !is_terminal(doc["state"].as_str().unwrap_or(""))
    {
        let poll_interval = if kind == "agent" {
            std::time::Duration::from_millis(600)
        } else {
            std::time::Duration::from_secs(2)
        };
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_secs(opts.time_seconds.saturating_add(180));
        let mut transient_errs = 0u32;
        while std::time::Instant::now() < deadline {
            std::thread::sleep(poll_interval);
            match client.get(&format!("/api/exec/{exec_id}?lines=4000")) {
                Ok(next_doc) => {
                    transient_errs = 0;
                    doc = next_doc;
                }
                Err(err)
                    if crate::transport::is_transient_poll_error(&err) && transient_errs < 8 =>
                {
                    transient_errs += 1;
                    std::thread::sleep(std::time::Duration::from_secs(
                        u64::from(transient_errs).min(8),
                    ));
                    continue;
                }
                Err(err) => return Err(err),
            }
            consume_logs(&doc);
            if is_terminal(doc["state"].as_str().unwrap_or("")) {
                break;
            }
        }
        if let Some(error) = client.abandon_exec(&doc) {
            return Err(error);
        }
    }

    let exec_state = doc["state"].as_str().unwrap_or("UNKNOWN");
    let exit_code = doc["exit_code"].as_i64().unwrap_or(1);
    if exec_state != "SUCCEEDED" || exit_code != 0 {
        return Err(Error::Submit(format!(
            "attach-eval job {exec_id} finished with state={exec_state} exit_code={exit_code}; no metrics were attached to {}/{}",
            opts.project, opts.run_id
        )));
    }

    let raw_payload = captured_json.ok_or_else(|| {
        Error::Submit(
            "attach-eval job exited 0, but evaluation wrapper payload marker was missing from logs"
                .into(),
        )
    })?;
    let raw_objs: Vec<Value> = serde_json::from_str(&raw_payload).map_err(|_| Error::Response)?;
    let (jsonl, summary) = normalize_eval_objects_to_derived_jsonl(
        &raw_objs,
        &opts.metric_prefix,
        effective_step,
        &training_names,
    )?;

    post_derived_jsonl(
        client,
        &opts.project,
        &opts.run_id,
        &attempt_id,
        &jsonl,
        &summary,
        Some(&exec_id),
    )
}

pub(super) fn post_derived_jsonl(
    client: &Client,
    project: &str,
    run_id: &str,
    attempt_id: &str,
    jsonl: &str,
    summary: &[EvalMetricRow],
    exec_id: Option<&str>,
) -> Result<Value, Error> {
    let confirmation = format!("APPEND {project}/{run_id}/{attempt_id}");
    let path = format!(
        "/api/runs/{}/{}/attempts/{}/derived-metrics",
        observation::segment(project)?,
        observation::segment(run_id)?,
        observation::segment(attempt_id)?,
    );
    let sha256 = format!("{:x}", Sha256::digest(jsonl.as_bytes()));
    let resp = client.post(
        &path,
        &json!({
            "sha256": sha256,
            "records": jsonl,
            "confirmation": confirmation,
        }),
    )?;
    let mut metrics_map = Map::new();
    for (name, val, _) in summary {
        metrics_map.insert(name.clone(), json!(val));
    }
    let step_used = summary.first().and_then(|(_, _, s)| *s);
    Ok(json!({
        "project": project,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "exec_id": exec_id,
        "step": step_used,
        "attached_count": summary.len(),
        "attached_metrics": metrics_map,
        "batch": resp["batch"],
        "wandb": resp["wandb"],
    }))
}

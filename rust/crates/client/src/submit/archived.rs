//! Submit with a packed source archive.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_with_archive(
    client: &Client,
    spec: &Spec,
    dockerfile: Option<String>,
    prebuilt: Option<(String, String)>,
    catalog: Option<&[Value]>,
    archive: sources::PreparedArchive,
    health: &Value,
    state_directory: &Path,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    validate_environment(spec)?;
    if prebuilt.is_none() && !archive.paths.iter().any(|path| *path == spec.dockerfile) {
        return Err(Error::Submit(format!(
            "{} is not among the files to upload; it must be inside the directory, \
             and not ignored by .gitignore",
            spec.dockerfile
        )));
    }
    if login_shell_resets_path(spec) {
        (hooks.progress)(
            "WARNING: a login shell (`-l`) reads /etc/profile, which can replace the PATH from `path_prepend` or `--env PATH`. Use `bash -c` to keep it.",
        );
    }
    if spec.gpus > 1 && !spec.extra.contains_key("stall_timeout_seconds") {
        (hooks.progress)(
            "Tip: consider --stall-timeout for multi-GPU training if one rank stops making progress.",
        );
    }
    // Pre-submit storage & gateway health check (fast cached capacity read; 0 provider calls).
    let has_capacity = crate::session::offers(health, "backend-capacity.v1");
    if has_capacity {
        if let Ok(cap_doc) = client.get(&format!("/api/backends/{}/capacity", spec.executor)) {
            if std::env::var("ML_EXP_ALLOW_OFFLINE").as_deref() != Ok("1")
                && cap_doc.pointer("/data/agent/autoscale_ready") != Some(&json!(true))
                && (cap_doc["status"].as_str() == Some("OFFLINE")
                    || cap_doc["diagnostic"].as_str() == Some("BACKEND_OFFLINE"))
            {
                let err = cap_doc
                    .pointer("/gateway_health/last_error")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|e| format!(" ({e})"))
                    .unwrap_or_default();
                return Err(Error::Submit(format!(
                    "executor '{}' is currently OFFLINE (gateway unreachable{err}) — pick an online executor via `--executor` or check `ml-exp backend --refresh {}` (set ML_EXP_ALLOW_OFFLINE=1 to override)",
                    spec.executor, spec.executor
                )));
            }
            if std::env::var("ML_EXP_ALLOW_LOW_STORAGE").as_deref() != Ok("1") {
                for warning in shared_storage_warnings(&cap_doc) {
                    (hooks.progress)(&format!("WARNING: {} {warning}", spec.executor));
                }
                if let Some(avail) = cap_doc
                    .pointer("/data/storage/fs_avail_bytes")
                    .and_then(Value::as_u64)
                {
                    const GIB: u64 = 1024 * 1024 * 1024;
                    let is_agent =
                        cap_doc.pointer("/data/kind").and_then(Value::as_str) == Some("agent");
                    let (fail_gib, warn_gib) = if is_agent { (5, 20) } else { (50, 200) };
                    let avail_gib = avail as f64 / GIB as f64;
                    if avail < fail_gib * GIB {
                        return Err(Error::Submit(format!(
                            "storage critically low on {} ({avail_gib:.1} GiB free) — package_publication is likely to fail with ENOSPC; run `ml-exp purge --failed --older-than 1d` or `ml-exp storage` first (set ML_EXP_ALLOW_LOW_STORAGE=1 to override)",
                            spec.executor
                        )));
                    } else if avail < warn_gib * GIB {
                        (hooks.progress)(&format!(
                            "WARNING: {} storage low ({avail_gib:.1} GiB free); consider `ml-exp purge --failed --older-than 1d`",
                            spec.executor
                        ));
                    }
                }
            }
        }
    }
    let name = spec
        .directory
        .canonicalize()
        .ok()
        .and_then(|path| path.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let identity = match (&prebuilt, &dockerfile) {
        (Some((runtime_id, image)), _) => {
            identify_prebuilt(spec, &archive.content_sha256, runtime_id, image, &name)?
        }
        (None, Some(df)) => identify(spec, &archive.content_sha256, df, &name)?,
        (None, None) => return Err(Error::Response),
    };
    ml_exp_io::create_private_dir(state_directory).map_err(|_| Error::Config)?;
    // The identity leaves the server out, and this state file belongs to one server.
    let server = canonical::digest(&json!(client.base_url())).map_err(|_| Error::Response)?;
    let state = state_directory.join(format!("{}-{}.json", identity.preparation_id, &server[..8]));
    let can_create_project = crate::session::offers(health, "project-creation.v1");
    let new_project = if can_create_project {
        let listed = client.get("/api/projects")?;
        !listed
            .as_array()
            .ok_or(Error::Response)?
            .iter()
            .any(|row| row["project"].as_str() == Some(spec.project.as_str()))
    } else {
        false
    };
    let saved = if new_project {
        None
    } else {
        let path = format!(
            "/api/projects/{}/experiment-preparations/{}",
            spec.project, identity.preparation_id
        );
        match client.get(&path) {
            Ok(view) => Some(view),
            Err(Error::Http(failure)) if failure.status == 404 => None,
            Err(error) => return Err(error),
        }
    };
    if let Some(view) = saved.as_ref().filter(|v| v["status"] == "ABANDONED") {
        return Err(Error::Submit(
            ml_exp_core::preparation::classify_pending(view, None).note,
        ));
    }
    // Before anything about today's executors can refuse: a job that exists stays reachable.
    if let Some(id) = saved
        .as_ref()
        .and_then(|view| view["submission"]["submission_id"].as_str())
    {
        let current = show(client, id, health)?;
        if may_exist(&current["status"]) || submissions::dispatch_phase(&current).is_some() {
            // A later `retry` of this Run stays its record; this must not move it back.
            let known = latest(&run_records(
                state_directory,
                &spec.project,
                &identity.run_id,
            ))
            .ok()
            .or_else(|| {
                latest(state_directory)
                    .ok()
                    .filter(|newest| newest.run_id == identity.run_id)
            })
            .filter(|record| record.submission_id.is_some());
            remember(
                state_directory,
                &known.unwrap_or_else(|| latest_for(spec, &identity.run_id, Some(id), false)),
            );
            let current = observe(client, id, current, health)?;
            let current = watch(
                client,
                &spec.project,
                &identity.run_id,
                id,
                saved
                    .as_ref()
                    .and_then(|view| view["frozen"]["allocation"].as_str()),
                current,
                health,
                &mut hooks,
            );
            return Ok(outcome(
                spec,
                (&identity.run_id, &identity.preparation_id),
                &state,
                &current,
                true,
            ));
        }
    }
    let (plan, delivery) = match &saved {
        Some(view) => {
            let plan = frozen(identity, view)?;
            validate_saved_glob(spec, &plan.executor, catalog)?;
            let has_resume = spec.extra.contains_key("resume_from")
                || spec.extra.contains_key("resume_state_from");
            if !spec.shared_datasets.is_empty() || has_resume {
                let executor = validate_saved_executor_inputs(spec, &plan.executor, catalog)?;
                if has_resume {
                    preflight_resume_check(
                        client,
                        spec,
                        &plan.executor,
                        executor,
                        catalog.unwrap_or(&[]),
                        &mut Vec::new(),
                    )?;
                }
            }
            (
                plan,
                Delivery {
                    environment: None,
                    line: saved_environment(view, archive.paths.len()),
                },
            )
        }
        None => {
            let executors = client.get("/api/executors")?;
            let rows = executors["executors"]
                .as_array()
                .ok_or(Error::Response)?
                .as_slice();
            let executor = choose(spec, rows)?;
            validate_executor_inputs(
                spec,
                executor["executor_id"].as_str().unwrap_or(&spec.executor),
                executor,
            )?;
            let plan = resolve(spec, identity, executor)?;
            crate::datasets::validate_submit_datasets(
                client,
                &spec.project,
                &plan.executor,
                &spec.data,
                health,
            )?;
            preflight_resume_check(
                client,
                spec,
                &plan.executor,
                executor,
                rows,
                &mut Vec::new(),
            )?;
            if executor["enabled"] != true || executor["run_creation"] != true {
                return Err(Error::Submit(format!(
                    "{} is not accepting new Runs",
                    plan.executor
                )));
            }
            if std::env::var("ML_EXP_ALLOW_OFFLINE").as_deref() != Ok("1") {
                if let Some(msg) = executor_offline_reason(&plan.executor, executor) {
                    return Err(Error::Submit(msg));
                }
            }
            let delivery = if plan.prebuilt_runtime_id.is_some() {
                Delivery {
                    environment: None,
                    line: format!(
                        "prebuilt image; {} code files delivered directly",
                        archive.paths.len()
                    ),
                }
            } else {
                deliver(
                    client,
                    spec,
                    &plan,
                    dockerfile.as_deref().unwrap_or_default(),
                    &archive,
                    executor,
                    !new_project,
                )?
            };
            (plan, delivery)
        }
    };
    if health["scheduler_mutations"] != true {
        return Err(Error::Observation(
            "the server does not allow submissions right now; nothing was sent",
        ));
    }
    let hint = catalog
        .and_then(|rows| rows.iter().find(|e| e["executor_id"] == plan.executor))
        .and_then(|e| backfill_hint(spec.walltime_seconds, e));
    if let Some(message) = &hint {
        (hooks.progress)(message);
    }
    let mut question = summary(spec, &plan, archive.paths.len(), &delivery.line);
    if new_project {
        if let Some((first, rest)) = question.split_once('\n') {
            question = format!(
                "{first}\n  project   {} (new project)\n{rest}",
                spec.project
            );
        }
    }
    if !(hooks.confirm)(&question)? {
        return Err(Error::Observation("not submitted; nothing was sent"));
    }
    if new_project {
        (hooks.progress)(&format!("creating project {}", spec.project));
        let create = crate::projects::plan(crate::projects::Command::Create {
            project: &spec.project,
            title: None,
        })?;
        crate::projects::execute(client, &create, health)?;
    }
    // Already prepared means already frozen. Otherwise the server has none, so a local
    // record from a request that never arrived must not stop this one.
    if saved.is_none() {
        let _ = std::fs::remove_file(&state);
        let (source_id, code_source_id) = if plan.prebuilt_runtime_id.is_some() {
            let code = publish(
                client,
                spec,
                archive,
                "Code",
                "uploading code",
                health,
                hooks.progress,
            )?;
            (code.clone(), Some(code))
        } else {
            match delivery.environment {
                Some(environment) => {
                    let code = publish(
                        client,
                        spec,
                        archive,
                        "Code",
                        "uploading code",
                        health,
                        hooks.progress,
                    )?;
                    let source = publish(
                        client,
                        spec,
                        environment,
                        "Dockerfile context",
                        "uploading what the Dockerfile uses",
                        health,
                        hooks.progress,
                    )?;
                    (source, Some(code))
                }
                None => {
                    let source = publish(
                        client,
                        spec,
                        archive,
                        "Source",
                        "uploading source",
                        health,
                        hooks.progress,
                    )?;
                    (source, None)
                }
            }
        };
        let request = request(spec, &plan, &source_id, code_source_id.as_deref())?;
        remember(
            state_directory,
            &latest_for(spec, &plan.run_id, None, false),
        );
        preparations::prepare(client, &spec.project, &request, &state, health)?;
    } else {
        remember(
            state_directory,
            &latest_for(spec, &plan.run_id, None, false),
        );
    }
    let auto_submit_armed = arm_auto_submit(client, &spec.project, &plan.preparation_id, health);
    let id = prepared(client, spec, &plan, health, auto_submit_armed, &mut hooks)?;
    remember(
        state_directory,
        &latest_for(spec, &plan.run_id, Some(&id), true),
    );
    let current = request_submission(&spec.project, &plan.run_id, &id, hooks.progress, || {
        send(client, &id, health)
    })?;
    let was_already_submitted = current.get("scheduler_mutation_performed") == Some(&json!(false))
        || (saved.is_some() && over(&current));
    remember(
        state_directory,
        &latest_for(spec, &plan.run_id, Some(&id), unlearned(&current)),
    );
    let current = watch(
        client,
        &spec.project,
        &plan.run_id,
        &id,
        plan.allocation.as_deref(),
        current,
        health,
        &mut hooks,
    );
    let mut report = outcome(
        spec,
        (&plan.run_id, &plan.preparation_id),
        &state,
        &current,
        was_already_submitted,
    );
    if let Some(message) = hint {
        report["backfill_hint"] = json!(message);
    }
    Ok(report)
}

fn request_submission(
    project: &str,
    run: &str,
    id: &str,
    progress: &mut dyn FnMut(&str),
    send_once: impl FnOnce() -> Result<Value, Error>,
) -> Result<Value, Error> {
    progress(&format!(
        "Requesting submission. If interrupted, check `ml-exp status {project}/{run}` before resubmitting."
    ));
    let current = send_once()?;
    // The submission reply validator binds the attempt to this action.
    if let Some(attempt) = current["attempt_id"].as_str().filter(|_| {
        current["status"] == "VERIFIED"
            && current["submission_id"] == id
            && current["project"] == project
            && current["run_id"] == run
    }) {
        progress(&format!(
            "Submission confirmed for {project}/{run} ({attempt})."
        ));
    }
    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_confirms_only_the_verified_submission_without_waiting_for_job_output() {
        let verified = json!({
            "project": "demo", "run_id": "sample", "submission_id": "action-a",
            "attempt_id": "attempt-002", "status": "VERIFIED",
            "cloud_observation": {"observation": {"state": "QUEUED"}}
        });
        let capture = |reply: Result<Value, Error>| {
            let mut lines = Vec::new();
            let result = request_submission(
                "demo",
                "sample",
                "action-a",
                &mut |line| lines.push(line.to_owned()),
                || reply,
            );
            assert!(lines[0].contains("ml-exp status demo/sample"));
            assert!(lines[0].contains("before resubmitting"));
            (result, lines)
        };
        let (result, lines) = capture(Ok(verified.clone()));
        assert_eq!(result.unwrap(), verified);
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[1],
            "Submission confirmed for demo/sample (attempt-002)."
        );

        for (field, other) in [
            ("status", "EXECUTING"),
            ("status", "RECONCILE_REQUIRED"),
            ("project", "other"),
            ("run_id", "other"),
            ("submission_id", "action-b"),
        ] {
            let mut snapshot = verified.clone();
            snapshot[field] = json!(other);
            let (result, lines) = capture(Ok(snapshot.clone()));
            assert_eq!(result.unwrap(), snapshot);
            assert_eq!(lines.len(), 1);
        }
        let (result, lines) = capture(Err(Error::Response));
        assert!(matches!(result, Err(Error::Response)));
        assert_eq!(lines.len(), 1);
    }
}

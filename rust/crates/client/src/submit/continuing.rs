//! Continue, pause and rescale a Run.
use super::*;

/// Continue an ended Run under a new immutable Run identity with updated resource or
/// scheduling overrides, reusing its built Runtime and inheriting `state/` on CPFS.
pub fn continue_with_overrides(
    client: &Client,
    state_directory: &Path,
    chosen_directory: &Path,
    overrides: RetryOverrides,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest = latest(chosen_directory)?;
    let parent = sent(&latest)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);
    if reporting(&current) && current.get("cloud_observation").is_some() && !over(&current) {
        return Err(Error::Submit(format!(
            "{} has not ended ({}); `ml-exp cancel` stops it",
            latest.run_id,
            job_state(&current).unwrap_or("unknown"),
        )));
    }
    let on = (&latest, parent.as_str(), &current);
    let body = continuation(client, on, &overrides, &health, &mut hooks)?;
    let allocation = overrides.allocation.as_deref();
    continue_as(
        client,
        state_directory,
        &latest,
        &body,
        allocation,
        &health,
        hooks,
    )
}

/// The request that continues this Run, with its new code uploaded first.
fn continuation(
    client: &Client,
    (latest, parent, current): (&Latest, &str, &Value),
    overrides: &RetryOverrides,
    health: &Value,
    hooks: &mut Hooks<'_>,
) -> Result<Value, Error> {
    let parents = current["preflight_summary"]["backend"].as_str();
    let mut on = Spec {
        executor: overrides
            .executor
            .as_deref()
            .or(parents)
            .unwrap_or_default()
            .to_owned(),
        ..Spec::default()
    };
    let effective_target_gpus = match overrides.target_gpus {
        None if overrides.auto_upscale => Some(gpu_limit(client, &on)?),
        given => given,
    };
    for (name, given) in [
        ("max_continuations", overrides.max_continuations),
        ("target_gpus", effective_target_gpus),
        ("retry_on_preempt", overrides.retry_on_preempt),
    ] {
        on.extra
            .extend(given.map(|value| (name.to_owned(), json!(value))));
    }
    if !on.extra.is_empty() {
        check_continued_options(client, &on)?;
    }
    let code_source_id = match &overrides.reupload_code_dir {
        Some(dir) => {
            let mut merged_ex = crate::repo_config::RepoConfig::discover(dir)
                .map(|c| c.exclude)
                .unwrap_or_default();
            for pat in &overrides.exclude {
                if !merged_ex.contains(pat) {
                    merged_ex.push(pat.clone());
                }
            }
            let (sid, reused, archive) = crate::sources::ensure_published_directory(
                client,
                &latest.project,
                dir,
                &merged_ex,
                health,
            )?;
            if let Some(warn) =
                archive.large_bundle_warning(crate::sources::LARGE_BUNDLE_WARN_BYTES)
            {
                (hooks.progress)(&format!("WARNING: {warn}"));
            }
            if reused {
                (hooks.progress)(&format!(
                    "Code: reused existing {} (0 B uploaded, {} files)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len()
                ));
            } else {
                (hooks.progress)(&format!(
                    "Code: uploaded {} ({} files, {:.2} MiB)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len(),
                    archive.bytes as f64 / (1024.0 * 1024.0)
                ));
            }
            Some(sid)
        }
        None => None,
    };
    let mut body = json!({
        "new_run_id": overrides.new_run_id,
        "gpus": overrides.gpus,
        "cpus": overrides.cpus,
        "memory_gb": overrides.memory_gb,
        "walltime_seconds": overrides.walltime_seconds,
        "allocation": overrides.allocation,
        "priority": overrides.priority,
        "retry_on_preempt": overrides.retry_on_preempt,
        "max_continuations": overrides.max_continuations,
        "drain_grace_seconds": overrides.drain_grace_seconds,
        "stall_timeout_seconds": overrides.stall_timeout_seconds,
        "min_gpus": overrides.min_gpus,
        "fallback_timeout_seconds": overrides.fallback_timeout_seconds,
        "checkpoint_id": overrides.checkpoint,
        "code_source_id": code_source_id,
        "executor": overrides.executor,
        "runtime_id": overrides.runtime_id,
    });
    if let Some(obj) = body.as_object_mut() {
        if current.get("cloud_observation").is_none() {
            obj.insert("parent_submission_id".into(), json!(parent));
        }
        if let Some(tg) = effective_target_gpus {
            obj.insert("target_gpus".into(), json!(tg));
        }
        if let Some(ref cmd) = overrides.command {
            obj.insert("command".into(), json!(cmd));
        }
        if !overrides.overrides.is_empty() {
            obj.insert("overrides".into(), json!(overrides.overrides));
        }
        if !overrides.env.is_empty() {
            obj.insert("env".into(), json!(overrides.env));
        }
        if overrides.new_wandb_run {
            obj.insert("new_wandb_run".into(), json!(true));
        }
    }
    Ok(body)
}

fn post_continuation(client: &Client, latest: &Latest, body: &Value) -> Result<Value, Error> {
    client.post(
        &format!(
            "/api/runs/{}/{}/continue-run",
            observation::segment(&latest.project)?,
            observation::segment(&latest.run_id)?
        ),
        body,
    )
}

/// Asks for the continuation while the job still runs. The server checks the whole
/// request before it names the job as what stands in the way, so any other refusal comes
/// in time to leave the job alone. Before 0.45.43 a server gave the job no name of its own.
fn refused_before_stopping(
    client: &Client,
    latest: &Latest,
    body: &Value,
    health: &Value,
) -> Result<(), Error> {
    let server = health["server_version"].as_str();
    let named = server.and_then(crate::update::parse_semver) >= Some((0, 45, 43));
    match post_continuation(client, latest, body) {
        Err(Error::Http(failure))
            if failure.status == 409
                && (!named || failure.error_code == "ATTEMPT_NOT_TERMINAL") =>
        {
            Ok(())
        }
        answer => answer.map(drop),
    }
}

fn continue_as(
    client: &Client,
    state_directory: &Path,
    latest: &Latest,
    body: &Value,
    allocation: Option<&str>,
    health: &Value,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let created = post_continuation(client, latest, body)?;
    let new_run = created["run_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    (hooks.progress)(&format!(
        "{} continues as new Run {new_run}. Changed resources or settings need a new Run; choose its name with --new-run.",
        latest.run_id
    ));
    let prepared = submissions::execute(
        client,
        &submissions::plan(submissions::Command::Prepare {
            project: &latest.project,
            run: &new_run,
            max_gpu_hours: match created.get("max_gpu_hours") {
                Some(hours) => hours
                    .as_f64()
                    .filter(|v| *v >= 0.0)
                    .ok_or(Error::Response)?,
                None => 0.0,
            },
            reason: "ml-exp retry continuation",
        })?,
        health,
    )?;
    let id = prepared["submission_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    let resources = &prepared["preflight_summary"]["resources"];
    let spend = prepared["preflight_summary"]["max_gpu_hours"]
        .as_f64()
        .unwrap_or(0.0);
    if prepared["status"] == "PREPARED" {
        let question = format!(
            "Continue {} as new Run {}\n  resources {resources}\n  spend     up to {spend} GPU hours",
            latest.run_id, new_run
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not submitted; nothing was sent"));
        }
    }
    let make_rec = |unsettled: bool| Latest {
        project: latest.project.clone(),
        run_id: new_run.clone(),
        submission_id: Some(id.clone()),
        unsettled,
    };
    remember(state_directory, &make_rec(true));
    let dispatched = if prepared["status"] == "PREPARED" {
        send(client, &id, health)?
    } else {
        prepared
    };
    let final_rec = make_rec(unlearned(&dispatched));
    remember(state_directory, &final_rec);
    let watched = watch(
        client,
        &latest.project,
        &new_run,
        &id,
        allocation,
        dispatched,
        sending::Receipt::Silent,
        health,
        &mut hooks,
    );
    Ok(retried(&final_rec, &id, &watched, false))
}

/// Pause an active Run by pinning `keep_state = true` (so backend `state/` is never
/// auto-purged while paused), cancelling the active Attempt, and waiting until stopped.
/// Resume anytime with `ml-exp resume <RUN>`.
pub fn pause(
    client: &Client,
    chosen_directory: &Path,
    cancel_timeout: Duration,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest_rec = latest(chosen_directory)?;
    let parent = sent(&latest_rec)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let mut current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);

    let keep_state_pinned =
        crate::purge_state::set_keep_state_for_submission(client, &parent, true).is_ok();

    let prev_state = job_state(&current).unwrap_or("UNKNOWN").to_owned();
    let cancel_plan = submissions::plan(submissions::Command::Cancel {
        submission: &parent,
        confirmation: &format!("CANCEL {parent}"),
    })?;
    if prev_state == "CANCELLED" {
        // The server may have stopped this job to send one with other GPUs next. A cancel
        // by a user ends that as well.
        if let Err(error) = submissions::execute(client, &cancel_plan, &health) {
            (hooks.progress)(&format!(
                "WARNING: the server did not take the cancel ({error}), so another job may still follow; check `ml-exp status {}`",
                latest_rec.run_id
            ));
        }
    } else if !over(&current) {
        let question = format!(
            "Pause {} (currently {prev_state}): pin state/ and cancel active job",
            latest_rec.run_id
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not paused; nothing was changed"));
        }
        (hooks.progress)(&format!(
            "Pausing {} ({prev_state}) — pinning state/ and stopping job...",
            latest_rec.run_id
        ));
        submissions::execute(client, &cancel_plan, &health)?;

        let deadline = Instant::now() + cancel_timeout;
        let poll_interval = Duration::from_secs(3);
        loop {
            let shown = show(client, &parent, &health)?;
            let shown = observe(client, &parent, shown, &health)?;
            current = refreshed(client, &parent, shown.clone(), &health).unwrap_or(shown);
            if over(&current) {
                break;
            }
            if Instant::now() >= deadline {
                return Err(Error::Submit(format!(
                    "timed out waiting for {} to stop after cancel (last state: {})",
                    latest_rec.run_id,
                    job_state(&current).unwrap_or("unknown")
                )));
            }
            std::thread::sleep(poll_interval);
        }
    }
    Ok(json!({
        "paused": true,
        "project": latest_rec.project,
        "run_id": latest_rec.run_id,
        "submission_id": parent,
        "previous_state": prev_state,
        "state": job_state(&current).unwrap_or("CANCELLED"),
        "keep_state_pinned": keep_state_pinned,
    }))
}

/// Gracefully cancel an active Run (if still running/queued), wait until it reaches a
/// terminal state, and automatically dispatch a continuation Run with updated shape/walltime
/// inheriting `STATE_DIR` -> `$RESUME_STATE_DIR`.
pub fn rescale(
    client: &Client,
    state_directory: &Path,
    chosen_directory: &Path,
    overrides: RetryOverrides,
    cancel_timeout: Duration,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest_rec = latest(chosen_directory)?;
    let parent = sent(&latest_rec)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let mut current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);

    let mut stopped_for = None;
    if !over(&current) {
        let state_label = job_state(&current).unwrap_or("ACTIVE");
        let question = format!(
            "Rescale {} (currently {state_label}): cancel active job, wait for stop, and continue as a new Run",
            latest_rec.run_id
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not rescaled; nothing was changed"));
        }
        let on = (&latest_rec, parent.as_str(), &current);
        let body = continuation(client, on, &overrides, &health, &mut hooks)?;
        refused_before_stopping(client, &latest_rec, &body, &health).inspect_err(|_| {
            (hooks.progress)(&format!(
                "{} was left alone: it could not be continued with these settings",
                latest_rec.run_id
            ));
        })?;
        (hooks.progress)(&format!(
            "Cancelling {} ({state_label}) before rescaling...",
            latest_rec.run_id
        ));
        let cancel_plan = submissions::plan(submissions::Command::Cancel {
            submission: &parent,
            confirmation: &format!("CANCEL {parent}"),
        })?;
        submissions::execute(client, &cancel_plan, &health)?;
        stopped_for = Some(body);

        let deadline = Instant::now() + cancel_timeout;
        let poll_interval = Duration::from_secs(3);
        loop {
            let shown = show(client, &parent, &health)?;
            let observed = observe(client, &parent, shown, &health)?;
            current = refreshed(client, &parent, observed.clone(), &health).unwrap_or(observed);
            if over(&current) {
                (hooks.progress)(&format!(
                    "{} stopped ({}); dispatching continuation...",
                    latest_rec.run_id,
                    job_state(&current).unwrap_or("TERMINAL")
                ));
                break;
            }
            if Instant::now() >= deadline {
                return Err(Error::Submit(format!(
                    "timed out waiting for {} to stop after cancel (last state: {}); \
                     re-run `ml-exp retry {}` once it reaches CANCELLED",
                    latest_rec.run_id,
                    job_state(&current).unwrap_or("unknown"),
                    latest_rec.run_id
                )));
            }
            std::thread::sleep(poll_interval);
        }
    }

    // If user already confirmed the rescale cancel step, don't prompt a second time.
    let cancelled_active = stopped_for.is_some();
    let mut result = if let Some(body) = stopped_for {
        let mut auto_confirm = |_: &str| Ok(true);
        let continue_hooks = Hooks {
            confirm: &mut auto_confirm,
            progress: hooks.progress,
            poll: hooks.poll,
            deadline: hooks.deadline,
            silence: hooks.silence,
            follow: hooks.follow,
            follow_poll: hooks.follow_poll,
        };
        let allocation = overrides.allocation.as_deref();
        continue_as(
            client,
            state_directory,
            &latest_rec,
            &body,
            allocation,
            &health,
            continue_hooks,
        )?
    } else {
        continue_with_overrides(client, state_directory, chosen_directory, overrides, hooks)?
    };
    if let Some(obj) = result.as_object_mut() {
        obj.insert("rescaled_from".into(), json!(latest_rec.run_id));
        obj.insert("cancelled_active".into(), json!(cancelled_active));
    }
    Ok(result)
}

/// Continue an ended or paused Run with updated resource/scheduling overrides, or automatically
/// perform a live graceful `rescale` if the Run is currently active on its scheduler.
pub fn resume_with_overrides(
    client: &Client,
    state_directory: &Path,
    chosen_directory: &Path,
    overrides: RetryOverrides,
    cancel_timeout: Duration,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest_rec = latest(chosen_directory)?;
    let parent = sent(&latest_rec)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);
    let is_active = reporting(&current) && job_state(&current).is_some_and(|s| !finished(s));
    if is_active {
        rescale(
            client,
            state_directory,
            chosen_directory,
            overrides,
            cancel_timeout,
            hooks,
        )
    } else {
        continue_with_overrides(client, state_directory, chosen_directory, overrides, hooks)
    }
}

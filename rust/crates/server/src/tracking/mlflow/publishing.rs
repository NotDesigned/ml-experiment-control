//! Publish one Attempt to MLflow.
use super::*;

/// Its own leadership lock beside the journal: one MLflow publisher per registry,
/// whatever the W&B publisher holds.
pub(super) fn leader(store: &Store) -> Result<ml_exp_io::directory::FileLock> {
    let parent = store.path().parent().ok_or(Error::Storage)?;
    ml_exp_io::directory::Directory::open(parent, false)
        .and_then(|directory| {
            directory.lock(
                OsStr::new(".mlflow-publisher.lock"),
                ml_exp_io::directory::LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
        })
        .map_err(why!(Error::Storage))
}

/// Scopes of MLflow Runs with records to send or a status to set.
pub(crate) fn candidate_scopes(store: &Store) -> Result<BTreeSet<String>> {
    store.mlflow_candidates().map_err(why!(Error::Storage))
}

pub(super) fn load(store: &Store, guard: &RecordGuard<'_>, scope: &str) -> Result<State> {
    Ok(store
        .mlflow_state(guard, scope)
        .map_err(why!(Error::Storage))?
        .map(serde_json::from_value)
        .transpose()
        .map_err(why!(Error::Identity))?
        .unwrap_or_default())
}

pub(super) fn save(
    store: &Store,
    guard: &RecordGuard<'_>,
    scope: &str,
    state: &State,
) -> Result<()> {
    store
        .save_mlflow_state(
            guard,
            scope,
            &serde_json::to_value(state).map_err(why!(Error::Identity))?,
        )
        .map_err(why!(Error::Storage))
}

pub(super) fn now() -> Result<String> {
    Ok(crate::projects::transition_context()
        .map_err(why!(Error::Storage))?
        .0)
}

pub(super) fn now_ms() -> i64 {
    i64::try_from(time::OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000)
        .unwrap_or(i64::MAX)
}

/// A failed visit leaves the cursor where it was and says why.
pub(crate) fn record_failure(store: &Store, scope: &str, error: Error) {
    let _ = failure(store, scope, error);
}

pub(super) fn failure(store: &Store, scope: &str, error: Error) -> Result<()> {
    let parsed = Scope::parse(scope).map_err(why!(Error::Identity))?;
    let guard = store
        .guard(&parsed.project, &parsed.run)
        .map_err(why!(Error::Storage))?;
    let mut state = load(store, &guard, scope)?;
    state.status = RETRY_PENDING.into();
    state.error = Some(error.code().into());
    state.failures = state.failures.saturating_add(1);
    state.last_attempt_at = Some(now()?);
    save(store, &guard, scope, &state)
}

pub(super) fn publish_scope(
    service: &dyn Source,
    store: &Store,
    runtime: &Runtime,
    session: &mut Session,
    scope: &str,
    cancelled: &AtomicBool,
) -> Result<Next> {
    let parsed = Scope::parse(scope).map_err(why!(Error::Identity))?;
    let _authority = service
        .tracking_journal(&parsed.project, &parsed.run)
        .map_err(why!(Error::Journal))?;
    let ended = parsed.attempt.as_str().and_then(|attempt| {
        service
            .provider_terminal(&parsed.project, &parsed.run, attempt)
            .ok()
            .flatten()
    });
    publish_ended(store, runtime, session, scope, ended.as_deref(), cancelled)
}

/// `ended` is the provider's proven terminal state of the Attempt, as for W&B: a
/// job the provider stopped never writes METRICS_DRAINED, so its MLflow run is
/// set FAILED once every journal record is committed.
pub(crate) fn publish_ended(
    store: &Store,
    runtime: &Runtime,
    session: &mut Session,
    scope: &str,
    ended: Option<&str>,
    cancelled: &AtomicBool,
) -> Result<Next> {
    let parsed = Scope::parse(scope).map_err(why!(Error::Identity))?;
    let attempt = match &parsed.attempt {
        Value::String(attempt) => attempt.clone(),
        other => other.to_string(),
    };
    let guard = store
        .guard(&parsed.project, &parsed.run)
        .map_err(why!(Error::Storage))?;
    let binding = store
        .binding(&guard)
        .map_err(why!(Error::Storage))?
        .ok_or(Error::Identity)?;
    let route = &binding["route"]["mlflow"];
    if route["enabled"] != true {
        return Err(Error::Identity);
    }
    let experiment = route["experiment"].as_str().ok_or(Error::Identity)?;
    let total = store.total(&guard, scope).map_err(why!(Error::Storage))?;
    let mut state = load(store, &guard, scope)?;
    if state.status == STOPPED || state.finished && state.confirmed >= total {
        return Ok(Next::Idle);
    }
    if state.confirmed > total {
        return Err(Error::Identity);
    }
    let terminal = |confirmed: i64| -> Result<Option<&'static str>> {
        if confirmed != total {
            return Ok(None);
        }
        let lifecycle = store
            .latest_lifecycle(&guard, scope)
            .map_err(why!(Error::Storage))?;
        let drained = ml_exp_core::records::ended(&lifecycle);
        Ok((drained || ended.is_some()).then_some(
            if ml_exp_core::records::succeeded(&lifecycle, ended) {
                "FINISHED"
            } else {
                "FAILED"
            },
        ))
    };
    // Nothing to send and nothing to finish: no MLflow request at all.
    if state.run_id.is_some() && state.confirmed == total && terminal(total)?.is_none() {
        if state.status != SYNCED || state.error.is_some() {
            state.status = SYNCED.into();
            state.error = None;
            save(store, &guard, scope, &state)?;
        }
        return Ok(Next::Idle);
    }
    let at = now()?;
    state.last_attempt_at = Some(at.clone());
    let experiment_id = ensure_experiment(runtime, session, experiment, &mut state)?;
    let run_id = match state.run_id.clone() {
        Some(run_id) => run_id,
        None => {
            let tag = format!("{}/{}/{attempt}", parsed.project, parsed.run);
            let info = match runtime
                .client
                .search_run(&experiment_id, "ml_expd.scope", &tag)?
            {
                Some(info) => info,
                None => {
                    let mut tags = vec![
                        ("ml_expd.project".to_owned(), parsed.project.clone()),
                        ("ml_expd.run".to_owned(), parsed.run.clone()),
                        ("ml_expd.attempt".to_owned(), attempt.clone()),
                        ("ml_expd.scope".to_owned(), tag),
                    ];
                    // With code mounting, `source_id` names the environment build;
                    // `code_source_id` names the code the job ran.
                    for key in [
                        "source_id",
                        "code_source_id",
                        "runtime_id",
                        "image_id",
                        "backend",
                        "group",
                    ] {
                        if let Some(value) = binding["config"]["ml_expd"][key].as_str() {
                            tags.push((format!("ml_expd.{key}"), value.to_owned()));
                            if key == "group" {
                                tags.push(("group".to_owned(), value.to_owned()));
                            }
                        }
                    }
                    runtime.client.create_run(
                        &experiment_id,
                        &format!("{}/{attempt}", parsed.run),
                        now_ms(),
                        &tags,
                    )?
                }
            };
            state.run_id = Some(info.run_id.clone());
            state.timestamp_base = Some(info.start_time);
            state.url = Some(format!(
                "{}/#/experiments/{experiment_id}/runs/{}",
                runtime.base, info.run_id
            ));
            state.status = ACK_PENDING.into();
            save(store, &guard, scope, &state)?;
            info.run_id
        }
    };
    let base = state.timestamp_base.ok_or(Error::Identity)?;
    if !state.params_logged {
        let (params, skipped) = mapping::params(&binding["config"]);
        for chunk in params.chunks(mapping::MAX_PARAMS) {
            runtime
                .client
                .log_batch(&run_id, &[], chunk)
                .map_err(|error| delivery_error(runtime, experiment, &run_id, error))
                .or_else(|error| stop_if_missing(store, &guard, scope, &mut state, error))?;
            if state.status == STOPPED {
                return Ok(Next::Idle);
            }
        }
        state.params_logged = true;
        state.skipped_params = skipped;
        save(store, &guard, scope, &state)?;
    }
    let rules = super::super::publication_rules(&binding).map_err(why!(Error::Identity))?;
    for _ in 0..CHUNKS_PER_VISIT {
        if state.confirmed >= total {
            break;
        }
        if cancelled.load(Ordering::Relaxed) {
            return Err(Error::Unreachable);
        }
        let mut events = store
            .events_bounded(
                &guard,
                scope,
                state.confirmed,
                EVENTS_PER_BATCH,
                WINDOW_BYTES,
            )
            .map_err(why!(Error::Storage))?;
        if events.is_empty() {
            return Err(Error::Identity);
        }
        if rules.values().any(|r| r.publish == Some(false)) {
            for event in &mut events {
                ml_exp_core::metric_view::filter_payload(&rules, &mut event.payload);
            }
        }
        let batch = mapping::next_batch(&events, state.confirmed, base);
        if let Some(header) = events
            .iter()
            .find(|e| e.seq <= batch.through && e.payload["kind"] == "sdk_config")
        {
            // The SDK emits a single immutable header per attempt. Replaying
            // these exact parameters after an uncertain response is safe.
            let (params, skipped) =
                mapping::sdk_params(&binding["config"], &header.payload["config"]);
            for chunk in params.chunks(mapping::MAX_PARAMS) {
                runtime
                    .client
                    .log_batch(&run_id, &[], chunk)
                    .map_err(|error| delivery_error(runtime, experiment, &run_id, error))
                    .or_else(|error| stop_if_missing(store, &guard, scope, &mut state, error))?;
                if state.status == STOPPED {
                    return Ok(Next::Idle);
                }
            }
            state.skipped_params.extend(skipped);
        }
        for chunk in &batch.chunks {
            if let Err(error) = runtime
                .client
                .log_batch(&run_id, chunk, &[])
                .map_err(|error| delivery_error(runtime, experiment, &run_id, error))
            {
                stop_if_missing(store, &guard, scope, &mut state, error)?;
                return Ok(Next::Idle);
            }
        }
        let tables: Vec<_> = events
            .iter()
            .filter(|e| e.seq <= batch.through && e.payload["kind"] == "metric_table")
            .map(|e| (e.seq, &e.payload["table"]))
            .collect();
        match runtime.client.tables(&experiment_id, &run_id, &tables) {
            Ok(skipped) => state.skipped_tables = state.skipped_tables.saturating_add(skipped),
            Err(err) => {
                stop_if_missing(
                    store,
                    &guard,
                    scope,
                    &mut state,
                    delivery_error(runtime, experiment, &run_id, err),
                )?;
                return Ok(Next::Idle);
            }
        }
        state.confirmed = batch.through;
        state.skipped_points = state.skipped_points.saturating_add(batch.skipped.count);
        for name in batch.skipped.names {
            if state.skipped_names.len() < mapping::SHOWN_SKIPPED {
                state.skipped_names.insert(name);
            }
        }
        state.last_confirmed_at = Some(at.clone());
        state.status = if state.confirmed < total {
            ACK_PENDING
        } else {
            SYNCED
        }
        .into();
        state.error = None;
        state.failures = 0;
        save(store, &guard, scope, &state)?;
    }
    if state.confirmed < total {
        return Ok(Next::Backlog);
    }
    if let Some(status) = terminal(state.confirmed)? {
        runtime
            .client
            .update_run(&run_id, status, now_ms())
            .map_err(|error| delivery_error(runtime, experiment, &run_id, error))
            .or_else(|error| stop_if_missing(store, &guard, scope, &mut state, error))?;
        if state.status == STOPPED {
            return Ok(Next::Idle);
        }
        state.finished = true;
        state.terminal_status = Some(status.into());
        state.status = FINISHED.into();
    } else {
        state.status = SYNCED.into();
    }
    state.error = None;
    state.failures = 0;
    save(store, &guard, scope, &state)?;
    Ok(Next::Idle)
}

pub(super) fn ensure_experiment(
    runtime: &Runtime,
    session: &mut Session,
    name: &str,
    state: &mut State,
) -> Result<String> {
    if let Some(id) = &state.experiment_id {
        return Ok(id.clone());
    }
    let id = match session.experiments.get(name) {
        Some(id) => id.clone(),
        None => {
            let found = match runtime.client.experiment_by_name(name)? {
                Some(found) => found,
                None => match runtime.client.create_experiment(name) {
                    Ok(id) => (id, "active".into()),
                    // Created meanwhile by someone else: use theirs.
                    Err(Error::AlreadyExists) => runtime
                        .client
                        .experiment_by_name(name)?
                        .ok_or(Error::ResponseInvalid)?,
                    Err(error) => return Err(error),
                },
            };
            if found.1 == "deleted" {
                return Err(Error::ExperimentDeleted);
            }
            session.experiments.insert(name.into(), found.0.clone());
            found.0
        }
    };
    state.experiment_id = Some(id.clone());
    Ok(id)
}

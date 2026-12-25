//! Publish an ended Attempt and send one window.
use super::*;

/// How long W&B must keep answering that a Run is missing before its scope stops. The
/// SDK says the same while the key cannot see the project, which an operator can repair.
pub(super) const MISSING_FOR: u64 = 24 * 60 * 60;

/// `ended` is the provider's proven terminal state of the scope's Attempt. A job the
/// provider stopped (preempted, killed, timed out) never writes METRICS_DRAINED, yet
/// its worker can no longer write either, so its W&B Run is finished as failed once
/// every journal row is sent. No lifecycle event is invented for it.
pub(super) fn publish_ended(
    store: &Store,
    runtime: &Runtime,
    session: &mut Session,
    scope: &str,
    ended: Option<&str>,
    cancelled: &AtomicBool,
) -> Result<Next> {
    let parsed = Scope::parse(scope).map_err(why!(Error::Identity))?;
    let guard = store
        .guard(&parsed.project, &parsed.run)
        .map_err(why!(Error::Storage))?;
    let binding = store
        .binding(&guard)
        .map_err(why!(Error::Storage))?
        .ok_or(Error::Identity)?;
    if binding["route"]["enabled"] != true {
        return Err(Error::Identity);
    }
    let status = store
        .scope_status(&guard, scope)
        .map_err(why!(Error::Storage))?
        .ok_or(Error::Identity)?;
    let mut confirmed = status["confirmed"].as_i64().ok_or(Error::Identity)?;
    let wandb_id = status["wandb_id"].as_str().ok_or(Error::Identity)?;
    // What this thread remembers is about one W&B Run: a rebuild starts afresh.
    session.rebind(scope, wandb_id);
    let total = store.total(&guard, scope).map_err(why!(Error::Storage))?;
    // An ended Attempt is looked at until it is finished, though its journal is still.
    if ended.is_none() && session.is_idle(scope, total) {
        return Ok(Next::Idle);
    }
    let mut saved: Saved = store
        .publication_state(&guard, scope)
        .map_err(why!(Error::Storage))?
        .map(serde_json::from_value)
        .transpose()
        .map_err(why!(Error::Identity))?
        .unwrap_or_default();
    if saved.remote_missing {
        session.mark_idle(scope, total);
        return Ok(Next::Idle);
    }
    let (at, _) = crate::projects::transition_context().map_err(why!(Error::Storage))?;
    let visit = Visit {
        store,
        guard: &guard,
        scope,
        wandb_id,
        at: &at,
        total,
        later: store
            .later_publication(&guard, scope)
            .map_err(why!(Error::Storage))?,
    };
    let mut reopened = false;
    if saved.remote_finished {
        // Worker and archive delivery can outlive the provider. A skipped
        // journal can also receive its first metric after it was drained.
        let grew_after_finish = saved.ever_opened
            && total > confirmed
            && saved.finished_through.is_some_and(|last| total > last);
        let grew_after_skip = !saved.ever_opened
            && confirmed == 0
            && saved.skipped_through.is_some_and(|last| total > last);
        if !grew_after_skip
            && !grew_after_finish
            && !store
                .derived_after(&guard, scope, confirmed)
                .map_err(why!(Error::Storage))?
        {
            // An earlier release put a skipped Run back to PENDING when its last rows
            // arrived again, although they added nothing.
            if status["status"] != "SKIPPED_NO_METRICS"
                && !saved.ever_opened
                && confirmed == 0
                && !store
                    .has_metric_or_derived_events(&guard, scope)
                    .map_err(why!(Error::Storage))?
            {
                saved.skipped_through = Some(total);
                save(&visit, &saved, "SKIPPED_NO_METRICS", None)?;
            }
            return Ok(Next::Idle);
        }
        saved.skipped_through = None;
        saved.remote_finished = false;
        saved.state.finished = false;
        reopened = true;
    }
    if reopened {
        save(&visit, &saved, "PENDING", None)?;
    }
    // An earlier release waited to see reserved rows in W&B history. They were
    // handed to the SDK, so they count as sent once and are not sent again.
    if !saved.state.sent.is_empty() {
        saved.ever_opened = true;
        confirmed = carry_legacy(&visit, &saved.state, confirmed)?;
        saved.state.sent.clear();
        let phase = if confirmed >= total {
            "SYNCED"
        } else {
            "PENDING"
        };
        save(&visit, &saved, phase, None)?;
    }
    // A crash between cursor commit and clearing the window leaves only
    // this bookkeeping write to finish.
    if saved
        .pending
        .as_ref()
        .is_some_and(|w| w.through == confirmed)
    {
        saved.pending = None;
        save(&visit, &saved, "PENDING", None)?;
    }
    let display_current = status["display_version"] == tracking::DISPLAY_VERSION
        && status["display_confirmed"] == confirmed;
    // An on-metric journal containing only lifecycle records never advances
    // its SDK cursor. It can still have a conclusive METRICS_DRAINED record.
    let waiting_for_metric = binding["route"]["mirror"].as_str() == Some("on_metric")
        && !saved.ever_opened
        && confirmed == 0
        && !store
            .has_metric_or_derived_events(&guard, scope)
            .map_err(why!(Error::Storage))?;
    let lifecycle = if confirmed == total || waiting_for_metric {
        store
            .latest_lifecycle(&guard, scope)
            .map_err(why!(Error::Storage))?
    } else {
        json!({})
    };
    let drained = lifecycle["phase"] == "METRICS_DRAINED"
        && matches!(
            lifecycle["state"].as_str(),
            Some("SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT")
        );
    let is_terminal = drained || ended.is_some() || saved.last_exit.is_some();
    if waiting_for_metric {
        if is_terminal {
            saved.skipped_through = Some(total);
            saved.remote_finished = true;
            saved.state.finished = true;
            save(&visit, &saved, "SKIPPED_NO_METRICS", None)?;
        }
        session.mark_idle(scope, total);
        return Ok(Next::Idle);
    }
    let step = publication::next(&Progress {
        cursor: confirmed,
        total,
        display_current,
        terminal: is_terminal,
        finished: saved.remote_finished,
    });
    let lineage_resume = binding["route"]
        .get("resume_wandb_id")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    let transition_note = if lineage_resume && !saved.ever_opened && confirmed == 0 {
        binding["route"]
            .get("transition_note")
            .and_then(Value::as_str)
            .or_else(|| {
                binding
                    .pointer("/config/ml_expd/transition_note")
                    .and_then(Value::as_str)
            })
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                let parent = binding["route"]
                    .get("resume_from_run")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())?;
                let config = &binding["config"]["ml_expd"];
                let gpus = config["resources"]["gpus"].as_u64();
                let code = config
                    .get("code_source_id")
                    .or_else(|| config.get("source_id"))
                    .and_then(Value::as_str)
                    .map(|s| s.strip_prefix("source.").unwrap_or(s));
                match (gpus, code) {
                    (Some(g), Some(c)) => Some(format!(
                        "continued from {parent} -> {} ({g} GPU, code={})",
                        parsed.run,
                        c.get(..8).unwrap_or(c)
                    )),
                    (Some(g), None) => Some(format!(
                        "continued from {parent} -> {} ({g} GPU)",
                        parsed.run
                    )),
                    _ => Some(format!("continued from {parent} -> {}", parsed.run)),
                }
            })
    } else {
        None
    };
    let attempt = status["attempt"].as_str().ok_or(Error::Identity)?;
    let job = json!({"api_key":runtime.key,"route":binding["route"],"wandb_id":wandb_id,
        "run_name":tracking::wandb_run_name(&parsed.run, attempt),
        "scope":status,"config":binding["config"],
        "lineage_resume":lineage_resume,
        "transition_note":transition_note,
        "resume":if saved.ever_opened || confirmed > 0 {"must"} else {"allow"}});
    // Saved again only once W&B has answered for this Run.
    let missing_since = saved.missing_since.take();
    let sent = match step {
        Step::Idle => {
            // A status an earlier release left, such as ACK_PENDING, moves on.
            if status["status"] != "SYNCED" {
                save(&visit, &saved, "SYNCED", None)?;
            }
            session.mark_idle(scope, total);
            return Ok(Next::Idle);
        }
        Step::Send | Step::Display => send(
            &visit, runtime, session, &mut saved, job, confirmed, cancelled,
        ),
        Step::Finish => {
            let exit_code = match saved.last_exit {
                Some(code) if !drained && ended.is_none() => code,
                _ => i32::from(!ml_exp_core::records::succeeded(&lifecycle, ended)),
            };
            finish(
                &visit, runtime, session, &mut saved, job, exit_code, cancelled,
            )
        }
    };
    match sent {
        // A Run this scope opened before is gone. Recreating it would publish a
        // partial copy under the same name, so the scope stops and says why.
        Err(Error::SdkRequest(code @ "WANDB_REMOTE_RUN_MISSING")) => {
            let now = delivery::now()?;
            // A just-created Run may not be visible to the public API yet.
            if let Some(w) = &saved.pending {
                if now.saturating_sub(w.issued) < 120 {
                    return Ok(Next::Verify);
                }
            }
            let since = missing_since.unwrap_or(now);
            saved.missing_since = Some(since);
            if now.saturating_sub(since) < MISSING_FOR {
                if missing_since.is_none() {
                    save(&visit, &saved, "PENDING", None)?;
                }
                return Err(Error::SdkRequest(code));
            }
            saved.remote_missing = true;
            save(&visit, &saved, "REMOTE_RUN_MISSING", Some(code))?;
            session.mark_idle(scope, total);
            Ok(Next::Idle)
        }
        result => result,
    }
}

/// Advance the cursor through the rows an earlier release reserved.
pub(super) fn carry_legacy(
    visit: &Visit<'_, '_>,
    state: &PublicationState,
    confirmed: i64,
) -> Result<i64> {
    let highest = state.sent.keys().next_back().copied().unwrap_or(confirmed);
    if highest <= confirmed {
        return Ok(confirmed);
    }
    let rows = visit
        .store
        .events(visit.guard, visit.scope, confirmed, highest - confirmed)
        .map_err(why!(Error::Storage))?;
    let ids: Vec<_> = rows
        .iter()
        .map(|row| (row.seq, row.event_id.as_str()))
        .collect();
    let through = publication::legacy_cursor(state, confirmed, &ids);
    if through > confirmed {
        advance(visit, through, false)?;
    }
    Ok(through)
}

/// One bounded window per turn. Checking a pending window only reads
/// history. Recompute the projection when there is actual work to send.
pub(super) fn send(
    visit: &Visit<'_, '_>,
    runtime: &Runtime,
    session: &mut Session,
    saved: &mut Saved,
    mut job: Value,
    confirmed: i64,
    cancelled: &AtomicBool,
) -> Result<Next> {
    let &Visit {
        store,
        guard,
        scope,
        ..
    } = visit;
    let mut delivery = delivery::Delivery {
        visit,
        session,
        runtime,
        cancelled,
    };
    let batch = if saved.pending.is_some() {
        if let Some(next) = delivery.check(&job, saved, confirmed)? {
            return Ok(next);
        }
        saved.pending.as_ref().ok_or(Error::Identity)?.through - confirmed
    } else {
        delivery.session.batch.min(visit.total - confirmed)
    };
    let mut events = store
        .events_bounded(guard, scope, confirmed, batch, session::WINDOW_BYTES)
        .map_err(why!(Error::Storage))?;
    let through = events.last().map_or(confirmed, |e| e.seq);
    let mut display = delivery
        .session
        .display(store, guard, scope, through)
        .map_err(why!(Error::Storage))?;
    let binding = store
        .binding(guard)
        .map_err(why!(Error::Storage))?
        .ok_or(Error::Identity)?;
    let rules = super::super::publication_rules(&binding).map_err(why!(Error::Identity))?;
    if rules.values().any(|r| r.publish == Some(false)) {
        for event in &mut events {
            ml_exp_core::metric_view::filter_payload(&rules, &mut event.payload);
        }
        if let Some(series) = display["series"].as_object_mut() {
            series.retain(|_, row| {
                row["name"].as_str().is_some_and(|n| {
                    ml_exp_core::metric_view::resolve(&rules, n).publish != Some(false)
                })
            });
        }
    }
    let history = events
        .iter()
        .filter(|event| {
            !saved
                .pending
                .as_ref()
                .is_some_and(|w| w.seen.contains(&event.seq))
        })
        .map(|event| tracking::history_record(&event.document(), &display).map_err(history_error))
        .collect::<Result<Vec<_>>>()?;
    let mut patch = tracking::summary_patch(
        &display,
        &summary_names(&display),
        "worker JSONL; accepted observations",
    )
    .map_err(why!(Error::Identity))?;
    job["operation"] = json!("apply");
    let mut specs = tracking::definition_specs(&display).map_err(why!(Error::Publication(
        "JOURNAL_METRIC_DEFINITIONS_INVALID"
    )))?;
    if !rules.is_empty() {
        for spec in &mut specs {
            if !matches!(
                spec.name.as_str(),
                "ml_expd/*" | "global_step" | "global_epoch"
            ) {
                let rule = ml_exp_core::metric_view::resolve(&rules, &spec.name);
                spec.options["hidden"] = json!(rule.visible != Some(true));
            }
        }
    }
    let latest = display["series"]
        .as_object()
        .into_iter()
        .flat_map(|series| series.values())
        .filter_map(|s| {
            s["latest"]["step"]
                .as_u64()
                .map(|step| (s["name"].as_str().unwrap_or(""), step))
        })
        .collect::<Vec<_>>();
    if visit.later.is_some() {
        // The summary of a shared W&B Run belongs to its newest scope. An earlier one adds
        // only its evaluations, and never takes the training step back.
        let evaluated: BTreeSet<&str> = display["series"]
            .as_object()
            .into_iter()
            .flat_map(|series| series.values())
            .filter(|s| ml_exp_core::metric_view::assessed(&s["latest"]))
            .filter_map(|s| s["result"].as_str())
            .collect();
        patch
            .set
            .retain(|name, _| evaluated.contains(name.as_str()));
        patch
            .delete
            .retain(|name| evaluated.contains(name.as_str()));
    } else if let Some(step) = latest
        .iter()
        .filter(|(k, _)| k.starts_with("train/"))
        .map(|(_, v)| *v)
        .max()
    {
        patch
            .set
            .insert("ml_expd/last_training_step".into(), json!(step));
        patch.set.insert("global_step".into(), json!(step));
    } else if let Some(step) = latest.iter().map(|(_, v)| *v).max() {
        patch.set.insert("global_step".into(), json!(step));
    }
    job["definitions"] = json!(specs);
    if let Some(event) = events.iter().find(|e| e.payload["kind"] == "sdk_config") {
        job["sdk_config"] = event.payload["config"].clone();
    }
    let frames = Sdk::frames(&job, history, json!(patch))?;
    let next = delivery.write(&job, saved, confirmed, through, frames)?;
    if super::super::workspace::automatic(store, &binding, &rules, &display, &events).is_err() {
        eprintln!("W&B workspace update could not be queued");
    }
    Ok(next)
}

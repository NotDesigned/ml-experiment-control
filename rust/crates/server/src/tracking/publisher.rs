//! Mirror an Attempt's journal to its frozen W&B destination. Persist the
//! pending range before logging and verify event identities in remote history
//! before advancing. The journal remains authoritative.
use super::{Error, Result, Runtime, transport::Sdk};
use crate::background::Worker;
use crate::records::{RecordGuard, Store};
use ml_exp_core::{
    records::{RunKind, Scope},
    tracking::{
        self,
        publication::{self, Progress, PublicationState, Step},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
mod delivery;
mod session;
use session::{Next, Session};

/// Unknown fields are ignored, so the reservations, repair records and
/// duplicate counts an earlier release saved still load; they are dropped on
/// the next save.
#[derive(Default, Serialize, Deserialize)]
struct Saved {
    #[serde(default)]
    state: PublicationState,
    #[serde(default)]
    remote_finished: bool,
    #[serde(default)]
    ever_opened: bool,
    /// High-water mark captured before the remote finish. Unlike the current
    /// journal total this cannot include rows that raced with finish().
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finished_through: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_exit: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending: Option<delivery::Window>,
    /// The last sequence skipped without opening an on-metric Run. A late
    /// first metric can start that Run without reopening a real finished one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    skipped_through: Option<i64>,
    /// W&B no longer has a Run this scope had opened: a person deleted it. It is
    /// never recreated, so the scope stops here and shows why.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    remote_missing: bool,
    /// The SHA256 of the exclusion list this state publishes a rebuilt W&B Run
    /// for. A server that predates rebuilds cannot load it, so it never sends the
    /// excluded names to the new id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wandb_rebuild: Option<String>,
}
pub struct Publisher {
    _views: Option<Worker>,
    _worker: Worker,
}
/// Publication depends on frozen Run authority and a local journal, never on
/// a particular scheduler or a worker's ability to reach W&B directly.
pub trait Source: Send + Sync {
    fn publisher_leader(&self) -> Result<ml_exp_io::directory::FileLock>;
    fn publisher_store(&self) -> Result<Store>;
    fn tracking_journal(&self, project: &str, run: &str) -> Result<Store>;
    fn publication_scopes(&self, store: &Store) -> Result<BTreeSet<String>> {
        candidate_scopes(store)
    }
    /// The terminal state the provider has proven for this Attempt, so its worker
    /// can no longer write. None while it may still run, or with no provider.
    fn provider_terminal(
        &self,
        _project: &str,
        _run: &str,
        _attempt: &str,
    ) -> Result<Option<String>> {
        Ok(None)
    }
}
impl Source for crate::backends::slurm::service::Service {
    fn publisher_leader(&self) -> Result<ml_exp_io::directory::FileLock> {
        self.publisher_leader().map_err(why!(Error::Storage))
    }
    fn publisher_store(&self) -> Result<Store> {
        self.publisher_store().map_err(why!(Error::Storage))
    }
    fn tracking_journal(&self, project: &str, run: &str) -> Result<Store> {
        self.tracking_journal(project, run)
            .map_err(why!(Error::Identity))
    }
}
impl Source for crate::api::Api {
    fn publisher_leader(&self) -> Result<ml_exp_io::directory::FileLock> {
        if let Some(service) = self.submissions() {
            Source::publisher_leader(&*service)
        } else if let Some(service) = self.cloud() {
            Source::publisher_leader(&*service)
        } else {
            self.local_publisher_leader()
        }
    }
    fn publisher_store(&self) -> Result<Store> {
        if let Some(service) = self.submissions() {
            Source::publisher_store(&*service)
        } else if let Some(service) = self.cloud() {
            Source::publisher_store(&*service)
        } else {
            self.local_publisher_store()
        }
    }
    fn tracking_journal(&self, project: &str, run: &str) -> Result<Store> {
        if self.run_kind(project, run).map_err(why!(Error::Identity))? == RunKind::Cloud {
            let service = self.cloud().ok_or(Error::Configuration)?;
            service
                .validate_run(project, run)
                .map_err(why!(Error::Identity))?;
            return Source::tracking_journal(&*service, project, run);
        }
        if let Some(store) = self
            .local_journal(project, run)
            .map_err(why!(Error::Identity))?
        {
            return Ok(store);
        }
        self.submissions()
            .ok_or(Error::Configuration)
            .and_then(|s| Source::tracking_journal(&*s, project, run))
    }
    fn provider_terminal(&self, project: &str, run: &str, attempt: &str) -> Result<Option<String>> {
        if self.run_kind(project, run).map_err(why!(Error::Identity))? != RunKind::Cloud {
            return Ok(None);
        }
        let service = self.cloud().ok_or(Error::Configuration)?;
        Source::provider_terminal(&*service, project, run, attempt)
    }
}
impl Publisher {
    pub fn start(service: Arc<dyn Source>, runtime: Runtime) -> Result<Self> {
        if !runtime.config.enabled {
            return Err(Error::Configuration);
        }
        let leader = service.publisher_leader().map_err(why!(Error::Storage))?;
        let store = service.publisher_store().map_err(why!(Error::Storage))?;
        let views = super::workspace::start(&store, runtime.clone())
            .map_err(|_| eprintln!("W&B workspace worker unavailable"))
            .ok();
        let worker = Worker::spawn("native-wandb", move |stop| {
            let flag = stop.flag();
            // Moved in by name: the flock must live as long as this thread.
            let _leader = leader;
            let start = Instant::now();
            let clock = || start.elapsed().as_secs();
            let mut queue = super::queue::Queue::default();
            let mut session = Session::default();
            while !stop.requested() {
                let Some(scope) = queue.next(&store, &clock, || {
                    let scopes = service.publication_scopes(&store).ok()?;
                    session.retain(&scopes);
                    Some(scopes)
                }) else {
                    if !stop.pause() {
                        break;
                    }
                    continue;
                };
                if queue.can_defer(&scope, &*service) {
                    queue.idle(&scope, clock());
                    continue;
                }
                let outcome =
                    publish_scope(&*service, &store, &runtime, &mut session, &scope, flag);
                let now = clock();
                match &outcome {
                    Ok(Next::More) => queue.backlog(&scope, now),
                    Ok(Next::Verify) => queue.verify(&scope, now),
                    Ok(Next::Idle) => queue.idle(&scope, now),
                    Err(_) => queue.failed(&scope, now),
                }
                match outcome {
                    Err(error) if !stop.requested() => {
                        record_failure(&store, &scope, &mut session, &error);
                    }
                    _ => {}
                }
            }
            session.shutdown();
        })
        .map_err(why!(Error::Transport))?;
        Ok(Self {
            _views: views,
            _worker: worker,
        })
    }
}
fn candidate_scopes(store: &Store) -> Result<BTreeSet<String>> {
    store.wandb_candidates().map_err(why!(Error::Storage))
}
fn record_failure(store: &Store, scope: &str, session: &mut Session, error: &Error) {
    // A complete per-Run error frame leaves the pipe usable. A broken pipe does
    // not: the child is dropped. Pending windows survive and are checked first.
    if matches!(error, Error::Transport | Error::SdkMissing) {
        session.lost();
    }
    let _ = failure(store, scope, error);
}
fn failure(store: &Store, scope: &str, error: &Error) -> Result<()> {
    let parsed = Scope::parse(scope).map_err(why!(Error::Identity))?;
    let guard = store
        .guard(&parsed.project, &parsed.run)
        .map_err(why!(Error::Storage))?;
    let (at, _) = crate::projects::transition_context().map_err(why!(Error::Storage))?;
    let code = match error {
        Error::SdkMissing => "WANDB_SDK_NOT_INSTALLED",
        Error::Identity => "PUBLICATION_STATE_INVALID",
        Error::SdkRequest(code) => code,
        Error::Publication(code) => code,
        _ => "PUBLISHER_UNAVAILABLE",
    };
    store
        .publication_failure(&guard, scope, code, &at)
        .map_err(why!(Error::Storage))
}
fn publish_scope(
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
        .map_err(why!(Error::Publication("JOURNAL_AUTHORITY_UNAVAILABLE")))?;
    // Only a gate on finishing: an unreadable provider record leaves rows publishing.
    let ended = parsed.attempt.as_str().and_then(|attempt| {
        service
            .provider_terminal(&parsed.project, &parsed.run, attempt)
            .ok()
            .flatten()
    });
    publish_ended(store, runtime, session, scope, ended.as_deref(), cancelled)
}
#[cfg(test)]
fn publish_bound(
    store: &Store,
    runtime: &Runtime,
    session: &mut Session,
    scope: &str,
    cancelled: &AtomicBool,
) -> Result<Next> {
    publish_ended(store, runtime, session, scope, None, cancelled)
}
/// One scope and what this visit knows about it.
struct Visit<'a, 'g> {
    store: &'a Store,
    guard: &'a RecordGuard<'g>,
    scope: &'a str,
    wandb_id: &'a str,
    at: &'a str,
    total: i64,
}
/// `ended` is the provider's proven terminal state of the scope's Attempt. A job the
/// provider stopped (preempted, killed, timed out) never writes METRICS_DRAINED, yet
/// its worker can no longer write either, so its W&B Run is finished as failed once
/// every journal row is sent. No lifecycle event is invented for it.
fn publish_ended(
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
            return Ok(Next::Idle);
        }
        saved.skipped_through = None;
        saved.remote_finished = false;
        saved.state.finished = false;
        reopened = true;
    }
    let (at, _) = crate::projects::transition_context().map_err(why!(Error::Storage))?;
    let visit = Visit {
        store,
        guard: &guard,
        scope,
        wandb_id,
        at: &at,
        total,
    };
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
                let gpus = binding
                    .pointer("/config/resources/gpus")
                    .and_then(Value::as_u64);
                let code = binding["config"]
                    .get("code_source_id")
                    .or_else(|| binding["config"].get("source_id"))
                    .and_then(Value::as_str)
                    .map(|s| s.strip_prefix("source.").unwrap_or(s));
                match (gpus, code) {
                    (Some(g), Some(c)) => Some(format!(
                        "continued from {parent} -> {} ({g} GPU, code={})",
                        parsed.run,
                        &c[..c.len().min(8)]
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
            // A just-created Run may not be visible to the public API yet.
            if let Some(w) = &saved.pending {
                if delivery::now()?.saturating_sub(w.issued) < 120 {
                    return Ok(Next::Verify);
                }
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
fn carry_legacy(visit: &Visit<'_, '_>, state: &PublicationState, confirmed: i64) -> Result<i64> {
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
fn send(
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
    let rules = super::publication_rules(&binding).map_err(why!(Error::Identity))?;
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
    if let Some(step) = latest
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
    if super::workspace::automatic(store, &binding, &rules, &display, &events).is_err() {
        eprintln!("W&B workspace update could not be queued");
    }
    Ok(next)
}
/// Finish the W&B Run: `finished` for a Run that succeeded, `failed` otherwise.
fn finish(
    visit: &Visit<'_, '_>,
    runtime: &Runtime,
    session: &mut Session,
    saved: &mut Saved,
    mut job: Value,
    exit_code: i32,
    cancelled: &AtomicBool,
) -> Result<Next> {
    job["operation"] = json!("finish");
    job["exit_code"] = json!(exit_code);
    let finished = session.call(runtime, &job, cancelled)?;
    if finished["finished"] != true {
        return Err(Error::Transport);
    }
    saved.ever_opened = true;
    saved.finished_through = Some(visit.total);
    saved.last_exit = Some(exit_code);
    saved.remote_finished = true;
    saved.state.finished = true;
    save(visit, saved, "FINISHED", None)?;
    Ok(Next::Idle)
}
/// Every name this journal summarizes. The SDK deletes only those it holds, so
/// a name with no valid value loses its stale summary and other keys stay.
fn summary_names(display: &Value) -> Vec<String> {
    let names: BTreeSet<_> = display["series"]
        .as_object()
        .into_iter()
        .flat_map(|series| series.values())
        .filter_map(|row| row["result"].as_str().map(String::from))
        .collect();
    names.into_iter().collect()
}
fn history_error(error: tracking::Error) -> Error {
    match error {
        tracking::Error::Display(code @ "DISPLAY_NAME_CONFLICT") => Error::Publication(code),
        _ => Error::Publication("JOURNAL_HISTORY_PROJECTION_INVALID"),
    }
}
fn advance(visit: &Visit<'_, '_>, through: i64, display: bool) -> Result<()> {
    visit
        .store
        .advance_publication(
            visit.guard,
            visit.scope,
            visit.wandb_id,
            through,
            display,
            visit.at,
        )
        .map_err(why!(Error::Storage))
}
fn save(visit: &Visit<'_, '_>, saved: &Saved, status: &str, error: Option<&str>) -> Result<()> {
    visit
        .store
        .save_publication_state(
            visit.guard,
            visit.scope,
            &serde_json::to_value(saved).map_err(why!(Error::Identity))?,
            status,
            error,
            visit.at,
        )
        .map_err(why!(Error::Storage))
}

#[cfg(test)]
mod tests;

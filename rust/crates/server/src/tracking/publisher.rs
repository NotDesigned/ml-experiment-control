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

mod ended;
mod finishing;
use ended::publish_ended;
use finishing::{advance, finish, history_error, save, summary_names};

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

#[cfg(test)]
mod tests;

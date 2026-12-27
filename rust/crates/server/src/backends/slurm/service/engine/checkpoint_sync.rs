//! Slurm checkpoint reconciliation. The existing observer discovers authorized
//! Attempts. A separate cancellable loop runs gateway I/O without the scheduler
//! lock. Checkpoint registrations and verified receipts are the durable cursors.
use super::*;
use crate::{background::Worker, checkpoints::Store};
use ml_exp_core::{
    checkpoints::{self, archive::Receipt},
    first_submission::native::creation::{CheckpointArchiveMode as Mode, Request},
    slurm::{
        delivery::Frozen,
        staging::{CheckpointSync, SyncResult},
    },
};
use std::{
    collections::BTreeSet,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

mod upload;

/// A long automatic upload must not block an explicitly requested backfill, and no upload
/// may hold up the clean-up of what is archived: a copy takes minutes on a slow line.
/// One owner per action even if discovery and the HTTP caller race. All
/// workers use the same durable registrations and never hold the queue over I/O.
#[derive(Default)]
pub(super) struct Queues {
    automatic: BTreeSet<String>,
    backfill: BTreeSet<String>,
    /// Attempts whose job still runs, as the last discovery saw it.
    live: BTreeSet<String>,
    /// Attempts whose every checkpoint has its copy, so that only the clean-up is left.
    drained: BTreeSet<String>,
    /// Actions that a worker serves now. A job can end while its last upload runs, and the
    /// worker of the ended Attempts must not begin the same Attempt beside it.
    served: BTreeSet<String>,
}

#[derive(Clone, Copy)]
enum Kind {
    Automatic,
    Backfill,
}

/// What is left to do for an automatic Attempt. Each has a worker of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Running,
    Ended,
    Drained,
}

/// One action in the hands of one worker.
struct Turn<'a> {
    queue: &'a std::sync::Mutex<Queues>,
    action: String,
}
impl<'a> Turn<'a> {
    fn take(queue: &'a std::sync::Mutex<Queues>, action: &str) -> Option<Self> {
        let action = action.to_owned();
        let taken = queue.lock().ok()?.served.insert(action.clone());
        taken.then_some(Self { queue, action })
    }
}
impl Drop for Turn<'_> {
    fn drop(&mut self) {
        if let Ok(mut queue) = self.queue.lock() {
            queue.served.remove(&self.action);
        }
    }
}

impl Queues {
    fn actions(&mut self, kind: Kind) -> &mut BTreeSet<String> {
        match kind {
            Kind::Automatic => &mut self.automatic,
            Kind::Backfill => &mut self.backfill,
        }
    }

    fn stage(&self, action: &str) -> Stage {
        if self.live.contains(action) {
            Stage::Running
        } else if self.drained.contains(action) {
            Stage::Drained
        } else {
            Stage::Ended
        }
    }

    fn waiting(&self, kind: Kind, stage: Option<Stage>) -> Vec<String> {
        let actions = match kind {
            Kind::Automatic => &self.automatic,
            Kind::Backfill => &self.backfill,
        };
        actions
            .iter()
            .filter(|action| stage.is_none_or(|stage| self.stage(action) == stage))
            .cloned()
            .collect()
    }

    fn forget(&mut self, kind: Kind, action: &str) {
        self.actions(kind).remove(action);
        self.drained.remove(action);
    }

    fn mark(&mut self, action: &str, live: bool) {
        if live {
            self.live.insert(action.to_owned());
        } else {
            self.live.remove(action);
        }
    }

    fn schedule(&mut self, action: &str, status: Option<&Value>, has_glob: bool) {
        if status.is_some_and(|v| v["complete"] == true && v["retention_pending"] != true)
            || self.automatic.contains(action)
            || self.backfill.contains(action)
        {
            return;
        }
        if status.is_some_and(|s| s["backfill"] == true) {
            self.backfill.insert(action.to_owned());
        } else if has_glob {
            self.automatic.insert(action.to_owned());
            if status.is_some_and(|s| s["complete"] == true) {
                self.drained.insert(action.to_owned());
            }
        }
    }
}

enum Progress {
    Watching,
    More,
    Complete,
}

fn status_name(prepared: &Prepared) -> Result<String> {
    let b = &prepared.binding;
    Ok(format!(
        "{}.checkpoints.json",
        native::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?
    ))
}

fn mode_and_glob(manifest: &Value) -> Result<(&str, Mode)> {
    let creation = &manifest["native_creation"];
    let pattern = creation["checkpoint_glob"]
        .as_str()
        .ok_or(Error::Authority)?;
    checkpoints::validate_glob(pattern).map_err(|_| Error::Authority)?;
    let mode = serde_json::from_value(creation["checkpoint_archive"].clone())
        .map_err(|_| Error::Authority)?;
    Ok((pattern, mode))
}

// Legacy managed attempts did not copy their checkpoint policy into the
// manifest. Admit only the original, hash-bound pattern, never a client path.
fn backfill_pattern(manifest: &Value, project: &str, request: &Request) -> Result<String> {
    let creation = &manifest["native_creation"];
    if !creation["checkpoint_glob"].is_null()
        || !creation["state_retention"].is_null()
        || creation["periodic_eval"] == true
        || request.checkpoint_archive == Some(Mode::Off)
        || request.no_checkpoints
    {
        return Err(Error::Admission(native::Error(
            "backfill requires a legacy Slurm run without automatic scanning, opt-out or retention",
        )));
    }
    if creation["request_sha256"] != request.identity(project)? {
        return Err(Error::Authority);
    }
    let pattern = request
        .checkpoint_glob
        .clone()
        .ok_or(Error::Admission(native::Error(
            "the original request has no checkpoint glob",
        )))?;
    checkpoints::validate_glob(&pattern).map_err(|_| Error::Authority)?;
    Ok(pattern)
}

fn pending(rows: &[(Value, Option<Receipt>)], mode: Mode, final_scan: bool) -> Option<&Value> {
    let step = |(doc, _): &&(Value, Option<Receipt>)| doc["step"].as_u64();
    let row = match mode {
        Mode::Off => None,
        Mode::Final if final_scan => rows.iter().max_by_key(step),
        Mode::Final => None,
        Mode::All => rows
            .iter()
            .filter(|(_, receipt)| receipt.is_none())
            .max_by_key(step),
    }?;
    row.1.is_none().then_some(&row.0)
}

// A gateway report alone cannot authorize a receipt. The worker must hash
// the registered files and the store must independently confirm every part.
pub(super) fn verified_receipt(
    doc: &Value,
    context: &checkpoints::Context,
    id: &str,
    file_sha256: &[String],
    part_crc64: Vec<u64>,
    verify: impl FnOnce(&Value, &[u64]) -> Result<bool>,
) -> Result<Receipt> {
    let (_, m) = checkpoints::validate_document(doc, Some(context), Some(id))
        .map_err(|_| Error::CheckpointConflict)?;
    if !m.files.iter().map(|f| &f.sha256).eq(file_sha256.iter()) || !verify(doc, &part_crc64)? {
        return Err(Error::CheckpointConflict);
    }
    let (now, _) = crate::projects::transition_context().map_err(|_| Error::Configuration)?;
    Receipt::new(doc, &now, part_crc64).map_err(|_| Error::CheckpointConflict)
}

/// A registry that another writer holds for a moment says nothing about a checkpoint.
fn refused(error: crate::checkpoints::Error) -> Error {
    match error {
        crate::checkpoints::Error::Busy => Error::Busy,
        _ => Error::CheckpointConflict,
    }
}

// Training can delete an older weight before it is uploaded. The registry refuses
// to withdraw the newest step, so a lost final checkpoint stays an error.
fn withdraw_vanished(
    registry: &Store,
    context: &checkpoints::Context,
    id: &str,
    now: &str,
) -> Result<Progress> {
    if registry
        .withdraw_vanished(context, id, now)
        .map_err(refused)?
    {
        Ok(Progress::More)
    } else {
        Err(Error::CheckpointMissing)
    }
}

impl Service {
    pub(super) fn checkpoint_status(&self, prepared: &Prepared) -> Result<Option<Value>> {
        let name = status_name(prepared)?;
        match self.slots.read_regular(OsStr::new(&name), 4096) {
            Ok(bytes) => {
                let status: Value = serde_json::from_slice(&bytes).map_err(|_| Error::Authority)?;
                if status["attempt_sha256"] != prepared.binding.attempt_sha256 {
                    return Err(Error::Authority);
                }
                Ok(Some(status))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(_) => Err(Error::Authority),
        }
    }

    fn legacy_pattern(&self, prepared: &Prepared, manifest: &Value) -> Result<String> {
        let b = &prepared.binding;
        let root = self
            .creation_root(&b.project)?
            .child(OsStr::new(&b.run_id), false)
            .map_err(|_| Error::Authority)?;
        let request: Request =
            serde_json::from_value(super::creation::read_json(&root, "request.json")?)
                .map_err(|_| Error::Authority)?;
        if request.run_id != b.run_id
            || request.executor != prepared.request.intent().target.backend_id
        {
            return Err(Error::Authority);
        }
        backfill_pattern(manifest, &b.project, &request)
    }

    /// Opt into one final archive on an ended, pre-scanner managed attempt.
    /// Only queue work here. SSH and OSS remain in the dedicated backfill worker.
    pub(crate) fn archive_final(&self, project: &str, run: &str, attempt: &str) -> Result<Value> {
        self.validate_workspace(project, run)?;
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or(Error::Missing)?;
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        let backend = self
            .backends
            .get(&prepared.request.intent().target.backend_id)
            .ok_or(Error::Configuration)?;
        if !self.supports_scanning(backend)
            || !self.supports_archive_restore(backend)
            || prepared.binding.attempt_id != attempt
            || self.actions.observe(action)?["execution"]["status"] != "VERIFIED"
            || !self
                .scheduler_observation(&prepared)?
                .is_some_and(|s| s.observation.status.state.is_terminal())
        {
            return Err(Error::Admission(native::Error(
                "archive-final requires a terminal managed Slurm attempt with checkpoint scanning and OSS enabled",
            )));
        }
        let (raw, _) = prepared
            .request
            .prepared_content()
            .ok_or(Error::Authority)?;
        let manifest: Value = serde_json::from_str(raw).map_err(|_| Error::Authority)?;
        self.legacy_pattern(&prepared, &manifest)?;
        let frozen = Frozen::from_document(&manifest)
            .map_err(|_| Error::Authority)?
            .ok_or(Error::Authority)?;
        if backend
            .delivery
            .as_ref()
            .is_none_or(|d| d.root != frozen.root)
            || backend.profile.target != prepared.request.intent().target
            || backend.profile.run_root != prepared.request.intent().staging.runs_root
        {
            return Err(Error::Authority);
        }
        self.request_backfill(&prepared)?;
        self.checkpoints(project, run, attempt, None)
    }

    fn request_backfill(&self, prepared: &Prepared) -> Result<()> {
        let _lock = self.lock()?;
        if self.checkpoint_status(prepared)?.is_none() {
            let (now, _) =
                crate::projects::transition_context().map_err(|_| Error::Configuration)?;
            self.save_checkpoint_status(
                prepared,
                &json!({
                    "status":"PENDING", "phase":"BACKFILL", "backfill":true,
                    "failures":0, "complete":false, "updated_at":now,
                    "attempt_sha256":prepared.binding.attempt_sha256
                }),
            )?;
        }
        self.schedule_checkpoint_sync(prepared, false);
        Ok(())
    }

    pub(super) fn schedule_checkpoint_sync(&self, prepared: &Prepared, live: bool) {
        if !self.checkpoint_polling.load(Ordering::Relaxed) {
            return;
        }
        let Some((manifest, _)) = prepared.request.prepared_content() else {
            return;
        };
        let Some(action) = prepared.plan["action_id"].as_str() else {
            return;
        };
        let Ok(status) = self.checkpoint_status(prepared) else {
            return;
        };
        if let Ok(mut queues) = self.checkpoint_queue.lock() {
            queues.schedule(
                action,
                status.as_ref(),
                manifest.contains("\"checkpoint_glob\""),
            );
            queues.mark(action, live);
        }
    }

    pub(super) fn start_checkpoint_sync(self: &Arc<Self>) -> Result<[Worker; 4]> {
        self.start_checkpoint_workers(Self::checkpoint_tick)
    }

    fn start_checkpoint_workers<F>(self: &Arc<Self>, tick: F) -> Result<[Worker; 4]>
    where
        F: Fn(&Self, &str, &AtomicBool) -> Result<Option<u64>> + Clone + Send + 'static,
    {
        // A running trainer may delete a checkpoint before its copy exists, so nothing
        // that belongs to an ended Attempt comes before it.
        let automatic = |name: &str, stage: Stage| {
            self.checkpoint_worker(name, Kind::Automatic, Some(stage), tick.clone())
        };
        let running = automatic("slurm-checkpoints", Stage::Running)?;
        let ended = automatic("slurm-ended", Stage::Ended)?;
        let drained = automatic("slurm-clean-up", Stage::Drained)?;
        let backfill = self.checkpoint_worker("slurm-backfill", Kind::Backfill, None, tick)?;
        self.checkpoint_polling.store(true, Ordering::Relaxed);
        Ok([running, ended, drained, backfill])
    }

    fn checkpoint_worker(
        self: &Arc<Self>,
        name: &str,
        kind: Kind,
        stage: Option<Stage>,
        tick: impl Fn(&Self, &str, &AtomicBool) -> Result<Option<u64>> + Send + 'static,
    ) -> Result<Worker> {
        let service = Arc::clone(self);
        Worker::spawn(name, move |stop| {
            let mut next = BTreeMap::<String, Instant>::new();
            while !stop.requested() {
                let waiting = service
                    .checkpoint_queue
                    .lock()
                    .map_or_else(|_| Vec::new(), |queue| queue.waiting(kind, stage));
                next.retain(|action, _| waiting.binary_search(action).is_ok());
                for action in waiting {
                    if stop.requested() {
                        break;
                    }
                    if next.get(&action).is_some_and(|due| *due > Instant::now()) {
                        continue;
                    }
                    let Some(_turn) = Turn::take(&service.checkpoint_queue, &action) else {
                        continue;
                    };
                    let delay = match tick(&service, &action, stop.flag()) {
                        Ok(Some(delay)) => delay,
                        Ok(None) | Err(Error::Missing) => {
                            if let Ok(mut queue) = service.checkpoint_queue.lock() {
                                queue.forget(kind, &action);
                            }
                            next.remove(&action);
                            continue;
                        }
                        Err(_) => 60,
                    };
                    next.insert(action, Instant::now() + Duration::from_secs(delay));
                }
                if !stop.pause() {
                    break;
                }
            }
        })
        .map_err(|_| Error::Configuration)
    }
}

#[cfg(test)]
mod model_tests;

#[cfg(test)]
mod tests;

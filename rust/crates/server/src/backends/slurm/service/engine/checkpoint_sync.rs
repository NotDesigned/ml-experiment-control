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

/// A long automatic upload must not block an explicitly requested backfill.
/// One owner per action even if discovery and the HTTP caller race. Both
/// workers use the same durable registrations and never hold the queue over I/O.
#[derive(Default)]
pub(super) struct Queues {
    automatic: BTreeSet<String>,
    backfill: BTreeSet<String>,
}

#[derive(Clone, Copy)]
enum Kind {
    Automatic,
    Backfill,
}

impl Queues {
    fn actions(&mut self, kind: Kind) -> &mut BTreeSet<String> {
        match kind {
            Kind::Automatic => &mut self.automatic,
            Kind::Backfill => &mut self.backfill,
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
fn verified_receipt(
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
        .map_err(|_| Error::CheckpointConflict)?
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
        self.schedule_checkpoint_sync(prepared);
        Ok(())
    }

    pub(super) fn schedule_checkpoint_sync(&self, prepared: &Prepared) {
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
        }
    }

    pub(super) fn start_checkpoint_sync(self: &Arc<Self>) -> Result<[Worker; 2]> {
        self.start_checkpoint_workers(Self::checkpoint_tick)
    }

    fn start_checkpoint_workers<F>(self: &Arc<Self>, tick: F) -> Result<[Worker; 2]>
    where
        F: Fn(&Self, &str, &AtomicBool) -> Result<Option<u64>> + Clone + Send + 'static,
    {
        let automatic =
            self.checkpoint_worker("slurm-checkpoints", Kind::Automatic, tick.clone())?;
        let backfill = self.checkpoint_worker("slurm-backfill", Kind::Backfill, tick)?;
        self.checkpoint_polling.store(true, Ordering::Relaxed);
        Ok([automatic, backfill])
    }

    fn checkpoint_worker(
        self: &Arc<Self>,
        name: &str,
        kind: Kind,
        tick: impl Fn(&Self, &str, &AtomicBool) -> Result<Option<u64>> + Send + 'static,
    ) -> Result<Worker> {
        let service = Arc::clone(self);
        Worker::spawn(name, move |stop| {
            let mut next = BTreeMap::<String, Instant>::new();
            while !stop.requested() {
                let Ok(actions) = service
                    .checkpoint_queue
                    .lock()
                    .map(|mut q| q.actions(kind).clone())
                else {
                    break;
                };
                for action in actions {
                    if stop.requested() {
                        return;
                    }
                    if next.get(&action).is_some_and(|due| *due > Instant::now()) {
                        continue;
                    }
                    let result = tick(&service, &action, stop.flag());
                    let delay = match result {
                        Ok(Some(delay)) => delay,
                        Ok(None) | Err(Error::Missing) => {
                            if let Ok(mut queue) = service.checkpoint_queue.lock() {
                                queue.actions(kind).remove(&action);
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

    fn checkpoint_tick(&self, action: &str, stop: &AtomicBool) -> Result<Option<u64>> {
        let prepared = self.load(action)?;
        let prev = self.checkpoint_status(&prepared)?;
        let backfill = prev.as_ref().is_some_and(|s| s["backfill"] == true);
        let complete = prev.as_ref().is_some_and(|v| v["complete"] == true);
        if complete && prev.as_ref().is_none_or(|v| v["retention_pending"] != true) {
            return Ok(None);
        }
        if self.actions.observe(action)?["execution"]["status"] != "VERIFIED" {
            return Ok(None);
        }
        let mut phase = "SCAN";
        let result = if complete {
            Ok(Progress::Complete)
        } else {
            let retrying = prev
                .as_ref()
                .is_some_and(|s| s["failures"].as_u64().is_some_and(|n| n > 0));
            self.sync_checkpoint(&prepared, stop, &mut phase, backfill, retrying)
        };
        // Save completion BEFORE the first destructive operation. A lost SSH
        // response can leave state absent and must never restart discovery.
        if !backfill && !complete && matches!(&result, Ok(Progress::Complete)) {
            let (now, _) =
                crate::projects::transition_context().map_err(|_| Error::Configuration)?;
            self.save_checkpoint_status(&prepared,&json!({"status":"COMPLETE","phase":"SCAN","failures":0,"updated_at":now,"complete":true,"retention_pending":true,"attempt_sha256":prepared.binding.attempt_sha256}))?;
        }
        if stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let mut failures = 0;
        let drained = matches!(&result, Ok(Progress::Complete));
        let retention = if !backfill && (drained || matches!(&result, Ok(Progress::Watching))) {
            self.reconcile_retention(&prepared, drained, stop)
                .unwrap_or_else(|error| {
                    eprintln!("Slurm retention {action}: {error}");
                    Some(120)
                })
        } else {
            None
        };
        let (status, delay) = match result {
            Ok(Progress::Complete) => ("COMPLETE", retention),
            Ok(Progress::Watching) => ("WATCHING", Some(15)),
            Ok(Progress::More) => ("PENDING", Some(1)),
            Err(error) => {
                failures = prev
                    .and_then(|v| v["failures"].as_u64())
                    .unwrap_or_default()
                    .saturating_add(1);
                eprintln!("Slurm checkpoint {action} {phase}: {error}");
                ("RETRY_PENDING", Some(15 << failures.min(5)))
            }
        };
        let (now, _) = crate::projects::transition_context().map_err(|_| Error::Configuration)?;
        let report = json!({"status":status,"phase":phase,"backfill":backfill,"failures":failures,"updated_at":now,"complete":drained,"retention_pending":drained && retention.is_some(),"attempt_sha256":prepared.binding.attempt_sha256});
        self.save_checkpoint_status(&prepared, &report)?;
        Ok(delay)
    }

    fn save_checkpoint_status(&self, prepared: &Prepared, report: &Value) -> Result<()> {
        self.slots
            .replace_regular(
                OsStr::new(&status_name(prepared)?),
                &serde_json::to_vec(&report).map_err(|_| Error::Authority)?,
            )
            .map_err(|_| Error::Authority)
    }

    fn sync_checkpoint(
        &self,
        prepared: &Prepared,
        stop: &AtomicBool,
        phase: &mut &'static str,
        backfill: bool,
        retrying: bool,
    ) -> Result<Progress> {
        let intent = prepared.request.intent();
        let backend = self
            .backends
            .get(&intent.target.backend_id)
            .ok_or(Error::Configuration)?;
        let (raw, _) = prepared
            .request
            .prepared_content()
            .ok_or(Error::Authority)?;
        let manifest: Value = serde_json::from_str(raw).map_err(|_| Error::Authority)?;
        let legacy;
        let (pattern, mode) = if backfill {
            self.require_live(&prepared.binding.project, &prepared.binding.run_id)?;
            legacy = self.legacy_pattern(prepared, &manifest)?;
            (legacy.as_str(), Mode::Final)
        } else {
            mode_and_glob(&manifest)?
        };
        let frozen = Frozen::from_document(&manifest)
            .map_err(|_| Error::Authority)?
            .ok_or(Error::Authority)?;
        if backend.profile.target != intent.target
            || intent.staging.runs_root != backend.profile.run_root
            || backend
                .delivery
                .as_ref()
                .is_none_or(|d| d.root != frozen.root)
        {
            return Err(Error::Authority);
        }
        let context = self.checkpoint_context(prepared)?;
        let terminal = self
            .scheduler_observation(prepared)?
            .is_some_and(|s| s.observation.status.state.is_terminal());
        let registry = Store::open_existing(&self.settings.registry_root)
            .map_err(|_| Error::CheckpointConflict)?;
        let mut rows = registry
            .list_archived(&context)
            .map_err(|_| Error::CheckpointConflict)?;
        let mut registered = BTreeSet::new();
        let mut next_step = 1;
        for (doc, _) in &rows {
            let (_, m) = checkpoints::validate_document(doc, Some(&context), None)
                .map_err(|_| Error::CheckpointConflict)?;
            next_step = next_step.max(m.step.saturating_add(1));
            registered.extend(m.files.into_iter().map(|file| file.path));
        }
        if backfill
            && (!terminal
                || !self.supports_scanning(backend)
                || !self.supports_archive_restore(backend))
        {
            return Err(Error::Authority);
        }
        let worker = if backfill || (terminal && retrying && self.supports_scanning(backend)) {
            // Old training workers predate the gateway scan protocol or cannot
            // report a deleted file. Use the current verified helper without
            // changing the training binding.
            *phase = "WORKER";
            let (settings, sha) = self.delivery_offer(backend).ok_or(Error::Configuration)?;
            let current = settings
                .freeze(&sha, None)
                .map_err(|_| Error::Configuration)?;
            self.ensure_worker(backend, &current, false, stop)?;
            *phase = "SCAN";
            current.worker_path()
        } else {
            frozen.worker_path()
        };
        let scan = CheckpointSync::Scan {
            state_root: context.state_root.clone(),
            pattern: pattern.into(),
            registered,
            next_step,
        };
        let reply = self.sync_gateway(backend, &worker, scan, stop)?;
        let project = &context.project;
        let run = &context.run_id;
        let check_live = || {
            self.fence
                .existing_observation_guard(project, run)
                .map_err(|_| Error::Authority)
        };
        let found = match reply {
            SyncResult::Ready(ready) => {
                *phase = "REGISTER";
                let m = checkpoints::manifest(&ready).map_err(|_| Error::CheckpointConflict)?;
                if m.files.is_empty() {
                    return Err(Error::CheckpointConflict);
                }
                let (now, _) =
                    crate::projects::transition_context().map_err(|_| Error::Configuration)?;
                let guard = check_live()?;
                guard
                    .require_observed_live(project, run)
                    .map_err(|_| Error::Authority)?;
                let record = registry
                    .register(&context, &ready, &now)
                    .map_err(|_| Error::CheckpointConflict)?;
                rows.push((record, None));
                true
            }
            SyncResult::Idle => false,
            _ => return Err(Error::CheckpointConflict),
        };
        let final_scan = terminal && !found;
        if let Some(doc) = pending(&rows, mode, final_scan) {
            *phase = "UPLOAD";
            let builder = self.runtime_builder.as_ref().ok_or(Error::Configuration)?;
            let id = doc["checkpoint_id"]
                .as_str()
                .ok_or(Error::CheckpointConflict)?;
            let request = {
                let guard = check_live()?;
                guard
                    .require_observed_live(project, run)
                    .map_err(|_| Error::Authority)?;
                let row = registry
                    .archived(&context, id)
                    .map_err(|_| Error::CheckpointConflict)?
                    .ok_or(Error::CheckpointMissing)?;
                if row.0 != *doc {
                    return Err(Error::CheckpointConflict);
                }
                if row.1.is_some() {
                    return Ok(Progress::More);
                }
                builder.checkpoint_upload(doc)?
            };
            let (part_crc64, file_sha256) =
                match self.sync_gateway(backend, &worker, request, stop)? {
                    SyncResult::Uploaded {
                        part_crc64,
                        file_sha256,
                    } => (part_crc64, file_sha256),
                    SyncResult::Vanished => {
                        *phase = "WITHDRAW";
                        let guard = check_live()?;
                        guard
                            .require_observed_live(project, run)
                            .map_err(|_| Error::Authority)?;
                        let (now, _) = crate::projects::transition_context()
                            .map_err(|_| Error::Configuration)?;
                        return withdraw_vanished(&registry, &context, id, &now);
                    }
                    _ => return Err(Error::CheckpointConflict),
                };
            *phase = "VERIFY";
            let receipt =
                verified_receipt(doc, &context, id, &file_sha256, part_crc64, |d, parts| {
                    builder.verify_upload(d, parts)
                })?;
            let guard = check_live()?;
            guard
                .require_observed_live(project, run)
                .map_err(|_| Error::Authority)?;
            if manifest["native_creation"]["periodic_eval"] == true {
                let root = self
                    .creation_root(project)?
                    .child(OsStr::new(run), false)
                    .map_err(|_| Error::Authority)?;
                let parent: Request =
                    serde_json::from_value(super::creation::read_json(&root, "request.json")?)
                        .map_err(|_| Error::Authority)?;
                if manifest["native_creation"]["request_sha256"] != parent.identity(project)? {
                    return Err(Error::Authority);
                }
                crate::periodic::enqueue(
                    &self.settings.registry_root,
                    &parent,
                    &context,
                    &prepared.binding.run_sha256,
                    doc,
                )
                .map_err(|_| Error::Authority)?;
            }
            registry
                .record_archive(&context, &receipt)
                .map_err(|_| Error::CheckpointConflict)?;
            return Ok(Progress::More);
        }
        if found {
            Ok(Progress::More)
        } else if final_scan {
            Ok(Progress::Complete)
        } else {
            Ok(Progress::Watching)
        }
    }
}

#[cfg(test)]
mod model_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_queues_restore_only_requested_backfills_and_never_double_dispatch() {
        let mut queues = Queues::default();
        let requested = json!({"backfill":true,"complete":false});
        queues.schedule("auto", None, true);
        queues.schedule("old", None, false);
        queues.schedule(
            "done",
            Some(&json!({"backfill":true,"complete":true})),
            false,
        );
        queues.schedule("manual", Some(&requested), false);
        queues.schedule("manual", Some(&requested), false);
        queues.schedule("manual", None, true);
        queues.schedule(
            "prune",
            Some(&json!({"complete":true,"retention_pending":true})),
            true,
        );
        assert_eq!(
            *queues.actions(Kind::Backfill),
            BTreeSet::from(["manual".to_owned()])
        );
        queues.actions(Kind::Backfill).remove("manual");
        assert_eq!(
            *queues.actions(Kind::Automatic),
            BTreeSet::from(["auto".to_owned(), "prune".to_owned()])
        );
    }

    #[test]
    fn backfill_uses_only_the_original_legacy_glob_and_never_overrides_policy() {
        let mut request: Request = serde_json::from_value(json!({
            "run_id":"train","runtime_id":format!("runtime.{}","1".repeat(64)),
            "executor":"slurm-test","command":["train"],"resources":{"gpus":1,"cpus":2,"memory_gb":4},
            "walltime_seconds":300,"seed":42,"checkpoint_glob":"work/step_*.pt"
        })).unwrap();
        let mut manifest =
            json!({"native_creation":{"request_sha256":request.identity("demo").unwrap()}});
        assert_eq!(
            backfill_pattern(&manifest, "demo", &request).unwrap(),
            "work/step_*.pt"
        );
        assert!(backfill_pattern(&manifest, "other", &request).is_err());
        manifest["native_creation"]["checkpoint_glob"] = json!("work/step_*.pt");
        assert!(backfill_pattern(&manifest, "demo", &request).is_err());
        manifest["native_creation"]["checkpoint_glob"] = Value::Null;
        request.checkpoint_glob = Some("other/*.pt".into());
        assert!(backfill_pattern(&manifest, "demo", &request).is_err());
        request.checkpoint_archive = Some(Mode::Off);
        manifest["native_creation"]["request_sha256"] = json!(request.identity("demo").unwrap());
        assert!(backfill_pattern(&manifest, "demo", &request).is_err());
    }

    #[test]
    fn archive_policy_distinguishes_pending_receipts_and_final_drain() {
        let context = checkpoints::Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            source_id: format!("source.{}", "a".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            storage_scope: format!("storage.{}", "c".repeat(64)),
            state_root: "/shared/demo/train/attempts/attempt-001/state".into(),
        };
        let make = |step| {
            checkpoints::document(&context,&json!({"step":step,"files":[{"path":format!("work/step_{step}.pt"),"bytes":2,"sha256":"a".repeat(64)}]})).unwrap()
        };
        let mut rows = vec![(make(20), None), (make(10), None)];
        assert!(pending(&rows, Mode::Off, true).is_none());
        assert!(pending(&rows, Mode::Final, false).is_none());
        assert_eq!(pending(&rows, Mode::Final, true).unwrap()["step"], 20);
        assert_eq!(pending(&rows, Mode::All, false).unwrap()["step"], 20);
        rows[0].1 = Some(Receipt::new(&rows[0].0, "2026-12-19T00:00:00Z", vec![1]).unwrap());
        assert!(pending(&rows, Mode::Final, true).is_none());
        assert_eq!(pending(&rows, Mode::All, true).unwrap()["step"], 10);
    }

    #[test]
    fn deleted_older_weights_leave_the_queue_but_the_newest_never_does() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let store = Store::open(dir.path()).unwrap();
        let context = checkpoints::Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            source_id: format!("source.{}", "a".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            storage_scope: format!("storage.{}", "c".repeat(64)),
            state_root: "/shared/demo/train/attempts/attempt-001/state".into(),
        };
        let now = "2026-12-23T00:00:00Z";
        for step in [10, 20, 30] {
            let ready = json!({"step":step,"files":[
                {"path":format!("work/step_{step}.pt"),"bytes":1,"sha256":"a".repeat(64)}]});
            store.register(&context, &ready, now).unwrap();
        }
        let rows = || store.list_archived(&context).unwrap();
        let newest = pending(&rows(), Mode::All, true).unwrap().clone();
        assert_eq!(newest["step"], 30);
        let id = newest["checkpoint_id"].as_str().unwrap();
        assert!(matches!(
            withdraw_vanished(&store, &context, id, now),
            Err(Error::CheckpointMissing)
        ));
        let receipt = Receipt::new(&newest, now, vec![1]).unwrap();
        store.record_archive(&context, &receipt).unwrap();
        for step in [20, 10] {
            let doc = pending(&rows(), Mode::All, true).unwrap().clone();
            assert_eq!(doc["step"], step);
            let id = doc["checkpoint_id"].as_str().unwrap();
            assert!(matches!(
                withdraw_vanished(&store, &context, id, now),
                Ok(Progress::More)
            ));
        }
        assert!(pending(&rows(), Mode::All, true).is_none());
        assert_eq!(rows().len(), 1);
    }
}

#[test]
fn model_restore_archive_restart() {
    use ml_exp_core::slurm::staging::select_checkpoint;
    use std::os::unix::fs::PermissionsExt;

    let graph = crate::model::graph("Restore");
    let context = checkpoints::Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("storage.{}", "c".repeat(64)),
        state_root: "/shared/demo/train/attempts/attempt-001/state".into(),
    };
    let digests = ["a".repeat(64), "b".repeat(64)];
    let ready = json!({"step":10,"files":[
        {"path":"work/a.pt","bytes":1,"sha256":digests[0]},
        {"path":"work/b.pt","bytes":1,"sha256":digests[1]}
    ]});
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let doc = Store::open(dir.path())
        .unwrap()
        .register(&context, &ready, "2026-12-20T00:00:00Z")
        .unwrap();
    let id = doc["checkpoint_id"].as_str().unwrap();
    let source = checkpoints::Reference {
        run_id: context.run_id.clone(),
        attempt_id: context.attempt_id.clone(),
        checkpoint_id: id.to_owned(),
    };
    let select = |archive: Option<&Value>| {
        select_checkpoint(
            &source,
            &doc,
            "demo",
            "different-storage",
            "/different",
            archive,
        )
    };
    assert!(select(None).is_err());
    for case in graph.iter().filter(|c| c.allows("Interrupt")) {
        let parts = case.state["parts"].as_array().unwrap();
        let confirmed = case.state["confirmed"].as_array().unwrap();
        let mut files = digests.clone();
        if case.state["fileOK"] != true {
            files[0] = "f".repeat(64);
        }
        let checksums = parts.iter().map(|p| p.as_u64().unwrap() * 11).collect();
        let result = verified_receipt(&doc, &context, id, &files, checksums, |document, crc| {
            assert_eq!(document, &doc);
            Ok(crc == [11, 22] && confirmed.as_slice() == [json!(1), json!(2)])
        });
        assert_eq!(result.is_ok(), case.allows("Seal"), "{case:?}");
        // Crash before durable publication, even if verification succeeded.
        let interrupted = case.step(&graph, "Interrupt");
        let store = Store::open_existing(dir.path()).unwrap();
        let rows = store.list_archived(&context).unwrap();
        assert_eq!(
            pending(&rows, Mode::All, true).is_some(),
            interrupted.allows("Begin")
        );
        assert_eq!(rows[0].1.is_some(), interrupted.state["receipt"]);
        assert_eq!(rows[0].0, doc);
    }
    let seal = graph
        .iter()
        .find(|c| c.allows("Seal"))
        .unwrap()
        .step(&graph, "Seal");
    let receipt = verified_receipt(&doc, &context, id, &digests, vec![11, 22], |_, crc| {
        Ok(crc == [11, 22])
    })
    .unwrap();
    let store = Store::open_existing(dir.path()).unwrap();
    assert_eq!(store.record_archive(&context, &receipt).unwrap(), receipt);
    drop(store);
    let reopened = Store::open_existing(dir.path()).unwrap();
    assert_eq!(
        reopened.record_archive(&context, &receipt).unwrap(),
        receipt
    );
    let rows = reopened.list_archived(&context).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].1.is_some(), seal.state["receipt"]);
    assert_eq!(
        pending(&rows, Mode::All, true).is_some(),
        seal.allows("Begin")
    );
    let mut archive = json!(rows[0].1);
    assert_eq!(
        select(Some(&archive)).is_ok(),
        seal.step(&graph, "Choose").state["selected"]
    );
    archive["checkpoint_id"] = json!(format!("checkpoint.{}", "0".repeat(64)));
    assert!(select(Some(&archive)).is_err());
}

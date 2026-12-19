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

    pub(super) fn schedule_checkpoint_sync(&self, prepared: &Prepared) {
        if !self.checkpoint_polling.load(Ordering::Relaxed) {
            return;
        }
        let Some((manifest, _)) = prepared.request.prepared_content() else {
            return;
        };
        if !manifest.contains("\"checkpoint_glob\"") {
            return;
        }
        let Some(action) = prepared.plan["action_id"].as_str() else {
            return;
        };
        if self.checkpoint_status(prepared).is_ok_and(|s| {
            s.is_some_and(|v| v["complete"] == true && v["retention_pending"] != true)
        }) {
            return;
        }
        if let Ok(mut queue) = self.checkpoint_queue.lock() {
            queue.insert(action.into());
        }
    }

    pub(super) fn start_checkpoint_sync(self: &Arc<Self>) -> Result<Worker> {
        let service = Arc::clone(self);
        let worker = Worker::spawn("slurm-checkpoints", move |stop| {
            let mut next = BTreeMap::<String, Instant>::new();
            while !stop.requested() {
                let Ok(actions) = service.checkpoint_queue.lock().map(|q| q.clone()) else {
                    break;
                };
                for action in actions {
                    if stop.requested() {
                        return;
                    }
                    if next.get(&action).is_some_and(|due| *due > Instant::now()) {
                        continue;
                    }
                    let result = service.checkpoint_tick(&action, stop.flag());
                    let delay = match result {
                        Ok(Some(delay)) => delay,
                        Ok(None) | Err(Error::Missing) => {
                            if let Ok(mut queue) = service.checkpoint_queue.lock() {
                                queue.remove(&action);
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
        .map_err(|_| Error::Configuration)?;
        self.checkpoint_polling.store(true, Ordering::Relaxed);
        Ok(worker)
    }

    fn checkpoint_tick(&self, action: &str, stop: &AtomicBool) -> Result<Option<u64>> {
        let prepared = self.load(action)?;
        let prev = self.checkpoint_status(&prepared)?;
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
            self.sync_checkpoint(&prepared, stop, &mut phase)
        };
        // Save completion BEFORE the first destructive operation. A lost SSH
        // response can leave state absent and must never restart discovery.
        if !complete && matches!(&result, Ok(Progress::Complete)) {
            let (now, _) =
                crate::projects::transition_context().map_err(|_| Error::Configuration)?;
            self.save_checkpoint_status(&prepared,&json!({"status":"COMPLETE","phase":"SCAN","failures":0,"updated_at":now,"complete":true,"retention_pending":true,"attempt_sha256":prepared.binding.attempt_sha256}))?;
        }
        if stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let mut failures = 0;
        let drained = matches!(&result, Ok(Progress::Complete));
        let retention = if drained || matches!(&result, Ok(Progress::Watching)) {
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
        let report = json!({"status":status,"phase":phase,"failures":failures,"updated_at":now,"complete":drained,"retention_pending":drained && retention.is_some(),"attempt_sha256":prepared.binding.attempt_sha256});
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
        let (pattern, mode) = mode_and_glob(&manifest)?;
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
        let worker = frozen.worker_path();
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
            let SyncResult::Uploaded {
                part_crc64,
                file_sha256,
            } = self.sync_gateway(backend, &worker, request, stop)?
            else {
                return Err(Error::CheckpointConflict);
            };
            *phase = "VERIFY";
            let (_, m) = checkpoints::validate_document(doc, Some(&context), Some(id))
                .map_err(|_| Error::CheckpointConflict)?;
            if !m.files.iter().map(|f| &f.sha256).eq(file_sha256.iter())
                || !builder.verify_upload(doc, &part_crc64)?
            {
                return Err(Error::CheckpointConflict);
            }
            let (now, _) =
                crate::projects::transition_context().map_err(|_| Error::Configuration)?;
            let receipt =
                Receipt::new(doc, &now, part_crc64).map_err(|_| Error::CheckpointConflict)?;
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
mod tests {
    use super::*;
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
}

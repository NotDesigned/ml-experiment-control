//! Upload one checkpoint and record its status.
use super::*;

impl Service {
    pub(super) fn checkpoint_tick(&self, action: &str, stop: &AtomicBool) -> Result<Option<u64>> {
        let prepared = self.load(action)?;
        let prev = self.checkpoint_status(&prepared)?;
        let backfill = prev.as_ref().is_some_and(|s| s["backfill"] == true);
        let complete = prev.as_ref().is_some_and(|v| v["complete"] == true);
        if complete && prev.as_ref().is_none_or(|v| v["retention_pending"] != true) {
            return Ok(None);
        }
        if let Some(saved) = prev.as_ref().filter(|_| complete) {
            if let Some(pause) = self.retention_pause(&prepared, &saved["updated_at"])? {
                return Ok(Some(pause));
            }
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
                    .saturating_add(u64::from(!matches!(error, Error::Busy)));
                eprintln!("Slurm checkpoint {action} {phase}: {error}");
                ("RETRY_PENDING", Some(15 << failures.min(5)))
            }
        };
        let (now, _) = crate::projects::transition_context().map_err(|_| Error::Configuration)?;
        let report = json!({"status":status,"phase":phase,"backfill":backfill,"failures":failures,"updated_at":now,"complete":drained,"retention_pending":drained && retention.is_some(),"attempt_sha256":prepared.binding.attempt_sha256});
        self.save_checkpoint_status(&prepared, &report)?;
        if drained {
            let mut queue = self.checkpoint_queue.lock().map_err(|_| Error::Busy)?;
            queue.drained.insert(action.to_owned());
        }
        Ok(delay)
    }

    pub(super) fn save_checkpoint_status(&self, prepared: &Prepared, report: &Value) -> Result<()> {
        self.slots
            .replace_regular(
                OsStr::new(&status_name(prepared)?),
                &serde_json::to_vec(&report).map_err(|_| Error::Authority)?,
            )
            .map_err(|_| Error::Authority)
    }

    pub(super) fn sync_checkpoint(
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
        let mut rows = registry.list_archived(&context).map_err(refused)?;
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
            let worker = self.current_worker(backend, stop)?;
            *phase = "SCAN";
            worker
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
                let record = registry.register(&context, &ready, &now).map_err(refused)?;
                rows.push((record, None));
                true
            }
            SyncResult::Idle => false,
            _ => return Err(Error::CheckpointConflict),
        };
        let final_scan = terminal && !found;
        if let Some(doc) = pending(&rows, mode, final_scan) {
            *phase = "UPLOAD";
            // The current worker copies faster than those that older Runs froze.
            let worker = if self.supports_scanning(backend) {
                self.current_worker(backend, stop)?
            } else {
                worker
            };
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
                    .map_err(refused)?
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
                let parent: Request = serde_json::from_value(super::super::creation::read_json(
                    &root,
                    "request.json",
                )?)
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
                .map_err(refused)?;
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

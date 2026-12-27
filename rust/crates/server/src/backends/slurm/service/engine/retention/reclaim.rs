//! Remove state that is archived and has no reader.
use super::*;

impl Service {
    pub(in super::super) fn reconcile_retention(
        &self,
        p: &Prepared,
        terminal: bool,
        stop: &AtomicBool,
    ) -> Result<Option<u64>> {
        let manifest = document(p)?;
        let Some(seconds) = delay(&manifest)? else {
            return Ok(None);
        };
        let _lock = self.retention_lock(p)?;
        let mut state = self.retention_state(p)?;
        if state.status == "PURGED" {
            return Ok(None);
        }
        let wait = |s: &mut State, status: &str, retry: Option<u64>| {
            s.status = status.into();
            self.save_retention(p, s)?;
            Ok(retry)
        };
        let scheduler = self.scheduler_observation(p)?.ok_or(Error::Authority)?;
        let current = scheduler.observation.status.state;
        if terminal {
            if current != RunState::Succeeded {
                return wait(&mut state, "TRAINING_NOT_SUCCESSFUL", None);
            }
            match self.completion_state(p)? {
                "SUCCEEDED" => (),
                "FINALIZING" => return wait(&mut state, "AWAITING_RECEIPT", Some(60)),
                _ => return wait(&mut state, "NO_SUCCESS_RECEIPT", None),
            }
        } else if current != RunState::Running {
            return Ok(None);
        }
        let context = self.checkpoint_context(p)?;
        let registry = Store::open_existing(&self.settings.registry_root)
            .map_err(|_| Error::CheckpointConflict)?;
        let read = || {
            registry
                .list_archived(&context)
                .map_err(|_| Error::CheckpointConflict)
        };
        let rows = read()?;
        if rows.is_empty() {
            return wait(&mut state, "NO_CHECKPOINTS", None);
        }
        if rows.iter().any(|(_, r)| r.is_none()) {
            return wait(&mut state, "UNARCHIVED", Some(300));
        }
        state.preview(&rows)?;
        state.readers.retain(|reader| !self.reader_finished(reader));
        let purge = match state.reclaim(
            terminal,
            seconds,
            || Ok(self.artifact_saved(p)?.is_some() && self.history_complete(p)?),
            || OffsetDateTime::now_utc().unix_timestamp(),
        )? {
            ReclaimDecision::Wait(status, retry) => return wait(&mut state, status, retry),
            ReclaimDecision::Verify { purge } => purge,
        };
        let builder = self.runtime_builder.as_ref().ok_or(Error::Configuration)?;
        let intent = p.request.intent();
        let backend = self
            .backends
            .get(&intent.target.backend_id)
            .ok_or(Error::Configuration)?;
        let frozen = Frozen::from_document(&manifest)
            .map_err(|_| Error::Authority)?
            .ok_or(Error::Authority)?;
        if backend.profile.target != intent.target
            || backend.profile.run_root != intent.staging.runs_root
            || backend
                .delivery
                .as_ref()
                .is_none_or(|d| d.root != frozen.root)
        {
            return Err(Error::Authority);
        }
        let pattern = manifest["native_creation"]["checkpoint_glob"]
            .as_str()
            .ok_or(Error::Authority)?;
        let mut archives = Vec::new();
        for (doc, receipt) in &rows {
            archives.push((
                doc.clone(),
                receipt.clone().ok_or(Error::CheckpointConflict)?,
            ));
        }
        // The worker that the Run froze may refuse what the current one can remove.
        let mut worker = frozen.worker_path();
        if purge && self.supports_scanning(backend) {
            worker = match self.current_worker(backend, stop) {
                Ok(worker) => worker,
                Err(_) => return wait(&mut state, "STATE_FILES_PENDING", Some(300)),
            };
        }
        if purge {
            let cover = if state.purging {
                // That removal may have taken some of the files, so it goes on with what it had.
                self.copied(p)
                    .map(|copied| Some(copied.copy.into_iter().collect()))
            } else if self.supports_scanning(backend) {
                self.cover_state(p, &context, pattern, &archives, &mut |request| {
                    self.sync_gateway(backend, &worker, request, stop)
                })
            } else {
                Ok(Some(Vec::new()))
            };
            match cover {
                Ok(Some(others)) => archives.extend(others),
                Ok(None) => return wait(&mut state, UNARCHIVED_FILES, Some(DAY as u64)),
                Err(_) => return wait(&mut state, "STATE_FILES_PENDING", Some(300)),
            }
        }
        state.status = "VERIFYING_OSS".into();
        self.save_retention(p, &state)?;
        for (doc, receipt) in &archives {
            if stop.load(Ordering::Relaxed) {
                return Ok(Some(60));
            }
            if !state.archive_available(purge, &receipt.checkpoint_id, || {
                builder.verify_upload(doc, &receipt.part_crc64)
            }) {
                return wait(&mut state, "OSS_RECHECK_FAILED", Some(300));
            }
        }
        let (raw, _) = p.request.prepared_content().ok_or(Error::Authority)?;
        let config = staging::admit(intent, raw.as_bytes())
            .map_err(|_| Error::Authority)?
            .managed
            .config;
        let operation = if purge {
            ReclaimOperation::PurgeState
        } else {
            ReclaimOperation::Prune(state.candidates.clone())
        };
        let digest = helper::sha256_bytes(
            &serde_json::to_vec(&json!([p.binding.attempt_sha256, operation]))
                .map_err(|_| Error::Authority)?,
        );
        let request_id = digest.trim_start_matches("sha256:")[..32].to_owned();
        let plan = Plan {
            contract: "native-storage-maintenance.v1".into(),
            config,
            selection: Selection::State,
            request_id: request_id.clone(),
        };
        plan.validate().map_err(|_| Error::Authority)?;
        let request = CheckpointSync::Reclaim(Box::new(Reclaim {
            plan,
            pattern: pattern.into(),
            archives,
            operation,
        }));
        let live = self
            .fence
            .existing_observation_guard(&context.project, &context.run_id)
            .map_err(|_| Error::Authority)?;
        self.still_live(&live, &context.project, &context.run_id)?;
        if !self.enabled || read()? != rows || stop.load(Ordering::Relaxed) {
            return Err(Error::Authority);
        }
        if !self.claim_removal(p, &mut state, purge)? {
            return wait(&mut state, "IN_USE", Some(120));
        }
        let result = self.sync_gateway(backend, &worker, request, stop);
        match result {
            Ok(SyncResult::Reclaimed {
                request_id: id,
                removed_bytes,
            }) if id == request_id => {
                state.purging = false;
                state.pruning = false;
                if purge {
                    return wait(&mut state, "PURGED", None);
                }
                state.removed_bytes = state.removed_bytes.saturating_add(removed_bytes);
                state.pruned.append(&mut state.candidates);
                wait(&mut state, "PRUNED", Some(1))
            }
            Ok(SyncResult::Protected) if purge => {
                state.purging = false;
                self.hold_state(p)?;
                wait(&mut state, UNARCHIVED_FILES, Some(DAY as u64))
            }
            _ => wait(&mut state, "RECLAIM_UNCONFIRMED", Some(120)),
        }
    }

    /// Record a removal before it starts, unless an exec reads the files. An exec counts
    /// itself first, so one that is not counted here reads this record. It refuses a mount
    /// that a purge claimed; a prune names the few checkpoints that it takes.
    pub(super) fn claim_removal(
        &self,
        p: &Prepared,
        state: &mut State,
        purge: bool,
    ) -> Result<bool> {
        let readers = self.exec_readers.lock().map_err(|_| Error::Busy)?;
        if readers.contains_key(&slot(p)?) {
            return Ok(false);
        }
        state.purging = purge;
        state.pruning = !purge;
        state.status = if purge { "PURGING" } else { "PRUNING" }.into();
        self.save_retention(p, state)?;
        Ok(true)
    }
}

#[test]
fn model_retention_decisions() {
    let graph = crate::model::graph("Retention");
    for case in &graph {
        let s = &case.state;
        let mut policy =
            json!({"native_creation":{"checkpoint_glob":"*.pt","checkpoint_archive":"all"}});
        if s["eligible"] == true {
            policy["native_creation"]["state_retention"] =
                json!({"keep_latest":KEEP,"delay_seconds":DAY});
        }
        let Some(seconds) = delay(&policy).unwrap() else {
            assert!(case.allows("Observe") && !case.allows("Ready"));
            continue;
        };
        let mut state = State::default();
        if s["reader"] == true {
            state
                .readers
                .insert(("demo".into(), "reader".into(), "attempt-001".into()));
        }
        match s["phase"].as_str().unwrap() {
            "Local" | "Delay" | "Due" => {
                if s["phase"] != "Local" {
                    state.purge_after = Some(DAY);
                }
                let at = if s["phase"] == "Due" { DAY } else { 0 };
                let result = state.reclaim(true, seconds, || Ok(true), || at).unwrap();
                assert_eq!(
                    matches!(result, ReclaimDecision::Verify { purge: true }),
                    case.allows("Claim"),
                    "{case:?}"
                );
                if case.allows("CloseReader") {
                    assert!(matches!(result, ReclaimDecision::Wait("IN_USE", _)));
                }
                if case.allows("Ready") {
                    assert!(matches!(result, ReclaimDecision::Wait("SCHEDULED", _)));
                    assert_eq!(state.purge_after, Some(DAY));
                }
                if case.allows("Claim") {
                    for (terminal, results) in [(false, true), (true, false)] {
                        assert!(matches!(
                            state
                                .reclaim(terminal, seconds, || Ok(results), || at)
                                .unwrap(),
                            ReclaimDecision::Wait(_, _)
                        ));
                    }
                }
            }
            "Locked" => {
                for (action, reply) in [
                    ("OSSOK", Ok(true)),
                    ("OSSFail", Ok(false)),
                    ("OSSFail", Err(Error::Configuration)),
                ] {
                    let next = case.step(&graph, action);
                    assert_eq!(
                        next.state["checked"],
                        state.archive_available(true, "checkpoint", || reply)
                    );
                }
            }
            "Inventory" | "Removed" => {
                state.purging = s["phase"] == "Inventory";
                if s["removed"] == true {
                    state.status = "PURGED".into();
                }
                let reopened: State = serde_json::from_value(json!(state)).unwrap();
                assert_eq!(reopened.local_available(None), case.allows("OpenReader"));
            }
            "Protected" => assert!(!case.allows("RemoveExact")),
            other => panic!("unmapped retention phase {other}"),
        }
    }
}

#[test]
fn model_retention_reader_restart() {
    let graph = crate::model::graph("Retention");
    let local = graph.iter().find(|c| c.allows("Ready")).unwrap();
    let delayed = local.step(&graph, "Ready");
    let reading = delayed.step(&graph, "OpenReader");
    let due = reading.step(&graph, "WaitElapsed");
    let mut state = State::default();
    assert!(matches!(
        state.reclaim(true, DAY, || Ok(true), || 100).unwrap(),
        ReclaimDecision::Wait("SCHEDULED", _)
    ));
    assert!(state.local_available(None));
    state
        .readers
        .insert(("demo".into(), "reader".into(), "attempt-001".into()));
    let mut reopened: State = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
    let claim = |s: &mut State| {
        matches!(
            s.reclaim(true, DAY, || Ok(true), || 100 + DAY).unwrap(),
            ReclaimDecision::Verify { purge: true }
        )
    };
    assert_eq!(claim(&mut reopened), due.allows("Claim"));
    reopened.readers.clear();
    assert_eq!(
        claim(&mut reopened),
        due.step(&graph, "CloseReader").allows("Claim")
    );
}

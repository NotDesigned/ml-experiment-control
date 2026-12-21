//! Attempt-local Slurm storage retention. Only new, explicitly frozen policies
//! authorize deletion. The same nonblocking lock covers local-reader admission
//! and reclamation. No queue, submission or registry lock is held over SSH.
use super::*;
use crate::checkpoints::Store;
use ml_exp_core::{
    checkpoints::archive::Receipt,
    first_submission::native::creation::{CheckpointArchiveMode, Request},
    maintenance::{Plan, Selection},
    slurm::{
        delivery::Frozen,
        staging::{self, CheckpointSync, Reclaim, ReclaimOperation, SyncResult},
    },
    state::RunState,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::atomic::Ordering};
use time::OffsetDateTime;

const DAY: i64 = 86400;
const KEEP: usize = 2;
type Rows = Vec<(Value, Option<Receipt>)>;
type Reader = (String, String, String);

pub(super) fn policy(request: &Request) -> Option<Value> {
    request.checkpoint_glob.as_ref()?;
    if request.keep_state
        || request.checkpoint_archive.unwrap_or_default() != CheckpointArchiveMode::All
    {
        return None;
    }
    Some(
        json!({"keep_latest":KEEP,"delay_seconds":if request.auto_purge_state_on_success {0} else {DAY}}),
    )
}

fn delay(manifest: &Value) -> Result<Option<i64>> {
    let native = &manifest["native_creation"];
    let Some(policy) = native.get("state_retention") else {
        return Ok(None);
    };
    if native["checkpoint_archive"] != "all"
        || policy["keep_latest"] != KEEP
        || !native["checkpoint_glob"].is_string()
    {
        return Err(Error::Authority);
    }
    match policy["delay_seconds"].as_i64() {
        Some(n @ (0 | DAY)) => Ok(Some(n)),
        _ => Err(Error::Authority),
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    attempt_sha256: String,
    status: String,
    readers: BTreeSet<Reader>,
    keep_steps: Vec<u64>,
    pruned: BTreeSet<String>,
    candidates: BTreeSet<String>,
    removed_bytes: u64,
    purge_after: Option<i64>,
    purging: bool,
    pruning: bool,
}
enum ReclaimDecision {
    Wait(&'static str, Option<u64>),
    Verify { purge: bool },
}

impl State {
    // Called under the reader lock, after success and archive receipts have
    // been checked. Keep the results lookup lazy for pruning and active readers.
    fn reclaim(
        &mut self,
        terminal: bool,
        seconds: i64,
        results: impl FnOnce() -> Result<bool>,
        now: impl FnOnce() -> i64,
    ) -> Result<ReclaimDecision> {
        if !self.readers.is_empty() {
            return Ok(ReclaimDecision::Wait("IN_USE", Some(120)));
        }
        let purge = self.candidates.is_empty() || self.purging;
        if purge {
            if !terminal {
                return Ok(ReclaimDecision::Wait("WATCHING", None));
            }
            if !results()? {
                return Ok(ReclaimDecision::Wait("AWAITING_RESULTS", Some(120)));
            }
            let remaining = self.remaining(now(), seconds);
            if remaining > 0 {
                return Ok(ReclaimDecision::Wait(
                    "SCHEDULED",
                    Some(remaining.min(600) as u64),
                ));
            }
        }
        Ok(ReclaimDecision::Verify { purge })
    }

    fn archive_available(
        &self,
        purge: bool,
        id: &str,
        verify: impl FnOnce() -> Result<bool>,
    ) -> bool {
        !(purge || self.candidates.contains(id)) || matches!(verify(), Ok(true))
    }

    // The observer can be busy transferring a new checkpoint for minutes.
    // Only project discovery states onto the inventory read by this GET.
    // Keep holds, destructive claims and tombstones authoritative.
    fn display_status(&self, registered: usize, verified: usize) -> &str {
        match self.status.as_str() {
            "NO_CHECKPOINTS" | "WATCHING" | "PRUNED" | "UNARCHIVED" if registered > verified => {
                "AWAITING_ARCHIVE"
            }
            "NO_CHECKPOINTS" | "UNARCHIVED" if registered > 0 => "WATCHING",
            status => status,
        }
    }

    fn local_available(&self, id: Option<&str>) -> bool {
        !self.purging
            && !self.pruning
            && self.status != "PURGED"
            && id.is_none_or(|id| !self.pruned.contains(id))
    }

    fn remaining(&mut self, now: i64, seconds: i64) -> i64 {
        (*self.purge_after.get_or_insert(now + seconds) - now).max(0)
    }

    fn preview(&mut self, rows: &Rows) -> Result<()> {
        let mut steps = BTreeMap::new();
        for (doc, receipt) in rows {
            let receipt = receipt.as_ref().ok_or(Error::CheckpointConflict)?;
            receipt
                .validate(doc)
                .map_err(|_| Error::CheckpointConflict)?;
            let step = doc["step"].as_u64().ok_or(Error::CheckpointConflict)?;
            if steps.insert(step, receipt.checkpoint_id.clone()).is_some() {
                return Err(Error::CheckpointConflict);
            }
        }
        self.keep_steps = steps.keys().rev().take(KEEP).copied().collect();
        self.candidates = steps
            .into_values()
            .rev()
            .skip(KEEP)
            .filter(|id| !self.pruned.contains(id))
            .collect();
        Ok(())
    }
}

fn slot(p: &Prepared) -> Result<String> {
    let b = &p.binding;
    Ok(format!(
        "{}.retention",
        native::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?
    ))
}

fn document(p: &Prepared) -> Result<Value> {
    let (raw, _) = p.request.prepared_content().ok_or(Error::Authority)?;
    serde_json::from_str(raw).map_err(|_| Error::Authority)
}

impl Service {
    fn retention_lock(&self, p: &Prepared) -> Result<FileLock> {
        self.slots
            .lock(
                OsStr::new(&format!("{}.lock", slot(p)?)),
                LockOptions {
                    create: true,
                    write: true,
                    ..Default::default()
                },
            )
            .map_err(|_| Error::Busy)
    }
    fn retention_state(&self, p: &Prepared) -> Result<State> {
        match self.slots.read_regular(
            OsStr::new(&format!("{}.json", slot(p)?)),
            staging::TRANSFER_LIMIT,
        ) {
            Ok(bytes) => {
                let state: State = serde_json::from_slice(&bytes).map_err(|_| Error::Authority)?;
                if state.attempt_sha256 != p.binding.attempt_sha256 {
                    return Err(Error::Authority);
                }
                Ok(state)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(State {
                status: "WATCHING".into(),
                attempt_sha256: p.binding.attempt_sha256.clone(),
                ..State::default()
            }),
            Err(_) => Err(Error::Authority),
        }
    }

    fn save_retention(&self, p: &Prepared, state: &State) -> Result<()> {
        let bytes = serde_json::to_vec(state).map_err(|_| Error::Authority)?;
        if bytes.len() as u64 > staging::TRANSFER_LIMIT {
            return Err(Error::Authority);
        }
        self.slots
            .replace_regular(OsStr::new(&format!("{}.json", slot(p)?)), &bytes)
            .map_err(|_| Error::Authority)
    }

    pub(super) fn retention_view(
        &self,
        p: &Prepared,
        registered: usize,
        verified: usize,
    ) -> Result<Option<Value>> {
        let Some(seconds) = delay(&document(p)?)? else {
            return Ok(None);
        };
        let state = self.retention_state(p)?;
        let mut view = json!(state);
        view.as_object_mut()
            .ok_or(Error::Authority)?
            .remove("readers");
        view["status"] = json!(state.display_status(registered, verified));
        view["registered_checkpoints"] = json!(registered);
        view["verified_archives"] = json!(verified);
        view["local_readers"] = json!(state.readers.len());
        view["delay_seconds"] = json!(seconds);
        view["keep_latest"] = json!(KEEP);
        if let Some(ts) = state.purge_after {
            let due = OffsetDateTime::from_unix_timestamp(ts).map_err(|_| Error::Authority)?;
            view["purge_at"] = json!(
                due.format(&time::format_description::well_known::Rfc3339)
                    .map_err(|_| Error::Authority)?
            );
        }
        Ok(Some(view))
    }

    /// Called just before publishing the dependent Attempt. A prepared or
    /// queued reader also counts. Unknown reader state retains the source.
    pub(super) fn reserve_local_inputs(&self, attempt: &Value) -> Result<()> {
        let text = |v: &Value| v.as_str().map(str::to_owned).ok_or(Error::Authority);
        let reader = (
            text(&attempt["project"])?,
            text(&attempt["run_id"])?,
            text(&attempt["attempt_id"])?,
        );
        let native = &attempt["native_creation"];
        let mut inputs = Vec::new();
        if let Some(mounts) = native["mount_runs"].as_array() {
            inputs.extend(mounts.iter().map(|m| (m, None)));
        }
        if let Some(src) = native.get("resume_state_from") {
            inputs.push((src, None));
        }
        if attempt.get(staging::ARCHIVE).is_none() && attempt["resume_from"].is_object() {
            let src = &attempt["resume_from"];
            inputs.push((
                src,
                Some(src["checkpoint_id"].as_str().ok_or(Error::Authority)?),
            ));
        }
        for (src, id) in inputs {
            let project = src["project"].as_str().unwrap_or(&reader.0);
            let Some(p) =
                self.saved_attempt(project, &text(&src["run_id"])?, &text(&src["attempt_id"])?)?
            else {
                continue;
            };
            if delay(&document(&p)?)?.is_none() {
                continue;
            }
            let _lock = self.retention_lock(&p)?;
            let mut state = self.retention_state(&p)?;
            if !state.local_available(id) {
                return Err(Error::Admission(native::Error(
                    "Slurm state or checkpoint reclaimed or being reclaimed; submit a new Run with --resume-from using its verified OSS copy",
                )));
            }
            if state.readers.insert(reader.clone()) {
                self.save_retention(&p, &state)?;
            }
        }
        Ok(())
    }

    fn reader_finished(&self, (project, run, attempt): &Reader) -> bool {
        self.saved_attempt(project, run, attempt)
            .ok()
            .flatten()
            .and_then(|p| self.scheduler_observation(&p).ok().flatten())
            .is_some_and(|s| s.observation.status.state.is_terminal())
    }

    pub(super) fn reconcile_retention(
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
        let mut archives = Vec::new();
        state.status = "VERIFYING_OSS".into();
        self.save_retention(p, &state)?;
        for (doc, receipt) in &rows {
            let receipt = receipt.as_ref().ok_or(Error::CheckpointConflict)?;
            if stop.load(Ordering::Relaxed) {
                return Ok(Some(60));
            }
            if !state.archive_available(purge, &receipt.checkpoint_id, || {
                builder.verify_upload(doc, &receipt.part_crc64)
            }) {
                return wait(&mut state, "OSS_RECHECK_FAILED", Some(300));
            }
            archives.push((doc.clone(), receipt.clone()));
        }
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
        let pattern = manifest["native_creation"]["checkpoint_glob"]
            .as_str()
            .ok_or(Error::Authority)?
            .into();
        let request = CheckpointSync::Reclaim(Box::new(Reclaim {
            plan,
            pattern,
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
        state.purging = purge;
        state.pruning = !purge;
        state.status = if purge { "PURGING" } else { "PRUNING" }.into();
        self.save_retention(p, &state)?;
        let result = self.sync_gateway(backend, &frozen.worker_path(), request, stop);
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
                wait(&mut state, "UNARCHIVED_FILES", Some(3600))
            }
            _ => wait(&mut state, "RECLAIM_UNCONFIRMED", Some(120)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_core::checkpoints;
    #[test]
    fn live_inventory_supersedes_stale_empty_scan_without_overriding_holds() {
        let mut state = State {
            status: "NO_CHECKPOINTS".into(),
            ..State::default()
        };
        assert_eq!(state.display_status(0, 0), "NO_CHECKPOINTS");
        assert_eq!(state.display_status(1, 0), "AWAITING_ARCHIVE");
        assert_eq!(state.display_status(3, 2), "AWAITING_ARCHIVE");
        assert_eq!(state.display_status(4, 4), "WATCHING");
        assert_eq!(state.status, "NO_CHECKPOINTS");
        for status in [
            "IN_USE",
            "PRUNING",
            "PURGING",
            "PURGED",
            "UNARCHIVED_FILES",
            "RECLAIM_UNCONFIRMED",
        ] {
            state.status = status.into();
            assert_eq!(state.display_status(3, 2), status);
        }
    }

    #[test]
    fn grace_period_survives_restart_and_never_moves_forward_on_poll() {
        let mut state = State::default();
        assert_eq!(state.remaining(100, DAY), 86400);
        let mut resumed: State = serde_json::from_value(json!(state)).unwrap();
        assert_eq!(resumed.remaining(101, DAY), 86399);
        assert_eq!(resumed.remaining(100 + DAY, DAY), 0);
        assert_eq!(State::default().remaining(100, 0), 0);
    }

    #[test]
    fn no_implicit_upgrade_or_unverified_pruning() {
        let mut manifest =
            json!({"native_creation":{"checkpoint_glob":"*.pt","checkpoint_archive":"all"}});
        assert_eq!(delay(&manifest).unwrap(), None);
        manifest["native_creation"]["state_retention"] =
            json!({"keep_latest":2,"delay_seconds":86400});
        assert_eq!(delay(&manifest).unwrap(), Some(DAY));
        manifest["native_creation"]["checkpoint_archive"] = json!("final");
        assert!(delay(&manifest).is_err());
        let context = checkpoints::Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            source_id: format!("source.{}", "a".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            storage_scope: format!("sha256:{}", "c".repeat(64)),
            state_root: "/shared/demo/train/attempts/attempt-001/state".into(),
        };
        let mut rows = Vec::new();
        for step in [40, 10, 20, 30] {
            let doc=checkpoints::document(&context,&json!({"step":step,"files":[{"path":format!("step_{step}.pt"),"bytes":1,"sha256":"a".repeat(64)}]})).unwrap();
            let receipt = Receipt::new(&doc, "2026-12-19T00:00:00Z", vec![0]).unwrap();
            rows.push((doc, Some(receipt)));
        }
        let mut state = State::default();
        state.preview(&rows).unwrap();
        assert_eq!(state.keep_steps, [40, 30]);
        assert_eq!(state.candidates.len(), 2);
        state.pruned.append(&mut state.candidates);
        let mut state: State = serde_json::from_value(json!(state)).unwrap();
        state.preview(&rows).unwrap();
        assert!(state.candidates.is_empty());
        assert!(!state.local_available(rows[1].0["checkpoint_id"].as_str()));
        assert!(state.local_available(rows[0].0["checkpoint_id"].as_str()));
        state.purging = true;
        assert!(!state.local_available(None));
        rows[1].1 = None;
        assert!(state.preview(&rows).is_err());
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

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

mod reclaim;
mod state_files;

const DAY: i64 = 86400;
const KEEP: usize = 2;
const UNARCHIVED_FILES: &str = "UNARCHIVED_FILES";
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
    fn storage_label(state: Option<&Self>, run: Option<RunState>) -> &'static str {
        match state {
            Some(s) if s.status == "PURGED" && !s.purging => "PURGED",
            Some(s) if s.purging => "PURGE_PENDING",
            _ if run.is_some_and(RunState::is_terminal) => "LIVE",
            _ => "ACTIVE",
        }
    }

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

    // `pruning` stays set when the answer of a prune was lost and its job then failed. That
    // prune may still delete what it named, and nothing else.
    fn local_available(&self, id: Option<&str>) -> bool {
        !self.purging
            && self.status != "PURGED"
            && id.is_none_or(|id| {
                !(self.pruned.contains(id) || self.pruning && self.candidates.contains(id))
            })
    }

    /// Seconds until state/ with files outside every archive is worth another look. Only a
    /// person removes such files, and each look reads all its objects in OSS. Counted from
    /// the last look, so that a restart does not repeat it for every ended Attempt.
    fn protected_for(&self, looked_at: &str, now: OffsetDateTime) -> Option<u64> {
        if self.status != UNARCHIVED_FILES {
            return None;
        }
        let looked_at =
            OffsetDateTime::parse(looked_at, &time::format_description::well_known::Rfc3339)
                .ok()?;
        let age = (now - looked_at).whole_seconds();
        (0..DAY).contains(&age).then_some((DAY - age) as u64)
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

/// How many commands on a gateway read each Attempt's state/. Kept in memory: a restart of
/// this server ends their SSH calls.
pub(super) type ExecReaders = std::sync::Mutex<BTreeMap<String, usize>>;

pub(super) struct Held<'a> {
    readers: &'a ExecReaders,
    slots: Vec<String>,
}

impl Held<'_> {
    fn add(&mut self, slot: String) -> Result<()> {
        let mut readers = self.readers.lock().map_err(|_| Error::Busy)?;
        *readers.entry(slot.clone()).or_default() += 1;
        self.slots.push(slot);
        Ok(())
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let Ok(mut readers) = self.readers.lock() else {
            return;
        };
        for slot in &self.slots {
            if let Some(count) = readers.get_mut(slot) {
                *count -= 1;
                if *count == 0 {
                    readers.remove(slot);
                }
            }
        }
    }
}

impl Service {
    /// Read only the frozen policy and the matching local removal claim.
    pub(super) fn storage_retention(&self, p: &Prepared, run: Option<RunState>) -> Result<Value> {
        let manifest = document(p)?;
        let native = &manifest["native_creation"];
        let state = delay(&manifest)?
            .map(|_| self.retention_state(p))
            .transpose()?;
        let mut row = json!({
            "checkpoint_glob": native["checkpoint_glob"].as_str(),
            "keep_state": native["keep_state"].as_bool(),
            "retention_status": state.as_ref().map(|s| s.status.as_str()),
            "state_storage": State::storage_label(state.as_ref(), run),
            "run_state": run,
        });
        if let Some(state) = state {
            row["local_readers"] = json!(state.readers.len());
        }
        Ok(row)
    }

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

    /// Keep the state/ that a command on the gateway mounts until the guard is dropped.
    pub(super) fn hold_mounted_state(&self, mounted: &[Prepared]) -> Result<Held<'_>> {
        let mut held = Held {
            readers: &self.exec_readers,
            slots: Vec::new(),
        };
        for p in mounted {
            if delay(&document(p)?)?.is_none() {
                continue;
            }
            held.add(slot(p)?)?;
            // Counted first: a removal that was claimed earlier shows in the saved state now.
            if !self.retention_state(p)?.local_available(None) {
                return Err(Error::Admission(native::Error(
                    "the state/ of a mounted Slurm Run was reclaimed or is being reclaimed; submit a new Run with --resume-from to read its verified OSS copy",
                )));
            }
        }
        Ok(held)
    }

    pub(super) fn retention_pause(&self, p: &Prepared, looked_at: &Value) -> Result<Option<u64>> {
        let Some(looked_at) = looked_at.as_str() else {
            return Ok(None);
        };
        let worker = self.looking_worker(p);
        if !self.copied(p)?.held_for(worker.as_deref()) {
            return Ok(None);
        }
        let state = self.retention_state(p)?;
        Ok(state.protected_for(looked_at, OffsetDateTime::now_utc()))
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
        if let Some(files) = self.state_files_view(p)? {
            view["state_files"] = files;
        }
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
}

#[cfg(test)]
mod tests;

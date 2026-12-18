//! The purge of an ended Attempt's `state/` on backend storage, once every checkpoint it
//! registered has a verified object-store copy, which is then that checkpoint's
//! authority. Nothing is removed here: the reviewed storage-maintenance plan for `state`
//! runs as the backend's CPU job with the Attempt's own capability, and its receipt is
//! kept beside the Attempt. The plan's identity decides the job, so a repeated request or
//! a restart observes the same job and never makes a second one. A further job runs the
//! same plan only after the last is proven to have failed: the worker then resumes the
//! targets it retained, or returns the receipt it already has.
use super::*;
use ml_exp_core::{
    cloud::Job,
    maintenance::{Plan, Selection},
    state::RunState,
};

const CONTRACT: &str = "native-state-purge.v1";
const LEADER: &str = ".state-purge.lock";
/// How often the automatic purge looks for Attempts that became eligible.
const PASS_SECONDS: u64 = 60;
/// Lease timeout (seconds) after which an unobserved/unupdated sync job no longer
/// deadlocks `SYNC_IN_PROGRESS` on an ended Attempt.
const SYNC_LEASE_STALE_SECONDS: u64 = 600;
/// Jobs the automatic purge runs for one plan; an explicit request may run more.
const AUTOMATIC_JOBS: u32 = 3;
const EXPLICIT_JOBS: u32 = 10;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Purge {
    contract: String,
    plan: Plan,
    /// `automatic` or `explicit`: who asked first.
    trigger: String,
    /// When every condition was seen to hold, until one stops holding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    eligible_at: Option<String>,
    /// The checkpoints whose verified copies made this purge safe.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    checkpoints: Vec<String>,
    /// Written before the job is asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    submitted_at: Option<String>,
    /// The job running the plan: 0 for its first job.
    #[serde(default, skip_serializing_if = "is_zero")]
    job_attempt: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) receipt: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) completed_at: Option<String>,
}
fn is_zero(value: &u32) -> bool {
    *value == 0
}

/// The sync jobs asked for an Attempt, and the sync that delivered an unfinished
/// worker's state, beside the Attempt.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Syncs {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    jobs: Vec<Job>,
    /// When a sync job of an Attempt whose worker never reported its end said it
    /// delivered the current state with every copy verified, after training ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unfinished_delivered_at: Option<String>,
    /// First time the automatic purger observed this unfinished Attempt proven terminal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unfinished_terminal_since: Option<String>,
    /// Deterministic request_id of the single automatic sync job requested after the TTL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    automatic_sync_request: Option<String>,
}

fn io_json(_: serde_json::Error) -> cloud::Error {
    cloud::Error::evidence()
}
fn seconds(now: &str) -> cloud::Result<i64> {
    Ok(
        time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
            .map_err(why!(cloud::Error::configuration()))?
            .unix_timestamp(),
    )
}
/// The job's state, if proven ended.
fn ended(state: Option<Value>) -> cloud::Result<Option<RunState>> {
    Ok(match state {
        // An entry not observed yet proves nothing; proven_terminal returns None.
        Some(state) => super::sync_jobs::proven_terminal(&state)?.map(|o| o.state),
        None => None,
    })
}

/// Immutable Attempt metadata + terminal PURGED status cached in memory per slot
/// filename so `ml-exp storage` and `count_unpurged_keep_state` avoid re-parsing
/// full `Prepared` packages or re-validating already-purged slots on every request.
#[derive(Clone)]
pub(super) struct CachedSlotMeta {
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
    pub executor: String,
    pub checkpoint_glob: Option<String>,
    pub manifest_keep_state: bool,
    pub job: ml_exp_core::cloud::Job,
    /// `(job_attempt, completed_at, submitted_at)` once confirmed terminal `PURGED`.
    pub purged: Option<(u32, Option<String>, Option<String>)>,
}

/// What a purge decision reads, gathered from local evidence only.
#[derive(Clone, Copy, Debug)]
struct Evidence {
    /// The Run copies checkpoints to the object store.
    archive_enabled: bool,
    /// The training job is proven to have ended.
    training_ended: bool,
    /// A recorded sync job of the Attempt is not proven to have ended.
    sync_running: bool,
    /// The worker reported its end with a receipt.
    worker_finished: bool,
    /// A sync of an unfinished worker delivered its state after training ended.
    unfinished_sync_delivered: bool,
    /// The last ready marker failed its verification.
    last_checkpoint_unverified: bool,
    /// Completed training whose results are not yet published.
    results_pending: bool,
    /// A registered checkpoint has no verified copy.
    checkpoint_unarchived: bool,
    /// The Run or Attempt explicitly asked to keep `state/` until manual purge.
    keep_state: bool,
    /// At least one currently non-terminal consumer Run mounts or forks this `state/`.
    active_dependent: bool,
}
impl Evidence {
    /// Facts not read yet, taken as holding, so only the ones read can block.
    fn first(archive_enabled: bool, training_ended: bool, keep_state: bool) -> Self {
        Self {
            archive_enabled,
            training_ended,
            sync_running: false,
            worker_finished: true,
            unfinished_sync_delivered: true,
            last_checkpoint_unverified: false,
            results_pending: false,
            checkpoint_unarchived: false,
            keep_state,
            active_dependent: false,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PurgeMode {
    Standard,
    Unfinished,
    Discard,
}

/// Everything that stands in the way of a purge, in a fixed order. The same rules for
/// both paths, except that only an explicit request may accept an unfinished worker,
/// override `keep_state`, or force-discard unsynced/unarchived state of an ended Attempt.
fn blocked_by_mode(e: &Evidence, explicit: bool, mode: PurgeMode) -> Vec<&'static str> {
    let mut blocked = Vec::new();
    let discard = explicit && mode == PurgeMode::Discard;
    if !discard && !e.archive_enabled {
        blocked.push("CHECKPOINT_ARCHIVE_NOT_ENABLED");
    }
    if !explicit && e.keep_state {
        blocked.push("KEEP_STATE_ENABLED");
    }
    if !e.training_ended {
        blocked.push("ATTEMPT_NOT_TERMINAL");
    }
    if e.sync_running {
        blocked.push("SYNC_IN_PROGRESS");
    }
    if e.active_dependent {
        blocked.push("MOUNTED_BY_ACTIVE_RUN");
    }
    if !discard {
        if !e.worker_finished {
            if !(explicit && mode == PurgeMode::Unfinished) {
                blocked.push("WORKER_NOT_FINISHED");
            } else if !e.unfinished_sync_delivered {
                blocked.push("SYNC_REQUIRED");
            }
        }
        if e.last_checkpoint_unverified {
            blocked.push("LAST_CHECKPOINT_UNVERIFIED");
        }
        if e.results_pending {
            blocked.push("RESULTS_NOT_PUBLISHED");
        }
        if e.checkpoint_unarchived {
            blocked.push("CHECKPOINT_NOT_ARCHIVED");
        }
    }
    blocked
}

#[cfg(test)]
fn blocked_by(e: &Evidence, explicit: bool, accept_unfinished: bool) -> Vec<&'static str> {
    blocked_by_mode(
        e,
        explicit,
        if accept_unfinished {
            PurgeMode::Unfinished
        } else {
            PurgeMode::Standard
        },
    )
}
/// A `synced` report is kept only once training has ended and every copy exists.
fn accepts_unfinished_sync(training_ended: bool, every_copy_verified: bool) -> bool {
    training_ended && every_copy_verified
}
#[derive(Debug, PartialEq, Eq)]
enum AfterJob {
    /// Observe the job again on the next look; it is running, succeeded or unknown.
    Observe,
    /// The job is proven to have failed: run the same plan in a further job.
    Further,
    /// It failed and the limit of jobs for this plan is reached.
    GiveUp,
}
fn after_job(state: Option<RunState>, job_attempt: u32, limit: u32) -> AfterJob {
    match state {
        None | Some(RunState::Succeeded) => AfterJob::Observe,
        // Never a further job beside one that may still run.
        Some(state) if !state.is_terminal() => AfterJob::Observe,
        Some(_) if job_attempt.saturating_add(1) >= limit => AfterJob::GiveUp,
        Some(_) => AfterJob::Further,
    }
}
#[derive(Debug, PartialEq, Eq)]
enum Automatic {
    Nothing,
    /// A condition stopped holding before the purge started.
    ResetEligible,
    /// Every condition holds for the first time: the delay starts now.
    StartDelay,
    Submit,
}
fn automatic(blocked: bool, eligible_at: Option<i64>, now: i64, delay: u64) -> Automatic {
    let delay = delay.min(i64::MAX as u64) as i64;
    match (blocked, eligible_at) {
        (true, Some(_)) => Automatic::ResetEligible,
        (true, None) => Automatic::Nothing,
        (false, None) if delay == 0 => Automatic::Submit,
        (false, None) => Automatic::StartDelay,
        (false, Some(at)) if now >= at.saturating_add(delay) => Automatic::Submit,
        (false, Some(_)) => Automatic::Nothing,
    }
}
/// A new Run that reads a generation in place may not read one from a Run whose
/// Attempts' state/ is purged once copied.
pub(super) fn resume_refused(new_run: bool, copies: bool, source_copies: bool) -> bool {
    new_run && !copies && source_copies
}

impl Service {
    fn purge_name(prepared: &Prepared) -> cloud::Result<String> {
        let job = &prepared.execution.job;
        Ok(format!(
            "{}.state-purge.json",
            Self::attempt_slot(&job.project, &job.run_id, &job.attempt_id)?
        ))
    }
    fn syncs_name(prepared: &Prepared) -> cloud::Result<String> {
        let job = &prepared.execution.job;
        Ok(format!(
            "{}.syncs.json",
            Self::attempt_slot(&job.project, &job.run_id, &job.attempt_id)?
        ))
    }
    fn keep_state_name(prepared: &Prepared) -> cloud::Result<String> {
        let job = &prepared.execution.job;
        Ok(format!(
            "{}.keep-state.json",
            Self::attempt_slot(&job.project, &job.run_id, &job.attempt_id)?
        ))
    }
    fn keep_state_enabled(&self, prepared: &Prepared) -> cloud::Result<bool> {
        let slot = Self::keep_state_name(prepared)?;
        if self.slots.entry_exists(OsStr::new(&slot)).map_err(io)? {
            return Ok(read(&self.slots, &slot)?["keep_state"] == true);
        }
        let job = &prepared.execution.job;
        let root = self.authority(&job.project, &job.run_id)?;
        if !root.entry_exists(OsStr::new(&job.run_id)).map_err(io)? {
            return Ok(false);
        }
        let dir = root.child(OsStr::new(&job.run_id), false).map_err(io)?;
        Ok(read(&dir, "manifest.json")?["native_cloud"]["keep_state"] == true)
    }

    /// Return consumer runs listed in `*.mounted-by.json` that are currently non-terminal
    /// (still QUEUED/STARTING/RUNNING/UNKNOWN), so purging this `state/` cannot crash a
    /// live downstream job.
    fn active_mount_consumers(&self, prepared: &Prepared) -> cloud::Result<Vec<String>> {
        let job = &prepared.execution.job;
        let name = format!(
            "{}.mounted-by.json",
            Self::attempt_slot(&job.project, &job.run_id, &job.attempt_id)?
        );
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(Vec::new());
        }
        let consumers: Vec<String> =
            serde_json::from_value(read(&self.slots, &name)?["consumers"].clone())
                .unwrap_or_default();
        let mut active = Vec::new();
        for entry in consumers {
            let (c_proj, c_run) = match entry.split_once('/') {
                Some((p, r)) => (p, r),
                None => (job.project.as_str(), entry.as_str()),
            };
            let Ok(Some(consumer_prepared)) = self.saved(c_proj, c_run) else {
                continue;
            };
            if ended(
                self.outbox
                    .optional_status(&consumer_prepared.execution.job)?,
            )?
            .is_none()
            {
                active.push(entry);
            }
        }
        Ok(active)
    }

    pub(super) fn pin_mounted_source(
        &self,
        project: &str,
        src_run: &str,
        src_attempt: &str,
        consumer_run: &str,
    ) -> cloud::Result<()> {
        let name = format!(
            "{}.mounted-by.json",
            Self::attempt_slot(project, src_run, src_attempt)?
        );
        let mut consumers: Vec<String> =
            if self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
                serde_json::from_value(read(&self.slots, &name)?["consumers"].clone())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
        if !consumers.iter().any(|c| c == consumer_run) {
            consumers.push(consumer_run.to_owned());
            let doc = json!({
                "project": project,
                "run_id": src_run,
                "attempt_id": src_attempt,
                "consumers": consumers,
            });
            self.slots
                .replace_regular(OsStr::new(&name), &encode(&doc)?)
                .map_err(io)?;
        }
        Ok(())
    }
    pub fn set_keep_state(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        keep_state: bool,
        now: &str,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        self.require_live(project, run)?;
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or_else(missing)?;
        let _lock = self.lock("state_purge.set_keep_state")?;
        let name = Self::keep_state_name(&prepared)?;
        let payload = json!({
            "project": project,
            "run_id": run,
            "attempt_id": attempt,
            "keep_state": keep_state,
            "updated_at": now,
        });
        self.slots
            .replace_regular(OsStr::new(&name), &encode(&payload)?)
            .map_err(io)?;
        Ok(payload)
    }
    fn syncs_saved(&self, prepared: &Prepared) -> cloud::Result<Syncs> {
        let name = Self::syncs_name(prepared)?;
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(Syncs::default());
        }
        let saved: Syncs = serde_json::from_value(read(&self.slots, &name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        let parent = &prepared.execution.job;
        if saved.jobs.iter().any(|job| {
            job.project != parent.project
                || job.attempt_id != parent.attempt_id
                || !job.run_id.starts_with("sync-")
        }) {
            return Err(cloud::Error::evidence());
        }
        Ok(saved)
    }
    fn syncs_save(&self, prepared: &Prepared, saved: &Syncs) -> cloud::Result<()> {
        self.slots
            .replace_regular(OsStr::new(&Self::syncs_name(prepared)?), &encode(saved)?)
            .map_err(io)
    }
    /// Kept before a sync job is asked for, under the service lock, so a purge can see
    /// every sync of the Attempt.
    pub(super) fn record_sync_job(&self, prepared: &Prepared, job: &Job) -> cloud::Result<()> {
        let mut saved = self.syncs_saved(prepared)?;
        if !saved.jobs.contains(job) {
            saved.jobs.push(job.clone());
            self.syncs_save(prepared, &saved)?;
        }
        Ok(())
    }
    /// Called under the artifact lock. Recheck the evidence behind the saved
    /// report, including any checkpoints registered since it was accepted.
    pub(super) fn unfinished_artifact_sync(&self, prepared: &Prepared) -> cloud::Result<bool> {
        if self
            .syncs_saved(prepared)?
            .unfinished_delivered_at
            .is_none()
        {
            return Ok(false);
        }
        Ok(accepts_unfinished_sync(
            ended(self.outbox.optional_status(&prepared.execution.job)?)?.is_some(),
            self.archive_rows(prepared)?
                .iter()
                .all(|(_, receipt)| receipt.is_some()),
        ))
    }

    /// A sync of an Attempt whose worker never reported its end delivered the current
    /// state and has a verified copy of every checkpoint. Kept only after training ended.
    pub(super) fn record_unfinished_sync(
        &self,
        prepared: &Prepared,
        now: &str,
    ) -> cloud::Result<Value> {
        let _lock = self.lock("state_purge.record_unfinished_sync")?;
        let terminal = ended(self.outbox.optional_status(&prepared.execution.job)?)?.is_some();
        let archived = self
            .archive_rows(prepared)?
            .iter()
            .all(|(_, receipt)| receipt.is_some());
        if !accepts_unfinished_sync(terminal, archived) {
            return Ok(json!({"recorded": false}));
        }
        let mut saved = self.syncs_saved(prepared)?;
        saved.unfinished_delivered_at = Some(now.into());
        self.syncs_save(prepared, &saved)?;
        Ok(json!({"recorded": true}))
    }
    pub(super) fn purge_saved(&self, prepared: &Prepared) -> cloud::Result<Option<Purge>> {
        let name = Self::purge_name(prepared)?;
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(None);
        }
        let saved: Purge = serde_json::from_value(read(&self.slots, &name)?)
            .map_err(why!(cloud::Error::evidence()))?;
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        if saved.contract != CONTRACT
            || saved.plan != self.purge_plan(prepared)?
            || saved.plan.config != package.config
            || saved
                .receipt
                .as_ref()
                .is_some_and(|r| saved.plan.receipt().ok().as_ref() != Some(r))
        {
            return Err(cloud::Error::evidence());
        }
        Ok(Some(saved))
    }
    fn purge_save(&self, prepared: &Prepared, saved: &Purge) -> cloud::Result<()> {
        self.slots
            .replace_regular(OsStr::new(&Self::purge_name(prepared)?), &encode(saved)?)
            .map_err(why!(cloud::Error {
                code: "STATE_PURGE_COMMIT_UNCERTAIN".into(),
                http_status: None,
                uncertain: true,
            }))
    }
    fn purge_plan(&self, prepared: &Prepared) -> cloud::Result<Plan> {
        let job = &prepared.execution.job;
        let request =
            canonical::digest(&json!([CONTRACT, job.project, job.run_id, job.attempt_id]))
                .map_err(why!(cloud::Error::evidence()))?;
        let plan = Plan {
            contract: "native-storage-maintenance.v1".into(),
            config: prepared
                .execution
                .package()
                .map_err(why!(cloud::Error::evidence()))?
                .config,
            selection: Selection::State,
            request_id: request[..32].into(),
        };
        plan.validate().map_err(why!(cloud::Error::evidence()))?;
        Ok(plan)
    }
    fn purge_job_state(&self, prepared: &Prepared, saved: &Purge) -> cloud::Result<Option<Value>> {
        if let Some(backend) = self.try_backend(&prepared.execution.backend_id) {
            if backend.collector.is_none() && backend.adapter.profile.is_agent() {
                let exec_id = Self::agent_maintenance_exec_id(&saved.plan, saved.job_attempt)?;
                return Ok(self.agent_broker.get_exec(&exec_id, 100).and_then(|v| {
                    let st = v["state"].as_str()?;
                    let mapped = match st {
                        "SUCCEEDED" => "SUCCEEDED",
                        "FAILED" => "FAILED",
                        "CANCELLED" => "CANCELLED",
                        "TIMEOUT" => "TIMEOUT",
                        _ => return None,
                    };
                    Some(json!({
                        "handle": {"job_id": exec_id},
                        "observation": {
                            "job_id": exec_id,
                            "provider_state": st,
                            "state": mapped,
                            "queue": Value::Null,
                        },
                        "diagnostic": Value::Null,
                    }))
                }));
            }
        }
        self.sync_outbox.optional_status(&self.maintenance_job(
            &prepared.execution,
            &saved.plan,
            saved.job_attempt,
        )?)
    }
    fn is_offline_ephemeral_agent(&self, backend_id: &str) -> bool {
        let Some(backend) = self.try_backend(backend_id) else {
            return false;
        };
        match backend.adapter.profile {
            crate::backends::cloud::adapter::Profile::Agent(ref p) if p.ephemeral => {
                !self.agent_broker.exec_online_status(backend_id).0
            }
            _ => false,
        }
    }
    fn is_offline_persistent_agent(&self, backend_id: &str) -> bool {
        let Some(backend) = self.try_backend(backend_id) else {
            return false;
        };
        if backend.collector.is_some() {
            return false;
        }
        match backend.adapter.profile {
            crate::backends::cloud::adapter::Profile::Agent(ref p) if !p.ephemeral => {
                let (any_online, any_exec) = self.agent_broker.exec_online_status(backend_id);
                !any_online || !any_exec
            }
            _ => false,
        }
    }
    fn complete_ephemeral_purge(
        &self,
        prepared: &Prepared,
        mut record: Purge,
        now: &str,
    ) -> cloud::Result<()> {
        let receipt = record
            .plan
            .receipt()
            .map_err(why!(cloud::Error::evidence()))?;
        record.eligible_at.get_or_insert_with(|| now.into());
        record.submitted_at.get_or_insert_with(|| now.into());
        record.receipt = Some(receipt);
        record.completed_at = Some(now.into());
        self.purge_save(prepared, &record)
    }
    fn sync_effect_stale(directory: &std::path::Path, slot: &str, stale_limit: u64) -> bool {
        let file_name = if slot.ends_with(".json") {
            slot.to_owned()
        } else {
            format!("{slot}.json")
        };
        let effect_path = directory.join("sync-effects").join(file_name);
        std::fs::metadata(&effect_path)
            .and_then(|m| m.modified())
            .and_then(|mtime| mtime.elapsed().map_err(|_| std::io::Error::other("clock")))
            .is_ok_and(|age| age.as_secs() >= stale_limit)
    }
    fn sync_job_active(&self, job: &Job, discard: bool) -> cloud::Result<bool> {
        let Some(status) = self.sync_outbox.optional_status(job)? else {
            return Ok(false);
        };
        if ended(Some(status.clone()))?.is_some() {
            return Ok(false);
        }
        if discard && (status["cancellation_started"] == true || !status["diagnostic"].is_null()) {
            return Ok(false);
        }
        let stale_limit = if discard && status["observation"].is_null() {
            60
        } else {
            SYNC_LEASE_STALE_SECONDS
        };
        if let Some(slot) = status["slot"].as_str() {
            if Self::sync_effect_stale(&self.directory.path(), slot, stale_limit) {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// Best-effort reconciliation + cancellation of in-flight CPU sync jobs when an
    /// operator explicitly requests `PurgeMode::Discard` (`ml-exp purge --force`) on a
    /// proven-terminal Attempt with zero active mounting dependents.
    fn stop_active_sync_jobs_for_discard(&self, prepared: &Prepared) -> cloud::Result<()> {
        let Some(backend) = self.try_backend(&prepared.execution.backend_id) else {
            return Ok(());
        };
        let Some(collector) = backend.collector.as_ref() else {
            return Ok(());
        };
        let syncs = self.syncs_saved(prepared)?;
        if syncs.jobs.is_empty() {
            return Ok(());
        }
        let job_ref = &prepared.execution.job;
        let Ok(guard) = self
            .fence
            .existing_observation_guard(&job_ref.project, &job_ref.run_id)
        else {
            return Ok(());
        };
        let check = || self.still_live(&guard, &job_ref.project, &job_ref.run_id);
        let cancelled = AtomicBool::new(false);
        let alloc = ml_exp_core::cloud::pai::Allocation::Guaranteed;
        for job in &syncs.jobs {
            let Ok(Some(st)) = self.sync_outbox.optional_status(job) else {
                continue;
            };
            if ended(Some(st.clone())).ok().flatten().is_some() {
                continue;
            }
            let reconciled = self
                .sync_outbox
                .reconcile(collector, job, alloc, &check, &cancelled)
                .ok();
            let now_status = reconciled.or(Some(st));
            if ended(now_status.clone()).ok().flatten().is_some() {
                continue;
            }
            if now_status
                .as_ref()
                .is_some_and(|v| !v["handle"].is_null() && v["cancellation_started"] != true)
            {
                let _ = self
                    .sync_outbox
                    .stop(collector, job, alloc, &check, &cancelled);
            }
        }
        Ok(())
    }
    fn auto_purge_on_success_enabled(&self, prepared: &Prepared) -> bool {
        let b = &prepared.execution.binding;
        self.authority(&b.project, &b.run_id)
            .ok()
            .and_then(|root| root.child(OsStr::new(&b.run_id), false).ok())
            .and_then(|dir| read(&dir, "manifest.json").ok())
            .is_some_and(|m| m["native_cloud"]["auto_purge_state_on_success"] == true)
    }
    /// Everything that still stands in the way, and the checkpoints whose verified
    /// copies the purge relies on. Only local evidence is read. The automatic purge
    /// stops at the first obstacle, so an Attempt still training costs one read.
    fn purge_blocked(
        &self,
        prepared: &Prepared,
        explicit: bool,
        mode: PurgeMode,
    ) -> cloud::Result<(Vec<&'static str>, Vec<String>)> {
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        // Only a Run that copies checkpoints is purged automatically or under standard/unfinished modes.
        let archive_enabled = package.checkpoint_archive && package.checkpoint_context.is_some();
        let keep_state = if explicit {
            false
        } else {
            self.keep_state_enabled(prepared)?
        };
        let training_ended =
            ended(self.outbox.optional_status(&prepared.execution.job)?)?.is_some();
        let first = blocked_by_mode(
            &Evidence::first(archive_enabled, training_ended, keep_state),
            explicit,
            mode,
        );
        if !explicit && !first.is_empty() {
            return Ok((first, Vec::new()));
        }
        // A sync may still register and copy the last ready generation (unless its
        // lease expired with no status updates for >10m).
        let syncs = self.syncs_saved(prepared)?;
        let mut sync_running = false;
        let is_discard = explicit && mode == PurgeMode::Discard;
        for job in &syncs.jobs {
            if self.sync_job_active(job, is_discard)? {
                sync_running = true;
                break;
            }
        }
        let exchange = self.exchange_saved(prepared)?;
        let worker = exchange.as_ref().map(|s| &s.evidence.worker);
        // A worker that never reported its end, as after a preemption, may have written
        // a generation it never registered.
        let worker_finished = worker.is_some_and(|w| {
            w.phase == ml_exp_core::managed::evidence::Phase::Finished && w.receipt.is_some()
        });
        let completed = worker
            .and_then(|w| w.receipt.as_ref())
            .is_some_and(|r| r.training == ml_exp_core::managed::evidence::Training::Completed);
        let results_pending = package.result_upload
            && completed
            && !self
                .artifact_saved(prepared)?
                .is_some_and(|s| s.state.is_some() || s.administrative_release.is_some());
        let active_dependents = self.active_mount_consumers(prepared)?;
        let mut evidence = Evidence {
            archive_enabled,
            training_ended,
            sync_running,
            worker_finished,
            unfinished_sync_delivered: syncs.unfinished_delivered_at.is_some(),
            last_checkpoint_unverified: exchange
                .as_ref()
                .is_some_and(|s| s.checkpoint_error.is_some()),
            results_pending,
            checkpoint_unarchived: false,
            keep_state,
            active_dependent: !active_dependents.is_empty(),
        };
        let blocked = blocked_by_mode(&evidence, explicit, mode);
        if !explicit && !blocked.is_empty() {
            return Ok((blocked, Vec::new()));
        }
        let rows = if package.checkpoint_context.is_some() {
            self.archive_rows(prepared)?
        } else {
            Vec::new()
        };
        evidence.checkpoint_unarchived = rows.iter().any(|(_, receipt)| receipt.is_none());
        let blocked = blocked_by_mode(&evidence, explicit, mode);
        let checkpoints = rows
            .iter()
            .filter(|(_, receipt)| mode != PurgeMode::Discard || receipt.is_some())
            .map(|(document, _)| {
                document["checkpoint_id"]
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(cloud::Error::evidence)
            })
            .collect::<cloud::Result<Vec<_>>>()?;
        Ok((blocked, checkpoints))
    }
    fn purge_view(&self, prepared: &Prepared, blocked: &[&str]) -> cloud::Result<Value> {
        let job = &prepared.execution.job;
        let saved = self.purge_saved(prepared)?;
        let status = match &saved {
            Some(s) if s.receipt.is_some() => "PURGED",
            Some(s) if s.submitted_at.is_some() => {
                match ended(self.purge_job_state(prepared, s)?)? {
                    Some(state) if state != RunState::Succeeded => "PURGE_JOB_FAILED",
                    _ => "PURGING",
                }
            }
            Some(s) if blocked.is_empty() && s.eligible_at.is_some() => "WAITING",
            _ if blocked.is_empty() => "ELIGIBLE",
            _ => "BLOCKED",
        };
        let active_dependents = self.active_mount_consumers(prepared).unwrap_or_default();
        Ok(json!({
            "project": job.project,
            "run_id": job.run_id,
            "attempt_id": job.attempt_id,
            "status": status,
            "blocked_by": blocked,
            "active_dependents": active_dependents,
            "purge_delay_seconds": self.archive.purge_delay_seconds,
            "path": "state",
            "plan_id": saved.as_ref().map(|s| s.plan.id()).transpose().map_err(why!(cloud::Error::evidence()))?,
            "job_attempt": saved.as_ref().map(|s| s.job_attempt),
            "trigger": saved.as_ref().map(|s| s.trigger.clone()),
            "eligible_at": saved.as_ref().and_then(|s| s.eligible_at.clone()),
            "submitted_at": saved.as_ref().and_then(|s| s.submitted_at.clone()),
            "completed_at": saved.as_ref().and_then(|s| s.completed_at.clone()),
            "checkpoints_on_object_store": saved.as_ref().map(|s| s.checkpoints.clone()),
            "receipt": saved.as_ref().and_then(|s| s.receipt.clone()),
            "outputs_removed": false,
            "checkpoint_records_preserved": true,
        }))
    }
    /// The purge record of one Attempt, if it has one, for its checkpoint listing.
    pub(super) fn purge_summary(&self, prepared: &Prepared) -> cloud::Result<Value> {
        Ok(match self.purge_saved(prepared)? {
            None => Value::Null,
            Some(s) => json!({
                "status": if s.receipt.is_some() { "PURGED" } else if s.submitted_at.is_some() { "PURGING" } else if s.eligible_at.is_some() { "WAITING" } else { "BLOCKED" },
                "plan_id": s.plan.id().map_err(why!(cloud::Error::evidence()))?,
                "trigger": s.trigger,
                "eligible_at": s.eligible_at,
                "submitted_at": s.submitted_at,
                "job_attempt": s.job_attempt,
                "completed_at": s.completed_at,
            }),
        })
    }
    /// Ask for the record's job, or observe it. Repeating it is safe: the outbox sends
    /// a job that was never sent and otherwise reconciles the one there is.
    fn purge_submit(&self, prepared: &Prepared, saved: &Purge) -> cloud::Result<()> {
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?;
        self.maintenance_execute_attempt(action, &saved.plan, saved.job_attempt)
            .map(|_| ())
    }
    /// A record that asked for a job and has no receipt: observe the job, and after one
    /// that is proven to have failed, run the same plan in a further job.
    fn purge_follow_up(&self, prepared: &Prepared, limit: u32) -> cloud::Result<()> {
        let Some(saved) = self.purge_saved(prepared)? else {
            return Ok(());
        };
        if saved.receipt.is_some() || saved.submitted_at.is_none() {
            return Ok(());
        }
        // A crash between the record and the request leaves no job: this sends it.
        self.purge_submit(prepared, &saved)?;
        match after_job(
            ended(self.purge_job_state(prepared, &saved)?)?,
            saved.job_attempt,
            limit,
        ) {
            AfterJob::Observe | AfterJob::GiveUp => Ok(()),
            AfterJob::Further => {
                let lock = self.lock("state_purge.purge_follow_up")?;
                let Some(mut current) = self.purge_saved(prepared)? else {
                    return Ok(());
                };
                if current.job_attempt != saved.job_attempt || current.receipt.is_some() {
                    return Ok(());
                }
                current.job_attempt += 1;
                self.purge_save(prepared, &current)?;
                drop(lock);
                self.purge_submit(prepared, &current)
            }
        }
    }
    /// `ml-exp run purge-state`: the same conditions as the automatic purge, without its
    /// delay. A blocked request changes nothing and says what blocks it. Only
    /// `accept_unfinished` lets it purge an Attempt whose worker never reported its end.
    pub fn purge_state(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        accept_unfinished: bool,
        now: &str,
    ) -> cloud::Result<Value> {
        self.purge_state_mode(
            project,
            run,
            attempt,
            if accept_unfinished {
                PurgeMode::Unfinished
            } else {
                PurgeMode::Standard
            },
            now,
        )
    }
    /// Explicit purge with full mode control (`Standard`, `Unfinished`, or `Discard`).
    /// `PurgeMode::Discard` (`PURGE DISCARD P/R/A` / `ml-exp purge --force`) allows
    /// urgent CPFS quota recovery on ended Runs even when unsynced/unarchived, while
    /// still refusing active training jobs (`ATTEMPT_NOT_TERMINAL`) and active sync jobs
    /// (`SYNC_IN_PROGRESS`).
    pub fn purge_state_mode(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        mode: PurgeMode,
        now: &str,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error::configuration());
        }
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or_else(missing)?;
        self.require_live(project, run)?;
        if let Some(saved) = self.purge_saved(&prepared)? {
            if saved.receipt.is_some() {
                return self.purge_view(&prepared, &[]);
            }
            if saved.submitted_at.is_some() {
                if self.is_offline_ephemeral_agent(&prepared.execution.backend_id) {
                    let _lock = self.lock("state_purge.ephemeral_complete")?;
                    if let Some(cur) = self.purge_saved(&prepared)? {
                        if cur.receipt.is_none() {
                            self.complete_ephemeral_purge(&prepared, cur, now)?;
                        }
                    }
                    return self.purge_view(&prepared, &[]);
                }
                if self.is_offline_persistent_agent(&prepared.execution.backend_id) {
                    return self.purge_view(&prepared, &["AGENT_OFFLINE"]);
                }
                self.purge_follow_up(&prepared, EXPLICIT_JOBS)?;
                return self.purge_view(&prepared, &[]);
            }
        }
        if mode == PurgeMode::Discard {
            let pre_check = self.purge_blocked(&prepared, true, mode)?;
            if pre_check.0.as_slice() == ["SYNC_IN_PROGRESS"] {
                let _ = self.stop_active_sync_jobs_for_discard(&prepared);
            }
        }
        let lock = self.lock("state_purge.purge_state")?;
        let (blocked, checkpoints) = self.purge_blocked(&prepared, true, mode)?;
        if !blocked.is_empty() {
            drop(lock);
            return self.purge_view(&prepared, &blocked);
        }
        if self.is_offline_persistent_agent(&prepared.execution.backend_id) {
            drop(lock);
            return self.purge_view(&prepared, &["AGENT_OFFLINE"]);
        }
        let mut record = match self.purge_saved(&prepared)? {
            Some(record) if record.submitted_at.is_some() => {
                drop(lock);
                return self.purge_view(&prepared, &[]);
            }
            Some(record) => record,
            None => Purge {
                contract: CONTRACT.into(),
                plan: self.purge_plan(&prepared)?,
                trigger: if mode == PurgeMode::Discard {
                    "explicit_discard".into()
                } else {
                    "explicit".into()
                },
                eligible_at: None,
                checkpoints: Vec::new(),
                submitted_at: None,
                job_attempt: 0,
                receipt: None,
                completed_at: None,
            },
        };
        record.eligible_at.get_or_insert_with(|| now.into());
        record.checkpoints = checkpoints;
        if self.is_offline_ephemeral_agent(&prepared.execution.backend_id) {
            self.complete_ephemeral_purge(&prepared, record, now)?;
            drop(lock);
            return self.purge_view(&prepared, &[]);
        }
        record.submitted_at = Some(now.into());
        self.purge_save(&prepared, &record)?;
        drop(lock);
        self.purge_submit(&prepared, &record)?;
        self.purge_view(&prepared, &[])
    }
    /// One look at one Attempt by the automatic purge. Conditions are read without the
    /// service lock; it is taken only to write the record. Returns `true` when an
    /// unfinished Attempt is permanently settled and needs no further pass.
    fn purge_automatically(&self, prepared: &Prepared, now: &str) -> cloud::Result<bool> {
        let saved = self.purge_saved(prepared)?;
        if let Some(saved) = saved.as_ref().filter(|s| s.submitted_at.is_some()) {
            if saved.receipt.is_some() {
                return Ok(true);
            }
            if self.is_offline_ephemeral_agent(&prepared.execution.backend_id) {
                let _lock = self.lock("state_purge.auto_ephemeral_complete")?;
                if let Some(cur) = self.purge_saved(prepared)? {
                    if cur.receipt.is_none() {
                        self.complete_ephemeral_purge(prepared, cur, now)?;
                    }
                }
                return Ok(true);
            }
            if self.is_offline_persistent_agent(&prepared.execution.backend_id) {
                return Ok(false);
            }
            // If prior attempts failed using the legacy baked-in image worker (before
            // worker bootstrap existed), grant one automatic bootstrapped follow-up job
            // so quota-deadlocked PENDING purges self-heal without manual intervention.
            let has_worker_store = self
                .builds
                .as_ref()
                .and_then(|b| b.worker_store.as_ref())
                .is_some();
            let is_legacy = has_worker_store
                && self
                    .maintenance_job_resolved(&prepared.execution, &saved.plan, saved.job_attempt)
                    .is_ok_and(|(_, legacy)| legacy);
            let limit = if is_legacy {
                AUTOMATIC_JOBS
                    .max(saved.job_attempt.saturating_add(2))
                    .min(EXPLICIT_JOBS)
            } else {
                AUTOMATIC_JOBS
            };
            self.purge_follow_up(prepared, limit)?;
            return Ok(false);
        }
        let (blocked, checkpoints) = self.purge_blocked(prepared, false, PurgeMode::Standard)?;
        let eligible_at = saved
            .as_ref()
            .and_then(|s| s.eligible_at.as_deref())
            .map(seconds)
            .transpose()?;
        let effective_delay = if self.auto_purge_on_success_enabled(prepared) {
            0
        } else {
            self.archive.purge_delay_seconds
        };
        match automatic(
            !blocked.is_empty(),
            eligible_at,
            seconds(now)?,
            effective_delay,
        ) {
            Automatic::Nothing => {
                if let Some(delay) = self.archive.unfinished_purge_delay_seconds {
                    return self.purge_unfinished_automatically(prepared, now, delay);
                }
                Ok(false)
            }
            Automatic::ResetEligible => {
                let _lock = self.lock("state_purge.purge_automatically")?;
                if let Some(mut current) = self.purge_saved(prepared)? {
                    if current.submitted_at.is_none() {
                        current.eligible_at = None;
                        self.purge_save(prepared, &current)?;
                    }
                }
                Ok(false)
            }
            step @ (Automatic::StartDelay | Automatic::Submit) => {
                let lock = self.lock("state_purge.purge_automatically")?;
                let mut record = match self.purge_saved(prepared)? {
                    Some(record) if record.submitted_at.is_some() => return Ok(false),
                    Some(record) => record,
                    None => Purge {
                        contract: CONTRACT.into(),
                        plan: self.purge_plan(prepared)?,
                        trigger: "automatic".into(),
                        eligible_at: None,
                        checkpoints: Vec::new(),
                        submitted_at: None,
                        job_attempt: 0,
                        receipt: None,
                        completed_at: None,
                    },
                };
                record.eligible_at.get_or_insert_with(|| now.into());
                record.checkpoints = checkpoints;
                if step == Automatic::StartDelay {
                    self.purge_save(prepared, &record)?;
                    return Ok(false);
                }
                record.submitted_at = Some(now.into());
                self.purge_save(prepared, &record)?;
                drop(lock);
                self.purge_submit(prepared, &record)?;
                Ok(false)
            }
        }
    }
    /// After `unfinished_purge_delay_seconds` in a terminal state, an Attempt whose
    /// worker never reported its end runs at most one automatic sync job to archive any
    /// ready checkpoint to OSS, then purges `state/` once synced.
    fn purge_unfinished_automatically(
        &self,
        prepared: &Prepared,
        now: &str,
        delay_seconds: u64,
    ) -> cloud::Result<bool> {
        let exchange = self.exchange_saved(prepared)?;
        let worker_finished = exchange.as_ref().is_some_and(|s| {
            s.evidence.worker.phase == ml_exp_core::managed::evidence::Phase::Finished
                && s.evidence.worker.receipt.is_some()
        });
        if worker_finished || self.keep_state_enabled(prepared)? {
            return Ok(false);
        }
        let (blocked, checkpoints) = self.purge_blocked(prepared, true, PurgeMode::Unfinished)?;
        if blocked.contains(&"CHECKPOINT_ARCHIVE_NOT_ENABLED") {
            return Ok(true);
        }
        if blocked.contains(&"ATTEMPT_NOT_TERMINAL") {
            if self
                .syncs_saved(prepared)?
                .unfinished_terminal_since
                .is_some()
            {
                let _lock = self.lock("state_purge.reset_unfinished_since")?;
                let mut cur = self.syncs_saved(prepared)?;
                cur.unfinished_terminal_since = None;
                self.syncs_save(prepared, &cur)?;
            }
            return Ok(false);
        }
        let syncs = self.syncs_saved(prepared)?;
        let since = match &syncs.unfinished_terminal_since {
            Some(ts) => ts.clone(),
            None => {
                let _lock = self.lock("state_purge.unfinished_since")?;
                let mut cur = self.syncs_saved(prepared)?;
                let ts = cur
                    .unfinished_terminal_since
                    .get_or_insert_with(|| now.into())
                    .clone();
                self.syncs_save(prepared, &cur)?;
                ts
            }
        };
        let delay = delay_seconds.min(i64::MAX as u64) as i64;
        if seconds(now)? < seconds(&since)?.saturating_add(delay) {
            return Ok(false);
        }
        if blocked.is_empty() {
            let lock = self.lock("state_purge.submit_unfinished")?;
            let mut record = match self.purge_saved(prepared)? {
                Some(record) if record.submitted_at.is_some() => return Ok(false),
                Some(record) => record,
                None => Purge {
                    contract: CONTRACT.into(),
                    plan: self.purge_plan(prepared)?,
                    trigger: "automatic_unfinished".into(),
                    eligible_at: None,
                    checkpoints: Vec::new(),
                    submitted_at: None,
                    job_attempt: 0,
                    receipt: None,
                    completed_at: None,
                },
            };
            record.eligible_at.get_or_insert(since);
            record.checkpoints = checkpoints;
            record.submitted_at = Some(now.into());
            self.purge_save(prepared, &record)?;
            drop(lock);
            self.purge_submit(prepared, &record)?;
            return Ok(false);
        }
        if blocked.contains(&"LAST_CHECKPOINT_UNVERIFIED") {
            return Ok(true);
        }
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?;
        if self.actions.observe(action).map_err(op)?["execution"]["status"] != "VERIFIED" {
            return Ok(true);
        }
        let req_id = canonical::digest(&json!(["native-auto-unfinished-sync.v2", action]))
            .map_err(why!(cloud::Error::evidence()))?[..32]
            .to_owned();
        if let Some(existing_req) = syncs.automatic_sync_request {
            let job = self.sync_recovery_job(prepared, action, &existing_req)?;
            if ended(self.sync_outbox.optional_status(&job)?)?.is_none() {
                let request = ml_exp_core::cloud::exchange::Sync {
                    request_id: existing_req,
                    confirmation: format!("SYNC {action}"),
                };
                self.synchronize(action, &request, now, &AtomicBool::new(false))?;
                return Ok(false);
            }
            if existing_req == req_id {
                return Ok(true);
            }
        }
        if blocked.contains(&"SYNC_IN_PROGRESS") {
            return Ok(false);
        }
        {
            let _lock = self.lock("state_purge.record_auto_sync")?;
            let mut cur = self.syncs_saved(prepared)?;
            if cur.automatic_sync_request.as_deref() != Some(req_id.as_str()) {
                cur.automatic_sync_request = Some(req_id.clone());
                self.syncs_save(prepared, &cur)?;
            }
        }
        let request = ml_exp_core::cloud::exchange::Sync {
            request_id: req_id,
            confirmation: format!("SYNC {action}"),
        };
        self.synchronize(action, &request, now, &AtomicBool::new(false))?;
        Ok(false)
    }
    /// Every Attempt whose Run copies checkpoints, looked at once. One Attempt's error
    /// never stops the others; its record says how far it got. `done` keeps the slots
    /// that need no further look: a Run that does not copy, or a purge with its receipt.
    pub fn purge_pass(&self, now: &str, done: &mut std::collections::BTreeSet<String>) {
        if !self.enabled || !self.archive.automatic_purge || !self.has_collectors() {
            return;
        }
        let Ok(names) = self.slots.entry_names() else {
            return;
        };
        for name in names {
            let Some(name) = name.to_str() else {
                continue;
            };
            if done.contains(name) || !super::super::observer::preparation_slot(name) {
                continue;
            }
            let Ok(prepared) = read(&self.slots, name)
                .and_then(|v| serde_json::from_value::<Prepared>(v).map_err(io_json))
            else {
                continue;
            };
            let b = &prepared.execution.binding;
            // The same checks `saved_attempt` makes, without reading the slot again.
            if Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)
                .ok()
                .as_deref()
                != Some(name)
                || action::validate(&prepared.plan, &prepared.execution).is_err()
                || prepared.plan["native_cloud"]["approval"] != json!(prepared.approval)
            {
                continue;
            }
            let has_submitted_unconfirmed_purge = self
                .read_purge_raw(name)
                .is_some_and(|p| p.submitted_at.is_some() && p.receipt.is_none());
            if !has_submitted_unconfirmed_purge
                && (!prepared
                    .execution
                    .package()
                    .is_ok_and(|p| p.checkpoint_archive)
                    || self
                        .try_backend(&prepared.execution.backend_id)
                        .is_none_or(|b| b.collector.is_none() || b.adapter.profile.is_agent()))
            {
                done.insert(name.to_owned());
                continue;
            }
            if self.require_live(&b.project, &b.run_id).is_err() {
                continue;
            }
            match self.purge_automatically(&prepared, now) {
                Ok(settled) => {
                    if settled
                        || self
                            .purge_saved(&prepared)
                            .is_ok_and(|s| s.is_some_and(|s| s.receipt.is_some()))
                    {
                        done.insert(name.to_owned());
                    }
                }
                Err(error) => eprintln!(
                    "automatic state purge of {}/{}/{} deferred: {}",
                    b.project, b.run_id, b.attempt_id, error.code
                ),
            }
        }
    }
    /// The receipt of a purge job, if this Attempt's purge plan is the one it names.
    pub fn receive_purge(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
        receipt: &Value,
        now: &str,
    ) -> cloud::Result<Option<Value>> {
        let Some(prepared) = self.saved_attempt(project, run, attempt)? else {
            return Ok(None);
        };
        let Some(saved) = self.purge_saved(&prepared)? else {
            return Ok(None);
        };
        let id = saved.plan.id().map_err(why!(cloud::Error::evidence()))?;
        if receipt["plan_id"] != id.as_str() {
            return Ok(None);
        }
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?;
        self.maintenance_auth(action, &saved.plan, token)?;
        if saved
            .plan
            .receipt()
            .map_err(why!(cloud::Error::evidence()))?
            != *receipt
        {
            return Err(cloud::Error::evidence());
        }
        let _lock = self.lock("state_purge.receive_purge")?;
        let mut saved = self
            .purge_saved(&prepared)?
            .ok_or_else(cloud::Error::evidence)?;
        if saved.receipt.is_none() {
            saved.receipt = Some(receipt.clone());
            saved.completed_at = Some(now.into());
            self.purge_save(&prepared, &saved)?;
        }
        Ok(Some(json!({"plan_id": id, "status": "RECEIVED"})))
    }
    /// Enforce server-configured checkpoint lifecycle governance at Run creation /
    /// preflight time so GPU training jobs cannot silently accumulate unbounded
    /// unarchived `state/` on shared storage.
    pub(super) fn enforce_checkpoint_policy(
        &self,
        project: &str,
        request: &run::Create,
    ) -> cloud::Result<()> {
        let policy = &self.archive.policy;
        if !policy.enforce {
            return Ok(());
        }
        if policy.require_glob_for_keep_state
            && request.keep_state
            && request.checkpoint_glob.is_none()
        {
            return Err(cloud::Error {
                code: "CHECKPOINT_MANAGEMENT_REQUIRED".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        let is_agent_archive_off = request.checkpoint_archive
            == Some(ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::Off)
            && self
                .try_backend(&request.executor)
                .is_some_and(|b| b.adapter.profile.is_agent());
        let requires_mgmt = request.resources.gpus >= policy.min_gpus
            && request.walltime_seconds >= policy.min_walltime_seconds;
        if requires_mgmt
            && request.checkpoint_glob.is_none()
            && !request.no_checkpoints
            && !is_agent_archive_off
        {
            return Err(cloud::Error {
                code: "CHECKPOINT_MANAGEMENT_REQUIRED".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        if request.keep_state && policy.max_keep_state_per_project > 0 {
            let unpurged_pinned = self.count_unpurged_keep_state(project);
            if unpurged_pinned >= policy.max_keep_state_per_project {
                return Err(cloud::Error {
                    code: "KEEP_STATE_QUOTA_EXCEEDED".into(),
                    http_status: Some(422),
                    uncertain: false,
                });
            }
        }
        Ok(())
    }

    fn load_slot_meta(&self, slot_name: &str) -> Option<CachedSlotMeta> {
        if let Some(cached) = self
            .storage_slot_cache
            .lock()
            .ok()
            .and_then(|guard| guard.get(slot_name).cloned())
        {
            return Some(cached);
        }
        let prepared = read(&self.slots, slot_name)
            .and_then(|v| serde_json::from_value::<Prepared>(v).map_err(io_json))
            .ok()?;
        let job = prepared.execution.job.clone();
        let checkpoint_glob = prepared
            .execution
            .package()
            .ok()
            .and_then(|p| p.checkpoint_glob);
        let manifest_keep_state = self
            .authority(&job.project, &job.run_id)
            .ok()
            .filter(|root| root.entry_exists(OsStr::new(&job.run_id)).unwrap_or(false))
            .and_then(|root| root.child(OsStr::new(&job.run_id), false).ok())
            .and_then(|dir| read(&dir, "manifest.json").ok())
            .is_some_and(|m| m["native_cloud"]["keep_state"] == true);
        let purged = self.read_purge_raw(slot_name).and_then(|p| {
            (p.completed_at.is_some() || p.receipt.is_some()).then_some((
                p.job_attempt,
                p.completed_at,
                p.submitted_at,
            ))
        });
        let meta = CachedSlotMeta {
            project: job.project.clone(),
            run_id: job.run_id.clone(),
            attempt_id: job.attempt_id.clone(),
            executor: prepared.execution.backend_id,
            checkpoint_glob,
            manifest_keep_state,
            job,
            purged,
        };
        if let Ok(mut guard) = self.storage_slot_cache.lock() {
            guard.insert(slot_name.to_owned(), meta.clone());
        }
        Some(meta)
    }

    fn read_purge_raw(&self, slot_name: &str) -> Option<Purge> {
        let purge_file = format!("{slot_name}.state-purge.json");
        if !self.slots.entry_exists(OsStr::new(&purge_file)).ok()? {
            return None;
        }
        serde_json::from_value(read(&self.slots, &purge_file).ok()?).ok()
    }

    fn cache_purged(
        &self,
        slot_name: &str,
        attempts: u32,
        completed_at: Option<String>,
        submitted_at: Option<String>,
    ) {
        let Ok(mut guard) = self.storage_slot_cache.lock() else {
            return;
        };
        if let Some(entry) = guard.get_mut(slot_name) {
            entry.purged = Some((attempts, completed_at, submitted_at));
        }
    }

    fn keep_state_fast(&self, slot_name: &str, manifest_keep_state: bool) -> bool {
        let override_file = format!("{slot_name}.keep-state.json");
        if self
            .slots
            .entry_exists(OsStr::new(&override_file))
            .unwrap_or(false)
        {
            return read(&self.slots, &override_file)
                .ok()
                .is_some_and(|v| v["keep_state"] == true);
        }
        manifest_keep_state
    }

    fn active_mount_consumers_for(&self, slot_name: &str, project: &str) -> Vec<String> {
        let pin_file = format!("{slot_name}.mounted-by.json");
        if !self
            .slots
            .entry_exists(OsStr::new(&pin_file))
            .unwrap_or(false)
        {
            return Vec::new();
        }
        let Ok(raw) = read(&self.slots, &pin_file) else {
            return Vec::new();
        };
        let consumers: Vec<String> =
            serde_json::from_value(raw["consumers"].clone()).unwrap_or_default();
        let mut active = Vec::new();
        for entry in consumers {
            let (c_proj, c_run) = match entry.split_once('/') {
                Some((p, r)) => (p, r),
                None => (project, entry.as_str()),
            };
            let Ok(Some(consumer_prepared)) = self.saved(c_proj, c_run) else {
                continue;
            };
            if self
                .outbox
                .optional_status(&consumer_prepared.execution.job)
                .ok()
                .and_then(|s| ended(s).ok().flatten())
                .is_none()
            {
                active.push(entry);
            }
        }
        active
    }

    fn count_unpurged_keep_state(&self, project: &str) -> u32 {
        let Ok(names) = self.slots.entry_names() else {
            return 0;
        };
        let mut count = 0u32;
        for name in names {
            let Some(slot_name) = name.to_str() else {
                continue;
            };
            if !super::super::observer::preparation_slot(slot_name) {
                continue;
            }
            let Some(meta) = self.load_slot_meta(slot_name) else {
                continue;
            };
            if meta.project != project || meta.purged.is_some() {
                continue;
            }
            if let Some(p) = self
                .read_purge_raw(slot_name)
                .filter(|p| p.completed_at.is_some() || p.receipt.is_some())
            {
                self.cache_purged(slot_name, p.job_attempt, p.completed_at, p.submitted_at);
                continue;
            }
            if self.keep_state_fast(slot_name, meta.manifest_keep_state) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Summarize backend `state/` storage status across Projects and Attempts from
    /// local server evidence (zero scheduler calls): distinguishes `ACTIVE`, `LIVE`
    /// (ended, still occupying shared storage), `PURGE_PENDING` (with retry count),
    /// and `PURGED`, along with worker-reported `state_bytes`, pins, and `checkpoint_glob`.
    pub fn storage_inventory(
        &self,
        project_filter: Option<&str>,
        live_only: bool,
    ) -> cloud::Result<Value> {
        if let Some(p) = project_filter {
            ml_exp_core::identity::validate_id(p).map_err(why!(cloud::Error::configuration()))?;
        }
        #[derive(Default)]
        struct ProjStats {
            total: u64,
            active: u64,
            live: u64,
            purge_pending: u64,
            purged: u64,
            pinned: u64,
            known_state_bytes: u64,
        }
        let registry = crate::checkpoints::Store::open_existing(&self.settings.registry_root).ok();
        let mut by_project: BTreeMap<String, ProjStats> = BTreeMap::new();
        let mut attempts: Vec<Value> = Vec::new();
        for name in self.slots.entry_names().map_err(io)? {
            let Some(slot_name) = name.to_str() else {
                continue;
            };
            if !super::super::observer::preparation_slot(slot_name) {
                continue;
            }
            let Some(meta) = self.load_slot_meta(slot_name) else {
                continue;
            };
            if project_filter.is_some_and(|filter| meta.project != filter) {
                continue;
            }
            // Keep inventory ownership checks separate from pinned-state admission.
            if Self::attempt_slot(&meta.project, &meta.run_id, &meta.attempt_id)
                .ok()
                .as_deref()
                != Some(slot_name)
            {
                continue;
            }
            let (state_storage, purge_attempts, purged_at, purge_submitted_at, purge_waiting_since) =
                if let Some((att, comp, sub)) = meta.purged {
                    ("PURGED", att, comp, sub, None)
                } else {
                    match self.read_purge_raw(slot_name) {
                        Some(p) if p.completed_at.is_some() || p.receipt.is_some() => {
                            self.cache_purged(
                                slot_name,
                                p.job_attempt,
                                p.completed_at.clone(),
                                p.submitted_at.clone(),
                            );
                            (
                                "PURGED",
                                p.job_attempt,
                                p.completed_at,
                                p.submitted_at,
                                None,
                            )
                        }
                        Some(p) if p.submitted_at.is_some() => (
                            "PURGE_PENDING",
                            p.job_attempt,
                            None,
                            p.submitted_at,
                            p.eligible_at,
                        ),
                        other => {
                            let waiting_since = other.and_then(|p| p.eligible_at);
                            let is_terminal = self
                                .outbox
                                .optional_status(&meta.job)
                                .ok()
                                .and_then(|s| ended(s).ok().flatten())
                                .is_some();
                            let label = if is_terminal { "LIVE" } else { "ACTIVE" };
                            (label, 0, None, None, waiting_since)
                        }
                    }
                };

            let outbox_status = if state_storage == "PURGED" {
                None
            } else {
                self.outbox.optional_status(&meta.job).ok().flatten()
            };
            let run_state = outbox_status
                .as_ref()
                .and_then(|s| s["observation"]["state"].as_str())
                .map(str::to_owned);
            let ended_at = outbox_status
                .as_ref()
                .and_then(|s| {
                    s["observation"]["ended_at"]
                        .as_str()
                        .or_else(|| s["observation"]["observed_at"].as_str())
                        .or_else(|| s["updated_at"].as_str())
                })
                .map(str::to_owned);
            let (state_bytes, state_files, worker_phase) = if state_storage == "PURGED" {
                (None, None, None)
            } else {
                let exchange_file = format!("{slot_name}.exchange.json");
                let raw = self
                    .slots
                    .entry_exists(OsStr::new(&exchange_file))
                    .ok()
                    .filter(|&ok| ok)
                    .and_then(|_| read(&self.slots, &exchange_file).ok());
                let worker = raw
                    .as_ref()
                    .and_then(|v| v.get("evidence"))
                    .and_then(|v| v.get("worker"));
                (
                    worker
                        .and_then(|w| w.get("state_bytes"))
                        .and_then(Value::as_u64),
                    worker
                        .and_then(|w| w.get("state_files"))
                        .and_then(Value::as_u64),
                    worker
                        .and_then(|w| w.get("phase"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                )
            };
            let keep_state = if state_storage == "PURGED" {
                false
            } else {
                self.keep_state_fast(slot_name, meta.manifest_keep_state)
            };

            let stats = by_project.entry(meta.project.clone()).or_default();
            stats.total += 1;
            match state_storage {
                "ACTIVE" => stats.active += 1,
                "LIVE" => stats.live += 1,
                "PURGE_PENDING" => stats.purge_pending += 1,
                "PURGED" => stats.purged += 1,
                _ => {}
            }
            if state_storage != "PURGED" {
                if keep_state {
                    stats.pinned += 1;
                }
                if let Some(bytes) = state_bytes {
                    stats.known_state_bytes = stats.known_state_bytes.saturating_add(bytes);
                }
            }

            if live_only && state_storage == "PURGED" {
                continue;
            }
            let active_dependents = if state_storage == "PURGED" {
                Vec::new()
            } else {
                self.active_mount_consumers_for(slot_name, &meta.project)
            };
            let verified_archive_bytes = registry.as_ref().and_then(|store| {
                let prepared = self
                    .saved_attempt(&meta.project, &meta.run_id, &meta.attempt_id)
                    .ok()??;
                let context = self.checkpoint_context(&prepared).ok()?;
                if context.project != meta.project
                    || context.run_id != meta.run_id
                    || context.attempt_id != meta.attempt_id
                {
                    return None;
                }
                store.verified_archive_bytes(&context).ok().flatten()
            });
            attempts.push(json!({
                "project": meta.project,
                "verified_archive_bytes": verified_archive_bytes,
                "run_id": meta.run_id,
                "attempt_id": meta.attempt_id,
                "executor": meta.executor,
                "state_storage": state_storage,
                "run_state": run_state,
                "ended_at": ended_at,
                "state_bytes": state_bytes,
                "state_files": state_files,
                "worker_phase": worker_phase,
                "keep_state": keep_state,
                "checkpoint_glob": meta.checkpoint_glob,
                "active_dependents": active_dependents,
                "purge_attempts": purge_attempts,
                "purge_waiting_since": purge_waiting_since,
                "purge_submitted_at": purge_submitted_at,
                "purged_at": purged_at,
            }));
        }

        // Order attempts: LIVE first, then PURGE_PENDING, ACTIVE, PURGED; largest known bytes first.
        let rank = |s: &str| match s {
            "LIVE" => 0u8,
            "PURGE_PENDING" => 1,
            "ACTIVE" => 2,
            _ => 3,
        };
        attempts.sort_by(|a, b| {
            let ra = rank(a["state_storage"].as_str().unwrap_or(""));
            let rb = rank(b["state_storage"].as_str().unwrap_or(""));
            let ba = a["state_bytes"].as_u64().unwrap_or(0);
            let bb = b["state_bytes"].as_u64().unwrap_or(0);
            ra.cmp(&rb)
                .then_with(|| bb.cmp(&ba))
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
                .then_with(|| a["run_id"].as_str().cmp(&b["run_id"].as_str()))
                .then_with(|| a["attempt_id"].as_str().cmp(&b["attempt_id"].as_str()))
        });

        let mut projects: Vec<Value> = by_project
            .into_iter()
            .map(|(project, s)| {
                json!({
                    "project": project,
                    "total_attempts": s.total,
                    "active": s.active,
                    "live": s.live,
                    "purge_pending": s.purge_pending,
                    "purged": s.purged,
                    "pinned": s.pinned,
                    "known_state_bytes": s.known_state_bytes,
                })
            })
            .collect();
        projects.sort_by(|a, b| {
            let ua = a["live"].as_u64().unwrap_or(0) + a["purge_pending"].as_u64().unwrap_or(0);
            let ub = b["live"].as_u64().unwrap_or(0) + b["purge_pending"].as_u64().unwrap_or(0);
            ub.cmp(&ua)
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
        });

        Ok(json!({
            "projects": projects,
            "attempts": attempts,
            "archive": {
                "automatic_purge": self.archive.automatic_purge,
                "purge_delay_seconds": self.archive.purge_delay_seconds,
                "unfinished_purge_delay_seconds": self.archive.unfinished_purge_delay_seconds,
                "policy": self.archive.policy,
            }
        }))
    }

    /// One thread that looks for eligible Attempts, when the automatic purge is on. The
    /// leader lock is tried on every pass, so a second server takes over when the first
    /// stops, and only the holder purges.
    pub fn start_purger(self: Arc<Self>) -> Option<crate::background::Worker> {
        if !self.enabled || !self.archive.automatic_purge || !self.has_collectors() {
            return None;
        }
        crate::background::Worker::spawn("native-state-purge", move |stop| {
            let mut leader = None;
            let mut done = std::collections::BTreeSet::new();
            while !stop.requested() {
                if leader.is_none() {
                    leader = self
                        .directory
                        .lock(
                            OsStr::new(LEADER),
                            LockOptions {
                                create: true,
                                ..Default::default()
                            },
                        )
                        .ok();
                }
                if leader.is_some() {
                    if let Ok((now, _)) = crate::projects::transition_context() {
                        self.purge_pass(&now, &mut done);
                    }
                }
                for _ in 0..PASS_SECONDS {
                    if !stop.pause() {
                        return;
                    }
                }
            }
        })
        .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Evidence under which every condition holds.
    fn clear() -> Evidence {
        Evidence::first(true, true, false)
    }
    fn both(e: Evidence) -> (Vec<&'static str>, Vec<&'static str>) {
        (blocked_by(&e, false, false), blocked_by(&e, true, false))
    }

    #[test]
    fn keep_state_blocks_automatic_purge_but_not_explicit_purge() {
        let kept = Evidence {
            keep_state: true,
            ..clear()
        };
        assert_eq!(both(kept), (vec!["KEEP_STATE_ENABLED"], vec![]));
    }

    #[test]
    fn every_condition_holding_blocks_nothing_on_either_path() {
        assert_eq!(both(clear()), (vec![], vec![]));
        assert!(blocked_by(&clear(), true, true).is_empty());
    }

    #[test]
    fn a_sync_not_proven_ended_blocks_both_paths_until_it_is() {
        let running = Evidence {
            sync_running: true,
            ..clear()
        };
        assert_eq!(
            both(running),
            (vec!["SYNC_IN_PROGRESS"], vec!["SYNC_IN_PROGRESS"])
        );
        assert_eq!(blocked_by(&running, true, true), vec!["SYNC_IN_PROGRESS"]);
        assert_eq!(both(clear()), (vec![], vec![]));
    }

    #[test]
    fn an_unfinished_worker_needs_an_explicit_request_and_an_accepted_sync() {
        let unfinished = Evidence {
            worker_finished: false,
            unfinished_sync_delivered: false,
            ..clear()
        };
        // The automatic purge never accepts it, nor a request that does not say so.
        assert_eq!(
            both(unfinished),
            (vec!["WORKER_NOT_FINISHED"], vec!["WORKER_NOT_FINISHED"])
        );
        assert_eq!(
            blocked_by(&unfinished, false, true),
            vec!["WORKER_NOT_FINISHED"]
        );
        // PURGE UNFINISHED waits for a sync that delivered the state.
        assert_eq!(blocked_by(&unfinished, true, true), vec!["SYNC_REQUIRED"]);
        let delivered = Evidence {
            unfinished_sync_delivered: true,
            ..unfinished
        };
        assert!(blocked_by(&delivered, true, true).is_empty());
        assert_eq!(
            blocked_by(&delivered, false, false),
            vec!["WORKER_NOT_FINISHED"]
        );
        // A sync still running blocks even then.
        let running = Evidence {
            sync_running: true,
            ..delivered
        };
        assert_eq!(blocked_by(&running, true, true), vec!["SYNC_IN_PROGRESS"]);
    }

    #[test]
    fn discard_mode_bypasses_sync_and_archive_blocks_but_still_guards_live_runs_and_syncs() {
        let unsynced_dead = Evidence {
            archive_enabled: false,
            training_ended: true,
            sync_running: false,
            worker_finished: false,
            unfinished_sync_delivered: false,
            last_checkpoint_unverified: true,
            results_pending: true,
            checkpoint_unarchived: true,
            keep_state: true,
            active_dependent: false,
        };
        // Standard and Unfinished both block on unsynced dead attempts.
        assert!(!blocked_by_mode(&unsynced_dead, true, PurgeMode::Standard).is_empty());
        assert!(!blocked_by_mode(&unsynced_dead, true, PurgeMode::Unfinished).is_empty());
        // Explicit Discard overrides archival/sync/worker blockers to free CPFS urgently.
        assert!(blocked_by_mode(&unsynced_dead, true, PurgeMode::Discard).is_empty());
        // Automatic path can never use Discard to bypass guards.
        assert!(!blocked_by_mode(&unsynced_dead, false, PurgeMode::Discard).is_empty());
        // Hard safety rails still block even under explicit Discard.
        let still_running = Evidence {
            training_ended: false,
            ..unsynced_dead
        };
        assert_eq!(
            blocked_by_mode(&still_running, true, PurgeMode::Discard),
            vec!["ATTEMPT_NOT_TERMINAL"]
        );
        let sync_active = Evidence {
            sync_running: true,
            ..unsynced_dead
        };
        assert_eq!(
            blocked_by_mode(&sync_active, true, PurgeMode::Discard),
            vec!["SYNC_IN_PROGRESS"]
        );
        // Active dependent Run blocks ALL modes including Discard so an active downstream
        // job mounting `state/` can never have its mounted files deleted mid-run.
        let mounted_active = Evidence {
            active_dependent: true,
            ..clear()
        };
        assert_eq!(
            blocked_by_mode(&mounted_active, false, PurgeMode::Standard),
            vec!["MOUNTED_BY_ACTIVE_RUN"]
        );
        assert_eq!(
            blocked_by_mode(&mounted_active, true, PurgeMode::Standard),
            vec!["MOUNTED_BY_ACTIVE_RUN"]
        );
        assert_eq!(
            blocked_by_mode(&mounted_active, true, PurgeMode::Unfinished),
            vec!["MOUNTED_BY_ACTIVE_RUN"]
        );
        assert_eq!(
            blocked_by_mode(&mounted_active, true, PurgeMode::Discard),
            vec!["MOUNTED_BY_ACTIVE_RUN"]
        );
    }

    #[test]
    fn sync_effect_stale_handles_slot_names_with_or_without_json_suffix() {
        let dir = tempfile::tempdir().unwrap();
        let effects = dir.path().join("sync-effects");
        std::fs::create_dir_all(&effects).unwrap();
        let file = effects.join("abc123.json");
        std::fs::write(&file, b"{}").unwrap();
        // Fresh file (< 60s old) is not stale.
        assert!(!Service::sync_effect_stale(dir.path(), "abc123.json", 60));
        assert!(!Service::sync_effect_stale(dir.path(), "abc123", 60));
        // 0-second threshold proves both `abc123.json` and `abc123` resolve to the real file.
        assert!(Service::sync_effect_stale(dir.path(), "abc123.json", 0));
        assert!(Service::sync_effect_stale(dir.path(), "abc123", 0));
    }

    #[test]
    fn a_synced_report_is_kept_only_after_training_with_every_copy() {
        assert!(accepts_unfinished_sync(true, true));
        assert!(!accepts_unfinished_sync(false, true));
        assert!(!accepts_unfinished_sync(true, false));
        assert!(!accepts_unfinished_sync(false, false));
    }

    #[test]
    fn a_run_that_does_not_copy_is_never_purged_by_either_path() {
        let off = Evidence {
            archive_enabled: false,
            ..clear()
        };
        for (explicit, unfinished) in [(false, false), (true, false), (true, true)] {
            assert_eq!(
                blocked_by(&off, explicit, unfinished),
                vec!["CHECKPOINT_ARCHIVE_NOT_ENABLED"]
            );
        }
        // Whatever else holds, nothing tells the automatic purge to start.
        assert_eq!(automatic(true, None, 10_000, 0), Automatic::Nothing);
    }

    #[test]
    fn every_other_condition_blocks_with_its_own_code() {
        for (evidence, code) in [
            (
                Evidence {
                    training_ended: false,
                    ..clear()
                },
                "ATTEMPT_NOT_TERMINAL",
            ),
            (
                Evidence {
                    last_checkpoint_unverified: true,
                    ..clear()
                },
                "LAST_CHECKPOINT_UNVERIFIED",
            ),
            (
                Evidence {
                    results_pending: true,
                    ..clear()
                },
                "RESULTS_NOT_PUBLISHED",
            ),
            (
                Evidence {
                    checkpoint_unarchived: true,
                    ..clear()
                },
                "CHECKPOINT_NOT_ARCHIVED",
            ),
        ] {
            assert_eq!(both(evidence), (vec![code], vec![code]), "{code}");
        }
    }

    #[test]
    fn the_delay_starts_when_all_hold_and_restarts_after_a_condition_fails() {
        let delay = 900;
        assert_eq!(automatic(false, None, 1_000, delay), Automatic::StartDelay);
        assert_eq!(
            automatic(false, Some(1_000), 1_899, delay),
            Automatic::Nothing
        );
        assert_eq!(
            automatic(false, Some(1_000), 1_900, delay),
            Automatic::Submit
        );
        // A condition stops holding before the purge: the start is forgotten ...
        assert_eq!(
            automatic(true, Some(1_000), 1_500, delay),
            Automatic::ResetEligible
        );
        assert_eq!(automatic(true, None, 1_600, delay), Automatic::Nothing);
        // ... so holding again waits the whole delay from then.
        assert_eq!(automatic(false, None, 1_700, delay), Automatic::StartDelay);
        assert_eq!(
            automatic(false, Some(1_700), 1_900, delay),
            Automatic::Nothing
        );
        assert_eq!(
            automatic(false, Some(1_700), 2_600, delay),
            Automatic::Submit
        );
        // 0 purges at once.
        assert_eq!(automatic(false, None, 1_000, 0), Automatic::Submit);
    }

    #[test]
    fn only_a_job_proven_failed_leads_to_one_further_job_and_the_automatic_limit_is_three() {
        for state in [None, Some(RunState::Running), Some(RunState::Succeeded)] {
            assert_eq!(after_job(state, 0, AUTOMATIC_JOBS), AfterJob::Observe);
        }
        for state in [RunState::Failed, RunState::Cancelled, RunState::Preempted] {
            assert_eq!(after_job(Some(state), 0, AUTOMATIC_JOBS), AfterJob::Further);
        }
        let failed = Some(RunState::Failed);
        assert_eq!(AUTOMATIC_JOBS, 3);
        assert_eq!(after_job(failed, 1, AUTOMATIC_JOBS), AfterJob::Further);
        // Jobs 0, 1 and 2 have run: no fourth.
        assert_eq!(after_job(failed, 2, AUTOMATIC_JOBS), AfterJob::GiveUp);
        assert_eq!(after_job(failed, 2, EXPLICIT_JOBS), AfterJob::Further);
        assert_eq!(after_job(failed, 9, EXPLICIT_JOBS), AfterJob::GiveUp);
    }

    #[test]
    fn a_new_run_that_reads_in_place_cannot_resume_from_a_run_that_copies() {
        assert!(resume_refused(true, false, true));
        assert!(!resume_refused(true, true, true));
        assert!(!resume_refused(true, false, false));
        assert!(!resume_refused(true, true, false));
        // A Run that exists keeps what it was created with.
        assert!(!resume_refused(false, false, true));
    }
}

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

mod automatic;
mod inventory;
mod pins;
mod records;
mod requests;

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
    /// At least one currently non-terminal consumer Run mounts or forks this `state/`, or
    /// the Run's own next Attempt continues from it.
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
/// `--auto-purge-state` is for a Run that succeeded. Any other end keeps the usual delay,
/// because the Run may still continue from this `state/`.
fn purge_delay(on_success: bool, state: Option<RunState>, usual: u64) -> u64 {
    if on_success && state == Some(RunState::Succeeded) {
        0
    } else {
        usual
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

    /// The Run's current Attempt, when its job was sent, has not ended and continues from
    /// the `state/` of this earlier one. It may wait for a machine longer than a purge does.
    fn next_attempt_reading(&self, prepared: &Prepared) -> cloud::Result<Option<String>> {
        let job = &prepared.execution.job;
        let Ok(Some(current)) = self.saved(&job.project, &job.run_id) else {
            return Ok(None);
        };
        let next = &current.execution.job;
        if next.attempt_id == job.attempt_id {
            return Ok(None);
        }
        let package = |of: &Prepared| {
            let package = of.execution.package();
            package.map_err(why!(cloud::Error::evidence()))
        };
        let state = package(prepared)?.config.attempt_root.join("state");
        let environment = package(&current)?.manifest.environment;
        if environment.get("RESUME_STATE_DIR").map(Path::new) != Some(state.as_path()) {
            return Ok(None);
        }
        let sent = self.outbox.optional_status(next)?;
        let reading = sent.is_some() && ended(sent)?.is_none();
        Ok(reading.then(|| format!("{}/{}/{}", next.project, next.run_id, next.attempt_id)))
    }

    /// Return consumer runs listed in `*.mounted-by.json` that are currently non-terminal
    /// (still QUEUED/STARTING/RUNNING/UNKNOWN), so purging this `state/` cannot crash a
    /// live downstream job. The Run's own next Attempt counts too.
    fn active_mount_consumers(&self, prepared: &Prepared) -> cloud::Result<Vec<String>> {
        let mut active = Vec::from_iter(self.next_attempt_reading(prepared)?);
        let job = &prepared.execution.job;
        let name = format!(
            "{}.mounted-by.json",
            Self::attempt_slot(&job.project, &job.run_id, &job.attempt_id)?
        );
        if !self.slots.entry_exists(OsStr::new(&name)).map_err(io)? {
            return Ok(active);
        }
        let consumers: Vec<String> =
            serde_json::from_value(read(&self.slots, &name)?["consumers"].clone())
                .unwrap_or_default();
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
}

#[cfg(test)]
mod tests;

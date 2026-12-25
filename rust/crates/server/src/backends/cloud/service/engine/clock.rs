//! When PAI started and ended a job, in its own words. The time of the submission includes
//! the queue, and a later sync sends packets for a job that ended days before.
//!
//! The times lie beside the slot. The release before this one refuses an outbox record with
//! a field that it does not know, so there they would hide every running job from it.
use super::*;
use ml_exp_core::cloud::{Job, pai};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

#[derive(Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Clock {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
}

fn load(slots: &Directory, name: &str) -> cloud::Result<Clock> {
    if !slots.entry_exists(OsStr::new(name)).map_err(io)? {
        return Ok(Clock::default());
    }
    serde_json::from_value(read(slots, name)?).map_err(why!(cloud::Error::evidence()))
}

/// Keep the times of this reply. PAI leaves a time empty until it has one, and a job that
/// ended in the queue has no start, so its end is no end of a run.
fn keep(slots: &Directory, name: &str, row: &Value, ended: bool) -> cloud::Result<()> {
    let row = pai::diagnostic_job(row);
    let at = |field: &str| {
        row[field]
            .as_str()
            .filter(|at| OffsetDateTime::parse(at, &Rfc3339).is_ok())
            .map(str::to_owned)
    };
    let old = load(slots, name)?;
    let running_at = at("running_at").or_else(|| old.running_at.clone());
    let finished_at = at("finished_at")
        .filter(|_| ended && running_at.is_some())
        .or_else(|| old.finished_at.clone());
    let next = Clock {
        running_at,
        finished_at,
    };
    if next != old {
        slots
            .replace_regular(OsStr::new(name), &encode(&next)?)
            .map_err(io)?;
    }
    Ok(())
}

impl Service {
    fn clock_name(job: &Job) -> cloud::Result<String> {
        Ok(format!(
            "{}.clock.json",
            Self::attempt_slot(&job.project, &job.run_id, &job.attempt_id)?
        ))
    }
    /// The adapter of a Run's job. Each read of the job also keeps its times.
    pub(super) fn timed(
        &self,
        adapter: Adapter<Shared>,
        job: &Job,
    ) -> cloud::Result<Adapter<Shared>> {
        let Some(profile) = adapter.profile.try_pai().cloned() else {
            return Ok(adapter);
        };
        let (slots, name, job) = (self.slots.clone(), Self::clock_name(job)?, job.clone());
        Ok(adapter.watched(move |reply| {
            // Only a view reads the times, so losing them must not fail the read itself.
            if let Ok(seen) = profile.validate_job(reply, &job, None) {
                let _ = keep(&slots, &name, reply, seen.state.is_terminal());
            }
        }))
    }
    pub(super) fn clock(&self, job: &Job) -> Clock {
        Self::clock_name(job)
            .and_then(|name| load(&self.slots, &name))
            .unwrap_or_default()
    }
}

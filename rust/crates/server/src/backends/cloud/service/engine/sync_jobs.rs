//! The one path a synchronous CPU job takes to a provider. Write-ahead ordering
//! stays in the outbox: this only decides between its two entry points.
use super::*;
use ml_exp_core::cloud::{Job, JobObservation, exchange::ResultJobLimits, pai::Allocation};

/// Whether the last observation of an outbox entry says that its job ended, in any way.
pub(in super::super) fn has_ended(entry: &Value) -> bool {
    serde_json::from_value(entry["observation"]["state"].clone())
        .is_ok_and(ml_exp_core::state::RunState::is_terminal)
}

/// A fresh read proving that this exact job ended. A failed read leaves a diagnostic
/// beside the old observation, so that observation proves nothing. An unreadable
/// observation is an error; anything else that falls short, including an entry not
/// observed yet, returns None.
pub(super) fn proven_terminal(state: &Value) -> cloud::Result<Option<JobObservation>> {
    if state["observation"].is_null() {
        return Ok(None);
    }
    let observation: JobObservation = serde_json::from_value(state["observation"].clone())
        .map_err(why!(cloud::Error::evidence()))?;
    Ok((state["diagnostic"].is_null()
        && state["handle"]["job_id"] == observation.job_id
        && observation.state.is_terminal())
    .then_some(observation))
}

impl Service {
    /// A job keeps the limits its outbox entry recorded, so changing the configuration
    /// cannot orphan a job that exists. It reaches only a job not yet recorded: raising
    /// the limit helps through a new request or an explicit retry of a failed sync.
    pub(super) fn with_result_limits(&self, backend: &str, mut job: Job) -> cloud::Result<Job> {
        let limits = match self.sync_outbox.recorded_job(&job)? {
            Some(recorded) => ResultJobLimits::of(&recorded),
            None => self.backend(backend)?.definition.result_job,
        };
        limits.apply(&mut job);
        Ok(job)
    }
    /// Prepare durably, then send only if the entry never started. Once started,
    /// a repeated call observes the same job and can never reach a create.
    pub(super) fn submit_once_or_reconcile(
        &self,
        adapter: &Adapter<Shared>,
        job: &Job,
        allocation: Allocation,
        check: &dyn Fn() -> cloud::Result<()>,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        self.sync_outbox
            .prepare(&adapter.profile, job, allocation, check)?;
        if self.sync_outbox.status(job)?["retry_safe"] == true {
            self.sync_outbox
                .execute(adapter, job, allocation, check, cancelled)
        } else {
            self.sync_outbox
                .reconcile(adapter, job, allocation, check, cancelled)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{has_ended, proven_terminal};
    use serde_json::json;

    #[test]
    fn a_preempted_job_has_ended_and_one_with_an_unknown_state_has_not() {
        let seen = |state: &str| has_ended(&json!({"observation": {"state": state}}));
        assert!(["SUCCEEDED", "FAILED", "CANCELLED", "PREEMPTED"].map(seen) == [true; 4]);
        assert!(["QUEUED", "RUNNING", "UNKNOWN", "OTHER"].map(seen) == [false; 4]);
        assert!(!has_ended(&json!({"observation": null})));
    }

    #[test]
    fn an_entry_not_observed_yet_proves_nothing() {
        let state = json!({"handle": {"job_id": "dlc-1"}, "diagnostic": null});
        assert!(proven_terminal(&state).unwrap().is_none());
        let state = json!({"handle": {"job_id": "dlc-1"}, "observation": null});
        assert!(proven_terminal(&state).unwrap().is_none());
    }

    #[test]
    fn an_unreadable_observation_is_an_error() {
        let state = json!({"handle": {"job_id": "dlc-1"}, "observation": {"state": 7}});
        assert!(proven_terminal(&state).is_err());
    }
}

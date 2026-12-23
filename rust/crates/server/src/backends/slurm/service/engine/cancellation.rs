//! Persist cancellation intent before the exact-job RPC. Repeated explicit
//! calls reconcile the helper's durable cancel outbox; they never resubmit.
use super::*;
use crate::backends::slurm::{CallOutcome, call};
use ml_exp_core::slurm::cancellation::State;
use std::time::Duration;
impl Service {
    fn dispatch_is_in_flight(status: &str, phase_present: bool) -> bool {
        phase_present && matches!(status, "PREPARED" | "EXECUTING")
    }

    fn wait_for_dispatch_to_settle(&self, action: &str) -> Result<()> {
        const POLLS: usize = 20;
        const INTERVAL: Duration = Duration::from_millis(100);
        for _ in 0..POLLS {
            let phase_present = self.dispatch_phase(action).is_some();
            let observed = self.actions.observe(action)?;
            let status = observed["execution"]["status"].as_str().unwrap_or_default();
            if !Self::dispatch_is_in_flight(status, phase_present) {
                return Ok(());
            }
            std::thread::sleep(INTERVAL);
        }
        let phase_present = self.dispatch_phase(action).is_some();
        let observed = self.actions.observe(action)?;
        let status = observed["execution"]["status"].as_str().unwrap_or_default();
        if Self::dispatch_is_in_flight(status, phase_present) {
            Err(Error::Busy)
        } else {
            Ok(())
        }
    }

    fn cancellation_request(&self, prepared: &Prepared) -> Result<helper::Request> {
        let snapshot = self.actions.observe(
            prepared.plan["action_id"]
                .as_str()
                .ok_or(Error::Authority)?,
        )?;
        if snapshot["execution"]["status"] != "VERIFIED" {
            return Err(Error::Conflict);
        }
        let job = snapshot["execution"]["result"]["submission"]["backend_job_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        helper::Request::cancel_job(prepared.request.intent().clone(), job.into())
            .map_err(why!(Error::Authority))
    }
    fn cancellation_name(prepared: &Prepared) -> Result<String> {
        Ok(format!(
            "{}.cancellation.json",
            native::attempt_slot(
                &prepared.binding.project,
                &prepared.binding.run_id,
                &prepared.binding.attempt_id
            )?
        ))
    }
    pub(super) fn cancellation_state(&self, prepared: &Prepared) -> Result<Option<State>> {
        let name = Self::cancellation_name(prepared)?;
        if !self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            return Ok(None);
        }
        let bytes = self
            .slots
            .read_whole(OsStr::new(&name))
            .map_err(why!(Error::Authority))?;
        let mapping = ml_exp_core::json::own_mapping(&bytes).map_err(why!(Error::Authority))?;
        let value: State =
            serde_json::from_value(Value::Object(mapping)).map_err(why!(Error::Authority))?;
        value
            .bind(&self.cancellation_request(prepared)?)
            .map_err(why!(Error::Authority))?;
        Ok(Some(value))
    }
    pub fn cancel(
        &self,
        action: &str,
        confirmation: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        if !self.enabled {
            return Err(Error::Disabled);
        }
        if confirmation != format!("CANCEL {action}") {
            return Err(Error::Conflict);
        }
        // Delivery owns the prepared Action until it either records a scheduler
        // identity or a durable delivery failure. Do not turn that transient
        // window into SUBMISSION_EVIDENCE_UNAVAILABLE.
        self.wait_for_dispatch_to_settle(action)?;
        let _lock = self.lock()?;
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let request = self.cancellation_request(&prepared)?;
        let state = self
            .cancellation_state(&prepared)?
            .map(Ok)
            .unwrap_or_else(|| State::new(&request, now).map_err(why!(Error::Authority)))?;
        if state.termination_verified {
            return self.get(action, now);
        }
        let name = Self::cancellation_name(&prepared)?;
        self.slots
            .replace_regular(
                OsStr::new(&name),
                &serde_json::to_vec(&state).map_err(why!(Error::Authority))?,
            )
            .map_err(why!(Error::Uncertain))?;
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == request.intent().target)
            .ok_or(Error::Authority)?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let outcome = call(&backend.ssh, &request, cancelled).map_err(why!(Error::Uncertain))?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Uncertain))?;
        let mut delivery_uncertain: Option<String> = None;
        match outcome {
            CallOutcome::Receipt { reply, .. } => {
                let next = state
                    .observed(&request, &reply)
                    .map_err(why!(Error::Uncertain))?;
                self.slots
                    .replace_regular(
                        OsStr::new(&name),
                        &serde_json::to_vec(&next).map_err(why!(Error::Uncertain))?,
                    )
                    .map_err(why!(Error::Uncertain))?;
            }
            CallOutcome::Uncertain { reason, .. } => {
                let reason_text = format!("{reason:?}");
                eprintln!(
                    "slurm-cancel: delivery uncertain for {action} (job {}): {reason_text}",
                    state.job_id
                );
                delivery_uncertain = Some(reason_text);
            }
        }
        // An uncertain response retains REQUESTED; never invent CANCELLED.
        let mut response = self.get(action, now)?;
        if let Some(reason_text) = delivery_uncertain {
            if let Some(obj) = response.as_object_mut() {
                obj.insert("delivery_uncertain".into(), serde_json::json!(true));
                obj.insert("delivery_reason".into(), serde_json::json!(reason_text));
            }
        }
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::Service;

    fn simulated_wait(samples: &[(bool, &str)], polls: usize) -> super::Result<()> {
        for &(phase_present, status) in samples.iter().take(polls) {
            if !Service::dispatch_is_in_flight(status, phase_present) {
                return Ok(());
            }
        }
        let &(phase_present, status) = samples.last().expect("synthetic samples are non-empty");
        if Service::dispatch_is_in_flight(status, phase_present) {
            Err(super::Error::Busy)
        } else {
            Ok(())
        }
    }

    #[test]
    fn delivery_phase_is_cancel_busy_until_submission_identity_is_committed() {
        assert!(Service::dispatch_is_in_flight("PREPARED", true));
        assert!(Service::dispatch_is_in_flight("EXECUTING", true));
        assert!(!Service::dispatch_is_in_flight("VERIFIED", true));
        assert!(!Service::dispatch_is_in_flight("PREPARED", false));
    }

    #[test]
    fn dispatch_wait_times_out_busy_then_allows_cancel_after_phase_disappears() {
        let in_flight = [(true, "PREPARED"), (true, "EXECUTING"), (true, "EXECUTING")];
        assert!(matches!(
            simulated_wait(&in_flight, 2),
            Err(super::Error::Busy)
        ));

        let settled = [(true, "EXECUTING"), (false, "PREPARED")];
        assert!(simulated_wait(&settled, 2).is_ok());
    }
}

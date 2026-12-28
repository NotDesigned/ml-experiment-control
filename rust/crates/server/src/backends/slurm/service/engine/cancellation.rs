//! Persist cancellation intent before the exact-job RPC. Repeated explicit
//! calls reconcile the helper's durable cancel outbox; they never resubmit.
use super::*;
use crate::backends::slurm::{CallOutcome, call};
use ml_exp_core::slurm::cancellation::State;

/// Who asks for a cancellation. It decides whether a smaller job may follow.
pub(super) enum Asked<'a> {
    /// A person. The Run stays cancelled.
    User,
    /// This service, which sends a smaller job next. It keeps this marker until then.
    StepDown(&'a Value),
    /// This service again, because the job of that marker is still queued.
    Again,
}

impl Service {
    /// Delivery holds a queued Action for a while before the scheduler knows it. A person
    /// takes it back at once. One that is just being submitted is awaited briefly, then the
    /// answer is busy, and nothing has been cancelled.
    fn wait_for_dispatch(&self, action: &str, asked: &Asked<'_>) -> Result<()> {
        for _ in 0..20 {
            if self.dispatch_phase(action).is_none() {
                return Ok(());
            }
            if matches!(asked, Asked::User) && self.withdraw(action)? {
                return Err(Error::NotSent);
            }
            let observed = self.actions.observe(action)?;
            if !matches!(
                observed["execution"]["status"].as_str(),
                Some("PREPARED" | "EXECUTING")
            ) {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        Err(Error::Busy)
    }

    /// A verified job cannot be renewed. Its existing Attempt slot stays in place
    /// even when the cancellation record beside it is atomically replaced.
    pub(super) fn lock_job(&self, prepared: &Prepared, cancelled: &AtomicBool) -> Result<FileLock> {
        let b = &prepared.binding;
        let name = Self::slot_name(&b.project, &b.run_id, &b.attempt_id)?;
        let lock = self
            .slots
            .lock(
                OsStr::new(&name),
                LockOptions {
                    wait: ml_exp_io::directory::Wait::Until {
                        deadline: std::time::Instant::now() + self.lock_wait,
                        cancelled: Some(cancelled),
                    },
                    ..Default::default()
                },
            )
            .map_err(why_lock!(Error::Busy, Error::Authority))?;
        let saved = self
            .saved_attempt(&b.project, &b.run_id, &b.attempt_id)?
            .ok_or(Error::Authority)?;
        if saved.binding != *b
            || saved.plan["action_id"] != prepared.plan["action_id"]
            || saved.request != prepared.request
        {
            return Err(Error::Authority);
        }
        Ok(lock)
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
        self.cancel_job(action, Asked::User, now, cancelled)
    }
    pub(super) fn cancel_job(
        &self,
        action: &str,
        asked: Asked<'_>,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        self.wait_for_dispatch(action, &asked)?;
        // Only an unfinished claim needs to wait for the executor. Once verified,
        // unrelated gateway calls must not keep a queued job from being cancelled.
        let _execution = if self.actions.observe(action)?["execution"]["status"] == "VERIFIED" {
            None
        } else {
            Some(self.lock_cancellable(Some(cancelled))?)
        };
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let request = self.cancellation_request(&prepared)?;
        let _job = self.lock_job(&prepared, cancelled)?;
        let saved = self.cancellation_state(&prepared)?;
        match asked {
            Asked::User => self.forget_step_down(&prepared)?,
            // A person was faster, and that cancellation stays final.
            Asked::StepDown(_) if saved.is_some() => return self.get(action, now),
            Asked::StepDown(marker) => self.save_step_down(&prepared, marker)?,
            Asked::Again => {}
        }
        let state = saved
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

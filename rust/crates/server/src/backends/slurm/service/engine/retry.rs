//! Append-only continuation metadata. An explicit retry proves the previous
//! exact job terminal, freezes an explicit checkpoint, then publishes a new
//! Attempt. It never prepares or submits that Attempt implicitly.
use super::creation::{clean_files, publish_json, read_json};
use super::*;
use crate::backends::slurm::call;
use ml_exp_core::{
    first_submission::native::{creation::StateSource, retry},
    managed::evidence::Phase,
};

mod step_down;

impl Service {
    pub fn retry(
        &self,
        action: &str,
        request: retry::Request,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        self.retry_with_resources(action, request, None, now, cancelled)?
            .ok_or(Error::Conflict)
    }

    fn retry_with_resources(
        &self,
        action: &str,
        request: retry::Request,
        fallback: Option<(ml_exp_core::slurm::Resources, &Value)>,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Option<Value>> {
        let _admission = self.authorship()?;
        request.validate_received(action)?;
        let _lock = self.lock()?;
        let parent = self.load(action)?;
        // Serialize the parent's terminal check with cancellation of that exact job.
        let _job = self.lock_job(&parent, cancelled)?;
        // A user can revoke this fallback while the observer waits for either lock.
        // Check before publishing an Attempt or repairing the current Attempt mirror.
        let fallback_resources = if let Some((resources, marker)) = fallback {
            if self.step_down_marker(&parent)?.as_ref() != Some(marker) {
                return Ok(None);
            }
            Some(resources)
        } else {
            None
        };
        let project = &parent.binding.project;
        let run = &parent.binding.run_id;
        // A left-out Attempt is filled in first, so what is hashed and frozen is the
        // same request that names it.
        let mut request = request;
        if !crate::checkpoints::resolve_retry(
            &self.settings.registry_root,
            project,
            &parent.binding.attempt_id,
            &mut request,
        )
        .map_err(why!(Error::CheckpointConflict))?
        {
            return Err(Error::CheckpointMissing);
        }
        request.validate(action)?;
        if request.parent()? != (run.as_str(), parent.binding.attempt_id.as_str()) {
            return Err(Error::Conflict);
        }
        let guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(Error::Authority))?;
        let root = self.creation_root(project)?;
        let reference = self.resolve(project, run)?;
        if reference.root_index != 0 || reference.relative_components != [run.clone()] {
            return Err(Error::Authority);
        }
        let directory = root
            .child(OsStr::new(run), false)
            .map_err(why!(Error::Authority))?;
        let run_document = read_json(&directory, "manifest.json")?;
        if run_document["native_creation"]["format"] != "native-run-creation.v1" {
            return Err(Error::Authority);
        }
        let attempts = directory
            .child(OsStr::new("attempts"), false)
            .map_err(why!(Error::Authority))?;
        let next = retry::next(&parent.binding.attempt_id)?;
        let current = self.facts(project, run)?;
        let exists = attempts
            .entry_exists(OsStr::new(&next))
            .map_err(why!(Error::Authority))?;
        let attempt = if exists {
            let target = attempts
                .child(OsStr::new(&next), false)
                .map_err(why!(Error::Authority))?;
            let attempt = read_json(&target, "attempt.json")?;
            let saved: retry::Receipt = serde_json::from_value(attempt["native_retry"].clone())
                .map_err(why!(Error::Authority))?;
            saved.validate(&run_document, &next)?;
            if saved.parent_action != action
                || saved.parent_binding != parent.binding
                || saved.request != request
                || saved.fallback_resources != fallback_resources
            {
                return Err(Error::Conflict);
            }
            // A repeat may finish only the original pending mirror update.
            // A later current Attempt remains current.
            attempt
        } else {
            if !self.same_attempt(&current, &parent) {
                return Err(Error::Conflict);
            }
            let snapshot = self.actions.observe(action)?;
            let job = snapshot["execution"]["result"]["submission"]["backend_job_id"]
                .as_str()
                .ok_or(Error::Authority)?;
            let observation =
                helper::Request::observe_job(parent.request.intent().clone(), job.into())
                    .map_err(why!(Error::Authority))?;
            let backend = self
                .backends
                .values()
                .find(|b| b.profile.target == observation.intent().target)
                .ok_or(Error::Authority)?;
            let outcome = call(&backend.ssh, &observation, cancelled)
                .map_err(why!(Error::ObservationUnavailable))?;
            let reply = outcome.reply().ok_or(Error::ObservationUnavailable)?;
            if reply.identity != observation.identity().map_err(why!(Error::Authority))? {
                return Err(Error::Authority);
            }
            let helper::ReplyOutcome::JobObserved {
                observation: termination,
            } = reply.outcome
            else {
                return Err(Error::ObservationUnavailable);
            };
            let checkpoint = if let Some(reference) = &request.resume_from {
                self.checkpoints(
                    project,
                    &reference.run_id,
                    &reference.attempt_id,
                    Some(&reference.checkpoint_id),
                )?
            } else {
                Value::Null
            };
            let attempt = retry::plan_with_resources(
                &run_document,
                request.clone(),
                retry::Authority {
                    backend_id: &backend.profile.target.backend_id,
                    parent: parent.binding.clone(),
                    action,
                    job,
                    termination: *termination,
                    checkpoint: &checkpoint,
                    resume_state_from: self.last_state(&parent.binding)?,
                },
                fallback_resources,
                now,
            )?;
            let mut binding = current.binding.clone();
            binding.attempt_id = next.clone();
            binding.attempt_sha256 = helper::sha256_bytes(
                &serde_json::to_vec(&attempt).map_err(why!(Error::Configuration))?,
            );
            native::definition(
                &run_document,
                &attempt,
                &binding,
                &backend.profile,
                &self.runtime(&current.binding.project, &current.backend, &current.runtime)?,
                &Approval {
                    max_gpu_hours: request.max_gpu_hours,
                    reason: request.reason.clone(),
                },
            )?;
            guard
                .require_observed_live(project, run)
                .map_err(why!(Error::Authority))?;
            let mut random = [0u8; 16];
            getrandom::fill(&mut random).map_err(why!(Error::Configuration))?;
            let stage = self
                .slots
                .create_new_child(OsStr::new(&format!(
                    "retry-{:032x}",
                    u128::from_be_bytes(random)
                )))
                .map_err(why!(Error::Uncertain))?;
            let result: Result<()> = (|| {
                publish_json(&stage, "attempt.json", &attempt)?;
                publish_json(
                    &stage,
                    "status.json",
                    &retry_status(project, run, &next, now),
                )?;
                self.reserve_local_inputs(&attempt)?;
                stage
                    .publish_directory(&attempts, OsStr::new(&next))
                    .map_err(why!(Error::Uncertain))?;
                Ok(())
            })();
            // A renamed stage is already the published Attempt: never clean it.
            if stage.still_at_staged_name().unwrap_or(false) {
                clean_files(&stage, &["attempt.json", "status.json"])?;
                self.slots
                    .remove_staged_empty_child(&stage)
                    .map_err(why!(Error::Uncertain))?;
            }
            result?;
            attempt
        };
        guard
            .require_observed_live(project, run)
            .map_err(why!(Error::Uncertain))?;
        if self.same_attempt(&current, &parent) {
            let status = retry_status(
                project,
                run,
                &next,
                attempt["attempt_created_at"]
                    .as_str()
                    .ok_or(Error::Authority)?,
            );
            directory
                .replace_regular(
                    OsStr::new("status.json"),
                    &serde_json::to_vec(&status).map_err(why!(Error::Configuration))?,
                )
                .map_err(why!(Error::Uncertain))?;
        }
        let binding = self.facts_for(project, run, Some(&next))?.binding;
        retry::validate_attempt(&run_document, &attempt, &binding)?;
        Ok(Some(
            json!({"project":project,"run_id":run,"attempt_id":next,"parent_submission_id":action,
            "retry_state":"CREATED","reused":exists,"request_sha256":request.identity(action)?,
            "run_sha256":binding.run_sha256,"attempt_sha256":binding.attempt_sha256,
            "resume_from":request.resume_from,"restart_from":request.restart_from,"reserved_gpu_seconds":attempt["native_retry"]["reserved_gpu_seconds"],
            "max_gpu_hours":request.max_gpu_hours,"scheduler_mutation_performed":false,"next_action":"PREPARE_NEW_ACTION"}),
        ))
    }

    /// The newest Attempt of this Run, up to `last`, that ran and still has its `state/`.
    /// One that only waited in the queue left an empty directory.
    fn last_state(&self, last: &Binding) -> Result<Option<StateSource>> {
        let (project, run) = (&last.project, &last.run_id);
        for number in (1..=retry::number(&last.attempt_id)?).rev() {
            let attempt_id = format!("attempt-{number:03}");
            let Some(prepared) = self.saved_attempt(project, run, &attempt_id)? else {
                continue;
            };
            let ran = self.observation(&prepared)?.is_some_and(|saved| {
                let worker = &saved.evidence.worker;
                worker.phase != Phase::Prepared && worker.state_bytes != Some(0)
            }) || self.checkpoints(project, run, &attempt_id, None)?["checkpoints"]
                .as_array()
                .is_some_and(|rows| !rows.is_empty());
            let kept = self
                .retention_view(&prepared, 0, 0)?
                .is_none_or(|view| view["status"] != "PURGED" && view["purging"] != true);
            if ran && kept {
                return Ok(Some(StateSource {
                    project: None,
                    run_id: run.clone(),
                    attempt_id,
                }));
            }
        }
        Ok(None)
    }
}
fn retry_status(project: &str, run: &str, attempt: &str, now: &str) -> Value {
    json!({"project":project,"run_id":run,"attempt_id":attempt,"state":"NOT_SUBMITTED","updated_at":now})
}

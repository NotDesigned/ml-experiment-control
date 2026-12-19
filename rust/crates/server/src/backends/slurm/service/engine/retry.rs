//! Append-only continuation metadata. An explicit retry proves the previous
//! exact job terminal, freezes an explicit checkpoint, then publishes a new
//! Attempt. It never prepares or submits that Attempt implicitly.
use super::creation::{clean_files, publish_json, read_json};
use super::*;
use crate::backends::slurm::{CallOutcome, call};
use ml_exp_core::first_submission::native::retry;

impl Service {
    pub fn retry(
        &self,
        action: &str,
        request: retry::Request,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        self.retry_with_resources(action, request, None, now, cancelled)
    }

    pub(super) fn retry_with_resources(
        &self,
        action: &str,
        request: retry::Request,
        fallback_resources: Option<ml_exp_core::slurm::Resources>,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        let _admission = crate::administration::authorship_guard(&self.settings.registry_root)
            .map_err(why!(Error::Authority))?;
        request.validate_received(action)?;
        let _lock = self.lock()?;
        let parent = self.load(action)?;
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
        let root = self
            .creation_roots
            .get(project)
            .ok_or(Error::RunCreationDisabled)?;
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
            if current.binding != parent.binding {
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
            let CallOutcome::Receipt { reply, .. } = outcome else {
                return Err(Error::ObservationUnavailable);
            };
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
                },
                fallback_resources,
                now,
            )?;
            let mut binding = parent.binding.clone();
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
        if current.binding == parent.binding {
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
        Ok(
            json!({"project":project,"run_id":run,"attempt_id":next,"parent_submission_id":action,
            "retry_state":"CREATED","reused":exists,"request_sha256":request.identity(action)?,
            "run_sha256":binding.run_sha256,"attempt_sha256":binding.attempt_sha256,
            "resume_from":request.resume_from,"restart_from":request.restart_from,"reserved_gpu_seconds":attempt["native_retry"]["reserved_gpu_seconds"],
            "max_gpu_hours":request.max_gpu_hours,"scheduler_mutation_performed":false,"next_action":"PREPARE_NEW_ACTION"}),
        )
    }

    /// Monitor a QUEUED Slurm Attempt on a Run configured with `min_gpus`: if queued past
    /// `fallback_timeout_seconds` (default 120s, or 20s when cached partition allocation
    /// shows single-node GPU fragmentation), cancel the queued job and dispatch the next
    /// Attempt at half GPUs (`>= min_gpus`).
    pub(super) fn maybe_fallback_queued_gpus(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<bool> {
        if !self.enabled || !self.can_create_runs() {
            return Ok(false);
        }
        let prepared = self.load(action)?;
        let b = &prepared.binding;
        let root = if let Some(dir) = self.creation_roots.get(&b.project) {
            dir.clone()
        } else if let Some(found) = self
            .settings
            .find_project(&b.project)
            .filter(|p| p.discovery_enabled() && p.run_roots.len() == 1)
        {
            Directory::open(&found.run_roots[0], false).map_err(why!(Error::Authority))?
        } else {
            return Ok(false);
        };
        if !root
            .entry_exists(OsStr::new(&b.run_id))
            .map_err(why!(Error::Authority))?
        {
            return Ok(false);
        }
        let run_dir = root
            .child(OsStr::new(&b.run_id), false)
            .map_err(why!(Error::Authority))?;
        let manifest = read_json(&run_dir, "manifest.json")?;
        let Some(min_gpus) = manifest["native_creation"]["min_gpus"]
            .as_u64()
            .map(|g| g as u32)
        else {
            return Ok(false);
        };
        let Some(cur_gpus) = prepared
            .plan
            .pointer("/preflight_summary/resources/gpus")
            .and_then(Value::as_u64)
            .map(|g| g as u32)
        else {
            return Ok(false);
        };
        let slot_stem = native::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let marker_name = format!("{slot_stem}.gpu-fallback.json");
        let has_marker = self
            .slots
            .entry_exists(OsStr::new(&marker_name))
            .map_err(why!(Error::Authority))?;

        let cancel_state = self.cancellation_state(&prepared).ok().flatten();
        let sched_saved = self.scheduler_observation(&prepared).ok().flatten();
        let action_doc = self.actions.observe(action)?;
        let status_obj = if let Some(ref c) = cancel_state {
            if c.termination_verified {
                c.observation.as_ref().map(|o| &o.status)
            } else {
                sched_saved.as_ref().map(|s| &s.observation.status)
            }
        } else {
            sched_saved.as_ref().map(|s| &s.observation.status)
        };
        let committed_status: Option<ml_exp_core::slurm::JobStatus> = if status_obj.is_none() {
            serde_json::from_value(
                action_doc["execution"]["result"]["observation"]["status"].clone(),
            )
            .ok()
        } else {
            None
        };
        let Some(job_status) = status_obj.or(committed_status.as_ref()) else {
            return Ok(false);
        };

        // Phase 1: Still QUEUED and eligible to step down.
        if job_status.state == ml_exp_core::state::RunState::Queued
            && cur_gpus > min_gpus
            && !has_marker
        {
            let now_dt =
                time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                    .map_err(why!(Error::Configuration))?;
            let started_dt = action_doc["execution"]["started_at"]
                .as_str()
                .and_then(|s| {
                    time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                        .ok()
                });
            let elapsed_secs = started_dt
                .map(|st| (now_dt.unix_timestamp() - st.unix_timestamp()).max(0) as u64)
                .unwrap_or(0);
            let base_timeout = manifest["native_creation"]["fallback_timeout_seconds"]
                .as_u64()
                .unwrap_or(120);
            let executor_id = prepared
                .plan
                .pointer("/preflight_summary/backend")
                .and_then(Value::as_str)
                .unwrap_or("");
            let known_fragmented = job_status
                .reason
                .as_deref()
                .unwrap_or("")
                .to_ascii_lowercase()
                .contains("resources")
                && self
                    .capacity(executor_id, false, now)
                    .ok()
                    .and_then(|cap| {
                        let qs = &cap["data"]["queue_summary"];
                        let usable = qs["usable_gpus_free"].as_u64()?;
                        let max_node = qs["max_single_node_free_gpus"].as_u64()?;
                        Some(usable >= u64::from(min_gpus) && max_node < u64::from(cur_gpus))
                    })
                    .unwrap_or(false);
            let threshold = if known_fragmented {
                base_timeout.min(20)
            } else {
                base_timeout
            };
            if elapsed_secs >= threshold {
                let next_gpus = (cur_gpus / 2).max(min_gpus);
                let marker = json!({
                    "project": b.project,
                    "run_id": b.run_id,
                    "attempt_id": b.attempt_id,
                    "from_gpus": cur_gpus,
                    "next_gpus": next_gpus,
                    "triggered_at": now,
                });
                self.slots
                    .replace_regular(
                        OsStr::new(&marker_name),
                        &serde_json::to_vec(&marker).map_err(why!(Error::Configuration))?,
                    )
                    .map_err(why!(Error::Uncertain))?;
                let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
            }
            return Ok(false);
        }

        // If cancellation was requested by Phase 1, finish verifying termination first.
        if has_marker
            && !cancel_state
                .as_ref()
                .is_some_and(|c| c.termination_verified)
        {
            let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
            let refreshed_cancel = self.cancellation_state(&prepared).ok().flatten();
            if !refreshed_cancel.is_some_and(|c| c.termination_verified) {
                return Ok(false);
            }
        }

        let is_cancelled = cancel_state
            .as_ref()
            .is_some_and(|c| c.termination_verified)
            || job_status.state == ml_exp_core::state::RunState::Cancelled;

        // Phase 2: Cancelled by Phase 1 -> author & dispatch scaled-down Attempt.
        if is_cancelled && has_marker {
            let marker: Value = serde_json::from_slice(
                &self
                    .slots
                    .read_whole(OsStr::new(&marker_name))
                    .map_err(why!(Error::Authority))?,
            )
            .map_err(why!(Error::Authority))?;
            let next_gpus = marker["next_gpus"]
                .as_u64()
                .map(|g| g as u32)
                .unwrap_or(min_gpus)
                .max(1);
            let cur_cpus = prepared
                .plan
                .pointer("/preflight_summary/resources/cpus")
                .and_then(Value::as_u64)
                .unwrap_or(1) as u32;
            let cur_mem = prepared
                .plan
                .pointer("/preflight_summary/resources/memory_gb")
                .and_then(Value::as_u64)
                .unwrap_or(1) as u32;
            let next_cpus = ((u64::from(cur_cpus) * u64::from(next_gpus))
                / u64::from(cur_gpus.max(1)))
            .max(1) as u32;
            let next_mem = ((u64::from(cur_mem) * u64::from(next_gpus))
                / u64::from(cur_gpus.max(1)))
            .max(1) as u32;
            let scaled = ml_exp_core::slurm::Resources {
                gpus: next_gpus,
                cpus: next_cpus,
                memory_gb: Some(next_mem),
                nodes: 1,
            };
            let next = retry::next(&b.attempt_id)?;
            if self.facts(&b.project, &b.run_id)?.binding.attempt_id == b.attempt_id {
                let req = retry::Request {
                    confirmation: String::new(),
                    resume_from: None,
                    restart_from: Some(retry::StartFrom {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                    }),
                    max_gpu_hours: prepared.approval.max_gpu_hours,
                    reason: format!("automatic queue fallback {cur_gpus} -> {next_gpus} GPUs"),
                };
                self.retry_with_resources(action, req, Some(scaled), now, cancelled)?;
            }
            if self.facts(&b.project, &b.run_id)?.binding.attempt_id != next {
                return Ok(false);
            }
            let parsed_now =
                time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                    .map_err(why!(Error::Configuration))?;
            let expires = (parsed_now + std::time::Duration::from_secs(1800))
                .format(&time::format_description::well_known::Rfc3339)
                .map_err(why!(Error::Configuration))?;
            let (_, prep_tx) =
                projects::transition_context().map_err(why!(Error::Configuration))?;
            let prep_view = self.prepare(
                &b.project,
                &b.run_id,
                prepared.approval.clone(),
                Context {
                    now,
                    expires: &expires,
                    transition_id: &prep_tx,
                },
            )?;
            let next_action = prep_view["submission_id"]
                .as_str()
                .ok_or(Error::Authority)?
                .to_owned();
            if prep_view["status"] == "PREPARED" {
                let (_, exec_tx) =
                    projects::transition_context().map_err(why!(Error::Configuration))?;
                self.execute(
                    &next_action,
                    &format!("EXECUTE {next_action}"),
                    "auto-fallback on queued GPUs",
                    Context {
                        now,
                        expires: &expires,
                        transition_id: &exec_tx,
                    },
                    cancelled,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}
fn retry_status(project: &str, run: &str, attempt: &str, now: &str) -> Value {
    json!({"project":project,"run_id":run,"attempt_id":attempt,"state":"NOT_SUBMITTED","updated_at":now})
}

//! Append an explicit continuation after a fresh exact provider observation.
//! Original Run, Action and Attempt bytes remain immutable.
use super::*;
use ml_exp_core::{cloud::retry, first_submission::native::retry as common};
use std::collections::BTreeSet;

mod allocation;
mod larger;
mod preemption;
mod smaller;
mod steps;
pub(super) use allocation::{has_contiguous_capacity_for_upscale, should_use_allow_idle_upfront};
#[cfg(test)]
pub(super) use allocation::{has_idle_capacity_for_fallback, is_self_gpu_quota_blocked_queue};

impl Service {
    pub fn retry(
        &self,
        action: &str,
        request: common::Request,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        self.retry_with_overrides(action, request, None, None, now, cancelled)
    }

    fn retry_with_overrides(
        &self,
        action: &str,
        request: common::Request,
        fallback_resources: Option<ml_exp_core::slurm::Resources>,
        fallback_allocation: Option<ml_exp_core::cloud::pai::Allocation>,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        let _admission = crate::administration::authorship_guard(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?;
        request
            .validate_received(action)
            .map_err(why!(cloud::Error::configuration()))?;
        if !self.creation {
            return Err(cloud::Error {
                code: "CLOUD_RUN_CREATION_DISABLED".into(),
                http_status: Some(403),
                uncertain: false,
            });
        }
        let _lock = self.lock("retry.retry")?;
        let parent = self.load(action)?;
        let binding = &parent.execution.binding;
        // A left-out Attempt is filled in first, so what is hashed and frozen is the
        // same request that names it.
        let mut request = request;
        if !crate::checkpoints::resolve_retry(
            &self.settings.registry_root,
            &binding.project,
            &binding.attempt_id,
            &mut request,
        )
        .map_err(why!(cloud::Error::evidence()))?
        {
            return Err(missing());
        }
        request
            .validate(action)
            .map_err(why!(cloud::Error::configuration()))?;
        if request
            .parent()
            .map_err(why!(cloud::Error::configuration()))?
            != (binding.run_id.as_str(), binding.attempt_id.as_str())
        {
            // Most often a checkpoint of an earlier Attempt: a retry continues the
            // retried Attempt, from one of its own checkpoints.
            return Err(cloud::Error {
                code: "RETRY_SOURCE_NOT_THIS_ATTEMPT".into(),
                http_status: Some(409),
                uncertain: false,
            });
        }
        let project = &binding.project;
        let run = &binding.run_id;
        let guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(cloud::Error::evidence()))?;
        let directory = self
            .authority(project, run)?
            .child(OsStr::new(run), false)
            .map_err(io)?;
        let manifest = read(&directory, "manifest.json")?;
        let attempts = directory.child(OsStr::new("attempts"), false).map_err(io)?;
        let next = common::next(&binding.attempt_id).map_err(why!(cloud::Error::evidence()))?;
        let exists = attempts.entry_exists(OsStr::new(&next)).map_err(io)?;
        let attempt = if exists {
            let saved = read(
                &attempts.child(OsStr::new(&next), false).map_err(io)?,
                "attempt.json",
            )?;
            let receipt: retry::Receipt =
                serde_json::from_value(saved["native_cloud_retry"].clone())
                    .map_err(why!(cloud::Error::evidence()))?;
            if receipt.parent_action != action
                || receipt.parent_binding != *binding
                || receipt.request != request
            {
                return Err(cloud::Error::evidence());
            }
            receipt
                .validate(&manifest, &next)
                .map_err(why!(cloud::Error::evidence()))?;
            saved
        } else {
            if self.current_attempt(project, run)? != binding.attempt_id {
                return Err(cloud::Error::evidence());
            }
            // Prepare refuses an Attempt whose Run no longer matches the project, so
            // publishing one here would leave the Run pointing at it unspendable.
            self.check(&parent)?;
            let adapter = self.execution_adapter(&parent.execution)?;
            let state = self.outbox.reconcile(
                &adapter,
                &parent.execution.job,
                parent.execution.allocation,
                &|| self.still_live(&guard, project, run),
                cancelled,
            )?;
            if read_may_pass(&state["diagnostic"]) {
                return Err(unread());
            }
            let termination =
                super::sync_jobs::proven_terminal(&state)?.ok_or_else(cloud::Error::evidence)?;
            let from = self.attempt_document(binding)?;
            // An automatic step replaces a job that never ran, so what that job was to
            // restore still holds. A user who restarts from the beginning means that.
            let replaces = fallback_resources.is_some() || fallback_allocation.is_some();
            let parent_resume_from: Option<ml_exp_core::checkpoints::Reference> =
                if replaces && from["resume_from"] != manifest["resume_from"] {
                    serde_json::from_value(from["resume_from"].clone())
                        .map_err(why!(cloud::Error::evidence()))?
                } else {
                    None
                };
            let checkpoint = match &request.resume_from {
                Some(reference) => {
                    self.restore_reference(project, &parent.execution.backend_id, reference)?
                }
                None if parent_resume_from.is_some() => from["native_checkpoint"].clone(),
                None => Value::Null,
            };
            // A Run that went down to fewer GPUs stays there. At its full size it could wait
            // and step down again, once for each retry it has left.
            let mut fallback_resources = fallback_resources;
            if fallback_resources.is_none() {
                fallback_resources = serde_json::from_value(
                    from["native_cloud_retry"]["fallback_resources"].clone(),
                )
                .map_err(why!(cloud::Error::evidence()))?;
            }
            let next_gpus = fallback_resources
                .as_ref()
                .map_or(parent.execution.job.gpus, |r| r.gpus);
            let provenance_state =
                self.resolve_provenance_state_source(project, run, &binding.attempt_id);
            let receipt = retry::Receipt {
                contract: retry::CONTRACT.into(),
                parent_action: action.into(),
                parent_binding: binding.clone(),
                parent_job_sha256: cloud::adapter::job_digest(&parent.execution.job)?,
                termination,
                request: request.clone(),
                request_sha256: request
                    .identity(action)
                    .map_err(why!(cloud::Error::evidence()))?,
                reserved_gpu_seconds: u64::from(next_gpus)
                    .checked_mul(parent.execution.job.max_time_seconds)
                    .ok_or_else(cloud::Error::evidence)?,
                created_at: now.into(),
                fallback_resources,
                fallback_allocation,
                resume_state_from: provenance_state,
                parent_resume_from,
            };
            let attempt = retry::plan(&manifest, receipt, &checkpoint)
                .map_err(why!(cloud::Error::evidence()))?;
            let (_, random) =
                projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
            let stage = self
                .slots
                .create_new_child(OsStr::new(&format!("retry-{random}")))
                .map_err(io)?;
            write(&stage, "attempt.json", &attempt)?;
            write(
                &stage,
                "status.json",
                &json!({"project":project,"run_id":run,"attempt_id":next,"state":"NOT_SUBMITTED","updated_at":now}),
            )?;
            guard
                .require_observed_live(project, run)
                .map_err(why!(cloud::Error::evidence()))?;
            stage
                .publish_directory(&attempts, OsStr::new(&next))
                .map_err(why!(cloud::Error {
                    code: "CLOUD_RETRY_UNCERTAIN".into(),
                    http_status: None,
                    uncertain: true,
                }))?;
            attempt
        };
        let mut next_binding = binding.clone();
        next_binding.attempt_id = next.clone();
        next_binding.attempt_sha256 = helper::sha256_bytes(&encode(&attempt)?);
        retry::validate_attempt(&manifest, &attempt, &next_binding)
            .map_err(why!(cloud::Error::evidence()))?;
        if self.current_attempt(project, run)? == binding.attempt_id {
            directory.replace_regular(OsStr::new("status.json"),&encode(&json!({"project":project,"run_id":run,"attempt_id":next,"state":"NOT_SUBMITTED","updated_at":attempt["attempt_created_at"]}))?).map_err(why!(cloud::Error{code:"CLOUD_RETRY_UNCERTAIN".into(),http_status:None,uncertain:true}))?;
        }
        Ok(
            json!({"project":project,"run_id":run,"attempt_id":next,"parent_submission_id":action,"retry_state":"CREATED","reused":exists,
            "request_sha256":request.identity(action).map_err(why!(cloud::Error::evidence()))?,"run_sha256":binding.run_sha256,"attempt_sha256":next_binding.attempt_sha256,
            "resume_from":request.resume_from,"restart_from":request.restart_from,"reserved_gpu_seconds":attempt["native_cloud_retry"]["reserved_gpu_seconds"],"max_gpu_hours":request.max_gpu_hours,
            "scheduler_mutation_performed":false,"next_action":"PREPARE_NEW_ACTION"}),
        )
    }

    /// Walk backward along a Run's Attempts (`start_attempt`..`attempt-001`) and then
    /// along its `resume_state_from` ancestor chain (up to 16 hops) to find the most
    /// recent non-purged Attempt that actually ran and produced state. Prevents empty
    /// unstarted Attempts or queued rescale placeholders from wiping `$RESUME_STATE_DIR`.
    pub(super) fn resolve_provenance_state_source(
        &self,
        target_project: &str,
        start_run: &str,
        start_attempt: &str,
    ) -> Option<ml_exp_core::first_submission::native::creation::StateSource> {
        let mut visited = BTreeSet::new();
        let mut cur_proj = target_project.to_owned();
        let mut cur_run = start_run.to_owned();
        let mut cur_att_num = common::number(start_attempt).ok()?;
        for _ in 0..16 {
            if !visited.insert((cur_proj.clone(), cur_run.clone())) {
                break;
            }
            for num in (1..=cur_att_num).rev() {
                let att_id = format!("attempt-{num:03}");
                if self.attempt_has_usable_state(&cur_proj, &cur_run, &att_id) {
                    return Some(
                        ml_exp_core::first_submission::native::creation::StateSource {
                            project: (cur_proj != target_project).then_some(cur_proj),
                            run_id: cur_run,
                            attempt_id: att_id,
                        },
                    );
                }
            }
            let next_src = self
                .authority(&cur_proj, &cur_run)
                .ok()
                .filter(|root| root.entry_exists(OsStr::new(&cur_run)).unwrap_or(false))
                .and_then(|root| root.child(OsStr::new(&cur_run), false).ok())
                .and_then(|dir| read(&dir, "manifest.json").ok())
                .and_then(|m| m["native_cloud"].get("resume_state_from").cloned())
                .and_then(|v| {
                    serde_json::from_value::<
                        ml_exp_core::first_submission::native::creation::StateSource,
                    >(v)
                    .ok()
                });
            let Some(src) = next_src else {
                break;
            };
            cur_proj = src.project.unwrap_or(cur_proj);
            cur_run = src.run_id;
            cur_att_num = common::number(&src.attempt_id).ok()?;
        }
        None
    }

    fn attempt_has_usable_state(&self, project: &str, run: &str, attempt: &str) -> bool {
        let Ok(Some(prepared)) = self.saved_attempt(project, run, attempt) else {
            return false;
        };
        if self
            .purge_saved(&prepared)
            .ok()
            .flatten()
            .is_some_and(|p| p.completed_at.is_some() || p.receipt.is_some())
        {
            return false;
        }
        let has_ckpt = self
            .checkpoints(project, run, attempt, None)
            .ok()
            .and_then(|v| v["checkpoints"].as_array().map(|a| !a.is_empty()))
            .unwrap_or(false);
        if has_ckpt {
            return true;
        }
        self.exchange_saved(&prepared)
            .ok()
            .flatten()
            .is_some_and(|ex| {
                ex.evidence.worker.phase != ml_exp_core::managed::evidence::Phase::Prepared
                    && ex.evidence.worker.state_bytes.unwrap_or(1) > 0
            })
    }

    /// Decide whether a terminal Attempt qualifies for automatic same-Run continuation:
    /// - `SUCCEEDED` (exit 0) or a job that somebody stopped NEVER continues.
    /// - `PREEMPTED` (worker unfinished) continues up to `retry_on_preempt`.
    /// - Clean pre-expiry drain (`exit 99` / `SIGUSR1`), walltime `TIMEOUT` / `timed_out`,
    ///   or `WATCHDOG:STALLED` continues up to `max_continuations` (and `STALLED` also
    ///   honors `retry_on_preempt`).
    /// - Ordinary failures (exit 1 / OOM / NaN / code bug) stop immediately.
    fn auto_continue_trigger(
        &self,
        prepared: &Prepared,
        outbox_state: &Value,
        manifest: &Value,
    ) -> Option<(&'static str, u32)> {
        if done_or_stopped(outbox_state) {
            return None;
        }
        let obs_state = outbox_state["observation"]["state"].as_str().unwrap_or("");
        let max_preempt = manifest["native_cloud"]["retry_on_preempt"]
            .as_u64()
            .unwrap_or(0) as u32;
        let max_cont = manifest["native_cloud"]["max_continuations"]
            .as_u64()
            .unwrap_or(0) as u32;
        if max_preempt == 0 && max_cont == 0 {
            return None;
        }
        let exchange = self.exchange_saved(prepared).ok().flatten();
        let worker = exchange.as_ref().map(|e| &e.evidence.worker);
        let receipt = worker.and_then(|w| w.receipt.as_ref());

        if receipt.is_some_and(|r| r.process.exit_code == Some(0)) {
            return None;
        }
        if obs_state == "PREEMPTED"
            && max_preempt > 0
            && !worker.is_some_and(|w| w.phase == ml_exp_core::managed::evidence::Phase::Finished)
        {
            return Some(("preemption", max_preempt));
        }
        if let Some(r) = receipt {
            if r.process
                .error
                .as_ref()
                .is_some_and(|e| e.code == "STALLED")
            {
                let cap = max_cont.max(max_preempt);
                if cap > 0 {
                    return Some(("stall-watchdog", cap));
                }
            }
            if max_cont > 0 {
                if matches!(r.process.exit_code, Some(99 | 138)) {
                    return Some(("pre-expiry-drain", max_cont));
                }
                if r.process.termination_signal == Some(10) {
                    return Some(("sigusr1-drain", max_cont));
                }
                if r.process.timed_out {
                    return Some(("walltime", max_cont));
                }
            }
        }
        // A program that failed by itself is a failure, however long its job then stayed.
        if max_cont > 0
            && timed_out(outbox_state)
            && receipt
                .is_none_or(|r| r.training != ml_exp_core::managed::evidence::Training::Failed)
        {
            return Some(("walltime", max_cont));
        }
        None
    }
}

/// Whether the provider ended the job at its time limit.
fn timed_out(state: &Value) -> bool {
    matches!(
        state["observation"]["provider_state"].as_str(),
        Some("Timeout" | "TIMEOUT" | ml_exp_core::cloud::pai::TIME_LIMIT)
    )
}

/// Whether the job did its work, or somebody stopped it. A job that PAI ended at its time
/// limit reads as cancelled too, but nobody asked for that.
fn done_or_stopped(state: &Value) -> bool {
    let seen = &state["observation"]["state"];
    state["cancellation_started"] == true
        || seen == "SUCCEEDED"
        || (seen == "CANCELLED" && !timed_out(state))
}

/// The provider did not say what became of the original job.
fn unread() -> cloud::Error {
    cloud::Error {
        code: "CLOUD_JOB_UNREAD".into(),
        http_status: Some(503),
        uncertain: false,
    }
}

/// Whether the last read of a job failed for a reason that says nothing about the job, so
/// that asking again can succeed.
fn read_may_pass(diagnostic: &Value) -> bool {
    match diagnostic["http_status"].as_u64() {
        Some(status) => u16::try_from(status).is_ok_and(ml_exp_core::retry::may_pass),
        None => diagnostic["code"] == "CLOUD_RESPONSE_UNAVAILABLE",
    }
}

#[cfg(test)]
mod alloc_fallback_tests;

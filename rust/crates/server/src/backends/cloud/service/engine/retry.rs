//! Append an explicit continuation after a fresh exact provider observation.
//! Original Run, Action and Attempt bytes remain immutable.
use super::*;
use ml_exp_core::{cloud::retry, first_submission::native::retry as common};
use std::collections::BTreeSet;
impl Service {
    pub fn retry(
        &self,
        action: &str,
        request: common::Request,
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
            let termination =
                super::sync_jobs::proven_terminal(&state)?.ok_or_else(cloud::Error::evidence)?;
            let checkpoint = match &request.resume_from {
                Some(reference) => {
                    self.restore_reference(project, &parent.execution.backend_id, reference)?
                }
                None => Value::Null,
            };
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
                reserved_gpu_seconds: u64::from(parent.execution.job.gpus)
                    .checked_mul(parent.execution.job.max_time_seconds)
                    .ok_or_else(cloud::Error::evidence)?,
                created_at: now.into(),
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

    /// Actions of PREEMPTED Attempts whose Run opted into `retry_on_preempt > 0` and
    /// whose next Attempt has not been verified-dispatched yet.
    pub fn pending_preempt_retries(&self) -> cloud::Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        if !self.enabled || !self.creation {
            return Ok(out);
        }
        for name in self.slots.entry_names().map_err(io)? {
            let Some(name) = name.to_str() else {
                continue;
            };
            if !super::super::observer::preparation_slot(name) {
                continue;
            }
            let Ok(prepared) = read(&self.slots, name).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            let b = &prepared.execution.binding;
            let Ok(attempt_num) = common::number(&b.attempt_id) else {
                continue;
            };
            let Ok(root) = self.authority(&b.project, &b.run_id) else {
                continue;
            };
            if !root.entry_exists(OsStr::new(&b.run_id)).unwrap_or(false) {
                continue;
            }
            let Ok(run_dir) = root.child(OsStr::new(&b.run_id), false) else {
                continue;
            };
            let Ok(manifest) = read(&run_dir, "manifest.json") else {
                continue;
            };
            let max_retries = manifest["native_cloud"]["retry_on_preempt"]
                .as_u64()
                .unwrap_or(0) as u32;
            if max_retries == 0 || attempt_num > max_retries {
                continue;
            }
            let Ok(Some(state)) = self.outbox.optional_status(&prepared.execution.job) else {
                continue;
            };
            if state["observation"]["state"] != "PREEMPTED" || state["cancellation_started"] == true
            {
                continue;
            }
            let Ok(next) = common::next(&b.attempt_id) else {
                continue;
            };
            let already_dispatched = self
                .saved_attempt(&b.project, &b.run_id, &next)
                .ok()
                .flatten()
                .and_then(|next_prep| {
                    let act = next_prep.plan["action_id"].as_str()?;
                    let obs = self.actions.observe(act).ok()?;
                    Some(obs["execution"]["status"] == "VERIFIED")
                })
                .unwrap_or(false);
            if !already_dispatched {
                if let Some(action) = prepared.plan["action_id"].as_str() {
                    out.insert(action.to_owned());
                }
            }
        }
        Ok(out)
    }

    /// Automatically create, prepare and dispatch the next Attempt when an Attempt of a Run
    /// with `retry_on_preempt > 0` is proven `PREEMPTED` by the scheduler.
    pub fn maybe_auto_retry_preempted(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<bool> {
        if !self.enabled || !self.creation {
            return Ok(false);
        }
        let prepared = self.load(action)?;
        let b = &prepared.execution.binding;
        let attempt_num = common::number(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(false);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let manifest = read(&run_dir, "manifest.json")?;
        let max_retries = manifest["native_cloud"]["retry_on_preempt"]
            .as_u64()
            .unwrap_or(0) as u32;
        if max_retries == 0 || attempt_num > max_retries {
            return Ok(false);
        }
        self.require_live(&b.project, &b.run_id)?;
        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        if state["observation"]["state"] != "PREEMPTED" || state["cancellation_started"] == true {
            return Ok(false);
        }
        if let Some(exchange) = self.exchange_saved(&prepared)? {
            if exchange.evidence.worker.phase == ml_exp_core::managed::evidence::Phase::Finished {
                return Ok(false);
            }
        }
        let next = common::next(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
        if self.current_attempt(&b.project, &b.run_id)? == b.attempt_id {
            let ckpts = self
                .checkpoints(&b.project, &b.run_id, &b.attempt_id, None)
                .ok();
            let latest_ckpt = ckpts
                .as_ref()
                .and_then(|v| v["checkpoints"].as_array())
                .and_then(|arr| arr.last())
                .and_then(|c| c["checkpoint_id"].as_str())
                .map(str::to_owned);
            let req = common::Request {
                confirmation: String::new(),
                resume_from: latest_ckpt
                    .as_ref()
                    .map(|cid| ml_exp_core::checkpoints::Reference {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                        checkpoint_id: cid.clone(),
                    }),
                restart_from: if latest_ckpt.is_none() {
                    Some(common::StartFrom {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                    })
                } else {
                    None
                },
                max_gpu_hours: prepared.approval.max_gpu_hours,
                reason: format!("automatic preemption retry {attempt_num}/{max_retries}"),
            };
            self.retry(action, req, now, cancelled)?;
        }
        if self.current_attempt(&b.project, &b.run_id)? != next {
            return Ok(false);
        }
        let parsed_now =
            time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                .map_err(why!(cloud::Error::configuration()))?;
        let expires = (parsed_now + std::time::Duration::from_secs(1800))
            .format(&time::format_description::well_known::Rfc3339)
            .map_err(why!(cloud::Error::configuration()))?;
        let (_, transition) =
            projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
        let prep_view = self.prepare(
            &b.project,
            &b.run_id,
            prepared.approval.clone(),
            now,
            &expires,
            &transition,
        )?;
        let next_action = prep_view["submission_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?
            .to_owned();
        if prep_view["status"] == "PREPARED" {
            let (_, exec_tx) =
                projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
            self.execute(
                &next_action,
                &format!("EXECUTE {next_action}"),
                "auto-retry on preemption",
                now,
                &exec_tx,
                cancelled,
            )?;
            return Ok(true);
        }
        Ok(false)
    }
}

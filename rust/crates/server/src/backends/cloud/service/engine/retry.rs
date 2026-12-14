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
            let termination =
                super::sync_jobs::proven_terminal(&state)?.ok_or_else(cloud::Error::evidence)?;
            let checkpoint = match &request.resume_from {
                Some(reference) => {
                    self.restore_reference(project, &parent.execution.backend_id, reference)?
                }
                None => Value::Null,
            };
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
    /// - `SUCCEEDED` (exit 0), `CANCELLED`, or manual `cancellation_started` NEVER continue.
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
        if outbox_state["cancellation_started"] == true {
            return None;
        }
        let obs_state = outbox_state["observation"]["state"].as_str().unwrap_or("");
        if matches!(obs_state, "SUCCEEDED" | "CANCELLED") {
            return None;
        }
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
        let provider_state = outbox_state["observation"]["provider_state"]
            .as_str()
            .unwrap_or("");
        if max_cont > 0
            && (obs_state == "TIMEOUT"
                || matches!(provider_state, "Timeout" | "TimedOut" | "TIMEOUT"))
        {
            return Some(("walltime", max_cont));
        }
        None
    }

    /// Actions of terminal Attempts whose Run qualifies for automatic same-Run retry
    /// or continuation (preemption, walltime, pre-expiry exit 99/SIGUSR1, or stall watchdog)
    /// and whose next Attempt has not been verified-dispatched yet.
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
            if self
                .settled_preempt_slots
                .lock()
                .is_ok_and(|guard| guard.contains(name))
            {
                continue;
            }
            let Ok(prepared) = read(&self.slots, name).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            let Ok(Some(state)) = self.outbox.optional_status(&prepared.execution.job) else {
                continue;
            };
            let obs_state = state["observation"]["state"].as_str().unwrap_or("");
            if matches!(obs_state, "SUCCEEDED" | "CANCELLED")
                || state["cancellation_started"] == true
            {
                if let Ok(mut guard) = self.settled_preempt_slots.lock() {
                    guard.insert(name.to_owned());
                }
                continue;
            }
            if !matches!(obs_state, "PREEMPTED" | "FAILED" | "TIMEOUT") {
                continue;
            }
            if prepared.plan["action_id"]
                .as_str()
                .is_some_and(|act| self.auto_retry_settled(act))
            {
                if let Ok(mut guard) = self.settled_preempt_slots.lock() {
                    guard.insert(name.to_owned());
                }
                continue;
            }
            let b = &prepared.execution.binding;
            let Ok(attempt_num) = common::number(&b.attempt_id) else {
                continue;
            };
            let Ok(root) = self.authority(&b.project, &b.run_id) else {
                continue;
            };
            if !root.entry_exists(OsStr::new(&b.run_id)).unwrap_or(false) {
                if let Ok(mut guard) = self.settled_preempt_slots.lock() {
                    guard.insert(name.to_owned());
                }
                continue;
            }
            let Ok(run_dir) = root.child(OsStr::new(&b.run_id), false) else {
                continue;
            };
            let Ok(manifest) = read(&run_dir, "manifest.json") else {
                continue;
            };
            let Some((_, max_allowed)) = self.auto_continue_trigger(&prepared, &state, &manifest)
            else {
                let no_auto_policy = manifest["native_cloud"]["retry_on_preempt"]
                    .as_u64()
                    .unwrap_or(0)
                    == 0
                    && manifest["native_cloud"]["max_continuations"]
                        .as_u64()
                        .unwrap_or(0)
                        == 0;
                let exchange_known = obs_state != "FAILED"
                    || self.exchange_saved(&prepared).ok().flatten().is_some();
                if no_auto_policy || exchange_known {
                    let _ = self
                        .settled_preempt_slots
                        .lock()
                        .map(|mut guard| guard.insert(name.to_owned()));
                }
                continue;
            };
            if max_allowed == 0 || attempt_num > max_allowed {
                if let Ok(mut guard) = self.settled_preempt_slots.lock() {
                    guard.insert(name.to_owned());
                }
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
            if already_dispatched {
                if let Ok(mut guard) = self.settled_preempt_slots.lock() {
                    guard.insert(name.to_owned());
                }
            } else if let Some(action) = prepared.plan["action_id"].as_str() {
                out.insert(action.to_owned());
            }
        }
        Ok(out)
    }

    /// Automatically create, prepare and dispatch the next Attempt when an Attempt
    /// qualifies for preemption retry, walltime/SIGUSR1/exit-99 continuation, or
    /// stall-watchdog self-healing.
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
        if self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| bk.adapter.profile.is_agent())
        {
            return Ok(false);
        }
        let b = &prepared.execution.binding;
        let attempt_num = common::number(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(false);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let manifest = read(&run_dir, "manifest.json")?;
        self.require_live(&b.project, &b.run_id)?;
        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        let Some((trigger, max_allowed)) = self.auto_continue_trigger(&prepared, &state, &manifest)
        else {
            return Ok(false);
        };
        if max_allowed == 0 || attempt_num > max_allowed {
            return Ok(false);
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
                reason: format!("automatic {trigger} continuation {attempt_num}/{max_allowed}"),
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
                &format!("auto-continue on {trigger}"),
                now,
                &exec_tx,
                cancelled,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Actions of CANCELLED Attempts that were stopped by our own `--min-gpus` fallback
    /// controller and still need their scaled-down continuation Attempt dispatched.
    pub fn pending_gpu_fallbacks(&self) -> cloud::Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        if !self.enabled || !self.creation {
            return Ok(out);
        }
        for name in self.slots.entry_names().map_err(io)? {
            let Some(name) = name.to_str() else {
                continue;
            };
            let Some(slot_stem) = name.strip_suffix(".gpu-fallback.json") else {
                continue;
            };
            let slot_file = format!("{slot_stem}.json");
            if !super::super::observer::preparation_slot(&slot_file) {
                continue;
            }
            let Ok(prepared) = read(&self.slots, &slot_file).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            let b = &prepared.execution.binding;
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
                    if !self.auto_retry_settled(action) {
                        out.insert(action.to_owned());
                    }
                }
            }
        }
        Ok(out)
    }

    /// Monitor a QUEUED Attempt on a Run configured with `min_gpus`: if queued past
    /// `fallback_timeout_seconds` (default 120s, or 20s when scheduler reports `fragment`),
    /// cancel the queued job and dispatch the next Attempt at half GPUs (`>= min_gpus`).
    pub fn maybe_fallback_queued_gpus(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<bool> {
        if !self.enabled || !self.creation {
            return Ok(false);
        }
        let prepared = self.load(action)?;
        if self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| bk.adapter.profile.is_agent())
        {
            return Ok(false);
        }
        let b = &prepared.execution.binding;
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(false);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let manifest = read(&run_dir, "manifest.json")?;
        let Some(min_gpus) = manifest["native_cloud"]["min_gpus"]
            .as_u64()
            .map(|g| g as u32)
        else {
            return Ok(false);
        };
        let cur_gpus = prepared.execution.job.gpus;
        let slot_stem = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let marker_name = format!("{slot_stem}.gpu-fallback.json");
        let has_marker = self
            .slots
            .entry_exists(OsStr::new(&marker_name))
            .map_err(io)?;

        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        let obs_state = state["observation"]["state"].as_str().unwrap_or("");

        // Phase 1: Still QUEUED and eligible to step down.
        if obs_state == "QUEUED" && cur_gpus > min_gpus && !has_marker {
            let now_dt =
                time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                    .map_err(why!(cloud::Error::configuration()))?;
            let action_doc = self.actions.observe(action).map_err(op)?;
            let started_dt = action_doc["execution"]["started_at"]
                .as_str()
                .and_then(|s| {
                    time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                        .ok()
                });
            let elapsed_secs = started_dt
                .map(|st| (now_dt.unix_timestamp() - st.unix_timestamp()).max(0) as u64)
                .unwrap_or(0);
            let q = &state["observation"]["queue"];
            let queue_blob = format!(
                "{} {} {}",
                q["reason_code"].as_str().unwrap_or(""),
                q["reason"].as_str().unwrap_or(""),
                q["code"].as_str().unwrap_or("")
            )
            .to_ascii_lowercase();
            let base_timeout = manifest["native_cloud"]["fallback_timeout_seconds"]
                .as_u64()
                .unwrap_or(120);
            let threshold = if queue_blob.contains("fragment") {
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
                    .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                    .map_err(io)?;
                let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
            }
            return Ok(false);
        }

        // Phase 2: Cancelled by Phase 1 -> author & dispatch scaled-down Attempt.
        if obs_state == "CANCELLED" && has_marker {
            let marker = read(&self.slots, &marker_name)?;
            let next_gpus = marker["next_gpus"]
                .as_u64()
                .map(|g| g as u32)
                .unwrap_or(min_gpus)
                .max(1);
            let next_cpus = ((u64::from(prepared.execution.job.cpus) * u64::from(next_gpus))
                / u64::from(cur_gpus.max(1)))
            .max(1) as u32;
            let next_mem = ((u64::from(prepared.execution.job.memory_gb) * u64::from(next_gpus))
                / u64::from(cur_gpus.max(1)))
            .max(1) as u32;
            let scaled = ml_exp_core::slurm::Resources {
                gpus: next_gpus,
                cpus: next_cpus,
                memory_gb: Some(next_mem),
                nodes: 1,
            };
            let next = common::next(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
            if self.current_attempt(&b.project, &b.run_id)? == b.attempt_id {
                let req = common::Request {
                    confirmation: String::new(),
                    resume_from: None,
                    restart_from: Some(common::StartFrom {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                    }),
                    max_gpu_hours: prepared.approval.max_gpu_hours,
                    reason: format!("automatic queue fallback {cur_gpus} -> {next_gpus} GPUs"),
                };
                self.retry_with_overrides(action, req, Some(scaled), None, now, cancelled)?;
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
                    "auto-fallback on queued GPUs",
                    now,
                    &exec_tx,
                    cancelled,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Actions of CANCELLED Attempts stopped by `--target-gpus` / `--auto-upscale` that
    /// still need their upgraded continuation Run authored and dispatched.
    pub fn pending_gpu_upscales(&self) -> cloud::Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        if !self.enabled || !self.creation {
            return Ok(out);
        }
        for name in self.slots.entry_names().map_err(io)? {
            let Some(name) = name.to_str() else {
                continue;
            };
            let Some(slot_stem) = name.strip_suffix(".gpu-upscale.json") else {
                continue;
            };
            let Ok(marker) = read(&self.slots, name) else {
                continue;
            };
            if marker.get("dispatched").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            let slot_file = format!("{slot_stem}.json");
            if !super::super::observer::preparation_slot(&slot_file) {
                continue;
            }
            let Ok(prepared) = read(&self.slots, &slot_file).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            if let Some(action) = prepared.plan["action_id"].as_str() {
                if !self.auto_retry_settled(action) {
                    out.insert(action.to_owned());
                }
            }
        }
        Ok(out)
    }

    /// Monitor a RUNNING Attempt whose Run has `target_gpus > cur_gpus` (from `--target-gpus`
    /// or `--auto-upscale` after a `--min-gpus` step-down): once a fresh checkpoint has landed
    /// on this Attempt AND the cluster has a contiguous single-node `target_gpus` slot free,
    /// gracefully cancel and dispatch an upgraded continuation Run inheriting `state/` and W&B.
    pub fn maybe_auto_upscale_running_gpus(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<bool> {
        if !self.enabled || !self.creation {
            return Ok(false);
        }
        let prepared = self.load(action)?;
        if self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| bk.adapter.profile.is_agent())
        {
            return Ok(false);
        }
        let b = &prepared.execution.binding;
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(false);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let manifest = read(&run_dir, "manifest.json")?;
        let Some(target_gpus) = manifest["native_cloud"]["target_gpus"]
            .as_u64()
            .map(|g| g as u32)
        else {
            return Ok(false);
        };
        let cur_gpus = prepared.execution.job.gpus;
        if cur_gpus >= target_gpus {
            return Ok(false);
        }
        let slot_stem = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let marker_name = format!("{slot_stem}.gpu-upscale.json");
        let has_marker = self
            .slots
            .entry_exists(OsStr::new(&marker_name))
            .map_err(io)?;
        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        let obs_state = state["observation"]["state"].as_str().unwrap_or("");

        // Phase 1: RUNNING below target_gpus -> wait for fresh checkpoint + free whole node.
        if obs_state == "RUNNING" && !has_marker {
            let now_dt =
                time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                    .map_err(why!(cloud::Error::configuration()))?;
            let action_doc = self.actions.observe(action).map_err(op)?;
            let started_dt = action_doc["execution"]["started_at"]
                .as_str()
                .and_then(|s| {
                    time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                        .ok()
                });
            let elapsed_secs = started_dt
                .map(|st| (now_dt.unix_timestamp() - st.unix_timestamp()).max(0))
                .unwrap_or(0);
            if elapsed_secs < 120 {
                return Ok(false);
            }
            // Require a checkpoint registered by THIS Attempt within the last 240s so
            // migration fires immediately after a checkpoint lands (near-zero wasted steps).
            let fresh_ckpt = self
                .checkpoints(&b.project, &b.run_id, &b.attempt_id, None)
                .ok()
                .and_then(|doc| {
                    let last = doc["checkpoints"].as_array()?.last()?;
                    if last["attempt_id"].as_str() != Some(b.attempt_id.as_str()) {
                        return None;
                    }
                    let cid = last["checkpoint_id"].as_str()?.to_owned();
                    let created_ok = match last["created_at"].as_str().and_then(|s| {
                        time::OffsetDateTime::parse(
                            s,
                            &time::format_description::well_known::Rfc3339,
                        )
                        .ok()
                    }) {
                        Some(ts) => (now_dt.unix_timestamp() - ts.unix_timestamp()).abs() <= 240,
                        None => true,
                    };
                    created_ok.then_some(cid)
                });
            let Some(ckpt_id) = fresh_ckpt else {
                return Ok(false);
            };

            // Use cached capacity if fresh (<= 90s), otherwise refresh live capacity.
            let cap_file = format!("capacity-{}.json", prepared.execution.backend_id);
            let cached_cap = self
                .slots
                .entry_exists(OsStr::new(&cap_file))
                .ok()
                .filter(|&ok| ok)
                .and_then(|_| {
                    let mtime = std::fs::metadata(self.slots.path().join(&cap_file))
                        .ok()?
                        .modified()
                        .ok()?;
                    let age = std::time::SystemTime::now().duration_since(mtime).ok()?;
                    (age.as_secs() <= 90).then(|| read(&self.slots, &cap_file).ok())?
                });
            let cap_doc = match cached_cap {
                Some(doc) => Some(doc),
                None => self
                    .capacity(&prepared.execution.backend_id, true, now)
                    .or_else(|_| self.capacity(&prepared.execution.backend_id, false, now))
                    .ok(),
            };
            let Some(ref cap) = cap_doc else {
                return Ok(false);
            };
            let manifest_alloc = manifest["native_cloud"]["scheduling"]["allocation"].as_str();
            let backend_auto = self
                .try_backend(&prepared.execution.backend_id)
                .is_some_and(|bk| {
                    bk.definition.allocation == ml_exp_core::cloud::pai::Allocation::Auto
                });
            let strict_guaranteed = manifest_alloc == Some("guaranteed")
                || (manifest_alloc.is_none()
                    && !backend_auto
                    && prepared.execution.allocation
                        == ml_exp_core::cloud::pai::Allocation::Guaranteed);
            let own_guar = if prepared.execution.allocation
                == ml_exp_core::cloud::pai::Allocation::Guaranteed
            {
                cur_gpus
            } else {
                0
            };
            if has_contiguous_capacity_for_upscale(cap, target_gpus, own_guar, strict_guaranteed) {
                let marker = json!({
                    "project": b.project,
                    "run_id": b.run_id,
                    "attempt_id": b.attempt_id,
                    "from_gpus": cur_gpus,
                    "target_gpus": target_gpus,
                    "checkpoint_id": ckpt_id,
                    "triggered_at": now,
                    "dispatched": false,
                });
                self.slots
                    .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                    .map_err(io)?;
                let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
            }
            return Ok(false);
        }

        // Phase 2: Stopped after Phase 1 -> author & dispatch `target_gpus` continuation Run.
        if obs_state == "CANCELLED" && has_marker {
            let mut marker = read(&self.slots, &marker_name)?;
            if marker.get("dispatched").and_then(Value::as_bool) == Some(true) {
                return Ok(false);
            }
            let wanted_gpus = marker["target_gpus"]
                .as_u64()
                .map(|g| g as u32)
                .unwrap_or(target_gpus);
            let ckpt_id = marker["checkpoint_id"].as_str().map(str::to_owned);
            let created = self.continue_run(
                &b.project,
                &b.run_id,
                super::authorship::ContinueRequest {
                    gpus: Some(wanted_gpus),
                    checkpoint_id: ckpt_id,
                    ..Default::default()
                },
                now,
            )?;
            let new_run_id = created["run_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?
                .to_owned();
            let parsed_now =
                time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                    .map_err(why!(cloud::Error::configuration()))?;
            let expires = (parsed_now + std::time::Duration::from_secs(1800))
                .format(&time::format_description::well_known::Rfc3339)
                .map_err(why!(cloud::Error::configuration()))?;
            let (_, transition) =
                projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
            let mut approval = prepared.approval.clone();
            if approval.max_gpu_hours > 0.0 && cur_gpus > 0 {
                approval.max_gpu_hours =
                    (approval.max_gpu_hours * f64::from(wanted_gpus)) / f64::from(cur_gpus);
            }
            let prep_view = self.prepare(
                &b.project,
                &new_run_id,
                approval,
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
                    &format!("auto-upscale {cur_gpus} -> {wanted_gpus} GPUs"),
                    now,
                    &exec_tx,
                    cancelled,
                )?;
            }
            marker["dispatched"] = json!(true);
            marker["continued_run_id"] = json!(new_run_id);
            marker["continued_submission_id"] = json!(next_action);
            self.slots
                .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                .map_err(io)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Actions of CANCELLED Attempts that were cancelled by `--allocation auto` fallback
    /// (after `CheckSelfQuotaFailed`) and still need their `allow_idle` Attempt dispatched.
    pub fn pending_alloc_fallbacks(&self) -> cloud::Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        if !self.enabled || !self.creation {
            return Ok(out);
        }
        for name in self.slots.entry_names().map_err(io)? {
            let Some(name) = name.to_str() else {
                continue;
            };
            let Some(stem) = name.strip_suffix(".alloc-fallback.json") else {
                continue;
            };
            let slot_file = format!("{stem}.json");
            let Ok(prepared) = read(&self.slots, &slot_file).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            let b = &prepared.execution.binding;
            if self.current_attempt(&b.project, &b.run_id).ok().as_deref()
                != Some(b.attempt_id.as_str())
            {
                continue;
            }
            if let Ok(Some(state)) = self.outbox.optional_status(&prepared.execution.job) {
                if state["observation"]["state"].as_str() == Some("CANCELLED") {
                    if let Some(action) = prepared.plan["action_id"].as_str() {
                        if !self.auto_retry_settled(action) {
                            out.insert(action.to_owned());
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Monitor a QUEUED `guaranteed` Attempt on a Run configured with `--allocation auto`
    /// (explicitly or via backend default): if PAI reports `CheckSelfQuotaFailed` /
    /// `GuaranteedCheckSelfFail` (and NOT purely a CPU-only role cap) while idle GPU
    /// capacity exists (or guaranteed cap is below requested GPUs), automatically cancel
    /// and dispatch the next Attempt as `allow_idle`.
    pub fn maybe_fallback_self_quota_allocation(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<bool> {
        if !self.enabled || !self.creation {
            return Ok(false);
        }
        let prepared = self.load(action)?;
        if self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| bk.adapter.profile.is_agent())
        {
            return Ok(false);
        }
        if prepared.execution.allocation != ml_exp_core::cloud::pai::Allocation::Guaranteed {
            return Ok(false);
        }
        let b = &prepared.execution.binding;
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(false);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let manifest = read(&run_dir, "manifest.json")?;
        let manifest_alloc = manifest["native_cloud"]["scheduling"]["allocation"].as_str();
        let backend_default_auto = self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| {
                bk.definition.allocation == ml_exp_core::cloud::pai::Allocation::Auto
            });
        let is_auto =
            manifest_alloc == Some("auto") || (manifest_alloc.is_none() && backend_default_auto);
        if !is_auto {
            return Ok(false);
        }
        let slot_stem = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let marker_name = format!("{slot_stem}.alloc-fallback.json");
        let has_marker = self
            .slots
            .entry_exists(OsStr::new(&marker_name))
            .map_err(io)?;
        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        let obs_state = state["observation"]["state"].as_str().unwrap_or("");

        // Phase 1: QUEUED with CheckSelfQuotaFailed -> verify GPU self-quota block + idle availability -> write marker & cancel.
        if obs_state == "QUEUED" && !has_marker {
            let q = &state["observation"]["queue"];
            if is_self_gpu_quota_blocked_queue(q) {
                let req_gpus = prepared.execution.job.gpus;
                let cap_doc = self
                    .capacity(&prepared.execution.backend_id, true, now)
                    .or_else(|_| self.capacity(&prepared.execution.backend_id, false, now))
                    .ok();
                let should_fallback = cap_doc
                    .as_ref()
                    .is_none_or(|doc| has_idle_capacity_for_fallback(doc, req_gpus));
                if should_fallback {
                    let marker = json!({
                        "project": b.project,
                        "run_id": b.run_id,
                        "attempt_id": b.attempt_id,
                        "from_allocation": "guaranteed",
                        "next_allocation": "allow_idle",
                        "triggered_at": now,
                    });
                    self.slots
                        .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                        .map_err(io)?;
                    let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
                }
            }
            return Ok(false);
        }

        // Phase 2: Cancelled by Phase 1 -> author & dispatch allow_idle Attempt.
        if obs_state == "CANCELLED" && has_marker {
            let next = common::next(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
            if self.current_attempt(&b.project, &b.run_id)? == b.attempt_id {
                let req = common::Request {
                    confirmation: String::new(),
                    resume_from: None,
                    restart_from: Some(common::StartFrom {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                    }),
                    max_gpu_hours: prepared.approval.max_gpu_hours,
                    reason: "automatic allocation fallback guaranteed -> allow_idle (CheckSelfQuotaFailed)".into(),
                };
                self.retry_with_overrides(
                    action,
                    req,
                    None,
                    Some(ml_exp_core::cloud::pai::Allocation::AllowIdle),
                    now,
                    cancelled,
                )?;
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
                    "auto-fallback guaranteed -> allow_idle",
                    now,
                    &exec_tx,
                    cancelled,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Detect whether a PAI queue observation indicates a GPU self-quota block
/// (`CheckSelfQuotaFailed` / `GuaranteedCheckSelfFail`) rather than a pure CPU-only role cap.
pub(super) fn is_self_gpu_quota_blocked_queue(q: &Value) -> bool {
    let queue_blob = format!(
        "{} {} {} {} {} {} {}",
        q["provider_code"].as_str().unwrap_or(""),
        q["reason_code"].as_str().unwrap_or(""),
        q["reason"].as_str().unwrap_or(""),
        q["code"].as_str().unwrap_or(""),
        q["sub_status"].as_str().unwrap_or(""),
        q["blocker"]["Code"].as_str().unwrap_or(""),
        q["blocker"]["Reason"].as_str().unwrap_or(""),
    )
    .to_ascii_lowercase();
    let is_self_blocked = queue_blob.contains("checkselfquotafailed")
        || queue_blob.contains("guaranteedcheckselffail");
    if !is_self_blocked {
        return false;
    }
    // Pure CPU role cap (e.g. `Current Limit is CPU: 200` with no GPU limit) is NOT
    // bypassed by switching guaranteed -> allow_idle, so keep waiting in guaranteed.
    let cpu_only = queue_blob.contains("current limit is cpu:")
        && !queue_blob.contains("gpu:")
        && !queue_blob.contains("guaranteedcheckselffail");
    !cpu_only
}

/// Return true if cached/live backend capacity shows idle GPU slots that `allow_idle`
/// can grab immediately, OR if personal guaranteed cap is strictly below `requested_gpus`
/// (in which case `guaranteed` can never start and `allow_idle` is the only viable path).
pub(super) fn has_idle_capacity_for_fallback(cap_doc: &Value, requested_gpus: u32) -> bool {
    let req = u64::from(requested_gpus);
    let data = cap_doc.get("data").unwrap_or(cap_doc);
    let qs = &data["queue_summary"];
    if qs["self_quota"]["guaranteed_cap_gpus"]
        .as_u64()
        .is_some_and(|cap| cap < req)
    {
        return true;
    }
    let usable_free = qs["usable_gpus_free"].as_u64().unwrap_or(0);
    let max_node_free = qs["max_single_node_free_gpus"].as_u64().unwrap_or(0);
    let unallocated = data["resources"]["gpus"]["unallocated"]
        .as_u64()
        .unwrap_or(0);
    usable_free >= req || max_node_free >= req || unallocated >= req
}

/// Decide upfront whether an `--allocation auto` submission should start directly in
/// `allow_idle` mode using both quota gates on an oversubscribed shared PAI quota:
/// 1. Personal guaranteed cap (e.g. `8g/user`) cannot fit `requested_gpus`, or
/// 2. Shared sub-quota guaranteed pool (e.g. `64g` across `10×8g` users) cannot fit
///    `requested_gpus` (either `workspace_guaranteed_free_gpus < req` or an already
///    blocked queued job of size `<= req`).
pub(super) fn should_use_allow_idle_upfront(cap_doc: &Value, requested_gpus: u32) -> bool {
    let data = cap_doc.get("data").unwrap_or(cap_doc);
    let qs = &data["queue_summary"];
    let sq = &qs["self_quota"];
    let req_g = u64::from(requested_gpus);

    let cap_below_req = sq["guaranteed_cap_gpus"]
        .as_u64()
        .is_some_and(|cap| cap < req_g);
    let min_blocked = sq["min_blocked_request_gpus"].as_u64();

    // Gate 1: personal guaranteed cap.
    let personal_blocked_for_req = if let Some(free) = sq["free_gpus"].as_u64() {
        free < req_g
    } else {
        sq["personal_gpu_quota_blocked"] == true && min_blocked.is_none_or(|b| req_g >= b)
    };

    // Gate 2: shared sub-quota guaranteed pool.
    let pool_free_short = qs["workspace_guaranteed_free_gpus"]
        .as_u64()
        .is_some_and(|free| free < req_g);
    let subquota_blocked_for_req = pool_free_short
        || (sq["subquota_guaranteed_blocked"] == true && min_blocked.is_none_or(|b| req_g >= b));

    // Legacy fallback for older cached capacity snapshots lacking split gate booleans.
    let legacy_blocked = sq["personal_gpu_quota_blocked"].is_null()
        && sq["subquota_guaranteed_blocked"].is_null()
        && sq["self_quota_blocked"] == true
        && min_blocked.is_none_or(|b| req_g >= b);

    let guaranteed_blocked = personal_blocked_for_req || subquota_blocked_for_req || legacy_blocked;
    let idle_avail = has_idle_capacity_for_fallback(cap_doc, requested_gpus);
    cap_below_req || (guaranteed_blocked && idle_avail)
}

/// Return `true` when `cap_doc` proves a single physical node has at least `target_gpus`
/// contiguous free GPUs (`max_single_node_free_gpus >= target_gpus`) AND, when
/// `strict_guaranteed` is true, personal/workspace guaranteed quota can accommodate
/// `target_gpus` once `own_guaranteed_gpus` from the running job are released.
pub(super) fn has_contiguous_capacity_for_upscale(
    cap_doc: &Value,
    target_gpus: u32,
    own_guaranteed_gpus: u32,
    strict_guaranteed: bool,
) -> bool {
    let target = u64::from(target_gpus);
    let own = u64::from(own_guaranteed_gpus);
    let data = cap_doc.get("data").unwrap_or(cap_doc);
    let qs = &data["queue_summary"];
    let node_ok = match qs["max_single_node_free_gpus"].as_u64() {
        Some(max_node) => max_node >= target,
        None => {
            let usable = qs["usable_gpus_free"].as_u64().unwrap_or(0);
            let unalloc = data["resources"]["gpus"]["unallocated"]
                .as_u64()
                .unwrap_or(0);
            usable >= target || unalloc >= target
        }
    };
    if !node_ok {
        return false;
    }
    if strict_guaranteed {
        let sq = &qs["self_quota"];
        if sq["guaranteed_cap_gpus"]
            .as_u64()
            .is_some_and(|cap| cap < target)
        {
            return false;
        }
        if sq["free_gpus"]
            .as_u64()
            .is_some_and(|free| free.saturating_add(own) < target)
        {
            return false;
        }
        if qs["workspace_guaranteed_free_gpus"]
            .as_u64()
            .is_some_and(|free| free.saturating_add(own) < target)
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod alloc_fallback_tests {
    use super::*;

    #[test]
    fn detects_provider_code_and_blocker_fields_and_skips_cpu_only_cap() {
        assert!(is_self_gpu_quota_blocked_queue(&json!({
            "provider_code": "CheckSelfQuotaFailed",
            "reason": "GuaranteedCheckSelfFail"
        })));
        assert!(is_self_gpu_quota_blocked_queue(&json!({
            "provider_code": "CheckSelfQuotaFailed",
            "blocker": {"Code": "roleMaximumResource", "Reason": "Current Limit is CPU: 200 limited by Role PAI.AlgoDeveloper.GPU: 8 limited by Role PAI.AlgoDeveloper."}
        })));
        assert!(!is_self_gpu_quota_blocked_queue(&json!({
            "provider_code": "CheckSelfQuotaFailed",
            "reason": "Current Limit is CPU: 200 limited by Role PAI.AlgoDeveloper."
        })));
        assert!(!is_self_gpu_quota_blocked_queue(&json!({
            "provider_code": "InsufficientResource",
            "reason": "cluster full"
        })));
    }

    #[test]
    fn idle_capacity_check_triggers_on_free_nodes_or_impossible_guaranteed_cap() {
        let with_idle = json!({
            "data": {
                "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
                "queue_summary": {"usable_gpus_free": 4, "max_single_node_free_gpus": 4}
            }
        });
        assert!(has_idle_capacity_for_fallback(&with_idle, 4));
        assert!(!has_idle_capacity_for_fallback(&with_idle, 8));

        let full_cluster_low_cap = json!({
            "data": {
                "resources": {"gpus": {"total": 64, "allocated": 64, "unallocated": 0}},
                "queue_summary": {
                    "usable_gpus_free": 0,
                    "self_quota": {"guaranteed_cap_gpus": 2}
                }
            }
        });
        assert!(has_idle_capacity_for_fallback(&full_cluster_low_cap, 4));
        assert!(!has_idle_capacity_for_fallback(&full_cluster_low_cap, 2));
    }

    #[test]
    fn upfront_auto_evaluates_personal_and_shared_subquota_gates_independently() {
        // Gate 1: 7/8 personal running (1g free), 59/64 pool guaranteed (5g pool free), 4g usable free,
        // and a 2g queued job blocked on personal cap.
        let personal_tight = json!({
            "data": {
                "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
                "queue_summary": {
                    "usable_gpus_free": 4,
                    "max_single_node_free_gpus": 4,
                    "workspace_guaranteed_gpus": 59,
                    "workspace_guaranteed_total_gpus": 64,
                    "workspace_guaranteed_free_gpus": 5,
                    "self_quota": {
                        "guaranteed_cap_gpus": 8,
                        "guaranteed_running_gpus": 7,
                        "free_gpus": 1,
                        "self_quota_blocked": true,
                        "personal_gpu_quota_blocked": true,
                        "subquota_guaranteed_blocked": false,
                        "min_blocked_request_gpus": 2
                    }
                }
            }
        });
        // 2g exceeds 1g personal free and 4g idle exists -> upfront allow_idle.
        assert!(should_use_allow_idle_upfront(&personal_tight, 2));
        // 1g still fits both 1g personal free and 5g pool free -> stay guaranteed!
        assert!(!should_use_allow_idle_upfront(&personal_tight, 1));

        // Gate 2: 5/8 personal running (3g personal free), but shared 64g pool has 63/64 guaranteed (1g free).
        let subquota_tight = json!({
            "data": {
                "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
                "queue_summary": {
                    "usable_gpus_free": 4,
                    "max_single_node_free_gpus": 4,
                    "workspace_guaranteed_gpus": 63,
                    "workspace_guaranteed_total_gpus": 64,
                    "workspace_guaranteed_free_gpus": 1,
                    "self_quota": {
                        "guaranteed_cap_gpus": 8,
                        "guaranteed_running_gpus": 5,
                        "free_gpus": 3,
                        "self_quota_blocked": true,
                        "personal_gpu_quota_blocked": false,
                        "subquota_guaranteed_blocked": true,
                        "min_blocked_request_gpus": 2
                    }
                }
            }
        });
        // 2g exceeds 1g shared pool guaranteed headroom -> upfront allow_idle.
        assert!(should_use_allow_idle_upfront(&subquota_tight, 2));
        // 1g fits both 3g personal free and 1g pool free -> stay guaranteed.
        assert!(!should_use_allow_idle_upfront(&subquota_tight, 1));

        // Unconfigured personal cap with GuaranteedCheckSelfFail must NOT fabricate cap=5 < 8.
        let unconfigured_cap = json!({
            "data": {
                "resources": {"gpus": {"total": 64, "allocated": 64, "unallocated": 0}},
                "queue_summary": {
                    "usable_gpus_free": 0,
                    "max_single_node_free_gpus": 0,
                    "workspace_guaranteed_gpus": 64,
                    "workspace_guaranteed_total_gpus": 64,
                    "workspace_guaranteed_free_gpus": 0,
                    "self_quota": {
                        "guaranteed_cap_gpus": null,
                        "guaranteed_running_gpus": 5,
                        "free_gpus": null,
                        "self_quota_blocked": true,
                        "personal_gpu_quota_blocked": false,
                        "subquota_guaranteed_blocked": true,
                        "min_blocked_request_gpus": 2
                    }
                }
            }
        });
        assert!(!should_use_allow_idle_upfront(&unconfigured_cap, 8));

        let whole_node_free = json!({
            "data": {
                "resources": {"gpus": {"total": 64, "allocated": 52, "unallocated": 12}},
                "queue_summary": {
                    "usable_gpus_free": 12,
                    "max_single_node_free_gpus": 8,
                    "workspace_guaranteed_free_gpus": 4,
                    "self_quota": {
                        "guaranteed_cap_gpus": 8,
                        "guaranteed_running_gpus": 4,
                        "free_gpus": 4
                    }
                }
            }
        });
        // Releasing 4 own guaranteed GPUs yields 4+4=8 personal & 4+4=8 pool guaranteed GPUs,
        // and max_single_node_free_gpus == 8 -> safe to upscale!
        assert!(has_contiguous_capacity_for_upscale(
            &whole_node_free,
            8,
            4,
            true
        ));
        // Fragmented 2x4 free nodes (max_single_node_free_gpus == 4) must NOT trigger 8-GPU upscale.
        let fragmented = json!({
            "data": {
                "queue_summary": {
                    "usable_gpus_free": 8,
                    "max_single_node_free_gpus": 4
                }
            }
        });
        assert!(!has_contiguous_capacity_for_upscale(
            &fragmented,
            8,
            4,
            false
        ));
    }
}

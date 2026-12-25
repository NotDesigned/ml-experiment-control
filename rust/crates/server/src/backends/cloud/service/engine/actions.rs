use super::*;
impl Service {
    pub fn prepare(
        &self,
        project: &str,
        run: &str,
        approval: Approval,
        now: &str,
        expires: &str,
        transition: &str,
    ) -> cloud::Result<Value> {
        let _lock = self.lock("actions.prepare")?;
        let attempt_id = self.current_attempt(project, run)?;
        let saved = self.saved_attempt(project, run, &attempt_id)?;
        let reused = saved.is_some();
        let prepared = if let Some(saved) = saved {
            if saved.approval != approval {
                return Err(cloud::Error::evidence());
            }
            self.check(&saved)?;
            saved
        } else {
            let root = self.authority(project, run)?;
            let directory = root.child(OsStr::new(run), false).map_err(io)?;
            if read(&directory, "status.json")?["state"] != "NOT_SUBMITTED" {
                return Err(cloud::Error::evidence());
            }
            let scope = ml_exp_core::operations::Scope {
                project: project.into(),
                scope_type: ml_exp_core::operations::ScopeType::Run,
                object_id: run.into(),
            };
            if attempt_id == "attempt-001" && self.actions.has_scope_history(&scope).map_err(op)? {
                return Err(cloud::Error::evidence());
            }
            let mut token = [0u8; 16];
            getrandom::fill(&mut token).map_err(why!(cloud::Error::configuration()))?;
            let execution = self.current_execution(
                project,
                run,
                &attempt_id,
                &format!("{:032x}", u128::from_be_bytes(token)),
                None,
            )?;
            if attempt_id != "attempt-001" {
                let run_dir = root.child(OsStr::new(run), false).map_err(io)?;
                let attempt = read(
                    &run_dir
                        .child(OsStr::new("attempts"), false)
                        .map_err(io)?
                        .child(OsStr::new(&attempt_id), false)
                        .map_err(io)?,
                    "attempt.json",
                )?;
                if approval.max_gpu_hours
                    != attempt["native_cloud_retry"]["request"]["max_gpu_hours"]
                        .as_f64()
                        .ok_or_else(cloud::Error::evidence)?
                {
                    return Err(cloud::Error::evidence());
                }
            }
            // Compile provider resource limits before publishing any Action.
            let adapter = self.execution_adapter(&execution)?;
            adapter
                .profile
                .validate_create(&execution.job, execution.allocation)
                .map_err(why!(cloud::Error::configuration()))?;
            let plan = action::prepare(&execution, &approval, now, expires)
                .map_err(why!(cloud::Error::evidence()))?;
            let prepared = Prepared {
                execution,
                plan,
                approval,
            };
            write(
                &self.slots,
                &Self::attempt_slot(project, run, &attempt_id)?,
                &prepared,
            )?;
            prepared
        };
        let snapshot = self
            .actions
            .save_plan(&prepared.plan, now, transition)
            .map_err(op)?;
        self.actions
            .bind_cloud_request(
                snapshot["action_id"]
                    .as_str()
                    .ok_or_else(cloud::Error::evidence)?,
                &prepared.execution,
            )
            .map_err(op)?;
        let mut result = self.view(&prepared, snapshot, now)?;
        result["reused"] = json!(reused);
        Ok(result)
    }
    pub fn execute(
        &self,
        action: &str,
        confirmation: &str,
        reason: &str,
        now: &str,
        transition: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        if !self.enabled {
            return Err(cloud::Error {
                code: "CLOUD_SUBMISSION_DISABLED".into(),
                http_status: Some(403),
                uncertain: false,
            });
        }
        let _lock = self.lock("actions.execute")?;
        let prepared = self.load(action)?;
        let execution = &prepared.execution;
        let adapter = self.execution_adapter(execution)?;
        let snapshot = self.actions.observe(action).map_err(op)?;
        if snapshot["execution"]["status"] == "PREPARED" {
            // The Runner writes its outbox entry before its claim, and renew refuses once
            // an entry exists. A request the claim would refuse must stop here, so that
            // an expired gate leaves nothing behind and `run renew` still replaces it.
            ml_exp_core::operations::check_request(&snapshot, confirmation, reason, now)
                .map_err(|error| op(error.into()))?;
            let root = self.authority(&execution.job.project, &execution.job.run_id)?;
            let run = root
                .child(OsStr::new(&execution.job.run_id), false)
                .map_err(io)?;
            let attempts = run.child(OsStr::new("attempts"), false).map_err(io)?;
            let attempt = attempts
                .child(OsStr::new(&execution.job.attempt_id), false)
                .map_err(io)?;
            for directory in [&run, &attempt] {
                let status = read(directory, "status.json")?;
                if status["project"] != execution.job.project
                    || status["run_id"] != execution.job.run_id
                    || status["attempt_id"] != execution.job.attempt_id
                    || status["state"] != "NOT_SUBMITTED"
                    || status.get("backend_job_id").is_some_and(|v| !v.is_null())
                {
                    return Err(cloud::Error::evidence());
                }
            }
        }
        let guard = self
            .fence
            .existing_observation_guard(&execution.job.project, &execution.job.run_id)
            .map_err(why!(cloud::Error::evidence()))?;
        self.check(&prepared)?;
        let check = || self.still_live(&guard, &execution.job.project, &execution.job.run_id);
        let files = FrozenFiles {
            execution_campaign_sha256: Some(execution.binding.run_sha256.clone()),
            execution_manifest_sha256: Some(execution.binding.attempt_sha256.clone()),
        };
        let snapshot = Runner {
            actions: &self.actions,
            adapter: &adapter,
            outbox: &self.outbox,
        }
        .execute(
            execution,
            Execute {
                action_id: action,
                confirmation,
                files: &files,
                claim: ClaimContext {
                    now,
                    transition_id: transition,
                    pid: std::process::id(),
                    reason,
                },
            },
            &check,
            cancelled,
        )?;
        self.view(&prepared, snapshot, now)
    }
    pub fn reconcile(
        &self,
        action: &str,
        now: &str,
        transition: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        let lock = self.lock("actions.reconcile")?;
        let prepared = self.load(action)?;
        let snapshot = self.actions.observe(action).map_err(op)?;
        let was_verified = snapshot["execution"]["status"] == "VERIFIED";
        if let Some(transition_value) =
            ml_exp_core::operations::interrupted(&snapshot["execution"], now)
                .map_err(why!(cloud::Error::evidence()))?
        {
            self.actions
                .commit(action, &transition_value, transition, now)
                .map_err(op)?;
        }
        let adapter = self.execution_adapter(&prepared.execution)?;
        let job = &prepared.execution.job;
        let guard = self
            .fence
            .existing_observation_guard(&job.project, &job.run_id)
            .map_err(why!(cloud::Error::evidence()))?;
        let check = || self.still_live(&guard, &job.project, &job.run_id);
        let snapshot = Runner {
            actions: &self.actions,
            adapter: &adapter,
            outbox: &self.outbox,
        }
        .reconcile(action, &check, cancelled)?;
        // When the submission was already VERIFIED, Runner::reconcile returns
        // without polling the provider. Sync the live provider state via the
        // read-only outbox reconcile whenever the cached observation is still
        // non-terminal or a cancellation has not yet verified termination
        // (e.g. PAI returned Stopping/UNKNOWN right after StopJob).
        if was_verified {
            let needs_sync = self.outbox.optional_status(job)?.is_some_and(|obs| {
                let cancel_unverified =
                    obs["cancellation_started"] == true && obs["termination_verified"] != true;
                !has_ended(&obs) || cancel_unverified
            });
            if needs_sync {
                drop(lock);
                self.outbox.reconcile(
                    &adapter,
                    job,
                    prepared.execution.allocation,
                    &check,
                    cancelled,
                )?;
                return self.get(action, now);
            }
        }
        self.view(&prepared, snapshot, now)
    }
    pub fn refresh(&self, action: &str, now: &str, cancelled: &AtomicBool) -> cloud::Result<Value> {
        let prepared = self.load(action)?;
        let execution = &prepared.execution;
        let guard = self
            .fence
            .existing_observation_guard(&execution.job.project, &execution.job.run_id)
            .map_err(why!(cloud::Error::evidence()))?;
        let lock = self.lock("actions.refresh")?;
        if self.actions.observe(action).map_err(op)?["execution"]["status"] != "VERIFIED" {
            return Err(cloud::Error::evidence());
        }
        // The outbox serializes its own observation commits and the Run fence
        // prevents deletion. A slow provider GET must not hold the global
        // authorship/worker-ingress lock across every other Run.
        drop(lock);
        let state = self.outbox.reconcile(
            &self.execution_adapter(execution)?,
            &execution.job,
            execution.allocation,
            &|| self.still_live(&guard, &execution.job.project, &execution.job.run_id),
            cancelled,
        )?;
        if state["diagnostic"].is_null() && state["observation"].is_object() && !has_ended(&state) {
            if let Ok(mut seen) = self.seen_alive.lock() {
                seen.insert(action.to_owned(), std::time::Instant::now());
            }
        }
        self.get(action, now)
    }
    /// Stop the job because a user asked. No other job follows it, even when an automatic
    /// step had stopped it already to send one.
    pub fn cancel(
        &self,
        action: &str,
        confirmation: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        if !self.enabled || confirmation != format!("CANCEL {action}") {
            return Err(cloud::Error::configuration());
        }
        self.stop_job(action, true, now, cancelled)
    }
    pub(super) fn stop_job(
        &self,
        action: &str,
        by_user: bool,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<Value> {
        let lock = self.lock("actions.cancel")?;
        let prepared = self.load(action)?;
        if by_user {
            self.give_up_changes(&prepared)?;
        }
        let execution = &prepared.execution;
        if self.actions.observe(action).map_err(op)?["execution"]["status"] != "VERIFIED" {
            return Err(cloud::Error::evidence());
        }
        let guard = self
            .fence
            .existing_observation_guard(&execution.job.project, &execution.job.run_id)
            .map_err(why!(cloud::Error::evidence()))?;
        let check = || self.still_live(&guard, &execution.job.project, &execution.job.run_id);
        let adapter = self.execution_adapter(execution)?;
        let current = self.outbox.status(&execution.job)?;
        let mut outbox_state = if current["cancellation_started"] == true {
            self.outbox.reconcile(
                &adapter,
                &execution.job,
                execution.allocation,
                &check,
                cancelled,
            )?
        } else {
            self.outbox.stop(
                &adapter,
                &execution.job,
                execution.allocation,
                &check,
                cancelled,
            )?
        };
        drop(lock);
        // Ensure the background observer never skips this slot while cancellation is settling.
        if let Ok(slot) = Self::attempt_slot(
            &execution.job.project,
            &execution.job.run_id,
            &execution.job.attempt_id,
        ) {
            self.settled_slots
                .lock()
                .ok()
                .map(|mut settled| settled.remove(&slot));
        }
        // PAI DLC commonly reports "Stopping" on the immediate post-stop GetJob
        // and transitions to "Stopped" within 5-15s while PyTorch/NCCL tears down.
        // Poll briefly without holding the global cloud-lock so `ml-exp cancel`
        // settles to CANCELLED instead of lingering in UNKNOWN.
        if outbox_state["termination_verified"] != true && outbox_state["diagnostic"].is_null() {
            for _ in 0..30 {
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(500));
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                match self.outbox.reconcile(
                    &adapter,
                    &execution.job,
                    execution.allocation,
                    &check,
                    cancelled,
                ) {
                    Ok(next) => {
                        outbox_state = next;
                        if outbox_state["termination_verified"] == true
                            || !outbox_state["diagnostic"].is_null()
                        {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        self.get(action, now)
    }
}

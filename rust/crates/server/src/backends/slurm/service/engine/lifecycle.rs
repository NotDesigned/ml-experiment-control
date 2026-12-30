//! Open the service, execute an Action and reconcile it.
use super::{delivery::delivery_root, *};

mod readiness;

impl Service {
    /// Explicit offline bootstrap only. Existing namespaces are never repaired
    /// or reset. Ordinary open/GET has no initialization side effects.
    pub fn initialize(settings: &read_config::Settings) -> Result<()> {
        settings.validate().map_err(why!(Error::Configuration))?;
        let (root, _) =
            read_config::workspace(&settings.registry_root).map_err(why!(Error::Configuration))?;
        let namespace = root
            .create_new_child(OsStr::new(NAMESPACE))
            .map_err(why!(Error::Configuration))?;
        namespace
            .create_new_child(OsStr::new("slots"))
            .map_err(why!(Error::Configuration))?;
        let lock = namespace
            .create_new_regular(OsStr::new(LOCK))
            .map_err(why!(Error::Configuration))?;
        lock.sync_all().map_err(why!(Error::Configuration))?;
        operations::Store::open(settings.registry_root.join("actions"))?;
        crate::checkpoints::Store::open(&settings.registry_root)
            .map_err(why!(Error::Configuration))?;
        Ok(())
    }

    pub fn open(
        settings: read_config::Settings,
        sources: Arc<sources::Service>,
        lifecycle: Option<Arc<projects::Service>>,
        backends: Vec<Backend>,
        enabled: bool,
    ) -> Result<Self> {
        settings.validate().map_err(why!(Error::Configuration))?;
        let (root, workspace) =
            read_config::workspace(&settings.registry_root).map_err(why!(Error::Configuration))?;
        let files = settings
            .projects
            .iter()
            .map(|p| (p.project.clone(), p.project_file.clone()))
            .collect();
        if !sources.matches_configuration(
            &settings.registry_root,
            &files,
            &workspace,
            lifecycle.as_ref(),
        ) || lifecycle
            .as_ref()
            .is_some_and(|l| !l.matches_configuration(&settings.registry_root, &files, &workspace))
            || backends.is_empty()
            || backends.len() > 64
        {
            return Err(Error::Configuration);
        }
        let mut bindings = BTreeMap::new();
        let mut aliases = std::collections::BTreeSet::new();
        for backend in backends {
            backend.validate()?;
            if !aliases.insert((
                backend.profile.ssh_alias.clone(),
                backend.profile.partition.clone(),
            )) || bindings
                .insert(backend.profile.target.backend_id.clone(), backend)
                .is_some()
            {
                return Err(Error::Configuration);
            }
        }
        let directory = root
            .child(OsStr::new(NAMESPACE), false)
            .map_err(why!(Error::Configuration))?;
        let slots = directory
            .child(OsStr::new("slots"), false)
            .map_err(why!(Error::Configuration))?;
        directory
            .open_regular_read(OsStr::new(LOCK))
            .map_err(why!(Error::Configuration))?;
        let actions = operations::Store::open_existing(settings.registry_root.join("actions"))?;
        let fence = RunFence::new(&settings.registry_root);
        let evidence = settings
            .open_store(fence.clone())
            .map_err(why!(Error::Configuration))?;
        Ok(Self {
            settings,
            workspace,
            directory,
            lock_wait: super::preparation::LOCK_WAIT,
            slots,
            evidence,
            fence,
            actions,
            sources,
            lifecycle,
            backends: bindings,
            enabled,
            run_creation_enabled: false,
            creation_roots: BTreeMap::new(),
            tracking: ml_exp_core::tracking::RoutingSettings::default(),
            runtime_builder: None,
            checkpoint_polling: AtomicBool::new(false),
            checkpoint_queue: Default::default(),
            settled_attempts: Default::default(),
            settled_runs: Default::default(),
            exec_readers: Default::default(),
            delivery_locks: Default::default(),
            #[cfg(test)]
            before_fallback_claim: None,
            dispatchers: Default::default(),
            gateway_health: Default::default(),
        })
    }

    pub(super) fn delivery_lock(&self, name: &str) -> Arc<std::sync::Mutex<()>> {
        let mut map = self
            .delivery_locks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Arc::clone(
            map.entry(name.to_owned())
                .or_insert_with(|| Arc::new(std::sync::Mutex::new(()))),
        )
    }

    pub(super) fn public(&self, snapshot: Value, now: &str) -> Result<Value> {
        let view = ml_exp_core::operations::submission_view(&snapshot, now)
            .map_err(operations::Error::from)?;
        crate::renewal::decorate(&self.slots, view).map_err(why!(Error::Authority))
    }

    pub fn action_kind(&self, action: &str) -> Result<ml_exp_core::records::ActionKind> {
        Ok(ml_exp_core::records::ActionKind::of(
            &self.actions.observe(action)?,
        ))
    }

    pub fn get(&self, action: &str, now: &str) -> Result<Value> {
        let prepared = self.load(action)?;
        let phase = self.dispatch_phase(action);
        let snapshot = self.actions.observe(action)?;
        let mut result = self.public(snapshot, now)?;
        if let Some(phase) =
            phase.filter(|_| matches!(result["status"].as_str(), Some("PREPARED" | "EXECUTING")))
        {
            result["dispatch_phase"] = json!(phase);
            result["ready"] = json!(false);
            result["next_action"] = json!("WAIT");
        } else if result["status"] == "PREPARED" {
            if let Some(reason) = self.delivery_failure(&prepared) {
                result["delivery_failure"] = json!(reason);
            }
        }
        if let Some(state) = self.cancellation_state(&prepared)? {
            result["cancellation"] = json!(state);
        }
        if let Some(saved) = self.scheduler_observation(&prepared)? {
            result["execution"]["result"]["observation"] = json!(saved.observation);
            result["native_scheduler_observation"] = json!(true);
        }
        result["background_observation"] = self.polling_status(&prepared)?;
        if result["execution"]["result"]["observation"]["status"]["state"] == "SUCCEEDED" {
            result["run_state"] = json!(self.completion_state(&prepared)?);
        }
        Ok(result)
    }

    pub fn execute(
        &self,
        action: &str,
        confirmation: &str,
        reason: &str,
        context: Context<'_>,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        self.execute_with_fallback(action, confirmation, reason, context, cancelled, None)?
            .ok_or(Error::Conflict)
    }

    pub(super) fn execute_with_fallback(
        &self,
        action: &str,
        confirmation: &str,
        reason: &str,
        context: Context<'_>,
        cancelled: &AtomicBool,
        fallback: Option<(&Prepared, &Value)>,
    ) -> Result<Option<Value>> {
        if !self.enabled {
            return Err(Error::Disabled);
        }
        // Keep the transfer reservation until the execution claim has settled.
        // A second request cannot reopen the incoming copy while it is moved.
        let restore_lock;
        let _restore_guard;
        // Idempotent preparation, before acquiring the global submission lock or reaching
        // the scheduler: the worker and code this Attempt froze, placed and proven on shared
        // storage. Serialized per delivery root so slow SSH transfers on one cluster never
        // cause 503 SUBMISSION_BUSY on other clusters or concurrent polling/prep requests.
        if confirmation == format!("EXECUTE {action}")
            && self.actions.observe(action)?["execution"]["status"] == "PREPARED"
        {
            let prepared = self.load(action)?;
            let facts = self.facts(&prepared.binding.project, &prepared.binding.run_id)?;
            if facts.binding != prepared.binding
                || facts.scheduler_state != "NOT_SUBMITTED"
                || facts.submitted
            {
                return Err(Error::Authority);
            }
            let backend = self
                .backends
                .values()
                .find(|b| b.profile.target == prepared.request.intent().target)
                .ok_or(Error::Authority)?;
            self.check(&prepared)?;
            // A large restore must not hold up code delivery for unrelated jobs.
            if facts
                .attempt
                .get(ml_exp_core::slurm::staging::ARCHIVE)
                .is_some()
            {
                restore_lock =
                    self.delivery_lock(&format!("restore/{}", backend.profile.target.backend_id));
                _restore_guard = restore_lock.try_lock().map_err(|_| Error::Busy)?;
            }
            let lock = self.delivery_lock(delivery_root(backend));
            let _delivery_guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.actions.observe(action)?["execution"]["status"] == "PREPARED" {
                self.set_phase(
                    action,
                    ml_exp_core::slurm::delivery::DispatchPhase::DeliveringWorker,
                );
                let delivery = self.deliver(backend, &prepared, cancelled);
                drop(_delivery_guard);
                let delivery = delivery.and_then(|_| {
                    if facts
                        .attempt
                        .get(ml_exp_core::slurm::staging::ARCHIVE)
                        .is_some()
                    {
                        self.set_phase(
                            action,
                            ml_exp_core::slurm::delivery::DispatchPhase::RestoringCheckpoints,
                        );
                    }
                    self.deliver_restore(backend, &prepared, &facts.attempt, cancelled)
                });
                if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(Error::NotSent);
                }
                if let Err(cause) = self.note_delivery(&prepared, &delivery) {
                    crate::why::record_static(
                        file!(),
                        line!(),
                        "could not save Slurm delivery diagnostic",
                        &cause,
                    );
                }
                delivery?;
                // The claim itself refuses an expired or altered request, without a call.
                let snapshot = self.actions.observe(action)?;
                if ml_exp_core::operations::check_request(
                    &snapshot,
                    confirmation,
                    reason,
                    context.now,
                )
                .is_ok()
                {
                    self.check_ready(backend, &prepared, context.now, cancelled)?;
                }
            }
        }
        self.set_phase(
            action,
            ml_exp_core::slurm::delivery::DispatchPhase::Submitting,
        );
        // From this phase on it can no longer be withdrawn, so this answer is final.
        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::NotSent);
        }
        // Held through the provider call and durable finish. A later explicit
        // reconcile can distinguish a dead claimant from an executor in flight.
        let execution_lock = self.lock()?;
        #[cfg(test)]
        if let (Some(hook), Some((parent, _))) = (self.before_fallback_claim, fallback) {
            hook(
                self,
                parent.plan["action_id"].as_str().ok_or(Error::Authority)?,
            );
        }
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        if self.actions.observe(action)?["execution"]["status"] == "PREPARED" {
            let facts = self.facts(&prepared.binding.project, &prepared.binding.run_id)?;
            if facts.binding != prepared.binding
                || facts.scheduler_state != "NOT_SUBMITTED"
                || facts.submitted
            {
                return Err(Error::Authority);
            }
            if let Some((parent, marker)) = fallback {
                let receipt =
                    native::retry::validate_attempt(&facts.run, &facts.attempt, &facts.binding)?;
                if receipt.parent_binding != parent.binding
                    || parent.plan["action_id"] != receipt.parent_action
                    || receipt
                        .fallback_resources
                        .is_none_or(|r| marker["next_gpus"] != r.gpus)
                {
                    return Err(Error::Authority);
                }
            }
        } else if fallback.is_some() {
            return Ok(None);
        }
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == prepared.request.intent().target)
            .ok_or(Error::Authority)?;
        let files = FrozenFiles {
            execution_campaign_sha256: Some(prepared.binding.run_sha256.clone()),
            execution_manifest_sha256: Some(prepared.request.intent().manifest_sha256.clone()),
        };
        self.check(&prepared)?;
        // A data preparation script may run for a day. It keeps only its own Action locked,
        // so that every other Run can still be sent, observed and cancelled.
        let _execution_lock = if readiness::prepares_data(&prepared) {
            let own = self.script_lock(action)?;
            drop(execution_lock);
            own
        } else {
            execution_lock
        };
        let check = || {
            self.still_live(&guard, &prepared.binding.project, &prepared.binding.run_id)
                .map_err(why!(crate::backends::slurm::action::Error::Guard))
        };
        // Delivery and the global lock wait must leave cancellation free to win.
        // Keep the parent's slot locked from the final marker read through the claim.
        let _parent_job = if let Some((parent, marker)) = fallback {
            let lock = self.lock_job(parent, cancelled)?;
            if self.step_down_marker(parent)?.as_ref() != Some(marker) {
                return Ok(None);
            }
            Some(lock)
        } else {
            None
        };
        // A queued transfer may have crossed the approval deadline. Claim using
        // the actual clock, never the time at which delivery was accepted.
        let at_claim;
        let context = if self.dispatch_phase(action).is_some() {
            at_claim = projects::transition_context().map_err(why!(Error::Configuration))?;
            Context {
                now: &at_claim.0,
                transition_id: &at_claim.1,
                ..context
            }
        } else {
            context
        };
        let snapshot = Runner {
            actions: &self.actions,
            ssh: &backend.ssh,
        }
        .execute(
            &prepared.request,
            Execute {
                action_id: action,
                confirmation,
                files: &files,
                claim: ClaimContext {
                    now: context.now,
                    transition_id: context.transition_id,
                    pid: std::process::id(),
                    reason,
                },
            },
            &check,
            cancelled,
        )?;
        self.public(snapshot, context.now).map(Some)
    }

    /// Read original ledger/owned scheduler evidence only. This never submits.
    pub fn reconcile(&self, action: &str, now: &str, cancelled: &AtomicBool) -> Result<Value> {
        self.reconcile_with_limit(action, now, cancelled, None)
    }

    pub(super) fn reconcile_with_limit(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
        limit: Option<std::time::Duration>,
    ) -> Result<Value> {
        let _execution_lock = self.lock()?;
        let prepared = self.load(action)?;
        if self.dispatch_phase(action).is_some() {
            return self.get(action, now);
        }
        let status = self.actions.observe(action)?["execution"]["status"].clone();
        // Never claimed, so no request to the scheduler was ever sent.
        if status == "PREPARED" {
            return self.get(action, now);
        }
        if status == "EXECUTING" {
            let _idle = self.idle_script(action)?;
            let mut identity = [0u8; 16];
            getrandom::fill(&mut identity).map_err(why!(Error::Configuration))?;
            self.recover_interrupted(
                action,
                now,
                &format!("{:032x}", u128::from_be_bytes(identity)),
            )?;
        }
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == prepared.request.intent().target)
            .ok_or(Error::Authority)?;
        let check = || {
            self.still_live(&guard, &prepared.binding.project, &prepared.binding.run_id)
                .map_err(why!(crate::backends::slurm::action::Error::Guard))
        };
        let snapshot = Runner {
            actions: &self.actions,
            ssh: &Self::observation_ssh(backend, limit),
        }
        .reconcile(action, &check, cancelled)?;
        self.public(snapshot, now)
    }

    /// Explicit interrupted-claim recovery. The caller must be offline or hold
    /// the exclusive service execution lock, as reconcile does. GET/open never
    /// calls this. It records uncertainty and issues no provider request.
    pub fn recover_interrupted(
        &self,
        action: &str,
        now: &str,
        transition_id: &str,
    ) -> Result<Value> {
        self.load(action)?;
        let snapshot = self.actions.observe(action)?;
        if let Some(transition) = ml_exp_core::operations::interrupted(&snapshot["execution"], now)
            .map_err(operations::Error::from)?
        {
            self.actions
                .commit(action, &transition, transition_id, now)?;
        }
        self.public(self.actions.observe(action)?, now)
    }
}

impl Service {
    pub fn with_runtime_builder(mut self, builder: Option<Arc<dyn RuntimeBuilder>>) -> Self {
        self.runtime_builder = builder;
        self
    }
    pub(super) fn runtime(&self, project: &str, executor: &str, id: &str) -> Result<Runtime> {
        let backend = self.backends.get(executor).ok_or(Error::Authority)?;
        if let Some(runtime) = backend.runtimes.get(id) {
            return Ok(runtime.clone());
        }
        self.runtime_builder
            .as_ref()
            .ok_or(Error::Authority)?
            .slurm_runtime(project, executor, id)
    }
}

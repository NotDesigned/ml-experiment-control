//! Small effect shell: approved roots, source/profile observations, a single
//! immutable directory publication. Authorship decisions remain in pure core.
use super::*;
use ml_exp_core::first_submission::native::creation::{self, Request};

mod publish;
mod receipts;
pub(super) use publish::{publish_json, read_json};
pub(super) use receipts::clean_files;
use receipts::{cleanup_stage, creation_receipt};

impl Service {
    pub(crate) fn check_state_sources(&self, project: &str, request: &Request) -> Result<()> {
        let backend = self
            .backends
            .get(&request.executor)
            .ok_or(Error::Configuration)?;
        let check = |owner: Option<&str>, run: &str, attempt: &str| {
            let refused = Error::Admission(native::Error(
                "--mount-run and --fork-state require an existing attempt on the same storage. Check the source or use --resume-from RUN:CHECKPOINT with a verified OSS archive",
            ));
            let prepared = self
                .saved_attempt(owner.unwrap_or(project), run, attempt)?
                .ok_or(refused)?;
            if prepared.request.intent().target.storage_scope
                != backend.profile.target.storage_scope
            {
                return Err(Error::Admission(native::Error(
                    "cross-storage state mounts require --resume-from RUN:CHECKPOINT with a verified OSS archive",
                )));
            }
            self.check_mount(backend, &prepared)
        };
        for mount in &request.mount_runs {
            check(mount.project.as_deref(), &mount.run_id, &mount.attempt_id)?;
        }
        if let Some(src) = &request.resume_state_from {
            check(src.project.as_deref(), &src.run_id, &src.attempt_id)?;
        }
        Ok(())
    }
    pub fn with_tracking(mut self, settings: ml_exp_core::tracking::RoutingSettings) -> Self {
        self.tracking = settings;
        self
    }
    pub fn can_create_runs(&self) -> bool {
        self.run_creation_enabled
            && (!self.creation_roots.is_empty() || self.settings.projects_root.is_some())
    }
    /// Explicit operator opt-in. Existing read locators do not imply write
    /// permission; only a single canonical discoverable root is accepted.
    pub fn with_run_creation(mut self, enabled: bool) -> Result<Self> {
        self.run_creation_enabled = enabled;
        if enabled {
            for project in &self.settings.projects {
                if project.discovery_enabled() && project.run_roots.len() == 1 {
                    let directory = Directory::open(&project.run_roots[0], false)
                        .map_err(why!(Error::Configuration))?;
                    self.creation_roots
                        .insert(project.project.clone(), directory);
                }
            }
            if self.creation_roots.is_empty() && self.settings.projects_root.is_none() {
                return Err(Error::Configuration);
            }
        } else {
            self.creation_roots.clear();
        }
        Ok(self)
    }
    pub(crate) fn continue_run(
        &self,
        project: &str,
        run: &str,
        changes: crate::runs::continuation::ContinueRequest,
        now: &str,
    ) -> Result<Value> {
        let root = self.creation_root(project)?;
        let guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(Error::Authority))?;
        let facts = self.facts(project, run)?;
        let binding = &facts.binding;
        if facts.reference.root_index != 0 || facts.reference.relative_components != [run] {
            return Err(Error::Authority);
        }
        let parent = self
            .saved_attempt(project, run, &binding.attempt_id)?
            .ok_or(Error::Missing)?;
        if !self.same_attempt(&facts, &parent) {
            return Err(Error::Conflict);
        }
        let directory = root
            .child(OsStr::new(run), false)
            .map_err(why!(Error::Authority))?;
        let mut req: Request = serde_json::from_value(read_json(&directory, "request.json")?)
            .map_err(why!(Error::Authority))?;
        if req.run_id != run
            || req.executor != facts.backend
            || req.runtime_id != facts.runtime
            || facts.run["native_creation"]["request_sha256"] != req.identity(project)?
        {
            return Err(Error::Authority);
        }
        req.periodic_eval = None; // Independent runs must explicitly authorize their own budget.
        if changes
            .executor
            .as_ref()
            .is_some_and(|v| v != &req.executor)
            || changes
                .runtime_id
                .as_ref()
                .is_some_and(|v| v != &req.runtime_id)
            || changes.allocation.is_some()
            || changes.priority.is_some()
            || changes.command.is_some()
        {
            return Err(Error::Admission(native::Error(
                "Slurm continuation requires the original executor, runtime, scheduling and command",
            )));
        }
        let action = parent.plan["action_id"].as_str().ok_or(Error::Authority)?;
        if changes
            .parent_submission_id
            .as_deref()
            .is_some_and(|id| id != action)
        {
            return Err(Error::Conflict);
        }
        req.resources.gpus = changes.gpus.unwrap_or(req.resources.gpus);
        req.resources.cpus = changes.cpus.unwrap_or(req.resources.cpus);
        req.resources.memory_gb = changes.memory_gb.or(req.resources.memory_gb);
        req.walltime_seconds = changes.walltime_seconds.unwrap_or(req.walltime_seconds);
        req.retry_on_preempt = changes.retry_on_preempt.unwrap_or(req.retry_on_preempt);
        req.max_continuations = changes.max_continuations.unwrap_or(req.max_continuations);
        req.drain_grace_seconds = changes.drain_grace_seconds.or(req.drain_grace_seconds);
        req.stall_timeout_seconds = changes.stall_timeout_seconds.or(req.stall_timeout_seconds);
        req.min_gpus = changes.min_gpus.or(req.min_gpus);
        req.fallback_timeout_seconds = changes
            .fallback_timeout_seconds
            .or(req.fallback_timeout_seconds);
        req.target_gpus = changes.target_gpus.or(req.target_gpus);
        req.code_source_id = changes.code_source_id.or(req.code_source_id);
        req.env.extend(changes.env);
        crate::runs::continuation::apply_command_overrides(
            &mut req.command,
            &mut req.parameters,
            &changes.overrides,
        )
        .map_err(|message| Error::Admission(native::Error(message)))?;
        req.resume_state_from = Some(creation::StateSource {
            project: None,
            run_id: run.into(),
            attempt_id: binding.attempt_id.clone(),
        });
        req.resume_from =
            changes
                .checkpoint_id
                .map(|checkpoint_id| ml_exp_core::checkpoints::Reference {
                    run_id: run.into(),
                    attempt_id: String::new(),
                    checkpoint_id,
                });
        // State follows the current parent, but an earlier Attempt may own the checkpoint.
        // Freeze its registered owner before computing the continuation identity.
        self.resolve_checkpoint_owner(project, &mut req)?;
        if changes.new_wandb_run {
            let options = req.wandb.get_or_insert_with(Default::default);
            options.resume_from = None;
            options.fork_new_run = true;
        } else if facts.run["tracking_route"]["enabled"] == true
            && req
                .wandb
                .as_ref()
                .is_none_or(|w| w.enabled && !w.fork_new_run)
        {
            req.wandb.get_or_insert_with(Default::default).resume_from = Some(run.into());
        }
        req.run_id = match changes.new_run_id {
            Some(id) => id,
            None => {
                let digest = canonical::digest(&json!(["native-continuation.v1", project, req]))
                    .map_err(why!(Error::Authority))?;
                // Earlier servers used this name. A repeated request must find that Run.
                let earlier = format!("continue-{digest}");
                if root
                    .entry_exists(OsStr::new(&earlier))
                    .map_err(why!(Error::Authority))?
                {
                    earlier
                } else {
                    crate::runs::continuation::default_run_id(run, &digest)
                }
            }
        };
        req.validate(project)?;
        let backend = self.backends.get(&req.executor).ok_or(Error::Authority)?;
        let (most, size) = (&backend.profile, &req.resources);
        if size.gpus > most.max_gpus
            || size.cpus > most.max_cpus
            || size.memory_gb.is_some_and(|gb| gb > most.max_memory_gb)
            || req.walltime_seconds > most.max_walltime_seconds
        {
            return Err(Error::Admission(native::Error(
                "Slurm continuation is larger than the executor allows",
            )));
        }
        // Last, because a client asks before it stops the job, and a request that can never
        // be met must not cost that job.
        let refreshed = self.refresh_scheduler(action, now, &AtomicBool::new(false))?;
        let observed: ml_exp_core::slurm::StatusObservation =
            serde_json::from_value(refreshed["scheduler_observation"].clone())
                .map_err(why!(Error::Authority))?;
        if observed.retained_previous || !observed.status.state.is_terminal() {
            return Err(Error::NotTerminal);
        }
        guard
            .require_observed_live(project, run)
            .map_err(why!(Error::Authority))?;
        let hours =
            (f64::from(req.resources.gpus) * req.walltime_seconds as f64 / 36.0).ceil() / 100.0;
        let mut receipt = self.publish_run(project, req, now, Some(binding))?;
        receipt["max_gpu_hours"] = json!(hours);
        Ok(receipt)
    }

    pub(super) fn creation_root(&self, project: &str) -> Result<Directory> {
        let root = if let Some(directory) = self.creation_roots.get(project) {
            directory.clone()
        } else if self.run_creation_enabled {
            let found = self
                .settings
                .find_project(project)
                .filter(|p| p.discovery_enabled() && p.run_roots.len() == 1)
                .ok_or(Error::RunCreationDisabled)?;
            Directory::open(&found.run_roots[0], false).map_err(why!(Error::Authority))?
        } else {
            return Err(Error::RunCreationDisabled);
        };
        Ok(root)
    }

    pub fn create_run(&self, project: &str, request: Request, now: &str) -> Result<Value> {
        self.publish_run(project, request, now, None)
    }

    fn resolve_checkpoint_owner(&self, project: &str, request: &mut Request) -> Result<()> {
        if let Some(reference) = request.resume_from.as_mut() {
            reference
                .validate_received()
                .map_err(|_| Error::Admission(native::Error("checkpoint reference")))?;
            if !crate::checkpoints::resolve(&self.settings.registry_root, project, reference)
                .map_err(why!(Error::CheckpointConflict))?
            {
                return Err(Error::CheckpointMissing);
            }
        }
        Ok(())
    }
}

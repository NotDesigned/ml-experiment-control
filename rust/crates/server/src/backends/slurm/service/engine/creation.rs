//! Small effect shell: approved roots, source/profile observations, a single
//! immutable directory publication. Authorship decisions remain in pure core.
use super::*;
use ml_exp_core::first_submission::native::creation::{self, Request};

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
    pub fn supports_script_preparation(&self, executor: &str) -> bool {
        self.backends
            .get(executor)
            .is_some_and(|backend| backend.script_preparation)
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
        if parent.binding != *binding {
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
        let refreshed = self.refresh_scheduler(action, now, &AtomicBool::new(false))?;
        let observed: ml_exp_core::slurm::StatusObservation =
            serde_json::from_value(refreshed["scheduler_observation"].clone())
                .map_err(why!(Error::Authority))?;
        if observed.retained_previous || !observed.status.state.is_terminal() {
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

    /// Retry may append an Attempt to an existing discovered Run without enabling
    /// creation of a new Run.
    pub(super) fn retry_root(&self, project: &str) -> Result<Directory> {
        if let Some(directory) = self.creation_roots.get(project) {
            return Ok(directory.clone());
        }
        let found = self
            .settings
            .find_project(project)
            .filter(|p| p.discovery_enabled() && p.run_roots.len() == 1)
            .ok_or(Error::RunCreationDisabled)?;
        Directory::open(&found.run_roots[0], false).map_err(why!(Error::Authority))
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

    fn publish_run(
        &self,
        project: &str,
        mut request: Request,
        now: &str,
        parent: Option<&Binding>,
    ) -> Result<Value> {
        let _admission = crate::administration::authorship_guard(&self.settings.registry_root)
            .map_err(why!(Error::Authority))?;
        request.validate(project)?;
        // The Run freezes the reference with its Attempt, whether or not it was given.
        self.resolve_checkpoint_owner(project, &mut request)?;
        let root = self.creation_root(project)?;
        let _guard = self
            .fence
            .existing_observation_guard(project, &request.run_id)
            .map_err(why!(Error::Authority))?;
        let _lock = self.lock()?;
        // A concurrent retry must not change the source Attempt during publication.
        if let Some(binding) = parent {
            if self.facts(project, &binding.run_id)?.binding != *binding {
                return Err(Error::Conflict);
            }
        }
        self.validate_workspace(project, &request.run_id)?;
        let project_document = self
            .evidence
            .project(project, None)
            .map_err(why!(Error::Authority))?;
        let backend = self
            .backends
            .get(&request.executor)
            .ok_or(Error::Authority)?;
        if request.checkpoint_glob.is_some() {
            if !self.supports_scanning(backend) {
                return Err(Error::Admission(native::Error(
                    "checkpoint_glob requires enabled Slurm polling and a managed delivery worker",
                )));
            }
            if request.checkpoint_archive.unwrap_or_default()
                != native::creation::CheckpointArchiveMode::Off
                && !self.supports_archive_restore(backend)
            {
                return Err(Error::Admission(native::Error(
                    "Slurm checkpoint archiving requires object storage or explicit checkpoint_archive=off",
                )));
            }
        }
        if !backend.profile.kind.is_baremetal()
            && !backend.profile.launcher.is_apptainer()
            && !request.shared_data.is_empty()
        {
            return Err(Error::Admission(native::Error(
                "ht-run cannot enforce read-only shared_data mounts; choose another executor",
            )));
        }
        let runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
        if request.data_preparation.is_some() && !backend.script_preparation {
            return Err(Error::Configuration);
        }
        let source_id = if runtime.prebuilt {
            request
                .code_source_id
                .as_deref()
                .ok_or(Error::Admission(native::Error(
                    "prebuilt runtime requires code_source_id",
                )))?
        } else {
            runtime.source_id.as_str()
        };
        let source = self
            .sources
            .read(project, source_id)
            .map_err(why!(Error::Authority))?;
        let source_sha = canonical::protocol_identity(&source).map_err(why!(Error::Authority))?;
        let backend_sha = backend.fingerprint()?;
        let (checkpoint, archive) = if let Some(reference) = &request.resume_from {
            let src = self.resolve(project, &reference.run_id)?;
            let snapshot = self
                .evidence
                .snapshot_metadata(&src)
                .map_err(why!(Error::Authority))?;
            if ml_exp_core::records::RunKind::of(&snapshot.run.metadata)
                == ml_exp_core::records::RunKind::Cloud
            {
                if !self.supports_archive_restore(backend) {
                    return Err(Error::Admission(native::Error(
                        "Slurm checkpoint restore requires OSS and a configured delivery worker",
                    )));
                }
                let (doc, receipt) = self
                    .runtime_builder
                    .as_ref()
                    .ok_or(Error::Configuration)?
                    .archived_checkpoint(project, &request.executor, reference)?;
                (Some(doc), Some(receipt))
            } else {
                let document = self.checkpoints(
                    project,
                    &reference.run_id,
                    &reference.attempt_id,
                    Some(&reference.checkpoint_id),
                )?;
                let archive = if self.supports_archive_restore(backend) {
                    self.slurm_archive(&document)?
                } else {
                    None
                };
                (Some(document), archive)
            }
        } else {
            (None, None)
        };
        let discovery = self
            .evidence
            .discover(project)
            .map_err(why!(Error::Authority))?;
        let existing = discovery
            .runs
            .iter()
            .find(|run| run.reference.run_id == request.run_id);
        // A repeat keeps what the Run froze, even after an upgrade changed the worker.
        let (route, offer, project_cache, retention) = if let Some(existing) = existing {
            if existing.reference.root_index != 0
                || existing.reference.relative_components != [request.run_id.clone()]
            {
                return Err(Error::Conflict);
            }
            let published = root
                .child(OsStr::new(&request.run_id), false)
                .map_err(why!(Error::Authority))?;
            let manifest = read_json(&published, "manifest.json")?;
            let frozen = ml_exp_core::slurm::delivery::Frozen::from_document(&manifest)
                .map_err(why!(Error::Authority))?;
            (
                manifest.get("tracking_route").cloned(),
                frozen.map(|frozen| {
                    (
                        ml_exp_core::slurm::delivery::Settings { root: frozen.root },
                        frozen.worker_sha256,
                    )
                }),
                manifest["native_creation"].get("project_cache").cloned(),
                manifest["native_creation"].get("state_retention").cloned(),
            )
        } else {
            self.check_state_sources(project, &request)?;
            let resolved = crate::records::resolve_tracking_route(
                &self.settings.registry_root,
                &self.tracking,
                project,
                request.wandb.as_ref(),
                request.mlflow.as_ref(),
                |parent_run| {
                    root.entry_exists(OsStr::new(parent_run))
                        .ok()
                        .filter(|&found| found)
                        .and_then(|_| root.child(OsStr::new(parent_run), false).ok())
                        .and_then(|dir| read_json(&dir, "manifest.json").ok())
                },
            )
            .map_err(why!(Error::Authority))?
            .ok_or(Error::Admission(native::Error(
                "wandb resume_from target run has no enabled W&B tracking route",
            )))?;
            (
                Some(resolved),
                self.delivery_offer(backend),
                Some(json!(true)),
                super::retention::policy(&request),
            )
        };
        if let Some(code) = &request.code_source_id {
            // Over 64 MiB or 20,000 entries, it stays in the image, as on a cloud executor.
            self.sources.check_code(project, code).map_err(|error| {
                if error.code == "CODE_SOURCE_TOO_LARGE" {
                    Error::Admission(native::Error(
                        "the code source is over 64 MiB or 20,000 entries; keep it in the image",
                    ))
                } else {
                    crate::why::record(file!(), line!(), &error.code);
                    Error::Authority
                }
            })?;
        }
        let mut documents = creation::plan_with_archive(
            project,
            &request,
            &backend.profile,
            &runtime,
            creation::Authority {
                project_sha256: &project_document.raw_sha256,
                source_receipt_sha256: &source_sha,
                backend_config_sha256: &backend_sha,
                checkpoint: checkpoint.as_ref(),
                datasets: &request
                    .data
                    .iter()
                    .map(|input| {
                        self.dataset_state(project, &request.executor, &input.asset_id)?
                            .ready
                            .ok_or(Error::DatasetUnavailable)
                    })
                    .collect::<Result<Vec<_>>>()?,
                tracking_route: route.as_ref(),
                delivery: offer.as_ref().map(|(settings, worker)| creation::Delivery {
                    settings,
                    worker_sha256: worker,
                }),
            },
            now,
            archive.as_ref(),
        )?;
        if let Some(policy) = retention {
            documents.run["native_creation"]["state_retention"] = policy.clone();
            documents.attempt["native_creation"]["state_retention"] = policy;
        }
        if let Some(pc) = project_cache {
            documents.run["native_creation"]["project_cache"] = pc.clone();
            documents.attempt["native_creation"]["project_cache"] = pc;
        }
        if !request.shared_data.is_empty() {
            let resolved_shared: BTreeMap<String, String> = if existing.is_some() {
                let published = root
                    .child(OsStr::new(&request.run_id), false)
                    .map_err(why!(Error::Authority))?;
                let saved_manifest = read_json(&published, "manifest.json")?;
                let map: BTreeMap<String, String> = serde_json::from_value(
                    saved_manifest["native_creation"]["shared_datasets"].clone(),
                )
                .map_err(why!(Error::Authority))?;
                if map.len() != request.shared_data.len()
                    || request.shared_data.iter().any(|k| !map.contains_key(k))
                {
                    return Err(Error::Conflict);
                }
                map
            } else {
                let available =
                    self.merged_shared_datasets(&request.executor, &backend.shared_datasets);
                let mut map = BTreeMap::new();
                for wanted in &request.shared_data {
                    let found = available
                        .iter()
                        .find(|d| d.name == *wanted)
                        .ok_or(Error::DatasetUnavailable)?;
                    let clean_path = ml_exp_core::datasets::normalize_shared_path(&found.path)
                        .map_err(|_| Error::Configuration)?;
                    map.insert(wanted.clone(), clean_path);
                }
                map
            };
            documents.run["native_creation"]["shared_datasets"] = json!(resolved_shared);
            documents.attempt["native_creation"]["shared_datasets"] = json!(resolved_shared);
        }
        if let Some(existing) = existing {
            if existing.reference.root_index != 0
                || existing.reference.relative_components != [request.run_id.clone()]
            {
                return Err(Error::Conflict);
            }
            let published = root
                .child(OsStr::new(&request.run_id), false)
                .map_err(why!(Error::Authority))?;
            return creation_receipt(project, &request, &published, &documents, true);
        }
        if root
            .entry_exists(OsStr::new(&request.run_id))
            .map_err(why!(Error::Authority))?
        {
            return Err(Error::Conflict);
        }
        // The staging parent is outside discovery. The no-replace directory
        // rename publishes all manifests and states together or none of them.
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(why!(Error::Configuration))?;
        let stage = self
            .slots
            .create_new_child(OsStr::new(&format!(
                "run-{:032x}",
                u128::from_be_bytes(random)
            )))
            .map_err(why!(Error::Uncertain))?;
        let result = (|| {
            publish_json(&stage, "manifest.json", &documents.run)?;
            publish_json(&stage, "request.json", &documents.request)?;
            publish_json(&stage, "status.json", &documents.status)?;
            let attempts = stage
                .create_new_child(OsStr::new("attempts"))
                .map_err(why!(Error::Uncertain))?;
            let attempt = attempts
                .create_new_child(OsStr::new("attempt-001"))
                .map_err(why!(Error::Uncertain))?;
            publish_json(&attempt, "attempt.json", &documents.attempt)?;
            publish_json(&attempt, "status.json", &documents.status)?;
            self.validate_workspace(project, &request.run_id)?;
            self.evidence
                .project(project, Some(&project_document.raw_sha256))
                .map_err(why!(Error::Authority))?;
            if backend.fingerprint()? != backend_sha
                || self
                    .sources
                    .read(project, source_id)
                    .map_err(why!(Error::Authority))?
                    != source
            {
                return Err(Error::Authority);
            }
            self.reserve_local_inputs(&documents.attempt)?;
            let published = stage
                .publish_directory(&root, OsStr::new(&request.run_id))
                .map_err(why!(Error::Uncertain))?;
            self.validate_workspace(project, &request.run_id)
                .map_err(why!(Error::Uncertain))?;
            let reference = RunRef {
                project: project.into(),
                run_id: request.run_id.clone(),
                root_index: 0,
                relative_components: vec![request.run_id.clone()],
            };
            let snapshot = self
                .evidence
                .snapshot_metadata(&reference)
                .map_err(why!(Error::Uncertain))?;
            if snapshot.run.raw_sha256
                != helper::sha256_bytes(
                    &serde_json::to_vec(&documents.run).map_err(why!(Error::Configuration))?,
                )
                || snapshot.attempts.len() != 1
                || !snapshot.attempts[0].provenance.compared_fields_complete
            {
                return Err(Error::Uncertain);
            }
            creation_receipt(project, &request, &published, &documents, false)
        })();
        // A renamed stage is no longer at its staged name, so cleanup can never
        // follow the published destination after a post-rename error.
        if stage.still_at_staged_name().unwrap_or(false)
            && cleanup_stage(&self.slots, &stage).is_err()
        {
            return Err(Error::Uncertain);
        }
        result
    }
}
pub(super) fn publish_json(directory: &Directory, name: &str, value: &Value) -> Result<()> {
    directory
        .publish_new(
            OsStr::new(name),
            &serde_json::to_vec(value).map_err(why!(Error::Configuration))?,
        )
        .map_err(why!(Error::Uncertain))
}
pub(super) fn read_json(directory: &Directory, name: &str) -> Result<Value> {
    let bytes = directory
        .read_whole(OsStr::new(name))
        .map_err(why!(Error::Authority))?;
    let value = ml_exp_core::json::own_mapping(&bytes)
        .map(Value::Object)
        .map_err(why!(Error::Authority))?;
    // These files are our immutable publications. A semantic JSON match alone
    // cannot establish the original byte hash reported by the creation receipt.
    if serde_json::to_vec(&value).map_err(why!(Error::Authority))? != bytes {
        return Err(Error::Authority);
    }
    Ok(value)
}
fn creation_receipt(
    project: &str,
    request: &Request,
    directory: &Directory,
    expected: &creation::Documents,
    reused: bool,
) -> Result<Value> {
    let run = read_json(directory, "manifest.json")?;
    let attempts = directory
        .child(OsStr::new("attempts"), false)
        .map_err(why!(Error::Authority))?;
    let attempt_dir = attempts
        .child(OsStr::new("attempt-001"), false)
        .map_err(why!(Error::Authority))?;
    let attempt = read_json(&attempt_dir, "attempt.json")?;
    let original = read_json(directory, "request.json")?;
    if !creation::same_creation(expected, &run, &attempt, &original) {
        return Err(Error::Conflict);
    }
    creation::receipt(project, request, &run, &attempt, reused).map_err(Error::from)
}
fn cleanup_stage(parent: &Directory, stage: &Directory) -> Result<()> {
    if stage
        .entry_exists(OsStr::new("attempts"))
        .map_err(why!(Error::Authority))?
    {
        let attempts = stage
            .child(OsStr::new("attempts"), false)
            .map_err(why!(Error::Authority))?;
        if attempts
            .entry_exists(OsStr::new("attempt-001"))
            .map_err(why!(Error::Authority))?
        {
            let child = attempts
                .child(OsStr::new("attempt-001"), false)
                .map_err(why!(Error::Authority))?;
            clean_files(&child, &["attempt.json", "status.json"])?;
            attempts
                .remove_staged_empty_child(&child)
                .map_err(why!(Error::Authority))?;
        }
        stage
            .remove_staged_empty_child(&attempts)
            .map_err(why!(Error::Authority))?;
    }
    clean_files(stage, &["manifest.json", "request.json", "status.json"])?;
    parent
        .remove_staged_empty_child(stage)
        .map_err(why!(Error::Authority))
}
pub(super) fn clean_files(directory: &Directory, names: &[&str]) -> Result<()> {
    for name in names {
        if directory
            .entry_exists(OsStr::new(name))
            .map_err(why!(Error::Authority))?
        {
            directory
                .remove_staged_regular(OsStr::new(name))
                .map_err(why!(Error::Authority))?;
        }
    }
    Ok(())
}

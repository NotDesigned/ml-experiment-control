use super::*;
fn launch_error(error: ml_exp_core::cloud::Error) -> cloud::Error {
    if error.0 == "cloud package size" {
        cloud::Error {
            code: "LAUNCH_METADATA_TOO_LARGE".into(),
            http_status: Some(422),
            uncertain: false,
        }
    } else {
        cloud::Error::evidence()
    }
}
/// A planning refusal the caller can act on keeps its code. Anything else about the
/// frozen authority stays the generic evidence refusal.
fn planning_error(error: ml_exp_core::cloud::Error) -> cloud::Error {
    let code = match error.0 {
        ml_exp_core::datasets::ManifestsTooLarge::CAUSE => {
            return cloud::Error {
                code: "DATASET_MANIFESTS_TOO_LARGE".into(),
                http_status: Some(422),
                uncertain: false,
            };
        }
        "cloud checkpoint scope" => "CLOUD_CHECKPOINT_SCOPE_MISMATCH",
        "cloud restore evidence" => "CLOUD_CHECKPOINT_RESTORE_INVALID",
        "cloud dataset scope" => "CLOUD_DATASET_SCOPE_MISMATCH",
        _ => {
            crate::why::record(file!(), line!(), &error);
            return cloud::Error::evidence();
        }
    };
    crate::why::record(file!(), line!(), &error);
    cloud::Error {
        code: code.into(),
        http_status: Some(409),
        uncertain: false,
    }
}
/// A Run made on the retired SenseCore backend: readable from the registry, but the
/// service no longer acts on it.
pub(super) fn retired_backend() -> cloud::Error {
    cloud::Error {
        code: "BACKEND_RETIRED".into(),
        http_status: Some(410),
        uncertain: false,
    }
}

/// Restore an existing Run's frozen prebuilt Agent worker digest (and `default` flag if
/// offline/online status toggled it) onto a dynamically synthesized prebuilt `Runtime`.
/// Containerized Build runtimes (`!runtime.prebuilt`) are never modified, and real
/// identity drift (`runtime_id`, `image`, `source_id`, `name`, `worker_path`) still
/// fails `runtime_sha256` verification.
fn bind_frozen_prebuilt_runtime(runtime: &mut run::Runtime, existing_run: &Value) {
    if !runtime.prebuilt {
        return;
    }
    if let Some(frozen_worker) = existing_run["native_cloud"]["worker_sha256"].as_str() {
        if helper::valid_digest(frozen_worker) {
            runtime.worker_sha256 = frozen_worker.to_owned();
        }
    }
    let Some(expected_sha) = existing_run["native_creation"]["runtime_sha256"].as_str() else {
        return;
    };
    if canonical::digest(&json!(runtime)).ok().as_deref() == Some(expected_sha) {
        return;
    }
    let zero_worker = format!("sha256:{}", "0".repeat(64));
    for (worker_candidate, default_candidate) in [
        (runtime.worker_sha256.clone(), !runtime.default),
        (zero_worker.clone(), runtime.default),
        (zero_worker, !runtime.default),
    ] {
        let mut candidate = runtime.clone();
        candidate.worker_sha256 = worker_candidate;
        candidate.default = default_candidate;
        if canonical::digest(&json!(candidate)).ok().as_deref() == Some(expected_sha) {
            *runtime = candidate;
            return;
        }
    }
}
impl Service {
    /// The receipt an undelivered input will have: its import recipe, or else its
    /// verified upload, under this backend's data root. A missing input is evidence.
    pub(super) fn undelivered_receipt(
        &self,
        backend: &Backend,
        project: &str,
        executor: &str,
        asset: &str,
    ) -> cloud::Result<ml_exp_core::datasets::Receipt> {
        let definition = if let Some(recipe) = backend
            .definition
            .imports
            .iter()
            .find(|r| r.project == project && r.definition.asset_id() == asset)
        {
            recipe.definition.clone()
        } else {
            self.uploaded_data(project, executor, asset)?
                .ok_or_else(cloud::Error::evidence)?
        };
        Ok(ml_exp_core::datasets::Receipt {
            contract: ml_exp_core::datasets::CONTRACT.into(),
            project: project.into(),
            target: backend.definition.target()?,
            asset_id: asset.into(),
            definition,
            root: format!("{}/{project}/{asset}/tree", backend.definition.data_root()?),
        })
    }
    /// Only a SenseCore Run froze its own provider profile, chosen among spot clusters.
    /// That backend was removed, so such a Run can still be read from the registry but
    /// the service can no longer act on it.
    fn refuse_frozen_profile(&self, project: &str, run: &str) -> cloud::Result<()> {
        let root = self.authority(project, run)?;
        if root.entry_exists(OsStr::new(run)).map_err(io)?
            && read(
                &root.child(OsStr::new(run), false).map_err(io)?,
                "manifest.json",
            )?["native_cloud"]
                .get("profile")
                .is_some()
        {
            return Err(retired_backend());
        }
        Ok(())
    }
    pub(super) fn execution_adapter(
        &self,
        execution: &Execution,
    ) -> cloud::Result<Adapter<Shared>> {
        let request: run::Create = serde_json::from_value(read(
            &self
                .authority(&execution.job.project, &execution.job.run_id)?
                .child(OsStr::new(&execution.job.run_id), false)
                .map_err(io)?,
            "request.json",
        )?)
        .map_err(why!(cloud::Error::evidence()))?;
        let backend = self.backend(&execution.backend_id)?;
        self.refuse_frozen_profile(&execution.job.project, &request.run_id)?;
        let profile = backend.adapter.profile.clone();
        if profile.digest()? != execution.profile_sha256 {
            return Err(cloud::Error::evidence());
        }
        backend.adapter.with_profile_owned(profile)
    }
    /// The project lifecycle gate. An archived project takes no further effect.
    pub(super) fn require_active(&self, project: &str) -> cloud::Result<()> {
        if self
            .lifecycle
            .as_ref()
            .is_some_and(|l| !l.active_projects().is_ok_and(|p| p.contains(project)))
        {
            return Err(cloud::Error::evidence());
        }
        Ok(())
    }
    /// Fence and lifecycle at acquisition: the Run has no tombstone and its project
    /// is active. These stay enforced on every operation, unlike `check`.
    pub(super) fn require_live(&self, project: &str, run: &str) -> cloud::Result<()> {
        let _guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(cloud::Error::evidence()))?;
        self.require_active(project)
    }
    /// The same two gates under a guard already held across an effect.
    pub(super) fn still_live(
        &self,
        guard: &crate::deletion::Guard<'_>,
        project: &str,
        run: &str,
    ) -> cloud::Result<()> {
        guard
            .require_observed_live(project, run)
            .map_err(why!(cloud::Error::evidence()))?;
        self.require_active(project)
    }
    /// What a Run route confirms before it acts: this workspace, no tombstone, an
    /// active Project, and the one discovered root that holds a cloud Run.
    pub(crate) fn validate_run(&self, project: &str, run: &str) -> cloud::Result<()> {
        self.authority(project, run).map(|_| ())
    }
    pub(super) fn authority(&self, project: &str, run: &str) -> cloud::Result<Directory> {
        ml_exp_core::identity::validate_id(project)
            .and_then(|_| ml_exp_core::identity::validate_id(run))
            .map_err(why!(cloud::Error::configuration()))?;
        let (_, workspace) = read_config::workspace(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?;
        if workspace != self.workspace {
            return Err(cloud::Error::evidence());
        }
        self.require_live(project, run)?;
        let project = self
            .settings
            .find_project(project)
            .filter(|p| p.discovery_enabled() && p.run_roots.len() == 1)
            .ok_or_else(cloud::Error::configuration)?;
        Directory::open(&project.run_roots[0], false).map_err(io)
    }
    pub(super) fn project_hash(&self, project: &str) -> cloud::Result<String> {
        self.settings
            .open_store(self.fence.clone())
            .map_err(why!(cloud::Error::evidence()))?
            .project(project, None)
            .map(|p| p.raw_sha256)
            .map_err(why!(cloud::Error::evidence()))
    }
    /// The code must be there and small enough before anything is spent on it.
    pub(super) fn check_code(&self, project: &str, code: &str) -> cloud::Result<()> {
        self.sources.check_code(project, code).map_err(|error| {
            if error.code == "CODE_SOURCE_TOO_LARGE" {
                cloud::Error {
                    code: error.code.into(),
                    http_status: Some(422),
                    uncertain: false,
                }
            } else {
                crate::why::record(file!(), line!(), &error.code);
                cloud::Error::evidence()
            }
        })
    }
    /// A Runtime that bootstraps runs the current worker whatever it was built with.
    /// Prebuilt Agent runtimes execute on the Agent's own worker binary directly.
    pub(super) fn check_code_worker(
        &self,
        project: &str,
        runtime: &run::Runtime,
    ) -> cloud::Result<()> {
        if runtime.prebuilt {
            return Ok(());
        }
        if self.builds.as_ref().map(|b| &b.worker_sha256) != Some(&runtime.worker_sha256)
            && !self.runtime_bootstraps(project, &runtime.runtime_id)?
        {
            return Err(cloud::Error {
                code: "CODE_DELIVERY_WORKER_OUTDATED".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        Ok(())
    }
    // A mount (including --fork-state) uses the target's local state path.
    // Only a verified archive restore can cross a storage boundary. Recheck
    // when authoring, under the same lock as pinning the mounted source.
    pub(super) fn check_state_sources(
        &self,
        project: &str,
        request: &run::Create,
    ) -> cloud::Result<()> {
        if request.mount_runs.is_empty() && request.resume_state_from.is_none() {
            return Ok(());
        }
        let backend = self.backend(&request.executor)?;
        let target = backend.definition.target()?;
        let check = |owner: Option<&str>, run: &str, attempt: &str| -> cloud::Result<()> {
            let owner = owner.unwrap_or(project);
            let refused = || cloud::Error {
                code: "STATE_SOURCE_NOT_MOUNTABLE".into(),
                http_status: Some(422),
                uncertain: false,
            };
            let source = self
                .saved_attempt(owner, run, attempt)?
                .ok_or_else(refused)?;
            let context = self.checkpoint_context(&source)?;
            let expected = format!(
                "{}/{owner}/{run}/{attempt}/state",
                backend.definition.run_root
            );
            if context.storage_scope != target.storage_scope || context.state_root != expected {
                return Err(refused());
            }
            if matches!(
                self.purge_summary(&source)?["status"].as_str(),
                Some("PURGING" | "PURGED")
            ) {
                return Err(cloud::Error {
                    code: "STATE_SOURCE_PURGED".into(),
                    ..refused()
                });
            }
            Ok(())
        };
        for m in &request.mount_runs {
            check(m.project.as_deref(), &m.run_id, &m.attempt_id)?;
        }
        if let Some(src) = &request.resume_state_from {
            check(src.project.as_deref(), &src.run_id, &src.attempt_id)?;
        }
        Ok(())
    }
    pub(super) fn documents(
        &self,
        project: &str,
        request: &run::Create,
        route: &Value,
        now: &str,
    ) -> cloud::Result<creation::Documents> {
        let backend = self.backend(&request.executor)?;
        let mut runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
        self.refuse_frozen_profile(project, &request.run_id)?;
        let root = self.authority(project, &request.run_id)?;
        let existing = if root.entry_exists(OsStr::new(&request.run_id)).map_err(io)? {
            Some(read(
                &root.child(OsStr::new(&request.run_id), false).map_err(io)?,
                "manifest.json",
            )?)
        } else {
            None
        };
        if let Some(saved_run) = &existing {
            bind_frozen_prebuilt_runtime(&mut runtime, saved_run);
        }
        let profile = &backend.adapter.profile;
        let source_id = if runtime.prebuilt {
            request
                .code_source_id
                .as_deref()
                .ok_or_else(cloud::Error::configuration)?
        } else {
            runtime.source_id.as_str()
        };
        let source = self
            .sources
            .read(project, source_id)
            .map_err(why!(cloud::Error::evidence()))?;
        if let Some(code) = &request.code_source_id {
            self.check_code(project, code)?;
        }
        let target = backend.definition.target()?;
        let data_root = backend.definition.data_root()?;
        let datasets = request
            .data
            .iter()
            .map(|input| {
                if let Some(receipt) = backend
                    .definition
                    .datasets
                    .iter()
                    .find(|r| r.project == project && r.asset_id == input.asset_id)
                {
                    return Ok(receipt.clone());
                }
                if let Some(receipt) = self
                    .data_saved(project, &request.executor, &input.asset_id)?
                    .and_then(|saved| saved.state.ready)
                {
                    return Ok(receipt);
                }
                self.undelivered_receipt(&backend, project, &request.executor, &input.asset_id)
            })
            .collect::<cloud::Result<Vec<_>>>()?;
        let (checkpoint, checkpoint_source_scope) = if let Some(reference) = &request.resume_from {
            if let Some(saved_manifest) = &existing {
                let value = saved_manifest["native_checkpoint"].clone();
                if value.is_null() {
                    return Err(cloud::Error::evidence());
                }
                let cross_scope = if saved_manifest["native_cloud"]["checkpoint_archive"] == true {
                    match self.saved_attempt(project, &reference.run_id, &reference.attempt_id)? {
                        Some(prepared) if prepared.execution.backend_id != request.executor => {
                            let ctx = self.checkpoint_context(&prepared)?;
                            Some((ctx.storage_scope, ctx.state_root))
                        }
                        Some(_) => None,
                        None => ml_exp_core::checkpoints::validate_document(
                            &value,
                            None,
                            Some(&reference.checkpoint_id),
                        )
                        .ok()
                        .and_then(|(ctx, _)| {
                            (ctx.storage_scope != target.storage_scope)
                                .then_some((ctx.storage_scope, ctx.state_root))
                        }),
                    }
                } else {
                    None
                };
                (Some(value), cross_scope)
            } else {
                let (doc, scope) =
                    self.restore_reference_with_scope(project, &request.executor, reference)?;
                (Some(doc), scope)
            }
        } else {
            (None, None)
        };
        if existing.is_none() {
            self.check_state_sources(project, request)?;
        }
        let mut documents = run::documents(
            project,
            request,
            &runtime,
            run::Authority {
                project_sha256: &self.project_hash(project)?,
                source_receipt_sha256: &canonical::protocol_identity(&source)
                    .map_err(why!(cloud::Error::evidence()))?,
                profile_sha256: &profile.digest()?,
                tracking_route: route,
                target: &target,
                run_root: &backend.definition.run_root,
                data_root: &data_root,
                datasets: &datasets,
                checkpoint: checkpoint.as_ref(),
                checkpoint_source_scope: checkpoint_source_scope
                    .as_ref()
                    .map(|(s, r)| (s.as_str(), r.as_str())),
            },
            now,
        )
        .map_err(planning_error)?;
        let storage = backend.definition.storage_layout()?;
        // PAI prepares data inside the job. Only the retired SenseCore backend ran it in a
        // separate job before, but every Run keeps the field it was authored with.
        if request.data_preparation.is_some() {
            documents.run["native_cloud"]["data_preparation_before_job"] = json!(false);
            documents.attempt["native_cloud"]["data_preparation_before_job"] = json!(false);
        }
        // Authorship freezes this provisioning plan. A missing or conflicting plan
        // in an existing Run is evidence of a problem and is never repaired.
        if existing
            .as_ref()
            .is_some_and(|run| run["native_cloud"].get("storage") != Some(&json!(storage)))
        {
            return Err(cloud::Error::evidence());
        }
        documents.run["native_cloud"]["storage"] = json!(storage);
        documents.attempt["native_cloud"]["storage"] = json!(storage);
        // A Run keeps the worker it was created with, through every upgrade and retry. One
        // created without any, on an image that cannot bootstrap, stays without.
        let is_agent = backend.adapter.profile.is_agent();
        let worker = match &existing {
            Some(run) => run["native_cloud"].get("worker_sha256").cloned(),
            None if is_agent => Some(Value::from(
                self.builds
                    .as_ref()
                    .map(|b| b.worker_sha256.clone())
                    .unwrap_or_else(|| runtime.worker_sha256.clone()),
            )),
            None => self
                .worker_for_new_run(project, &request.runtime_id)?
                .map(Value::from),
        };
        // A new Run copies its checkpoints to the object store only with a worker that
        // declares it can, frozen with it, and an object store to copy to. Every later
        // Attempt keeps what the Run was created with.
        let archive = match &existing {
            Some(run) => run["native_cloud"].get("checkpoint_archive").cloned(),
            None if request.checkpoint_archive
                == Some(
                    ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::Off,
                ) =>
            {
                None
            }
            None if is_agent && self.has_artifacts() => Some(json!(true)),
            None => match worker.as_ref().and_then(Value::as_str) {
                Some(worker) if self.has_artifacts() && self.worker_can_archive(worker)? => {
                    Some(json!(true))
                }
                _ => None,
            },
        };
        if request.periodic_eval.is_some() && archive.as_ref() != Some(&Value::Bool(true)) {
            return Err(cloud::Error {
                code: "PERIODIC_EVAL_REQUIRES_CHECKPOINT_ARCHIVE".into(),
                http_status: Some(422),
                uncertain: false,
            });
        }
        // A Run that reads a generation in place must not read one whose Attempt's
        // state/ the platform purges once copied, nor one from a different executor
        // whose local filesystem is unreachable; it must copy via OSS archive as well.
        if let Some(reference) = &request.resume_from {
            let source_archived = self.checkpoint_source_archives(project, reference)?;
            // A Slurm source has no cloud slot and can only be read via OSS.
            let cross_executor = checkpoint_source_scope.is_some();
            if super::state_purge::resume_refused(
                existing.is_none(),
                archive.is_some(),
                source_archived || cross_executor,
            ) {
                return Err(cloud::Error {
                    code: "RESUME_FROM_ARCHIVED_CHECKPOINT_NEEDS_ARCHIVE".into(),
                    http_status: Some(409),
                    uncertain: false,
                });
            }
        }
        if let Some(worker) = worker {
            let project_cache = match &existing {
                Some(run) => run["native_cloud"].get("project_cache").cloned(),
                None => Some(json!(true)),
            };
            documents.run["native_cloud"]["worker_sha256"] = worker.clone();
            documents.attempt["native_cloud"]["worker_sha256"] = worker;
            if let Some(pc) = project_cache {
                documents.run["native_cloud"]["project_cache"] = pc.clone();
                documents.attempt["native_cloud"]["project_cache"] = pc;
            }
        }
        if let Some(archive) = archive {
            documents.run["native_cloud"]["checkpoint_archive"] = archive.clone();
            documents.attempt["native_cloud"]["checkpoint_archive"] = archive;
        }
        if !request.shared_data.is_empty() {
            let resolved_shared: BTreeMap<String, String> = if let Some(saved_shared) = existing
                .as_ref()
                .and_then(|run| run["native_cloud"].get("shared_datasets"))
            {
                let map: BTreeMap<String, String> = serde_json::from_value(saved_shared.clone())
                    .map_err(why!(cloud::Error::evidence()))?;
                if map.len() != request.shared_data.len()
                    || request.shared_data.iter().any(|k| !map.contains_key(k))
                {
                    return Err(cloud::Error::evidence());
                }
                map
            } else {
                let available = self.merged_shared_datasets(&request.executor);
                let mut map = BTreeMap::new();
                for wanted in &request.shared_data {
                    let found = available
                        .iter()
                        .find(|d| d.name == *wanted)
                        .ok_or_else(|| cloud::Error {
                            code: "SHARED_DATASET_NOT_FOUND".into(),
                            http_status: Some(409),
                            uncertain: false,
                        })?;
                    let clean_path = ml_exp_core::datasets::normalize_shared_path(&found.path)
                        .map_err(|_| cloud::Error::configuration())?;
                    map.insert(wanted.clone(), clean_path);
                }
                map
            };
            documents.run["native_cloud"]["shared_datasets"] = json!(resolved_shared);
            documents.attempt["native_cloud"]["shared_datasets"] = json!(resolved_shared);
        }
        let consumer_ref = format!("{project}/{}", request.run_id);
        for m in &request.mount_runs {
            let src_proj = m.project.as_deref().unwrap_or(project);
            self.pin_mounted_source(src_proj, &m.run_id, &m.attempt_id, &consumer_ref)?;
        }
        if let Some(src) = &request.resume_state_from {
            let src_proj = src.project.as_deref().unwrap_or(project);
            self.pin_mounted_source(src_proj, &src.run_id, &src.attempt_id, &consumer_ref)?;
        }
        Ok(documents)
    }
    /// Whether this stored worker build declares that it copies checkpoints.
    fn worker_can_archive(&self, worker: &str) -> cloud::Result<bool> {
        let mut bytes = Vec::new();
        self.stored_worker(worker)?
            .each_chunk(|chunk| {
                bytes.extend_from_slice(&chunk);
                Ok(())
            })
            .map_err(io)?;
        Ok(ml_exp_core::checkpoints::archive::declares_capability(
            &bytes,
        ))
    }
    /// Whether the Attempt a reference names belongs to a Run that copies checkpoints.
    fn checkpoint_source_archives(
        &self,
        project: &str,
        reference: &ml_exp_core::checkpoints::Reference,
    ) -> cloud::Result<bool> {
        Ok(self
            .saved_attempt(project, &reference.run_id, &reference.attempt_id)?
            .map(|prepared| prepared.execution.package())
            .transpose()
            .map_err(why!(cloud::Error::evidence()))?
            .is_some_and(|package| package.checkpoint_archive))
    }
    pub(super) fn current_execution(
        &self,
        project: &str,
        run_id: &str,
        attempt_id: &str,
        token: &str,
    ) -> cloud::Result<Execution> {
        self.current_execution_inner(project, run_id, attempt_id, token, true)
    }

    fn current_execution_inner(
        &self,
        project: &str,
        run_id: &str,
        attempt_id: &str,
        token: &str,
        enforce_storage_gate: bool,
    ) -> cloud::Result<Execution> {
        let root = self.authority(project, run_id)?;
        let directory = root.child(OsStr::new(run_id), false).map_err(io)?;
        let run = read(&directory, "manifest.json")?;
        let original = read(&directory, "request.json")?;
        let request: run::Create =
            serde_json::from_value(original.clone()).map_err(why!(cloud::Error::evidence()))?;
        let attempt = read(
            &directory
                .child(OsStr::new("attempts"), false)
                .map_err(io)?
                .child(OsStr::new(attempt_id), false)
                .map_err(io)?,
            "attempt.json",
        )?;
        let docs = self.documents(
            project,
            &request,
            &run["tracking_route"],
            run["created_at"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?,
        )?;
        let mut first = run.clone();
        first["attempt_id"] = json!("attempt-001");
        if !creation::same_creation(&docs, &run, &first, &original) {
            return Err(cloud::Error::evidence());
        }
        let backend = self.backend(&request.executor)?;
        // Pre-prepare storage health check: fail fast before consuming a launch
        // if a recent (< 30m) worker statvfs reports critically low free space.
        if enforce_storage_gate && !backend.adapter.profile.is_agent() {
            if let Some(storage) = self.latest_executor_fs_capacity(&request.executor) {
                const MIN_PREPARE_FREE_BYTES: u64 = 20 * 1024 * 1024 * 1024;
                if let Some(avail) = storage["fs_avail_bytes"].as_u64() {
                    if avail < MIN_PREPARE_FREE_BYTES {
                        let fresh = storage["observed_at"]
                            .as_str()
                            .and_then(|s| {
                                time::OffsetDateTime::parse(
                                    s,
                                    &time::format_description::well_known::Rfc3339,
                                )
                                .ok()
                            })
                            .is_some_and(|obs| {
                                (time::OffsetDateTime::now_utc() - obs)
                                    .whole_seconds()
                                    .abs()
                                    <= 1800
                            });
                        if fresh {
                            return Err(cloud::Error {
                                code: "CLOUD_STORAGE_LOW".into(),
                                http_status: Some(409),
                                uncertain: false,
                            });
                        }
                    }
                }
            }
        }
        let mut runtime = self.runtime(project, &request.executor, &request.runtime_id)?;
        bind_frozen_prebuilt_runtime(&mut runtime, &run);
        let binding = Binding {
            project: project.into(),
            run_id: run_id.into(),
            attempt_id: attempt_id.into(),
            project_sha256: self.project_hash(project)?,
            run_sha256: helper::sha256_bytes(&encode(&run)?),
            attempt_sha256: helper::sha256_bytes(&encode(&attempt)?),
            source_receipt_sha256: run["native_creation"]["source_receipt_sha256"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?
                .into(),
            backend_config_sha256: backend.adapter.profile.digest()?,
        };
        let channel = self
            .exchange
            .as_ref()
            .ok_or_else(cloud::Error::configuration)?
            .channel_for(&self.workspace, &binding, token)?;
        let mut execution = run::execution(
            &run,
            &attempt,
            binding,
            &runtime,
            &backend.definition.run_root,
            token,
            backend.definition.allocation,
            channel,
        )
        .map_err(launch_error)?;
        let raw_alloc = execution.allocation;
        // Explicit fallback allocation from a retry receipt (e.g. --allocation auto
        // stepping down from guaranteed to allow_idle after CheckSelfQuotaFailed).
        let has_pinned_fallback_alloc = attempt
            .get("native_cloud_retry")
            .and_then(|r| r.get("fallback_allocation"))
            .is_some();
        if let Some(fallback_alloc) = attempt
            .get("native_cloud_retry")
            .and_then(|r| r.get("fallback_allocation"))
            .and_then(|v| {
                serde_json::from_value::<ml_exp_core::cloud::pai::Allocation>(v.clone()).ok()
            })
        {
            execution.allocation = fallback_alloc;
        } else if !backend.adapter.profile.is_agent()
            && raw_alloc == ml_exp_core::cloud::pai::Allocation::Auto
        {
            // Upfront resolution using cached self-quota + idle-pool evidence when available:
            // if self guaranteed cap is already exhausted (or < requested GPUs) AND either
            // the cluster has idle GPUs or guaranteed can never satisfy the request, start
            // directly as allow_idle; otherwise start as guaranteed (observer falls back
            // automatically if PAI reports CheckSelfQuotaFailed / GuaranteedCheckSelfFail).
            let cap_file = format!("capacity-{}.json", request.executor);
            let use_idle_upfront = self
                .slots
                .entry_exists(OsStr::new(&cap_file))
                .ok()
                .filter(|&ok| ok)
                .and_then(|_| read(&self.slots, &cap_file).ok())
                .map(|doc| super::retry::should_use_allow_idle_upfront(&doc, execution.job.gpus))
                .unwrap_or(false);
            execution.allocation = if use_idle_upfront {
                ml_exp_core::cloud::pai::Allocation::AllowIdle
            } else {
                ml_exp_core::cloud::pai::Allocation::Guaranteed
            };
        }
        let mut package = execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        package.result_upload = self.objects.is_some();
        let mut materialized = std::collections::BTreeSet::new();
        for mount in &package.config.datasets {
            if let Some(receipt) = self
                .data_saved(project, &request.executor, &mount.receipt.asset_id)?
                .and_then(|s| s.state.ready)
            {
                if receipt != mount.receipt {
                    return Err(cloud::Error::evidence());
                }
                materialized.insert(mount.receipt.asset_id.clone());
            }
        }
        package.imports = backend
            .definition
            .imports
            .iter()
            .filter(|i| {
                i.project == project
                    && !materialized.contains(&i.definition.asset_id())
                    && package
                        .config
                        .datasets
                        .iter()
                        .any(|m| m.receipt.asset_id == i.definition.asset_id())
            })
            .cloned()
            .collect();
        for mount in &package.config.datasets {
            if !materialized.contains(&mount.receipt.asset_id)
                && !package
                    .imports
                    .iter()
                    .any(|i| i.definition.asset_id() == mount.receipt.asset_id)
                && self
                    .uploaded_data(project, &request.executor, &mount.receipt.asset_id)?
                    .is_some()
            {
                package.imports.push(ml_exp_core::datasets::import::Config {
                    root: backend.definition.data_root()?,
                    target: backend.definition.target()?,
                    project: project.into(),
                    definition: mount.receipt.definition.clone(),
                    source: ml_exp_core::datasets::import::Source::ExchangeParts {
                        channel: package.channel.clone(),
                    },
                    timeout_seconds: 3600,
                });
            }
        }
        let _ = has_pinned_fallback_alloc;
        execution.job.command = package
            .download_command(&runtime.worker_path)
            .map_err(launch_error)?;
        execution.launch_package = Box::new(package);
        Ok(execution)
    }
    /// The first-spend gate: the Attempt about to be spent still matches its frozen
    /// Run, source and profile. It runs before reuse and the claim,
    /// never afterwards, and before a retry publishes the Attempt that would be spent
    /// next. A running Attempt stays readable and cancellable after an edit; a drifted
    /// one that has not started stays unspendable, and the remedy is a new Run.
    pub(super) fn check(&self, prepared: &Prepared) -> cloud::Result<()> {
        let mut current = self.current_execution_inner(
            &prepared.execution.job.project,
            &prepared.execution.job.run_id,
            &prepared.execution.job.attempt_id,
            &prepared.execution.job.submission_token,
            false,
        )?;
        // The submitted command belongs to the saved Action. A change to the
        // service's public URL only affects future submissions; it cannot change
        // whether the original job's evidence is readable.
        current.job.command = prepared.execution.job.command.clone();
        current.launch_package = prepared.execution.launch_package.clone();
        // When the frozen Run/backend requested dynamic `Allocation::Auto` (with no pinned
        // `fallback_allocation` on the Attempt), `current_execution_inner` resolves `Auto`
        // against live `capacity-<executor>.json` into either `Guaranteed` or `AllowIdle`.
        // Quota fluctuations after preparation must never invalidate `check` with 409.
        if current.allocation != prepared.execution.allocation
            && matches!(
                prepared.execution.allocation,
                ml_exp_core::cloud::pai::Allocation::Guaranteed
                    | ml_exp_core::cloud::pai::Allocation::AllowIdle
            )
            && matches!(
                current.allocation,
                ml_exp_core::cloud::pai::Allocation::Guaranteed
                    | ml_exp_core::cloud::pai::Allocation::AllowIdle
            )
        {
            let b = &prepared.execution.binding;
            let root = self.authority(&b.project, &b.run_id)?;
            let dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
            let run_doc = read(&dir, "manifest.json")?;
            let att_doc = read(
                &dir.child(OsStr::new("attempts"), false)
                    .map_err(io)?
                    .child(OsStr::new(&b.attempt_id), false)
                    .map_err(io)?,
                "attempt.json",
            )?;
            let pinned_fb = att_doc
                .get("native_cloud_retry")
                .and_then(|r| r.get("fallback_allocation"))
                .is_some();
            let run_alloc = run_doc["native_cloud"]["scheduling"]["allocation"].as_str();
            let backend_auto = self
                .try_backend(&prepared.execution.backend_id)
                .is_some_and(|bk| {
                    bk.definition.allocation == ml_exp_core::cloud::pai::Allocation::Auto
                });
            if !pinned_fb && (run_alloc == Some("auto") || (run_alloc.is_none() && backend_auto)) {
                current.allocation = prepared.execution.allocation;
            }
        }
        if current != prepared.execution {
            return Err(cloud::Error::evidence());
        }
        action::validate(&prepared.plan, &prepared.execution)
            .map_err(why!(cloud::Error::evidence()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_core::cloud::launch;
    #[test]
    fn dataset_manifests_over_their_budget_are_a_typed_refusal_not_missing_evidence() {
        let refused = planning_error(ml_exp_core::cloud::Error(
            ml_exp_core::datasets::ManifestsTooLarge::CAUSE,
        ));
        assert_eq!(refused.code, "DATASET_MANIFESTS_TOO_LARGE");
        assert_eq!(refused.http_status, Some(422));
        assert!(!refused.uncertain);
        let public = crate::error::Error::from(refused);
        assert_eq!(
            (public.status, public.code),
            (422, "DATASET_MANIFESTS_TOO_LARGE")
        );
        assert_eq!(
            planning_error(ml_exp_core::cloud::Error("cloud dataset scope")).code,
            "CLOUD_DATASET_SCOPE_MISMATCH"
        );
        assert_eq!(
            planning_error(ml_exp_core::cloud::Error("cloud checkpoint scope")).code,
            "CLOUD_CHECKPOINT_SCOPE_MISMATCH"
        );
        assert_eq!(
            planning_error(ml_exp_core::cloud::Error(
                "cloud Run authority or unsupported input"
            ))
            .code,
            cloud::Error::evidence().code
        );
    }
    /// Request, manifest and receipt bounds keep an ordinary Run far below 8 MiB, so
    /// this compiles the oversized package directly rather than through a Run.
    #[test]
    fn a_package_over_its_download_budget_is_a_typed_refusal_not_missing_evidence() {
        let mut package = launch::compile(launch::Input {
            root: "/mnt/workspace/runs",
            project: "demo",
            run: "train",
            attempt: "attempt-001",
            workdir: "/workspace",
            argv: &["train".into()],
            timeout_seconds: 300,
            worker_sha256: &format!("sha256:{}", "a".repeat(64)),
            storage: launch::StorageLayout {
                mount: "/mnt/workspace".into(),
                runs: "/mnt/workspace/runs".into(),
                datasets: "/mnt/workspace/datasets".into(),
            },
            channel: ml_exp_core::cloud::exchange::Channel {
                url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
                token: "b".repeat(64),
            },
        })
        .unwrap();
        package.validate().unwrap();
        package.artifacts = Some(ml_exp_core::artifacts::publication::Policy {
            required_files: (0..20_000)
                .map(|i| format!("{}/{i:05}", "x".repeat(500)))
                .collect(),
        });
        assert!(
            serde_json::to_vec(&package).unwrap().len() > launch::MAX_PACKAGE_BYTES,
            "the fixture must exceed the budget"
        );
        let refused = launch_error(package.validate().unwrap_err());
        assert_eq!(refused.code, "LAUNCH_METADATA_TOO_LARGE");
        assert_eq!(refused.http_status, Some(422));
        assert!(!refused.uncertain);
        let command = package.download_command("/worker").err().unwrap();
        assert_eq!(launch_error(command).code, "LAUNCH_METADATA_TOO_LARGE");
        let public = crate::error::Error::from(refused);
        assert_eq!(
            (public.status, public.code),
            (422, "LAUNCH_METADATA_TOO_LARGE")
        );
        // Any other compile failure stays the generic evidence refusal.
        assert_eq!(
            launch_error(ml_exp_core::cloud::Error("cloud storage binding")).code,
            cloud::Error::evidence().code
        );
    }

    #[test]
    fn bind_frozen_prebuilt_runtime_preserves_existing_run_across_worker_upgrade_and_rejects_real_drift()
     {
        let old_worker = format!("sha256:{}", "1".repeat(64));
        let new_worker = format!("sha256:{}", "2".repeat(64));
        let authored = ml_exp_core::cloud::agent::prebuilt_runtime(
            "local-5090",
            "rgdn",
            Some(&old_worker),
            false,
        )
        .unwrap();
        let authored_sha = canonical::digest(&json!(authored)).unwrap();
        let existing_run = json!({
            "native_creation": {
                "runtime_sha256": authored_sha,
            },
            "native_cloud": {
                "worker_sha256": old_worker,
            }
        });

        // Upgrade `builds.worker_sha256` to `new_worker` and flip `default` -> restores exact authored Runtime!
        let mut upgraded = ml_exp_core::cloud::agent::prebuilt_runtime(
            "local-5090",
            "rgdn",
            Some(&new_worker),
            true,
        )
        .unwrap();
        assert_ne!(canonical::digest(&json!(upgraded)).unwrap(), authored_sha);
        bind_frozen_prebuilt_runtime(&mut upgraded, &existing_run);
        assert_eq!(json!(upgraded), json!(authored));
        assert_eq!(canonical::digest(&json!(upgraded)).unwrap(), authored_sha);

        // Real runtime drift (different runtime name/image) is never masked!
        let mut wrong_rt = ml_exp_core::cloud::agent::prebuilt_runtime(
            "local-5090",
            "host",
            Some(&new_worker),
            true,
        )
        .unwrap();
        bind_frozen_prebuilt_runtime(&mut wrong_rt, &existing_run);
        assert_ne!(canonical::digest(&json!(wrong_rt)).unwrap(), authored_sha);
    }
}

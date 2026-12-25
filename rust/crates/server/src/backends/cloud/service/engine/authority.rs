use super::*;

mod current;
mod documents;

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
        run::DEVICE_ENVIRONMENT => {
            return cloud::Error {
                code: "DEVICE_ENVIRONMENT_RESERVED".into(),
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
        self.timed(backend.adapter.with_profile_owned(profile)?, &execution.job)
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
}

#[cfg(test)]
mod tests;

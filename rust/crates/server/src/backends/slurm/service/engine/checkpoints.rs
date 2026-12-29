//! Exact remote verification and metadata-only registration. Checkpoint payloads
//! stay on the backend. Local GET never hashes or downloads remote files.
use super::*;
use crate::backends::slurm::call;
use ml_exp_core::checkpoints::{self, Context};

impl crate::checkpoints::RegistrationSource for Service {
    fn registration(&self, project: &str, reference: &checkpoints::Reference) -> Option<Value> {
        self.checkpoints(
            project,
            &reference.run_id,
            &reference.attempt_id,
            Some(&reference.checkpoint_id),
        )
        .ok()
    }
}

impl Service {
    /// Include settled and historical Attempts, even when no retention policy was frozen.
    pub(crate) fn collect_storage(
        &self,
        project_filter: Option<&str>,
        live_only: bool,
        inventory: &mut crate::storage_http::Inventory,
    ) -> Result<()> {
        let registry = crate::checkpoints::Store::open_existing(&self.settings.registry_root).ok();
        let active = self
            .lifecycle
            .as_ref()
            .map(|service| service.active_projects())
            .transpose()
            .map_err(why!(Error::Authority))?;
        for project in self
            .settings
            .known_projects()
            .map_err(why!(Error::Authority))?
        {
            if !project.discovery_enabled()
                || project_filter.is_some_and(|filter| project.project != filter)
                || active
                    .as_ref()
                    .is_some_and(|set| !set.contains(&project.project))
            {
                continue;
            }
            let Ok(discovery) = self.evidence.discover(&project.project) else {
                inventory.incomplete = true;
                continue;
            };
            for run in discovery.runs {
                if run.kind != ml_exp_core::records::RunKind::Slurm {
                    continue;
                }
                let id = &run.reference.run_id;
                let _guard = match self.fence.existing_observation_guard(&project.project, id) {
                    Ok(guard) => guard,
                    Err(crate::deletion::Error::Deleted) => continue,
                    Err(_) => {
                        inventory.incomplete = true;
                        continue;
                    }
                };
                let Ok(snapshot) = self.evidence.snapshot_metadata(&run.reference) else {
                    inventory.incomplete = true;
                    continue;
                };
                if snapshot.project != project.project || snapshot.run_id != *id {
                    return Err(Error::Authority);
                }
                for attempt in snapshot.attempts {
                    match self.storage_row(
                        &project.project,
                        id,
                        &attempt.attempt_id,
                        &attempt.manifest.raw_sha256,
                        registry.as_ref(),
                        live_only,
                    ) {
                        Ok(Some(row)) => inventory.push(row, live_only),
                        Ok(None) => {}
                        Err(_) => inventory.incomplete = true,
                    }
                }
            }
        }
        Ok(())
    }

    fn storage_row(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        attempt_sha256: &str,
        registry: Option<&crate::checkpoints::Store>,
        live_only: bool,
    ) -> Result<Option<Value>> {
        let Some(p) = self.saved_attempt(project, run, attempt)? else {
            return Ok(None);
        };
        if p.binding.attempt_sha256 != attempt_sha256 {
            return Err(Error::Authority);
        }
        let cancelled = self
            .cancellation_state(&p)?
            .filter(|c| c.termination_verified)
            .and_then(|c| c.observation);
        let scheduler = match cancelled {
            Some(observation) => Some(observation),
            None => self.scheduler_observation(&p)?.map(|s| s.observation),
        };
        let run_state = match scheduler {
            Some(observation) => Some(observation.status.state),
            None => {
                let action = self.row_action(&p, None)?;
                let execution = &action["execution"];
                if execution["status"] == "VERIFIED" {
                    let result = &execution["result"];
                    let status: ml_exp_core::slurm::JobStatus =
                        serde_json::from_value(result["observation"]["status"].clone())
                            .map_err(why!(Error::Authority))?;
                    status.validate().map_err(why!(Error::Authority))?;
                    let intent = p.request.intent();
                    if result["submission"]["backend_job_id"] != status.job_id.as_str()
                        || status.scheduler_name != intent.scheduler_name
                        || status.ssh_alias != intent.target.backend_id
                    {
                        return Err(Error::Authority);
                    }
                    Some(status.state)
                } else {
                    None
                }
            }
        };
        let mut row = self.storage_retention(&p, run_state)?;
        row["backend_kind"] = json!("slurm");
        row["project"] = json!(project);
        row["run_id"] = json!(run);
        row["attempt_id"] = json!(attempt);
        row["executor"] = json!(
            p.plan["preflight_summary"]["backend"]
                .as_str()
                .ok_or(Error::Authority)?
        );
        let purged = row["state_storage"] == "PURGED";
        if purged && live_only {
            return Ok(Some(row));
        }
        let worker = if purged {
            None
        } else {
            self.observation(&p)?.map(|saved| saved.evidence.worker)
        };
        row["state_bytes"] = json!(worker.as_ref().and_then(|w| w.state_bytes));
        row["state_files"] = json!(worker.as_ref().and_then(|w| w.state_files));
        row["worker_phase"] = json!(worker.as_ref().map(|w| &w.phase));
        row["verified_archive_bytes"] = json!(registry.and_then(|store| {
            let context = self.checkpoint_context(&p).ok()?;
            if context.project != project || context.run_id != run || context.attempt_id != attempt
            {
                return None;
            }
            store.verified_archive_bytes(&context).ok().flatten()
        }));
        Ok(Some(row))
    }

    pub(super) fn checkpoint_context(&self, prepared: &Prepared) -> Result<Context> {
        let (manifest, _) = prepared
            .request
            .prepared_content()
            .ok_or(Error::Authority)?;
        ml_exp_core::slurm::staging::checkpoint_context(
            prepared.request.intent(),
            manifest.as_bytes(),
        )
        .map_err(why!(Error::CheckpointConflict))
    }
    pub fn checkpoints(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        id: Option<&str>,
    ) -> Result<Value> {
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or(Error::Missing)?;
        self.require_live(project, run)?;
        if prepared.binding.attempt_id != attempt {
            return Err(Error::CheckpointMissing);
        }
        let context = self.checkpoint_context(&prepared)?;
        let store = crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .map_err(why!(Error::CheckpointConflict))?;
        match id {
            Some(id) => match store
                .read(&context, id)
                .map_err(why!(Error::CheckpointConflict))?
            {
                Some(document) => Ok(document),
                None => self
                    .state_files_download(&prepared, id)?
                    .ok_or(Error::CheckpointMissing),
            },
            None => {
                let rows = store
                    .list_archived(&context)
                    .map_err(why!(Error::CheckpointConflict))?;
                let archives = rows
                    .iter()
                    .filter_map(|(_, r)| r.as_ref().map(|v| (v.checkpoint_id.clone(), json!(v))))
                    .collect::<serde_json::Map<_, _>>();
                let retention = self.retention_view(&prepared, rows.len(), archives.len())?;
                let mut value = json!({"project":project,"run_id":run,"attempt_id":attempt,"checkpoints":rows.into_iter().map(|(d,_)|d).collect::<Vec<_>>(),"archives":archives});
                if let Some(state) = retention {
                    value["state_purge"] = state;
                }
                if let Some(status) = self.checkpoint_status(&prepared)? {
                    value["checkpoint_sync"] = status
                }
                Ok(value)
            }
        }
    }
    /// The Run's checkpoints: those of its current Attempt, or the one checkpoint `id`
    /// of whichever Attempt registered it. The answer names that Attempt.
    pub fn run_checkpoints(&self, project: &str, run: &str, id: Option<&str>) -> Result<Value> {
        let attempt = match id {
            None => {
                self.saved(project, run)?
                    .ok_or(Error::Missing)?
                    .binding
                    .attempt_id
            }
            Some(id) => {
                let mut reference = checkpoints::Reference {
                    run_id: run.into(),
                    attempt_id: String::new(),
                    checkpoint_id: id.into(),
                };
                if !crate::checkpoints::resolve(
                    &self.settings.registry_root,
                    project,
                    &mut reference,
                )
                .map_err(why!(Error::CheckpointConflict))?
                {
                    // No registry lists the copy of an Attempt's other files.
                    let current = self.saved(project, run)?.ok_or(Error::CheckpointMissing)?;
                    reference.attempt_id = current.binding.attempt_id;
                }
                reference.attempt_id
            }
        };
        self.checkpoints(project, run, &attempt, id)
    }
    pub(super) fn slurm_archive(
        &self,
        document: &Value,
    ) -> Result<Option<checkpoints::archive::Receipt>> {
        let (context, _) = checkpoints::validate_document(document, None, None)
            .map_err(|_| Error::CheckpointConflict)?;
        let id = document["checkpoint_id"]
            .as_str()
            .ok_or(Error::CheckpointConflict)?;
        let (current, receipt) =
            crate::checkpoints::Store::open_existing(&self.settings.registry_root)
                .and_then(|s| s.archived(&context, id))
                .map_err(|_| Error::CheckpointConflict)?
                .ok_or(Error::CheckpointMissing)?;
        if current != *document {
            return Err(Error::CheckpointConflict);
        }
        Ok(receipt)
    }

    pub fn refresh_checkpoint(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        let _lock = self.lock()?;
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let snapshot = self.actions.observe(action)?;
        if snapshot["execution"]["status"] != "VERIFIED" {
            return Err(Error::Conflict);
        }
        let job = snapshot["execution"]["result"]["submission"]["backend_job_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        let request =
            helper::Request::observe_checkpoint(prepared.request.intent().clone(), job.into())
                .map_err(why!(Error::Authority))?;
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == request.intent().target)
            .ok_or(Error::Authority)?;
        let outcome =
            call(&backend.ssh, &request, cancelled).map_err(why!(Error::CheckpointUnavailable))?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let reply = outcome.reply().ok_or(Error::CheckpointUnavailable)?;
        let helper::ReplyOutcome::CheckpointObserved { document } = reply.outcome else {
            return Err(Error::CheckpointUnavailable);
        };
        let context = self.checkpoint_context(&prepared)?;
        let (_, manifest) = checkpoints::validate_document(&document, Some(&context), None)
            .map_err(why!(Error::CheckpointConflict))?;
        let ready = json!({"step":manifest.step,"files":document["files"]});
        let store = crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .map_err(why!(Error::CheckpointConflict))?;
        let registered = store
            .register(&context, &ready, now)
            .map_err(why!(Error::CheckpointConflict))?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        Ok(
            json!({"submission_id":action,"checkpoint":registered,"scheduler_mutation_performed":false}),
        )
    }
}

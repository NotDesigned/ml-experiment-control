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

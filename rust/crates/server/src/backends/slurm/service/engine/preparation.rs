//! Bounded immutable preparation slots and at-most-once admission publication.
use super::*;

/// How long a call waits for the service lock.
pub(super) const LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(25);
/// How long a read that somebody asked for waits for its gateway. It holds the service lock,
/// so it ends before the calls for the other clusters give up.
pub(super) const READ_WAIT: std::time::Duration = std::time::Duration::from_secs(20);

impl Service {
    pub fn submissions_for_attempt(
        &self,
        project: &str,
        run: &str,
        attempt: Option<&str>,
    ) -> Result<Vec<Value>> {
        let _guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(Error::Authority))?;
        let saved = match attempt {
            Some(id) => self.saved_attempt(project, run, id)?,
            None => self.saved(project, run)?,
        };
        Ok(saved.into_iter().map(|p|json!({"project":project,"run_id":run,"attempt_id":p.binding.attempt_id,"submission_id":p.plan["action_id"]})).collect())
    }
    pub(super) fn lock(&self) -> Result<FileLock> {
        self.lock_cancellable(LOCK, false, None)
    }
    pub(super) fn lock_cancellable(
        &self,
        name: &str,
        create: bool,
        cancelled: Option<&AtomicBool>,
    ) -> Result<FileLock> {
        self.directory
            .lock(
                OsStr::new(name),
                LockOptions {
                    create,
                    wait: ml_exp_io::directory::Wait::Until {
                        deadline: std::time::Instant::now() + self.lock_wait,
                        cancelled,
                    },
                    ..Default::default()
                },
            )
            .map_err(why_lock!(Error::Busy, Error::Authority))
    }
    #[cfg(test)]
    pub(crate) fn with_lock_wait(mut self, wait: std::time::Duration) -> Self {
        self.lock_wait = wait;
        self
    }
    pub(super) fn slot_name(project: &str, run: &str, attempt: &str) -> Result<String> {
        Ok(format!(
            "{}.json",
            native::attempt_slot(project, run, attempt)?
        ))
    }
    pub(super) fn saved(&self, project: &str, run: &str) -> Result<Option<Prepared>> {
        // A Run with no slot was not created here; do not impose native admission
        // while serving unrelated approved read-only Runs.
        let original = Self::slot_name(project, run, "attempt-001")?;
        if !self
            .slots
            .entry_exists(OsStr::new(&original))
            .map_err(why!(Error::Authority))?
        {
            return Ok(None);
        }
        let reference = self.resolve(project, run)?;
        let snapshot = self
            .evidence
            .snapshot_metadata(&reference)
            .map_err(why!(Error::Authority))?;
        let attempt = snapshot
            .current_attempt_id
            .as_deref()
            .ok_or(Error::Authority)?;
        self.saved_attempt(project, run, attempt)
    }
    pub(super) fn saved_attempt(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
    ) -> Result<Option<Prepared>> {
        let name = Self::slot_name(project, run, attempt)?;
        match self
            .slots
            .regular_identity(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            None => return Ok(None),
            Some(identity)
                if identity.is_private_for(effective_uid()) && identity.mode & 0o077 == 0 => {}
            Some(_) => return Err(Error::Authority),
        }
        let value: Prepared = serde_json::from_slice(
            &self
                .slots
                .read_whole(OsStr::new(&name))
                .map_err(why!(Error::Authority))?,
        )
        .map_err(why!(Error::Authority))?;
        value.validate()?;
        if value.binding.project != project
            || value.binding.run_id != run
            || value.binding.attempt_id != attempt
        {
            return Err(Error::Authority);
        }
        Ok(Some(value))
    }
    /// A single immutable slot per Run survives response loss and restart.
    /// Token generation occurs only after proving the slot does not exist.
    pub fn prepare(
        &self,
        project: &str,
        run: &str,
        approval: Approval,
        context: Context<'_>,
    ) -> Result<Value> {
        let _guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(Error::Authority))?;
        let _lock = self.lock()?;
        let facts = self.facts(project, run)?;
        let backend = &self.backends[&facts.backend];
        let definition = native::definition(
            &facts.run,
            &facts.attempt,
            &facts.binding,
            &backend.profile,
            &self.runtime(&facts.binding.project, &facts.backend, &facts.runtime)?,
            &approval,
        )?;
        let reused;
        let prepared = if let Some(saved) = self.saved(project, run)? {
            reused = true;
            if saved.definition_sha256 != definition || saved.binding != facts.binding {
                return Err(Error::Conflict);
            }
            saved
        } else {
            reused = false;
            if facts.scheduler_state != "NOT_SUBMITTED" || facts.submitted {
                return Err(Error::Authority);
            }
            let scope = ml_exp_core::operations::Scope {
                project: project.into(),
                scope_type: ml_exp_core::operations::ScopeType::Run,
                object_id: run.into(),
            };
            if facts.binding.attempt_id == "attempt-001"
                && self.actions.has_scope_history(&scope)?
            {
                return Err(Error::Conflict);
            }
            let mut token = [0u8; 16];
            getrandom::fill(&mut token).map_err(why!(Error::Configuration))?;
            let token = format!("{:032x}", u128::from_be_bytes(token));
            let prepared = native::prepare(
                &facts.run,
                &facts.attempt,
                facts.binding.clone(),
                &backend.profile,
                &self.runtime(&facts.binding.project, &facts.backend, &facts.runtime)?,
                approval,
                &token,
                context.now,
                context.expires,
            )?;
            let bytes = serde_json::to_vec(&prepared).map_err(why!(Error::Configuration))?;
            self.slots
                .publish_new(
                    OsStr::new(&Self::slot_name(project, run, &facts.binding.attempt_id)?),
                    &bytes,
                )
                .map_err(why!(Error::Uncertain))?;
            prepared
        };
        self.check(&prepared)?;
        let snapshot =
            self.actions
                .save_plan(&prepared.plan, context.now, context.transition_id)?;
        self.actions.bind_slurm_request(
            snapshot["action_id"].as_str().ok_or(Error::Authority)?,
            &prepared.request,
        )?;
        let mut view = self.public(snapshot, context.now)?;
        if facts
            .attempt
            .get(ml_exp_core::slurm::staging::ARCHIVE)
            .is_some()
        {
            view["oss_checkpoint_restore"] = json!(true);
        }
        view["reused"] = json!(reused);
        Ok(view)
    }
}

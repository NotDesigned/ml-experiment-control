//! Canonical observation ingress stays independent from optional publication.
use super::*;
impl Service {
    pub(super) fn ended_attempt(&self, facts: &Facts) -> Result<Prepared> {
        let binding = &facts.binding;
        let prepared = self
            .saved_attempt(&binding.project, &binding.run_id, &binding.attempt_id)?
            .ok_or(Error::Missing)?;
        if prepared.binding != *binding {
            return Err(Error::ObservationConflict);
        }
        if !matches!(
            facts.scheduler_state.as_str(),
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
        ) || !self
            .recorded_lifecycle(&prepared)
            .as_ref()
            .is_some_and(ml_exp_core::records::ended)
        {
            return Err(Error::DerivedRunNotEnded);
        }
        Ok(prepared)
    }

    pub(crate) fn append_derived(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        sha256: &str,
        bytes: &[u8],
        now: &str,
    ) -> std::result::Result<Value, crate::error::Error> {
        use crate::error::error;
        use ml_exp_core::records::DerivedRefusal;
        if !self.enabled {
            return Err(Error::Disabled.into());
        }
        let facts = self.facts_for(project, run, Some(attempt))?;
        let prepared = self.ended_attempt(&facts)?;
        let records = self.journal(&prepared)?;
        let live = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(Error::Authority))?;
        self.still_live(&live, project, run)?;
        let guard = records
            .guard(project, run)
            .map_err(why!(Error::Authority))?;
        let binding = records
            .binding(&guard)
            .map_err(why!(Error::Authority))?
            .ok_or(Error::Authority)?;
        let observations = ml_exp_core::records::derived_observations(bytes, &binding["config"])
            .map_err(|refusal| match refusal {
                DerivedRefusal::TooLarge => {
                    error(413, "DERIVED_BATCH_TOO_LARGE", "derived batch too large")
                }
                DerivedRefusal::Invalid => {
                    error(422, "DERIVED_METRICS_INVALID", "invalid derived metrics")
                }
            })?;
        let scope = ml_exp_core::records::Scope::new(project, run, attempt)
            .encoded()
            .map_err(why!(Error::Authority))?;
        let batch = records
            .append_derived(&guard, &scope, sha256, now, &observations)
            .map_err(|cause| match cause {
                crate::records::Error::NotEnded | crate::records::Error::Scope => {
                    crate::error::Error::from(Error::DerivedRunNotEnded)
                }
                crate::records::Error::DerivedNameConflict => error(
                    409,
                    "DERIVED_METRIC_NAME_CONFLICT",
                    "metric conflicts with training",
                ),
                _ => crate::error::Error::from(Error::ObservationConflict),
            })?;
        let status = records
            .scope_status(&guard, &scope)
            .map_err(why!(Error::Authority))?
            .ok_or(Error::Authority)?;
        Ok(
            json!({"project":project,"run_id":run,"attempt_id":attempt,"batch":batch.document(),
            "wandb":{"enabled":binding["route"]["enabled"],"wandb_id":status["wandb_id"]},
            "training_records_changed":false,"result_archive_changed":false}),
        )
    }

    pub(super) fn journal_terminal_recorded(&self, prepared: &Prepared) -> bool {
        self.recorded_lifecycle(prepared)
            .is_some_and(|value| value["phase"] == "METRICS_DRAINED")
    }

    fn recorded_lifecycle(&self, prepared: &Prepared) -> Option<Value> {
        let store = crate::records::Store::read_only(&self.settings.registry_root);
        let guard = store
            .guard(&prepared.binding.project, &prepared.binding.run_id)
            .ok()?;
        let scope = ml_exp_core::records::Scope::new(
            &prepared.binding.project,
            &prepared.binding.run_id,
            &prepared.binding.attempt_id,
        )
        .encoded()
        .ok()?;
        store.latest_lifecycle(&guard, &scope).ok()
    }

    #[cfg(test)]
    pub(crate) fn seed_lifecycle(&self, prepared: &Prepared, data: Value) {
        self.journal_lifecycle(prepared, data).unwrap();
    }
    pub(super) fn journal_training_end(
        &self,
        prepared: &Prepared,
        receipt: &ml_exp_core::managed::evidence::Receipt,
    ) -> Result<()> {
        self.journal_lifecycle(
            prepared,
            json!({"phase":"METRICS_DRAINED","state":match receipt.training {
            ml_exp_core::managed::evidence::Training::Completed => "SUCCEEDED",
            ml_exp_core::managed::evidence::Training::Cancelled => "CANCELLED",
            ml_exp_core::managed::evidence::Training::TimedOut => "TIMEOUT",
            ml_exp_core::managed::evidence::Training::Failed => "FAILED",
            ml_exp_core::managed::evidence::Training::Unknown => "UNKNOWN",
        },"exit_code":receipt.process.exit_code}),
        )
    }
    pub fn tracking_status(&self, project: &str, run: &str) -> Result<Value> {
        self.validate_workspace(project, run)?;
        let facts = self.facts(project, run)?;
        let route = facts
            .run
            .get("tracking_route")
            .cloned()
            .unwrap_or_else(|| json!({"enabled":false,"reason":"NATIVE_LOCAL_ONLY"}));
        let root =
            Directory::open(&self.settings.registry_root, false).map_err(why!(Error::Authority))?;
        if !root
            .entry_exists(OsStr::new("tracking"))
            .map_err(why!(Error::Authority))?
        {
            return Ok(
                json!({"project":project,"run_id":run,"wandb":route,"scopes":[],"status":"NOT_STARTED"}),
            );
        }
        let store = crate::records::Store::read_only(&self.settings.registry_root);
        let guard = store.guard(project, run).map_err(why!(Error::Authority))?;
        let binding = store.binding(&guard).map_err(why!(Error::Authority))?;
        let snapshot = self
            .evidence
            .snapshot_metadata(&facts.reference)
            .map_err(why!(Error::Authority))?;
        if let Some(binding) = &binding {
            if !crate::api::journal_binding_matches(&snapshot, Some(binding)) {
                return Err(Error::ObservationConflict);
            }
        }
        let mut scopes = store
            .tracking_scopes(&guard)
            .map_err(why!(Error::Authority))?;
        let frozen = binding
            .as_ref()
            .map(|b| b["route"].clone())
            .unwrap_or(route);
        for scope in &mut scopes {
            scope["pending"] = json!(
                scope["total"].as_i64().ok_or(Error::Authority)?
                    - scope["confirmed"].as_i64().ok_or(Error::Authority)?
            );
            if frozen["enabled"] == true {
                scope["url"] = json!(format!(
                    "https://wandb.ai/{}/{}/runs/{}",
                    frozen["entity"].as_str().ok_or(Error::Authority)?,
                    frozen["project"].as_str().ok_or(Error::Authority)?,
                    scope["wandb_id"].as_str().ok_or(Error::Authority)?
                ));
            }
        }
        Ok(
            json!({"project":project,"run_id":run,"wandb":frozen,"scopes":scopes,"source":"local-canonical-journal","cloud_query_performed":false}),
        )
    }
    pub fn publisher_store(&self) -> Result<crate::records::Store> {
        crate::records::Store::open(&self.settings.registry_root, &self.workspace)
            .map_err(why!(Error::ObservationConflict))
    }
    pub fn tracking_journal(&self, project: &str, run: &str) -> Result<crate::records::Store> {
        self.validate_workspace(project, run)?;
        self.journal(&self.saved(project, run)?.ok_or(Error::Missing)?)
    }
    pub fn publisher_leader(&self) -> Result<FileLock> {
        self.directory
            .lock(
                OsStr::new(".publisher.lock"),
                LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .map_err(why_lock!(Error::Busy, Error::Authority))
    }
    pub(super) fn journal(&self, prepared: &Prepared) -> Result<crate::records::Store> {
        let records = crate::records::Store::open(&self.settings.registry_root, &self.workspace)
            .map_err(why!(Error::ObservationConflict))?;
        let guard = records
            .guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        if records
            .workspace_id(&guard)
            .map_err(why!(Error::Authority))?
            != self.workspace
        {
            return Err(Error::Authority);
        }
        let facts = self.facts_for(
            &prepared.binding.project,
            &prepared.binding.run_id,
            Some(&prepared.binding.attempt_id),
        )?;
        if records
            .binding(&guard)
            .map_err(why!(Error::Authority))?
            .is_none()
        {
            let binding =
                ml_exp_core::records::native_binding(&facts.run, &facts.binding.run_sha256)
                    .map_err(why!(Error::Authority))?;
            records
                .bind(&guard, &binding["route"], &binding["config"])
                .map_err(why!(Error::ObservationConflict))?;
        }
        let snapshot = self
            .evidence
            .snapshot_metadata(&facts.reference)
            .map_err(why!(Error::Authority))?;
        let binding = records.binding(&guard).map_err(why!(Error::Authority))?;
        if !crate::api::journal_binding_matches(&snapshot, binding.as_ref()) {
            return Err(Error::ObservationConflict);
        }
        drop(guard);
        Ok(records)
    }
    pub(super) fn journal_lifecycle(&self, prepared: &Prepared, data: Value) -> Result<()> {
        let records = self.journal(prepared)?;
        let guard = records
            .guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let scope = records
            .scope(&guard, &prepared.binding.attempt_id)
            .map_err(why!(Error::ObservationConflict))?;
        let payload = json!({"kind":"lifecycle","data":data});
        let event = ml_exp_core::records::Event {
            event_id: format!(
                "native.{}",
                canonical::digest(&payload).map_err(why!(Error::Authority))?
            ),
            payload,
        };
        records
            .append(&guard, &scope, &[event])
            .map_err(why!(Error::ObservationConflict))?;
        Ok(())
    }
}

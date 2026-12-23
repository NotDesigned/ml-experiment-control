//! Find submissions, Runs and live metrics.
use super::*;

impl Api {
    pub fn submission(&self, id: &str, now_unix: f64) -> Result<Value, Error> {
        if ml_exp_core::operations::validate_action_id(id).is_err() {
            return Err(invalid_query());
        }
        let actions = self.actions.as_ref().ok_or_else(|| {
            error(
                501,
                "SUBMISSION_STORAGE_NOT_CONFIGURED",
                "existing native Action storage is not configured",
            )
        })?;
        let snapshot = actions.observe(id).map_err(|cause| match cause {
            crate::operations::Error::NotFound => {
                error(404, "UNKNOWN_SUBMISSION", "exact Submission is unavailable")
            }
            _ => error(
                409,
                "SUBMISSION_EVIDENCE_UNAVAILABLE",
                "committed Submission evidence cannot be validated; no recovery was attempted",
            ),
        })?;
        let invalid_clock = || error(503, "CLOCK_UNAVAILABLE", "observation clock is unavailable");
        if !now_unix.is_finite() {
            return Err(invalid_clock());
        }
        let now = time::OffsetDateTime::from_unix_timestamp_nanos((now_unix * 1e9) as i128)
            .map_err(why!(invalid_clock()))?
            .format(&time::format_description::well_known::Rfc3339)
            .map_err(why!(invalid_clock()))?;
        if ActionKind::of(&snapshot) == ActionKind::Cloud {
            return self.cloud_only()?.get(id, &now).map_err(Into::into);
        }
        if let Some(service) = &self.submissions {
            return service.get(id, &now).map_err(Into::into);
        }
        let value =
            ml_exp_core::operations::submission_view(&snapshot, &now).map_err(
                |cause| match cause {
                    ml_exp_core::operations::Error::Invalid("Action is not a Submission") => error(
                        404,
                        "UNKNOWN_SUBMISSION",
                        "Action is not an experiment Submission",
                    ),
                    _ => error(
                        409,
                        "SUBMISSION_EVIDENCE_UNAVAILABLE",
                        "Action is not a valid bound Submission",
                    ),
                },
            )?;
        let project = value["project"].as_str().ok_or_else(invalid_query)?;
        let run = value["run_id"].as_str().ok_or_else(invalid_query)?;
        if !self.project_files.contains_key(project)
            && self.settings.find_project(project).is_none()
        {
            return Err(error(
                404,
                "UNKNOWN_SUBMISSION",
                "Submission Project is not approved",
            ));
        }
        let guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!({
                error(
                    409,
                    "SUBMISSION_EVIDENCE_UNAVAILABLE",
                    "Submission Run is deleted or unavailable",
                )
            }))?;
        // Validate the configured Run without resolving or borrowing its current
        // Attempt. A first planned Attempt may not yet have a manifest on disk.
        self.ensure_active(project)?;
        let reference = self.locate_run(project, run)?;
        self.store.snapshot_metadata(&reference)?;
        guard.require_observed_live(project, run).map_err(why!({
            error(
                409,
                "SUBMISSION_EVIDENCE_UNAVAILABLE",
                "Submission Run changed during observation",
            )
        }))?;
        Ok(experiment_redact::redact_json(
            ml_exp_core::observation::sanitized_outward(&value),
        ))
    }

    pub(super) fn find_run(&self, project: &str, run: &str) -> Result<Option<RunRef>, Error> {
        Ok(if self.discovers_project(project) {
            self.store
                .discover(project)?
                .runs
                .into_iter()
                .find(|entry| entry.reference.run_id == run)
                .map(|entry| entry.reference)
        } else {
            self.runs.get(&(project.into(), run.into())).cloned()
        })
    }

    pub(super) fn locate_run(&self, project: &str, run: &str) -> Result<RunRef, Error> {
        self.find_run(project, run)?.ok_or_else(|| {
            // Clients act on this code, so both cases share it.
            let known = self.project_files.contains_key(project)
                || self.settings.find_project(project).is_some();
            error(
                404,
                "EXPERIMENT_NOT_FOUND",
                if known {
                    "this Project has no Run with that exact name; `ml-exp ls --project PROJECT` lists its Runs"
                } else {
                    "no Project with that name is registered here; check --project or the PROJECT/RUN spelling"
                },
            )
        })
    }

    /// Found through the read model, wherever the Project keeps its Runs. The fence
    /// comes first so a deleted Run cannot read as one nobody created.
    pub(crate) fn run_kind(&self, project: &str, run: &str) -> Result<RunKind, Error> {
        let _guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(error(
                409,
                "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                "Run is unavailable or deleted",
            )))?;
        // Only a Run this cannot see directly costs a scan of its whole Project, whose
        // first bad entry would refuse every Run there.
        let direct = if self.discovers_project(project) {
            self.store.locate_direct(project, run)?
        } else {
            None
        };
        let reference = match direct {
            Some(reference) => Some(reference),
            None => self.find_run(project, run)?,
        };
        Ok(match reference {
            Some(reference) => RunKind::of(&self.store.run(&reference, None)?.metadata),
            None => RunKind::Authored,
        })
    }

    pub fn projects(&self, now_unix: f64) -> Result<Value, Error> {
        let visible = match &self.lifecycle {
            Some(service) => Some(service.active_projects()?),
            None => None,
        };
        let known: Vec<String> = self
            .settings
            .known_projects()
            .map_err(|_| {
                error(
                    409,
                    "PROJECT_EVIDENCE_UNAVAILABLE",
                    "project directory listing is unavailable",
                )
            })?
            .into_iter()
            .map(|p| p.project)
            .collect();
        let mut values = Vec::new();
        let mut value_bytes = 2;
        for project in &known {
            if visible
                .as_ref()
                .is_some_and(|visible| !visible.contains(project))
            {
                continue;
            }
            let document = self.store.project(project, None)?;
            let title = document
                .metadata
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or(project);
            let discovery = if self.discovers_project(project) {
                Some(self.store.discover(project)?)
            } else {
                None
            };
            let references: Vec<_> = match &discovery {
                Some(found) => found.runs.iter().map(|run| &run.reference).collect(),
                None => self
                    .runs
                    .values()
                    .filter(|run| &run.project == project)
                    .collect(),
            };
            let mut rows = Vec::new();
            let mut row_bytes = 2;
            for reference in references {
                let snapshot = self.store.snapshot_metadata(reference)?;
                let row = read_model::run_summary(&snapshot, now_unix)?;
                row_bytes = read_model::array_size(row_bytes, &row)?;
                rows.push(row);
            }
            let value = read_model::project_summary(project, title, &rows)?;
            value_bytes = read_model::array_size(value_bytes, &value)?;
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    pub(super) fn live_metrics(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
    ) -> Result<Vec<Value>, Error> {
        self.journal_metrics(snapshot, attempt, MetricRead::History)
    }

    /// Only the latest metric observation, with the same identity checks as the
    /// full history: for status views whose history exceeds the read budget.
    pub(super) fn latest_live_metric(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
    ) -> Result<Vec<Value>, Error> {
        self.journal_metrics(snapshot, attempt, MetricRead::Latest)
    }
}

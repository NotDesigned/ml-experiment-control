//! Read a Run through its journal.
use super::*;

impl Api {
    pub(super) fn journal_metrics(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
        mode: MetricRead,
    ) -> Result<Vec<Value>, Error> {
        self.read_journal(snapshot, attempt, mode, true)
    }

    pub(super) fn training_metrics(
        &self,
        snapshot: &Snapshot,
        attempt: &str,
    ) -> Result<Vec<Value>, Error> {
        self.read_journal(snapshot, Some(attempt), MetricRead::History, false)
    }

    fn read_journal(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
        mode: MetricRead,
        include_derived: bool,
    ) -> Result<Vec<Value>, Error> {
        let project = &snapshot.project;
        let run = &snapshot.run_id;
        let Some(attempt) = attempt else {
            return Ok(Vec::new());
        };
        let tracking = match self.registry.child(OsStr::new("tracking"), false) {
            Ok(directory) => directory,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Vec::new());
            }
            Err(_) => {
                return Err(error(
                    409,
                    "JOURNAL_UNAVAILABLE",
                    "canonical experiment journal is unavailable",
                ));
            }
        };
        if !tracking
            .entry_exists(OsStr::new("outbox.sqlite"))
            .map_err(why!({
                error(
                    409,
                    "JOURNAL_UNAVAILABLE",
                    "canonical experiment journal is unavailable",
                )
            }))?
        {
            return Ok(Vec::new());
        }
        let records = crate::records::Store::read_only(&self.registry_root);
        let guard = records.guard(project, run).map_err(why!({
            error(
                409,
                "JOURNAL_UNAVAILABLE",
                "canonical experiment journal is unavailable",
            )
        }))?;
        if records.workspace_id(&guard).map_err(why!({
            error(
                409,
                "JOURNAL_IDENTITY_UNAVAILABLE",
                "canonical journal identity is unavailable",
            )
        }))? != self.workspace_id
        {
            return Err(error(
                409,
                "JOURNAL_IDENTITY_MISMATCH",
                "canonical journal belongs to a different workspace",
            ));
        }
        let binding = records.binding(&guard).map_err(why!({
            error(
                409,
                "JOURNAL_IDENTITY_UNAVAILABLE",
                "canonical journal binding is unavailable",
            )
        }))?;
        if binding.is_none() {
            return records
                .metric_records_bounded(&guard, attempt, 0, 0)
                .map_err(why!({
                    error(
                        409,
                        "JOURNAL_IDENTITY_UNAVAILABLE",
                        "unbound canonical journal contains unresolved records",
                    )
                }));
        }
        if !journal_binding_matches(snapshot, binding.as_ref()) {
            return Err(error(
                409,
                "JOURNAL_IDENTITY_MISMATCH",
                "canonical journal does not match the frozen Run",
            ));
        }
        if let MetricRead::Selected(selection) = mode {
            return records
                .selected_metrics(&guard, attempt, selection)
                .map_err(|e| match e {
                    crate::records::Error::Invalid("metric history exceeds read budget") => error(
                        413,
                        "METRIC_HISTORY_LIMIT",
                        "selected metric history exceeds the read budget",
                    ),
                    _ => error(
                        409,
                        "JOURNAL_UNAVAILABLE",
                        "selected metric history is unavailable",
                    ),
                });
        }
        if !matches!(mode, MetricRead::History) {
            let unavailable = || {
                error(
                    409,
                    "JOURNAL_UNAVAILABLE",
                    "canonical experiment journal is unavailable",
                )
            };
            let scope = ml_exp_core::records::Scope::new(project, run, attempt)
                .encoded()
                .map_err(why!(unavailable()))?;
            if matches!(mode, MetricRead::Recent) {
                return records
                    .recent_metric_observations(&guard, &scope)
                    .map_err(why!(unavailable()));
            }
            let latest = records
                .latest_metric_observation(&guard, &scope)
                .map_err(why!(unavailable()))?;
            let observation = latest.map(|latest| latest["observation"].clone());
            if observation
                .as_ref()
                .is_some_and(ml_exp_core::metric_view::is_evaluation)
            {
                if let Some(train) = records
                    .cached_training(&guard, &scope)
                    .map_err(why!(unavailable()))?
                {
                    return Ok(vec![train]);
                }
            }
            return Ok(observation.into_iter().collect());
        }
        let mut combined = records
            .metric_records_bounded(&guard, attempt, 8 * 1024 * 1024, 100_000)
            .map_err(|e| match e {
                crate::records::Error::Invalid("metric history exceeds read budget") => error(
                    413,
                    "METRIC_HISTORY_LIMIT",
                    "complete metric history exceeds the read budget",
                ),
                _ => error(
                    409,
                    "JOURNAL_UNAVAILABLE",
                    "canonical experiment journal is unavailable",
                ),
            })?;
        if !include_derived {
            return Ok(combined);
        }
        let remaining_records = 100_000usize.saturating_sub(combined.len());
        let derived = records
            .derived_metric_records_bounded(
                &guard,
                attempt,
                2 * 1024 * 1024,
                remaining_records.min(10_000),
            )
            .map_err(|e| match e {
                crate::records::Error::Invalid("metric history exceeds read budget") => error(
                    413,
                    "METRIC_HISTORY_LIMIT",
                    "complete evaluation history exceeds the read budget",
                ),
                _ => error(
                    409,
                    "JOURNAL_UNAVAILABLE",
                    "evaluation history is unavailable",
                ),
            })?;
        combined.extend(derived);
        Ok(combined)
    }

    /// Recheck the journal identity before returning the newest bounded window.
    /// This read must always be surfaced as partial, including for rankings.
    pub(super) fn periodic_window(
        &self,
        snapshot: &Snapshot,
        attempt: &str,
    ) -> Result<Vec<Value>, Error> {
        let mut recent = self.journal_metrics(snapshot, Some(attempt), MetricRead::Recent)?;
        let store = crate::records::Store::read_only(&self.registry_root);
        let unavailable = || {
            error(
                409,
                "JOURNAL_UNAVAILABLE",
                "evaluation history is unavailable",
            )
        };
        let guard = store
            .guard(&snapshot.project, &snapshot.run_id)
            .map_err(|_| unavailable())?;
        let (derived, _) = store
            .derived_window(&guard, attempt, 2 * 1024 * 1024, 10_000)
            .map_err(|_| unavailable())?;
        recent.extend(derived);
        Ok(recent)
    }

    pub(super) fn native_view(
        &self,
        mut value: Value,
        kind: RunKind,
        project: &str,
        run: &str,
        attempt: Option<&str>,
        now_unix: f64,
    ) -> Result<Value, Error> {
        if let Some(local) = self.local_tracking_status(project, run)? {
            value["execution_kind"] = serde_json::json!("local");
            value["local_execution"] = local;
            return Ok(value);
        }
        // A read-only API still shows a Run whose owner it does not run.
        let Ok(owner) = Owner::of_kind(kind, self.cloud(), self.submissions()) else {
            return Ok(value);
        };
        owner.gate(project, run)?;
        let now = time::OffsetDateTime::from_unix_timestamp_nanos((now_unix * 1e9) as i128)
            .map_err(|_| invalid_query())?
            .format(&time::format_description::well_known::Rfc3339)
            .map_err(|_| invalid_query())?;
        let service = match owner {
            Owner::Cloud(cloud) => {
                return cloud
                    .project_view(value, project, run, attempt, &now)
                    .map_err(Into::into);
            }
            Owner::Slurm(service) => service,
        };
        let submission = match attempt
            .map(|attempt| service.for_attempt(project, run, attempt, &now))
            .unwrap_or_else(|| service.for_run(project, run, &now))
        {
            Ok(value) => value,
            Err(crate::backends::slurm::service::Error::Missing) => return Ok(value),
            Err(cause) => return Err(cause.into()),
        };
        let projected = if let Some(attempt) = attempt {
            if submission["attempt_id"] != attempt {
                return Ok(value);
            }
            ml_exp_core::first_submission::native::project_attempt(
                value,
                &submission,
                &ml_exp_core::slurm::helper::Scope {
                    project: project.into(),
                    run_id: run.into(),
                    attempt_id: attempt.into(),
                },
            )
        } else {
            ml_exp_core::first_submission::native::project_run(value, &submission)
        };
        let mut view = projected.map_err(why!({
            error(
                409,
                "SUBMISSION_EVIDENCE_UNAVAILABLE",
                "native scheduler receipt cannot be projected onto this exact Attempt",
            )
        }))?;
        if view["contract"] == "result-collection-read.v1"
            && view["status"] == "NOT_OBSERVED"
            && submission["status"] == "VERIFIED"
        {
            view["background_collection"] =
                submission["background_observation"]["collection"].clone();
        }
        if view["evidence"]["scheduler"]["state"] == "SUCCEEDED" {
            let state = submission["run_state"].as_str().unwrap_or("UNVERIFIED");
            view["evidence"]["scheduler"]["detail"]["run_state"] = serde_json::json!(state);
            view["run_state"] = serde_json::json!(state);
            if view.get("is_terminal").is_some() {
                view["is_terminal"] = serde_json::json!(state != "FINALIZING");
            }
        }
        Ok(view)
    }
}

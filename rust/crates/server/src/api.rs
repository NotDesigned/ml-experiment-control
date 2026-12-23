//! The application shell every handler runs against. It holds the configured services
//! and answers reads itself: trusted configuration chooses locations, requests choose
//! identities and views, with no index, bootstrap or provider call. A write goes to a
//! backend's service, through `runs`.
use crate::{
    deletion::RunFence,
    error::{Error, error},
    experiments::{RunRef, Snapshot, Store},
    read_config,
    read_model::{self, LiveMetrics, LogQuery, MetricQuery},
    runs::Owner,
};
use ml_exp_core::{
    identity::{validate_attempt, validate_id, validate_observation_id},
    records::{ActionKind, RunKind},
};
use ml_exp_io::directory::Directory;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    path::PathBuf,
    sync::Arc,
};

pub(crate) mod feedback;
mod listing;
mod local_runs;
mod query;
use query::invalid_query;
pub use query::*;

#[derive(Clone)]
struct CachedRunListRow {
    fingerprint: u128,
    created_unix: i64,
    attempt_id: Option<String>,
    state: String,
    executor: Option<String>,
    group: Option<String>,
    gpus: Option<u64>,
    allocation: Option<String>,
    created_at: Option<String>,
    started_at: Option<String>,
    end_at: Option<String>,
    slurm_elapsed: Option<u64>,
    note: Option<String>,
    is_terminal: bool,
}

enum MetricRead<'a> {
    History,
    Selected(crate::records::Selection<'a>),
    Latest,
    Recent,
}

pub struct Api {
    store: Store,
    pub(crate) advancing_preparations: std::sync::Mutex<BTreeSet<String>>,
    settings: read_config::Settings,
    registry_root: PathBuf,
    registry: Directory,
    fence: RunFence,
    workspace_id: String,
    read_scope_sha256: String,
    runs: BTreeMap<(String, String), RunRef>,
    discovery_projects: BTreeSet<String>,
    project_files: BTreeMap<String, PathBuf>,
    lifecycle: Option<Arc<crate::projects::Service>>,
    sources: Option<Arc<crate::sources::Service>>,
    actions: Option<crate::operations::Store>,
    submissions: Option<Arc<crate::backends::slurm::service::Service>>,
    cloud: Option<Arc<crate::backends::cloud::service::Service>>,
    administration: Option<Arc<crate::administration::Service>>,
    local_roots: BTreeMap<String, PathBuf>,
    local_tracking: ml_exp_core::tracking::RoutingSettings,
    run_list_cache:
        std::sync::RwLock<std::collections::HashMap<(String, String), CachedRunListRow>>,
}
impl Api {
    pub fn open(settings: read_config::Settings) -> Result<Self, read_config::Error> {
        settings.validate()?;
        let (registry, workspace_id) = read_config::workspace(&settings.registry_root)?;
        Self::open_parts(settings, registry, workspace_id)
    }
    fn open_parts(
        settings: read_config::Settings,
        registry: Directory,
        workspace_id: String,
    ) -> Result<Self, read_config::Error> {
        let read_scope_sha256 = settings.identity()?;
        let fence = RunFence::new(&settings.registry_root);
        let store = settings
            .open_store(fence.clone())
            .map_err(why!(read_config::Error))?;
        let runs = settings
            .runs()
            .into_iter()
            .map(|r| ((r.project.clone(), r.run_id.clone()), r))
            .collect();
        let discovery_projects = settings
            .projects
            .iter()
            .filter(|project| project.discovery_enabled())
            .map(|project| project.project.clone())
            .collect();
        let project_files = settings
            .projects
            .iter()
            .map(|project| (project.project.clone(), project.project_file.clone()))
            .collect();
        // This is the fixed isolated namespace, never a request-selected path.
        // Missing Action storage stays absent; startup and GET do not create it.
        let actions = if registry
            .entry_exists(OsStr::new("actions"))
            .map_err(why!(read_config::Error))?
        {
            Some(
                crate::operations::Store::open_existing(settings.registry_root.join("actions"))
                    .map_err(why!(read_config::Error))?,
            )
        } else {
            None
        };
        Ok(Self {
            local_roots: settings
                .projects
                .iter()
                .filter(|p| p.discovery_enabled() && p.run_roots.len() == 1)
                .map(|p| (p.project.clone(), p.run_roots[0].clone()))
                .collect(),
            local_tracking: Default::default(),
            store,
            advancing_preparations: Default::default(),
            registry_root: settings.registry_root.clone(),
            settings,
            registry,
            fence,
            workspace_id,
            read_scope_sha256,
            runs,
            discovery_projects,
            project_files,
            lifecycle: None,
            sources: None,
            actions,
            submissions: None,
            cloud: None,
            administration: None,
            run_list_cache: std::sync::RwLock::new(std::collections::HashMap::new()),
        })
    }
    pub fn with_lifecycle(
        mut self,
        service: Arc<crate::projects::Service>,
    ) -> Result<Self, read_config::Error> {
        if !service.matches_configuration(
            &self.registry_root,
            &self.project_files,
            &self.workspace_id,
        ) {
            return Err(read_config::Error);
        }
        self.lifecycle = Some(service);
        Ok(self)
    }
    pub fn lifecycle(&self) -> Option<Arc<crate::projects::Service>> {
        self.lifecycle.clone()
    }
    pub fn project_lifecycle_read(&self) -> Result<Value, Error> {
        self.lifecycle
            .as_ref()
            .ok_or_else(|| {
                error(
                    501,
                    "PROJECT_LIFECYCLE_NOT_CONFIGURED",
                    "project lifecycle is not configured",
                )
            })?
            .list()
            .map_err(Into::into)
    }
    pub fn with_sources(
        mut self,
        service: Arc<crate::sources::Service>,
    ) -> Result<Self, read_config::Error> {
        if !service.matches_configuration(
            &self.registry_root,
            &self.project_files,
            &self.workspace_id,
            self.lifecycle.as_ref(),
        ) {
            return Err(read_config::Error);
        }
        self.sources = Some(service);
        Ok(self)
    }
    pub fn sources(&self) -> Option<Arc<crate::sources::Service>> {
        self.sources.clone()
    }
    pub fn with_submissions(
        mut self,
        service: Arc<crate::backends::slurm::service::Service>,
    ) -> Result<Self, read_config::Error> {
        if !service.matches_configuration(
            &self.registry_root,
            &self.project_files,
            &self.workspace_id,
            self.sources.as_ref(),
            self.lifecycle.as_ref(),
            &self.read_scope_sha256,
        ) {
            return Err(read_config::Error);
        }
        if let Some(cloud) = &self.cloud {
            cloud.attach_registration_source(service.clone());
        }
        self.submissions = Some(service);
        Ok(self)
    }
    pub fn submissions(&self) -> Option<Arc<crate::backends::slurm::service::Service>> {
        self.submissions.clone()
    }
    pub fn with_cloud(
        mut self,
        service: Arc<crate::backends::cloud::service::Service>,
    ) -> Result<Self, read_config::Error> {
        if !service.matches(
            &self.registry_root,
            &self.read_scope_sha256,
            self.sources.as_ref(),
        ) {
            return Err(read_config::Error);
        }
        if let Some(slurm) = &self.submissions {
            service.attach_registration_source(slurm.clone());
        }
        self.cloud = Some(service);
        Ok(self)
    }
    pub fn cloud(&self) -> Option<Arc<crate::backends::cloud::service::Service>> {
        self.cloud.clone()
    }
    pub fn active_project_count(&self) -> Result<usize, Error> {
        match &self.lifecycle {
            Some(service) => Ok(service.active_projects()?.len()),
            None => Ok(self
                .settings
                .known_projects()
                .map_err(|_| {
                    error(
                        409,
                        "PROJECT_EVIDENCE_UNAVAILABLE",
                        "project directory listing is unavailable",
                    )
                })?
                .len()),
        }
    }
    fn discovers_project(&self, project: &str) -> bool {
        self.discovery_projects.contains(project)
            || (!self.project_files.contains_key(project) && self.settings.projects_root.is_some())
    }
    pub(crate) fn ensure_active(&self, project: &str) -> Result<(), Error> {
        if let Some(service) = &self.lifecycle {
            let active = service.active_projects()?;
            if !active.contains(project) {
                return Err(error(
                    404,
                    "PROJECT_INACTIVE",
                    "Project is not actively tracked in this workspace",
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn periodic_root(&self) -> &std::path::Path {
        &self.registry_root
    }
    pub fn workspace_id(&self) -> &str {
        &self.workspace_id
    }
    /// Evict cached terminal `run_list` summary row when post-hoc derived metrics
    /// are attached so `ml-exp list` immediately reflects updated metrics.
    pub fn invalidate_run_list_cache(&self, project: &str, run: &str) {
        if let Ok(mut guard) = self.run_list_cache.write() {
            guard.remove(&(project.to_owned(), run.to_owned()));
        }
    }
    /// A missing Run is evidence only if the registry lookup succeeded.
    pub(crate) fn preparation_run_exists(
        &self,
        project: &str,
        run_id: &str,
    ) -> Result<bool, Error> {
        Ok(self.run_exists(project, run_id) || self.find_run(project, run_id)?.is_some())
    }
    /// O(1) check whether a Run directory already exists on disk for `(project, run_id)`.
    pub fn run_exists(&self, project: &str, run_id: &str) -> bool {
        self.store
            .locate_direct(project, run_id)
            .ok()
            .flatten()
            .is_some()
    }
    /// Retained progress evidence for an exact Submission; never contacts a provider.
    pub fn submission_progress(&self, id: &str, now_unix: f64) -> Result<Value, Error> {
        let submission = self.submission(id, now_unix)?;
        if let Some(cloud) = &self.cloud {
            if let Some(value) = cloud.submission_progress(id)? {
                return Ok(value);
            }
        }
        Ok(
            serde_json::json!({"submission_id":submission["submission_id"],"project":submission["project"],
            "run_id":submission["run_id"],"attempt_id":submission["attempt_id"],
            "availability":"NOT_REPORTED"}),
        )
    }
    pub fn experiment_submissions(
        &self,
        project: &str,
        run: &str,
        raw: Option<&str>,
    ) -> Result<Value, Error> {
        if ml_exp_core::identity::validate_id(project).is_err()
            || ml_exp_core::identity::validate_observation_id(run).is_err()
        {
            return Err(invalid_query());
        }

        let params = query::parameters(raw)?;
        let attempt = match params.as_slice() {
            [] => None,
            [(k, v)] if k == "attempt" => {
                Some(ml_exp_core::identity::validate_attempt(v).map_err(|_| invalid_query())?)
            }
            _ => return Err(invalid_query()),
        };
        let submissions = match (self.run_kind(project, run)?, &self.cloud, &self.submissions) {
            (RunKind::Cloud, Some(cloud), _) => {
                cloud.submissions_for_attempt(project, run, attempt)?
            }
            (RunKind::Slurm, _, Some(service)) => {
                service.submissions_for_attempt(project, run, attempt)?
            }
            _ => Vec::new(),
        };
        Ok(serde_json::json!({"project":project,"run_id":run,"submissions":submissions}))
    }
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
    fn find_run(&self, project: &str, run: &str) -> Result<Option<RunRef>, Error> {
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
    fn locate_run(&self, project: &str, run: &str) -> Result<RunRef, Error> {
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
    fn live_metrics(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
    ) -> Result<Vec<Value>, Error> {
        self.journal_metrics(snapshot, attempt, MetricRead::History)
    }
    /// Only the latest metric observation, with the same identity checks as the
    /// full history: for status views whose history exceeds the read budget.
    fn latest_live_metric(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
    ) -> Result<Vec<Value>, Error> {
        self.journal_metrics(snapshot, attempt, MetricRead::Latest)
    }
    fn journal_metrics(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
        mode: MetricRead,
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
    fn periodic_window(&self, snapshot: &Snapshot, attempt: &str) -> Result<Vec<Value>, Error> {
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
    fn native_view(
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
    pub fn query(&self, query: Query, now_unix: f64) -> Result<Value, Error> {
        validate_id(&query.project).map_err(|_| invalid_query())?;
        validate_observation_id(&query.run).map_err(|_| invalid_query())?;
        if !now_unix.is_finite() {
            return Err(error(
                503,
                "CLOCK_UNAVAILABLE",
                "observation clock is unavailable",
            ));
        }
        self.ensure_active(&query.project)?;
        // Acquire the existing deletion guard before looking for physical
        // manifests, so a removed-but-tombstoned Run cannot appear unsubmitted.
        let guard = self
            .fence
            .existing_observation_guard(&query.project, &query.run)
            .map_err(why!({
                error(
                    409,
                    "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                    "Run is unavailable or deleted",
                )
            }))?;
        let reference = self.locate_run(&query.project, &query.run)?;
        let mut snapshot: Snapshot = match &query.view {
            View::Run | View::Attempts => self.store.snapshot(&reference)?,
            View::Show { attempt }
            | View::Logs { attempt, .. }
            | View::Metrics { attempt, .. }
            | View::Collection { attempt } => self.store.snapshot_attempt(&reference, attempt)?,
        };
        if let Some(service) = &self.submissions {
            service.apply_observation(&mut snapshot)?;
            service.apply_artifacts(&mut snapshot)?;
        }
        if let Some(cloud) = &self.cloud {
            cloud.apply_observation(&mut snapshot)?;
        }
        let kind = RunKind::of(&snapshot.run.metadata);
        let mut value = match query.view {
            View::Run => {
                let attempt = snapshot.current_attempt_id.as_deref();
                // Status needs only the latest point. A history beyond the read
                // budget degrades to that point instead of failing the whole view.
                let (records, complete) = match self.live_metrics(&snapshot, attempt) {
                    Ok(records) => (records, true),
                    Err(error) if error.code == "METRIC_HISTORY_LIMIT" => {
                        let records = match attempt {
                            Some(id)
                                if ["native_cloud", "native_creation"].iter().any(|key| {
                                    snapshot
                                        .run
                                        .metadata
                                        .get(*key)
                                        .is_some_and(|v| v["periodic_eval"] == true)
                                }) =>
                            {
                                self.periodic_window(&snapshot, id)?
                            }
                            _ => self.latest_live_metric(&snapshot, attempt)?,
                        };
                        (records, false)
                    }
                    Err(error) => return Err(error),
                };
                let value = read_model::run_detail(
                    &snapshot,
                    now_unix,
                    attempt.map(|attempt_id| LiveMetrics {
                        attempt_id,
                        records: &records,
                        complete,
                    }),
                )?;
                let mut view =
                    self.native_view(value, kind, &query.project, &query.run, None, now_unix)?;
                if let Some(rules) = snapshot.run.metadata.get("display") {
                    view["display"] = rules.clone();
                }
                if let Some(shape) = run_shape_summary(&snapshot) {
                    if let Some(obj) = view.as_object_mut() {
                        obj.insert("shape".into(), shape);
                    }
                }
                if let Some(timing) =
                    self.run_timing_summary(&snapshot, kind, &query.project, &query.run, now_unix)
                {
                    if let Some(obj) = view.as_object_mut() {
                        obj.insert("timing".into(), timing);
                    }
                }
                view
            }
            View::Attempts => read_model::run_attempts(&snapshot)?,
            View::Show { attempt } => self.native_view(
                read_model::attempt_show(&snapshot, &attempt, now_unix)?,
                kind,
                &query.project,
                &query.run,
                Some(&attempt),
                now_unix,
            )?,
            View::Logs { attempt, query } => read_model::attempt_logs(&snapshot, &attempt, &query)?,
            View::Metrics {
                attempt,
                query: metric_query,
            } => {
                let mut selected_only = false;
                let full = self.live_metrics(&snapshot, Some(&attempt));
                let result = match (full, metric_query.names.as_deref()) {
                    (Err(e), Some(names))
                        if e.code == "METRIC_HISTORY_LIMIT" && !names.is_empty() =>
                    {
                        selected_only = true;
                        self.journal_metrics(
                            &snapshot,
                            Some(&attempt),
                            MetricRead::Selected(crate::records::Selection::History(names)),
                        )
                    }
                    (result, _) => result,
                };
                let (records, complete) = match result {
                    Ok(rows) => (rows, true),
                    Err(e)
                        if e.code == "METRIC_HISTORY_LIMIT"
                            && ["native_cloud", "native_creation"].iter().any(|key| {
                                snapshot
                                    .run
                                    .metadata
                                    .get(*key)
                                    .is_some_and(|v| v["periodic_eval"] == true)
                            }) =>
                    {
                        (self.periodic_window(&snapshot, &attempt)?, false)
                    }
                    Err(e) => return Err(e),
                };
                let mut response = read_model::attempt_metrics(
                    &snapshot,
                    &attempt,
                    &metric_query,
                    Some(LiveMetrics {
                        attempt_id: &attempt,
                        records: &records,
                        complete,
                    }),
                )?;
                if selected_only || !complete {
                    // A name filter cannot certify omitted sibling metrics or
                    // the completeness of their evaluation contexts.
                    if !complete {
                        response["truncated"] = serde_json::json!(true);
                        response["validation"]["coverage"] =
                            serde_json::json!("bounded_partial_history");
                    } else if response["truncated"] != true {
                        response["validation"]["coverage"] =
                            serde_json::json!("selected_metric_history");
                    }
                    response["validation"]["complete_history"] = serde_json::json!(false);
                    if response["validation"]["state"] != "FAILED" {
                        response["validation"]["state"] = serde_json::json!("PARTIAL");
                    }
                }
                if let Some(rules) = snapshot.run.metadata.get("display") {
                    response["display"] = rules.clone();
                }
                response
            }
            View::Collection { attempt } => self.native_view(
                read_model::attempt_collection(&snapshot, &attempt, now_unix)?,
                kind,
                &query.project,
                &query.run,
                Some(&attempt),
                now_unix,
            )?,
        };
        if let Some(id) = value["current_attempt_id"]
            .as_str()
            .or_else(|| value["attempt_id"].as_str())
        {
            if let Ok(jobs) =
                crate::periodic::report(&self.registry_root, &query.project, &query.run, id)
            {
                if !jobs.is_empty() {
                    value["periodic_eval"] = serde_json::json!(jobs);
                }
            }
        }
        guard
            .require_observed_live(&query.project, &query.run)
            .map_err(why!({
                error(
                    409,
                    "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                    "Run was deleted or changed during observation",
                )
            }))?;
        Ok(value)
    }

    pub fn dataset_aliases(&self, project: &str) -> Result<Value, Error> {
        validate_id(project).map_err(|_| invalid_query())?;
        self.ensure_active(project)?;
        let dir = match self.registry.child(OsStr::new("dataset-aliases"), false) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(serde_json::json!({"project": project, "aliases": {}}));
            }
            Err(_) => {
                return Err(error(
                    409,
                    "DATASET_ALIAS_UNAVAILABLE",
                    "dataset alias directory is unavailable",
                ));
            }
        };
        let file = format!("{project}.json");
        let aliases: BTreeMap<String, String> = match dir.read_whole(OsStr::new(&file)) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|_| {
                error(
                    409,
                    "DATASET_ALIAS_UNAVAILABLE",
                    "dataset alias ledger is invalid",
                )
            })?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(_) => {
                return Err(error(
                    409,
                    "DATASET_ALIAS_UNAVAILABLE",
                    "dataset alias ledger is unavailable",
                ));
            }
        };
        Ok(serde_json::json!({"project": project, "aliases": aliases}))
    }

    pub fn set_dataset_alias(
        &self,
        project: &str,
        alias: &str,
        asset_id: Option<&str>,
    ) -> Result<Value, Error> {
        validate_id(project).map_err(|_| invalid_query())?;
        validate_id(alias).map_err(|_| invalid_query())?;
        if let Some(asset) = asset_id {
            if !ml_exp_core::datasets::asset_id(asset) {
                return Err(invalid_query());
            }
        }
        self.ensure_active(project)?;
        let unavailable = || {
            error(
                409,
                "DATASET_ALIAS_UNAVAILABLE",
                "dataset alias ledger cannot be updated",
            )
        };
        let dir = match self
            .registry
            .create_new_child(OsStr::new("dataset-aliases"))
        {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => self
                .registry
                .child(OsStr::new("dataset-aliases"), false)
                .map_err(|_| unavailable())?,
            Err(_) => return Err(unavailable()),
        };
        let _lock = dir
            .lock(
                OsStr::new(".lock"),
                ml_exp_io::directory::LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .map_err(|_| unavailable())?;
        let file = format!("{project}.json");
        let mut aliases: BTreeMap<String, String> = match dir.read_whole(OsStr::new(&file)) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|_| unavailable())?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(_) => return Err(unavailable()),
        };
        match asset_id {
            Some(asset) => {
                aliases.insert(alias.to_owned(), asset.to_owned());
            }
            None => {
                aliases.remove(alias);
            }
        }
        let encoded = serde_json::to_vec(&aliases).map_err(|_| unavailable())?;
        dir.replace_regular(OsStr::new(&file), &encoded)
            .map_err(|_| unavailable())?;
        Ok(serde_json::json!({
            "project": project,
            "alias": alias,
            "asset_id": asset_id,
            "aliases": aliases,
        }))
    }
}

/// Refuse a known authentication-secret echo instead of changing scientific
/// numbers, metric names or units. Called after ordinary outward redaction.
pub fn contains_secret(value: &Value, secret: &str) -> bool {
    if secret.is_empty() {
        return false;
    }
    match value {
        Value::String(v) => v.contains(secret),
        Value::Number(v) => v.to_string().contains(secret),
        Value::Array(v) => v.iter().any(|v| contains_secret(v, secret)),
        Value::Object(v) => v
            .iter()
            .any(|(k, v)| k.contains(secret) || contains_secret(v, secret)),
        _ => false,
    }
}

/// Match the baseline publication-config subset against immutable Run inputs.
/// A matching project/run string alone cannot authorize a copied journal.
pub fn journal_binding_matches(snapshot: &Snapshot, binding: Option<&Value>) -> bool {
    let Some(ml) = binding
        .and_then(|v| v.get("config"))
        .and_then(|v| v.get("ml_expd"))
        .and_then(Value::as_object)
    else {
        return false;
    };
    if ml.get("project").and_then(Value::as_str) != Some(&snapshot.project)
        || ml.get("run_id").and_then(Value::as_str) != Some(&snapshot.run_id)
    {
        return false;
    }
    if ml
        .get("native_run_sha256")
        .is_some_and(|v| v.as_str() != Some(&snapshot.run.raw_sha256))
    {
        return false;
    }
    let definition = &snapshot.run.metadata;
    let same = |left: &Value, right: Option<&Value>| {
        right.is_some_and(|right| {
            match (
                ml_exp_core::canonical::digest(left),
                ml_exp_core::canonical::digest(right),
            ) {
                (Ok(a), Ok(b)) => a == b,
                _ => false,
            }
        })
    };
    for key in [
        "run_id",
        "source_id",
        "image_id",
        "resources",
        "evaluation",
        "parameters",
        "resume_from",
    ] {
        if let Some(value) = definition.get(key) {
            if !same(value, ml.get(key)) {
                return false;
            }
        }
    }
    let runtime = definition
        .get("container")
        .and_then(|v| v.get("runtime_id"))
        .unwrap_or(&Value::Null);
    let backend = definition
        .get("backend")
        .and_then(|v| v.get("kind"))
        .unwrap_or(&Value::Null);
    let inputs = definition
        .get("inputs")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|v| {
                    let fields = ["asset_id", "sha256", "mount_path"]
                        .into_iter()
                        .filter_map(|key| v.get(key).map(|value| (key.to_string(), value.clone())))
                        .collect::<serde_json::Map<String, Value>>();
                    Value::Object(fields)
                })
                .collect()
        })
        .unwrap_or_default();
    same(runtime, ml.get("runtime_id"))
        && same(backend, ml.get("backend"))
        && same(&Value::Array(inputs), ml.get("inputs"))
}

fn run_shape_summary(snapshot: &crate::experiments::Snapshot) -> Option<Value> {
    let run_meta = &snapshot.run.metadata;
    let requested_gpus = run_meta.get("resources").and_then(|r| r["gpus"].as_u64())?;
    let min_gpus = run_meta
        .get("native_cloud")
        .and_then(|nc| nc["min_gpus"].as_u64())
        .or_else(|| {
            run_meta
                .get("native_creation")
                .and_then(|nc| nc["min_gpus"].as_u64())
        });
    let mut current_gpus = requested_gpus;
    let mut allocation = run_meta
        .get("native_cloud")
        .and_then(|nc| nc["scheduling"]["allocation"].as_str())
        .map(str::to_owned);
    let mut history = Vec::new();
    let mut prev_gpus = requested_gpus;
    for attempt in &snapshot.attempts {
        let a_meta = &attempt.manifest.metadata;
        let a_gpus = a_meta
            .get("resources")
            .and_then(|r| r["gpus"].as_u64())
            .unwrap_or(prev_gpus);
        if a_gpus != prev_gpus {
            history.push(serde_json::json!({
                "attempt_id": attempt.attempt_id,
                "from_gpus": prev_gpus,
                "to_gpus": a_gpus,
            }));
        }
        prev_gpus = a_gpus;
        if snapshot.current_attempt_id.as_deref() == Some(attempt.attempt_id.as_str()) {
            current_gpus = a_gpus;
            if let Some(alloc) = a_meta
                .get("native_cloud")
                .and_then(|nc| nc["scheduling"]["allocation"].as_str())
            {
                allocation = Some(alloc.to_owned());
            }
        }
    }
    Some(serde_json::json!({
        "gpus": current_gpus,
        "requested_gpus": requested_gpus,
        "min_gpus": min_gpus,
        "allocation": allocation,
        "stepped_down": current_gpus < requested_gpus,
        "history": history,
    }))
}

impl Api {
    fn run_timing_summary(
        &self,
        snapshot: &crate::experiments::Snapshot,
        kind: RunKind,
        project: &str,
        run_id: &str,
        now_unix: f64,
    ) -> Option<Value> {
        let attempt_id = snapshot.current_attempt_id.as_deref();
        let state = read_model::run_summary(snapshot, now_unix)
            .ok()
            .and_then(|v| v["scheduler_state"].as_str().map(str::to_owned))
            .unwrap_or_else(|| "UNKNOWN".into());
        let meta = if kind == RunKind::Cloud {
            self.cloud.as_ref().and_then(|cloud| {
                cloud
                    .run_list_meta(project, run_id, attempt_id)
                    .ok()
                    .flatten()
            })
        } else {
            self.submissions.as_ref().and_then(|slurm| {
                slurm
                    .run_list_meta(project, run_id, attempt_id)
                    .ok()
                    .flatten()
            })
        };
        Self::timing_from_meta(
            &snapshot.run.metadata,
            kind,
            attempt_id,
            state,
            meta.as_ref(),
            now_unix as i64,
        )
    }

    fn timing_from_meta(
        run_meta: &serde_json::Map<String, Value>,
        kind: RunKind,
        attempt_id: Option<&str>,
        mut state: String,
        meta: Option<&Value>,
        now_i: i64,
    ) -> Option<Value> {
        let parse_rfc3339 = |raw: Option<&str>| -> Option<i64> {
            let s = raw?;
            time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                .ok()
                .map(|dt| dt.unix_timestamp())
        };
        let mut created_at = run_meta
            .get("created_at")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut agent_timing = Value::Null;
        let mut slurm_elapsed = None;
        let mut confirmation_wait = None;
        let mut confirmation_reason = Value::Null;
        let mut attempt_created = None;
        let mut started_at: Option<String> = None;
        let mut finished_at: Option<String> = None;
        // A Slurm submission can start well before scheduler allocation.
        let scheduler_clock = kind == RunKind::Slurm || (kind != RunKind::Cloud && meta.is_some());
        let mut submission_started_at = None;
        if let Some(meta) = meta.filter(|m| {
            kind == RunKind::Cloud
                || attempt_id.is_some_and(|id| m["attempt_id"].as_str() == Some(id))
        }) {
            if let Some(st) = meta["state"].as_str() {
                state = st.to_uppercase();
            }
            if created_at.is_none() {
                created_at = meta["created_at"].as_str().map(str::to_owned);
            }
            if kind == RunKind::Cloud {
                agent_timing = meta["agent_timing"].clone();
                attempt_created = meta["created_at"].as_str().map(str::to_owned);
                started_at = meta["started_at"].as_str().map(str::to_owned);
                finished_at = meta["worker_observed_at"].as_str().map(str::to_owned);
            } else {
                submission_started_at = meta["started_at"].as_str();
                if meta["run_state"] == "UNCONFIRMED"
                    && matches!(state.as_str(), "UNKNOWN" | "NOT_SUBMITTED")
                {
                    confirmation_reason = meta["confirmation_reason"].clone();
                    let start = parse_rfc3339(meta["started_at"].as_str())?;
                    confirmation_wait =
                        now_i.checked_sub(start).and_then(|s| u64::try_from(s).ok());
                } else {
                    slurm_elapsed = meta["elapsed_seconds"].as_u64();
                }
            }
        }
        let walltime_seconds = run_meta
            .get("walltime_seconds")
            .and_then(Value::as_u64)
            .or_else(|| {
                run_meta
                    .get("resources")
                    .and_then(|r| r["walltime_seconds"].as_u64())
            })
            .or_else(|| {
                run_meta
                    .get("backend")
                    .and_then(|b| b["time"].as_str())
                    .and_then(|t| ml_exp_core::slurm::walltime_seconds(t).ok())
            });

        if created_at.is_none()
            && started_at.is_none()
            && walltime_seconds.is_none()
            && slurm_elapsed.is_none()
            && confirmation_wait.is_none()
        {
            return None;
        }

        let created_ts = parse_rfc3339(attempt_created.as_deref().or(created_at.as_deref()));
        let started_ts = parse_rfc3339(started_at.as_deref());
        let finished_ts = parse_rfc3339(finished_at.as_deref());
        let is_running = state == "RUNNING";
        let is_queued = matches!(
            state.as_str(),
            "QUEUED"
                | "PENDING"
                | "STARTING"
                | "BUILDING"
                | "PREPARING_IMAGE"
                | "AWAITING_SUBMISSION"
        );
        let is_terminal = matches!(
            state.as_str(),
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "PREEMPTED" | "TIMEOUT"
        );

        let enqueued = parse_rfc3339(agent_timing["enqueued_at"].as_str());
        let claimed = parse_rfc3339(agent_timing["claimed_at"].as_str());
        if agent_timing.is_object() {
            started_at = agent_timing["claimed_at"].as_str().map(str::to_owned);
        }
        let started_ts = if agent_timing.is_object() {
            claimed
        } else {
            started_ts
        };
        let created_ts = if agent_timing.is_object() {
            enqueued
        } else {
            created_ts
        };
        let queued_seconds = match (created_ts, started_ts) {
            (Some(c), Some(s)) if !is_queued => (s >= c).then_some((s - c) as u64),
            (Some(c), _) if is_queued => (now_i >= c).then_some((now_i - c) as u64),
            _ => None,
        };
        let running_seconds = if agent_timing.is_object() && claimed.is_none() {
            None
        } else if is_running && scheduler_clock {
            slurm_elapsed
        } else if is_running {
            started_ts
                .or(created_ts)
                .and_then(|s| (now_i >= s).then_some((now_i - s) as u64))
        } else if is_terminal && kind != RunKind::Cloud {
            slurm_elapsed
        } else if is_terminal {
            match (started_ts.or(created_ts), finished_ts) {
                (Some(s), Some(e)) if e >= s => Some((e - s) as u64),
                _ => None,
            }
        } else {
            None
        };
        let remaining_seconds = match (is_running, walltime_seconds, running_seconds) {
            (true, Some(limit), Some(ran)) => Some(limit.saturating_sub(ran)),
            _ => None,
        };

        let mut timing = serde_json::json!({
            "created_at": created_at,
            "started_at": started_at,
            "finished_at": if is_terminal { finished_at } else { None },
            "walltime_seconds": walltime_seconds,
            "attempt_id":attempt_id,
            "agent_reason":agent_timing["reason"],
            "enqueued_at":agent_timing["enqueued_at"],
            "confirmation_wait_seconds": confirmation_wait,
            "confirmation_reason": confirmation_reason,
            "queued_seconds": queued_seconds,
            "running_seconds": running_seconds,
            "remaining_seconds": remaining_seconds,
        });
        if let Some(start) = submission_started_at {
            timing["submission_started_at"] = Value::from(start);
        }
        Some(timing)
    }
}

impl Api {
    pub fn with_administration(
        mut self,
        service: Arc<crate::administration::Service>,
    ) -> Result<Self, read_config::Error> {
        if !service.matches(&self.registry_root) {
            return Err(read_config::Error);
        }
        self.administration = Some(service);
        Ok(self)
    }
    pub fn administration(&self) -> Option<Arc<crate::administration::Service>> {
        self.administration.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn slurm_running_time_excludes_submission_and_delivery() {
        let run = json!({"created_at":"1970-01-01T00:00:00Z","backend":{"time":"00:15:00"}});
        let timing = |meta: Option<&Value>| {
            Api::timing_from_meta(
                run.as_object().unwrap(),
                RunKind::Slurm,
                Some("attempt-002"),
                "RUNNING".into(),
                meta,
                810,
            )
            .unwrap()
        };
        let mut meta = json!({
            "attempt_id":"attempt-002","state":"RUNNING",
            "started_at":"1970-01-01T00:00:10Z","elapsed_seconds":47
        });
        let active = timing(Some(&meta));
        assert_eq!(active["running_seconds"], 47);
        assert_eq!(active["remaining_seconds"], 853);
        assert_eq!(active["submission_started_at"], meta["started_at"]);
        assert!(active["started_at"].is_null());
        assert!(active["queued_seconds"].is_null());

        meta["elapsed_seconds"] = json!(0);
        assert_eq!(timing(Some(&meta))["remaining_seconds"], 900);
        meta["elapsed_seconds"] = json!(901);
        assert_eq!(timing(Some(&meta))["remaining_seconds"], 0);
        meta["state"] = json!("SUCCEEDED");
        let finished = timing(Some(&meta));
        assert_eq!(finished["running_seconds"], 901);
        assert!(finished["remaining_seconds"].is_null());

        meta["state"] = json!("RUNNING");
        meta["attempt_id"] = json!("attempt-001");
        let foreign = timing(Some(&meta));
        assert!(foreign["submission_started_at"].is_null());
        meta["attempt_id"] = json!("attempt-002");
        meta["elapsed_seconds"] = Value::Null;
        for unknown in [foreign, timing(Some(&meta)), timing(None)] {
            assert!(unknown["running_seconds"].is_null());
            assert!(unknown["remaining_seconds"].is_null());
        }
    }

    #[test]
    fn query_decoding_preserves_unicode_and_rejects_ambiguous_or_lossy_inputs() {
        let q = metric_query(Some(
            "name=%E8%AE%AD%E7%BB%83%2Floss&name=token&max_points=2",
        ))
        .unwrap();
        assert_eq!(q.names.unwrap(), vec!["训练/loss", "token"]);
        for q in [
            "name=%FF",
            "name=%GG",
            "name=%",
            "max_points=1&max_points=2",
            "format=records",
            "keys=loss",
            "unknown=x",
            "max_points=0",
        ] {
            assert!(metric_query(Some(q)).is_err(), "{q}");
        }
        for q in [
            "lines=0",
            "lines=-1",
            "lines=10001",
            "stream=foreign",
            "stream=both&stream=stderr",
            "secret=value",
        ] {
            assert!(log_query(Some(q)).is_err(), "{q}");
        }
        assert!(no_parameters(None).is_ok());
        assert!(no_parameters(Some("x=1")).is_err());
        assert_eq!(
            exact_identity("r::attempt-001").unwrap(),
            ("r".into(), "attempt-001".into())
        );
        for s in ["r", "r::latest", "r::attempt-001::x", "../r::attempt-001"] {
            assert!(exact_identity(s).is_err());
        }
    }
    #[test]
    fn known_secret_echo_detection_never_changes_scientific_content() {
        let secret = "1234567890123456789012345678901234567890";
        let numeric: Value = serde_json::from_str(secret).unwrap();
        for value in [
            json!({"note":format!("prefix-{secret}-suffix")}),
            json!({secret:2.5}),
            json!({"value":numeric}),
        ] {
            let original = value.clone();
            assert!(contains_secret(&value, secret));
            assert_eq!(value, original);
        }
        assert!(!contains_secret(
            &json!({"token":2.5,"password":3.5,"unit":"nats/token"}),
            secret
        ));
    }
}

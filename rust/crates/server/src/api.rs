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

mod local_runs;

pub enum View {
    Run,
    Attempts,
    Show { attempt: String },
    Logs { attempt: String, query: LogQuery },
    Metrics { attempt: String, query: MetricQuery },
    Collection { attempt: String },
}
pub struct Query {
    pub project: String,
    pub run: String,
    pub view: View,
}

/// Strict query decoding preserves valid Unicode without lossy replacement.
/// All invalid values return static errors rather than echoing request content.
pub(crate) fn parameters(raw: Option<&str>) -> Result<Vec<(String, String)>, Error> {
    let raw = raw.unwrap_or("");
    if raw.len() > 64 * 1024 {
        return Err(error(
            414,
            "READ_QUERY_LIMIT",
            "experiment query is too large",
        ));
    }
    for component in raw.split(['&', '=']) {
        let bytes = component.as_bytes();
        let mut position = 0;
        while position < bytes.len() {
            if bytes[position] == b'%' {
                if position + 2 >= bytes.len()
                    || !bytes[position + 1].is_ascii_hexdigit()
                    || !bytes[position + 2].is_ascii_hexdigit()
                {
                    return Err(invalid_query());
                }
                position += 3;
            } else {
                position += 1;
            }
        }
        percent_encoding::percent_decode_str(component)
            .decode_utf8()
            .map_err(|_| invalid_query())?;
    }
    Ok(url::form_urlencoded::parse(raw.as_bytes())
        .into_owned()
        .collect())
}
fn invalid_query() -> Error {
    error(422, "INVALID_READ_QUERY", "invalid experiment read query")
}
pub fn no_parameters(raw: Option<&str>) -> Result<(), Error> {
    if parameters(raw)?.is_empty() {
        Ok(())
    } else {
        Err(invalid_query())
    }
}
pub fn metric_query(raw: Option<&str>) -> Result<MetricQuery, Error> {
    let mut query = MetricQuery::default();
    let mut seen = std::collections::BTreeSet::new();
    let mut names = Vec::new();
    for (key, value) in parameters(raw)? {
        if key != "name" && !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "max_points" => query.max_points = value.parse().map_err(|_| invalid_query())?,
            "name" => names.push(value),
            _ => return Err(invalid_query()),
        }
    }
    query.names = (!names.is_empty()).then_some(names);
    query.validate()?;
    Ok(query)
}
pub fn log_query(raw: Option<&str>) -> Result<LogQuery, Error> {
    let mut query = LogQuery::default();
    let mut seen = std::collections::BTreeSet::new();
    for (key, value) in parameters(raw)? {
        if !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "stream" => {
                query.stream = match value.as_str() {
                    "both" => read_model::LogStream::Both,
                    "stdout" => read_model::LogStream::Stdout,
                    "stderr" => read_model::LogStream::Stderr,
                    _ => return Err(invalid_query()),
                }
            }
            "lines" => query.lines = value.parse().map_err(|_| invalid_query())?,
            "head" => {
                query.head = match value.as_str() {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(invalid_query()),
                }
            }
            _ => return Err(invalid_query()),
        }
    }
    query.validate()?;
    Ok(query)
}
pub fn exact_identity(identity: &str) -> Result<(String, String), Error> {
    let (run, attempt) = identity.rsplit_once("::").ok_or_else(invalid_query)?;
    validate_observation_id(run).map_err(|_| invalid_query())?;
    validate_attempt(attempt).map_err(|_| invalid_query())?;
    Ok((run.into(), attempt.into()))
}

pub struct ProjectRunsQuery {
    pub limit: usize,
    pub states: Option<BTreeSet<String>>,
    pub metrics: Vec<String>,
    pub prefix: Option<String>,
    pub group: Option<String>,
    pub executor: Option<String>,
}

pub struct ActiveRunsQuery {
    pub limit: usize,
    pub states: Option<BTreeSet<String>>,
    pub all_states: bool,
    pub group: Option<String>,
    pub executor: Option<String>,
    pub project: Option<String>,
}

pub fn project_runs_query(raw: Option<&str>) -> Result<ProjectRunsQuery, Error> {
    let mut limit: usize = 30;
    let mut states: Option<BTreeSet<String>> = None;
    let mut metrics: Vec<String> = Vec::new();
    let mut prefix: Option<String> = None;
    let mut group: Option<String> = None;
    let mut executor: Option<String> = None;
    let mut seen = BTreeSet::new();
    for (key, value) in parameters(raw)? {
        if key != "metric" && !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "limit" => {
                limit = value.parse().map_err(|_| invalid_query())?;
                if !(1..=500).contains(&limit) {
                    return Err(invalid_query());
                }
            }
            "state" => {
                let mut parsed = BTreeSet::new();
                for part in value.split(',').map(str::trim) {
                    if part.is_empty()
                        || part.len() > 32
                        || !part.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
                    {
                        return Err(invalid_query());
                    }
                    parsed.insert(part.to_ascii_lowercase());
                }
                states = Some(parsed);
            }
            "metric" => {
                for part in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if part.chars().count() > 128 || part.chars().any(|c| u32::from(c) < 32) {
                        return Err(invalid_query());
                    }
                    if !metrics.iter().any(|existing| existing == part) {
                        metrics.push(part.to_owned());
                    }
                }
                if metrics.len() > 16 {
                    return Err(invalid_query());
                }
            }
            "prefix" => {
                if value.is_empty()
                    || value.len() > 128
                    || !value
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                {
                    return Err(invalid_query());
                }
                prefix = Some(value);
            }
            "group" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                group = Some(value);
            }
            "executor" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                executor = Some(value);
            }
            _ => return Err(invalid_query()),
        }
    }
    Ok(ProjectRunsQuery {
        limit,
        states,
        metrics,
        prefix,
        group,
        executor,
    })
}

pub fn active_runs_query(raw: Option<&str>) -> Result<ActiveRunsQuery, Error> {
    let mut limit: usize = 50;
    let mut states: Option<BTreeSet<String>> = None;
    let mut all_states = false;
    let mut group: Option<String> = None;
    let mut executor: Option<String> = None;
    let mut project: Option<String> = None;
    let mut seen = BTreeSet::new();
    for (key, value) in parameters(raw)? {
        if !seen.insert(key.clone()) {
            return Err(invalid_query());
        }
        match key.as_str() {
            "limit" => {
                limit = value.parse().map_err(|_| invalid_query())?;
                if !(1..=500).contains(&limit) {
                    return Err(invalid_query());
                }
            }
            "state" => {
                if value.eq_ignore_ascii_case("all") {
                    all_states = true;
                } else {
                    let mut parsed = BTreeSet::new();
                    for part in value.split(',').map(str::trim) {
                        if part.is_empty()
                            || part.len() > 32
                            || !part.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
                        {
                            return Err(invalid_query());
                        }
                        parsed.insert(part.to_ascii_lowercase());
                    }
                    states = Some(parsed);
                }
            }
            "all_states" => {
                all_states = matches!(value.as_str(), "1" | "true");
            }
            "group" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                group = Some(value);
            }
            "executor" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                executor = Some(value);
            }
            "project" => {
                validate_id(&value).map_err(|_| invalid_query())?;
                project = Some(value);
            }
            _ => return Err(invalid_query()),
        }
    }
    Ok(ActiveRunsQuery {
        limit,
        states,
        all_states,
        group,
        executor,
        project,
    })
}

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
    note: Option<String>,
    is_terminal: bool,
}

pub struct Api {
    store: Store,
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
    fn ensure_active(&self, project: &str) -> Result<(), Error> {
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
    pub fn workspace_id(&self) -> &str {
        &self.workspace_id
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
    pub fn experiment_submissions(&self, project: &str, run: &str) -> Result<Value, Error> {
        if ml_exp_core::identity::validate_id(project).is_err()
            || ml_exp_core::identity::validate_observation_id(run).is_err()
        {
            return Err(invalid_query());
        }
        // Only a cloud Run has anything to list here, and cloud authority refuses the
        // layouts another backend's Run may use.
        let submissions = match &self.cloud {
            Some(cloud) if self.run_kind(project, run)? == RunKind::Cloud => {
                cloud.run_submissions(project, run)?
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
            error(
                404,
                "EXPERIMENT_NOT_FOUND",
                "the exact Run is unavailable in approved storage",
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
        self.journal_metrics(snapshot, attempt, false)
    }
    /// Only the latest metric observation, with the same identity checks as the
    /// full history: for status views whose history exceeds the read budget.
    fn latest_live_metric(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
    ) -> Result<Vec<Value>, Error> {
        self.journal_metrics(snapshot, attempt, true)
    }
    fn journal_metrics(
        &self,
        snapshot: &Snapshot,
        attempt: Option<&str>,
        latest_only: bool,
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
        if latest_only {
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
            let latest = records
                .latest_metric_observation(&guard, &scope)
                .map_err(why!(unavailable()))?;
            return Ok(latest
                .map(|latest| latest["observation"].clone())
                .into_iter()
                .collect());
        }
        records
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
            })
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
        projected.map_err(why!({
            error(
                409,
                "SUBMISSION_EVIDENCE_UNAVAILABLE",
                "native scheduler receipt cannot be projected onto this exact Attempt",
            )
        }))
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
        let value = match query.view {
            View::Run => {
                let attempt = snapshot.current_attempt_id.as_deref();
                // Status needs only the latest point. A history beyond the read
                // budget degrades to that point instead of failing the whole view.
                let (records, complete) = match self.live_metrics(&snapshot, attempt) {
                    Ok(records) => (records, true),
                    Err(error) if error.code == "METRIC_HISTORY_LIMIT" => {
                        (self.latest_live_metric(&snapshot, attempt)?, false)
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
                let records = self.live_metrics(&snapshot, Some(&attempt))?;
                read_model::attempt_metrics(
                    &snapshot,
                    &attempt,
                    &metric_query,
                    Some(LiveMetrics {
                        attempt_id: &attempt,
                        records: &records,
                        complete: true,
                    }),
                )?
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

    pub fn project_runs(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
    ) -> Result<Value, Error> {
        let limit = query.limit;
        let states = query.states.as_ref();
        let metric_columns = &query.metrics;
        let prefix = query.prefix.as_deref();
        let group_filter = query.group.as_deref();
        let executor_filter = query.executor.as_deref();
        let has_post_filter =
            states.is_some() || group_filter.is_some() || executor_filter.is_some();
        validate_id(project).map_err(|_| invalid_query())?;
        if !now_unix.is_finite() {
            return Err(error(
                503,
                "CLOCK_UNAVAILABLE",
                "observation clock is unavailable",
            ));
        }
        self.ensure_active(project)?;
        let discovery = if self.discovers_project(project) {
            Some(self.store.discover(project)?)
        } else {
            None
        };
        let references: Vec<_> = match &discovery {
            Some(found) => found
                .runs
                .iter()
                .map(|r| &r.reference)
                .filter(|r| prefix.is_none_or(|p| r.run_id.starts_with(p)))
                .collect(),
            None => self
                .runs
                .values()
                .filter(|r| r.project == project && prefix.is_none_or(|p| r.run_id.starts_with(p)))
                .collect(),
        };
        let parse_ts = |s: Option<&str>| -> Option<i64> {
            let s = s?;
            time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                .ok()
                .map(|t| t.unix_timestamp())
        };
        let _ = time::OffsetDateTime::from_unix_timestamp_nanos((now_unix * 1e9) as i128)
            .map_err(|_| invalid_query())?;

        let hydrate_run =
            |reference: &RunRef,
             fingerprint: u128,
             include_cloud_action: bool|
             -> Option<(CachedRunListRow, Option<crate::experiments::Snapshot>)> {
                let _guard = self
                    .fence
                    .existing_observation_guard(project, &reference.run_id)
                    .ok()?;
                let snapshot = self.store.snapshot_metadata(reference).ok()?;
                let kind = RunKind::of(&snapshot.run.metadata);
                let mut attempt_id = snapshot.current_attempt_id.clone();
                let mut state = read_model::run_summary(&snapshot, now_unix)
                    .ok()
                    .and_then(|v| v["scheduler_state"].as_str().map(str::to_owned))
                    .unwrap_or_else(|| "UNKNOWN".into());
                let mut executor = snapshot
                    .run
                    .metadata
                    .get("backend")
                    .and_then(|b| b["executor"].as_str())
                    .map(str::to_owned);
                let default_campaign = format!("run-{}", reference.run_id);
                let group = snapshot
                    .run
                    .metadata
                    .get("group")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| {
                        snapshot
                            .run
                            .metadata
                            .get("campaign")
                            .and_then(Value::as_str)
                            .filter(|c| !c.is_empty() && *c != default_campaign)
                            .map(str::to_owned)
                    });
                let mut gpus = snapshot
                    .run
                    .metadata
                    .get("resources")
                    .and_then(|r| r["gpus"].as_u64());
                let mut allocation = snapshot
                    .run
                    .metadata
                    .get("native_cloud")
                    .and_then(|nc| nc["scheduling"]["allocation"].as_str())
                    .map(str::to_owned);
                let mut created_at = snapshot
                    .run
                    .metadata
                    .get("created_at")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let mut started_at: Option<String> = None;
                let mut end_at: Option<String> = None;
                let mut note: Option<String> = None;

                if let Ok(Some(local)) = self.local_tracking_status(project, &reference.run_id) {
                    executor = Some("local".into());
                    if let Some(st) = local["status"].as_str() {
                        state = st.to_uppercase();
                    }
                } else if kind == RunKind::Cloud {
                    if let Some(cloud) = &self.cloud {
                        let meta_res = if include_cloud_action {
                            cloud.run_list_meta(project, &reference.run_id, attempt_id.as_deref())
                        } else {
                            cloud.run_list_meta_fast(
                                project,
                                &reference.run_id,
                                attempt_id.as_deref(),
                            )
                        };
                        if let Ok(Some(meta)) = meta_res {
                            if let Some(a) = meta["attempt_id"].as_str() {
                                attempt_id = Some(a.to_owned());
                            }
                            if let Some(st) = meta["state"].as_str() {
                                state = st.to_uppercase();
                            }
                            if let Some(alloc) = meta["allocation"].as_str() {
                                allocation = Some(alloc.to_owned());
                            }
                            if let Some(g) = meta["gpus"].as_u64() {
                                gpus = Some(g);
                            }
                            if let Some(b) = meta["backend_id"].as_str() {
                                executor = Some(b.to_owned());
                            }
                            if created_at.is_none() {
                                created_at = meta["created_at"].as_str().map(str::to_owned);
                            }
                            started_at = meta["started_at"].as_str().map(str::to_owned);
                            end_at = meta["worker_observed_at"].as_str().map(str::to_owned);
                            note = meta["queue_reason"]
                                .as_str()
                                .or_else(|| meta["startup_failure"].as_str())
                                .or_else(|| meta["provider_state"].as_str())
                                .map(str::to_owned);
                            let worker_live = matches!(
                                meta["worker_phase"].as_str(),
                                Some("STARTED" | "RUNNING" | "FINISHED")
                            );
                            if worker_live && matches!(state.as_str(), "QUEUED" | "STARTING") {
                                state = "RUNNING".into();
                                let stale_pre_run = note.as_deref().is_none_or(|n| {
                                    matches!(
                                        n.trim().to_ascii_lowercase().as_str(),
                                        "" | "envpreparing"
                                            | "creating"
                                            | "queuing"
                                            | "queued"
                                            | "initializing"
                                            | "pending"
                                            | "starting"
                                    )
                                });
                                if stale_pre_run {
                                    note = Some("Running (worker live)".into());
                                }
                            }
                        }
                    }
                } else if let Some(slurm) = &self.submissions {
                    if let Ok(Some(meta)) =
                        slurm.run_list_meta(project, &reference.run_id, attempt_id.as_deref())
                    {
                        if let Some(a) = meta["attempt_id"].as_str() {
                            attempt_id = Some(a.to_owned());
                        }
                        if let Some(st) = meta["state"].as_str() {
                            state = st.to_uppercase();
                        }
                        if let Some(g) = meta["gpus"].as_u64() {
                            gpus = Some(g);
                        }
                        if let Some(b) = meta["backend_id"].as_str() {
                            executor = Some(b.to_owned());
                        }
                        if let Some(p) = meta["partition"].as_str() {
                            allocation = Some(p.to_owned());
                        }
                        if created_at.is_none() {
                            created_at = meta["created_at"].as_str().map(str::to_owned);
                        }
                        started_at = meta["started_at"].as_str().map(str::to_owned);
                        end_at = meta["worker_observed_at"].as_str().map(str::to_owned);
                        note = meta["queue_reason"]
                            .as_str()
                            .or_else(|| meta["raw_state"].as_str())
                            .map(str::to_owned);
                    }
                }
                let created_unix = parse_ts(created_at.as_deref())
                    .or_else(|| parse_ts(started_at.as_deref()))
                    .unwrap_or(0);
                let is_terminal = matches!(state.as_str(), "SUCCEEDED" | "FAILED" | "CANCELLED");
                let entry = CachedRunListRow {
                    fingerprint,
                    created_unix,
                    attempt_id,
                    state,
                    executor,
                    group,
                    gpus,
                    allocation,
                    created_at,
                    started_at,
                    end_at,
                    note,
                    is_terminal,
                };
                if is_terminal {
                    if let Ok(mut guard) = self.run_list_cache.write() {
                        if guard.len() >= 20_000 {
                            guard.clear();
                        }
                        guard.insert(
                            (project.to_owned(), reference.run_id.clone()),
                            entry.clone(),
                        );
                    }
                }
                Some((entry, Some(snapshot)))
            };

        enum Candidate<'a> {
            Cached(
                Box<(CachedRunListRow, Option<crate::experiments::Snapshot>)>,
                &'a RunRef,
            ),
            Deferred(i64, u128, &'a RunRef),
            PendingPrep(i64, String, Box<Value>),
        }
        impl Candidate<'_> {
            fn sort_key(&self) -> (i64, &str) {
                match self {
                    Self::Cached(boxed, r) => (boxed.0.created_unix, r.run_id.as_str()),
                    Self::Deferred(ts, _, r) => (*ts, r.run_id.as_str()),
                    Self::PendingPrep(ts, run_id, _) => (*ts, run_id.as_str()),
                }
            }
        }

        let materialized_run_ids: std::collections::HashSet<&str> =
            references.iter().map(|r| r.run_id.as_str()).collect();
        let mut candidates: Vec<Candidate<'_>> = Vec::with_capacity(references.len());
        if let Some(cloud) = &self.cloud {
            if let Ok(preps) = cloud.pending_preparations(project) {
                let mut seen_prep_runs = std::collections::HashSet::new();
                for (mtime_unix, prep) in preps {
                    let Some(run_id) = prep["run_id"].as_str().map(str::to_owned) else {
                        continue;
                    };
                    if prefix.is_some_and(|p| !run_id.starts_with(p)) {
                        continue;
                    }
                    if materialized_run_ids.contains(run_id.as_str())
                        || !seen_prep_runs.insert(run_id.clone())
                    {
                        continue;
                    }
                    let runtime = &prep["runtime"];
                    let rt_status = runtime["status"].as_str().unwrap_or("");
                    let rt_phase = runtime["phase"]
                        .as_str()
                        .or_else(|| runtime["progress"]["phase"].as_str());
                    let build_error = &runtime["build_error"];
                    let err_code = build_error["code"].as_str();
                    let err_phase = build_error["phase"].as_str().or(rt_phase);
                    let started_at = runtime["progress"]["started_at"]
                        .as_str()
                        .or_else(|| build_error["started_at"].as_str())
                        .map(str::to_owned);
                    let (state, note) = if rt_status == "EXECUTING"
                        || matches!(err_code, Some("OCI_TO_SIF_EXECUTING" | "BUILD_EXECUTING"))
                    {
                        let desc = if err_phase == Some("OCI_TO_SIF")
                            || err_code == Some("OCI_TO_SIF_EXECUTING")
                        {
                            "converting OCI -> SIF".to_owned()
                        } else {
                            "building image on DSW".to_owned()
                        };
                        ("PREPARING_IMAGE".to_owned(), desc)
                    } else if rt_status == "RECONCILE_REQUIRED"
                        && err_code.is_some()
                        && !matches!(err_code, Some("OCI_TO_SIF_EXECUTING" | "BUILD_EXECUTING"))
                    {
                        let detail = build_error["stderr"]
                            .as_str()
                            .or_else(|| build_error["details"]["reason"].as_str())
                            .or(err_code)
                            .unwrap_or("image error");
                        let prefix = if err_phase == Some("OCI_TO_SIF") {
                            "OCI -> SIF failed"
                        } else {
                            "image build failed"
                        };
                        ("FAILED".to_owned(), format!("{prefix}: {detail}"))
                    } else if prep["phase"] == "DATA_PREPARATION" {
                        (
                            "PREPARING_IMAGE".to_owned(),
                            "materializing dataset".to_owned(),
                        )
                    } else {
                        (
                            "PREPARING_IMAGE".to_owned(),
                            "preparing environment".to_owned(),
                        )
                    };
                    if states.is_some_and(|wanted| !wanted.contains(&state.to_ascii_lowercase())) {
                        continue;
                    }
                    let prep_group = prep["frozen"]["group"].as_str();
                    if group_filter.is_some_and(|g| prep_group != Some(g)) {
                        continue;
                    }
                    let prep_executor = prep["frozen"]["executor"].as_str();
                    if executor_filter.is_some_and(|e| prep_executor != Some(e)) {
                        continue;
                    }
                    let start_ts = parse_ts(started_at.as_deref()).unwrap_or(mtime_unix);
                    let elapsed_seconds = if state == "PREPARING_IMAGE" && start_ts > 0 {
                        let now_i = now_unix as i64;
                        (now_i >= start_ts).then_some((now_i - start_ts) as u64)
                    } else {
                        None
                    };
                    let sort_ts = mtime_unix.max(start_ts);
                    let row = experiment_redact::redact_json(serde_json::json!({
                        "project": project,
                        "run_id": run_id,
                        "attempt_id": Value::Null,
                        "state": state,
                        "executor": prep["frozen"]["executor"],
                        "group": prep_group,
                        "gpus": prep["frozen"]["gpus"],
                        "allocation": prep["frozen"]["allocation"],
                        "step": Value::Null,
                        "latest_metric": Value::Null,
                        "metrics": {},
                        "created_at": started_at,
                        "elapsed_seconds": elapsed_seconds,
                        "queue_reason": note,
                    }));
                    candidates.push(Candidate::PendingPrep(sort_ts, run_id, Box::new(row)));
                }
            }
        }
        let matches_filters = |row: &CachedRunListRow| -> bool {
            if states.is_some_and(|wanted| !wanted.contains(&row.state.to_ascii_lowercase())) {
                return false;
            }
            if group_filter.is_some_and(|g| row.group.as_deref() != Some(g)) {
                return false;
            }
            if executor_filter.is_some_and(|e| row.executor.as_deref() != Some(e)) {
                return false;
            }
            true
        };
        for reference in references {
            let (fp, fallback_ts) = self.store.run_list_fingerprint(reference).unwrap_or((0, 0));
            let cached = self
                .run_list_cache
                .read()
                .ok()
                .and_then(|g| {
                    g.get(&(project.to_owned(), reference.run_id.clone()))
                        .cloned()
                })
                .filter(|c| c.is_terminal && c.fingerprint == fp && fp != 0);
            if let Some(row) = cached {
                if !matches_filters(&row) {
                    continue;
                }
                candidates.push(Candidate::Cached(Box::new((row, None)), reference));
                continue;
            }
            if !has_post_filter {
                // Fast-path: sort all runs by lightweight `run.json` created_at (no flock,
                // no attempts scan, no SQLite) and hydrate only the top `limit` runs below.
                let created_unix = self
                    .store
                    .run_created_at(reference)
                    .and_then(|s| parse_ts(Some(s.as_str())))
                    .unwrap_or(fallback_ts);
                candidates.push(Candidate::Deferred(created_unix, fp, reference));
            } else if let Some((row, snapshot)) = hydrate_run(reference, fp, false) {
                if !matches_filters(&row) {
                    continue;
                }
                candidates.push(Candidate::Cached(Box::new((row, snapshot)), reference));
            }
        }

        candidates.sort_by(|a, b| {
            let ka = a.sort_key();
            let kb = b.sort_key();
            kb.0.cmp(&ka.0).then_with(|| kb.1.cmp(ka.1))
        });
        let total_matched = candidates.len();
        let mut rows = Vec::new();
        let mut row_bytes = 2;
        for candidate in candidates.into_iter().take(limit) {
            let (mut row_meta, reference, snapshot_opt) = match candidate {
                Candidate::PendingPrep(_, _, row) => {
                    row_bytes = read_model::array_size(row_bytes, &row)?;
                    rows.push(*row);
                    continue;
                }
                Candidate::Cached(boxed, r) => (boxed.0, r, boxed.1),
                Candidate::Deferred(_, fp, r) => match hydrate_run(r, fp, true) {
                    Some((row, snap)) => (row, r, snap),
                    None => continue,
                },
            };
            // For active/filtered rows that skipped SQLite `actions.observe` during the
            // scan pass, enrich `started_at` now for the bounded `<= limit` rows only.
            if has_post_filter
                && row_meta.started_at.is_none()
                && !row_meta.is_terminal
                && self.cloud.is_some()
            {
                if let Some(cloud) = &self.cloud {
                    if let Ok(Some(meta)) = cloud.run_list_meta(
                        project,
                        &reference.run_id,
                        row_meta.attempt_id.as_deref(),
                    ) {
                        if let Some(s) = meta["started_at"].as_str() {
                            row_meta.started_at = Some(s.to_owned());
                        }
                    }
                }
            }
            let snapshot = match snapshot_opt {
                Some(s) => s,
                None => match self.store.snapshot_metadata(reference) {
                    Ok(s) => s,
                    Err(_) => continue,
                },
            };
            let is_active = matches!(
                row_meta.state.as_str(),
                "RUNNING" | "STARTING" | "QUEUED" | "BUILDING" | "PREPARING_IMAGE"
            );
            let elapsed_seconds = parse_ts(
                row_meta
                    .started_at
                    .as_deref()
                    .or(row_meta.created_at.as_deref()),
            )
            .and_then(|start| {
                let end = if is_active {
                    now_unix as i64
                } else {
                    parse_ts(row_meta.end_at.as_deref())?
                };
                (end >= start).then_some((end - start) as u64)
            });
            let latest_obs = self
                .latest_live_metric(&snapshot, row_meta.attempt_id.as_deref())
                .ok()
                .and_then(|mut v| v.pop())
                .unwrap_or(Value::Null);
            let mut step = latest_obs.get("step").cloned().unwrap_or(Value::Null);
            let latest_metric = if latest_obs.is_object() && latest_obs["name"].is_string() {
                serde_json::json!({
                    "name": latest_obs["name"],
                    "value": latest_obs["value"],
                })
            } else {
                Value::Null
            };
            if matches!(row_meta.state.as_str(), "STARTING" | "QUEUED")
                && (!step.is_null() || !latest_metric.is_null())
            {
                row_meta.state = "RUNNING".into();
                let stale_pre_run = row_meta.note.as_deref().is_none_or(|n| {
                    matches!(
                        n.trim().to_ascii_lowercase().as_str(),
                        "" | "envpreparing"
                            | "creating"
                            | "queuing"
                            | "queued"
                            | "initializing"
                            | "pending"
                            | "starting"
                    )
                });
                if stale_pre_run {
                    row_meta.note = Some("Running (metrics live)".into());
                }
            }
            let mut selected_metrics = serde_json::Map::new();
            if !metric_columns.is_empty() {
                if let Ok(records) = self.live_metrics(&snapshot, row_meta.attempt_id.as_deref()) {
                    for record in records.iter().rev() {
                        if step.is_null() {
                            if let Some(s) = record.get("step").filter(|v| !v.is_null()) {
                                step = s.clone();
                            }
                        }
                        if let Some(name) = record.get("name").and_then(Value::as_str) {
                            if metric_columns.iter().any(|wanted| wanted == name)
                                && !selected_metrics.contains_key(name)
                            {
                                selected_metrics.insert(
                                    name.to_owned(),
                                    record.get("value").cloned().unwrap_or(Value::Null),
                                );
                                if selected_metrics.len() == metric_columns.len() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            let row = experiment_redact::redact_json(serde_json::json!({
                "project": project,
                "run_id": snapshot.run_id,
                "attempt_id": row_meta.attempt_id,
                "state": row_meta.state,
                "executor": row_meta.executor,
                "group": row_meta.group,
                "gpus": row_meta.gpus,
                "allocation": row_meta.allocation,
                "step": step,
                "latest_metric": latest_metric,
                "metrics": selected_metrics,
                "created_at": row_meta.created_at,
                "elapsed_seconds": elapsed_seconds,
                "queue_reason": row_meta.note,
            }));
            row_bytes = read_model::array_size(row_bytes, &row)?;
            rows.push(row);
        }

        let payload = serde_json::json!({
            "project": project,
            "group": group_filter,
            "total_matched": total_matched,
            "metric_columns": metric_columns,
            "runs": rows,
        });
        read_model::encoded_size(&payload)?;
        Ok(payload)
    }

    /// Aggregate active (or filtered) Runs across all active configured Projects,
    /// with a per-executor / per-allocation GPU & NPU usage summary.
    pub fn active_runs(&self, query: &ActiveRunsQuery, now_unix: f64) -> Result<Value, Error> {
        if !now_unix.is_finite() {
            return Err(error(
                503,
                "CLOCK_UNAVAILABLE",
                "observation clock is unavailable",
            ));
        }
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
            .filter(|p| visible.as_ref().is_none_or(|vis| vis.contains(p)))
            .filter(|p| query.project.as_deref().is_none_or(|wanted| wanted == p))
            .collect();

        let effective_states = if query.all_states {
            None
        } else if let Some(explicit) = &query.states {
            Some(explicit.clone())
        } else {
            Some(
                [
                    "running",
                    "starting",
                    "queued",
                    "building",
                    "preparing_image",
                ]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            )
        };

        let per_project_query = ProjectRunsQuery {
            limit: query.limit.min(200),
            states: effective_states,
            metrics: Vec::new(),
            prefix: None,
            group: query.group.clone(),
            executor: query.executor.clone(),
        };

        let mut all_rows: Vec<Value> = Vec::new();
        let mut projects_scanned: usize = 0;
        for project in &known {
            projects_scanned += 1;
            if let Ok(doc) = self.project_runs(project, &per_project_query, now_unix) {
                if let Some(runs) = doc["runs"].as_array() {
                    all_rows.extend(runs.iter().cloned());
                }
            }
        }

        let parse_ts = |s: Option<&str>| -> i64 {
            s.and_then(|v| {
                time::OffsetDateTime::parse(v, &time::format_description::well_known::Rfc3339)
                    .ok()
                    .map(|t| t.unix_timestamp())
            })
            .unwrap_or(0)
        };
        all_rows.sort_by(|a, b| {
            let ta = parse_ts(a["created_at"].as_str());
            let tb = parse_ts(b["created_at"].as_str());
            tb.cmp(&ta)
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
                .then_with(|| a["run_id"].as_str().cmp(&b["run_id"].as_str()))
        });

        let total_matched = all_rows.len();
        let mut by_executor: BTreeMap<String, (u64, u64, BTreeMap<String, u64>)> = BTreeMap::new();
        let mut total_gpus: u64 = 0;
        for row in &all_rows {
            let exec = row["executor"].as_str().unwrap_or("unknown").to_owned();
            let gpus = row["gpus"].as_u64().unwrap_or(0);
            let alloc = row["allocation"].as_str().unwrap_or("default").to_owned();
            total_gpus = total_gpus.saturating_add(gpus);
            let entry = by_executor
                .entry(exec)
                .or_insert_with(|| (0, 0, BTreeMap::new()));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(gpus);
            if gpus > 0 {
                *entry.2.entry(alloc).or_insert(0) += gpus;
            }
        }
        let by_executor_json: serde_json::Map<String, Value> = by_executor
            .into_iter()
            .map(|(exec, (runs_cnt, gpus_cnt, allocs))| {
                (
                    exec,
                    serde_json::json!({
                        "runs": runs_cnt,
                        "gpus": gpus_cnt,
                        "by_allocation": allocs,
                    }),
                )
            })
            .collect();

        all_rows.truncate(query.limit);
        let payload = serde_json::json!({
            "runs": all_rows,
            "total_matched": total_matched,
            "projects_scanned": projects_scanned,
            "group": query.group,
            "executor": query.executor,
            "project": query.project,
            "summary": {
                "total_runs": total_matched,
                "total_gpus": total_gpus,
                "by_executor": by_executor_json,
            },
        });
        read_model::encoded_size(&payload)?;
        Ok(payload)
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
        let parse_rfc3339 = |raw: Option<&str>| -> Option<i64> {
            let s = raw?;
            time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                .ok()
                .map(|dt| dt.unix_timestamp())
        };
        let run_meta = &snapshot.run.metadata;
        let attempt_id = snapshot.current_attempt_id.as_deref();
        let mut created_at = run_meta
            .get("created_at")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut started_at: Option<String> = None;
        let mut finished_at: Option<String> = None;
        let mut state = read_model::run_summary(snapshot, now_unix)
            .ok()
            .and_then(|v| v["scheduler_state"].as_str().map(str::to_owned))
            .unwrap_or_else(|| "UNKNOWN".into());

        if kind == RunKind::Cloud {
            if let Some(cloud) = &self.cloud {
                if let Ok(Some(meta)) = cloud.run_list_meta(project, run_id, attempt_id) {
                    if let Some(st) = meta["state"].as_str() {
                        state = st.to_uppercase();
                    }
                    if created_at.is_none() {
                        created_at = meta["created_at"].as_str().map(str::to_owned);
                    }
                    started_at = meta["started_at"].as_str().map(str::to_owned);
                    finished_at = meta["worker_observed_at"].as_str().map(str::to_owned);
                }
            }
        } else if let Some(slurm) = &self.submissions {
            if let Ok(Some(meta)) = slurm.run_list_meta(project, run_id, attempt_id) {
                if let Some(st) = meta["state"].as_str() {
                    state = st.to_uppercase();
                }
                if created_at.is_none() {
                    created_at = meta["created_at"].as_str().map(str::to_owned);
                }
                started_at = meta["started_at"].as_str().map(str::to_owned);
                finished_at = meta["worker_observed_at"].as_str().map(str::to_owned);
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

        if created_at.is_none() && started_at.is_none() && walltime_seconds.is_none() {
            return None;
        }

        let now_i = now_unix as i64;
        let created_ts = parse_rfc3339(created_at.as_deref());
        let started_ts = parse_rfc3339(started_at.as_deref());
        let finished_ts = parse_rfc3339(finished_at.as_deref());
        let is_running = state == "RUNNING";
        let is_queued = matches!(
            state.as_str(),
            "QUEUED" | "PENDING" | "STARTING" | "BUILDING" | "PREPARING_IMAGE"
        );
        let is_terminal = matches!(
            state.as_str(),
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "PREEMPTED" | "TIMEOUT"
        );

        let queued_seconds = match (created_ts, started_ts) {
            (Some(c), Some(s)) if !is_queued => (s >= c).then_some((s - c) as u64),
            (Some(c), _) if is_queued => (now_i >= c).then_some((now_i - c) as u64),
            _ => None,
        };
        let running_seconds = if is_running {
            started_ts
                .or(created_ts)
                .and_then(|s| (now_i >= s).then_some((now_i - s) as u64))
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

        Some(serde_json::json!({
            "created_at": created_at,
            "started_at": started_at,
            "finished_at": if is_terminal { finished_at } else { None },
            "walltime_seconds": walltime_seconds,
            "queued_seconds": queued_seconds,
            "running_seconds": running_seconds,
            "remaining_seconds": remaining_seconds,
        }))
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

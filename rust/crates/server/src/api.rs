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

mod journal;
mod lookup;
mod reading;
mod recent;
pub use reading::contains_secret;
pub use recent::journal_binding_matches;
use recent::run_shape_summary;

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
    /// Empties the log of the Action database, where this server has one.
    pub fn empty_action_log(&self) -> Option<Result<(), crate::operations::Error>> {
        let actions = self.actions.as_ref()?;
        Some(actions.database().empty_log())
    }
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
                let projects = service.snapshot()?.projects;
                return Err(error(
                    404,
                    "PROJECT_INACTIVE",
                    if projects.iter().any(|known| known.project == project) {
                        "this Project is paused or archived; `ml-exp project list` shows its state"
                    } else {
                        "no Project has that exact name, and upper and lower case differ; `ml-exp project list` shows the names"
                    },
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
}

#[cfg(test)]
mod tests;

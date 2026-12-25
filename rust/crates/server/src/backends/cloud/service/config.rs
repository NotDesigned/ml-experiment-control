use crate::backends::cloud::{self, adapter::Profile};
use ml_exp_core::cloud::{self as domain, pai::Allocation, run::Runtime};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};
pub(crate) const RUN_CREATION_REQUIRES_EXCHANGE: &str = "CLOUD_RUN_CREATION_REQUIRES_EXCHANGE";
pub(crate) const BACKEND_RETIRED: &str = "CLOUD_BACKEND_RETIRED";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub executor: String,
    pub profile: Profile,
    pub run_root: String,
    #[serde(default)]
    pub credentials_file: Option<PathBuf>,
    pub registry_auth_file: Option<PathBuf>,
    pub runtimes: BTreeMap<String, Runtime>,
    pub data_root: Option<String>,
    #[serde(default)]
    pub datasets: Vec<ml_exp_core::datasets::Receipt>,
    #[serde(default)]
    pub imports: Vec<ml_exp_core::datasets::import::Config>,
    pub collector: Option<Profile>,
    /// Immutable Python 3 image for the independent, zero-GPU OSS verifier.
    #[serde(default)]
    pub oss_import_image: Option<String>,
    /// Limits of a new CPU job on `collector`, for result sync and storage maintenance.
    #[serde(default)]
    pub result_job: domain::exchange::ResultJobLimits,
    #[serde(default)]
    pub allocation: Allocation,
    /// Optional PAI RAM UserId for attributing self guaranteed GPU usage in `backend`.
    #[serde(default)]
    pub self_user_id: Option<String>,
    /// Optional per-user guaranteed GPU cap on this PAI quota (used for `backend` and `--allocation auto`).
    #[serde(default)]
    pub self_guaranteed_gpu_cap: Option<u64>,
    /// Optional per-user CPU role cap on this PAI quota (e.g. `200`, shown in `backend`).
    #[serde(default)]
    pub self_cpu_cap: Option<u64>,
    /// Pre-staged read-only shared datasets available on this executor (surfaced in `ml-exp data ls --shared` and `--preflight`).
    #[serde(default)]
    pub shared_datasets: Vec<ml_exp_core::datasets::SharedDataset>,
    #[serde(default = "timeout")]
    pub timeout_seconds: u32,
}
fn timeout() -> u32 {
    30
}
impl Definition {
    pub fn data_root(&self) -> cloud::Result<String> {
        let value = match &self.data_root {
            Some(p) => p.clone(),
            None => format!(
                "{}/datasets",
                Path::new(&self.run_root)
                    .parent()
                    .and_then(Path::to_str)
                    .ok_or_else(cloud::Error::configuration)?
            ),
        };
        if !ml_exp_core::datasets::root_path(&value)
            || value == self.run_root
            || value.starts_with(&format!("{}/", self.run_root))
            || self.run_root.starts_with(&format!("{value}/"))
        {
            return Err(cloud::Error::configuration());
        }
        Ok(value)
    }
    pub fn storage_layout(&self) -> cloud::Result<domain::launch::StorageLayout> {
        let mount: PathBuf = match &self.profile {
            Profile::Pai(_) => "/mnt/workspace".into(),
            Profile::Agent(p) => p.work_root.clone().into(),
        };
        let storage = domain::launch::StorageLayout {
            mount,
            runs: self.run_root.clone().into(),
            datasets: self.data_root()?.into(),
        };
        storage
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        Ok(storage)
    }
    pub fn target(&self) -> cloud::Result<ml_exp_core::slurm::helper::Target> {
        let profile_sha256 = self.profile.digest()?;
        let storage_scope = format!(
            "sha256:{}",
            ml_exp_core::canonical::digest(
                &serde_json::json!({"profile":profile_sha256,"run_root":self.run_root})
            )
            .map_err(why!(cloud::Error::configuration()))?
        );
        Ok(ml_exp_core::slurm::helper::Target {
            backend_id: self.executor.clone(),
            profile_sha256,
            storage_scope,
        })
    }
    pub fn validate(&self) -> cloud::Result<()> {
        ml_exp_core::identity::validate_id(&self.executor)
            .map_err(why!(cloud::Error::configuration()))?;
        self.profile.validate()?;
        if let Some(image) = &self.oss_import_image {
            let Some(collector) = self.collector.as_ref().and_then(Profile::try_pai) else {
                return Err(cloud::Error::configuration());
            };
            if collector.max_cpus < 2 || collector.max_memory_gb < 4 {
                return Err(cloud::Error::configuration());
            }
            domain::Job {
                project: "check".into(),
                run_id: "oss-import-check".into(),
                attempt_id: "attempt-001".into(),
                submission_token: "0".repeat(32),
                source_id: format!("source.{}", "0".repeat(64)),
                image: image.clone(),
                command: vec!["python3".into(), "--version".into()],
                gpus: 0,
                cpus: 2,
                memory_gb: 4,
                max_time_seconds: 3600,
                priority: 5,
                read_only_storage: true,
                oss_mounts: BTreeMap::new(),
            }
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        }
        let limits = &self.result_job;
        if limits.cpus == 0
            || limits.memory_gb == 0
            || limits.max_time_seconds == 0
            || limits.max_time_seconds > 1000 * 3600
            || self
                .collector
                .as_ref()
                .and_then(Profile::try_pai)
                .is_some_and(|p| {
                    limits.cpus > p.max_cpus
                        || limits.memory_gb > p.max_memory_gb
                        || limits.max_time_seconds > domain::pai::MAX_JOB_SECONDS
                })
        {
            return Err(cloud::Error::configuration());
        }
        if let Some(collector) = &self.collector {
            collector.validate()?;
            let (Some(training), Some(copy)) = (self.profile.try_pai(), collector.try_pai()) else {
                return Err(cloud::Error::configuration());
            };
            if training.region != copy.region
                || training.workspace_id != copy.workspace_id
                || training.storage != copy.storage
                || training.vpc != copy.vpc
            {
                return Err(cloud::Error::configuration());
            }
        }
        if !(1..=120).contains(&self.timeout_seconds)
            || !ml_exp_core::managed::absolute(Path::new(&self.run_root))
            || self.runtimes.len() > 4096
        {
            return Err(cloud::Error::configuration());
        }
        let data_root = self.data_root()?;
        match &self.profile {
            Profile::Pai(p) => {
                if self.credentials_file.is_none()
                    || p.storage.is_none()
                    || !self.run_root.starts_with("/mnt/workspace/")
                    || !data_root.starts_with("/mnt/workspace/")
                {
                    return Err(cloud::Error::configuration());
                }
            }
            Profile::Agent(p) => {
                let prefix = format!("{}/", p.work_root);
                if p.executor != self.executor
                    || !self.run_root.starts_with(&prefix)
                    || !data_root.starts_with(&prefix)
                {
                    return Err(cloud::Error::configuration());
                }
            }
        }
        if self.datasets.len() > 4096 {
            return Err(cloud::Error::configuration());
        }
        let target = self.target()?;
        let mut identities = BTreeSet::new();
        for receipt in &self.datasets {
            receipt
                .bind(&receipt.project, &target, &data_root)
                .map_err(why!(cloud::Error::configuration()))?;
            if !identities.insert((&receipt.project, &receipt.asset_id)) {
                return Err(cloud::Error::configuration());
            }
        }
        if self.imports.len() > 4096 {
            return Err(cloud::Error::configuration());
        }
        for import in &self.imports {
            import
                .validate()
                .map_err(why!(cloud::Error::configuration()))?;
            if import.root != data_root
                || import.target != target
                || !identities.insert((&import.project, &import.definition.sha256))
            {
                return Err(cloud::Error::configuration());
            }
        }
        for (id, runtime) in &self.runtimes {
            runtime
                .validate()
                .map_err(why!(cloud::Error::configuration()))?;
            if id != &runtime.runtime_id {
                return Err(cloud::Error::configuration());
            }
        }
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub schema_version: u32,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub allow_run_creation: bool,
    pub backends: Vec<Definition>,
    pub exchange: Option<ExchangeSettings>,
    pub artifacts: Option<crate::objects::Settings>,
    pub builds: Option<super::engine::builds::Settings>,
    pub debug: Option<super::engine::debug::Settings>,
    #[serde(default)]
    pub polling: ml_exp_core::polling::Policy,
    #[serde(default)]
    pub checkpoint_archive: CheckpointArchive,
}
/// Admission-time checkpoint lifecycle governance for cloud executors.
/// Disabled by default (`enforce: false`) so existing setups keep working until opted in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CheckpointPolicy {
    /// Enforce checkpoint management rules when authoring new cloud Runs.
    pub enforce: bool,
    /// Minimum GPU count subject to checkpoint management enforcement (default: 1).
    pub min_gpus: u32,
    /// Minimum walltime in seconds subject to enforcement (default: 1800 = 30m).
    pub min_walltime_seconds: u64,
    /// Reject `keep_state = true` when `checkpoint_glob` is unset (default: true).
    pub require_glob_for_keep_state: bool,
    /// Maximum simultaneous unpurged `keep_state` Attempts allowed per Project (`0` = unlimited).
    pub max_keep_state_per_project: u32,
}
impl Default for CheckpointPolicy {
    fn default() -> Self {
        Self {
            enforce: false,
            min_gpus: 1,
            min_walltime_seconds: 1800,
            require_glob_for_keep_state: true,
            max_keep_state_per_project: 0,
        }
    }
}

/// Object-store copies of registered checkpoints, and the purge of an ended Attempt's
/// `state/` once every copy is verified. Copies need `artifacts` and `exchange`; the
/// purge also needs the backend's `collector`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CheckpointArchive {
    /// Seconds from the moment every condition holds to the automatic purge. 0 purges
    /// at once. `ml-exp run purge-state` never waits.
    pub purge_delay_seconds: u64,
    /// The server starts the purge itself. `false` leaves only the explicit command.
    pub automatic_purge: bool,
    /// The most bytes a second one Attempt's worker sends to the object store while
    /// its training runs and after. 0 is no limit.
    pub upload_bytes_per_second: u64,
    /// Seconds after a terminal Attempt whose worker never reported its end is
    /// automatically synced once to OSS and purged. `None` disables unfinished TTL purge.
    pub unfinished_purge_delay_seconds: Option<u64>,
    /// Admission-time checkpoint lifecycle governance policy.
    pub policy: CheckpointPolicy,
}
impl Default for CheckpointArchive {
    fn default() -> Self {
        Self {
            purge_delay_seconds: 15 * 60,
            automatic_purge: true,
            upload_bytes_per_second: 64 * 1024 * 1024,
            unfinished_purge_delay_seconds: Some(48 * 3600),
            policy: CheckpointPolicy::default(),
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExchangeSettings {
    pub public_url: String,
    pub signing_key_file: PathBuf,
}
impl Settings {
    /// Validate private dependencies without opening any durable store or
    /// sending a provider request. This does not establish network readiness.
    pub fn check_references(self) -> cloud::Result<()> {
        super::engine::check_configuration(self)
    }
    pub fn load(path: &Path) -> cloud::Result<Self> {
        let bytes = ml_exp_io::read_private(path, 4 * 1024 * 1024, true)
            .map_err(why!(cloud::Error::configuration()))?;
        Self::from_slice(&bytes)
    }
    pub fn from_slice(bytes: &[u8]) -> cloud::Result<Self> {
        let value = domain_json(bytes)?;
        if lists_sensecore(&value) {
            crate::why::record_static(
                file!(),
                line!(),
                "SenseCore support was removed; delete every SenseCore backend, collector, \
                 data copier and debug profile from the cloud configuration",
                &(),
            );
            return Err(cloud::Error {
                code: BACKEND_RETIRED.into(),
                http_status: None,
                uncertain: false,
            });
        }
        let settings: Self =
            serde_json::from_value(value).map_err(why!(cloud::Error::configuration()))?;
        if settings.schema_version != 1
            || (settings.backends.is_empty()
                && settings.builds.is_none()
                && settings.debug.is_none()
                && settings.exchange.is_none())
            || settings.backends.len() > 64
            || !settings.polling.validate()
            || (settings.builds.is_none()
                && settings.backends.iter().any(|b| {
                    !b.profile.is_agent() && b.runtimes.is_empty() && b.oss_import_image.is_none()
                }))
        {
            return Err(cloud::Error::configuration());
        }
        // Every worker fetches its package through the exchange, so a Run authored
        // without one could never start. Refuse before anything is committed.
        if settings.allow_run_creation && settings.exchange.is_none() {
            return Err(cloud::Error {
                code: RUN_CREATION_REQUIRES_EXCHANGE.into(),
                http_status: None,
                uncertain: false,
            });
        }
        let mut ids = BTreeSet::new();
        for backend in &settings.backends {
            backend.validate()?;
            if !ids.insert(&backend.executor) {
                return Err(cloud::Error::configuration());
            }
        }
        Ok(settings)
    }
}
/// SenseCore support was removed. A configuration that still names it is refused with
/// its own code, rather than as an unknown provider among other schema errors.
fn lists_sensecore(value: &serde_json::Value) -> bool {
    let sensecore = |profile: &serde_json::Value| {
        profile["provider"]
            .as_str()
            .is_some_and(|provider| provider.starts_with("sensecore"))
    };
    let backends = value["backends"].as_array().into_iter().flatten();
    let debug = value["debug"]["profiles"].as_object().into_iter().flatten();
    backends
        .flat_map(|backend| {
            [
                &backend["profile"],
                &backend["collector"],
                &backend["data_copier"],
            ]
        })
        .chain(debug.map(|(_, definition)| &definition["profile"]))
        .any(sensecore)
}
fn domain_json(bytes: &[u8]) -> cloud::Result<serde_json::Value> {
    ml_exp_core::json::mapping(bytes)
        .map(serde_json::Value::Object)
        .map_err(why!(cloud::Error::configuration()))
}

use super::{Definition, Settings};
use crate::{
    backends::cloud::{
        self, Client, Credentials,
        action::Runner,
        adapter::{Adapter, Shared},
        lock_diagnostics,
        outbox::Outbox,
    },
    deletion::RunFence,
    operations::{self, ClaimContext, Execute},
    projects, read_config, sources,
};
use ml_exp_core::{
    canonical,
    cloud::{
        action::{self, Execution},
        run,
    },
    first_submission::native::{self, Approval, Binding, creation},
    operations::FrozenFiles,
    slurm::helper,
};
use ml_exp_io::directory::{Directory, FileLock, LockOptions, Wait};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

mod opening;
pub(super) use opening::check_configuration;

const NAME: &str = "cloud-submissions";
const LOCK: &str = ".cloud-runs.lock";
struct Backend {
    definition: Definition,
    adapter: Adapter<Shared>,
    collector: Option<Adapter<Shared>>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Prepared {
    pub(super) execution: Execution,
    pub(super) plan: Value,
    pub(super) approval: Approval,
}
pub struct Service {
    // Slurm already holds an Arc to this service for signing. Avoid a cycle.
    registration_source:
        std::sync::OnceLock<std::sync::Weak<dyn crate::checkpoints::RegistrationSource>>,
    settings: read_config::Settings,
    workspace: String,
    pub(super) directory: Directory,
    pub(super) slots: Directory,
    pub(super) actions: operations::Store,
    pub(super) outbox: Outbox,
    sync_outbox: Outbox,
    fence: RunFence,
    sources: Arc<sources::Service>,
    lifecycle: Option<Arc<projects::Service>>,
    backends: std::sync::RwLock<BTreeMap<String, Arc<Backend>>>,
    agent_broker: Arc<agent::AgentBroker>,
    enabled: bool,
    creation: bool,
    tracking: ml_exp_core::tracking::RoutingSettings,
    exchange: Option<exchange::Authority>,
    objects: Option<crate::objects::Store>,
    builds: Option<builds::Settings>,
    active_builds: Arc<std::sync::Mutex<std::collections::BTreeSet<String>>>,
    debug: Option<debug::Runtime>,
    lock_holder: lock_diagnostics::Holder,
    pub(super) polling: ml_exp_core::polling::Policy,
    pub(super) archive: super::config::CheckpointArchive,
    /// Slot filenames already confirmed terminal in the outbox; skipped on
    /// subsequent observer discovery passes without touching SQLite or disk.
    pub(super) settled_slots: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Slot filenames whose metric gap waits, and the files that said so.
    waiting_gaps: std::sync::Mutex<std::collections::HashMap<String, metric_gap::GapInputs>>,
    /// Preparation `.setup.json` IDs already submitted (and auto-submit settled);
    /// skipped on subsequent `pending_preparations` and auto-submit scans without touching disk.
    pub(super) settled_setups: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Cached immutable Attempt metadata + terminal PURGED state keyed by slot filename,
    /// speeding up `storage_inventory` and `count_unpurged_keep_state`.
    storage_slot_cache:
        std::sync::Mutex<std::collections::HashMap<String, state_purge::CachedSlotMeta>>,
    public_directories: std::sync::Mutex<oss_datasets::PublicDirectories>,
    /// Held by the one caller that asks the bucket for those names.
    asking_directories: std::sync::Mutex<()>,
    /// Slot filenames that can never trigger an automatic preemption retry.
    pub(super) settled_preempt_slots: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Actions whose automatic retry/fallback failed with a permanent evidence
    /// mismatch (e.g. legacy worker schema), excluded from further observer retries.
    pub(super) failed_auto_retries: std::sync::Mutex<std::collections::HashSet<String>>,
    /// When this process last read from the provider that the job of an Action had not ended.
    seen_alive: std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>,
}
pub(super) fn op(error: operations::Error) -> cloud::Error {
    if matches!(error, operations::Error::NotFound) {
        return missing();
    }
    cloud::Error {
        code: "CLOUD_ACTION_UNAVAILABLE".into(),
        http_status: None,
        uncertain: false,
    }
}
pub(super) fn io(_: std::io::Error) -> cloud::Error {
    cloud::Error::evidence()
}
/// A failed request to the object store. A worker takes a refusal as final and ends, so a
/// store that did not answer must not look like one.
fn store_io(error: std::io::Error) -> cloud::Error {
    if !crate::objects::may_pass(&error) {
        return io(error);
    }
    cloud::Error {
        code: "OBJECT_STORE_UNAVAILABLE".into(),
        http_status: Some(503),
        uncertain: false,
    }
}
fn encode(value: &impl Serialize) -> cloud::Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(why!(cloud::Error::evidence()))
}
pub(super) fn read(dir: &Directory, name: &str) -> cloud::Result<Value> {
    let bytes = dir.read_whole(OsStr::new(name)).map_err(io)?;
    let value = Value::Object(
        ml_exp_core::json::own_mapping(&bytes).map_err(why!(cloud::Error::evidence()))?,
    );
    if encode(&value)? != bytes {
        return Err(cloud::Error::evidence());
    }
    Ok(value)
}
fn write(dir: &Directory, name: &str, value: &impl Serialize) -> cloud::Result<()> {
    dir.publish_new(OsStr::new(name), &encode(value)?)
        .map_err(io)
}
fn missing() -> cloud::Error {
    cloud::Error {
        code: "CLOUD_SUBMISSION_NOT_FOUND".into(),
        http_status: Some(404),
        uncertain: false,
    }
}
/// One signed REST client for one adapter of this backend.
fn client_transport(definition: &Definition) -> cloud::Result<Shared> {
    let creds_path = definition
        .credentials_file
        .as_ref()
        .ok_or_else(cloud::Error::configuration)?;
    let credentials = Credentials::load(creds_path)?;
    if !credentials.matches_profile(&definition.profile) {
        return Err(cloud::Error::configuration());
    }
    let mut client = Client::new(
        credentials,
        Duration::from_secs(definition.timeout_seconds.into()),
    )?;
    if let Some(path) = &definition.registry_auth_file {
        client = client.with_registry_auth(path)?;
    }
    Ok(Arc::new(client))
}
/// A short hold answers its neighbours with a short delay rather than a failure.
const LOCK_WAIT: Duration = Duration::from_secs(5);

impl Service {
    pub(crate) fn attach_registration_source(
        &self,
        source: Arc<dyn crate::checkpoints::RegistrationSource>,
    ) {
        let _ = self.registration_source.set(Arc::downgrade(&source));
    }
    pub fn initialize(settings: &read_config::Settings) -> cloud::Result<()> {
        settings
            .validate()
            .map_err(why!(cloud::Error::configuration()))?;
        let (root, _) = read_config::workspace(&settings.registry_root)
            .map_err(why!(cloud::Error::configuration()))?;
        let directory = root.create_new_child(OsStr::new(NAME)).map_err(io)?;
        directory
            .create_new_child(OsStr::new("slots"))
            .map_err(io)?;
        directory
            .create_new_regular(OsStr::new(LOCK))
            .map_err(io)?
            .sync_all()
            .map_err(io)?;
        directory
            .create_new_child(OsStr::new("effects"))
            .map_err(io)?;
        Outbox::initialize(&settings.registry_root.join(NAME).join("effects"))?;
        directory
            .create_new_child(OsStr::new("sync-effects"))
            .map_err(io)?;
        Outbox::initialize(&settings.registry_root.join(NAME).join("sync-effects"))?;
        operations::Store::open(settings.registry_root.join("actions")).map_err(op)?;
        crate::checkpoints::Store::open(&settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?;
        Ok(())
    }
    pub fn open(
        settings: read_config::Settings,
        config: Settings,
        sources: Arc<sources::Service>,
        lifecycle: Option<Arc<projects::Service>>,
        tracking: ml_exp_core::tracking::RoutingSettings,
    ) -> cloud::Result<Self> {
        Self::open_using(
            settings,
            config,
            sources,
            lifecycle,
            tracking,
            &client_transport,
        )
    }
    /// Test seam: every adapter of every backend sends through `transport`, and
    /// no credential file is read. Debug sessions and image builds keep their
    /// own `Client` and do not pass through this seam.
    #[doc(hidden)]
    pub fn open_with_transport(
        settings: read_config::Settings,
        config: Settings,
        sources: Arc<sources::Service>,
        lifecycle: Option<Arc<projects::Service>>,
        tracking: ml_exp_core::tracking::RoutingSettings,
        transport: Shared,
    ) -> cloud::Result<Self> {
        Self::open_using(settings, config, sources, lifecycle, tracking, &|_| {
            Ok(transport.clone())
        })
    }
}

mod actions;
pub(super) mod agent;
mod artifacts;
mod authority;
pub(super) mod authorship;
pub(super) mod builds;
mod checkpoint_archive;
mod clock;
mod derived;
mod diagnostics;
pub(super) mod exchange;
mod observation;
mod rebuild;
mod retry;
pub mod startup_failure;
mod state_purge;
pub use state_purge::PurgeMode;
mod synchronization;

mod datasets;
mod oss_datasets;
mod oss_import;

pub(super) mod debug;

mod capacity;
mod data_copies;
mod data_delivery;
mod exec;
pub use exec::EphemeralExecRequest;
mod maintenance;
mod materialization;
mod metric_gap;
mod preparations;
pub use preparations::{Armed, Continue, ExternalExecutors};
mod renewal;
mod sync_jobs;
pub(super) use sync_jobs::has_ended;

use crate::{
    backends::slurm::{
        SshConfig,
        action::{Execute, Runner},
    },
    deletion::RunFence,
    experiments::{self, EvidenceDocument, RunRef},
    operations::{self, ClaimContext},
    projects, read_config, sources,
};
use ml_exp_core::{
    canonical,
    first_submission::native::{self, Approval, Binding, Prepared, Profile, Runtime},
    operations::FrozenFiles,
    slurm::helper,
};
use ml_exp_io::directory::{Directory, FileLock, LockOptions, effective_uid};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    sync::{Arc, atomic::AtomicBool},
};

const NAMESPACE: &str = "submissions";
const LOCK: &str = ".submissions.lock";
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("native submission configuration or retained workspace is invalid")]
    Configuration,
    #[error("native submission preparation is busy; query the existing Run before retry")]
    Busy,
    #[error("no native preparation is recorded for this Run")]
    Missing,
    #[error("remote worker evidence is temporarily unavailable; retained evidence is unchanged")]
    ObservationUnavailable,
    #[error(
        "remote worker history conflicts with its accepted sample; previous evidence is retained"
    )]
    ObservationConflict,
    #[error("attempt has not ended and drained its metrics")]
    DerivedRunNotEnded,
    #[error("backend results cannot be verified, collected or streamed")]
    ArtifactsUnavailable,
    #[error("archive not yet published")]
    ArtifactsPending,
    #[error("scheduler confirmation pending")]
    ArtifactNeedsReconciliation,
    #[error("artifact handshake timed out")]
    ArtifactTimeout,
    #[error("incomplete artifact control frame")]
    ArtifactIncomplete,
    #[error("artifact SSH channel unavailable")]
    ArtifactTransport,
    #[error("the generated archive has been released after a verified download")]
    ArtifactsReleased,
    #[error("checkpoint files or ready marker cannot be verified on backend storage")]
    CheckpointUnavailable,
    #[error("the exact registered checkpoint is unavailable")]
    CheckpointMissing,
    #[error("checkpoint registry or frozen checkpoint identity is invalid")]
    CheckpointConflict,
    #[error(
        "dataset transfer is unconfirmed; resume the same asset identity; no scheduler operation was issued"
    )]
    DatasetUnavailable,
    #[error("dataset uploads are not configured for this executor")]
    DatasetUnsupported,
    #[error("the exact dataset is not registered for this Project and backend")]
    DatasetMissing,
    #[error("approved Run, first Attempt, source or runtime evidence is unavailable or changed")]
    Authority,
    #[error(
        "the first-submission identity is already bound to a different request; no new effect is permitted"
    )]
    Conflict,
    #[error("native submission execution is disabled")]
    Disabled,
    #[error("native Run creation is disabled for this Project")]
    RunCreationDisabled,
    #[error("native preparation may have been saved; query the same Run before retry")]
    Uncertain,
    #[error(
        "the worker or code this Run froze is not confirmed on the cluster's shared storage; no scheduler operation was issued"
    )]
    DeliveryUnavailable,
    #[error("Slurm gateway delivery failed: {0:?}")]
    DeliveryGateway(ml_exp_core::slurm::delivery::DeliveryFailure),
    #[error(
        "a delivered worker or code on the cluster's shared storage differs from its frozen identity; it is never overwritten, and no scheduler operation was issued"
    )]
    DeliveryRefused,
    #[error("this server does not keep the worker this Run froze")]
    WorkerUnavailable,
    #[error(transparent)]
    Admission(#[from] native::Error),
    #[error(transparent)]
    Action(#[from] operations::Error),
    #[error(transparent)]
    Runner(#[from] crate::backends::slurm::action::Error),
}
type Result<T> = std::result::Result<T, Error>;

/// Constructed only by the trusted operator/builder shell. A runtime entry is
/// an already-published code image and SIF materialization, not client evidence.
pub struct Backend {
    pub profile: Profile,
    pub ssh: SshConfig,
    pub runtimes: BTreeMap<String, Runtime>,
    pub data_helper_config: Option<String>,
    pub script_preparation: bool,
    pub delivery: Option<ml_exp_core::slurm::delivery::Settings>,
    pub worker_binary: Option<std::path::PathBuf>,
    pub worker_sha256: Option<String>,
    pub platform: Option<String>,
    pub accelerator: Option<String>,
    pub device_model: Option<String>,
    pub default_runtime: Option<String>,
    pub shared_datasets: Vec<ml_exp_core::datasets::SharedDataset>,
}
pub use crate::runs::Context;
pub struct Service {
    settings: read_config::Settings,
    workspace: String,
    directory: Directory,
    slots: Directory,
    evidence: experiments::Store,
    fence: RunFence,
    actions: operations::Store,
    sources: Arc<sources::Service>,
    lifecycle: Option<Arc<projects::Service>>,
    backends: BTreeMap<String, Backend>,
    enabled: bool,
    run_creation_enabled: bool,
    creation_roots: BTreeMap<String, Directory>,
    tracking: ml_exp_core::tracking::RoutingSettings,
    runtime_builder: Option<Arc<dyn RuntimeBuilder>>,
    checkpoint_polling: AtomicBool,
    checkpoint_queue: std::sync::Mutex<checkpoint_sync::Queues>,
    /// Settled `(project, run_id, attempt_id)` keys skipped in O(1) on subsequent
    /// Slurm background discovery passes.
    settled_attempts: std::sync::Mutex<std::collections::HashSet<(String, String, String)>>,
    /// Per-backend delivery mutexes so idempotent SSH worker/code transfers serialize
    /// per cluster without holding the global `.submissions.lock` across slow transfers.
    delivery_locks: std::sync::Mutex<BTreeMap<String, Arc<std::sync::Mutex<()>>>>,
    dispatchers: std::sync::OnceLock<BTreeMap<String, dispatch::Lane>>,
    /// Deduplicated SSH gateway health state (`ONLINE` / `OFFLINE` / `UNKNOWN`).
    gateway_health: Arc<std::sync::RwLock<BTreeMap<String, health::GatewayHealth>>>,
}
/// A Runtime this backend does not list in its configuration but may have had
/// built for it, and the workers those builds keep. This is all Slurm asks of
/// whoever keeps the builds.
pub trait RuntimeBuilder: Send + Sync {
    fn checkpoint_upload(
        &self,
        _document: &Value,
    ) -> Result<ml_exp_core::slurm::staging::CheckpointSync> {
        Err(Error::CheckpointUnavailable)
    }
    fn verify_upload(&self, _document: &Value, _parts: &[u64]) -> Result<bool> {
        Err(Error::CheckpointUnavailable)
    }
    fn supports_archive_restore(&self) -> bool {
        false
    }
    fn archived_checkpoint(
        &self,
        _project: &str,
        _executor: &str,
        _reference: &ml_exp_core::checkpoints::Reference,
    ) -> Result<(Value, ml_exp_core::checkpoints::archive::Receipt)> {
        Err(Error::CheckpointUnavailable)
    }
    /// Ephemeral GET grants. Never serialized into a Run, Action or diagnostic.
    fn checkpoint_urls(
        &self,
        _document: &Value,
        _receipt: &ml_exp_core::checkpoints::archive::Receipt,
    ) -> Result<Vec<String>> {
        Err(Error::CheckpointUnavailable)
    }
    fn slurm_runtime(&self, project: &str, executor: &str, id: &str) -> Result<Runtime>;
    /// The worker a new Run freezes, when every release's worker is kept to deliver.
    /// None keeps Slurm jobs on the worker in their image.
    fn current_worker(&self) -> Option<String> {
        None
    }
    /// The kept copy of one worker, proven to have that hash: its size and an open file.
    fn worker_file(&self, sha256: &str) -> Result<(u64, std::fs::File)> {
        let _ = sha256;
        Err(Error::WorkerUnavailable)
    }
}
struct Facts {
    reference: RunRef,
    run: Value,
    attempt: Value,
    binding: Binding,
    scheduler_state: String,
    submitted: bool,
    backend: String,
    runtime: String,
}
impl Backend {
    pub(super) fn validate(&self) -> Result<()> {
        self.profile.validate()?;
        if !self.profile.launcher.is_apptainer()
            && (!self.profile.kind.is_slurm()
                || self.delivery.is_none()
                || self.script_preparation
                || self.runtimes.is_empty()
                || !self.shared_datasets.is_empty()
                || self.runtimes.values().any(|rt| !rt.is_host_runtime()))
        {
            return Err(Error::Configuration);
        }
        self.ssh.validate().map_err(why!(Error::Configuration))?;
        if let Some(path) = &self.data_helper_config {
            let mut data = self.ssh.clone();
            data.helper_config_path = path.clone();
            data.validate().map_err(why!(Error::Configuration))?;
        }
        if let Some(delivery) = &self.delivery {
            delivery
                .validate(
                    &self.profile.mount_root,
                    &self.profile.run_root,
                    &self.profile.data_root,
                )
                .map_err(why!(Error::Configuration))?;
        }
        if self.profile.target != self.ssh.target
            || self.profile.ssh_alias != self.ssh.target_alias
            || self.runtimes.len() > 4096
            || self
                .runtimes
                .iter()
                .any(|(id, runtime)| id != &runtime.runtime_id)
            || self.worker_binary.is_some() != self.worker_sha256.is_some()
            || self
                .worker_binary
                .as_ref()
                .is_some_and(|p| !ml_exp_core::managed::absolute(p))
            || self
                .worker_sha256
                .as_deref()
                .is_some_and(|sha| !helper::valid_digest(sha))
            || self
                .default_runtime
                .as_deref()
                .is_some_and(|id| !self.runtimes.contains_key(id))
        {
            return Err(Error::Configuration);
        }
        Ok(())
    }
    /// Open and hash-verify this backend's per-architecture worker binary (e.g. `aarch64`),
    /// when configured. Returns `Ok(None)` if this backend delegates to the shared worker store.
    pub(super) fn worker_file(&self, sha256: &str) -> Result<Option<(u64, std::fs::File)>> {
        let (Some(path), Some(expected)) = (&self.worker_binary, &self.worker_sha256) else {
            return Ok(None);
        };
        if expected != sha256 {
            return Ok(None);
        }
        let mut file = std::fs::File::open(path).map_err(why!(Error::WorkerUnavailable))?;
        let (actual, length) =
            ml_exp_io::artifacts::hash(&mut file).map_err(why!(Error::WorkerUnavailable))?;
        if format!("sha256:{actual}") != sha256 {
            return Err(Error::WorkerUnavailable);
        }
        use std::io::Seek;
        file.seek(std::io::SeekFrom::Start(0))
            .map_err(why!(Error::WorkerUnavailable))?;
        Ok(Some((length, file)))
    }
    fn fingerprint(&self) -> Result<String> {
        let ssh = &self.ssh;
        let configuration = ml_exp_io::read_private(&ssh.config_file, 1024 * 1024, true)
            .map_err(why!(Error::Authority))?;
        let hosts = ml_exp_io::read_private(&ssh.known_hosts_file, 1024 * 1024, true)
            .map_err(why!(Error::Authority))?;
        let value = json!({"target":ssh.target,"binary":ssh.ssh_binary,"config_path":ssh.config_file,
            "config_sha256":helper::sha256_bytes(&configuration),"known_hosts_path":ssh.known_hosts_file,"known_hosts_sha256":helper::sha256_bytes(&hosts),
            "alias":ssh.target_alias,"helper":ssh.helper_path,"helper_config":ssh.helper_config_path,"cwd":ssh.local_cwd,"agent":ssh.agent_socket,
            "timeout_nanos":ssh.budget.timeout.as_nanos().to_string(),"connect_timeout":ssh.budget.connect_timeout_seconds,
            "termination_grace_nanos":ssh.budget.termination_grace.as_nanos().to_string(),"drain_grace_nanos":ssh.budget.drain_grace.as_nanos().to_string()});
        canonical::protocol_identity(&value).map_err(why!(Error::Configuration))
    }
}
mod artifacts;
mod authority;
mod background;
mod cancellation;
mod checkpoint_sync;
mod checkpoints;
mod creation;
mod datasets;
mod delivery;
mod dispatch;
mod experiment_preparations;
mod history;
mod journal;
mod observation;
mod preparation;
mod retention;
mod retry;
mod scheduler;

impl Service {
    pub fn enabled(&self) -> bool {
        self.enabled
    }
    pub fn matches_configuration(
        &self,
        registry: &std::path::Path,
        files: &BTreeMap<String, std::path::PathBuf>,
        workspace: &str,
        sources: Option<&Arc<sources::Service>>,
        lifecycle: Option<&Arc<projects::Service>>,
        read_scope_sha256: &str,
    ) -> bool {
        self.settings.registry_root == registry
            && self
                .settings
                .identity()
                .is_ok_and(|scope| scope == read_scope_sha256)
            && self.workspace == workspace
            && self
                .settings
                .projects
                .iter()
                .map(|p| (p.project.clone(), p.project_file.clone()))
                .collect::<BTreeMap<_, _>>()
                == *files
            && sources.is_some_and(|source| Arc::ptr_eq(source, &self.sources))
            && match (&self.lifecycle, lifecycle) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
    /// Resolve only the original immutable slot; a lost response is not a new
    /// preparation request and this lookup never allocates a replacement ID.
    pub fn for_run(&self, project: &str, run: &str, now: &str) -> Result<Value> {
        self.validate_workspace(project, run)?;
        let prepared = self.saved(project, run)?.ok_or(Error::Missing)?;
        self.get(
            prepared.plan["action_id"]
                .as_str()
                .ok_or(Error::Authority)?,
            now,
        )
    }
    pub fn for_attempt(&self, project: &str, run: &str, attempt: &str, now: &str) -> Result<Value> {
        self.validate_workspace(project, run)?;
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or(Error::Missing)?;
        self.get(
            prepared.plan["action_id"]
                .as_str()
                .ok_or(Error::Authority)?,
            now,
        )
    }
    /// Explicit offline bootstrap only. Existing namespaces are never repaired
    /// or reset. Ordinary open/GET has no initialization side effects.
    pub fn initialize(settings: &read_config::Settings) -> Result<()> {
        settings.validate().map_err(why!(Error::Configuration))?;
        let (root, _) =
            read_config::workspace(&settings.registry_root).map_err(why!(Error::Configuration))?;
        let namespace = root
            .create_new_child(OsStr::new(NAMESPACE))
            .map_err(why!(Error::Configuration))?;
        namespace
            .create_new_child(OsStr::new("slots"))
            .map_err(why!(Error::Configuration))?;
        let lock = namespace
            .create_new_regular(OsStr::new(LOCK))
            .map_err(why!(Error::Configuration))?;
        lock.sync_all().map_err(why!(Error::Configuration))?;
        operations::Store::open(settings.registry_root.join("actions"))?;
        crate::checkpoints::Store::open(&settings.registry_root)
            .map_err(why!(Error::Configuration))?;
        Ok(())
    }
    pub fn open(
        settings: read_config::Settings,
        sources: Arc<sources::Service>,
        lifecycle: Option<Arc<projects::Service>>,
        backends: Vec<Backend>,
        enabled: bool,
    ) -> Result<Self> {
        settings.validate().map_err(why!(Error::Configuration))?;
        let (root, workspace) =
            read_config::workspace(&settings.registry_root).map_err(why!(Error::Configuration))?;
        let files = settings
            .projects
            .iter()
            .map(|p| (p.project.clone(), p.project_file.clone()))
            .collect();
        if !sources.matches_configuration(
            &settings.registry_root,
            &files,
            &workspace,
            lifecycle.as_ref(),
        ) || lifecycle
            .as_ref()
            .is_some_and(|l| !l.matches_configuration(&settings.registry_root, &files, &workspace))
            || backends.is_empty()
            || backends.len() > 64
        {
            return Err(Error::Configuration);
        }
        let mut bindings = BTreeMap::new();
        let mut aliases = std::collections::BTreeSet::new();
        for backend in backends {
            backend.validate()?;
            if !aliases.insert((
                backend.profile.ssh_alias.clone(),
                backend.profile.partition.clone(),
            )) || bindings
                .insert(backend.profile.target.backend_id.clone(), backend)
                .is_some()
            {
                return Err(Error::Configuration);
            }
        }
        let directory = root
            .child(OsStr::new(NAMESPACE), false)
            .map_err(why!(Error::Configuration))?;
        let slots = directory
            .child(OsStr::new("slots"), false)
            .map_err(why!(Error::Configuration))?;
        directory
            .open_regular_read(OsStr::new(LOCK))
            .map_err(why!(Error::Configuration))?;
        let actions = operations::Store::open_existing(settings.registry_root.join("actions"))?;
        let fence = RunFence::new(&settings.registry_root);
        let evidence = settings
            .open_store(fence.clone())
            .map_err(why!(Error::Configuration))?;
        Ok(Self {
            settings,
            workspace,
            directory,
            slots,
            evidence,
            fence,
            actions,
            sources,
            lifecycle,
            backends: bindings,
            enabled,
            run_creation_enabled: false,
            creation_roots: BTreeMap::new(),
            tracking: ml_exp_core::tracking::RoutingSettings::default(),
            runtime_builder: None,
            checkpoint_polling: AtomicBool::new(false),
            checkpoint_queue: Default::default(),
            settled_attempts: Default::default(),
            delivery_locks: Default::default(),
            dispatchers: Default::default(),
            gateway_health: Default::default(),
        })
    }
    fn delivery_lock(&self, backend_id: &str) -> Arc<std::sync::Mutex<()>> {
        let mut map = self
            .delivery_locks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Arc::clone(
            map.entry(backend_id.to_owned())
                .or_insert_with(|| Arc::new(std::sync::Mutex::new(()))),
        )
    }
    fn public(&self, snapshot: Value, now: &str) -> Result<Value> {
        let view = ml_exp_core::operations::submission_view(&snapshot, now)
            .map_err(operations::Error::from)?;
        crate::renewal::decorate(&self.slots, view).map_err(why!(Error::Authority))
    }
    pub fn action_kind(&self, action: &str) -> Result<ml_exp_core::records::ActionKind> {
        Ok(ml_exp_core::records::ActionKind::of(
            &self.actions.observe(action)?,
        ))
    }
    pub fn get(&self, action: &str, now: &str) -> Result<Value> {
        let prepared = self.load(action)?;
        let phase = self.dispatch_phase(action);
        let snapshot = self.actions.observe(action)?;
        let mut result = self.public(snapshot, now)?;
        if let Some(phase) =
            phase.filter(|_| matches!(result["status"].as_str(), Some("PREPARED" | "EXECUTING")))
        {
            result["dispatch_phase"] = json!(phase);
            result["ready"] = json!(false);
            result["next_action"] = json!("WAIT");
        } else if result["status"] == "PREPARED" {
            if let Some(reason) = self.delivery_failure(&prepared) {
                result["delivery_failure"] = json!(reason);
            }
        }
        if let Some(state) = self.cancellation_state(&prepared)? {
            result["cancellation"] = json!(state);
        }
        if let Some(saved) = self.scheduler_observation(&prepared)? {
            result["execution"]["result"]["observation"] = json!(saved.observation);
            result["native_scheduler_observation"] = json!(true);
        }
        result["background_observation"] = self.polling_status(&prepared)?;
        if result["execution"]["result"]["observation"]["status"]["state"] == "SUCCEEDED" {
            result["run_state"] = json!(self.completion_state(&prepared)?);
        }
        Ok(result)
    }
    pub fn execute(
        &self,
        action: &str,
        confirmation: &str,
        reason: &str,
        context: Context<'_>,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        if !self.enabled {
            return Err(Error::Disabled);
        }
        // Keep the transfer reservation until the execution claim has settled.
        // A second request cannot reopen the incoming copy while it is moved.
        let restore_lock;
        let _restore_guard;
        // Idempotent preparation, before acquiring the global submission lock or reaching
        // the scheduler: the worker and code this Attempt froze, placed and proven on shared
        // storage. Serialized per backend so slow SSH transfers on one cluster never cause
        // 503 SUBMISSION_BUSY on other clusters or concurrent polling/prep requests.
        if confirmation == format!("EXECUTE {action}")
            && self.actions.observe(action)?["execution"]["status"] == "PREPARED"
        {
            let prepared = self.load(action)?;
            let facts = self.facts(&prepared.binding.project, &prepared.binding.run_id)?;
            if facts.binding != prepared.binding
                || facts.scheduler_state != "NOT_SUBMITTED"
                || facts.submitted
            {
                return Err(Error::Authority);
            }
            let backend = self
                .backends
                .values()
                .find(|b| b.profile.target == prepared.request.intent().target)
                .ok_or(Error::Authority)?;
            self.check(&prepared)?;
            // A large restore must not hold up code delivery for unrelated jobs.
            if facts
                .attempt
                .get(ml_exp_core::slurm::staging::ARCHIVE)
                .is_some()
            {
                restore_lock =
                    self.delivery_lock(&format!("restore/{}", backend.profile.target.backend_id));
                _restore_guard = restore_lock.try_lock().map_err(|_| Error::Busy)?;
            }
            let lock = self.delivery_lock(&backend.profile.target.backend_id);
            let _delivery_guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.actions.observe(action)?["execution"]["status"] == "PREPARED" {
                self.set_phase(
                    action,
                    ml_exp_core::slurm::delivery::DispatchPhase::DeliveringWorker,
                );
                let delivery = self.deliver(backend, &prepared, cancelled);
                drop(_delivery_guard);
                let delivery = delivery.and_then(|_| {
                    if facts
                        .attempt
                        .get(ml_exp_core::slurm::staging::ARCHIVE)
                        .is_some()
                    {
                        self.set_phase(
                            action,
                            ml_exp_core::slurm::delivery::DispatchPhase::RestoringCheckpoints,
                        );
                    }
                    self.deliver_restore(backend, &prepared, &facts.attempt, cancelled)
                });
                if let Err(cause) = self.note_delivery(&prepared, &delivery) {
                    crate::why::record_static(
                        file!(),
                        line!(),
                        "could not save Slurm delivery diagnostic",
                        &cause,
                    );
                }
                delivery?;
            }
        }
        self.set_phase(
            action,
            ml_exp_core::slurm::delivery::DispatchPhase::Submitting,
        );
        // Held through the provider call and durable finish. A later explicit
        // reconcile can distinguish a dead claimant from an executor in flight.
        let _execution_lock = self.lock()?;
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        if self.actions.observe(action)?["execution"]["status"] == "PREPARED" {
            let facts = self.facts(&prepared.binding.project, &prepared.binding.run_id)?;
            if facts.binding != prepared.binding
                || facts.scheduler_state != "NOT_SUBMITTED"
                || facts.submitted
            {
                return Err(Error::Authority);
            }
        }
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == prepared.request.intent().target)
            .ok_or(Error::Authority)?;
        let files = FrozenFiles {
            execution_campaign_sha256: Some(prepared.binding.run_sha256.clone()),
            execution_manifest_sha256: Some(prepared.request.intent().manifest_sha256.clone()),
        };
        self.check(&prepared)?;
        let check = || {
            self.still_live(&guard, &prepared.binding.project, &prepared.binding.run_id)
                .map_err(why!(crate::backends::slurm::action::Error::Guard))
        };
        // A queued transfer may have crossed the approval deadline. Claim using
        // the actual clock, never the time at which delivery was accepted.
        let at_claim;
        let context = if self.dispatch_phase(action).is_some() {
            at_claim = projects::transition_context().map_err(why!(Error::Configuration))?;
            Context {
                now: &at_claim.0,
                transition_id: &at_claim.1,
                ..context
            }
        } else {
            context
        };
        let snapshot = Runner {
            actions: &self.actions,
            ssh: &backend.ssh,
        }
        .execute(
            &prepared.request,
            Execute {
                action_id: action,
                confirmation,
                files: &files,
                claim: ClaimContext {
                    now: context.now,
                    transition_id: context.transition_id,
                    pid: std::process::id(),
                    reason,
                },
            },
            &check,
            cancelled,
        )?;
        self.public(snapshot, context.now)
    }
    /// Read original ledger/owned scheduler evidence only. This never submits.
    pub fn reconcile(&self, action: &str, now: &str, cancelled: &AtomicBool) -> Result<Value> {
        let _execution_lock = self.lock()?;
        let prepared = self.load(action)?;
        if self.dispatch_phase(action).is_some() {
            return self.get(action, now);
        }
        if self.actions.observe(action)?["execution"]["status"] == "EXECUTING" {
            let mut identity = [0u8; 16];
            getrandom::fill(&mut identity).map_err(why!(Error::Configuration))?;
            self.recover_interrupted(
                action,
                now,
                &format!("{:032x}", u128::from_be_bytes(identity)),
            )?;
        }
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == prepared.request.intent().target)
            .ok_or(Error::Authority)?;
        let check = || {
            self.still_live(&guard, &prepared.binding.project, &prepared.binding.run_id)
                .map_err(why!(crate::backends::slurm::action::Error::Guard))
        };
        let snapshot = Runner {
            actions: &self.actions,
            ssh: &backend.ssh,
        }
        .reconcile(action, &check, cancelled)?;
        self.public(snapshot, now)
    }
    /// Explicit interrupted-claim recovery. The caller must be offline or hold
    /// the exclusive service execution lock, as reconcile does. GET/open never
    /// calls this. It records uncertainty and issues no provider request.
    pub fn recover_interrupted(
        &self,
        action: &str,
        now: &str,
        transition_id: &str,
    ) -> Result<Value> {
        self.load(action)?;
        let snapshot = self.actions.observe(action)?;
        if let Some(transition) = ml_exp_core::operations::interrupted(&snapshot["execution"], now)
            .map_err(operations::Error::from)?
        {
            self.actions
                .commit(action, &transition, transition_id, now)?;
        }
        self.public(self.actions.observe(action)?, now)
    }
}

impl Service {
    pub fn with_runtime_builder(mut self, builder: Option<Arc<dyn RuntimeBuilder>>) -> Self {
        self.runtime_builder = builder;
        self
    }
    fn runtime(&self, project: &str, executor: &str, id: &str) -> Result<Runtime> {
        let backend = self.backends.get(executor).ok_or(Error::Authority)?;
        if let Some(runtime) = backend.runtimes.get(id) {
            return Ok(runtime.clone());
        }
        self.runtime_builder
            .as_ref()
            .ok_or(Error::Authority)?
            .slurm_runtime(project, executor, id)
    }
}

mod capacity;
mod exec;
pub use exec::SlurmExecRequest;
mod health;
mod maintenance;

mod renewal;

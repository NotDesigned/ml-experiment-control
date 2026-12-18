//! A cloud image starts one sealed native worker. Only the outer shell creates
//! directories or starts processes; this module compiles and checks values.
use super::*;
use crate::{launch, managed};
use std::path::PathBuf;

pub const MAX_PACKAGE_BYTES: usize = 8 * 1024 * 1024;
/// The largest worker a job may fetch; a release's is about 8 MiB.
pub const MAX_WORKER_BYTES: u64 = 64 * 1024 * 1024;
/// Under the Attempt root: where delivered code lives and the working directory.
pub const CODE: &str = "code";

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub root: PathBuf,
    /// A Run may provision only descendants of this approved mounted root.
    pub storage: StorageLayout,
    pub manifest: launch::Manifest,
    pub config: managed::Config,
    pub worker_sha256: String,
    pub channel: super::exchange::Channel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_context: Option<crate::checkpoints::Context>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<crate::datasets::import::Config>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<crate::artifacts::publication::Policy>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub result_upload: bool,
    /// The frozen source the worker must fetch before this Attempt starts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_source_id: Option<String>,
    /// Frozen with the Run: this worker copies each registered checkpoint to the
    /// object store, and a restore reads its own delivered copy of the generation.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub checkpoint_archive: bool,
    /// When `true` alongside `checkpoint_archive`, skip mid-training OSS/S3 uploads and
    /// archive ONLY the highest-step final checkpoint when training finishes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub checkpoint_archive_final_only: bool,
    /// Optional `$STATE_DIR`-relative glob pattern (e.g. `work/train/checkpoints/step_*.pt`)
    /// watched by the worker's background sidecar thread to hash, register, and archive
    /// checkpoints off the training thread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_glob: Option<String>,
}
/// Pure storage plan. The mount itself must already exist; no provider or local
/// filesystem operation is permitted by this value alone.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageLayout {
    pub mount: PathBuf,
    pub runs: PathBuf,
    pub datasets: PathBuf,
}
impl StorageLayout {
    pub fn validate(&self) -> Result<()> {
        for path in [&self.mount, &self.runs, &self.datasets] {
            if !managed::absolute(path) || path.components().count() > 128 {
                return Err(Error("cloud storage path"));
            }
        }
        if self.mount.parent().is_none()
            || self.runs == self.mount
            || self.datasets == self.mount
            || !self.runs.starts_with(&self.mount)
            || !self.datasets.starts_with(&self.mount)
            || self.runs.starts_with(&self.datasets)
            || self.datasets.starts_with(&self.runs)
        {
            return Err(Error("cloud storage scope"));
        }
        Ok(())
    }
}
impl Package {
    /// Attach only exact trusted receipts. Dataset paths point directly at
    /// immutable shared-storage trees, with no symlink or API-host copy.
    pub fn attach(
        &mut self,
        data_root: &str,
        datasets: Vec<crate::datasets::Mount>,
        checkpoint: Option<Value>,
    ) -> Result<()> {
        if !crate::datasets::root_path(data_root) {
            return Err(Error("cloud data root"));
        }
        crate::datasets::mounts(&datasets).map_err(|_| Error("cloud input receipts"))?;
        let project = &self.manifest.identity.project;
        self.manifest
            .environment
            .insert("DATA_DIR".into(), format!("{data_root}/{project}"));
        if !datasets.is_empty() {
            self.manifest.environment.insert(
                "DATASETS_JSON".into(),
                crate::datasets::paths_json(&datasets).map_err(|_| Error("dataset mapping"))?,
            );
        }
        if let Some(value) = &checkpoint {
            let plan = crate::checkpoints::restore_plan(value, None)
                .map_err(|_| Error("cloud restore plan"))?;
            // A Run that copies checkpoints restores from the Attempt's own copy, which
            // the worker delivers before training; any other reads the original.
            let state_root = if self.checkpoint_archive {
                crate::checkpoints::archive::restore_root(
                    &self.config.attempt_root,
                    &plan.checkpoint_id,
                )
                .map_err(|_| Error("cloud restore plan"))?
                .to_str()
                .ok_or(Error("cloud restore path"))?
                .to_owned()
            } else {
                plan.state_root.clone()
            };
            self.manifest.environment.extend([
                ("RESUME_DIR".into(), plan.resume_dir(&state_root)),
                ("RESUME_CHECKPOINT_ID".into(), plan.checkpoint_id),
                ("RESUME_STEP".into(), plan.step.to_string()),
            ]);
        }
        self.config.datasets = datasets;
        self.config.checkpoint_restore = checkpoint;
        self.config
            .local_binding
            .as_mut()
            .ok_or(Error("local binding"))?
            .sha256 = helper::sha256_bytes(
            &self
                .manifest
                .encode()
                .map_err(|_| Error("launch manifest"))?,
        )[7..]
            .into();
        self.validate()
    }
    /// Attach operator/Agent-registered pre-staged shared dataset mounts (`DATASETS_JSON`,
    /// `SHARED_DATASETS_JSON`, and `ML_EXP_SHARED_<ALIAS>`).
    pub fn attach_shared_datasets(&mut self, shared: BTreeMap<String, String>) -> Result<()> {
        if shared.is_empty() {
            return Ok(());
        }
        if shared.len() > 32 {
            return Err(Error("cloud shared datasets"));
        }
        let mut normalized = BTreeMap::new();
        for (name, raw_path) in shared {
            crate::identity::validate_id(&name).map_err(|_| Error("cloud shared datasets"))?;
            let path = crate::datasets::normalize_shared_path(&raw_path)
                .map_err(|_| Error("cloud shared datasets"))?;
            normalized.insert(name, path);
        }
        let merged = crate::datasets::merged_paths_json(&self.config.datasets, &normalized)
            .map_err(|_| Error("dataset mapping"))?;
        self.manifest
            .environment
            .insert("DATASETS_JSON".into(), merged);
        crate::environment::inject_shared_dataset_env(&mut self.manifest.environment, &normalized)
            .map_err(|_| Error("dataset mapping"))?;
        self.config.shared_datasets = normalized;
        self.config
            .local_binding
            .as_mut()
            .ok_or(Error("local binding"))?
            .sha256 = helper::sha256_bytes(
            &self
                .manifest
                .encode()
                .map_err(|_| Error("launch manifest"))?,
        )[7..]
            .into();
        self.validate()
    }
    pub fn validate(&self) -> Result<()> {
        self.storage.validate()?;
        if self.storage.runs != self.root
            || self
                .imports
                .iter()
                .any(|i| PathBuf::from(&i.root) != self.storage.datasets)
        {
            return Err(Error("cloud storage binding"));
        }
        if let Some(policy) = &self.artifacts {
            policy.validate().map_err(|_| Error("artifact policy"))?;
        }
        self.config
            .validate()
            .map_err(|_| Error("cloud worker config"))?;
        let binding = self
            .config
            .binding()
            .map_err(|_| Error("cloud worker binding"))?;
        let identity = &binding.identity;
        if self.imports.len() > self.config.datasets.len() {
            return Err(Error("cloud imports"));
        }
        let mut seen = std::collections::BTreeSet::new();
        for import in &self.imports {
            import.validate().map_err(|_| Error("cloud import"))?;
            if let crate::datasets::import::Source::ExchangeParts { channel } = &import.source {
                if self.channel != *channel {
                    return Err(Error("dataset exchange scope"));
                }
            }
            let asset = import.definition.asset_id();
            let receipt = self
                .config
                .datasets
                .iter()
                .find(|m| m.receipt.asset_id == asset)
                .ok_or(Error("unbound import"))?;
            receipt
                .receipt
                .bind(&identity.project, &import.target, &import.root)
                .map_err(|_| Error("cloud import binding"))?;
            if import.project != identity.project
                || import.definition != receipt.receipt.definition
                || !seen.insert(asset)
            {
                return Err(Error("cloud import scope"));
            }
        }
        self.channel.validate(identity)?;
        if let Some(context) = &self.checkpoint_context {
            crate::checkpoints::context(
                &serde_json::to_value(context).map_err(|_| Error("checkpoint context"))?,
            )
            .map_err(|_| Error("checkpoint context"))?;
            if context.project != identity.project
                || context.run_id != identity.run_id
                || context.attempt_id != identity.attempt_id
                || std::path::Path::new(&context.state_root)
                    != self.config.attempt_root.join("state")
            {
                return Err(Error("checkpoint context scope"));
            }
        }
        if let Some(glob) = &self.checkpoint_glob {
            crate::checkpoints::validate_glob(glob).map_err(|_| Error("checkpoint glob"))?;
        }
        if let Some(code) = &self.code_source_id {
            let workdir = self.config.attempt_root.join(CODE);
            let workdir = workdir.to_str().ok_or(Error("code path"))?;
            crate::sources::validate_source_id(code).map_err(|_| Error("code source"))?;
            if self.config.workdir.to_str() != Some(workdir)
                || self.manifest.workdir != workdir
                || self
                    .manifest
                    .environment
                    .get("SOURCE_DIR")
                    .map(String::as_str)
                    != Some(workdir)
                || self
                    .manifest
                    .environment
                    .get("PYTHONDONTWRITEBYTECODE")
                    .map(String::as_str)
                    != Some("1")
                || self.config.data_preparation.is_some()
            {
                return Err(Error("cloud code delivery"));
            }
        }
        let parent = self.root.join(&identity.project).join(&identity.run_id);
        if !managed::absolute(&self.root)
            || self.root.parent().is_none()
            || self.config.attempt_root != parent.join(&identity.attempt_id)
            || self.config.manifest_path
                != parent.join(format!("{}.launch.json", identity.attempt_id))
            || !helper::valid_digest(&self.worker_sha256)
            || self.config.local_binding.is_none()
            || !self.config.endpoint.is_empty()
            || self.config.output_directory.is_some()
        {
            return Err(Error("cloud worker paths"));
        }
        let bytes = self
            .manifest
            .encode()
            .map_err(|_| Error("cloud launch manifest"))?;
        launch::verify_binding(&bytes, &binding).map_err(|_| Error("cloud launch binding"))?;
        managed::execution_environment(&self.config, &self.manifest)
            .map_err(|_| Error("cloud worker environment"))?;
        if serde_json::to_vec(self)
            .map_err(|_| Error("cloud package"))?
            .len()
            > MAX_PACKAGE_BYTES
        {
            return Err(Error("cloud package size"));
        }
        Ok(())
    }
    /// Switch a compiled cloud Package into host-runtime environment mode (for
    /// reverse-pull Agent executors) so ambient host/conda/venv `PATH` and cache
    /// directories are forwarded instead of hardcoding a container `PATH`, while
    /// isolating `HOME` to the attempt root.
    pub fn enable_host_runtime_env(&mut self) -> Result<()> {
        self.config.base_environment.remove("PATH");
        if let Some(home) = self.config.attempt_root.to_str() {
            self.config
                .base_environment
                .insert("HOME".into(), home.to_owned());
        }
        let candidates = [
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "NVIDIA_DRIVER_CAPABILITIES",
            "LD_LIBRARY_PATH",
            "PATH",
            "PYTHONPATH",
            "CONDA_PREFIX",
            "CONDA_DEFAULT_ENV",
            "VIRTUAL_ENV",
            "HF_HOME",
            "TORCH_HOME",
            "PIP_CACHE_DIR",
            "XDG_CACHE_HOME",
            "PJRT_DEVICE",
            "TPU_NAME",
            "TPU_ACCELERATOR_TYPE",
            "TPU_LIBRARY_PATH",
            "TPU_CHIPS_PER_HOST_BOUNDS",
            "TPU_HOST_BOUNDS",
            "TPU_VISIBLE_CHIPS",
            "COLAB_TPU_ADDR",
            "XRT_TPU_CONFIG",
            "JAX_PLATFORMS",
            "LIBTPU_INIT_ARGS",
            "TF_PLUGGABLE_DEVICE_LIBRARY_PATH",
        ];
        self.config.runtime_environment = candidates
            .into_iter()
            .filter(|key| !self.manifest.environment.contains_key(*key))
            .map(str::to_owned)
            .collect();
        self.validate()
    }
    /// Read this same frozen JSON through the existing Attempt exchange.
    pub fn download_command(&self, worker: &str) -> Result<Vec<String>> {
        self.validate()?;
        absolute_path(worker)?;
        Ok(vec![
            worker.into(),
            "cloud-launch".into(),
            "--package-url".into(),
            format!("{}/package", self.channel.url),
            "--package-token".into(),
            self.channel.token.clone(),
            "--package-sha256".into(),
            helper::sha256_bytes(
                &serde_json::to_vec(
                    &serde_json::to_value(self).map_err(|_| Error("cloud package encoding"))?,
                )
                .map_err(|_| Error("cloud package encoding"))?,
            ),
        ])
    }
}
pub struct Input<'a> {
    pub root: &'a str,
    pub project: &'a str,
    pub run: &'a str,
    pub attempt: &'a str,
    pub workdir: &'a str,
    pub argv: &'a [String],
    pub timeout_seconds: u64,
    pub worker_sha256: &'a str,
    pub storage: StorageLayout,
    pub channel: super::exchange::Channel,
}
pub fn compile(input: Input<'_>) -> Result<Package> {
    let identity = launch::Identity {
        project: input.project.into(),
        run_id: input.run.into(),
        attempt_id: input.attempt.into(),
    };
    let root = PathBuf::from(input.root);
    let parent = root.join(input.project).join(input.run);
    let attempt_root = parent.join(input.attempt);
    let manifest = launch::Manifest {
        contract: launch::CONTRACT.into(),
        identity: identity.clone(),
        environment: BTreeMap::from([
            (
                "OUTPUT_DIR".into(),
                attempt_root
                    .join("outputs")
                    .to_str()
                    .ok_or(Error("output path"))?
                    .into(),
            ),
            (
                "STATE_DIR".into(),
                attempt_root
                    .join("state")
                    .to_str()
                    .ok_or(Error("state path"))?
                    .into(),
            ),
            (
                "METRICS_PATH".into(),
                attempt_root
                    .join("outputs/metrics.jsonl")
                    .to_str()
                    .ok_or(Error("metrics path"))?
                    .into(),
            ),
        ]),
        argv: input.argv.to_vec(),
        workdir: input.workdir.into(),
        timeout_seconds: input.timeout_seconds,
    };
    let bytes = manifest
        .encode()
        .map_err(|_| Error("cloud launch manifest"))?;
    let config = managed::Config {
        manifest_path: parent.join(format!("{}.launch.json", input.attempt)),
        endpoint: String::new(),
        attempt_root,
        workdir: input.workdir.into(),
        maximum_timeout_seconds: input.timeout_seconds,
        base_environment: BTreeMap::from([(
            "PATH".into(),
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
        )]),
        local_binding: Some(launch::Binding {
            identity,
            sha256: helper::sha256_bytes(&bytes)[7..].into(),
        }),
        output_directory: None,
        runtime_environment: vec![
            "CUDA_VISIBLE_DEVICES".into(),
            "NVIDIA_VISIBLE_DEVICES".into(),
            "NVIDIA_DRIVER_CAPABILITIES".into(),
            "LD_LIBRARY_PATH".into(),
        ],
        checkpoint_restore: None,
        verify_dataset_contents: false,
        datasets: Vec::new(),
        shared_datasets: BTreeMap::new(),
        data_preparation: None,
        code_source_id: None,
    };
    let package = Package {
        root,
        storage: input.storage,
        manifest,
        config,
        worker_sha256: input.worker_sha256.into(),
        channel: input.channel,
        checkpoint_context: None,
        imports: Vec::new(),
        artifacts: None,
        result_upload: false,
        code_source_id: None,
        checkpoint_archive: false,
        checkpoint_archive_final_only: false,
        checkpoint_glob: None,
    };
    package.validate()?;
    Ok(package)
}

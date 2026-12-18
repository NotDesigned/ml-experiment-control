//! Sealed native-worker launch packages for an already-frozen Slurm Attempt.
//! The helper stages these bytes; only the worker inside the image opens the
//! container workdir and creates its fresh process/control directories.
use super::{JobSpec, helper};
use crate::{launch, managed};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub const CONFIG_FILE: &str = "managed-config.json";
pub const MANIFEST_FILE: &str = "launch-manifest.json";

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Runtime {
    /// Installed in the immutable SIF/OCI image by the trusted builder.
    pub program: String,
    #[serde(default)]
    pub base_environment: BTreeMap<String, String>,
    #[serde(default)]
    pub runtime_environment: Vec<String>,
}
impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManagedRuntime").finish_non_exhaustive()
    }
}
impl Runtime {
    pub fn validate(&self) -> helper::Result<()> {
        if !managed::absolute(Path::new(&self.program))
            || Path::new(&self.program).file_name().is_none()
            || !managed::environment_policy(&self.base_environment, &self.runtime_environment)
        {
            return Err(helper::Error::Metadata);
        }
        Ok(())
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub config: managed::Config,
    pub manifest: launch::Manifest,
}
impl std::fmt::Debug for Package {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManagedLaunchPackage")
            .finish_non_exhaustive()
    }
}
impl Package {
    pub fn config_bytes(&self) -> helper::Result<Vec<u8>> {
        self.config
            .validate()
            .map_err(|_| helper::Error::Metadata)?;
        serde_json::to_vec(&self.config).map_err(|_| helper::Error::Metadata)
    }
    pub fn manifest_bytes(&self) -> helper::Result<Vec<u8>> {
        self.manifest.encode().map_err(|_| helper::Error::Metadata)
    }
}
pub fn plan(scope: &helper::Scope, spec: &JobSpec, runtime: &Runtime) -> helper::Result<Package> {
    plan_restoring(scope, spec, runtime, None)
}
pub fn plan_restoring(
    scope: &helper::Scope,
    spec: &JobSpec,
    runtime: &Runtime,
    restore: Option<&serde_json::Value>,
) -> helper::Result<Package> {
    plan_with_inputs(scope, spec, runtime, restore, &[])
}
pub fn plan_with_inputs(
    scope: &helper::Scope,
    spec: &JobSpec,
    runtime: &Runtime,
    restore: Option<&serde_json::Value>,
    datasets: &[crate::datasets::Mount],
) -> helper::Result<Package> {
    plan_package(
        scope,
        spec,
        runtime,
        restore,
        false,
        datasets,
        spec.command.clone(),
    )
}

/// Resolve the executable before validating it. A relative script is an argument
/// to Python under torchrun, but cannot itself be a managed executable.
pub fn resolve_argv(
    command: &[String],
    torchrun: bool,
    gpus: u32,
    ht_run: bool,
    env: &BTreeMap<String, String>,
) -> Result<Vec<String>, &'static str> {
    if ht_run {
        for (key, reason) in [
            ("TMPDIR", "ht-run reserves --env TMPDIR"),
            ("TMP", "ht-run reserves --env TMP"),
            ("TEMP", "ht-run reserves --env TEMP"),
            (
                "CUDA_VISIBLE_DEVICES",
                "ht-run reserves --env CUDA_VISIBLE_DEVICES",
            ),
        ] {
            if env.contains_key(key) {
                return Err(reason);
            }
        }
    }
    if command.first().is_none_or(String::is_empty) {
        return Err("missing Slurm command");
    }
    let argv = if torchrun {
        crate::cloud::run::wrap_torchrun(command, gpus.max(1))
    } else {
        command.to_vec()
    };
    if argv[0].contains('/') && !managed::absolute(Path::new(&argv[0])) {
        return Err(
            "Slurm executable must be a bare name or absolute path. Pass relative scripts as interpreter arguments",
        );
    }
    if !argv[0].contains('/') && env.get("PATH").is_some_and(|path| !valid_search_path(path)) {
        return Err(
            "Slurm --env PATH must contain only absolute directories for a bare executable",
        );
    }
    Ok(argv)
}

fn valid_search_path(path: &str) -> bool {
    path.split(':')
        .all(|part| managed::absolute(Path::new(part)))
}

pub(crate) fn document_package(
    scope: &helper::Scope,
    spec: &JobSpec,
    runtime: &Runtime,
    document: &serde_json::Value,
    datasets: &[crate::datasets::Mount],
) -> Result<Package, &'static str> {
    let ht_run = spec.backend.launcher == super::Launcher::HtRun;
    let argv = resolve_argv(
        &spec.command,
        document["native_creation"]["torchrun"].as_bool() == Some(true),
        spec.resources.gpus,
        ht_run,
        &spec.execution.env,
    )?;
    if ht_run
        && !runtime
            .runtime_environment
            .iter()
            .any(|key| key == "CUDA_VISIBLE_DEVICES")
    {
        return Err("ht-run runtime must forward CUDA_VISIBLE_DEVICES");
    }
    if !argv[0].contains('/')
        && !spec.execution.env.contains_key("PATH")
        && !runtime.runtime_environment.iter().any(|key| key == "PATH")
        && !runtime
            .base_environment
            .get("PATH")
            .is_some_and(|path| valid_search_path(path))
    {
        return Err("Slurm runtime must provide a valid PATH for a bare executable");
    }
    plan_package(
        scope,
        spec,
        runtime,
        document.get("native_checkpoint"),
        document.get(super::staging::ARCHIVE).is_some(),
        datasets,
        argv,
    )
    .map_err(|_| "managed worker runtime or environment")
}

fn plan_package(
    scope: &helper::Scope,
    spec: &JobSpec,
    runtime: &Runtime,
    restore: Option<&serde_json::Value>,
    archived: bool,
    datasets: &[crate::datasets::Mount],
    argv: Vec<String>,
) -> helper::Result<Package> {
    scope.validate()?;
    spec.validate().map_err(|_| helper::Error::Metadata)?;
    runtime.validate()?;
    if scope.run_id != spec.run_id || scope.attempt_id != spec.attempt_id {
        return Err(helper::Error::Identity);
    }
    let root = format!("{}/attempts/{}", spec.storage.run_dir, scope.attempt_id);
    // Staging creates `state`. The worker creates `outputs` and refuses one that
    // already exists, which is the no-adoption/no-replay boundary.
    let output = format!("{root}/outputs");
    let timeout =
        super::walltime_seconds(&spec.backend.time).map_err(|_| helper::Error::Metadata)?;
    let mut manifest = launch::Manifest {
        contract: launch::CONTRACT.into(),
        identity: launch::Identity {
            project: scope.project.clone(),
            run_id: scope.run_id.clone(),
            attempt_id: scope.attempt_id.clone(),
        },
        environment: BTreeMap::from([
            ("OUTPUT_DIR".into(), output.clone()),
            ("STATE_DIR".into(), format!("{root}/state")),
            ("METRICS_PATH".into(), format!("{output}/metrics.jsonl")),
            ("DATA_DIR".into(), spec.storage.project_data_root.clone()),
        ]),
        argv,
        workdir: spec.execution.workdir.clone(),
        timeout_seconds: timeout,
    };
    manifest.environment.extend(spec.execution.env.clone());
    if spec.backend.launcher == super::Launcher::HtRun {
        if !runtime
            .runtime_environment
            .iter()
            .any(|key| key == "CUDA_VISIBLE_DEVICES")
        {
            return Err(helper::Error::Metadata);
        }
        for key in ["TMPDIR", "TMP", "TEMP"] {
            if manifest
                .environment
                .insert(key.into(), super::host_scratch(spec))
                .is_some()
            {
                return Err(helper::Error::Metadata);
            }
        }
    }
    if let Some(value) = restore {
        let plan =
            crate::checkpoints::restore_plan(value, None).map_err(|_| helper::Error::Metadata)?;
        let state_root = if archived {
            crate::checkpoints::archive::restore_root(Path::new(&root), &plan.checkpoint_id)
                .map_err(|_| helper::Error::Metadata)?
                .into_os_string()
                .into_string()
                .map_err(|_| helper::Error::Metadata)?
        } else {
            plan.state_root.clone()
        };
        manifest.environment.extend([
            ("RESUME_DIR".into(), plan.resume_dir(&state_root)),
            ("RESUME_CHECKPOINT_ID".into(), plan.checkpoint_id),
            ("RESUME_STEP".into(), plan.step.to_string()),
        ]);
    }
    if !datasets.is_empty() {
        crate::datasets::mounts(datasets).map_err(|_| helper::Error::Metadata)?;
        manifest.environment.insert(
            "DATASETS_JSON".into(),
            crate::datasets::paths_json(datasets).map_err(|_| helper::Error::Metadata)?,
        );
    }
    let bytes = manifest.encode().map_err(|_| helper::Error::Metadata)?;
    let config = managed::Config {
        manifest_path: PathBuf::from(format!("{root}/{MANIFEST_FILE}")),
        endpoint: String::new(),
        attempt_root: PathBuf::from(format!("{root}/worker")),
        workdir: PathBuf::from(&spec.execution.workdir),
        maximum_timeout_seconds: timeout,
        base_environment: runtime.base_environment.clone(),
        local_binding: Some(launch::Binding {
            identity: manifest.identity.clone(),
            sha256: helper::sha256_bytes(&bytes)[7..].into(),
        }),
        output_directory: Some(PathBuf::from(output)),
        runtime_environment: runtime
            .runtime_environment
            .iter()
            .filter(|key| {
                managed::is_device_isolation_key(key) || !manifest.environment.contains_key(*key)
            })
            .cloned()
            .collect(),
        // Frozen Attempt encoding sorts nested mapping keys. Normalize this
        // newly introduced Value before hashing the typed configuration too,
        // so API authorship and helper re-reading derive identical bytes.
        checkpoint_restore: restore
            .map(|value| {
                let bytes = crate::canonical::bytes(value).map_err(|_| helper::Error::Metadata)?;
                serde_json::from_slice(&bytes).map_err(|_| helper::Error::Metadata)
            })
            .transpose()?,
        datasets: datasets.to_vec(),
        verify_dataset_contents: spec.backend.launcher == super::Launcher::HtRun
            && !datasets.is_empty(),
        shared_datasets: BTreeMap::new(),
        data_preparation: None,
        code_source_id: None,
    };
    managed::execution_environment(&config, &manifest).map_err(|_| helper::Error::Metadata)?;
    Ok(Package { config, manifest })
}
/// Shared by API authorship and gateway staging: both derive exactly the same
/// managed configuration hash, including optional script preparation.
pub fn plan_for_document(
    scope: &helper::Scope,
    spec: &JobSpec,
    runtime: &Runtime,
    document: &serde_json::Value,
    datasets: &[crate::datasets::Mount],
) -> helper::Result<Package> {
    let mut package = document_package(scope, spec, runtime, document, datasets)
        .map_err(|_| helper::Error::Metadata)?;
    if let Some(value) = document.get("data_preparation") {
        let plan = crate::data_preparation::Plan {
            contract: crate::data_preparation::CONTRACT.into(),
            request: serde_json::from_value(value.clone()).map_err(|_| helper::Error::Metadata)?,
            source_id: document["source_id"]
                .as_str()
                .ok_or(helper::Error::Metadata)?
                .into(),
            image: spec
                .backend
                .oci_image
                .clone()
                .ok_or(helper::Error::Metadata)?,
            mounted_root: spec.backend.mount_root.clone(),
            cache_root: spec.storage.project_data_root.clone(),
            workdir: spec.execution.workdir.clone(),
            env: spec.execution.env.clone(),
            require_cached: true,
        };
        managed::attach_preparation(&mut package.config, &mut package.manifest, plan)
            .map_err(|_| helper::Error::Metadata)?;
    }
    // Code delivered to shared storage: its sealed tree is the working directory, and
    // the worker proves it before starting. A Run that froze none is what it always was.
    if let Some((workdir, code)) = super::delivery::Frozen::from_document(document)
        .map_err(|_| helper::Error::Metadata)?
        .and_then(|frozen| frozen.workdir().zip(frozen.code_source_id))
    {
        if spec.execution.workdir != workdir || package.config.data_preparation.is_some() {
            return Err(helper::Error::Metadata);
        }
        package.config.code_source_id = Some(code);
        package.manifest.environment.extend([
            ("SOURCE_DIR".to_owned(), workdir),
            ("PYTHONDONTWRITEBYTECODE".to_owned(), "1".to_owned()),
        ]);
        package
            .config
            .local_binding
            .as_mut()
            .ok_or(helper::Error::Metadata)?
            .sha256 = helper::sha256_bytes(&package.manifest_bytes()?)[7..].into();
        managed::execution_environment(&package.config, &package.manifest)
            .map_err(|_| helper::Error::Metadata)?;
    }
    if document["native_creation"].get("project_cache") == Some(&serde_json::json!(true)) {
        package.manifest.environment.insert(
            "PROJECT_CACHE_DIR".into(),
            format!(
                "{}/project-cache/{}",
                spec.backend.mount_root, scope.project
            ),
        );
        package
            .config
            .local_binding
            .as_mut()
            .ok_or(helper::Error::Metadata)?
            .sha256 = helper::sha256_bytes(&package.manifest_bytes()?)[7..].into();
        managed::execution_environment(&package.config, &package.manifest)
            .map_err(|_| helper::Error::Metadata)?;
    }
    if document["native_creation"].get("torchrun") == Some(&serde_json::json!(true)) {
        package
            .manifest
            .environment
            .entry("PYTHONUNBUFFERED".into())
            .or_insert_with(|| "1".into());
        package
            .config
            .local_binding
            .as_mut()
            .ok_or(helper::Error::Metadata)?
            .sha256 = helper::sha256_bytes(&package.manifest_bytes()?)[7..].into();
        managed::execution_environment(&package.config, &package.manifest)
            .map_err(|_| helper::Error::Metadata)?;
    }
    let project_runs_root = spec
        .storage
        .run_dir
        .rsplit_once('/')
        .map(|(parent, _)| parent);
    let resolve_slurm_state =
        |src_proj: Option<&str>, src_run: &str, src_att: &str| -> Option<String> {
            let proj_root = project_runs_root?;
            if let Some(p) = src_proj.filter(|p| *p != scope.project) {
                let base = proj_root
                    .strip_suffix(&format!("/{}", scope.project))
                    .or_else(|| proj_root.rsplit_once('/').map(|(b, _)| b))?;
                Some(format!("{base}/{p}/{src_run}/attempts/{src_att}/state"))
            } else {
                Some(format!("{proj_root}/{src_run}/attempts/{src_att}/state"))
            }
        };
    let mut env_mutated = false;
    if let Some(src) = document["native_creation"].get("resume_state_from") {
        let src_proj = src.get("project").and_then(serde_json::Value::as_str);
        if let Some(p) = src_proj {
            crate::identity::validate_id(p).map_err(|_| helper::Error::Metadata)?;
        }
        let src_run = src["run_id"].as_str().ok_or(helper::Error::Metadata)?;
        let src_att = src["attempt_id"].as_str().ok_or(helper::Error::Metadata)?;
        crate::identity::validate_id(src_run).map_err(|_| helper::Error::Metadata)?;
        crate::identity::validate_attempt(src_att).map_err(|_| helper::Error::Metadata)?;
        if let Some(state_path) = resolve_slurm_state(src_proj, src_run, src_att) {
            package
                .manifest
                .environment
                .insert("RESUME_STATE_DIR".into(), state_path);
            env_mutated = true;
        }
    }
    if let Some(drain) = document["native_creation"]
        .get("drain_grace_seconds")
        .and_then(serde_json::Value::as_u64)
    {
        package
            .manifest
            .environment
            .insert("ML_EXP_DRAIN_GRACE_SECONDS".into(), drain.to_string());
        package.manifest.environment.insert(
            "ML_EXP_WALLTIME_SECONDS".into(),
            package.manifest.timeout_seconds.to_string(),
        );
        env_mutated = true;
    }
    if let Some(stall) = document["native_creation"]
        .get("stall_timeout_seconds")
        .and_then(serde_json::Value::as_u64)
    {
        package
            .manifest
            .environment
            .insert("ML_EXP_STALL_TIMEOUT_SECONDS".into(), stall.to_string());
        if let Some(state_dir) = package.manifest.environment.get("STATE_DIR").cloned() {
            package.manifest.environment.insert(
                "ML_EXP_HEARTBEAT_PATH".into(),
                format!("{state_dir}/.heartbeat"),
            );
        }
        env_mutated = true;
    }
    if let Some(mounts_val) = document["native_creation"].get("mount_runs") {
        let mounts: Vec<crate::first_submission::native::creation::MountedRun> =
            serde_json::from_value(mounts_val.clone()).map_err(|_| helper::Error::Metadata)?;
        if !mounts.is_empty() {
            let mut map = BTreeMap::new();
            for m in mounts {
                crate::identity::validate_id(&m.name).map_err(|_| helper::Error::Metadata)?;
                if let Some(ref p) = m.project {
                    crate::identity::validate_id(p).map_err(|_| helper::Error::Metadata)?;
                }
                crate::identity::validate_id(&m.run_id).map_err(|_| helper::Error::Metadata)?;
                crate::identity::validate_attempt(&m.attempt_id)
                    .map_err(|_| helper::Error::Metadata)?;
                if let Some(state_path) =
                    resolve_slurm_state(m.project.as_deref(), &m.run_id, &m.attempt_id)
                {
                    map.insert(m.name, state_path);
                }
            }
            if crate::environment::inject_mount_env(&mut package.manifest.environment, &map)
                .map_err(|_| helper::Error::Metadata)?
            {
                env_mutated = true;
            }
        }
    }
    if let Some(shared_val) = document["native_creation"].get("shared_datasets") {
        let shared: BTreeMap<String, String> =
            serde_json::from_value(shared_val.clone()).map_err(|_| helper::Error::Metadata)?;
        if !shared.is_empty() {
            let mut normalized = BTreeMap::new();
            for (name, raw_path) in shared {
                crate::identity::validate_id(&name).map_err(|_| helper::Error::Metadata)?;
                let path = crate::datasets::normalize_shared_path(&raw_path)
                    .map_err(|_| helper::Error::Metadata)?;
                normalized.insert(name, path);
            }
            let merged = crate::datasets::merged_paths_json(&package.config.datasets, &normalized)
                .map_err(|_| helper::Error::Metadata)?;
            package
                .manifest
                .environment
                .insert("DATASETS_JSON".into(), merged);
            crate::environment::inject_shared_dataset_env(
                &mut package.manifest.environment,
                &normalized,
            )
            .map_err(|_| helper::Error::Metadata)?;
            package.config.shared_datasets = normalized;
            env_mutated = true;
        }
    }
    if env_mutated {
        package
            .config
            .local_binding
            .as_mut()
            .ok_or(helper::Error::Metadata)?
            .sha256 = helper::sha256_bytes(&package.manifest_bytes()?)[7..].into();
        managed::execution_environment(&package.config, &package.manifest)
            .map_err(|_| helper::Error::Metadata)?;
    }
    Ok(package)
}
pub fn command(package: &Package, runtime: &Runtime) -> helper::Result<Vec<String>> {
    let bytes = package.config_bytes()?;
    let root = package
        .config
        .manifest_path
        .parent()
        .and_then(Path::to_str)
        .ok_or(helper::Error::Metadata)?;
    Ok(vec![
        runtime.program.clone(),
        "managed-launch".into(),
        "--config".into(),
        format!("{root}/{CONFIG_FILE}"),
        "--sha256".into(),
        helper::sha256_bytes(&bytes)[7..].into(),
        "--initialize-and-run".into(),
    ])
}

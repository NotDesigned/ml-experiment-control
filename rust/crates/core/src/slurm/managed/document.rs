//! Plan the package of a stored launch document.
use super::*;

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
    if let Some((workdir, code)) = super::super::delivery::Frozen::from_document(document)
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

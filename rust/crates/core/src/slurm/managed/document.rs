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
    }
    if document["native_creation"].get("project_cache") == Some(&serde_json::json!(true)) {
        package.manifest.environment.insert(
            "PROJECT_CACHE_DIR".into(),
            format!(
                "{}/project-cache/{}",
                spec.backend.mount_root, scope.project
            ),
        );
    }
    let project_runs_root = spec
        .storage
        .run_dir
        .rsplit_once('/')
        .map(|(parent, _)| parent);
    let state = |src_proj: Option<&str>, src_run: &str, src_att: &str| -> Option<String> {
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
    let options = &document["native_creation"];
    if let Some(source) = options.get("resume_state_from") {
        if let Some(path) =
            managed::options::source_state(source, &state).map_err(|_| helper::Error::Metadata)?
        {
            package
                .manifest
                .environment
                .insert("RESUME_STATE_DIR".into(), path);
        }
    }
    managed::options::apply(&mut package.config, &mut package.manifest, options, &state)
        .map_err(|_| helper::Error::Metadata)?;
    package
        .config
        .seal(&package.manifest)
        .map_err(|_| helper::Error::Metadata)?;
    managed::execution_environment(&package.config, &package.manifest)
        .map_err(|_| helper::Error::Metadata)?;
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

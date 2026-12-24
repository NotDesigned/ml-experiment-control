//! Turn the options that a Run froze into the environment of its worker, on every backend.
//! The server and the Slurm gateway must derive the same bytes from the same document.
use super::{Config, launch};
use crate::{environment, first_submission::native::creation::MountedRun, identity};
use serde_json::Value;
use std::collections::BTreeMap;

/// Where a backend keeps the `state/` of an Attempt: its Project when another one is
/// named, its Run and its Attempt. None when the backend cannot tell.
pub(crate) type StatePath<'a> = &'a dyn Fn(Option<&str>, &str, &str) -> Option<String>;
type Result<T> = std::result::Result<T, &'static str>;

/// The `state/` that a frozen `resume_state_from` names.
pub(crate) fn source_state(source: &Value, state: StatePath<'_>) -> Result<Option<String>> {
    let invalid = "frozen resume_state_from";
    let project = source.get("project").and_then(Value::as_str);
    if let Some(project) = project {
        identity::validate_id(project).map_err(|_| invalid)?;
    }
    let run = source["run_id"].as_str().ok_or(invalid)?;
    let attempt = source["attempt_id"].as_str().ok_or(invalid)?;
    identity::validate_id(run).map_err(|_| invalid)?;
    identity::validate_attempt(attempt).map_err(|_| invalid)?;
    Ok(state(project, run, attempt))
}

/// Apply the options below `native_creation` or `native_cloud`. The caller has set the
/// datasets of `config`, and seals it afterwards.
pub(crate) fn apply(
    config: &mut Config,
    manifest: &mut launch::Manifest,
    options: &Value,
    state: StatePath<'_>,
) -> Result<()> {
    let timeout = manifest.timeout_seconds;
    let env = &mut manifest.environment;
    if options.get("torchrun") == Some(&Value::Bool(true)) {
        env.entry("PYTHONUNBUFFERED".into())
            .or_insert_with(|| "1".into());
    }
    if let Some(drain) = options.get("drain_grace_seconds").and_then(Value::as_u64) {
        env.insert("ML_EXP_DRAIN_GRACE_SECONDS".into(), drain.to_string());
        env.insert("ML_EXP_WALLTIME_SECONDS".into(), timeout.to_string());
    }
    if let Some(stall) = options.get("stall_timeout_seconds").and_then(Value::as_u64) {
        env.insert("ML_EXP_STALL_TIMEOUT_SECONDS".into(), stall.to_string());
        if let Some(own) = env.get("STATE_DIR").cloned() {
            env.insert("ML_EXP_HEARTBEAT_PATH".into(), format!("{own}/.heartbeat"));
        }
    }
    if let Some(value) = options.get("mount_runs") {
        let invalid = |_| "frozen mount_runs";
        let mounts: Vec<MountedRun> =
            serde_json::from_value(value.clone()).map_err(|_| "frozen mount_runs")?;
        let mut paths = BTreeMap::new();
        for m in mounts {
            identity::validate_id(&m.name).map_err(invalid)?;
            if let Some(project) = &m.project {
                identity::validate_id(project).map_err(invalid)?;
            }
            identity::validate_id(&m.run_id).map_err(invalid)?;
            identity::validate_attempt(&m.attempt_id).map_err(invalid)?;
            if let Some(path) = state(m.project.as_deref(), &m.run_id, &m.attempt_id) {
                paths.insert(m.name, path);
            }
        }
        environment::inject_mount_env(env, &paths).map_err(|_| "frozen mount_runs")?;
    }
    if let Some(value) = options.get("shared_datasets") {
        let shared: BTreeMap<String, String> =
            serde_json::from_value(value.clone()).map_err(|_| "frozen shared_datasets")?;
        let mut paths = BTreeMap::new();
        for (name, raw) in shared {
            identity::validate_id(&name).map_err(|_| "cloud shared datasets")?;
            let path = crate::datasets::normalize_shared_path(&raw)
                .map_err(|_| "cloud shared datasets")?;
            paths.insert(name, path);
        }
        if !paths.is_empty() {
            let merged = crate::datasets::merged_paths_json(&config.datasets, &paths)
                .map_err(|_| "dataset mapping")?;
            env.insert("DATASETS_JSON".into(), merged);
            environment::inject_shared_dataset_env(env, &paths).map_err(|_| "dataset mapping")?;
            config.shared_datasets = paths;
        }
    }
    Ok(())
}

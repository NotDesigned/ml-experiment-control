//! Combine command line, file and project settings into one Spec.
use super::*;

/// The watchdog default for multi-GPU submissions.
const DEFAULT_MULTI_GPU_STALL_TIMEOUT_SECONDS: u64 = 20 * 60;

fn resolved_stall_timeout(
    gpus: u32,
    explicit: Option<u64>,
    file_extra: &serde_json::Map<String, Value>,
) -> Option<u64> {
    explicit.or_else(|| {
        (gpus > 1 && !file_extra.contains_key("stall_timeout_seconds"))
            .then_some(DEFAULT_MULTI_GPU_STALL_TIMEOUT_SECONDS)
    })
}

/// Merge the command line, an optional experiment file and the saved settings.
pub fn spec(
    options: Options,
    file: Option<&[u8]>,
    saved_project: Option<&str>,
    saved_executor: Option<&str>,
) -> Result<Spec, Error> {
    let file: File = match file {
        Some(bytes) => {
            let value = ml_exp_core::json::mapping(bytes)
                .map_err(|_| Error::Submit("the experiment file is not a JSON object".into()))?;
            serde_json::from_value(Value::Object(value)).map_err(|error| {
                Error::Submit(format!(
                    "the experiment file is not usable: {error}. \
                     `submit` derives the request ID, source and base image itself; \
                     use `ml-exp run start` to fix them"
                ))
            })?
        }
        None => File::default(),
    };
    if file.run.extra.contains_key("runtime_id") {
        return Err(Error::Submit(
            "run.runtime_id is not used by `submit`, which builds from the directory; \
             use `ml-exp run start` to reuse a Runtime"
                .into(),
        ));
    }
    if file.run.extra.contains_key("code_source_id") {
        return Err(Error::Submit(
            "run.code_source_id is not used by `submit`, which packs the directory; \
             use `ml-exp run start` to fix one"
                .into(),
        ));
    }
    let needed = |what: &str| Error::Submit(format!("nothing says {what}"));
    let mut data: Vec<(String, String)> = file
        .run
        .data
        .into_iter()
        .map(|input| (input.name, input.asset_id))
        .collect();
    data.retain(|(name, _)| !options.data.iter().any(|(given, _)| given == name));
    data.extend(options.data);
    let mut env = file.run.env;
    env.extend(options.env);
    let command = if options.command.is_empty() {
        file.run.command.unwrap_or_default()
    } else {
        options.command
    };
    if command.is_empty() {
        return Err(needed("what to run: put the command after `--`"));
    }
    // Into the Run fields the identity already covers, the same as the file's spelling.
    // Left out, the identity is what it always was, so a repeat still finds its old job.
    let file_has_scheduling = file.run.extra.contains_key("scheduling");
    let mut extra = file.run.extra;
    if let Some(allocation) = options.allocation {
        extra
            .entry("scheduling")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.scheduling in the file is not an object".into()))?
            .insert("allocation".into(), json!(allocation));
    }
    if let Some(priority) = options.priority {
        if !(1..=9).contains(&priority) {
            return Err(Error::Submit("--priority must be between 1 and 9".into()));
        }
        extra
            .entry("scheduling")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.scheduling in the file is not an object".into()))?
            .insert("priority".into(), json!(priority));
    }
    if options.mlflow_experiment.is_some() && options.tracking.is_some_and(|t| !t.mlflow) {
        return Err(Error::Submit(
            "--mlflow-experiment cannot be used when --tracking excludes mlflow".into(),
        ));
    }
    if options.wandb_project.is_some() && options.tracking.is_some_and(|t| !t.wandb) {
        return Err(Error::Submit(
            "--wandb-project cannot be used when --tracking excludes wandb".into(),
        ));
    }
    if options.wandb_resume_from.is_some() && options.tracking.is_some_and(|t| !t.wandb) {
        return Err(Error::Submit(
            "--wandb-resume-from / --lineage cannot be used when --tracking excludes wandb".into(),
        ));
    }
    if options.wandb_mirror.as_deref().is_some_and(|m| {
        !m.eq_ignore_ascii_case("off")
            && !m.eq_ignore_ascii_case("none")
            && !m.eq_ignore_ascii_case("false")
    }) && options.tracking.is_some_and(|t| !t.wandb)
    {
        return Err(Error::Submit(
            "--wandb-mirror cannot enable W&B mirroring when --tracking excludes wandb".into(),
        ));
    }
    if let Some(tracking) = options.tracking {
        extra
            .entry("mlflow")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.mlflow in the file is not an object".into()))?
            .insert("enabled".into(), json!(tracking.mlflow));
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("enabled".into(), json!(tracking.wandb));
    }
    if let Some(experiment) = options.mlflow_experiment {
        ml_exp_core::tracking::MlflowOptions::from_value(&json!({"experiment": &experiment}))
            .map_err(|_| {
                Error::Submit(
                    "--mlflow-experiment must be a non-empty name up to 250 characters without surrounding spaces or control characters".into(),
                )
            })?;
        extra
            .entry("mlflow")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.mlflow in the file is not an object".into()))?
            .insert("experiment".into(), json!(experiment));
    }
    if let Some(project) = options.wandb_project {
        ml_exp_core::tracking::WandbOptions::from_value(&json!({"project": &project})).map_err(
            |_| {
                Error::Submit(
                    "--wandb-project must start with a letter or digit and use only ASCII letters, digits, `_`, `.` or `-` (up to 128 characters)".into(),
                )
            },
        )?;
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("project".into(), json!(project));
    }
    if let Some(resume_run) = options.wandb_resume_from {
        if options.new_wandb_run {
            return Err(Error::Submit(
                "--new-wandb-run cannot be combined with --wandb-resume-from".into(),
            ));
        }
        ml_exp_core::tracking::WandbOptions::from_value(&json!({"resume_from": &resume_run}))
            .map_err(|_| {
                Error::Submit(
                    "--wandb-resume-from / --lineage must be a valid Run ID in the same Project"
                        .into(),
                )
            })?;
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("resume_from".into(), json!(resume_run));
    }
    if let Some(raw_mirror) = options.wandb_mirror {
        let norm = ml_exp_core::tracking::parse_wandb_mirror(&raw_mirror).ok_or_else(|| {
            Error::Submit("--wandb-mirror must be `off`, `on_metric`, or `always`".into())
        })?;
        let wb = extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?;
        if norm == "off" {
            wb.insert("enabled".into(), json!(false));
        }
        wb.insert("mirror".into(), json!(norm));
    }
    if options.new_wandb_run {
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("new_run".into(), json!(true));
    }
    let checkpoints = options
        .checkpoint_defaults
        .overlay(CheckpointSettings {
            disabled: file.run.no_checkpoints,
            glob: file.run.checkpoint_glob,
            archive: file.run.checkpoint_archive,
        })
        .overlay(options.checkpoints);
    let disabled = checkpoints.disabled == Some(true);
    if disabled
        && (options.keep_state
            || extra.get("keep_state") == Some(&Value::Bool(true))
            || checkpoints.glob.is_some())
    {
        return Err(Error::Submit(
            "--no-checkpoints cannot be combined with --keep-state or --checkpoint-glob".into(),
        ));
    }
    if options.keep_state {
        if options.auto_purge_state_on_success {
            return Err(Error::Submit(
                "--keep-state cannot be combined with --auto-purge-state".into(),
            ));
        }
        extra.insert("keep_state".into(), json!(true));
    }
    if options.auto_purge_state_on_success {
        extra.insert("auto_purge_state_on_success".into(), json!(true));
    }
    if disabled || file.run.no_checkpoints.is_some() {
        extra.insert("no_checkpoints".into(), json!(disabled));
    }
    if let Some(mode_raw) = checkpoints.archive {
        let trimmed = mode_raw.trim();
        if !trimmed.is_empty() {
            let mode = ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::parse_flexible(trimmed)
                .ok_or_else(|| {
                    Error::Submit(
                        "--checkpoint-archive must be `all`, `final`, or `off`".into(),
                    )
                })?;
            if disabled
                && matches!(
                    mode,
                    ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::All
                        | ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::Final
                )
            {
                return Err(Error::Submit(
                    "--no-checkpoints cannot be combined with --checkpoint-archive all|final"
                        .into(),
                ));
            }
            extra.insert("checkpoint_archive".into(), json!(mode));
        }
    }
    if let Some(glob) = checkpoints.glob {
        let trimmed = glob.trim();
        if !trimmed.is_empty() {
            ml_exp_core::checkpoints::validate_glob(trimmed).map_err(|_| {
                Error::Submit(
                    "--checkpoint-glob must be a safe $STATE_DIR-relative pattern (e.g. work/train/checkpoints/step_*.pt)".into(),
                )
            })?;
            extra.insert("checkpoint_glob".into(), json!(trimmed));
        }
    }
    if let Some(retries) = options.retry_on_preempt {
        if retries > 20 {
            return Err(Error::Submit(
                "--retry-on-preempt must be between 0 and 20".into(),
            ));
        }
        if retries > 0 {
            extra.insert("retry_on_preempt".into(), json!(retries));
        }
    }
    if let Some(conts) = options.max_continuations {
        if conts > 50 {
            return Err(Error::Submit(
                "--max-continuations must be between 0 and 50".into(),
            ));
        }
        if conts > 0 {
            extra.insert("max_continuations".into(), json!(conts));
        }
    }
    if let Some(drain) = options.drain_grace_seconds {
        if !(10..=3600).contains(&drain) {
            return Err(Error::Submit(
                "--drain-grace must be between 10s and 1h (e.g. 4m)".into(),
            ));
        }
        extra.insert("drain_grace_seconds".into(), json!(drain));
    }
    if let Some(stall) = options.stall_timeout_seconds {
        if !(60..=86400).contains(&stall) {
            return Err(Error::Submit(
                "--stall-timeout must be between 1m and 24h (e.g. 20m)".into(),
            ));
        }
        extra.insert("stall_timeout_seconds".into(), json!(stall));
    }
    if let Some(raw) = options.resume_from {
        resume_options(raw.trim(), &mut extra)?;
    }
    if !options.mount_runs.is_empty() {
        extra.insert(
            "_unresolved_mount_runs".into(),
            mounted_runs(&options.mount_runs)?,
        );
    }
    if options.torchrun {
        extra.insert("torchrun".into(), json!(true));
    }
    if let Some(group) = options.group {
        ml_exp_core::identity::validate_id(&group).map_err(|_| {
            Error::Submit(format!(
                "invalid --group `{group}` (use letters, digits, `_`, `.`, `-`)"
            ))
        })?;
        extra.insert("group".into(), json!(group));
    }
    let resolved_gpus = options
        .gpus
        .or(file.run.resources.gpus)
        .ok_or_else(|| needed("how many GPUs: pass --gpus"))?;
    if let Some(stall) =
        resolved_stall_timeout(resolved_gpus, options.stall_timeout_seconds, &extra)
    {
        extra.entry("stall_timeout_seconds").or_insert(json!(stall));
    }
    if let Some(min_g) = options.min_gpus {
        if min_g == 0 || min_g >= resolved_gpus {
            return Err(Error::Submit(format!(
                "--min-gpus ({min_g}) must be between 1 and --gpus minus 1 ({})",
                resolved_gpus.saturating_sub(1)
            )));
        }
        extra.insert("min_gpus".into(), json!(min_g));
        if let Some(ft) = options.fallback_timeout_seconds {
            if !(15..=86400).contains(&ft) {
                return Err(Error::Submit(
                    "--queue-timeout must be between 15s and 24h".into(),
                ));
            }
            extra.insert("fallback_timeout_seconds".into(), json!(ft));
        }
    } else if options.fallback_timeout_seconds.is_some() {
        return Err(Error::Submit("--queue-timeout requires --min-gpus".into()));
    }
    if let Some(tg) = options.target_gpus {
        if tg == 0 || tg > 1024 || tg < resolved_gpus {
            return Err(Error::Submit(format!(
                "--target-gpus ({tg}) must be >= --gpus ({resolved_gpus}) and <= 1024"
            )));
        }
        extra.insert("target_gpus".into(), json!(tg));
    } else if options.auto_upscale {
        extra.insert("_unresolved_auto_upscale".into(), json!(true));
    }
    check_command(&command)?;
    check_shared_datasets(&options.shared_datasets, &data)?;
    Ok(Spec {
        project: options
            .project
            .or_else(|| saved_project.map(str::to_owned))
            .ok_or_else(|| {
                needed("which Project: pass --project, or save one with `ml-exp config set --project P`")
            })?,
        executor: options
            .executor
            .or(file.run.executor)
            .or_else(|| saved_executor.map(str::to_owned))
            .ok_or_else(|| {
                needed(
                    "which executor: pass --executor, or save one with `ml-exp config set --executor E`; \
                     `ml-exp backend` lists them",
                )
            })?,
        directory: options.directory,
        dockerfile: options
            .dockerfile
            .or(file.runtime.dockerfile)
            .map(|path| path.trim_start_matches("./").to_owned())
            .unwrap_or_else(|| "Dockerfile".into()),
        runtime: options.runtime,
        command,
        gpus: resolved_gpus,
        cpus: options.cpus.or(file.run.resources.cpus),
        memory_gb: options.memory_gb.or(file.run.resources.memory_gb),
        walltime_seconds: options
            .walltime_seconds
            .or(file.run.walltime_seconds)
            .ok_or_else(|| needed("how long it may run: pass --time"))?,
        seed: options.seed.or(file.run.seed).unwrap_or(0),
        run_id: options.run_id.or(file.run.run_id),
        data,
        shared_datasets: options.shared_datasets,
        env,
        path_prepend: options.path_prepend,
        exclude: options.exclude,
        extra,
        max_gpu_hours: file.approval.max_gpu_hours,
        reason: file.approval.reason,
        allocation_from_config: options.allocation_from_config && !file_has_scheduling,
    })
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_MULTI_GPU_STALL_TIMEOUT_SECONDS, resolved_stall_timeout, spec};
    use crate::submit::Options;
    use serde_json::Map;

    #[test]
    fn multi_gpu_submission_gets_bounded_stall_watchdog_default() {
        let file_extra = Map::new();
        assert_eq!(
            resolved_stall_timeout(2, None, &file_extra),
            Some(DEFAULT_MULTI_GPU_STALL_TIMEOUT_SECONDS)
        );
        assert_eq!(resolved_stall_timeout(1, None, &file_extra), None);
    }

    #[test]
    fn explicit_or_file_stall_timeout_wins_over_default() {
        let mut file_extra = Map::new();
        file_extra.insert("stall_timeout_seconds".into(), serde_json::json!(3600));
        assert_eq!(resolved_stall_timeout(2, None, &file_extra), None);
        assert_eq!(resolved_stall_timeout(2, Some(900), &Map::new()), Some(900));
    }

    fn complete_options(gpus: u32) -> Options {
        Options {
            project: Some("synthetic-project".into()),
            executor: Some("synthetic-executor".into()),
            command: vec!["synthetic-command".into()],
            gpus: Some(gpus),
            walltime_seconds: Some(60),
            ..Options::default()
        }
    }

    #[test]
    fn spec_injects_stall_timeout_with_expected_precedence() {
        let multi_gpu = spec(complete_options(2), None, None, None).unwrap();
        assert_eq!(
            multi_gpu.extra["stall_timeout_seconds"],
            serde_json::json!(DEFAULT_MULTI_GPU_STALL_TIMEOUT_SECONDS)
        );

        let single_gpu = spec(complete_options(1), None, None, None).unwrap();
        assert!(!single_gpu.extra.contains_key("stall_timeout_seconds"));

        let from_file = spec(
            complete_options(2),
            Some(br#"{"run":{"stall_timeout_seconds":3600}}"#),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            from_file.extra["stall_timeout_seconds"],
            serde_json::json!(3600)
        );

        let from_cli = spec(
            Options {
                stall_timeout_seconds: Some(900),
                ..complete_options(2)
            },
            Some(br#"{"run":{"stall_timeout_seconds":3600}}"#),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            from_cli.extra["stall_timeout_seconds"],
            serde_json::json!(900)
        );
    }
}

//! Checkpoint, mount, command and dataset options, and options that an executor ignores.
use super::*;

/// Only PAI continues a Run, retries it or moves it to more GPUs without being asked again.
/// Elsewhere such a request would never be met, so it is refused. `ml-exp.toml` serves every
/// executor of a repository, so its settings are only named, as is `retry_on_preempt`.
pub(super) fn check_unattended_options(
    spec: &Spec,
    executor_id: &str,
    executor: &Value,
) -> Result<(), Error> {
    if !matches!(
        executor["kind"].as_str(),
        Some("slurm" | "baremetal" | "agent")
    ) {
        return Ok(());
    }
    let asked = |name: &str| spec.extra.get(name).and_then(Value::as_u64) > Some(0);
    let mut ignored = Vec::new();
    for (name, option) in [
        ("max_continuations", "--max-continuations (or --total-time)"),
        ("target_gpus", "--target-gpus (or --auto-upscale)"),
    ] {
        if asked(name) && !spec.from_config.contains(&name) {
            return Err(Error::Submit(format!(
                "{option} works only on PAI executors, and {executor_id} is not one. \
                 Leave it out; `ml-exp resume` continues the Run after its job ended"
            )));
        }
        if asked(name) {
            ignored.push(name);
        }
    }
    if asked("retry_on_preempt") {
        ignored.push("retry_on_preempt");
    }
    if !ignored.is_empty() {
        crate::note_once(format!(
            "note: {executor_id} is not a PAI executor and ignores {}",
            ignored.join(", ")
        ));
    }
    Ok(())
}

/// The same for a continuation, whose options are in `spec.extra` and which only the server
/// can place on an executor.
pub(super) fn check_continued_options(client: &Client, spec: &Spec) -> Result<(), Error> {
    let catalog = client.get("/api/executors").unwrap_or_default();
    let rows = catalog["executors"].as_array().map(Vec::as_slice);
    match choose(spec, rows.unwrap_or_default()) {
        Ok(executor) => check_unattended_options(spec, &spec.executor, executor),
        Err(_) => Ok(()),
    }
}

/// Record which checkpoint or state a Run starts from.
pub(super) fn resume_options(trimmed: &str, extra: &mut Map<String, Value>) -> Result<(), Error> {
    if trimmed.is_empty() {
        return Err(Error::Submit(
            "--resume-from requires RUN or RUN:CHECKPOINT".into(),
        ));
    }
    if let Some(fork_target) = trimmed.strip_prefix("state:") {
        let (run_part, maybe_att) = match fork_target.split_once(':') {
            Some((rp, att_part)) => (rp.trim(), Some(att_part.trim())),
            None => (fork_target.trim(), None),
        };
        let (fork_proj, r) = split_project_run(None, run_part)
            .map_err(|_| Error::Submit("--fork-state RUN is invalid".into()))?;
        if let Some(p) = fork_proj {
            identity::validate_id(p)
                .map_err(|_| Error::Submit("--fork-state PROJECT is invalid".into()))?;
        }
        identity::validate_id(r)
            .map_err(|_| Error::Submit("--fork-state RUN is invalid".into()))?;
        if let Some(att) = maybe_att {
            let norm_att = normalize_attempt_id(att);
            identity::validate_attempt(&norm_att)
                .map_err(|_| Error::Submit("--fork-state ATTEMPT is invalid".into()))?;
            let mut obj = serde_json::Map::new();
            if let Some(p) = fork_proj {
                obj.insert("project".into(), json!(p));
            }
            obj.insert("run_id".into(), json!(r));
            obj.insert("attempt_id".into(), json!(norm_att));
            extra.insert("resume_state_from".into(), Value::Object(obj));
        } else {
            let mut obj = serde_json::Map::new();
            if let Some(p) = fork_proj {
                obj.insert("project".into(), json!(p));
            }
            obj.insert("run_id".into(), json!(r));
            extra.insert("_unresolved_fork_state".into(), Value::Object(obj));
        }
    } else if let Some((r, c)) = trimmed.split_once(':') {
        identity::validate_id(r)
            .map_err(|_| Error::Submit("--resume-from RUN is invalid".into()))?;
        if c.is_empty() {
            return Err(Error::Submit(
                "--resume-from RUN:CHECKPOINT cannot have an empty CHECKPOINT".into(),
            ));
        }
        extra.insert(
            "resume_from".into(),
            json!({"run_id": r, "checkpoint_id": c}),
        );
    } else {
        identity::validate_id(trimmed)
            .map_err(|_| Error::Submit("--resume-from RUN is invalid".into()))?;
        extra.insert("_unresolved_resume_run".into(), json!(trimmed));
    }
    Ok(())
}

/// Parse each `--mount-run` as an alias and a Run.
pub(super) fn mounted_runs(mount_runs: &[String]) -> Result<Value, Error> {
    if mount_runs.len() > 16 {
        return Err(Error::Submit("--mount-run supports at most 16 Runs".into()));
    }
    let mut parsed_mounts = Vec::new();
    let mut seen_names = std::collections::BTreeSet::new();
    for item in mount_runs {
        let (raw_alias, raw_target) = match item.split_once('=') {
            Some((a, r)) => (Some(a.trim()), r.trim()),
            None => (None, item.trim()),
        };
        let (mount_proj, src_run) = split_project_run(None, raw_target)
            .map_err(|_| Error::Submit(format!("invalid --mount-run Run `{raw_target}`")))?;
        if let Some(p) = mount_proj {
            identity::validate_id(p)
                .map_err(|_| Error::Submit(format!("invalid --mount-run Project `{p}`")))?;
        }
        identity::validate_id(src_run)
            .map_err(|_| Error::Submit(format!("invalid --mount-run Run `{src_run}`")))?;
        let alias = raw_alias.unwrap_or(src_run);
        identity::validate_id(alias)
            .map_err(|_| Error::Submit(format!("invalid --mount-run name `{alias}`")))?;
        if !seen_names.insert(alias.to_owned()) {
            return Err(Error::Submit(format!(
                "duplicate --mount-run alias `{alias}`"
            )));
        }
        let mut obj = serde_json::Map::new();
        obj.insert("name".into(), json!(alias));
        if let Some(p) = mount_proj {
            obj.insert("project".into(), json!(p));
        }
        obj.insert("run_id".into(), json!(src_run));
        parsed_mounts.push(Value::Object(obj));
    }
    Ok(json!(parsed_mounts))
}

pub(super) fn check_command(command: &[String]) -> Result<(), Error> {
    if command.len() > ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARGS {
        return Err(Error::Submit(format!(
            "command has {} arguments (limit is {}); put complex invocations in a script file inside your workspace instead",
            command.len(),
            ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARGS
        )));
    }
    let mut total_cmd_bytes: usize = 0;
    for (idx, arg) in command.iter().enumerate() {
        if arg.contains('\0') {
            return Err(Error::Submit(format!(
                "command argument #{idx} contains a NUL byte"
            )));
        }
        if arg.len() > ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARG_BYTES {
            return Err(Error::Submit(format!(
                "command argument #{idx} is {} bytes (limit is {} bytes per argument); put large inline scripts in a file inside your workspace and invoke it (e.g. `-- bash scripts/run.sh`) instead of inlining after `--`",
                arg.len(),
                ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARG_BYTES
            )));
        }
        total_cmd_bytes = total_cmd_bytes.saturating_add(arg.len());
    }
    if total_cmd_bytes > 56 * 1024 {
        return Err(Error::Submit(format!(
            "total command length is {total_cmd_bytes} bytes (Run request JSON limit is 64 KiB); move inline scripts or long argument lists into a file in your workspace"
        )));
    }
    Ok(())
}

pub(super) fn check_shared_datasets(
    shared: &[String],
    data: &[(String, String)],
) -> Result<(), Error> {
    if shared.len() > 32 {
        return Err(Error::Submit(
            "--shared-data accepts at most 32 shared dataset names per Run".into(),
        ));
    }
    let mut seen_shared = std::collections::BTreeSet::new();
    for sd in shared {
        if sd.contains("oss://") {
            return Err(Error::Submit(
                "--shared-data takes the name of a directory below public/datasets/, such as `corpus` for oss://BUCKET/public/datasets/corpus/; `ml-exp data ls --shared` shows the names".into(),
            ));
        }
        identity::validate_id(sd).map_err(|_| {
            Error::Submit(format!("`{sd}` is not a valid --shared-data dataset name"))
        })?;
        if !seen_shared.insert(sd.as_str()) {
            return Err(Error::Submit(format!(
                "duplicate --shared-data name `{sd}`"
            )));
        }
        if data.iter().any(|(n, _)| n == sd) {
            return Err(Error::Submit(format!(
                "--shared-data `{sd}` conflicts with --data `{sd}`; use distinct input names"
            )));
        }
    }
    Ok(())
}

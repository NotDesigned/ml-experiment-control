//! Check the checkpoint and mounts a job would resume from.
use super::*;

pub(super) fn check_mount_backend(
    source: &str,
    target: &str,
    catalog: &[Value],
) -> Result<(), Error> {
    let storage_family = |id: &str| {
        catalog
            .iter()
            .find(|row| row["executor_id"] == id)
            .and_then(|row| row["kind"].as_str())
            .map(|kind| matches!(kind, "slurm" | "baremetal"))
    };
    if matches!((storage_family(source),storage_family(target)),(Some(a),Some(b)) if a!=b) {
        return Err(Error::Submit(format!(
            "--mount-run and --fork-state cannot share state between {source} and {target}. Use --resume-from RUN:CHECKPOINT with a verified OSS archive and read RESUME_DIR"
        )));
    }
    Ok(())
}

pub(super) fn preflight_resume_check(
    client: &Client,
    spec: &Spec,
    target_executor: &str,
    target_exec_doc: &Value,
    catalog: &[Value],
    warnings: &mut Vec<String>,
) -> Result<Option<Value>, Error> {
    if let Some(mounts) = spec.extra.get("mount_runs").and_then(Value::as_array) {
        for mount in mounts {
            let project = mount["project"].as_str().unwrap_or(&spec.project);
            let run = mount["run_id"].as_str().ok_or(Error::Response)?;
            let doc = client.get(&format!(
                "/api/runs/{}/{}",
                observation::segment(project)?,
                observation::segment(run)?
            ))?;
            if let Some(source) = run_executor_from_doc(&doc).filter(|id| *id != target_executor) {
                check_mount_backend(source, target_executor, catalog)?;
            }
        }
    }
    if let Some(rf) = spec.extra.get("resume_from") {
        let src_run = rf
            .get("run_id")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Submit("--resume-from is missing run_id".into()))?;
        let ckpt_id = rf
            .get("checkpoint_id")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Submit("--resume-from is missing checkpoint_id".into()))?;
        ml_exp_core::checkpoints::validate_checkpoint_id(ckpt_id).map_err(|_| {
            Error::Submit(format!(
                "--resume-from checkpoint `{ckpt_id}` is not a valid checkpoint.<sha256> identity"
            ))
        })?;
        let run_doc = client
            .get(&format!(
                "/api/runs/{}/{}",
                observation::segment(&spec.project)?,
                observation::segment(src_run)?
            ))
            .map_err(|err| match err {
                Error::Http(f) if f.status == 404 => Error::Submit(format!(
                    "--resume-from source Run `{}/{src_run}` was not found",
                    spec.project
                )),
                other => other,
            })?;
        let source_executor = run_executor_from_doc(&run_doc);
        let resolved_attempt = match rf
            .get("attempt_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            Some(att) => att.to_owned(),
            None => {
                let ckpt_doc = client
                    .get(&format!(
                        "/api/runs/{}/{}/checkpoints/{}",
                        observation::segment(&spec.project)?,
                        observation::segment(src_run)?,
                        observation::segment(ckpt_id)?
                    ))
                    .map_err(|err| match err {
                        Error::Http(f) if f.status == 404 => Error::Submit(format!(
                            "--resume-from checkpoint `{ckpt_id}` was not found on Run `{}/{src_run}`",
                            spec.project
                        )),
                        other => other,
                    })?;
                ckpt_doc["attempt_id"]
                    .as_str()
                    .ok_or(Error::Response)?
                    .to_owned()
            }
        };
        let attempt_ckpts_doc = client.get(&format!(
            "/api/runs/{}/{}/attempts/{}/checkpoints",
            observation::segment(&spec.project)?,
            observation::segment(src_run)?,
            observation::segment(&resolved_attempt)?
        ))?;
        let info = evaluate_preflight_resume(
            &spec.project,
            src_run,
            &resolved_attempt,
            ckpt_id,
            source_executor,
            target_executor,
            target_exec_doc,
            &attempt_ckpts_doc,
            warnings,
        )?;
        return Ok(Some(info));
    }
    let Some(fork) = spec.extra.get("resume_state_from") else {
        return Ok(None);
    };
    let Some(src_run) = fork.get("run_id").and_then(Value::as_str) else {
        return Ok(None);
    };
    let src_proj = fork
        .get("project")
        .and_then(Value::as_str)
        .unwrap_or(&spec.project);
    let Ok(run_doc) = client.get(&format!(
        "/api/runs/{}/{}",
        observation::segment(src_proj)?,
        observation::segment(src_run)?
    )) else {
        return Ok(None);
    };
    if let Some(src_exec) = run_executor_from_doc(&run_doc).filter(|&src| src != target_executor) {
        check_mount_backend(src_exec, target_executor, catalog)?;
        warnings.push(format!(
            "cross-executor --fork-state ({src_exec} -> {target_executor}): RESUME_STATE_DIR only reads local shared storage on `{src_exec}` and will not copy files to `{target_executor}`; use --resume-from <run>:<checkpoint_id> for cross-executor OSS restore"
        ));
    }
    Ok(None)
}

/// Submit multiple seeds from a single local directory scan/pack (`--seeds 0,1,2`).
/// Validate configuration, Dockerfile, executor limits, datasets and live backend
/// capacity without uploading source, creating a preparation, or submitting a job.
pub fn preflight(client: &Client, base_spec: &Spec) -> Result<Value, Error> {
    preflight_with_seeds(client, base_spec, &[])
}

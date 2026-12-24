//! Resolve settings and start a submission.
use super::*;

pub fn report(value: &Value) -> String {
    let text = |key: &str| value[key].as_str().unwrap_or_default();
    let confirmed = value["status"] == "VERIFIED";
    let run_id = text("run_id");
    let state = value["job_state"].as_str().unwrap_or(text("status"));
    if let Some(phase) = serde_json::from_value::<ml_exp_core::slurm::delivery::DispatchPhase>(
        value["dispatch_phase"].clone(),
    )
    .ok()
    .filter(|_| value["status"] == "SUBMITTING")
    {
        return format!(
            "Accepted {run_id} for background submission. {}.\n  ml-exp status {}/{run_id}",
            phase.label(),
            text("project")
        );
    }
    if confirmed && value["already_submitted"] == true && value["job_over"] == true {
        return format!(
            "Run '{run_id}' already ended ({state}); nothing new was sent.\n  hint: run `ml-exp retry {run_id}` to launch a new attempt, or pick a new Run name."
        );
    }
    let mut lines = vec![format!(
        "{} {}: {}",
        if !confirmed {
            "Sent, but not confirmed yet;"
        } else if value["already_submitted"] == true {
            "Already submitted"
        } else {
            "Submitted"
        },
        run_id,
        state
    )];
    lines.extend(
        value["next"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|next| format!("  {next}")),
    );
    lines.join("\n")
}

/// Freeze the evaluator runtime while resolving the training spec. A queue
/// entry must never follow an alias that changed after the user authorized it.
pub fn periodic_plan(
    spec: &Spec,
    config: &Map<String, Value>,
    catalog: &Value,
) -> Result<ml_exp_core::periodic::Plan, Error> {
    let rows = catalog["executors"].as_array().ok_or(Error::Response)?;
    let parent = choose(spec, rows)?;
    if parent["kind"] == "baremetal"
        || (parent["kind"] == "slurm"
            && (parent["capabilities"]["checkpoint_glob"] != true
                || parent["capabilities"]["oss_checkpoint_archive"] != true))
    {
        return Err(Error::Submit("periodic evaluation needs a trainer with checkpoint scanning and object-store archives".into()));
    }
    let mut raw = config.clone();
    let mut child = spec.clone();
    let target = if let Some(executor) = raw.get("executor").and_then(Value::as_str) {
        child.executor = executor.to_owned();
        let target = rows
            .iter()
            .find(|row| row["executor_id"] == executor)
            .ok_or_else(|| Error::Submit(format!("unknown evaluation executor {executor}")))?;
        if raw.contains_key("runtime") && raw.contains_key("runtime_id") {
            return Err(Error::Submit("specify only one evaluation runtime".into()));
        }
        child.runtime = Some(
            raw.remove("runtime")
                .or_else(|| raw.remove("runtime_id"))
                .and_then(|v| v.as_str().map(str::to_owned))
                .ok_or_else(|| {
                    Error::Submit("evaluation executor needs a prebuilt runtime".into())
                })?,
        );
        let (id, _) = select_prebuilt_runtime(&child, target)?.ok_or(Error::Response)?;
        raw.insert("runtime_id".into(), json!(id));
        target
    } else {
        parent
    };
    let plan: ml_exp_core::periodic::Plan = serde_json::from_value(Value::Object(raw))
        .map_err(|e| Error::Submit(format!("invalid [periodic_eval] ({e})")))?;
    if !plan.validate()
        || target["enabled"] == false
        || target["run_creation"] == false
        || (plan.gpus == 0 && matches!(target["kind"].as_str(), Some("slurm" | "baremetal")))
    {
        return Err(Error::Submit(
            "invalid periodic evaluation plan or unsupported evaluator".into(),
        ));
    }
    child.gpus = plan.gpus;
    child.cpus = Some(plan.cpus);
    child.memory_gb = Some(plan.memory_gb);
    child.walltime_seconds = plan.walltime_seconds;
    let actual = resources(
        &child,
        target["executor_id"].as_str().ok_or(Error::Response)?,
        &target["limits"],
    )?;
    if actual != (plan.gpus, plan.cpus, plan.memory_gb) {
        return Err(Error::Submit(format!(
            "periodic_eval must match the fixed executor size of {} GPUs, {} CPUs and {} GiB",
            actual.0, actual.1, actual.2
        )));
    }
    Ok(plan)
}

pub(super) fn resolve_dynamic_spec(client: &Client, spec: &Spec) -> Result<Spec, Error> {
    if !spec.data.iter().any(|(_, v)| v.starts_with('@'))
        && !spec.extra.contains_key("_unresolved_resume_run")
        && !spec.extra.contains_key("_unresolved_fork_state")
        && !spec.extra.contains_key("_unresolved_mount_runs")
        && !spec.extra.contains_key("_unresolved_auto_upscale")
    {
        return Ok(spec.clone());
    }
    let mut next = spec.clone();
    next.data.clear();
    if spec.data.iter().any(|(_, v)| v.starts_with('@')) {
        let doc = client.get(&format!(
            "/api/projects/{}/dataset-aliases",
            observation::segment(&spec.project)?
        ))?;
        let aliases = doc["aliases"].as_object().ok_or(Error::Response)?;
        for (input_name, value) in &spec.data {
            if let Some(alias) = value.strip_prefix('@') {
                let asset = aliases.get(alias).and_then(Value::as_str).ok_or_else(|| {
                    Error::Submit(format!(
                        "dataset alias @{alias} does not exist in project {}; \
                         set one with `ml-exp data alias {alias} asset.HASH`",
                        spec.project
                    ))
                })?;
                next.data.push((input_name.clone(), asset.to_owned()));
            } else {
                next.data.push((input_name.clone(), value.clone()));
            }
        }
    } else {
        next.data = spec.data.clone();
    }
    if let Some(src_val) = next.extra.remove("_unresolved_resume_run") {
        let src_run = src_val.as_str().ok_or(Error::Response)?;
        let run_doc = client.get(&format!(
            "/api/runs/{}/{}",
            observation::segment(&spec.project)?,
            observation::segment(src_run)?
        ))?;
        let src_att = run_doc["current_attempt_id"]
            .as_str()
            .ok_or_else(|| Error::Submit(format!("Run {src_run} has no Attempt to resume from")))?;
        let ckpts_doc = client
            .get(&format!(
                "/api/runs/{}/{}/checkpoints",
                observation::segment(&spec.project)?,
                observation::segment(src_run)?
            ))
            .ok();
        if let Some(ckpt) = ckpts_doc
            .as_ref()
            .and_then(|d| d["checkpoints"].as_array())
            .and_then(|arr| arr.last())
        {
            if let Some(cid) = ckpt["checkpoint_id"].as_str() {
                let att = ckpt["attempt_id"].as_str().unwrap_or(src_att);
                next.extra.insert(
                    "resume_from".into(),
                    json!({"run_id": src_run, "attempt_id": att, "checkpoint_id": cid}),
                );
            }
        }
        next.extra.insert(
            "resume_state_from".into(),
            json!({"run_id": src_run, "attempt_id": src_att}),
        );
    }
    if next.extra.remove("_unresolved_auto_upscale").is_some() {
        let exec_max = client
            .get("/api/executors")
            .ok()
            .and_then(|doc| {
                let list = doc
                    .get("executors")
                    .and_then(Value::as_array)
                    .or_else(|| doc.as_array())?;
                list.iter()
                    .find(|e| {
                        e.get("executor").and_then(Value::as_str) == Some(spec.executor.as_str())
                            || e.get("id").and_then(Value::as_str) == Some(spec.executor.as_str())
                    })
                    .and_then(|e| {
                        e.pointer("/max_resources/gpus")
                            .or_else(|| e.get("max_gpus"))
                            .and_then(Value::as_u64)
                    })
            })
            .map(|g| g as u32)
            .unwrap_or_else(|| spec.gpus.max(8));
        if exec_max >= spec.gpus && exec_max > 0 {
            next.extra.insert("target_gpus".into(), json!(exec_max));
        }
    }
    if let Some(fork_val) = next.extra.remove("_unresolved_fork_state") {
        let (src_proj_opt, src_run) = if let Some(s) = fork_val.as_str() {
            (None, s.to_owned())
        } else {
            let p = fork_val
                .get("project")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let r = fork_val
                .get("run_id")
                .and_then(Value::as_str)
                .ok_or(Error::Response)?
                .to_owned();
            (p, r)
        };
        let lookup_proj = src_proj_opt.as_deref().unwrap_or(spec.project.as_str());
        let run_doc = client.get(&format!(
            "/api/runs/{}/{}",
            observation::segment(lookup_proj)?,
            observation::segment(&src_run)?
        ))?;
        let src_att = run_doc["current_attempt_id"].as_str().ok_or_else(|| {
            Error::Submit(format!(
                "Run {lookup_proj}/{src_run} has no Attempt to fork state from"
            ))
        })?;
        let mut obj = serde_json::Map::new();
        if let Some(p) = src_proj_opt.filter(|p| p != &spec.project) {
            obj.insert("project".into(), json!(p));
        }
        obj.insert("run_id".into(), json!(src_run));
        obj.insert("attempt_id".into(), json!(src_att));
        next.extra
            .insert("resume_state_from".into(), Value::Object(obj));
    }
    if let Some(mounts_val) = next.extra.remove("_unresolved_mount_runs") {
        let items = mounts_val.as_array().ok_or(Error::Response)?;
        let mut resolved = Vec::with_capacity(items.len());
        for item in items {
            let name = item["name"].as_str().ok_or(Error::Response)?;
            let src_proj_opt = item
                .get("project")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let src_run = item["run_id"].as_str().ok_or(Error::Response)?;
            let lookup_proj = src_proj_opt.as_deref().unwrap_or(spec.project.as_str());
            let run_doc = client.get(&format!(
                "/api/runs/{}/{}",
                observation::segment(lookup_proj)?,
                observation::segment(src_run)?
            ))?;
            let src_att = run_doc["current_attempt_id"].as_str().ok_or_else(|| {
                Error::Submit(format!(
                    "mounted Run {lookup_proj}/{src_run} has no Attempt"
                ))
            })?;
            let mut obj = serde_json::Map::new();
            obj.insert("name".into(), json!(name));
            if let Some(p) = src_proj_opt.filter(|p| p != &spec.project) {
                obj.insert("project".into(), json!(p));
            }
            obj.insert("run_id".into(), json!(src_run));
            obj.insert("attempt_id".into(), json!(src_att));
            resolved.push(Value::Object(obj));
        }
        next.extra.insert("mount_runs".into(), json!(resolved));
    }
    Ok(next)
}

pub fn run(
    client: &Client,
    spec: &Spec,
    state_directory: &Path,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.submission_health()?;
    let resolved = resolve_dynamic_spec(client, spec)?;
    let catalog = client.get("/api/executors").ok();
    let rows = catalog
        .as_ref()
        .and_then(|v| v["executors"].as_array())
        .map(Vec::as_slice);
    let prebuilt = match rows.and_then(|rows| choose(&resolved, rows).ok()) {
        Some(chosen) => select_prebuilt_runtime(&resolved, chosen)?,
        None => None,
    };
    let resolved = apply_path_prepend(&resolved, prebuilt.is_some());
    let dockerfile = if prebuilt.is_some() {
        None
    } else {
        Some(read_dockerfile(&resolved.directory, &resolved.dockerfile)?)
    };
    let archive = sources::pack_directory_with_excludes(&resolved.directory, &resolved.exclude)?;
    if let Some(warn) = archive.nested_exclude_warning() {
        (hooks.progress)(&format!("WARNING: {warn}"));
    }
    if let Some(warn) = archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES) {
        (hooks.progress)(&format!("WARNING: {warn}"));
    }
    run_with_archive(
        client,
        &resolved,
        dockerfile,
        prebuilt,
        rows,
        archive,
        &health,
        state_directory,
        hooks,
    )
}

pub(super) fn executor_offline_reason(executor_id: &str, executor: &Value) -> Option<String> {
    if executor
        .pointer("/health/autoscale_ready")
        .and_then(Value::as_bool)
        == Some(true)
        || executor.pointer("/health/status").and_then(Value::as_str) == Some("STANDBY")
    {
        return None;
    }
    let is_offline = executor.get("online").and_then(Value::as_bool) == Some(false)
        || executor.pointer("/health/status").and_then(Value::as_str) == Some("OFFLINE");
    if !is_offline {
        return None;
    }
    if executor["kind"].as_str() == Some("agent") {
        return Some(format!(
            "agent executor '{executor_id}' is currently OFFLINE (no active agent session connected) — start your Colab/workstation agent (`ml-exp agent colab up` or `autoscale`), or set ML_EXP_ALLOW_OFFLINE=1 to pre-queue"
        ));
    }
    let since = executor
        .pointer("/health/offline_since")
        .and_then(Value::as_str)
        .map(|s| format!(" since {s}"))
        .unwrap_or_default();
    let err = executor
        .pointer("/health/last_error")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|e| format!(" ({e})"))
        .unwrap_or_default();
    Some(format!(
        "executor '{executor_id}' is currently OFFLINE (gateway unreachable{since}{err}) — choose an online executor via `--executor` or check `ml-exp backend --refresh {executor_id}` (set ML_EXP_ALLOW_OFFLINE=1 to override)"
    ))
}

pub(super) fn backfill_hint(seconds: u64, executor: &Value) -> Option<String> {
    if executor["kind"] != "slurm"
        || executor["capabilities"]["backfill"]["scheduler_type"] != "sched/backfill"
    {
        return None;
    }
    let limit = format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    );
    let at_max = if executor["limits"]["walltime_seconds"] == seconds {
        " (executor maximum)"
    } else {
        ""
    };
    Some(format!(
        "Slurm backfill enabled. Requested time limit {limit}{at_max}. Shorter jobs using fewer GPUs may start sooner. Set --time to a realistic upper bound including setup, checkpointing and a safety margin. Slurm stops the job at the limit."
    ))
}

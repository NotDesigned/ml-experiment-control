//! Capacity warnings and executor input checks.
use super::*;

pub(super) fn shared_storage_warnings(doc: &Value) -> Vec<String> {
    let s = &doc["shared_storage"];
    let mut warnings = Vec::new();
    for key in ["bytes", "inodes"] {
        let Some(free) = s[format!("fs_avail_{key}")].as_u64() else {
            continue;
        };
        let Some(total) = s[format!("fs_total_{key}")].as_u64() else {
            continue;
        };
        if total > 0
            && free <= total
            && (u128::from(free) * 10 < u128::from(total)
                || (key == "bytes" && free < 200 * 1024 * 1024 * 1024))
        {
            warnings.push(format!(
                "shared storage low ({free}/{total} {key} free in recent worker sample)"
            ));
        }
    }
    warnings
}

#[test]
fn shared_storage_warns_independently_at_three_percent_free() {
    let mut doc = json!({"shared_storage":{"fs_avail_bytes":300_u64<<30,"fs_total_bytes":10000_u64<<30,"fs_avail_inodes":3,"fs_total_inodes":100}});
    let warnings = preflight_capacity_warnings("cluster", None, 2, &doc);
    assert_eq!(warnings.len(), 2);
    assert!(warnings[1].contains("inodes"));
    doc["shared_storage"]["fs_avail_inodes"] = Value::Null;
    assert_eq!(shared_storage_warnings(&doc).len(), 1);
    assert!(shared_storage_warnings(&json!({})).is_empty());
}

pub(super) fn preflight_capacity_warnings(
    chosen_id: &str,
    allocation: Option<&str>,
    gpus: u32,
    cap_doc: &Value,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let qs = cap_doc
        .pointer("/data/queue_summary")
        .or_else(|| cap_doc.get("queue_summary"));
    if allocation == Some("guaranteed") {
        let self_quota = qs.and_then(|q| q.get("self_quota").or_else(|| q.get("self")));
        if let Some(self_cap) = self_quota
            .and_then(|sq| sq.get("guaranteed_cap_gpus"))
            .and_then(Value::as_u64)
        {
            if u64::from(gpus) > self_cap {
                warnings.push(format!(
                    "requested {gpus} GPUs with --allocation guaranteed exceeds your personal guaranteed cap ({self_cap} GPUs) — this Run cannot start in guaranteed mode; use --allocation auto, --allocation allow_idle, or --gpus <= {self_cap}"
                ));
            } else {
                let self_free = self_quota
                    .and_then(|sq| sq.get("free_gpus"))
                    .and_then(Value::as_u64)
                    .or_else(|| {
                        self_quota
                            .and_then(|sq| sq.get("guaranteed_running_gpus"))
                            .and_then(Value::as_u64)
                            .map(|running| self_cap.saturating_sub(running))
                    });
                if let Some(free) = self_free.filter(|&free| u64::from(gpus) > free) {
                    warnings.push(format!(
                        "requested {gpus} guaranteed GPUs but only {free}/{self_cap} personal guaranteed GPU(s) free right now — will queue unless using --allocation auto or allow_idle"
                    ));
                }
            }
        }
        if let (Some(pool_free), Some(pool_total), Some(pool_used)) = (
            qs.and_then(|q| q.get("workspace_guaranteed_free_gpus"))
                .and_then(Value::as_u64)
                .filter(|&pf| u64::from(gpus) > pf),
            qs.and_then(|q| q.get("workspace_guaranteed_total_gpus"))
                .and_then(Value::as_u64),
            qs.and_then(|q| q.get("workspace_guaranteed_gpus"))
                .and_then(Value::as_u64),
        ) {
            warnings.push(format!(
                "requested {gpus} guaranteed GPUs but shared sub-quota pool only has {pool_free}/{pool_total} guaranteed GPU(s) remaining ({pool_used}/{pool_total} in use across team) — will queue on GuaranteedCheckSelfFail unless using --allocation auto or allow_idle"
            ));
        }
    }
    if gpus > 0 {
        let slot_key = match gpus {
            1 => Some("1"),
            2 => Some("2"),
            3..=4 => Some("4"),
            5..=8 => Some("8"),
            _ => None,
        };
        if let Some(sk) = slot_key {
            let slot_count = qs
                .and_then(|q| {
                    q.pointer(&format!("/slots_by_gpus/{sk}"))
                        .or_else(|| q.pointer(&format!("/slots_now/{sk}")))
                })
                .and_then(Value::as_u64);
            if slot_count == Some(0) {
                warnings.push(format!(
                    "{chosen_id} currently has 0 immediate {sk}-GPU slot(s) free (job will queue)"
                ));
            }
        }
    }
    if let Some(avail) = cap_doc
        .pointer("/data/storage/fs_avail_bytes")
        .or_else(|| cap_doc.pointer("/storage/fs_avail_bytes"))
        .and_then(Value::as_u64)
    {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        const TIB: f64 = 1024.0 * GIB;
        let total = cap_doc
            .pointer("/data/storage/fs_total_bytes")
            .or_else(|| cap_doc.pointer("/storage/fs_total_bytes"))
            .and_then(Value::as_u64);
        let is_agent = cap_doc.pointer("/data/kind").and_then(Value::as_str) == Some("agent")
            || cap_doc.pointer("/data/agent").is_some();
        let warn_bytes: u64 = if is_agent {
            20 * 1024 * 1024 * 1024
        } else {
            200 * 1024 * 1024 * 1024
        };
        let pct_low = !is_agent && total.is_some_and(|t| t > 0 && (avail as f64 / t as f64) < 0.10);
        if avail < warn_bytes || pct_low {
            let total_str = total
                .map(|t| format!(" / {:.2} TiB", t as f64 / TIB))
                .unwrap_or_default();
            warnings.push(format!(
                "{chosen_id} storage low ({:.1} GiB free{total_str}) — package_publication may hit ENOSPC; run `ml-exp purge --failed --older-than 1d` or `ml-exp storage`",
                avail as f64 / GIB
            ));
        }
    }
    warnings.extend(shared_storage_warnings(cap_doc));
    warnings
}

pub(super) fn agent_version_supports_shared_mounts(ver: &str) -> bool {
    let mut parts = ver.trim().trim_start_matches('v').split('.');
    let major = parts.next().and_then(|s| s.parse::<u32>().ok());
    let minor = parts.next().and_then(|s| s.parse::<u32>().ok());
    match (major, minor) {
        (Some(maj), Some(min)) => (maj, min) >= (0, 29),
        _ => false,
    }
}

pub(super) fn pre_029_agent_session_version(cap_doc: &Value) -> Option<String> {
    if cap_doc.pointer("/data/kind").and_then(Value::as_str) != Some("agent") {
        return None;
    }
    let sessions = cap_doc
        .pointer("/data/agent/sessions")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())?;
    if sessions.iter().any(|s| {
        s["agent_version"]
            .as_str()
            .is_some_and(agent_version_supports_shared_mounts)
    }) {
        return None;
    }
    sessions
        .iter()
        .find_map(|s| s["agent_version"].as_str().map(str::to_owned))
}

pub(super) fn validate_environment(spec: &Spec) -> Result<(), Error> {
    if let Some(key) = ml_exp_core::environment::invalid_key(&spec.env) {
        let key = if key.len() <= 128 && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            key
        } else {
            "<invalid name>"
        };
        return Err(Error::Submit(format!(
            "invalid or reserved environment variable `{key}`; remove this --env entry. The worker sets platform variables automatically"
        )));
    }
    Ok(())
}

pub(super) fn validate_glob_executor(
    spec: &Spec,
    executor_id: &str,
    executor: &Value,
) -> Result<(), Error> {
    if executor["kind"] == "slurm"
        && spec.extra.contains_key("checkpoint_glob")
        && (executor["capabilities"]["checkpoint_glob"] != true
            || (spec.extra.get("checkpoint_archive").and_then(Value::as_str) != Some("off")
                && executor["capabilities"]["oss_checkpoint_archive"] != true))
    {
        return Err(Error::Submit(format!(
            "{executor_id} (Slurm) does not support --checkpoint-glob with the requested archive policy. Check executor capabilities or choose a scanning executor."
        )));
    }
    Ok(())
}

// Only consult the already fetched catalog for a frozen, unsent preparation.
// A family prefix may now resolve to a different executor.
pub(super) fn validate_saved_executor_inputs<'a>(
    spec: &Spec,
    id: &str,
    catalog: Option<&'a [Value]>,
) -> Result<&'a Value, Error> {
    let executor = catalog
        .and_then(|rows| rows.iter().find(|row| row["executor_id"] == id))
        .filter(|row| row["kind"].as_str().is_some_and(|kind| !kind.is_empty()))
        .ok_or_else(|| {
            Error::Submit(format!(
                "cannot verify saved executor inputs for {id}; nothing was sent"
            ))
        })?;
    validate_executor_inputs(spec, id, executor)?;
    Ok(executor)
}

pub(super) fn validate_saved_glob(
    spec: &Spec,
    id: &str,
    catalog: Option<&[Value]>,
) -> Result<(), Error> {
    if !spec.extra.contains_key("checkpoint_glob") {
        return Ok(());
    }
    let executor = catalog
        .and_then(|rows| rows.iter().find(|row| row["executor_id"] == id))
        .filter(|row| row["kind"].as_str().is_some_and(|kind| !kind.is_empty()))
        .ok_or_else(|| {
            Error::Submit(format!(
                "cannot verify --checkpoint-glob support for saved executor {id}; nothing was sent"
            ))
        })?;
    validate_glob_executor(spec, id, executor)
}

pub(super) fn validate_executor_inputs(
    spec: &Spec,
    executor_id: &str,
    executor: &Value,
) -> Result<(), Error> {
    validate_environment(spec)?;
    if executor.pointer("/capabilities/agent/sdk_ready") == Some(&Value::Bool(false)) {
        return Err(Error::Submit(format!(
            "{executor_id} has no available agent with metrics SDK support (>= 0.39.0); run `ml-exp agent upgrade {executor_id}` and wait for reconnection"
        )));
    }
    let ht_run = executor
        .pointer("/capabilities/launcher")
        .and_then(Value::as_str)
        == Some("ht-run");
    if ht_run || matches!(executor["kind"].as_str(), Some("slurm" | "baremetal")) {
        ml_exp_core::slurm::managed::resolve_argv(
            &spec.command,
            spec.extra.get("torchrun").and_then(Value::as_bool) == Some(true),
            spec.gpus,
            ht_run,
            &spec.env,
        )
        .map_err(|reason| Error::Submit(reason.into()))?;
    }
    if ht_run
        && (!spec.shared_datasets.is_empty()
            || (!spec.data.is_empty()
                && executor["capabilities"]["dataset_access"] != "sealed-files"))
    {
        return Err(Error::Submit(format!(
            "{executor_id} uses ht-run, which cannot bind --shared-data read-only. Use --data on an executor with managed dataset support"
        )));
    }
    let slurm_non_apptainer = executor["kind"] == "slurm"
        && executor
            .pointer("/capabilities/launcher")
            .and_then(Value::as_str)
            != Some("apptainer");
    if slurm_non_apptainer && !spec.shared_datasets.is_empty() {
        return Err(Error::Submit(format!(
            "{executor_id} Slurm launcher cannot enforce --shared-data read-only mounts; use an Apptainer executor"
        )));
    }
    validate_glob_executor(spec, executor_id, executor)?;
    if spec.shared_datasets.is_empty() {
        return Ok(());
    }
    let available_shared = executor
        .pointer("/capabilities/shared_datasets")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    for wanted in &spec.shared_datasets {
        if !available_shared
            .iter()
            .any(|d| d["name"].as_str().is_some_and(|n| n == wanted))
        {
            let names: Vec<&str> = available_shared
                .iter()
                .filter_map(|d| d["name"].as_str())
                .collect();
            let avail_note = if names.is_empty() {
                "none registered on this executor".to_owned()
            } else {
                format!("available: {}", names.join(", "))
            };
            return Err(Error::Submit(format!(
                "shared dataset `{wanted}` is not registered on {executor_id} ({avail_note}; run `ml-exp data ls --shared`)"
            )));
        }
    }
    Ok(())
}

pub(super) fn run_executor_from_doc(run_doc: &Value) -> Option<&str> {
    run_doc
        .pointer("/evidence/scheduler/detail/backend")
        .or_else(|| run_doc.pointer("/native_submission/preflight_summary/backend"))
        .or_else(|| run_doc.pointer("/manifest/metadata/backend/executor"))
        .or_else(|| run_doc.pointer("/backend/executor"))
        .or_else(|| run_doc.pointer("/scheduler/backend"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_preflight_resume(
    project: &str,
    src_run: &str,
    resolved_attempt: &str,
    checkpoint_id: &str,
    source_executor: Option<&str>,
    target_executor: &str,
    target_exec_doc: &Value,
    attempt_ckpts_doc: &Value,
    warnings: &mut Vec<String>,
) -> Result<Value, Error> {
    let ckpt_entry = attempt_ckpts_doc
        .get("checkpoints")
        .and_then(Value::as_array)
        .and_then(|rows| {
            rows.iter()
                .find(|row| row["checkpoint_id"].as_str() == Some(checkpoint_id))
        })
        .ok_or_else(|| {
            Error::Submit(format!(
                "--resume-from checkpoint `{checkpoint_id}` was not found in `{project}/{src_run}/{resolved_attempt}`"
            ))
        })?;
    let ownership_matches = ["project", "run_id", "attempt_id"].iter().all(|field| {
        let expected = match *field {
            "project" => project,
            "run_id" => src_run,
            "attempt_id" => resolved_attempt,
            _ => unreachable!(),
        };
        ckpt_entry[*field].as_str() == Some(expected)
    });
    if !ownership_matches {
        return Err(Error::Submit(format!(
            "--resume-from checkpoint {} has inconsistent source ownership for {}/{}/{}",
            checkpoint_id, project, src_run, resolved_attempt
        )));
    }
    let step = ckpt_entry["step"].as_u64();
    let oss_archived = attempt_ckpts_doc
        .get("archives")
        .and_then(|m| m.get(checkpoint_id))
        .is_some_and(|v| !v.is_null());
    let state_purged = attempt_ckpts_doc
        .pointer("/state_purge/status")
        .and_then(Value::as_str)
        == Some("PURGED");
    let cross_executor = source_executor.is_some_and(|src| src != target_executor);
    let target_kind = target_exec_doc["kind"].as_str().unwrap_or("cloud");
    let slurm_restore =
        target_kind == "slurm" && target_exec_doc["capabilities"]["oss_checkpoint_restore"] == true;
    let target_has_oss = slurm_restore
        || target_exec_doc.pointer("/capabilities/result_objects") == Some(&json!(true));

    if cross_executor {
        let src = source_executor.unwrap_or("unknown");
        if target_kind == "baremetal" || target_kind == "slurm" && !slurm_restore {
            return Err(Error::Submit(format!(
                "cross-executor --resume-from ({src} -> {target_executor}) is not supported on `{target_kind}` executors; target a cloud or agent executor with OSS checkpoint restore"
            )));
        }
        if !target_has_oss {
            return Err(Error::Submit(format!(
                "cross-executor --resume-from ({src} -> {target_executor}) requires OSS artifacts/checkpoint archiving enabled on the server"
            )));
        }
        if !oss_archived {
            return Err(Error::Submit(format!(
                "checkpoint `{checkpoint_id}` on `{src}` ({project}/{src_run}/{resolved_attempt}) is NOT archived in OSS; cross-executor --resume-from to `{target_executor}` requires a verified OSS archive receipt (would fail with CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED)"
            )));
        }
    } else if state_purged && !oss_archived {
        return Err(Error::Submit(format!(
            "checkpoint `{checkpoint_id}` ({project}/{src_run}/{resolved_attempt}) has its backend state/ purged and no verified OSS archive copy"
        )));
    } else if state_purged && oss_archived && !target_has_oss {
        warnings.push(format!(
            "checkpoint `{checkpoint_id}` backend state/ is purged; restore requires OSS artifacts enabled on the server"
        ));
    }

    let delivery = if cross_executor || state_purged || (slurm_restore && oss_archived) {
        "oss_archive"
    } else if oss_archived {
        "local_or_oss"
    } else {
        "local_storage"
    };
    Ok(json!({
        "run_id": src_run,
        "attempt_id": resolved_attempt,
        "checkpoint_id": checkpoint_id,
        "step": step,
        "source_executor": source_executor,
        "target_executor": target_executor,
        "cross_executor": cross_executor,
        "oss_archived": oss_archived,
        "state_purged": state_purged,
        "delivery": delivery,
    }))
}

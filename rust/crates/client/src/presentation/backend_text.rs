//! Capacity details of one backend.
use super::*;

pub(super) fn backend_details(value: &Value, show_backfill: bool) -> String {
    if let Some(executors) = get(value, "executors")
        .as_array()
        .or_else(|| value.as_array())
    {
        return executor_table(executors);
    }

    let executor = text(get(value, "executor_id"), "unknown");
    let offline = capacity_is_offline(value);
    let data = object(get(value, "data"));
    let status = if offline {
        "OFFLINE".to_owned()
    } else if let Some(s) = get(value, "status").as_str().filter(|s| !s.is_empty()) {
        s.to_owned()
    } else if let Some(agent_obj) = get(data, "agent").as_object() {
        if agent_obj.get("online").and_then(Value::as_bool) != Some(true) {
            "OFFLINE".to_owned()
        } else if agent_obj.get("draining").and_then(Value::as_bool) == Some(true) {
            "DRAINING".to_owned()
        } else {
            "ONLINE".to_owned()
        }
    } else {
        "UNKNOWN".to_owned()
    };
    let partition_label = get(data, "partition")
        .as_str()
        .map(|p| format!(" · partition {p}"))
        .unwrap_or_default();
    let mut lines = vec![format!("Backend: {executor} ({status}{partition_label})")];
    let backfill = &data["queue_summary"]["backfill"];
    if show_backfill && !offline && backfill["scheduler_type"] == "sched/backfill" {
        let interval = backfill["interval_seconds"]
            .as_u64()
            .map(|s| format!(" ({}s interval)", s))
            .unwrap_or_default();
        lines.push(format!("Slurm backfill enabled{interval}. Set --time to a realistic runtime plus margin. Shorter jobs using fewer GPUs may start sooner."));
    }
    if !offline {
        if let Some(storage) = shared_storage_label(value) {
            lines.push(storage);
        }
    }
    if offline {
        offline_lines(value, data, &mut lines);
        return lines.join("\n");
    }
    if truth(data) {
        if let Some(agent_obj) = get(data, "agent").as_object() {
            agent_lines(agent_obj, data, &executor, &mut lines);
            return lines.join("\n");
        }
        let computed_slurm_summary =
            if get(data, "queue_summary").is_null() && get(data, "nodes").is_array() {
                serde_json::from_value::<ml_exp_core::slurm::AllocationSnapshot>(data.clone())
                    .ok()
                    .map(|snap| ml_exp_core::slurm::summarize_allocation(&snap))
            } else {
                None
            };
        let queue_summary_val = computed_slurm_summary
            .as_ref()
            .unwrap_or_else(|| get(data, "queue_summary"));

        let res = object(get(data, "resources"));
        let gpus = object(get(res, "gpus"));
        let is_npu =
            get(data, "accelerator").as_str() == Some("npu") || get(data, "ascend").is_object();
        let dev_unit = if is_npu { "NPU" } else { "GPU" };
        let is_slurm = matches!(get(data, "source").as_str(), Some("slurm" | "baremetal"))
            || get(data, "nodes").is_array();
        if let Some(model) = get(data, "device_model").as_str() {
            lines.push(format!("Device: {model}"));
        }
        if truth(gpus) {
            if is_slurm && queue_summary_val.is_object() {
                let usable_free = queue_summary_val["usable_gpus_free"]
                    .as_u64()
                    .unwrap_or_else(|| get(gpus, "unallocated").as_u64().unwrap_or(0));
                let unavail_free = queue_summary_val["unavailable_gpus_free"]
                    .as_u64()
                    .unwrap_or(0);
                let unavail_nodes = queue_summary_val["unavailable_nodes"].as_u64().unwrap_or(0);
                let mut gpu_line = format!(
                    "Usable {dev_unit}s: {usable_free} free / {} total ({} allocated",
                    text(get(gpus, "total"), "?"),
                    text(get(gpus, "allocated"), "?")
                );
                if unavail_nodes > 0 {
                    gpu_line.push_str(&format!(
                        ", {unavail_free} on {unavail_nodes} unavailable node(s)"
                    ));
                }
                gpu_line.push(')');
                lines.push(gpu_line);
                let qos = &queue_summary_val["slurm_qos"];
                if let (Some(standard), Some(preemptible)) = (
                    qos["standard_gpus_allocated"].as_u64(),
                    qos["preemptible_gpus_allocated"].as_u64(),
                ) {
                    lines.push(format!(
                        "GPU allocation: {standard} standard, {preemptible} preemptible (subject to scheduling)"
                    ));
                }
                if let (Some(used), Some(limit)) = (
                    qos["personal_gpus_used"].as_u64(),
                    qos["personal_gpu_limit"].as_u64(),
                ) {
                    lines.push(format!("Your QoS GPU quota: {used} / {limit} used"));
                }
            } else {
                if let Some(sq) = queue_summary_val
                    .get("self_quota")
                    .and_then(Value::as_object)
                {
                    self_quota_lines(sq, &mut lines);
                }
                let label = if queue_summary_val.get("self_quota").is_some() {
                    "Workspace Pool"
                } else {
                    "Quota GPUs"
                };
                let mut gpu_line = format!(
                    "{label}: {} free / {} total ({} allocated",
                    text(get(gpus, "unallocated"), "?"),
                    text(get(gpus, "total"), "?"),
                    text(get(gpus, "allocated"), "?")
                );
                let ws_guar = queue_summary_val
                    .get("workspace_guaranteed_gpus")
                    .and_then(Value::as_u64);
                let ws_idle = queue_summary_val
                    .get("workspace_idle_gpus")
                    .and_then(Value::as_u64);
                if let Some(g) = ws_guar {
                    let pool_total = queue_summary_val
                        .get("workspace_guaranteed_total_gpus")
                        .and_then(Value::as_u64)
                        .or_else(|| get(gpus, "total").as_u64());
                    if let Some(t) = pool_total {
                        gpu_line.push_str(&format!("; {g}/{t} guaranteed"));
                    } else {
                        gpu_line.push_str(&format!("; {g} guaranteed"));
                    }
                    if let Some(idle) = ws_idle {
                        gpu_line.push_str(&format!(", {idle} idle-preemptible"));
                    }
                } else if let Some(idle) = ws_idle {
                    gpu_line.push_str(&format!(", {idle} idle-preemptible"));
                } else if let Some(used_total) = get(gpus, "used_including_idle").as_u64() {
                    gpu_line.push_str(&format!(", {used_total} active incl. allow_idle"));
                }
                gpu_line.push(')');
                lines.push(gpu_line);
            }
        }
        let cpus = object(get(res, "cpus"));
        if truth(cpus) {
            lines.push(format!(
                "Quota CPUs: {} free / {} total",
                text(
                    queue_summary_val
                        .get("usable_cpus_free")
                        .unwrap_or_else(|| get(cpus, "unallocated")),
                    "?"
                ),
                text(get(cpus, "total"), "?")
            ));
        }
        if let Some(mem_free) = queue_summary_val
            .get("usable_memory_bytes_free")
            .unwrap_or_else(|| get(object(get(res, "memory_bytes")), "unallocated"))
            .as_u64()
        {
            lines.push(format!(
                "Quota Memory Free: {} GiB",
                mem_free / (1024 * 1024 * 1024)
            ));
        }
        if let Some(avail) = get(get(data, "storage"), "fs_avail_bytes").as_u64() {
            let total = get(get(data, "storage"), "fs_total_bytes").as_u64();
            let fmt_sz = |b: u64| {
                const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
                const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
                if (b as f64) >= TIB {
                    format!("{:.2} TiB", b as f64 / TIB)
                } else {
                    format!("{:.1} GiB", b as f64 / GIB)
                }
            };
            let (pct_str, low_warn) = match total.filter(|&t| t > 0) {
                Some(t) => {
                    let pct = (avail as f64 * 100.0) / (t as f64);
                    let low = pct < 15.0 || avail < 500 * 1024 * 1024 * 1024;
                    (
                        format!(" / {} ({pct:.0}% free)", fmt_sz(t)),
                        if low { " [LOW SPACE WARNING]" } else { "" },
                    )
                }
                None => (
                    String::new(),
                    if avail < 500 * 1024 * 1024 * 1024 {
                        " [LOW SPACE WARNING]"
                    } else {
                        ""
                    },
                ),
            };
            let fs_label = if is_slurm {
                "Shared FS Free"
            } else {
                "Shared Storage Free"
            };
            lines.push(format!("{fs_label}: {}{pct_str}{low_warn}", fmt_sz(avail)));
        }
        if let Some(queue_summary) = queue_summary_val.as_object() {
            placement_lines(queue_summary, data, dev_unit, &mut lines);
        }
    }
    if let Some(diag) = get(value, "diagnostic").as_str().filter(|s| !s.is_empty()) {
        let hint = match diag {
            "SCHEDULER_QUERY_UNAVAILABLE" => {
                " (scheduler/SSH gateway unreachable or query timed out)"
            }
            "QUERY_IN_PROGRESS" => " (another refresh is already in flight)",
            _ => "",
        };
        lines.push(format!("Diagnostic: {diag}{hint}"));
    }
    if let Some(obs) = get(value, "observed_at").as_str() {
        lines.push(format!("Observed: {obs} (pass `--refresh` for live query)"));
    } else if let Some(checked) = get(value, "checked_at").as_str() {
        lines.push(format!("Checked: {checked}"));
    }
    lines.join("\n")
}

/// One line for each configured executor.
pub(super) fn executor_table(executors: &[Value]) -> String {
    let headers = vec![
        "EXECUTOR".to_owned(),
        "STATUS".to_owned(),
        "KIND".to_owned(),
        "MAX_GPUS".to_owned(),
        "MAX_CPUS".to_owned(),
        "MAX_MEM_GB".to_owned(),
        "ALLOCATIONS".to_owned(),
    ];
    let mut rows = Vec::new();
    for ex in executors {
        let id = text(get(ex, "executor_id"), "-");
        let status_cell = match ex.pointer("/health/status").and_then(Value::as_str) {
            Some("OFFLINE") => "OFFLINE".to_owned(),
            Some("DRAINING") => "DRAINING".to_owned(),
            Some("STANDBY") => "STANDBY".to_owned(),
            Some("ONLINE") => "ONLINE".to_owned(),
            _ if ex.get("online").and_then(Value::as_bool) == Some(false) => "OFFLINE".to_owned(),
            _ if ex.get("enabled").and_then(Value::as_bool) == Some(false) => "DISABLED".to_owned(),
            _ => "ONLINE".to_owned(),
        };
        let kind_raw = text(get(ex, "kind"), "-");
        let kind = match get(ex, "device_model").as_str() {
            Some(model) => format!("{kind_raw}({model})"),
            None => kind_raw,
        };
        let limits = object(get(ex, "limits"));
        let gpus = text(get(limits, "gpus"), "-");
        let cpus = text(get(limits, "cpus"), "-");
        let mem = text(get(limits, "memory_gb"), "-");
        let prebuilt: Vec<&str> = get(ex, "capabilities")
            .get("prebuilt_runtimes")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|r| {
                        r.get("name")
                            .and_then(Value::as_str)
                            .or_else(|| r.get("runtime_id").and_then(Value::as_str))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let allocs = get(ex, "allocation_policies")
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .or_else(|| {
                get(ex, "partition").as_str().map(|p| {
                    if prebuilt.is_empty() {
                        format!("partition={p}")
                    } else {
                        format!("partition={p} runtimes={}", prebuilt.join(","))
                    }
                })
            })
            .or_else(|| {
                if get(ex, "kind").as_str() == Some("agent") {
                    let mut parts = Vec::new();
                    if let Some(reason) = ex
                        .pointer("/capabilities/agent/claim_blocker")
                        .filter(|v| v.is_string())
                    {
                        parts.push(text(reason, "-"));
                    }
                    if let Some(sess) = ex.pointer("/health/sessions").and_then(Value::as_u64) {
                        let max_s = ex
                            .pointer("/capabilities/agent/max_sessions")
                            .and_then(Value::as_u64)
                            .unwrap_or(1);
                        parts.push(format!("sess={sess}/{max_s}"));
                    }
                    if let (Some(free_g), Some(tot_g)) = (
                        ex.pointer("/health/free_gpus").and_then(Value::as_u64),
                        ex.pointer("/health/total_gpus").and_then(Value::as_u64),
                    ) {
                        let models: Vec<&str> = ex
                            .pointer("/health/gpu_models")
                            .and_then(Value::as_array)
                            .map(|a| a.iter().filter_map(Value::as_str).collect())
                            .unwrap_or_default();
                        if models.is_empty() {
                            parts.push(format!("gpus={free_g}/{tot_g}"));
                        } else {
                            parts.push(format!("gpus={free_g}/{tot_g} ({})", models.join(",")));
                        }
                    }
                    if ex
                        .pointer("/health/autoscale_ready")
                        .and_then(Value::as_bool)
                        == Some(true)
                    {
                        if let Some(cu) = ex
                            .pointer("/health/provisioner/balance_cu")
                            .and_then(Value::as_f64)
                        {
                            parts.push(format!("autoscale({cu:.1}CU)"));
                        } else {
                            parts.push("autoscale".to_owned());
                        }
                    }
                    if !prebuilt.is_empty() {
                        parts.push(format!("runtimes={}", prebuilt.join(",")));
                    }
                    if parts.is_empty() {
                        None
                    } else {
                        Some(parts.join(" "))
                    }
                } else if !prebuilt.is_empty() {
                    Some(format!("runtimes={}", prebuilt.join(",")))
                } else {
                    None
                }
            })
            .unwrap_or_else(|| "-".into());
        let allocs = match shared_storage_label(ex) {
            Some(storage) => format!("{allocs} · {storage}"),
            None => allocs,
        };
        rows.push(vec![id, status_cell, kind, gpus, cpus, mem, allocs]);
    }
    fmt_table(&headers, &rows)
}

pub(super) fn offline_lines(value: &Value, data: &Value, lines: &mut Vec<String>) {
    if get(data, "agent").is_object() || get(data, "kind").as_str() == Some("agent") {
        let queued = data
            .pointer("/agent/queued_jobs")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let max_s = data
            .pointer("/agent/max_sessions")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        lines.push(format!(
                "Status: OFFLINE — no active agent session connected (0/{max_s} sessions; {queued} queued)"
            ));
        lines.push("Hint: Start the Colab cell or `ml-exp-worker-rs agent` to bring this executor ONLINE automatically.".into());
        return;
    }
    let gw = value.get("gateway_health");
    let since = gw
        .and_then(|g| g.get("offline_since"))
        .and_then(Value::as_str);
    let err = gw
        .and_then(|g| g.get("last_error"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let since_note = since.map(|s| format!(" since {s}")).unwrap_or_default();
    lines.push(format!(
            "Status: OFFLINE — SSH/scheduler gateway unreachable{since_note} (stale capacity snapshot hidden)"
        ));
    if let Some(e) = err {
        lines.push(format!("Last Error: {e}"));
    }
    if let Some(obs) = get(value, "observed_at").as_str() {
        lines.push(format!(
            "Last Online Snapshot: {obs} (auto-recovers to ONLINE when gateway reconnects)"
        ));
    }
}

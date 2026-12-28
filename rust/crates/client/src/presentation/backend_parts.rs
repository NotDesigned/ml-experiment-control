//! Agent pool, personal quota and placement lines.
use super::*;

/// Sessions, provisioner, devices and queue of an agent pool.
pub(super) fn agent_lines(
    agent_obj: &serde_json::Map<String, Value>,
    data: &Value,
    executor: &str,
    lines: &mut Vec<String>,
) {
    let sess_cnt = agent_obj
        .get("session_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let max_sess = agent_obj
        .get("max_sessions")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    let draining = agent_obj
        .get("draining")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let free_g = agent_obj
        .get("free_gpus")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let tot_g = agent_obj
        .get("total_gpus")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let alloc_g = agent_obj
        .get("allocated_gpus")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let ext_g = agent_obj
        .get("external_busy_gpus")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let q = agent_obj
        .get("queued_jobs")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let r = agent_obj
        .get("running_jobs")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let models: Vec<&str> = agent_obj
        .get("gpu_models")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let is_tpu = models
        .iter()
        .any(|m| ml_exp_core::cloud::agent::is_tpu_model(m))
        || executor.contains("tpu");
    let autoscale_ready = agent_obj
        .get("autoscale_ready")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let pool_suffix = if draining {
        " (DRAINING)"
    } else if sess_cnt == 0 && autoscale_ready {
        " (STANDBY autoscaler ready)"
    } else {
        ""
    };
    lines.push(format!(
        "Agent Pool: {sess_cnt}/{max_sess} session(s) online{pool_suffix}"
    ));
    if let Some(reason) = agent_obj.get("claim_blocker").filter(|v| v.is_string()) {
        lines.push(format!("Training blocked: {}", text(reason, "-")));
    }
    if let Some(prov) = agent_obj.get("provisioner").and_then(Value::as_object) {
        let provider = prov
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or("autoscaler");
        let mut p_info = Vec::new();
        if let Some(usd) = prov.get("balance_usd").and_then(Value::as_f64) {
            p_info.push(format!("${usd:.2} balance"));
        }
        if let Some(cu) = prov.get("balance_cu").and_then(Value::as_f64) {
            p_info.push(format!("{cu:.2} CU"));
        }
        if let Some(price) = prov.get("price_per_hr_usd").and_then(Value::as_f64) {
            p_info.push(format!("${price:.2}/hr"));
        }
        if let Some(rate) = prov.get("usage_rate_hr").and_then(Value::as_f64) {
            if prov.get("balance_usd").is_some_and(|v| !v.is_null()) {
                p_info.push(format!("burn ${rate:.2}/hr"));
            } else {
                p_info.push(format!("{rate:.2}/hr"));
            }
        }
        if let (Some(act), Some(max)) = (
            prov.get("active_vms").and_then(Value::as_u64),
            prov.get("max_vms").and_then(Value::as_u64),
        ) {
            p_info.push(format!("{act}/{max} VMs"));
        }
        let detail = if p_info.is_empty() {
            String::new()
        } else {
            format!(" ({})", p_info.join(" · "))
        };
        lines.push(format!("Provisioner: {provider}{detail}"));
    }
    if !models.is_empty() {
        let label = if is_tpu {
            "TPU Model(s)"
        } else {
            "GPU Model(s)"
        };
        lines.push(format!("{label}: {}", models.join(", ")));
    }
    let unit_label = if is_tpu { "TPUs" } else { "GPUs" };
    let mut gpu_line = format!("{unit_label}: {free_g} free / {tot_g} total ({alloc_g} leased");
    if ext_g > 0 {
        gpu_line.push_str(&format!(", {ext_g} externally busy"));
    }
    gpu_line.push(')');
    lines.push(gpu_line);
    lines.push(format!("Queue: {q} queued, {r} running"));
    if let Some(secs) = agent_obj
        .get("min_seconds_until_deadline")
        .and_then(Value::as_u64)
    {
        lines.push(format!(
            "Session Deadline: {} remaining (proactive SIGUSR1 drain armed)",
            format_duration_short(Some(secs))
        ));
    }
    if let Some(avail) = get(get(data, "storage"), "fs_avail_bytes").as_u64() {
        let gib = avail as f64 / (1024.0 * 1024.0 * 1024.0);
        lines.push(format!("Workspace Disk: {gib:.1} GiB free"));
    }
}

/// The personal share of a cloud quota.
pub(super) fn self_quota_lines(sq: &serde_json::Map<String, Value>, lines: &mut Vec<String>) {
    let running = sq
        .get("guaranteed_running_gpus")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let idle_running = sq
        .get("idle_running_gpus")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let blocked = sq
        .get("self_quota_blocked")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let personal_blocked = sq
        .get("personal_gpu_quota_blocked")
        .and_then(Value::as_bool);
    let subquota_blocked = sq
        .get("shared_pool_shortfall")
        .or_else(|| sq.get("subquota_guaranteed_blocked"))
        .and_then(Value::as_bool);
    let min_blocked_req = sq.get("min_blocked_request_gpus").and_then(Value::as_u64);
    let cap_opt = sq.get("guaranteed_cap_gpus").and_then(Value::as_u64);
    let self_line = if let Some(cap) = cap_opt {
        let free = sq
            .get("free_gpus")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| cap.saturating_sub(running));
        let mut s = format!("Self Guaranteed: {running} / {cap} running ({free} free");
        match (personal_blocked, subquota_blocked) {
            (Some(true), Some(true)) => {
                if free == 0 {
                    s.push_str(", personal cap reached & sub-quota pool full");
                } else if let Some(req) = min_blocked_req {
                    s.push_str(&format!(
                        ", personal cap < {req}g queued & sub-quota pool full"
                    ));
                } else {
                    s.push_str(", personal cap & sub-quota pool blocked");
                }
            }
            (Some(true), _) => {
                if free == 0 {
                    s.push_str(", personal cap reached");
                } else if let Some(req) = min_blocked_req {
                    s.push_str(&format!(", personal cap < {req}g queued"));
                } else {
                    s.push_str(", personal cap blocked");
                }
            }
            (_, Some(true)) => {
                s.push_str(", sub-quota pool full");
            }
            (None, None) if blocked => {
                if running == 0 || running < cap {
                    s.push_str(", sub-quota full");
                } else {
                    s.push_str(", self-quota blocked");
                }
            }
            _ if blocked => s.push_str(", guaranteed quota blocked"),
            _ => {}
        }
        s.push(')');
        s
    } else {
        let mut s = format!("Self Guaranteed: {running} running");
        if personal_blocked == Some(true) {
            s.push_str(" (personal cap blocked)");
        } else if subquota_blocked == Some(true) || blocked {
            s.push_str(" (sub-quota/guaranteed blocked)");
        }
        s
    };
    lines.push(self_line);
    lines.push(format!("Self Allow-Idle: {idle_running} running"));
    let run_cpus = sq.get("running_cpus").and_then(Value::as_u64);
    let cpu_cap = sq.get("cpu_cap").and_then(Value::as_u64);
    let cpu_blocked = sq
        .get("cpu_quota_blocked")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let run_mem = sq.get("running_memory_gb").and_then(Value::as_u64);
    if run_cpus.is_some() || cpu_cap.is_some() {
        let used = run_cpus.unwrap_or(0);
        let mut cpu_line = if let Some(cap) = cpu_cap {
            let free = sq
                .get("free_cpus")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| cap.saturating_sub(used));
            format!("Self CPU: {used} / {cap} running ({free} free")
        } else {
            format!("Self CPU: {used} running")
        };
        if cpu_blocked {
            cpu_line.push_str(", CPU-cap blocked");
        }
        if cpu_cap.is_some() {
            cpu_line.push(')');
        }
        if let Some(mem) = run_mem.filter(|&m| m > 0) {
            cpu_line.push_str(&format!(" | Self Mem: {mem} GiB"));
        }
        lines.push(cpu_line);
    }
}

/// Where a job of each size could start now, and what blocks the queue.
pub(super) fn placement_lines(
    queue_summary: &serde_json::Map<String, Value>,
    data: &Value,
    dev_unit: &str,
    lines: &mut Vec<String>,
) {
    if let Some(slots) = queue_summary
        .get("slots_by_gpus")
        .and_then(Value::as_object)
    {
        let s8 = slots.get("8").and_then(Value::as_u64).unwrap_or(0);
        let s4 = slots.get("4").and_then(Value::as_u64).unwrap_or(0);
        let s2 = slots.get("2").and_then(Value::as_u64).unwrap_or(0);
        let s1 = slots.get("1").and_then(Value::as_u64).unwrap_or(0);
        let max_node = queue_summary
            .get("max_single_node_free_gpus")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let usable = queue_summary
            .get("usable_gpus_free")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let s8_note = if usable >= 8 && s8 == 0 {
            format!("0 (fragmented, max {max_node}/node)")
        } else {
            s8.to_string()
        };
        lines.push(format!(
                    "Slots Now: 8-{dev_unit}: {s8_note} · 4-{dev_unit}: {s4} · 2-{dev_unit}: {s2} · 1-{dev_unit}: {s1}"
                ));
    }
    if let Some(ascend) = get(data, "ascend").as_object() {
        if let Some(free_ids) = ascend.get("free_npu_ids").and_then(Value::as_array) {
            let ids: Vec<String> = free_ids
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n.to_string()))
                .collect();
            let label = if ids.is_empty() {
                "none".to_owned()
            } else {
                ids.join(", ")
            };
            lines.push(format!("Free NPUs: {label}"));
        }
        if let Some(devices) = ascend.get("devices").and_then(Value::as_array) {
            let detail: Vec<String> = devices
                .iter()
                .map(|d| {
                    let id = text(get(d, "npu_id"), "?");
                    let owner = text(get(d, "owner"), "?");
                    let used_g = d
                        .get("hbm_used_mb")
                        .and_then(Value::as_u64)
                        .map(|m| m as f64 / 1024.0)
                        .unwrap_or(0.0);
                    let total_g = d
                        .get("hbm_total_mb")
                        .and_then(Value::as_u64)
                        .map(|m| m / 1024)
                        .unwrap_or(0);
                    format!("{id}:{owner}({used_g:.1}/{total_g}G)")
                })
                .collect();
            if !detail.is_empty() {
                lines.push(format!("NPU Detail: {}", detail.join(" ")));
            }
        }
    }
    if let Some(free_nodes) = queue_summary.get("free_nodes").and_then(Value::as_array) {
        let mut node_parts: Vec<String> = free_nodes
            .iter()
            .take(8)
            .map(|n| {
                format!(
                    "{}({} {}/{}g)",
                    text(get(n, "node"), "?"),
                    text(get(n, "state"), "?"),
                    text(get(n, "launchable_gpus"), "?"),
                    text(get(n, "total_gpus"), "?")
                )
            })
            .collect();
        if free_nodes.len() > 8 {
            node_parts.push(format!("+{} more", free_nodes.len() - 8));
        }
        let unavail_suffix = queue_summary
            .get("unavailable_node_list")
            .and_then(Value::as_array)
            .filter(|u| !u.is_empty())
            .map(|u| {
                let items: Vec<String> = u
                    .iter()
                    .take(4)
                    .map(|n| {
                        format!(
                            "{}({} {}/{}g)",
                            text(get(n, "node"), "?"),
                            text(get(n, "state"), "?"),
                            text(get(n, "free_gpus"), "?"),
                            text(get(n, "total_gpus"), "?")
                        )
                    })
                    .collect();
                let extra = if u.len() > 4 {
                    format!(", +{} more", u.len() - 4)
                } else {
                    String::new()
                };
                format!(" [unavailable: {}{extra}]", items.join(", "))
            })
            .unwrap_or_default();
        if !node_parts.is_empty() || !unavail_suffix.is_empty() {
            let body = if node_parts.is_empty() {
                "none".into()
            } else {
                node_parts.join(", ")
            };
            lines.push(format!("Free Nodes: {body}{unavail_suffix}"));
        }
    }

    let queued_count = queue_summary
        .get("queued_workloads")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let min_blocked = queue_summary
        .get("min_fragment_blocked_gpus")
        .and_then(Value::as_u64);
    let hint = queue_summary
        .get("dispatch_hint")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !hint.is_empty() {
        lines.push(format!("Queue Insight: {hint}"));
    } else if queued_count == 0 {
        lines.push("Queue Insight: 0 workloads queued in quota".into());
    } else if let Some(b) = min_blocked {
        lines.push(format!(
                    "Queue Insight: {queued_count} queued; >={b}-GPU blocked by fragmentation (try --gpus {} or --min-gpus {})",
                    b / 2,
                    (b / 2).max(1)
                ));
    } else {
        lines.push(format!("Queue Insight: {queued_count} workload(s) queued"));
    }
}

//! Quota capacity from nodes and workloads.
use super::*;

/// Same as [`quota_capacity_summary_with_caps`], with an optional sub-quota total GPU pool size
/// (e.g. `64` from PAI `GetQuota.ActualMinQuota.GPU`) to distinguish personal guaranteed caps
/// (e.g. `8g/user`) from the shared sub-quota guaranteed pool (`64g` across all users).
#[allow(clippy::too_many_arguments)]
pub fn quota_capacity_summary_with_quota(
    dequeued: Option<&Value>,
    enqueued: Option<&Value>,
    nodes: Option<&Value>,
    free_gpus: u64,
    quota_total_gpus: Option<u64>,
    configured_user_id: Option<&str>,
    configured_self_cap: Option<u64>,
    configured_self_cpu_cap: Option<u64>,
    tracked_job_ids: &[String],
) -> Value {
    let dequeued_rows: &[Value] = dequeued
        .and_then(|v| v["Workloads"].as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let enqueued_rows: &[Value] = enqueued
        .and_then(|v| v["Workloads"].as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if dequeued.is_none() && enqueued.is_none() && nodes.is_none() {
        return Value::Null;
    }

    // Infer our PAI UserId from tracked outbox job IDs if not explicitly configured.
    let inferred_user_id: Option<String> = configured_user_id.map(str::to_owned).or_else(|| {
        if tracked_job_ids.is_empty() {
            return None;
        }
        dequeued_rows
            .iter()
            .chain(enqueued_rows.iter())
            .find(|row| {
                row["WorkloadId"]
                    .as_str()
                    .is_some_and(|wid| tracked_job_ids.iter().any(|t| t == wid))
            })
            .and_then(|row| row["UserId"].as_str().map(str::to_owned))
    });

    // Compute running totals first so queued blocker evaluation can compare requested
    // GPUs/CPUs against actual running usage across both quota gates.
    let mut workspace_idle_gpus = 0u64;
    let mut workspace_guaranteed_gpus = 0u64;
    let mut self_guaranteed_running_gpus = 0u64;
    let mut self_idle_running_gpus = 0u64;
    let mut self_running_cpus = 0u64;
    let mut self_running_memory_gb = 0u64;
    let mut self_running_jobs = 0u64;
    for row in dequeued_rows {
        if !workload_is_running(row) {
            continue;
        }
        let g = workload_gpus(row).unwrap_or(0);
        let c = workload_cpus(row).unwrap_or(0);
        let m = workload_memory_gb(row).unwrap_or(0);
        let oversold = row["UseOversoldResource"].as_bool().unwrap_or(false);
        if oversold {
            workspace_idle_gpus += g;
        } else {
            workspace_guaranteed_gpus += g;
        }
        if inferred_user_id
            .as_deref()
            .is_some_and(|uid| row["UserId"].as_str() == Some(uid))
        {
            self_running_jobs += 1;
            self_running_cpus = self_running_cpus.saturating_add(c);
            self_running_memory_gb = self_running_memory_gb.saturating_add(m);
            if oversold {
                self_idle_running_gpus += g;
            } else {
                self_guaranteed_running_gpus += g;
            }
        }
    }

    // Per-node contiguous slots from PAI `ListNodes`.
    let mut slots_8 = 0u64;
    let mut slots_4 = 0u64;
    let mut slots_2 = 0u64;
    let mut slots_1 = 0u64;
    let mut max_node_free = 0u64;
    let mut usable_free = 0u64;
    let mut unavail_nodes = 0u64;
    let mut unavail_free = 0u64;
    let mut total_node_gpus = 0u64;
    let mut free_nodes_list: Vec<Value> = Vec::new();
    let mut unavail_node_list: Vec<Value> = Vec::new();
    let mut has_nodes = false;

    if let Some(node_rows) = nodes.and_then(|v| v["Nodes"].as_array()) {
        has_nodes = !node_rows.is_empty();
        for nd in node_rows {
            let total_g = parse_u64_field(&nd["AllocatableGPU"])
                .or_else(|| parse_u64_field(&nd["GPU"]))
                .unwrap_or(0);
            let req_g = parse_u64_field(&nd["RequestGPU"]).unwrap_or(0);
            let free_g = total_g.saturating_sub(req_g);
            let status = nd["NodeStatus"].as_str().unwrap_or("Unknown");
            let bound = nd["IsBound"].as_bool().unwrap_or(true);
            let raw_name = nd["NodeName"].as_str().unwrap_or("node");
            let short_name = raw_name
                .split_once('-')
                .map(|(_, rest)| rest)
                .unwrap_or(raw_name);
            let schedulable = bound && status.eq_ignore_ascii_case("Ready");
            if bound {
                total_node_gpus = total_node_gpus.saturating_add(total_g);
            }
            if schedulable {
                usable_free += free_g;
                max_node_free = max_node_free.max(free_g);
                slots_8 += free_g / 8;
                slots_4 += free_g / 4;
                slots_2 += free_g / 2;
                slots_1 += free_g;
                if free_g > 0 {
                    free_nodes_list.push(json!({
                        "node": short_name,
                        "state": status,
                        "launchable_gpus": free_g,
                        "total_gpus": total_g,
                    }));
                }
            } else {
                unavail_nodes += 1;
                unavail_free += free_g;
                unavail_node_list.push(json!({
                    "node": short_name,
                    "state": status,
                    "free_gpus": free_g,
                    "total_gpus": total_g,
                }));
            }
        }
    }

    let pool_total_gpus = quota_total_gpus
        .filter(|&t| t > 0)
        .or_else(|| (has_nodes && total_node_gpus > 0).then_some(total_node_gpus));
    let workspace_guaranteed_free_gpus =
        pool_total_gpus.map(|total| total.saturating_sub(workspace_guaranteed_gpus));
    let effective_free = if has_nodes { usable_free } else { free_gpus };

    let mut queued = 0u64;
    let mut min_fragment_gpus: Option<u64> = None;
    let mut min_queued_gpus: Option<u64> = None;
    let mut max_position: u64 = 0;
    let mut self_queued = 0u64;
    let mut self_role_gpu_blocked = false;
    let mut self_subquota_signal = false;
    let mut self_cpu_quota_blocked = false;
    let mut inferred_role_gpu_cap: Option<u64> = None;
    let mut inferred_role_cpu_cap: Option<u64> = None;
    let mut min_self_blocked_gpus: Option<u64> = None;
    let mut seen_queued_ids = std::collections::BTreeSet::new();

    for row in enqueued_rows.iter().chain(dequeued_rows.iter()) {
        if !workload_is_queued(row) {
            continue;
        }
        if let Some(wid) = row["WorkloadId"].as_str() {
            if !seen_queued_ids.insert(wid.to_owned()) {
                continue;
            }
        }
        queued += 1;
        let gpus = workload_gpus(row);
        if let Some(pos) = row["Position"].as_u64() {
            max_position = max_position.max(pos);
        }
        let reason_blob = format!(
            "{} {} {} {} {} {}",
            row["Code"].as_str().unwrap_or(""),
            row["Reason"].as_str().unwrap_or(""),
            row["ReasonCode"].as_str().unwrap_or(""),
            row["ReasonMessage"].as_str().unwrap_or(""),
            row["SubStatus"].as_str().unwrap_or(""),
            row["QueueInfo"].as_str().unwrap_or("")
        )
        .to_ascii_lowercase();
        let is_self = inferred_user_id
            .as_deref()
            .is_some_and(|uid| row["UserId"].as_str() == Some(uid));
        if is_self {
            self_queued += 1;
            let req_g = gpus.filter(|&g| g > 0);
            let req_c = workload_cpus(row).filter(|&c| c > 0);
            let parsed_gpu_cap = extract_role_resource_cap(&reason_blob, "gpu:");
            let parsed_cpu_cap = extract_role_resource_cap(&reason_blob, "cpu:");
            if let Some(cap) = parsed_gpu_cap {
                inferred_role_gpu_cap =
                    Some(inferred_role_gpu_cap.map_or(cap, |cur: u64| cur.min(cap)));
            }
            if let Some(cap) = parsed_cpu_cap {
                inferred_role_cpu_cap =
                    Some(inferred_role_cpu_cap.map_or(cap, |cur: u64| cur.min(cap)));
            }
            let has_role_rule = reason_blob.contains("rolemaximumresource")
                || parsed_gpu_cap.is_some()
                || parsed_cpu_cap.is_some()
                || reason_blob.contains("current limit is cpu:");
            let has_subquota_fail = reason_blob.contains("guaranteedcheckselffail");
            let has_generic_self_fail = reason_blob.contains("checkselfquotafailed");

            if has_role_rule || has_subquota_fail || has_generic_self_fail {
                let cpu_cap_check = configured_self_cpu_cap.or(parsed_cpu_cap);
                let gpu_cap_check = configured_self_cap.or(parsed_gpu_cap);
                let cpu_overflow = cpu_cap_check.is_some_and(|cap| {
                    self_running_cpus >= cap
                        || req_c.is_some_and(|c| self_running_cpus.saturating_add(c) > cap)
                });
                let gpu_overflow = gpu_cap_check.is_some_and(|cap| {
                    self_guaranteed_running_gpus >= cap
                        || req_g
                            .is_some_and(|g| self_guaranteed_running_gpus.saturating_add(g) > cap)
                });
                let cpu_only_msg = (parsed_cpu_cap.is_some()
                    || reason_blob.contains("current limit is cpu:"))
                    && parsed_gpu_cap.is_none()
                    && !has_subquota_fail
                    && !reason_blob.contains("gpu");

                if cpu_only_msg || (parsed_cpu_cap.is_some() && cpu_overflow) {
                    self_cpu_quota_blocked = true;
                }

                let gpu_blocked_row = if cpu_only_msg {
                    false
                } else if has_subquota_fail {
                    self_subquota_signal = true;
                    true
                } else if has_role_rule {
                    if cpu_overflow && !gpu_overflow && parsed_cpu_cap.is_some() {
                        false
                    } else {
                        self_role_gpu_blocked = true;
                        true
                    }
                } else {
                    self_subquota_signal = true;
                    true
                };
                if let (true, Some(g)) = (gpu_blocked_row, req_g) {
                    min_self_blocked_gpus =
                        Some(min_self_blocked_gpus.map_or(g, |cur: u64| cur.min(g)));
                }
            }
        }
        if let Some(g) = gpus.filter(|g| *g > 0) {
            min_queued_gpus = Some(min_queued_gpus.map_or(g, |cur| cur.min(g)));
            let is_self_cap_only = reason_blob.contains("checkselfquotafailed")
                || reason_blob.contains("guaranteedcheckselffail");
            if reason_blob.contains("fragment")
                || (!is_self_cap_only && free_gpus >= g && (queued > 0 || max_position > 0))
            {
                min_fragment_gpus = Some(min_fragment_gpus.map_or(g, |cur| cur.min(g)));
            }
        }
    }

    // Never fabricate `guaranteed_cap_gpus = self_guaranteed_running_gpus` from
    // `GuaranteedCheckSelfFail`: in an oversubscribed shared sub-quota (e.g. 10 users × 8g
    // sharing a 64g pool), `GuaranteedCheckSelfFail` fires whenever the 64g sub-quota pool
    // is exhausted OR when `running + queued_req > personal_cap`.
    let effective_self_cap = configured_self_cap.or(inferred_role_gpu_cap);
    let effective_self_cpu_cap = configured_self_cpu_cap.or(inferred_role_cpu_cap);
    if effective_self_cpu_cap.is_some_and(|cap| self_running_cpus >= cap) {
        self_cpu_quota_blocked = true;
    }

    let self_free = effective_self_cap.map(|cap| cap.saturating_sub(self_guaranteed_running_gpus));
    let self_free_cpus = effective_self_cpu_cap.map(|cap| cap.saturating_sub(self_running_cpus));

    let personal_cap_insufficient_for_queued = effective_self_cap.is_some_and(|cap| {
        (self_role_gpu_blocked || self_subquota_signal)
            && (self_guaranteed_running_gpus >= cap
                || min_self_blocked_gpus
                    .is_some_and(|req| self_guaranteed_running_gpus.saturating_add(req) > cap))
    });
    let personal_gpu_quota_blocked = self_role_gpu_blocked || personal_cap_insufficient_for_queued;

    let pool_short_for_queued = workspace_guaranteed_free_gpus
        .is_some_and(|pf| min_self_blocked_gpus.is_some_and(|req| req > pf))
        || min_self_blocked_gpus.is_some_and(|req| effective_free < req);
    let subquota_guaranteed_blocked =
        self_subquota_signal && (!personal_gpu_quota_blocked || pool_short_for_queued);
    let self_quota_blocked = personal_gpu_quota_blocked || subquota_guaranteed_blocked;

    // Keep the scheduler signal for allocation decisions. Only attribute a shortage
    // to the shared pool when the quota itself (not node capacity) supports it.
    let shared_pool_shortfall = self_subquota_signal
        && quota_total_gpus.is_some_and(|total| total > 0)
        && workspace_guaranteed_free_gpus
            .is_some_and(|free| min_self_blocked_gpus.is_some_and(|req| req > free));

    let self_quota = if inferred_user_id.is_some()
        || effective_self_cap.is_some()
        || effective_self_cpu_cap.is_some()
    {
        json!({
            "user_id": inferred_user_id,
            "guaranteed_cap_gpus": effective_self_cap,
            "guaranteed_running_gpus": self_guaranteed_running_gpus,
            "free_gpus": self_free,
            "idle_running_gpus": self_idle_running_gpus,
            "cpu_cap": effective_self_cpu_cap,
            "running_cpus": self_running_cpus,
            "free_cpus": self_free_cpus,
            "cpu_quota_blocked": self_cpu_quota_blocked,
            "running_memory_gb": self_running_memory_gb,
            "running_jobs": self_running_jobs,
            "queued_workloads": self_queued,
            "self_quota_blocked": self_quota_blocked,
            "personal_gpu_quota_blocked": personal_gpu_quota_blocked,
            "subquota_guaranteed_blocked": subquota_guaranteed_blocked,
            "shared_pool_shortfall": shared_pool_shortfall,
            "min_blocked_request_gpus": min_self_blocked_gpus,
        })
    } else {
        Value::Null
    };

    let pool_desc = match quota_total_gpus.filter(|&total| total > 0) {
        Some(total) => format!("{workspace_guaranteed_gpus}/{total}g guaranteed"),
        None => format!("{workspace_guaranteed_gpus}g guaranteed"),
    };
    let hint = if self_cpu_quota_blocked {
        if let Some(cap) = effective_self_cpu_cap {
            format!(
                "self CPU cap reached ({self_running_cpus}/{cap} CPUs across {self_running_jobs} running jobs); lower --cpus or wait before submitting ({queued} total queued)"
            )
        } else {
            format!(
                "self CPU cap reached ({self_running_cpus} CPUs running); lower --cpus or wait ({queued} total queued)"
            )
        }
    } else if self_quota_blocked {
        let you_desc = match (effective_self_cap, self_free) {
            (Some(cap), Some(free)) => {
                format!("you: {self_guaranteed_running_gpus}/{cap}g running, {free}g free")
            }
            _ => format!("you: {self_guaranteed_running_gpus}g running"),
        };
        let req_note = min_self_blocked_gpus
            .map(|req| format!(" for queued {req}g job"))
            .unwrap_or_default();
        let reason = if personal_gpu_quota_blocked && shared_pool_shortfall {
            format!(
                "personal guaranteed cap & shared sub-quota pool blocked{req_note} ({you_desc}; shared pool: {pool_desc})"
            )
        } else if personal_gpu_quota_blocked {
            format!(
                "personal guaranteed cap reached{req_note} ({you_desc}; shared pool: {pool_desc})"
            )
        } else if shared_pool_shortfall && effective_self_cap.is_some() {
            format!(
                "shared sub-quota guaranteed pool full{req_note} (shared pool: {pool_desc}; {you_desc})"
            )
        } else {
            format!("guaranteed quota blocked{req_note} ({you_desc}; shared pool: {pool_desc})")
        };
        format!(
            "{reason}; free GPUs do not guarantee placement. --allocation allow_idle permits preemptible use but can still queue on quota checks ({queued} total queued)"
        )
    } else if has_nodes
        && effective_free >= 4
        && max_node_free < effective_free
        && slots_8 == 0
        && effective_free >= 8
    {
        format!(
            "{queued} queued; {effective_free} GPUs free across nodes but fragmented (max {max_node_free}/node)"
        )
    } else if queued == 0 {
        format!(
            "0 queued; {effective_free} GPU(s) free in snapshot. Placement depends on quota and node availability"
        )
    } else if let Some(fg) = min_fragment_gpus {
        let safe = (fg / 2).max(1);
        format!(
            "{queued} queued (max pos {max_position}); >={fg}-GPU blocked by fragmentation — <= {safe}-GPU recommended"
        )
    } else if let Some(mg) = min_queued_gpus {
        format!("{queued} workload(s) queued (smallest waiting GPU shape: {mg}-GPU)")
    } else {
        format!("{queued} workload(s) queued in quota")
    };

    let mut out = json!({
        "queued_workloads": queued,
        "min_fragment_blocked_gpus": min_fragment_gpus,
        "min_queued_gpus": min_queued_gpus,
        "max_position": max_position,
        "workspace_idle_gpus": workspace_idle_gpus,
        "workspace_guaranteed_gpus": workspace_guaranteed_gpus,
        "dispatch_hint": hint,
    });
    if let Some(pool_total) = pool_total_gpus {
        out["workspace_guaranteed_total_gpus"] = json!(pool_total);
        out["workspace_guaranteed_free_gpus"] = json!(workspace_guaranteed_free_gpus.unwrap_or(0));
    }
    if !self_quota.is_null() {
        out["self_quota"] = self_quota;
    }
    if has_nodes {
        out["usable_gpus_free"] = json!(usable_free);
        out["max_single_node_free_gpus"] = json!(max_node_free);
        out["unavailable_nodes"] = json!(unavail_nodes);
        out["unavailable_gpus_free"] = json!(unavail_free);
        out["slots_by_gpus"] = json!({
            "8": slots_8,
            "4": slots_4,
            "2": slots_2,
            "1": slots_1,
        });
        out["free_nodes"] = json!(free_nodes_list);
        out["unavailable_node_list"] = json!(unavail_node_list);
    }
    out
}

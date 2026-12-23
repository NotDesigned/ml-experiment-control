//! PAI DLC training compiler. DSW remains a separate debug/build service.
use super::*;
use crate::state::RunState;

/// The longest job this adapter asks DLC to run.
pub const MAX_JOB_SECONDS: u64 = 86400;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Allocation {
    #[default]
    #[serde(alias = "dedicated", alias = "on_demand", alias = "on-demand")]
    Guaranteed,
    #[serde(alias = "spot", alias = "preemptible", alias = "idle")]
    AllowIdle,
    #[serde(alias = "spot_only", alias = "spot-only", alias = "idle-only")]
    IdleOnly,
    /// Prefer `dedicated` (`guaranteed`) when self-quota has headroom, automatically falling
    /// back to `spot`/`preemptible` (`allow_idle`) when self-quota is exhausted (`CheckSelfQuotaFailed`).
    Auto,
}
impl Allocation {
    /// Parse universal (`dedicated`, `on-demand`, `spot`, `preemptible`, `auto`) or
    /// Alibaba PAI (`guaranteed`, `allow_idle`, `idle_only`) allocation tier names.
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "guaranteed" | "dedicated" | "on_demand" | "on-demand" => Some(Self::Guaranteed),
            "allow_idle" | "allow-idle" | "spot" | "preemptible" | "idle" => Some(Self::AllowIdle),
            "idle_only" | "idle-only" | "spot_only" | "spot-only" => Some(Self::IdleOnly),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
    /// What a new Run asks for when nobody chose. This is read only where a Run is
    /// authored, which then freezes it. `Default` stays `Guaranteed`, because a stored
    /// Run or preparation with no `scheduling` ran as, and keeps meaning, exactly that.
    /// A job with no GPU is left guaranteed: idle resources are about GPUs, and it has
    /// nothing to gain from being preempted.
    pub fn for_new_run(gpus: u32) -> Self {
        if gpus == 0 {
            Self::Guaranteed
        } else {
            Self::AllowIdle
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Guaranteed => "guaranteed",
            Self::AllowIdle => "allow_idle",
            Self::IdleOnly => "idle_only",
            Self::Auto => "auto",
        }
    }
    pub fn oversold(self) -> &'static str {
        match self {
            Self::Guaranteed | Self::Auto => "ForbiddenQuotaOverSold",
            Self::AllowIdle => "AcceptQuotaOverSold",
            Self::IdleOnly => "ForceQuotaOverSold",
        }
    }
}
pub fn quota_view(profile: &Profile, quota: &Value) -> Result<Value> {
    profile.validate()?;
    if quota["QuotaId"] != profile.quota_id
        || !quota["Workspaces"].as_array().is_some_and(|rows| {
            rows.iter()
                .any(|r| text(&r["WorkspaceId"]).is_ok_and(|id| id == profile.workspace_id))
        })
    {
        return Err(Error("quota workspace scope"));
    }
    fn count(value: &Value) -> Result<u64> {
        let raw = match value {
            Value::String(v) => v.clone(),
            Value::Number(n) => n.to_string(),
            _ => return Err(Error("quota count")),
        };
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Error("quota count"));
        }
        raw.parse().map_err(|_| Error("quota overflow"))
    }
    fn memory(value: &Value) -> Result<u64> {
        let value = value.as_str().ok_or(Error("quota memory"))?;
        for (unit, power) in [("Ki", 1), ("Mi", 2), ("Gi", 3), ("Ti", 4)] {
            if let Some(number) = value.strip_suffix(unit) {
                return count(&json!(number))?
                    .checked_mul(1024u64.pow(power))
                    .ok_or(Error("quota overflow"));
            }
        }
        Err(Error("quota memory unit"))
    }
    let total = &quota["QuotaDetails"]["ActualMinQuota"];
    let used = &quota["QuotaDetails"]["AllocatedQuota"];
    let mut resources = serde_json::Map::new();
    for (name, a, b) in [
        ("gpus", count(&total["GPU"])?, count(&used["GPU"])?),
        ("cpus", count(&total["CPU"])?, count(&used["CPU"])?),
        (
            "memory_bytes",
            memory(&total["Memory"])?,
            memory(&used["Memory"])?,
        ),
    ] {
        let free = a
            .checked_sub(b)
            .ok_or(Error("quota allocation exceeds total"))?;
        let mut entry = json!({"total":a,"allocated":b,"unallocated":free});
        if name == "gpus" {
            if let Ok(u) = count(&quota["QuotaDetails"]["UsedQuota"]["GPU"]) {
                entry["used_including_idle"] = json!(u);
            }
        }
        resources.insert(name.into(), entry);
    }
    let status = quota["Status"]
        .as_str()
        .filter(|v| v.len() <= 128 && !v.chars().any(char::is_control))
        .ok_or(Error("quota status"))?;
    Ok(
        json!({"source":"pai-quota","scope":"quota","quota_id":profile.quota_id,"resources":resources,"quota_state":status,"pending_queue_entries":null}),
    )
}

/// Extract per-user / role resource cap (e.g. `"gpu:"` or `"cpu:"`) from PAI
/// `CheckSelfQuotaFailed` messages such as:
/// `Current Limit is CPU: 200 limited by Role PAI.AlgoDeveloper.GPU: 8 limited by Role PAI.AlgoDeveloper.`
fn extract_role_resource_cap(reason_lower: &str, token: &str) -> Option<u64> {
    let mut rest = reason_lower;
    while let Some(idx) = rest.find(token) {
        let after = rest[idx + token.len()..].trim_start();
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            let tail = after[digits.len()..].trim_start();
            if (tail.starts_with("limited by") || tail.starts_with("limit")) && n > 0 {
                return Some(n);
            }
        }
        rest = &rest[idx + token.len()..];
    }
    None
}

fn parse_u64_field(value: &Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

fn parse_memory_gb_field(value: &Value) -> Option<u64> {
    if let Some(n) = value.as_u64() {
        return Some(n);
    }
    let s = value.as_str()?.trim();
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if let Some(v) = lower
        .strip_suffix("gi")
        .or_else(|| lower.strip_suffix("gib"))
        .or_else(|| lower.strip_suffix("gb"))
        .or_else(|| lower.strip_suffix('g'))
    {
        return v.trim().parse::<u64>().ok();
    }
    if let Some(v) = lower
        .strip_suffix("mi")
        .or_else(|| lower.strip_suffix("mib"))
        .or_else(|| lower.strip_suffix("mb"))
        .or_else(|| lower.strip_suffix('m'))
    {
        return v.trim().parse::<u64>().ok().map(|m| m.div_ceil(1024));
    }
    if let Some(v) = lower
        .strip_suffix("ti")
        .or_else(|| lower.strip_suffix("tib"))
        .or_else(|| lower.strip_suffix("tb"))
        .or_else(|| lower.strip_suffix('t'))
    {
        return v.trim().parse::<u64>().ok().map(|t| t.saturating_mul(1024));
    }
    lower.parse::<u64>().ok()
}

fn workload_gpus(row: &Value) -> Option<u64> {
    parse_u64_field(&row["Resource"]["GPU"])
        .or_else(|| parse_u64_field(&row["GPU"]))
        .or_else(|| parse_u64_field(&row["ResourceConfig"]["GPU"]))
}

fn workload_cpus(row: &Value) -> Option<u64> {
    parse_u64_field(&row["Resource"]["CPU"])
        .or_else(|| parse_u64_field(&row["CPU"]))
        .or_else(|| parse_u64_field(&row["ResourceConfig"]["CPU"]))
}

fn workload_memory_gb(row: &Value) -> Option<u64> {
    parse_memory_gb_field(&row["Resource"]["Memory"])
        .or_else(|| parse_memory_gb_field(&row["Memory"]))
        .or_else(|| parse_memory_gb_field(&row["ResourceConfig"]["Memory"]))
}

fn workload_is_queued(row: &Value) -> bool {
    let status = row["Status"].as_str().unwrap_or("");
    let wstatus = row["WorkloadStatus"].as_str().unwrap_or("");
    matches!(
        status,
        "Enqueued" | "Queuing" | "Enqueuing" | "Creating" | "Bidding"
    ) || matches!(wstatus, "Queuing" | "Enqueuing" | "Creating" | "Bidding")
}

fn workload_is_running(row: &Value) -> bool {
    let status = row["Status"].as_str().unwrap_or("");
    let wstatus = row["WorkloadStatus"].as_str().unwrap_or("");
    (status == "Dequeued" && !matches!(wstatus, "Succeeded" | "Failed" | "Stopped" | "Terminated"))
        || matches!(wstatus, "Running" | "EnvPreparing")
}

pub fn quota_queue_summary(workloads: &Value, free_gpus: u64) -> Value {
    quota_capacity_summary(None, Some(workloads), None, free_gpus, None, None, &[])
}

/// Build unified PAI queue + per-node contiguous slot + two-layer self-quota summary.
pub fn quota_capacity_summary(
    dequeued: Option<&Value>,
    enqueued: Option<&Value>,
    nodes: Option<&Value>,
    free_gpus: u64,
    configured_user_id: Option<&str>,
    configured_self_cap: Option<u64>,
    tracked_job_ids: &[String],
) -> Value {
    quota_capacity_summary_with_caps(
        dequeued,
        enqueued,
        nodes,
        free_gpus,
        configured_user_id,
        configured_self_cap,
        None,
        tracked_job_ids,
    )
}

/// Same as [`quota_capacity_summary`], with an optional configured per-user CPU role cap.
#[allow(clippy::too_many_arguments)]
pub fn quota_capacity_summary_with_caps(
    dequeued: Option<&Value>,
    enqueued: Option<&Value>,
    nodes: Option<&Value>,
    free_gpus: u64,
    configured_user_id: Option<&str>,
    configured_self_cap: Option<u64>,
    configured_self_cpu_cap: Option<u64>,
    tracked_job_ids: &[String],
) -> Value {
    quota_capacity_summary_with_quota(
        dequeued,
        enqueued,
        nodes,
        free_gpus,
        None,
        configured_user_id,
        configured_self_cap,
        configured_self_cpu_cap,
        tracked_job_ids,
    )
}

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
            "min_blocked_request_gpus": min_self_blocked_gpus,
        })
    } else {
        Value::Null
    };

    let pool_desc = match pool_total_gpus {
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
        if personal_gpu_quota_blocked && subquota_guaranteed_blocked {
            format!(
                "personal guaranteed cap & shared sub-quota pool blocked{req_note} ({you_desc}; shared pool: {pool_desc}); use --allocation allow_idle or --allocation auto ({queued} total queued)"
            )
        } else if personal_gpu_quota_blocked {
            format!(
                "personal guaranteed cap reached{req_note} ({you_desc}; shared pool: {pool_desc}); use --allocation allow_idle or --allocation auto ({queued} total queued)"
            )
        } else if effective_self_cap.is_some() {
            format!(
                "shared sub-quota guaranteed pool full{req_note} (shared pool: {pool_desc}; {you_desc}); use --allocation allow_idle or --allocation auto ({queued} total queued)"
            )
        } else {
            format!(
                "guaranteed quota blocked{req_note} ({you_desc}; shared pool: {pool_desc}); use --allocation allow_idle or --allocation auto ({queued} total queued)"
            )
        }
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
        if effective_free >= 8 && (!has_nodes || slots_8 > 0) {
            "0 queued; up to 8-GPU likely dispatchable immediately".to_owned()
        } else if effective_free > 0 {
            format!("0 queued; {effective_free} guaranteed GPU(s) free (plus allow_idle pool)")
        } else {
            "0 queued in quota; guaranteed pool full (allow_idle may still schedule)".to_owned()
        }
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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vpc {
    #[serde(rename = "VpcId")]
    pub vpc_id: String,
    #[serde(rename = "VSwitchId")]
    pub switch_id: String,
    #[serde(rename = "SecurityGroupId")]
    pub security_group_id: String,
}
impl Vpc {
    pub fn validate(&self) -> Result<()> {
        for (s, p) in [
            (&self.vpc_id, "vpc-"),
            (&self.switch_id, "vsw-"),
            (&self.security_group_id, "sg-"),
        ] {
            if !s.strip_prefix(p).is_some_and(|v| {
                !v.is_empty()
                    && v.bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            }) {
                return Err(Error("VPC"));
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Storage {
    pub cpfs_uri: String,
    pub workspace_user: String,
    pub role_arn: String,
}
impl Storage {
    pub fn validate(&self, region: &str, vpc: Option<&Vpc>) -> Result<()> {
        component(&self.workspace_user)?;
        if self.workspace_user.len() > 64
            || !self.cpfs_uri.starts_with("bmcpfs://cpfs-")
            || !self
                .cpfs_uri
                .ends_with(&format!(".{region}.cpfs.aliyuncs.com/"))
            || !self.cpfs_uri[9..self.cpfs_uri.len() - 1]
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b".-".contains(&c))
            || self.cpfs_uri.contains("-vpc-") && vpc.is_none()
        {
            return Err(Error("approved CPFS"));
        }
        let account = self
            .role_arn
            .strip_prefix("acs:ram::")
            .and_then(|s| s.strip_suffix(&format!(":role/pai-data-{}", self.workspace_user)))
            .ok_or(Error("personal data role"))?;
        if account.is_empty() || account.len() > 32 || !account.bytes().all(|c| c.is_ascii_digit())
        {
            return Err(Error("role account"));
        }
        Ok(())
    }
    pub fn mounts(&self) -> Vec<Value> {
        [
        (format!("users/{}/",self.workspace_user),"/mnt/workspace","RW"),
        ("public/models/".into(),"/mnt/models","RO"),("public/datasets/".into(),"/mnt/datasets","RO"),
    ].into_iter().map(|(path,mount,access)|json!({"Uri":format!("{}{path}",self.cpfs_uri),"MountPath":mount,"MountAccess":access})).collect()
    }
    pub fn credential_config(&self) -> Result<Value> {
        let account = self
            .role_arn
            .strip_prefix("acs:ram::")
            .and_then(|s| s.split(':').next())
            .ok_or(Error("role account"))?;
        Ok(
            json!({"EnableCredentialInject":true,"AliyunEnvRoleKey":"0","CredentialConfigItems":[{"Key":"0","Type":"Role","Roles":[{"RoleArn":self.role_arn,"RoleType":"service","AssumeRoleFor":account}]}]}),
        )
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub region: String,
    pub workspace_id: String,
    pub quota_id: String,
    pub max_gpus: u32,
    pub max_cpus: u32,
    pub max_memory_gb: u32,
    #[serde(default)]
    pub gpu_type: Option<String>,
    #[serde(default)]
    pub storage: Option<Storage>,
    #[serde(default)]
    pub vpc: Option<Vpc>,
}
impl Profile {
    pub fn validate(&self) -> Result<()> {
        region_id(&self.region)?;
        component(&self.workspace_id)?;
        component(&self.quota_id)?;
        if self.max_gpus > 4096
            || self.max_cpus == 0
            || self.max_cpus > 65536
            || self.max_memory_gb == 0
            || self.max_memory_gb > 1048576
        {
            return Err(Error("capacity"));
        }
        if let Some(gpu) = &self.gpu_type {
            component(gpu)?;
        }
        if let Some(vpc) = &self.vpc {
            vpc.validate()?;
        }
        if let Some(storage) = &self.storage {
            storage.validate(&self.region, self.vpc.as_ref())?;
        }
        Ok(())
    }
    pub fn scope(&self) -> Result<String> {
        self.validate()?;
        digest(&serde_json::to_value(self).map_err(|_| Error("profile"))?)
    }
    fn request(
        &self,
        product: Product,
        method: Method,
        action: &str,
        path: String,
        query: BTreeMap<String, String>,
        body: Option<Value>,
    ) -> Result<Request> {
        self.validate()?;
        request(
            Endpoint::Pai {
                product,
                region: self.region.clone(),
            },
            method,
            action,
            path,
            query,
            body,
            method == Method::Get,
        )
    }
    /// Compiles the CreateJob request. Sending it is `Adapter::create`, behind the outbox.
    pub fn create_request(&self, job: &Job, allocation: Allocation) -> Result<Request> {
        self.validate()?;
        job.validate()?;
        if job.max_time_seconds > MAX_JOB_SECONDS
            || job.gpus > self.max_gpus
            || job.cpus > self.max_cpus
            || job.memory_gb > self.max_memory_gb
        {
            return Err(Error("resource limit"));
        }
        if job.read_only_storage && self.storage.is_none() {
            return Err(Error("read-only storage requires CPFS"));
        }
        let mut mounts = self
            .storage
            .as_ref()
            .map(Storage::mounts)
            .unwrap_or_default();
        if job.read_only_storage {
            for mount in &mut mounts {
                mount["MountAccess"] = json!("RO");
            }
        }
        let mut document = json!({"WorkspaceId":self.workspace_id,"ResourceId":self.quota_id,"DisplayName":job.name()?,"JobType":"PyTorchJob","Accessibility":"PRIVATE",
            "UserCommand":shell_join(&job.command)?,"JobMaxRunningTimeMinutes":job.max_time_seconds.div_ceil(60),"Priority":job.priority,
            "DataSources":mounts,"UserVpc":self.vpc.as_ref().map(|v|serde_json::to_value(v).expect("VPC serialization")).unwrap_or(json!({})),
            "Settings":{"Tags":job.tags(&self.scope()?)?,"JobReservedMinutes":0,"EnableErrorMonitoringInAIMaster":false,"EnableRDMA":false,
                "EnableTideResource":!matches!(allocation, Allocation::Guaranteed | Allocation::Auto),"OversoldType":allocation.oversold()},
            "JobSpecs":[{"Type":"Worker","PodCount":1,"UseSpotInstance":false,"RestartPolicy":"Never","Image":job.image,
                "OversoldType":allocation.oversold(),"ResourceConfig":{"CPU":job.cpus.to_string(),"Memory":format!("{}Gi",job.memory_gb),"GPU":job.gpus.to_string()}}]});
        if let Some(gpu) = &self.gpu_type {
            document["JobSpecs"][0]["ResourceConfig"]["GPUType"] = json!(gpu);
        }
        if let Some(storage) = &self.storage {
            document["CredentialConfig"] = storage.credential_config()?;
        }
        self.request(
            Product::PaiDlc,
            Method::Post,
            "CreateJob",
            "/api/v1/jobs".into(),
            BTreeMap::new(),
            Some(document),
        )
    }
    pub fn get(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiDlc,
            Method::Get,
            "GetJob",
            format!("/api/v1/jobs/{job_id}"),
            BTreeMap::new(),
            None,
        )
    }
    pub fn list(&self, job: &Job, page: u32) -> Result<Request> {
        job.validate()?;
        if !(1..=100).contains(&page) {
            return Err(Error("page"));
        }
        self.request(
            Product::PaiDlc,
            Method::Get,
            "ListJobs",
            "/api/v1/jobs".into(),
            BTreeMap::from([
                ("WorkspaceId".into(), self.workspace_id.clone()),
                ("ResourceId".into(), self.quota_id.clone()),
                ("ShowOwn".into(), "true".into()),
                ("PageNumber".into(), page.to_string()),
                ("PageSize".into(), "100".into()),
                ("StartTime".into(), "2020-01-01T00:00:00Z".into()),
                ("DisplayName".into(), job.name()?),
                // The default mode is a fuzzy match. `term` asks for the exact name;
                // `validate_job` still compares every row, so a wider answer fails.
                ("DisplayNameSearchMode".into(), "term".into()),
                (
                    "Tags".into(),
                    serde_json::to_string(&job.tags(&self.scope()?)?).map_err(|_| Error("tags"))?,
                ),
            ]),
            None,
        )
    }
    pub fn stop(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiDlc,
            Method::Post,
            "StopJob",
            format!("/api/v1/jobs/{job_id}/stop"),
            BTreeMap::new(),
            None,
        )
    }
    pub fn quota(&self) -> Result<Request> {
        self.request(
            Product::PaiStudio,
            Method::Get,
            "GetQuota",
            format!("/api/v1/quotas/{}", self.quota_id),
            BTreeMap::from([("Verbose".into(), "true".into())]),
            None,
        )
    }
    pub fn quota_workloads(&self) -> Result<Request> {
        self.request(
            Product::PaiStudio,
            Method::Get,
            "ListQuotaWorkloads",
            format!("/api/v1/quotas/{}/workloads", self.quota_id),
            BTreeMap::from([
                ("WorkspaceIds".into(), self.workspace_id.clone()),
                ("WorkloadType".into(), "dlc".into()),
                ("PageNumber".into(), "1".into()),
                ("PageSize".into(), "100".into()),
            ]),
            None,
        )
    }
    pub fn quota_workloads_by_status(&self, status: &str) -> Result<Request> {
        self.request(
            Product::PaiStudio,
            Method::Get,
            "ListQuotaWorkloads",
            format!("/api/v1/quotas/{}/workloads", self.quota_id),
            BTreeMap::from([
                ("WorkspaceIds".into(), self.workspace_id.clone()),
                ("WorkloadType".into(), "dlc".into()),
                ("Status".into(), status.into()),
                ("PageNumber".into(), "1".into()),
                ("PageSize".into(), "100".into()),
            ]),
            None,
        )
    }
    pub fn quota_nodes(&self) -> Result<Request> {
        self.request(
            Product::PaiStudio,
            Method::Get,
            "ListNodes",
            "/api/v1/nodes".into(),
            BTreeMap::from([
                ("QuotaId".into(), self.quota_id.clone()),
                ("Verbose".into(), "true".into()),
                ("PageNumber".into(), "1".into()),
                ("PageSize".into(), "100".into()),
            ]),
            None,
        )
    }
    pub fn queue(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiStudio,
            Method::Get,
            "ListQuotaWorkloads",
            format!("/api/v1/quotas/{}/workloads", self.quota_id),
            BTreeMap::from([
                ("WorkspaceIds".into(), self.workspace_id.clone()),
                ("WorkloadType".into(), "dlc".into()),
                ("WorkloadIds".into(), job_id.into()),
                ("PageNumber".into(), "1".into()),
                ("PageSize".into(), "2".into()),
            ]),
            None,
        )
    }
    pub fn pod_logs(&self, job_id: &str, pod: &str, tail: u32) -> Result<Request> {
        component(job_id)?;
        component(pod)?;
        if !(1..=10000).contains(&tail) {
            return Err(Error("log tail"));
        }
        self.request(
            Product::PaiDlc,
            Method::Get,
            "GetPodLogs",
            format!("/api/v1/jobs/{job_id}/pods/{pod}/logs"),
            BTreeMap::from([("MaxLines".into(), tail.to_string())]),
            None,
        )
    }
    pub fn job_events(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiDlc,
            Method::Get,
            "GetJobEvents",
            format!("/api/v1/jobs/{job_id}/events"),
            BTreeMap::new(),
            None,
        )
    }
    pub fn validate_job(
        &self,
        row: &Value,
        job: &Job,
        expected_id: Option<&str>,
    ) -> Result<JobObservation> {
        self.validate()?;
        job.validate()?;
        let id = row["JobId"].as_str().ok_or(Error("job ID"))?;
        component(id)?;
        if expected_id.is_some_and(|expected| expected != id)
            || text(&row["WorkspaceId"])? != self.workspace_id
            || row["ResourceId"] != self.quota_id
            || row["DisplayName"] != job.name()?
            || row["Settings"]["Tags"] != job.tags(&self.scope()?)?
        {
            return Err(Error("job ownership"));
        }
        let raw = row["Status"].as_str().ok_or(Error("job state"))?;
        if raw.len() > 128 || raw.chars().any(char::is_control) {
            return Err(Error("job state"));
        }
        Ok(JobObservation {
            job_id: id.into(),
            provider_state: raw.into(),
            state: if is_preempted(row) {
                RunState::Preempted
            } else {
                normalize(raw)
            },
            queue: None,
        })
    }
    pub fn validate_queue(&self, row: &Value, job_id: &str) -> Result<Option<QueueDiagnostic>> {
        self.validate()?;
        component(job_id)?;
        let rows = row["Workloads"].as_array().ok_or(Error("queue rows"))?;
        if row["TotalCount"].as_u64() != Some(rows.len() as u64) || rows.len() > 1 {
            return Err(Error("ambiguous queue"));
        }
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        if row["WorkloadId"] != job_id
            || text(&row["WorkspaceId"])? != self.workspace_id
            || row["QuotaId"] != self.quota_id
            || row["WorkloadType"] != "dlc"
        {
            return Err(Error("queue scope"));
        }
        QueueDiagnostic::pai(row).map(Some)
    }
}
pub(super) fn text(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) if n.is_u64() => Ok(n.to_string()),
        _ => Err(Error("resource identity")),
    }
}
pub fn normalize(value: &str) -> RunState {
    match value {
        "Creating" | "Queuing" | "Bidding" | "Pending" => RunState::Queued,
        "Dequeued" | "WaitingConfig" | "EnvPreparing" | "SanityChecking" => RunState::Starting,
        "Running" | "Restarting" | "Stopping" | "Terminating" | "Cancelling" => RunState::Running,
        "SucceededReserving" | "Succeeded" => RunState::Succeeded,
        "Preempted" | "Evicted" => RunState::Preempted,
        "FailedReserving" | "Failed" | "Timeout" | "TimedOut" => RunState::Failed,
        "Stopped" | "StoppedReserving" | "Terminated" | "Canceled" | "Cancelled"
        | "UserStopped" | "Killed" | "Deleted" => RunState::Cancelled,
        _ => RunState::Unknown,
    }
}

pub fn is_preempted(row: &Value) -> bool {
    let status = row["Status"].as_str().unwrap_or("");
    if matches!(status, "Preempted" | "Evicted") {
        return true;
    }
    if !matches!(status, "Failed" | "FailedReserving") {
        return false;
    }
    let has_signal = |field: &Value| {
        let Some(text) = field.as_str() else {
            return false;
        };
        let lower = text.to_ascii_lowercase();
        ["preempt", "evict", "oversold", "reclaim", "spotinstance"]
            .iter()
            .any(|kw| lower.contains(kw))
    };
    has_signal(&row["SubStatus"])
        || has_signal(&row["ReasonCode"])
        || has_signal(&row["ReasonMessage"])
}

const DIAGNOSTIC_LINE_CHARS: usize = 4096;
const DIAGNOSTIC_TAIL_BYTES: usize = 256 * 1024;
pub(super) fn clipped(value: &str) -> String {
    value.chars().take(DIAGNOSTIC_LINE_CHARS).collect()
}
pub(super) fn provider_text(value: &Value) -> Value {
    value
        .as_str()
        .map_or(Value::Null, |text| json!(clipped(text)))
}
/// The provider's own account of a job, selected field by field so that
/// environment, credentials and command never leave the provider response.
pub fn diagnostic_job(row: &Value) -> Value {
    json!({"used_idle":row["UseOversoldResource"].as_bool(),
        "provider_state":provider_text(&row["Status"]),"sub_status":provider_text(&row["SubStatus"]),
        "reason_code":provider_text(&row["ReasonCode"]),"reason_message":provider_text(&row["ReasonMessage"]),
        "created_at":provider_text(&row["GmtCreateTime"]),"running_at":provider_text(&row["GmtRunningTime"]),
        "failed_at":provider_text(&row["GmtFailedTime"]),"finished_at":provider_text(&row["GmtFinishTime"])})
}
pub fn diagnostic_pod(pod: &Value) -> Value {
    json!({"pod_id":provider_text(&pod["PodId"]),"type":provider_text(&pod["Type"]),
        "status":provider_text(&pod["Status"]),"sub_status":provider_text(&pod["SubStatus"]),
        "started_at":provider_text(&pod["GmtStartTime"]),"finished_at":provider_text(&pod["GmtFinishTime"])})
}
/// The last lines of a provider list, bounded by count, line length and bytes.
pub fn diagnostic_tail(value: &Value, lines: usize) -> Vec<String> {
    log_tail(value, lines, clipped)
}

/// Exec stdout may contain JSON records. Retain only whole rows within the tail budget.
pub fn exec_log_tail(value: &Value, lines: usize) -> Vec<String> {
    log_tail(value, lines, str::to_owned)
}

fn log_tail(value: &Value, lines: usize, render: fn(&str) -> String) -> Vec<String> {
    let rows: Vec<&str> = match value {
        Value::Array(rows) => rows.iter().filter_map(Value::as_str).collect(),
        Value::String(text) => text.lines().collect(),
        _ => Vec::new(),
    };
    let mut bytes = 0;
    let mut kept: Vec<String> = rows
        .into_iter()
        .rev()
        .take(lines)
        .map(render)
        .take_while(|line| {
            bytes += line.len() + 1;
            bytes <= DIAGNOSTIC_TAIL_BYTES
        })
        .collect();
    kept.reverse();
    kept
}

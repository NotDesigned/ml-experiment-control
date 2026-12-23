//! PAI DLC training compiler. DSW remains a separate debug/build service.
use super::*;
use crate::state::RunState;

mod diagnostics;
mod profile;
mod quota;
pub(super) use diagnostics::text;
pub use diagnostics::{
    diagnostic_job, diagnostic_pod, diagnostic_tail, exec_log_tail, is_preempted, normalize,
};
pub use profile::{Profile, Storage, Vpc};
pub use quota::quota_capacity_summary_with_quota;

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

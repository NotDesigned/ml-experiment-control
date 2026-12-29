//! Job validation and bounded provider diagnostics.
use super::*;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

/// The provider state of a job that PAI stopped at its time limit. PAI itself says only
/// `Stopped`, as it does for a job that a person stopped.
pub const TIME_LIMIT: &str = "TimedOut";

impl Profile {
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
            provider_state: if reached_time_limit(row, job.max_time_seconds) {
                TIME_LIMIT.into()
            } else {
                raw.into()
            },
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

pub(in super::super) fn text(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) if n.is_u64() => Ok(n.to_string()),
        _ => Err(Error("resource identity")),
    }
}

pub fn normalize(value: &str) -> RunState {
    match value {
        "Creating" | "Enqueued" | "Enqueuing" | "Queuing" | "Bidding" | "Pending" => {
            RunState::Queued
        }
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

/// Whether the job ran for as long as it was allowed to. PAI counts minutes, so the last
/// minute of the limit counts as reached, or the last tenth of a short one.
fn reached_time_limit(row: &Value, limit_seconds: u64) -> bool {
    if !matches!(row["Status"].as_str(), Some("Stopped" | "StoppedReserving")) {
        return false;
    }
    let at = |field: &str| OffsetDateTime::parse(row[field].as_str()?, &Rfc3339).ok();
    let (Some(running), Some(finished)) = (at("GmtRunningTime"), at("GmtFinishTime")) else {
        return false;
    };
    let limit = i64::try_from(limit_seconds).unwrap_or(i64::MAX);
    (finished - running).whole_seconds() >= limit - (limit / 10).min(60)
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

pub(super) const DIAGNOSTIC_LINE_CHARS: usize = 4096;

pub(super) const DIAGNOSTIC_TAIL_BYTES: usize = 256 * 1024;

pub(in super::super) fn clipped(value: &str) -> String {
    value.chars().take(DIAGNOSTIC_LINE_CHARS).collect()
}

pub(in super::super) fn provider_text(value: &Value) -> Value {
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

pub(super) fn log_tail(value: &Value, lines: usize, render: fn(&str) -> String) -> Vec<String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pai_enqueue_statuses_remain_queued() {
        for status in ["Enqueued", "Enqueuing"] {
            assert_eq!(normalize(status), RunState::Queued, "{status}");
        }
    }
}

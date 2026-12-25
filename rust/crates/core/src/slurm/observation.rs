use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::identity::submission_marker;
use crate::state::{FailureClass, RunState};

use super::{Error, component, printable};

mod queries;
pub use queries::{
    observe_owned_status, parse_owned_control_status, parse_owned_terminal_accounting,
    parse_partition_queue_position,
};

const MAX_OUTPUT: usize = 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct JobId(String);
impl JobId {
    /// An existing single array element is readable. Step IDs and compressed
    /// arrays are not exact job identities and cannot authorize cancellation.
    pub fn parse(value: &str) -> Result<Self, Error> {
        let parts: Vec<_> = value.split('_').collect();
        if value.len() > 64
            || parts.len() > 2
            || parts
                .iter()
                .any(|part| part.is_empty() || !part.bytes().all(|c| c.is_ascii_digit()))
        {
            return Err(Error::Identity("job_id"));
        }
        Ok(Self(value.to_owned()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
impl<'de> Deserialize<'de> for JobId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

pub fn normalize_state(raw: &str, exit_code: Option<&str>) -> RunState {
    let raw = raw
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches('+')
        .to_ascii_uppercase();
    match raw.as_str() {
        "PENDING" | "CONFIGURING" | "REQUEUED" | "REQUEUE_FED" => RunState::Queued,
        "RUNNING" | "COMPLETING" => RunState::Running,
        "COMPLETED" => {
            if matches!(exit_code, None | Some("") | Some("0:0")) {
                RunState::Succeeded
            } else {
                RunState::Failed
            }
        }
        "PREEMPTED" => RunState::Preempted,
        "FAILED" | "NODE_FAIL" | "BOOT_FAIL" | "OUT_OF_MEMORY" | "TIMEOUT" | "DEADLINE" => {
            RunState::Failed
        }
        "CANCELLED" => RunState::Cancelled,
        _ => RunState::Unknown,
    }
}
/// One row of `squeue -o %i`: a job, an array (`124_[1-9%2]`, whose list Slurm cuts with
/// `...` when it is long) or one component of a heterogeneous job (`123+0`).
pub(super) fn queue_entry(id: &str) -> bool {
    id.len() <= 256
        && id.as_bytes().first().is_some_and(u8::is_ascii_digit)
        && id
            .bytes()
            .all(|c| c.is_ascii_digit() || b"_[],-%:+.".contains(&c))
}
pub fn failure_class(raw: &str) -> Option<FailureClass> {
    match raw {
        "PREEMPTED" => Some(FailureClass::Preemption),
        "NODE_FAIL" | "BOOT_FAIL" => Some(FailureClass::Scheduler),
        "OUT_OF_MEMORY" | "TIMEOUT" => Some(FailureClass::Resource),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobScope {
    pub ssh_alias: String,
    pub job_id: JobId,
    pub scheduler_name: String,
    pub partition: String,
}
impl JobScope {
    pub fn validate(&self) -> Result<(), Error> {
        if !component(&self.ssh_alias)
            || !component(&self.partition)
            || !printable(&self.scheduler_name, 128)
        {
            return Err(Error::Identity("job scope"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StatusSource {
    Sacct,
    Squeue,
    Scontrol,
    Docker,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Availability {
    Observed,
    NotObserved,
    Unavailable,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueueDetail {
    pub source: String,
    pub availability: Availability,
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_total: Option<u64>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobStatus {
    pub ssh_alias: String,
    pub job_id: JobId,
    pub scheduler_name: String,
    pub partition: String,
    pub state: RunState,
    pub raw_state: String,
    pub elapsed: Option<String>,
    pub exit_code: Option<String>,
    pub reason: Option<String>,
    pub failure_class: Option<FailureClass>,
    pub observation_source: Option<StatusSource>,
    pub observed_at: Option<String>,
    pub queue: Option<QueueDetail>,
}
impl JobStatus {
    /// Slurm still holds the job in its queue. A requeued job also counts as queued, so
    /// this alone does not say that nothing has run.
    pub fn is_pending(&self) -> bool {
        self.state == RunState::Queued && self.raw_state == "PENDING"
    }
    /// Validate an IPC observation independently of serde's field types.
    pub fn validate(&self) -> Result<(), Error> {
        let source = self
            .observation_source
            .ok_or(Error::Evidence("status source"))?;
        let scope = JobScope {
            ssh_alias: self.ssh_alias.clone(),
            job_id: self.job_id.clone(),
            scheduler_name: self.scheduler_name.clone(),
            partition: self.partition.clone(),
        };
        let mut row = vec![
            self.job_id.as_str(),
            &self.scheduler_name,
            &self.partition,
            &self.raw_state,
            self.elapsed.as_deref().unwrap_or(""),
            self.exit_code.as_deref().unwrap_or(""),
        ];
        if source != StatusSource::Sacct {
            if source == StatusSource::Squeue && self.exit_code.is_some() {
                return Err(Error::Evidence("unobserved queue exit code"));
            }
            row.push(self.reason.as_deref().unwrap_or(""));
        }
        let mut parsed =
            parse_job_status(&row.join("|"), &scope, source, self.observed_at.as_deref())?
                .ok_or(Error::Evidence("missing status"))?;
        if let Some(queue) = &self.queue {
            let valid_pos = match (queue.position, queue.pending_total) {
                (None, None) => true,
                (Some(p), None) => (1..=1_000_000).contains(&p),
                (Some(p), Some(t)) => (1..=1_000_000).contains(&p) && t >= p && t <= 1_000_000,
                (None, Some(t)) => t <= 1_000_000,
            };
            if self.state != RunState::Queued
                || !matches!(source, StatusSource::Sacct | StatusSource::Squeue)
                || queue.source != "slurm-squeue"
                || queue.reason != self.reason
                || self.reason.as_deref().is_some_and(|v| !printable(v, 1024))
                || (queue.availability != Availability::Observed
                    && (self.reason.is_some()
                        || queue.position.is_some()
                        || queue.pending_total.is_some()))
                || !valid_pos
            {
                return Err(Error::Evidence("queue detail"));
            }
            parsed.reason = self.reason.clone();
            parsed.queue = self.queue.clone();
        }
        if &parsed != self {
            return Err(Error::Evidence("status projection"));
        }
        Ok(())
    }
    fn unknown(scope: &JobScope) -> Self {
        Self {
            ssh_alias: scope.ssh_alias.clone(),
            job_id: scope.job_id.clone(),
            scheduler_name: scope.scheduler_name.clone(),
            partition: scope.partition.clone(),
            state: RunState::Unknown,
            raw_state: "UNKNOWN".into(),
            elapsed: None,
            exit_code: None,
            reason: None,
            failure_class: None,
            observation_source: None,
            observed_at: None,
            queue: None,
        }
    }
    fn matches_scope(&self, scope: &JobScope) -> bool {
        self.ssh_alias == scope.ssh_alias
            && self.job_id == scope.job_id
            && self.scheduler_name == scope.scheduler_name
            && self.partition == scope.partition
    }
}

pub(crate) fn fields(line: &str, count: usize) -> Result<Vec<&str>, Error> {
    let mut values: Vec<_> = line.split('|').collect();
    if values.len() == count + 1 && values.last() == Some(&"") {
        values.pop();
    }
    if values.len() != count {
        return Err(Error::Evidence("field count"));
    }
    Ok(values)
}
fn exit_code(value: &str) -> bool {
    let Some((code, signal)) = value.split_once(':') else {
        return false;
    };
    [code, signal].iter().all(|v| {
        !v.is_empty()
            && v.len() <= 5
            && v.bytes().all(|c| c.is_ascii_digit())
            && v.parse::<u16>().is_ok()
    })
}

/// Parse exactly one parent-job row. Foreign, duplicate, truncated or step rows
/// are errors, never candidates selected by position. No timestamp is invented.
pub fn parse_job_status(
    output: &str,
    scope: &JobScope,
    source: StatusSource,
    observed_at: Option<&str>,
) -> Result<Option<JobStatus>, Error> {
    scope.validate()?;
    if output.len() > MAX_OUTPUT {
        return Err(Error::Evidence("status size"));
    }
    if observed_at.is_some_and(|v| !printable(v, 64)) {
        return Err(Error::Evidence("observation timestamp"));
    }
    let rows: Vec<_> = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if rows.is_empty() {
        return Ok(None);
    }
    if rows.len() != 1 {
        return Err(Error::Evidence("duplicate status row"));
    }
    let row = fields(rows[0], if source == StatusSource::Sacct { 6 } else { 7 })?;
    if row[0] != scope.job_id.as_str()
        || row[1] != scope.scheduler_name
        || row[2] != scope.partition
    {
        return Err(Error::Evidence("foreign job scope"));
    }
    let raw = row[3]
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches('+');
    if !printable(raw, 64) || !raw.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return Err(Error::Evidence("scheduler state"));
    }
    if !row[4].is_empty() && !printable(row[4], 64) {
        return Err(Error::Evidence("elapsed"));
    }
    if !row[5].is_empty() && !exit_code(row[5]) {
        return Err(Error::Evidence("exit code"));
    }
    // %R changes from reason to node list after allocation. Only pending or
    // configuring states supply a scheduler blocker. '0:0' in the squeue format
    // is a formatting placeholder, NOT observed process exit evidence.
    let reason = if source != StatusSource::Sacct
        && matches!(raw, "PENDING" | "CONFIGURING")
        && !row[6].trim().is_empty()
    {
        if !printable(row[6].trim(), 1024) {
            return Err(Error::Evidence("pending reason"));
        }
        Some(row[6].trim().to_owned())
    } else {
        None
    };
    let observed_exit =
        (source != StatusSource::Squeue && !row[5].is_empty()).then(|| row[5].to_owned());
    Ok(Some(JobStatus {
        ssh_alias: scope.ssh_alias.clone(),
        job_id: scope.job_id.clone(),
        scheduler_name: scope.scheduler_name.clone(),
        partition: scope.partition.clone(),
        state: normalize_state(raw, observed_exit.as_deref()),
        raw_state: raw.into(),
        elapsed: (!row[4].is_empty()).then(|| row[4].to_owned()),
        exit_code: observed_exit,
        reason,
        failure_class: failure_class(raw),
        observation_source: Some(source),
        observed_at: observed_at.map(str::to_owned),
        queue: None,
    }))
}

/// Parse status and ownership in the same scheduler row. Looking up a Comment
/// separately and then reading status would permit a job-ID reuse race.
pub fn parse_owned_job_status(
    output: &str,
    scope: &JobScope,
    token: &str,
    source: StatusSource,
    observed_at: Option<&str>,
) -> Result<Option<JobStatus>, Error> {
    let marker = submission_marker(token).map_err(|_| Error::Ownership)?;
    if output.len() > MAX_OUTPUT {
        return Err(Error::Evidence("status size"));
    }
    let rows: Vec<_> = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if rows.is_empty() {
        return parse_job_status("", scope, source, observed_at);
    }
    if rows.len() != 1 {
        return Err(Error::Ambiguous);
    }
    let row = fields(rows[0], if source == StatusSource::Sacct { 7 } else { 8 })?;
    if row[2] != marker {
        return Err(Error::Ownership);
    }
    let projected = row[..2]
        .iter()
        .chain(row[3..].iter())
        .copied()
        .collect::<Vec<_>>()
        .join("|");
    parse_job_status(&projected, scope, source, observed_at)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query<'a> {
    NotRequested,
    Failed,
    Success(&'a str),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Diagnostic {
    NoEvidence,
    OwnershipNotRecorded,
    QueryUnavailable,
    MalformedOrForeignEvidence,
    QueueNotObserved,
    QueueUnavailable,
    RegressiveState,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusObservation {
    pub status: JobStatus,
    pub checked_at: Option<String>,
    pub diagnostic: Option<Diagnostic>,
    pub retained_previous: bool,
}

#[cfg(test)]
mod queue_pos_tests;

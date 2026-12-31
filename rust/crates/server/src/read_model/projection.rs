use super::{Error, Result, bounded, metrics::attempt_metric_payload};
use crate::experiments::{AttemptSnapshot, EvidenceDocument, EvidenceProblem, LogTail, Snapshot};
use ml_exp_core::{
    failures::{self, AssessmentContext},
    metrics::json_text,
    observation,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

mod detail;
mod project;
mod streams;
pub use detail::{attempt_show, run_detail};
use detail::{layers, loaded};
pub use project::project_summary;
pub use streams::{attempt_collection, attempt_logs, attempt_metrics, run_summary};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricQuery {
    #[serde(default = "default_points")]
    pub max_points: usize,
    #[serde(default)]
    pub names: Option<Vec<String>>,
}
const fn default_points() -> usize {
    2000
}
impl Default for MetricQuery {
    fn default() -> Self {
        Self {
            max_points: default_points(),
            names: None,
        }
    }
}
impl MetricQuery {
    pub fn validate(&self) -> Result<()> {
        if self.max_points == 0 {
            return Err(Error::Query("INVALID_MAX_POINTS"));
        }
        if self.names.as_ref().is_some_and(|names| {
            names.len() > 256
                || names.iter().any(|name| {
                    name.trim().is_empty()
                        || name.chars().count() > 128
                        || name.chars().any(|c| c < ' ')
                })
        }) {
            return Err(Error::Query("INVALID_METRIC_NAMES"));
        }
        Ok(())
    }
}

/// Already-acquired journal observations from an explicitly guarded Attempt.
/// Receive order is retained; no maximum-step/scientific selection is made.
pub struct LiveMetrics<'a> {
    pub attempt_id: &'a str,
    pub records: &'a [Value],
    /// False when `records` holds only the latest observation because the full
    /// history exceeds the read budget; journal validation is then not run.
    pub complete: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogStream {
    #[default]
    Both,
    Stdout,
    Stderr,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogQuery {
    #[serde(default)]
    pub stream: LogStream,
    #[serde(default = "default_lines")]
    pub lines: usize,
    #[serde(default)]
    pub head: bool,
}
const fn default_lines() -> usize {
    80
}
impl Default for LogQuery {
    fn default() -> Self {
        Self {
            stream: LogStream::Both,
            lines: default_lines(),
            head: false,
        }
    }
}
impl LogQuery {
    pub fn validate(&self) -> Result<()> {
        if !(1..=10000).contains(&self.lines) {
            return Err(Error::Query("INVALID_LINE_COUNT"));
        }
        Ok(())
    }
}

fn truth(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) => true,
        Value::Number(v) => v.as_f64().is_none_or(|v| v != 0.0),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}
fn object(value: &Value) -> Value {
    if value.is_object() {
        value.clone()
    } else {
        json!({})
    }
}
fn map(document: &EvidenceDocument) -> Value {
    document
        .metadata()
        .cloned()
        .map(Value::Object)
        .unwrap_or_else(|| json!({}))
}
fn first(values: &[Value]) -> Value {
    values
        .iter()
        .find(|v| truth(v))
        .cloned()
        .unwrap_or(Value::Null)
}
fn first_present(values: &[Value]) -> Value {
    values
        .iter()
        .find(|v| !v.is_null())
        .cloned()
        .unwrap_or(Value::Null)
}
fn field(document: &EvidenceDocument, name: &str) -> Value {
    document
        .metadata()
        .and_then(|v| v.get(name))
        .cloned()
        .unwrap_or(Value::Null)
}
fn sanitize(value: &Value) -> Value {
    // Keep the shared outward contract and credential policy.
    experiment_redact::redact_json(observation::sanitized_outward(value))
}
fn finish(value: Value) -> Result<Value> {
    bounded(sanitize(&value))
}
fn clean_record_metadata(record: &mut Value) {
    for key in ["source", "sources", "error", "invalid_value"] {
        if let Some(value) = record.get_mut(key) {
            *value = experiment_redact::redact_json(value.take());
        }
    }
}
fn clock(now: f64) -> Result<()> {
    if now.is_finite() {
        Ok(())
    } else {
        Err(Error::Query("INVALID_OBSERVATION_TIME"))
    }
}

fn checked(snapshot: &Snapshot) -> Result<()> {
    crate::experiments::validate_run(&snapshot.run.metadata, &snapshot.project, &snapshot.run_id)
        .map_err(why!(Error::Identity))?;
    let mut attempts = BTreeSet::new();
    for attempt in &snapshot.attempts {
        if !attempts.insert(attempt.attempt_id.as_str()) {
            return Err(Error::Identity);
        }
        crate::experiments::validate_attempt(
            &snapshot.run,
            &attempt.manifest,
            &snapshot.project,
            &snapshot.run_id,
            &attempt.attempt_id,
        )
        .map_err(why!(Error::Identity))?;
        for document in [&attempt.status, &attempt.collection] {
            if let Some(metadata) = document.metadata() {
                for (key, expected) in [
                    ("project", snapshot.project.as_str()),
                    ("run_id", snapshot.run_id.as_str()),
                    ("attempt_id", attempt.attempt_id.as_str()),
                ] {
                    if metadata
                        .get(key)
                        .is_some_and(|v| !v.is_null() && v.as_str() != Some(expected))
                    {
                        return Err(Error::Identity);
                    }
                }
            }
        }
    }
    if snapshot
        .current_attempt_id
        .as_ref()
        .is_some_and(|id| !attempts.contains(id.as_str()))
    {
        return Err(Error::Identity);
    }
    if let Some(metadata) = snapshot.current_status.metadata() {
        for (key, expected) in [
            ("project", snapshot.project.as_str()),
            ("run_id", snapshot.run_id.as_str()),
        ] {
            if metadata
                .get(key)
                .is_some_and(|v| !v.is_null() && v.as_str() != Some(expected))
            {
                return Err(Error::Identity);
            }
        }
    }
    if let Some(id) = snapshot.current_attempt_id.as_deref() {
        if field(&snapshot.current_status, "attempt_id").as_str() != Some(id) {
            return Err(Error::Identity);
        }
    }
    Ok(())
}
fn exact<'a>(snapshot: &'a Snapshot, id: &str) -> Result<&'a AttemptSnapshot> {
    checked(snapshot)?;
    snapshot
        .attempts
        .iter()
        .find(|a| a.attempt_id == id)
        .ok_or(Error::UnknownAttempt)
}
fn current(snapshot: &Snapshot) -> Result<Option<&AttemptSnapshot>> {
    checked(snapshot)?;
    snapshot
        .current_attempt_id
        .as_deref()
        .map(|id| exact(snapshot, id))
        .transpose()
}
fn evidence_view(document: &EvidenceDocument) -> Value {
    match document {
        EvidenceDocument::Missing => json!({"availability":"MISSING"}),
        EvidenceDocument::Unavailable { source, code } => {
            json!({"availability":"UNAVAILABLE","source":source,"diagnostic":code})
        }
        EvidenceDocument::Present {
            source,
            raw_sha256,
            modified_at_unix,
            ..
        } => json!({"availability":"PRESENT",
            "source":source,"raw_sha256":raw_sha256,"file_modified_at_unix":modified_at_unix}),
    }
}
fn source(document: &EvidenceDocument) -> Value {
    match document {
        EvidenceDocument::Missing => Value::Null,
        EvidenceDocument::Present { source, .. } | EvidenceDocument::Unavailable { source, .. } => {
            json!(source)
        }
    }
}
fn observed(document: &EvidenceDocument, names: &[&str]) -> Value {
    names
        .iter()
        .find_map(|name| {
            document
                .metadata()
                .and_then(|m| m.get(*name))
                .filter(|v| !v.is_null())
        })
        .cloned()
        .unwrap_or(Value::Null)
}
fn state(attempt: &AttemptSnapshot) -> Value {
    let status = field(&attempt.status, "state");
    if truth(&status) {
        status
    } else {
        attempt
            .manifest
            .metadata
            .get("state")
            .cloned()
            .unwrap_or(Value::Null)
    }
}
fn scheduler<'a>(snapshot: &'a Snapshot, attempt: &'a AttemptSnapshot) -> &'a EvidenceDocument {
    if !matches!(attempt.status, EvidenceDocument::Missing) {
        return &attempt.status;
    }
    if snapshot.current_attempt_id.as_deref() == Some(&attempt.attempt_id)
        && field(&snapshot.current_status, "attempt_id").as_str() == Some(&attempt.attempt_id)
    {
        &snapshot.current_status
    } else {
        &attempt.status
    }
}
fn summary(snapshot: &Snapshot, attempt: &AttemptSnapshot) -> Value {
    let status = scheduler(snapshot, attempt);
    let state = first(&[state(attempt), field(status, "state")]);
    json!({"attempt_id":attempt.attempt_id,"state":state,"backend":field(status,"backend"),
        "backend_job_id":field(status,"backend_job_id")})
}
pub fn run_attempts(snapshot: &Snapshot) -> Result<Value> {
    checked(snapshot)?;
    let attempts = snapshot.attempts.iter().map(|attempt| {
        let view = summary(snapshot, attempt);
        json!({"identity":format!("{}::{}",snapshot.run_id,attempt.attempt_id),"attempt_id":attempt.attempt_id,
            "current":snapshot.current_attempt_id.as_deref()==Some(&attempt.attempt_id),
            "backend":view["backend"],"backend_job_id":view["backend_job_id"],"state":view["state"]})
    }).collect::<Vec<_>>();
    finish(
        json!({"project":snapshot.project,"run_id":snapshot.run_id,"current_attempt_id":snapshot.current_attempt_id,
        "current_selection_source":snapshot.current_selection_source,"count":attempts.len(),"attempts":attempts,
        "diagnostics":snapshot.diagnostics}),
    )
}

struct LayerScope<'a> {
    attempt_id: &'a str,
    scheduler_state: &'a Value,
    now: f64,
}
fn layer(
    state: Value,
    observed_at: Value,
    source: Value,
    detail: Value,
    name: &str,
    scope: &LayerScope<'_>,
) -> Value {
    let LayerScope {
        attempt_id,
        scheduler_state,
        now,
    } = scope;
    let timestamp = failures::evidence_timestamp(&observed_at, None);
    let active = matches!(
        scheduler_state.as_str().map(str::to_uppercase).as_deref(),
        Some("SUBMITTING" | "QUEUED" | "RUNNING" | "EVALUATING" | "STARTING")
    );
    let stale = timestamp.map(|ts| {
        active && (*now - ts).max(0.0) > if name == "scheduler" { 3600.0 } else { 1800.0 }
    });
    json!({"state":state,"attempt_id":attempt_id,"as_of":timestamp,"reported_at":observed_at,
        "source":source,"detail":detail,"stale":stale,"freshness":if timestamp.is_none(){"UNKNOWN"}else if stale==Some(true){"STALE"}else{"OBSERVED"},
        "stale_reason":if stale==Some(true){json!(format!("{name} evidence exceeds its observation age threshold"))}else{Value::Null}})
}
fn empty_layer() -> Value {
    json!({"state":null,"attempt_id":null,"as_of":null,"reported_at":null,"source":null,"detail":{},
        "stale":null,"freshness":"UNKNOWN","stale_reason":null})
}
fn take(fields: &Map<String, Value>, keys: &[&str]) -> Value {
    Value::Object(
        keys.iter()
            .filter_map(|key| {
                fields
                    .get(*key)
                    .filter(|v| !v.is_null())
                    .map(|v| ((*key).into(), v.clone()))
            })
            .collect(),
    )
}
fn metric_last(
    attempt: &AttemptSnapshot,
    live: Option<LiveMetrics<'_>>,
) -> Result<Option<(Value, Value, bool)>> {
    if let Some(live) = live {
        if live.attempt_id != attempt.attempt_id {
            return Err(Error::Identity);
        }
        if let Some(record) = ml_exp_core::metric_view::progress(live.records) {
            return Ok(Some((
                record.clone(),
                json!("canonical_record_journal"),
                true,
            )));
        }
    }
    if attempt
        .metrics
        .source_attempt_id
        .as_deref()
        .is_some_and(|id| id != attempt.attempt_id)
    {
        return Err(Error::Identity);
    }
    Ok(attempt
        .metrics
        .records
        .last()
        .map(|record| (record.clone(), json!(attempt.metrics.source), false)))
}

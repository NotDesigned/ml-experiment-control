//! Canonical journal decisions and bounded import framing. No files, clock,
//! environment, UUID generation, network or database access.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{canonical, metrics};

mod metric_line;

mod events;
#[cfg(test)]
mod sdk_tests;
use events::evaluation;
pub use events::{
    ActionKind, CursorAdvance, Event, ImportCounts, ImportEmission, JsonlImporter, PreparedEvent,
    RunKind, cursor_advance, exclude_observations, prepare_event, rebuild_wandb_id,
};

pub const PYTHON_SDK: &str = include_str!("../../../sdk/ml_exp.py");
pub const SDK_PROTOCOL: &str = "ml-exp-sdk-v1";

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid canonical record: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Canonical(#[from] canonical::CanonicalError),
    #[error(transparent)]
    Metric(#[from] metrics::MetricError),
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scope {
    pub project: String,
    pub run: String,
    /// Observation scopes are not restricted to managed Attempt IDs.
    pub attempt: Value,
}
impl Scope {
    pub fn new(project: &str, run: &str, attempt: &str) -> Self {
        Self {
            project: project.into(),
            run: run.into(),
            attempt: json!(attempt),
        }
    }
    pub fn encoded(&self) -> Result<String> {
        encoded(&json!([self.project, self.run, self.attempt]))
    }
    pub fn parse(value: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(value).map_err(|_| Error::Invalid("scope JSON"))?;
        let fields = value
            .as_array()
            .filter(|fields| fields.len() == 3)
            .ok_or(Error::Invalid("scope triple"))?;
        if fields[2].is_array() || fields[2].is_object() {
            return Err(Error::Invalid("Attempt scalar"));
        }
        Ok(Self {
            project: fields[0]
                .as_str()
                .ok_or(Error::Invalid("scope project"))?
                .into(),
            run: fields[1]
                .as_str()
                .ok_or(Error::Invalid("scope Run"))?
                .into(),
            attempt: fields[2].clone(),
        })
    }
}

pub fn encoded(value: &Value) -> Result<String> {
    Ok(canonical::text(value)?)
}
pub fn digest(value: &Value) -> Result<String> {
    Ok(canonical::digest(value)?)
}

pub fn wandb_id(workspace: &str, scope: &str, frozen_route: &Value) -> Result<String> {
    if let Some(id) = frozen_route
        .get("resume_wandb_id")
        .and_then(Value::as_str)
        .filter(|id| {
            !id.is_empty()
                && id.len() <= 128
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        })
    {
        return Ok(id.to_owned());
    }
    Ok(digest(&json!([workspace, scope, frozen_route]))?[..32].to_owned())
}

/// A suffix alone never proves that a Run is a publication companion.
/// The I/O caller must supply its immutable stored configuration (or the exact
/// configuration being atomically bound for a new Run).
pub fn fence_names(run: &str, frozen_config: &Value) -> Result<Vec<String>> {
    let config = frozen_config
        .as_object()
        .ok_or(Error::Invalid("bound config object"))?;
    let empty = Map::new();
    let data = match config.get("ml_expd") {
        None => &empty,
        Some(Value::Object(data)) => data,
        _ => return Err(Error::Invalid("ml_expd config object")),
    };
    let mut names = vec![run.to_owned()];
    if let (Some(kind @ ("preparation" | "backfill")), Some(parent)) = (
        data.get("record_type").and_then(Value::as_str),
        data.get("run_id").and_then(Value::as_str),
    ) {
        if run == format!("{parent}--{kind}") {
            names.push(parent.to_owned());
        }
    }
    Ok(names)
}

/// Native local ingestion freezes the entire Run document identity. It cannot
/// turn an absent W&B configuration into cloud publication authorization.
pub fn native_binding(run: &Value, raw_sha256: &str) -> Result<Value> {
    if !matches!(
        run["native_creation"]["format"].as_str(),
        Some("native-run-creation.v1" | "native-cloud-run.v1" | "native-local-run.v1")
    ) || !crate::slurm::helper::valid_digest(raw_sha256)
    {
        return Err(Error::Invalid("native journal Run authority"));
    }
    frozen_binding(
        run,
        raw_sha256,
        run.get("tracking_route")
            .cloned()
            .unwrap_or_else(|| json!({"enabled":false,"reason":"NATIVE_LOCAL_ONLY"})),
    )
}

fn frozen_binding(run: &Value, raw_sha256: &str, route: Value) -> Result<Value> {
    if !crate::slurm::helper::valid_digest(raw_sha256) {
        return Err(Error::Invalid("Run raw identity"));
    }
    for key in ["project", "run_id"] {
        crate::identity::validate_id(run[key].as_str().ok_or(Error::Invalid("Run identity"))?)
            .map_err(|_| Error::Invalid("Run identity"))?;
    }
    let original = run
        .as_object()
        .ok_or(Error::Invalid("native Run mapping"))?;
    let mut config: Map<String, Value> = [
        "project",
        "run_id",
        "source_id",
        "image_id",
        "resources",
        "evaluation",
        "parameters",
        "resume_from",
        "seed",
        "native_datasets",
        "local_execution",
        "code_source_id",
        "workspace",
        "display",
        "group",
    ]
    .iter()
    .filter_map(|k| original.get(*k).map(|v| ((*k).into(), v.clone())))
    .collect();
    if route["metrics_protocol"] == SDK_PROTOCOL {
        config.insert("metrics_protocol".into(), json!(SDK_PROTOCOL));
    }
    config.insert("native_run_sha256".into(), json!(raw_sha256));
    config.insert("runtime_id".into(), run["container"]["runtime_id"].clone());
    config.insert("backend".into(), run["backend"]["kind"].clone());
    let empty_inputs = Vec::new();
    let inputs = run
        .get("inputs")
        .map(|value| value.as_array().ok_or(Error::Invalid("Run inputs")))
        .transpose()?
        .unwrap_or(&empty_inputs)
        .iter()
        .map(|input| {
            Value::Object(
                ["asset_id", "sha256", "mount_path"]
                    .iter()
                    .filter_map(|k| input.get(*k).map(|v| ((*k).into(), v.clone())))
                    .collect(),
            )
        })
        .collect::<Vec<_>>();
    config.insert("inputs".into(), json!(inputs));
    if route.get("enabled").and_then(Value::as_bool).is_none() {
        return Err(Error::Invalid("native frozen tracking route"));
    }
    Ok(json!({"route":route,"config":{"ml_expd":config}}))
}

/// A config or table line of the Python SDK. It holds no metric, but `ml_exp`, its wire
/// version, is a number.
pub fn sdk_envelope(line: &Map<String, Value>) -> bool {
    line.get("ml_exp").and_then(Value::as_u64) == Some(1) && !line.contains_key("name")
}

/// Public, bounded artifact; never treated as a scalar observation or implicit progress.
pub fn valid_table(table: &Value) -> bool {
    let Some(map) = table.as_object() else {
        return false;
    };
    let Some(name) = table["name"].as_str() else {
        return false;
    };
    let (Some(columns), Some(rows)) = (table["columns"].as_array(), table["rows"].as_array())
    else {
        return false;
    };
    let good_label = |v: &Value| {
        v.as_str().is_some_and(|s| {
            !s.trim().is_empty() && s.chars().count() <= 128 && !s.chars().any(char::is_control)
        })
    };
    let mut seen = std::collections::BTreeSet::new();
    map.keys().all(|k| {
        matches!(
            k.as_str(),
            "name" | "step" | "checkpoint_id" | "rows" | "columns"
        )
    }) && name.len() <= 128
        && name.split('/').all(|s| {
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
        && table["step"].as_i64().is_some_and(|v| v >= 0)
        && table.get("checkpoint_id").is_none_or(good_label)
        && (1..=64).contains(&columns.len())
        && columns
            .iter()
            .all(|v| good_label(v) && seen.insert(v.as_str()))
        && (1..=1024).contains(&rows.len())
        && rows.iter().all(|v| {
            v.as_array().is_some_and(|r| {
                r.len() == columns.len()
                    && r.iter().all(|cell| !cell.is_array() && !cell.is_object())
            })
        })
}

pub fn normalized_metric(record: &Value, config: &Value) -> Result<Value> {
    normalized_metric_typed(&metrics::ObservationInput::from_json(record)?, config)
}
pub fn normalized_metric_typed(
    record: &metrics::ObservationInput,
    config: &Value,
) -> Result<Value> {
    normalized_metric_source(record, config, "exact-attempt-worker")
}
fn normalized_metric_source(
    record: &metrics::ObservationInput,
    config: &Value,
    source: &str,
) -> Result<Value> {
    let empty_contract = Map::new();
    let contract = evaluation(config)?.unwrap_or(&empty_contract);
    let empty = json!({});
    let schema = contract.get("metrics_schema").unwrap_or(&empty);
    let protocol = match contract.get("protocol_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.as_str()),
        _ => return Err(Error::Invalid("protocol ID string")),
    };
    Ok(
        json!({"kind":"metrics","observations":metrics::observations_typed(record,schema,protocol,Some(source))?}),
    )
}
/// The journal kind of a post-hoc record. Training-time readers select `metrics`,
/// so a derived record never joins a training history, a result or a validation.
pub const DERIVED_KIND: &str = "derived_metrics";
/// One derived batch: far above the few hundred records an evaluation writes,
/// and well inside the 8 MiB HTTP body once the text is JSON-escaped.
pub const DERIVED_MAX_RECORDS: usize = 5000;
pub const DERIVED_MAX_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivedRefusal {
    /// More records or bytes than one batch may hold.
    TooLarge,
    /// No record, or a line that is not one complete explicit metric record.
    Invalid,
}

/// One complete derived JSONL file, all or nothing. Each line is one explicit
/// record with `name`, `value` and `unit`, validated under the frozen schema as
/// worker records are. Unlike a worker stream, a bad line refuses the batch.
pub fn derived_observations(
    bytes: &[u8],
    config: &Value,
) -> std::result::Result<Vec<Value>, DerivedRefusal> {
    if bytes.len() > DERIVED_MAX_BYTES {
        return Err(DerivedRefusal::TooLarge);
    }
    let mut observations = Vec::new();
    for line in bytes.split(|byte| *byte == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        if observations.len() >= DERIVED_MAX_RECORDS {
            return Err(DerivedRefusal::TooLarge);
        }
        if line.len() > 65536 {
            return Err(DerivedRefusal::Invalid);
        }
        let parsed = metric_line::parse(line).ok_or(DerivedRefusal::Invalid)?;
        if ["name", "value", "unit"]
            .iter()
            .any(|key| !parsed.has_field(key))
        {
            return Err(DerivedRefusal::Invalid);
        }
        let record = parsed.observation().ok_or(DerivedRefusal::Invalid)?;
        let payload = normalized_metric_source(&record, config, "derived-post-hoc")
            .map_err(|_| DerivedRefusal::Invalid)?;
        let items = payload["observations"]
            .as_array()
            .filter(|items| items.len() == 1 && items[0]["name"].is_string())
            .ok_or(DerivedRefusal::Invalid)?;
        observations.extend(items.iter().cloned());
    }
    if observations.is_empty() {
        return Err(DerivedRefusal::Invalid);
    }
    Ok(observations)
}

/// Whether a finished Run succeeded, for W&B and MLflow. A terminal lifecycle state
/// from the worker's sealed receipt wins over the provider's. Whether the metric
/// stream drained is a separate question: an undrained stream does not make a
/// successful job a failure.
pub fn succeeded(lifecycle: &Value, provider: Option<&str>) -> bool {
    match lifecycle["state"].as_str() {
        Some(state @ ("SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT")) => state == "SUCCEEDED",
        _ => provider == Some("SUCCEEDED"),
    }
}

/// The journal's own end of a Run: the lifecycle the W&B publisher finishes on.
pub fn ended(lifecycle: &Value) -> bool {
    lifecycle["phase"] == "METRICS_DRAINED"
        && matches!(
            lifecycle["state"].as_str(),
            Some("SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT")
        )
}

/// One exclusion list for a W&B rebuild: far above the few hundred metric names
/// a Run declares, and small enough to read back on every publication visit.
pub const REBUILD_MAX_NAMES: usize = 5000;
pub const REBUILD_MAX_BYTES: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebuildRefusal {
    /// More names or bytes than one list may hold.
    TooLarge,
    /// No name, text that is not UTF-8, or a line with a control character.
    Invalid,
}

/// The exact metric names one exclusion list removes. One full name per line,
/// compared literally (`*` is an ordinary character); surrounding whitespace and
/// blank lines are ignored, and a repeated name counts once.
pub fn rebuild_names(
    text: &[u8],
) -> std::result::Result<std::collections::BTreeSet<String>, RebuildRefusal> {
    if text.len() > REBUILD_MAX_BYTES {
        return Err(RebuildRefusal::TooLarge);
    }
    let text = std::str::from_utf8(text).map_err(|_| RebuildRefusal::Invalid)?;
    let mut names = std::collections::BTreeSet::new();
    for line in text.split('\n') {
        let name = line.trim();
        if name.is_empty() {
            continue;
        }
        if name.chars().any(char::is_control) {
            return Err(RebuildRefusal::Invalid);
        }
        names.insert(name.to_owned());
        if names.len() > REBUILD_MAX_NAMES {
            return Err(RebuildRefusal::TooLarge);
        }
    }
    if names.is_empty() {
        return Err(RebuildRefusal::Invalid);
    }
    Ok(names)
}

#[cfg(test)]
mod tests;

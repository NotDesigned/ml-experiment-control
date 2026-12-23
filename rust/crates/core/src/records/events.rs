//! Journal events, JSONL import and record kinds.
use super::*;

/// The W&B id a rebuild publishes to. It follows from the id it replaces and the
/// list's SHA256, so a restart resumes the same new Run, and another list, or the
/// same list after another, gives another id.
pub fn rebuild_wandb_id(
    workspace: &str,
    scope: &str,
    previous_wandb_id: &str,
    sha256: &str,
) -> Result<String> {
    Ok(digest(&json!([
        "wandb-rebuild",
        workspace,
        scope,
        previous_wandb_id,
        sha256
    ]))?[..32]
        .to_owned())
}

/// Remove every observation named in `excluded` from one journal payload, as a
/// rebuilt W&B Run publishes it. Other kinds are unchanged. A metric row left with
/// no observation stays, so its sequence still proves the Run's history.
pub fn exclude_observations(
    payload: &mut Value,
    excluded: &std::collections::BTreeSet<String>,
) -> usize {
    let kind = &payload["kind"];
    if kind != "metrics" && kind != DERIVED_KIND {
        return 0;
    }
    let Some(observations) = payload
        .get_mut("observations")
        .and_then(Value::as_array_mut)
    else {
        return 0;
    };
    let before = observations.len();
    observations.retain(|item| {
        !item["name"]
            .as_str()
            .is_some_and(|name| excluded.contains(name))
    });
    before - observations.len()
}

pub(super) fn evaluation(config: &Value) -> Result<Option<&Map<String, Value>>> {
    let config = config
        .as_object()
        .ok_or(Error::Invalid("bound config object"))?;
    let data = match config.get("ml_expd") {
        None => return Ok(None),
        Some(Value::Object(data)) => data,
        _ => return Err(Error::Invalid("ml_expd config object")),
    };
    match data.get("evaluation") {
        None => Ok(None),
        Some(Value::Object(value)) => Ok(Some(value)),
        _ => Err(Error::Invalid("evaluation object")),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub event_id: String,
    pub payload: Value,
}

#[derive(Clone, Debug)]
pub struct PreparedEvent {
    pub event_id: String,
    pub body: String,
    pub checksum: String,
    pub dedup: Option<String>,
}

pub fn prepare_event(event: &Event) -> Result<PreparedEvent> {
    let payload = event
        .payload
        .as_object()
        .ok_or(Error::Invalid("payload object"))?;
    let kind = payload.get("kind").ok_or(Error::Invalid("payload kind"))?;
    let body = encoded(&event.payload)?;
    let checksum = digest(&event.payload)?;
    Ok(PreparedEvent {
        event_id: event.event_id.clone(),
        body,
        checksum: checksum.clone(),
        dedup: (kind == "metrics").then_some(checksum),
    })
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ImportCounts {
    pub records: u64,
    pub invalid_lines: u64,
}

impl ImportCounts {
    pub fn document(&self) -> Value {
        json!({"status":"COMPLETE","records":self.records,"invalid_lines":self.invalid_lines})
    }
}

#[derive(Clone, Debug)]
pub struct ImportEmission {
    pub events: Vec<Event>,
    pub counts: ImportCounts,
}

/// Pure state transition for verified output bytes. The shell commits emitted
/// batches before retaining the returned state. Replaying a transition is safe:
/// all event IDs derive from frozen content, never a clock or random value.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonlImporter {
    pub(super) name: String,
    pub(super) config: Value,
    pub(super) number: u64,
    pub(super) chunk: Vec<u8>,
    pub(super) oversized: bool,
    pub(super) counts: ImportCounts,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) canonical_only: bool,
}

impl JsonlImporter {
    pub const INPUT_BOUND: usize = 4096;
    pub(super) const READLINE_BOUND: usize = 65537;
    pub fn new(name: &str, config: Value) -> Result<Self> {
        if !["metrics.jsonl", "train_metrics.jsonl"].contains(&name) {
            return Err(Error::Invalid("verified metrics filename"));
        }
        Ok(Self {
            name: name.into(),
            config,
            number: 0,
            chunk: Vec::new(),
            oversized: false,
            counts: ImportCounts::default(),
            canonical_only: false,
        })
    }
    /// Local attachment takes explicit named observations. Wide logs
    /// need a caller-authored mapping; never guess units or turn global_step
    /// into a scientific result.
    pub fn canonical_metrics(config: Value) -> Result<Self> {
        Ok(Self {
            canonical_only: true,
            ..Self::new("metrics.jsonl", config)?
        })
    }
    /// Validate a private continuation against the original frozen schema.
    pub fn matches(&self, name: &str, config: &Value) -> bool {
        self.name == name && self.config == *config && self.chunk.len() <= Self::READLINE_BOUND
    }
    pub(super) fn line(&mut self, bytes: &[u8], oversized: bool) -> Result<Event> {
        self.number += 1;
        let parsed = (!oversized).then(|| metric_line::parse(bytes)).flatten();
        if self
            .config
            .pointer("/ml_expd/metrics_protocol")
            .and_then(Value::as_str)
            == Some(SDK_PROTOCOL)
        {
            if let Some(line) = &parsed {
                let v = &line.value;
                let sdk = v.get("ml_exp").and_then(Value::as_u64) == Some(1);
                if sdk
                    && self.number == 1
                    && bytes.len() <= 16384
                    && v["config"].is_object()
                    && v.get("name").is_none()
                {
                    let payload = json!({"kind":"sdk_config","config":v["config"]});
                    return Ok(Event {
                        event_id: format!("sdk.{}", digest(&payload)?),
                        payload,
                    });
                }
                if sdk
                    && v.get("table").is_some()
                    && v.as_object().is_some_and(|m| m.len() == 2)
                    && valid_table(&v["table"])
                    && serde_json::from_slice::<Value>(bytes).is_ok()
                {
                    let payload = json!({"kind":"metric_table","table":v["table"]});
                    return Ok(Event {
                        event_id: format!("table.{}", digest(&payload)?),
                        payload,
                    });
                }
                if !sdk || !["name", "value", "unit"].iter().all(|k| line.has_field(k)) {
                    self.counts.invalid_lines += 1;
                    return Ok(Event {
                        event_id: format!("sdk-required.{}", self.number),
                        payload: json!({"kind":"diagnostic","data":{"diagnostic":"ML_EXP_SDK_REQUIRED","line":self.number}}),
                    });
                }
            }
        } else if self.canonical_only {
            if let Some(parsed) = &parsed {
                if ["name", "value", "unit"]
                    .iter()
                    .any(|key| !parsed.has_field(key))
                {
                    return Err(Error::Invalid(
                        "local JSONL requires explicit name, value and unit",
                    ));
                }
            }
        }
        let record = parsed.and_then(|record| record.observation());
        if let Some(record) = record {
            self.counts.records += 1;
            let payload = normalized_metric_source(
                &record,
                &self.config,
                if self.canonical_only {
                    "local-jsonl"
                } else {
                    "exact-attempt-worker"
                },
            )?;
            Ok(Event {
                event_id: format!("archive.{}", digest(&payload)?),
                payload,
            })
        } else {
            self.counts.invalid_lines += 1;
            let mut hex = String::with_capacity(bytes.len() * 2);
            for byte in bytes {
                const DIGITS: &[u8; 16] = b"0123456789abcdef";
                hex.push(DIGITS[(byte >> 4) as usize] as char);
                hex.push(DIGITS[(byte & 15) as usize] as char);
            }
            Ok(Event {
                event_id: format!("invalid.{}", digest(&json!([self.name, self.number, hex]))?),
                payload: json!({"kind":"diagnostic","data":{"diagnostic":"INVALID_METRIC_JSONL"}}),
            })
        }
    }
    pub fn feed(mut self, bytes: &[u8]) -> Result<(Self, ImportEmission)> {
        if bytes.len() > Self::INPUT_BOUND {
            return Err(Error::Invalid("import input chunk bound"));
        }
        let mut events = Vec::new();
        for &byte in bytes {
            self.chunk.push(byte);
            if byte == b'\n' || self.chunk.len() == Self::READLINE_BOUND {
                let chunk = std::mem::take(&mut self.chunk);
                let oversized = self.oversized || chunk.len() > 65536;
                if oversized && byte != b'\n' {
                    self.oversized = true;
                } else {
                    events.push(self.line(&chunk, oversized)?);
                    self.oversized = false;
                }
            }
        }
        let counts = self.counts.clone();
        Ok((self, ImportEmission { events, counts }))
    }
    pub fn finish(mut self) -> Result<ImportEmission> {
        let mut events = Vec::new();
        if self.oversized {
            events.push(self.line(&[], true)?);
        } else if !self.chunk.is_empty() {
            let chunk = std::mem::take(&mut self.chunk);
            events.push(self.line(&chunk, false)?);
        }
        Ok(ImportEmission {
            events,
            counts: self.counts,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CursorAdvance {
    pub confirmed: i64,
    pub display_version: Option<i64>,
}

/// The trusted publisher verifies W&B history. Here we check only
/// that the advance belongs to this scope's frozen route and current W&B
/// id and stays inside its journal. The HTTP/public worker ingress must never
/// expose a cursor advancement API.
pub fn cursor_advance(
    state: &Value,
    frozen_route: &Value,
    wandb_id: &str,
    through: i64,
    display: bool,
) -> Result<CursorAdvance> {
    let current = state["confirmed"]
        .as_i64()
        .filter(|value| *value >= 0)
        .ok_or(Error::Invalid("confirmed cursor"))?;
    let total = state["total"]
        .as_i64()
        .filter(|value| *value >= current)
        .ok_or(Error::Invalid("journal total"))?;
    let enabled = frozen_route
        .get("enabled")
        .is_some_and(|value| match value {
            Value::Bool(value) => *value,
            Value::Number(value) => value.as_f64() == Some(1.0),
            _ => false,
        });
    if !enabled
        || state["wandb_id"].as_str() != Some(wandb_id)
        || through < current
        || through > total
    {
        return Err(Error::Invalid("publication cursor identity or range"));
    }
    Ok(CursorAdvance {
        confirmed: through,
        display_version: display.then_some(crate::tracking::DISPLAY_VERSION),
    })
}

/// Who created a Run, read from the format its frozen manifest declares. Each
/// creator writes its own exclusive format, and anything else is authored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunKind {
    Slurm,
    Cloud,
    Local,
    Authored,
}

impl RunKind {
    pub fn of(manifest: &Map<String, Value>) -> Self {
        let format = manifest
            .get("native_creation")
            .and_then(|creation| creation.get("format"))
            .and_then(Value::as_str);
        match format {
            Some("native-run-creation.v1") => Self::Slurm,
            Some("native-cloud-run.v1") => Self::Cloud,
            Some(crate::local::FORMAT) => Self::Local,
            _ => Self::Authored,
        }
    }
}

/// Which protocol an Action's plan is bound to. A plan naming neither, or both,
/// is no backend's Submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionKind {
    Slurm,
    Cloud,
    Other,
}

impl ActionKind {
    pub fn of(snapshot: &Value) -> Self {
        let slurm = snapshot["native_slurm"]["format"] == "native-slurm-action.v1";
        let cloud = snapshot["native_cloud"]["format"] == "native-cloud-action.v1";
        match (slurm, cloud) {
            (true, false) => Self::Slurm,
            (false, true) => Self::Cloud,
            _ => Self::Other,
        }
    }
}

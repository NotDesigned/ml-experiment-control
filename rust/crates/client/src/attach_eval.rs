//! One-command post-hoc in-place evaluation (`ml-exp attach-eval <RUN> -- <CMD...>`).
//!
//! Mounts `<RUN>`'s `state/` & latest checkpoint on the target executor without creating
//! a separate Run row in `ml-exp list`, runs the evaluation command (or ingests a local
//! `--metrics-file`), and appends the resulting `eval/*` scalar metrics directly back onto
//! `<RUN>`'s Attempt via `/api/runs/{project}/{run}/attempts/{attempt}/derived-metrics`.
use crate::{
    Client, Error, exec_follow,
    observation::{self, Selection},
    projects, read, sources, status,
};
use ml_exp_core::records::{DERIVED_MAX_BYTES, DERIVED_MAX_RECORDS};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

mod launch;
mod wrapper;
pub use launch::execute;
pub use wrapper::build_attach_eval_python_wrapper;
use wrapper::fetch_existing_training_metrics_and_step;

pub const ATTACH_EVAL_JSON_MARKER: &str = "ML_EXPD_ATTACH_EVAL_JSON=";

pub type EvalMetricRow = (String, f64, Option<i64>);

pub struct AttachEvalOptions {
    pub project: String,
    pub run_id: String,
    pub attempt_id: Option<String>,
    pub executor: Option<String>,
    pub gpus: u32,
    pub allocation: Option<String>,
    pub cpus: u32,
    pub memory_gb: u32,
    pub time_seconds: u64,
    pub checkpoint: Option<String>,
    pub with_code: Option<PathBuf>,
    pub no_code: bool,
    pub exclude: Vec<String>,
    pub env: Vec<(String, String)>,
    pub metric_prefix: String,
    pub step_override: Option<i64>,
    pub metrics_file: Option<PathBuf>,
    pub dry_run: bool,
    pub json_mode: bool,
    pub command: Vec<String>,
}

const SKIP_COORDINATE_KEYS: &[&str] = &[
    "step",
    "global_step",
    "iter",
    "iteration",
    "epoch",
    "timestamp",
    "time",
    "wall_time",
    "elapsed_seconds",
];

fn is_coordinate_key(k: &str) -> bool {
    let low = k.trim().to_ascii_lowercase();
    SKIP_COORDINATE_KEYS.contains(&low.as_str())
}

fn sanitize_metric_segment(seg: &str) -> String {
    let trimmed = seg.trim().trim_matches('/');
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '/' | '_' | '-' | '.') {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('_');
        }
    }
    out
}

fn flatten_numeric_object(
    prefix: &str,
    map: &Map<String, Value>,
    depth: usize,
    out: &mut Vec<(String, f64, Option<String>)>,
) {
    if depth > 6 {
        return;
    }
    // Check if this object itself is a canonical `{"name": "...", "value": 1.23, "unit": "..."}` record.
    if let (Some(name), Some(val)) = (
        map.get("name").and_then(Value::as_str),
        map.get("value")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite()),
    ) {
        let unit = map
            .get("unit")
            .and_then(Value::as_str)
            .filter(|u| !u.trim().is_empty())
            .map(str::to_owned);
        out.push((name.to_owned(), val, unit));
        return;
    }

    for (k, v) in map {
        if depth == 0 && is_coordinate_key(k) {
            continue;
        }
        let clean_k = sanitize_metric_segment(k);
        if clean_k.is_empty() {
            continue;
        }
        let full_key = if prefix.is_empty() {
            clean_k
        } else {
            format!("{prefix}/{clean_k}")
        };
        match v {
            Value::Number(n) => {
                if let Some(f) = n.as_f64().filter(|f| f.is_finite()) {
                    out.push((full_key, f, None));
                }
            }
            Value::Object(child) => {
                flatten_numeric_object(&full_key, child, depth + 1, out);
            }
            _ => {}
        }
    }
}

fn infer_step_from_object(map: &Map<String, Value>) -> Option<i64> {
    for key in ["step", "global_step", "iteration", "iter"] {
        if let Some(v) = map.get(key) {
            let parsed = v
                .as_i64()
                .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
                .or_else(|| {
                    v.as_f64()
                        .filter(|f| f.is_finite())
                        .map(|f| f.round() as i64)
                });
            if let Some(s) = parsed.filter(|&s| s >= 0) {
                return Some(s);
            }
        }
    }
    None
}

/// Normalize raw JSON objects (from `metrics.jsonl`, `eval_results.json`, or stdout `ML_EXP_METRIC`)
/// into deduplicated canonical derived-metrics JSONL records, avoiding collisions with any
/// existing training-time metric names on the Attempt.
pub fn normalize_eval_objects_to_derived_jsonl(
    objects: &[Value],
    metric_prefix: &str,
    default_step: Option<i64>,
    training_names: &BTreeSet<String>,
) -> Result<(String, Vec<EvalMetricRow>), Error> {
    let norm_prefix = {
        let p = sanitize_metric_segment(metric_prefix);
        if p.is_empty() {
            String::new()
        } else {
            format!("{p}/")
        }
    };

    // Deduplicate by `(final_name, step)` preserving latest value in stream order.
    let mut ordered: BTreeMap<(String, Option<i64>), (f64, String)> = BTreeMap::new();

    for item in objects {
        let Some(map) = item.as_object() else {
            continue;
        };
        if map.get("ml_exp") == Some(&json!(1)) && !map.get("value").is_some_and(Value::is_number) {
            continue; // SDK config headers and failed observations are not scores.
        }
        let step = infer_step_from_object(map).or(default_step);
        let mut extracted = Vec::new();
        flatten_numeric_object("", map, 0, &mut extracted);
        for (raw_name, val, unit_opt) in extracted {
            if !val.is_finite() {
                continue;
            }
            let clean = sanitize_metric_segment(&raw_name);
            if clean.is_empty() {
                continue;
            }
            // Skip internal throughput/process counters if a script happened to dump them alongside eval.
            if clean.starts_with("train/") || clean.starts_with("perf/") {
                continue;
            }
            let mut candidate = if !norm_prefix.is_empty() && !clean.starts_with(&norm_prefix) {
                format!("{norm_prefix}{clean}")
            } else {
                clean
            };
            if training_names.contains(&candidate) {
                let alt = if !norm_prefix.is_empty() && !candidate.starts_with(&norm_prefix) {
                    format!("{norm_prefix}{candidate}")
                } else {
                    format!("{candidate}_posthoc")
                };
                if training_names.contains(&alt) {
                    continue;
                }
                candidate = alt;
            }
            let unit = unit_opt.unwrap_or_else(|| "scalar".to_owned());
            ordered.insert((candidate, step), (val, unit));
        }
    }

    if ordered.is_empty() {
        return Err(Error::Submit(
            "evaluation finished with exit code 0, but no numeric metrics were found in \
             ml_exp.log(), $EVAL_RESULTS_PATH (*eval*.json / *results*.json), or `ML_EXP_METRIC {...}` stdout lines"
                .into(),
        ));
    }
    if ordered.len() > DERIVED_MAX_RECORDS {
        return Err(Error::Submit(format!(
            "evaluation produced {} metric records (limit {DERIVED_MAX_RECORDS})",
            ordered.len()
        )));
    }

    let mut jsonl = String::new();
    let mut summary = Vec::with_capacity(ordered.len());
    for ((name, step_opt), (val, unit)) in ordered {
        let mut rec = Map::new();
        rec.insert("name".into(), json!(name));
        rec.insert("value".into(), json!(val));
        rec.insert("unit".into(), json!(unit));
        if let Some(s) = step_opt {
            rec.insert("step".into(), json!(s));
        }
        let line = serde_json::to_string(&Value::Object(rec)).map_err(|_| Error::Response)?;
        jsonl.push_str(&line);
        jsonl.push('\n');
        summary.push((name, val, step_opt));
    }
    if jsonl.len() > DERIVED_MAX_BYTES {
        return Err(Error::Submit(
            "derived evaluation batch exceeds 2 MiB limit".into(),
        ));
    }
    Ok((jsonl, summary))
}

/// Parse a local JSON or JSONL file into `Vec<Value>` objects for `--metrics-file`.
pub fn parse_local_metrics_file(path: &Path) -> Result<Vec<Value>, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::Submit(format!(
            "cannot read --metrics-file {}: {e}",
            path.display()
        ))
    })?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(Error::Submit(format!(
            "--metrics-file {} is empty",
            path.display()
        )));
    }
    if let Ok(whole) = serde_json::from_str::<Value>(trimmed) {
        match whole {
            Value::Object(_) => return Ok(vec![whole]),
            Value::Array(arr) => return Ok(arr),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(l).map_err(|e| {
            Error::Submit(format!(
                "invalid JSON on line {} of {}: {e}",
                idx + 1,
                path.display()
            ))
        })?;
        out.push(val);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;

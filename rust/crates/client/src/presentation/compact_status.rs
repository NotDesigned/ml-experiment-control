//! Compact status tables and JSON for several Runs.
use super::*;

/// Simple `*` / `?` glob matcher for multi-run `ml-exp status "prefix-*"`.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Strip null/NOT_OBSERVED/UNKNOWN boilerplate and long 64-char sha256 identity hashes
/// from `ml-exp status --json` (~80% smaller for Agent contexts; full JSON stays in `--verbose-json`).
pub fn compact_status_json(value: &Value) -> Value {
    fn prune(v: &Value) -> Option<Value> {
        match v {
            Value::Null => None,
            Value::String(s) if s == "NOT_OBSERVED" || s == "UNKNOWN" => None,
            Value::Object(map) => {
                let mut out = serde_json::Map::new();
                for (k, val) in map {
                    if matches!(
                        k.as_str(),
                        "identity"
                            | "stale"
                            | "observed_at"
                            | "metric_record"
                            | "protocol_id"
                            | "environment_source_id"
                            | "runtime_id"
                            | "image_id"
                            | "source_id"
                            | "config_sha256"
                    ) {
                        continue;
                    }
                    if let Some(kept) = prune(val) {
                        out.insert(k.clone(), kept);
                    }
                }
                if out.is_empty() {
                    None
                } else {
                    Some(Value::Object(out))
                }
            }
            Value::Array(arr) => {
                if arr.is_empty() {
                    None
                } else {
                    Some(Value::Array(arr.clone()))
                }
            }
            other => Some(other.clone()),
        }
    }
    prune(value).unwrap_or_else(|| serde_json::json!({}))
}

/// Compact 1-line-per-run aligned table for multi-run / glob `ml-exp status`.
pub fn compact_status_table(statuses: &[Value]) -> String {
    compact_status_table_with_options(statuses, false)
}

pub fn compact_status_table_with_options(statuses: &[Value], wide: bool) -> String {
    if statuses.is_empty() {
        return "No matching Runs.".into();
    }
    let headers = vec![
        "RUN".to_owned(),
        "STATE".to_owned(),
        "GPU".to_owned(),
        "STEP".to_owned(),
        "METRIC".to_owned(),
        "TIMING".to_owned(),
        "INVALID".to_owned(),
        "W&B".to_owned(),
        "MLFLOW".to_owned(),
    ];
    let raw_run_ids: Vec<String> = statuses
        .iter()
        .map(|val| text(get(val, "run_id"), "-"))
        .collect();
    let display_run_ids = smart_truncate_ids(&raw_run_ids, if wide { 0 } else { 36 });
    let mut rows = Vec::with_capacity(statuses.len());
    for (val, run_id) in statuses.iter().zip(display_run_ids) {
        let state = displayed_status(val, "UNKNOWN");
        let gpu = val
            .get("shape")
            .and_then(|s| s.get("gpus"))
            .and_then(Value::as_u64)
            .map(|g| {
                let alloc = val["shape"]["allocation"].as_str();
                match alloc {
                    Some(a) => format!("{g}({a})"),
                    None => g.to_string(),
                }
            })
            .unwrap_or_else(|| "-".into());
        let step = val
            .pointer("/model/step")
            .filter(|s| s.is_number())
            .map(Value::to_string)
            .unwrap_or_else(|| "-".into());
        let metric = val
            .pointer("/model/last_metric")
            .filter(|m| m.is_object() && m["name"].is_string())
            .map(|m| {
                truncate_cell(
                    &format!(
                        "{}={}",
                        m["name"].as_str().unwrap_or(""),
                        fmt_metric_number(&m["value"])
                    ),
                    24,
                )
            })
            .unwrap_or_else(|| "-".into());
        let timing = val
            .get("timing")
            .filter(|t| t.is_object())
            .map(|t| {
                let r = t.get("running_seconds").and_then(Value::as_u64);
                let rem = t.get("remaining_seconds").and_then(Value::as_u64);
                let q = t.get("queued_seconds").and_then(Value::as_u64);
                match (r, rem, q) {
                    (Some(ran), Some(left), _) => format!(
                        "{}/{} left",
                        format_duration_short(Some(ran)),
                        format_duration_short(Some(left))
                    ),
                    (Some(ran), None, _) => format_duration_short(Some(ran)),
                    (None, _, Some(queued)) => format!("q {}", format_duration_short(Some(queued))),
                    _ => "-".into(),
                }
            })
            .unwrap_or_else(|| "-".into());
        let tracking = &val["tracking"];
        let provider = |key: &str| {
            text(
                &tracking[key]["status"],
                tracking["status"].as_str().unwrap_or("-"),
            )
        };
        let warning = progress_warning(state, &val["metrics"]["progress"]);
        let state = warning.map_or_else(|| state.to_owned(), |w| format!("{state} WARNING: {w}"));
        rows.push(vec![
            run_id,
            state,
            gpu,
            step,
            metric,
            timing,
            text(&val["metrics"]["invalid"], "-"),
            provider("wandb"),
            provider("mlflow"),
        ]);
    }
    let mut table = fmt_table(&headers, &rows);
    for val in statuses {
        if let Some(code) = val["training"]["diagnostic"].as_str() {
            let reason = val["scheduler"]["reason"].as_str().unwrap_or("");
            use std::fmt::Write;
            let _ = write!(
                table,
                "\n{}  {code} {reason}",
                text(get(val, "run_id"), "-")
            );
        }
    }
    table
}

pub(super) fn shell_quote_arg(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@,+".contains(&b))
    {
        return arg.to_owned();
    }
    format!("'{}'", arg.replace('\'', "'\\''"))
}

pub(super) fn fmt_human_walltime(secs: u64) -> String {
    if secs == 0 {
        return "0s".into();
    }
    if secs % 3600 == 0 {
        format!("{}h", secs / 3600)
    } else if secs % 60 == 0 {
        format!("{}m", secs / 60)
    } else {
        format!("{secs}s")
    }
}

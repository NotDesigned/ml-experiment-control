//! Metric health, stalled progress and shared storage lines.
use super::*;

pub(super) fn periodic_lines(value: &Value) -> Vec<String> {
    value["periodic_eval"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|job| {
            format!(
                "Evaluation @ {}  {}  {}",
                job["step"],
                job["state"].as_str().unwrap_or("-"),
                job["run_id"].as_str().unwrap_or("-")
            )
        })
        .collect()
}

pub fn metrics_overview(view: &Value) -> String {
    let mut lines = vec![format!(
        "{}  {} series · value @ measured step",
        view["run_id"].as_str().unwrap_or("-"),
        view["total_series"]
    )];
    lines.extend(periodic_lines(view));
    if view["truncated"] == true {
        lines.push("Partial history · rankings cover received points only".into());
    }
    let txt = |v: &Value| v.as_str().unwrap_or("-").to_owned();
    let point = |v: &Value| {
        if v["step"].is_number() {
            format!("{} @ {}", fmt_metric_number(&v["value"]), v["step"])
        } else {
            "-".into()
        }
    };
    lines.push(format!(
        "{:<16} {:<36} {:>6}  {:<21} {:<21} {}",
        "GROUP", "METRIC", "POINTS", "LATEST", "BEST", "FINAL"
    ));
    let mut rows = Vec::new();
    let mut names = std::collections::BTreeMap::new();
    let series = view["series"].as_array().map_or(&[][..], Vec::as_slice);
    for s in series {
        *names.entry(txt(&s["context"]["name"])).or_insert(0usize) += 1;
    }
    for s in series {
        let mut name = txt(&s["context"]["name"]);
        if names[&name] > 1 {
            let ctx = &s["context"];
            let labels = ["unit", "dataset_id", "variant_id", "protocol_id"]
                .into_iter()
                .filter(|k| !ctx[*k].is_null())
                .map(|k| format!("{k}={}", ctx[k]))
                .collect::<Vec<_>>();
            name.push_str(&format!(" [{}]", labels.join(", ")));
        }
        let extra = if s["conflicts"].as_array().is_some_and(|a| !a.is_empty()) {
            format!("  conflicts {}", s["conflicts"])
        } else {
            String::new()
        };
        rows.push(format!(
            "{:<16} {:<36} {:>6}  {:<21} {:<21} {}{}",
            txt(&s["rule"]["group"]),
            name,
            s["points"].as_u64().unwrap_or(0),
            point(&s["latest"]),
            point(&s["best"]),
            point(&s["final"]),
            extra
        ));
    }
    rows.sort();
    if rows.len() < view["total_series"].as_u64().unwrap_or(0) as usize {
        lines.push(format!(
            "{} visible · use --details for all series",
            rows.len()
        ))
    }
    lines.extend(rows);
    if view["final_step"].is_null() {
        lines.push("Final is unset · use --final-step <checkpoint step> to select it.".into());
    }
    lines.join("\n")
}

/// Evaluation and checkpoint writes often pause metrics for a few minutes.
pub(super) const NO_PROGRESS_MINUTES: u64 = 15;

pub(super) fn progress_warning(state: &str, progress: &Value) -> Option<String> {
    if state != "RUNNING" {
        return None;
    }
    let mut parts = Vec::new();
    if let Some(minutes) = progress["no_progress_minutes"]
        .as_u64()
        .filter(|m| *m >= NO_PROGRESS_MINUTES)
    {
        parts.push(format!("no progress for {minutes} min"));
    }
    if progress["traceback_seen"] == true {
        parts.push("Traceback seen".to_owned());
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

pub(super) fn run_note(row: &Value, limit: usize) -> String {
    let note = truncate_cell(&text(get(row, "queue_reason"), "-"), limit);
    match progress_warning(
        row["state"].as_str().unwrap_or_default(),
        &row["metric_progress"],
    ) {
        Some(warning) => format!("{warning} · {note}"),
        None => note,
    }
}

pub(super) fn metric_health_lines(value: &Value) -> Vec<String> {
    let state = displayed_status(value, "UNKNOWN");
    let mut lines = Vec::new();
    let metrics = &value["metrics"];
    if let Some(warning) = progress_warning(state, &metrics["progress"]) {
        lines.push(format!("WARNING: {warning} (observed metrics and logs)"));
    }
    if let Some(count) = metrics["records"].as_u64() {
        let invalid = metrics["invalid"].as_u64().unwrap_or(0);
        let mut line = format!("Metrics: {count} records · {invalid} invalid");
        if metrics["latest_step"].is_number() {
            line.push_str(&format!(" · step {}", metrics["latest_step"]));
        }
        if let Some(at) = metrics["last_received_at"].as_str() {
            line.push_str(&format!(" · received {at}"));
        }
        lines.push(line);
        for issue in metrics["issues"].as_array().into_iter().flatten() {
            lines.push(format!(
                "  WARNING {}  {} (×{})",
                show(&issue["name"]),
                show(&issue["reason"]),
                show(&issue["count"])
            ));
            if issue["reason"] == "ML_EXP_SDK_REQUIRED" {
                lines.push("  Some records do not match the ml_exp SDK format.".into());
                lines.push(
                    "  Already using the SDK? Check whether an exporter overwrote $OUTPUT_DIR/metrics.jsonl. Save custom history as history.jsonl.".into(),
                );
                lines.push(
                    "  Otherwise, migrate training to import ml_exp and call ml_exp.log(). Run ml-exp update.".into(),
                );
            }
        }
    }
    let tracking = &value["tracking"];
    if let Some(status) = tracking["status"].as_str() {
        lines.push(format!("Tracking: {status}"));
    }
    for (key, label) in [("wandb", "W&B"), ("mlflow", "MLflow")] {
        let provider = &tracking[key];
        if let Some(status) = provider["status"].as_str() {
            let mut line = format!("{label}: {status}");
            if status != "SKIPPED_NO_METRICS" {
                if let (Some(done), Some(total)) =
                    (provider["confirmed"].as_u64(), provider["total"].as_u64())
                {
                    line.push_str(&format!("  {done}/{total} events"));
                }
            }
            if let Some(error) = provider["error"]
                .as_str()
                .or_else(|| provider["reason"].as_str())
            {
                line.push_str(&format!(" ({error})"));
            }
            if let Some(n) = provider["skipped_points"].as_u64().filter(|n| *n > 0) {
                line.push_str(&format!(
                    " · WARNING skipped {n} points {}",
                    provider["skipped_names"]
                ));
            }
            if provider["skipped_params"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
            {
                line.push_str(&format!(
                    " · WARNING skipped params {}",
                    provider["skipped_params"]
                ));
            }
            lines.push(line);
        }
    }
    lines
}

pub(super) fn shared_storage_label(doc: &Value) -> Option<String> {
    let storage = &doc["shared_storage"];
    let gib = storage["fs_avail_bytes"].as_u64()? as f64 / 1073741824.0;
    let inodes = storage["fs_avail_inodes"]
        .as_u64()
        .map_or_else(|| "unknown".to_string(), |n| n.to_string());
    let age = storage["age_seconds"].as_u64()?;
    Some(format!(
        "Shared free: {gib:.1} GiB · {inodes} inodes ({age}s ago)"
    ))
}

#[test]
fn shared_storage_visible_in_catalogue_and_capacity() {
    let doc = serde_json::json!({"executor_id":"cluster","status":"OK","data":{},"shared_storage":{"fs_avail_bytes":3221225472_u64,"fs_avail_inodes":7,"age_seconds":9}});
    for rendered in [
        backend_summary(&serde_json::json!({"executors":[doc]})),
        backend_summary(&doc),
        backend_multi_table(&[doc]),
    ] {
        assert!(rendered.contains("3.0 GiB"));
        assert!(rendered.contains("7 inodes"));
    }
}

pub(super) fn capacity_is_offline(doc: &Value) -> bool {
    let status = get(doc, "status").as_str().unwrap_or("");
    let avail = get(doc, "availability").as_str().unwrap_or("");
    let diag = get(doc, "diagnostic").as_str().unwrap_or("");
    let gw_status = doc
        .pointer("/gateway_health/status")
        .and_then(Value::as_str)
        .unwrap_or("");
    let agent_offline = doc.pointer("/data/agent/online").and_then(Value::as_bool) == Some(false);
    status == "OFFLINE"
        || avail == "offline"
        || gw_status == "OFFLINE"
        || agent_offline
        || matches!(diag, "BACKEND_OFFLINE" | "SCHEDULER_QUERY_UNAVAILABLE")
}

/// Human-readable summary for `ml-exp backend [executor]`.
pub fn backend_summary(value: &Value) -> String {
    backend_details(value, true)
}

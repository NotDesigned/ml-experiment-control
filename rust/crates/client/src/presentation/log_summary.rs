//! The structured log summary.
use super::*;

/// Structured + human digest of a Run's logs & metrics, pulling `Startup:` from
/// `head_logs_val` (so long runs never lose early config lines), prioritizing
/// north-star milestones (`preferred_metrics`, `val/loss`, `val/bpb`, `*_mean`),
/// and excluding cumulative token counters from `Recent(avg 3)`.
pub fn logs_summary_structured(
    run_id: &str,
    head_logs_val: Option<&Value>,
    logs_val: &Value,
    metrics_val: Option<&Value>,
    preferred_metrics: &[String],
) -> Value {
    if logs_val["availability"] == "NO_ATTEMPT" {
        let mut summary = logs_val.clone();
        summary["summary"] = Value::String(empty_logs_hint(logs_val, "both", None));
        return summary;
    }
    let extract_stream = |doc: &Value, name: &str| -> Vec<String> {
        doc["streams"][name]["lines"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(clean_log_line)
                    .filter(|l| !l.trim().is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };
    let stdout = extract_stream(logs_val, "stdout");
    let head_stdout = head_logs_val
        .map(|h| extract_stream(h, "stdout"))
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| stdout.clone());
    let stderr = extract_stream(logs_val, "stderr");

    fn compact_cluster_paths(raw: &str) -> String {
        let mut s = raw.trim().to_owned();
        for (marker, replacement) in [
            ("/code/", "<code/>"),
            ("/state/", "<state/>"),
            ("/outputs/", "<outputs/>"),
        ] {
            while let Some(pos) = s.find(marker) {
                let prefix = &s[..pos];
                let start = prefix
                    .rfind(|c: char| c.is_whitespace() || c == '=' || c == '\'' || c == '"')
                    .map(|idx| idx + 1)
                    .unwrap_or(0);
                if prefix[start..].starts_with("/mnt/")
                    || prefix[start..].starts_with("/datapool/")
                    || prefix[start..].contains("/ml-expd/")
                {
                    let mut next = String::with_capacity(s.len());
                    next.push_str(&s[..start]);
                    next.push_str(replacement);
                    next.push_str(&s[pos + marker.len()..]);
                    s = next;
                } else {
                    break;
                }
            }
        }
        s
    }

    fn is_counter_metric(low: &str) -> bool {
        low.ends_with("/tokens")
            || low.ends_with("_tokens")
            || low == "tokens"
            || low.ends_with("/count")
            || low.ends_with("_count")
            || low.ends_with("/samples")
            || low.ends_with("_samples")
            || low.ends_with("/bytes")
            || low.ends_with("_bytes")
            || low == "step"
            || low == "global_step"
    }

    let mut out_lines = vec![format!("Log Summary: {run_id}")];

    // 1. Config / startup lines from HEAD of stdout (never slid off by long runs)
    let is_config_line = |l: &str| {
        let low = l.to_ascii_lowercase();
        low.contains("param")
            || low.contains("world")
            || low.contains("config")
            || low.contains("lr=")
            || low.contains("warmup")
            || low.contains("accum")
            || low.contains("steps=")
            || low.contains("batch")
            || low.contains("model")
    };
    let mut cfg_lines: Vec<&str> = head_stdout
        .iter()
        .map(String::as_str)
        .filter(|l| is_config_line(l) && !l.starts_with("[pai] launching training"))
        .take(3)
        .collect();
    if cfg_lines.len() < 2 {
        for l in head_stdout.iter().map(String::as_str) {
            if cfg_lines.len() >= 3 {
                break;
            }
            if is_config_line(l) && !cfg_lines.contains(&l) {
                cfg_lines.push(l);
            }
        }
    }
    if cfg_lines.is_empty() {
        cfg_lines = head_stdout.iter().map(String::as_str).take(2).collect();
    }
    let startup_out: Vec<String> = cfg_lines
        .iter()
        .map(|l| truncate_cell(&compact_cluster_paths(l), 220))
        .collect();
    if !startup_out.is_empty() {
        out_lines.push("Startup:".into());
        for l in &startup_out {
            out_lines.push(format!("  {l}"));
        }
    }

    // 2. Structured metrics: priority-sorted val/eval milestones + step-sorted instantaneous perf
    let mut milestones_out: Vec<String> = Vec::new();
    let mut recent_avg_map = serde_json::Map::new();
    let mut emitted_milestones = false;
    let mut emitted_perf = false;
    if let Some(records) = metrics_val.and_then(|v| v["records"].as_array()) {
        let mut latest_by_name: std::collections::BTreeMap<String, (i64, String)> =
            std::collections::BTreeMap::new();
        let mut recent_perf: std::collections::BTreeMap<String, Vec<(i64, f64)>> =
            std::collections::BTreeMap::new();
        for (seq, rec) in records.iter().enumerate() {
            let Some(name) = rec.get("name").and_then(Value::as_str) else {
                continue;
            };
            let step = rec
                .get("step")
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                .unwrap_or(seq as i64);
            let val_str = fmt_metric_number(rec.get("value").unwrap_or(&Value::Null));
            let replace = latest_by_name
                .get(name)
                .is_none_or(|(prev_step, _)| step >= *prev_step);
            if replace {
                latest_by_name.insert(name.to_owned(), (step, val_str));
            }
            let low = name.to_ascii_lowercase();
            if !is_counter_metric(&low)
                && (low.contains("tok_s")
                    || low.contains("tok/s")
                    || low.contains("tokens_per_sec")
                    || low == "tps"
                    || low.contains("step_time")
                    || low.contains("peak_mem")
                    || low.contains("loss")
                    || low.contains("grad"))
                && !low.starts_with("val/")
                && !low.starts_with("eval/")
            {
                if let Some(f) = rec.get("value").and_then(Value::as_f64) {
                    recent_perf
                        .entry(name.to_owned())
                        .or_default()
                        .push((step, f));
                }
            }
        }
        let mut candidates: Vec<(u8, &String, &(i64, String))> = latest_by_name
            .iter()
            .filter(|(k, _)| {
                let low = k.to_ascii_lowercase();
                !is_counter_metric(&low)
                    && (preferred_metrics.iter().any(|p| p == *k)
                        || low.starts_with("val/")
                        || low.starts_with("eval/"))
            })
            .map(|(k, v)| {
                let low = k.to_ascii_lowercase();
                let rank = if preferred_metrics.iter().any(|p| p == k) {
                    0
                } else if matches!(
                    low.as_str(),
                    "eval/val_loss"
                        | "val/loss"
                        | "eval/loss"
                        | "eval/val_bpb"
                        | "val/bpb"
                        | "eval/bpb"
                        | "eval/val_ppl"
                        | "val/ppl"
                        | "eval/ppl"
                ) {
                    1
                } else if low.ends_with("_acc_mean")
                    || low.ends_with("_acc_avg")
                    || matches!(low.as_str(), "eval/acc" | "eval/f1" | "val/acc" | "val/f1")
                {
                    2
                } else if low.ends_with("_mean") || low.ends_with("_avg") {
                    3
                } else if low.starts_with("val/") {
                    4
                } else {
                    5
                };
                (rank, k, v)
            })
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        let val_items: Vec<String> = candidates
            .into_iter()
            .take(8)
            .map(|(_, k, (s, v))| format!("{k}={v} (@s={s})"))
            .collect();
        if !val_items.is_empty() {
            out_lines.push(format!("Milestones: {}", val_items.join(" · ")));
            milestones_out = val_items;
            emitted_milestones = true;
        }
        let mut perf_items: Vec<String> = Vec::new();
        for (k, mut pts) in recent_perf {
            if perf_items.len() >= 5 {
                break;
            }
            pts.sort_by_key(|(s, _)| *s);
            let tail = &pts[pts.len().saturating_sub(3)..];
            let avg = tail.iter().map(|(_, v)| *v).sum::<f64>() / tail.len().max(1) as f64;
            perf_items.push(format!("{k}={avg:.4}"));
            recent_avg_map.insert(k, json!((avg * 10000.0).round() / 10000.0));
        }
        if !perf_items.is_empty() {
            out_lines.push(format!("Recent(avg 3): {}", perf_items.join(" · ")));
            emitted_perf = true;
        }
    }

    // Fallback: parse space/pipe-separated `key=val` milestones & perf directly from stdout
    if !emitted_milestones || !emitted_perf {
        let mut parsed_milestones: Vec<String> = Vec::new();
        let mut parsed_perf: std::collections::BTreeMap<String, Vec<f64>> =
            std::collections::BTreeMap::new();
        for line in &stdout {
            let mut step_tok: Option<String> = None;
            let mut line_vals: Vec<String> = Vec::new();
            let tokens: Vec<&str> = line
                .split(|c: char| c.is_whitespace() || c == '|' || c == ',' || c == ';')
                .filter(|t| !t.is_empty())
                .collect();
            for (idx, tok) in tokens.iter().enumerate() {
                if let Some((k, v)) = tok.split_once('=') {
                    let key =
                        k.trim_matches(|c: char| c == '[' || c == ']' || c == '(' || c == ')');
                    let val = v.trim_matches(|c: char| c == ',' || c == ')' || c == ']');
                    if val.is_empty() {
                        continue;
                    }
                    let low_k = key.to_ascii_lowercase();
                    if matches!(low_k.as_str(), "step" | "global_step" | "iter") {
                        step_tok = Some(val.to_owned());
                    } else if !is_counter_metric(&low_k)
                        && (low_k.starts_with("val/")
                            || low_k.starts_with("eval/")
                            || low_k.starts_with("val_")
                            || low_k.starts_with("eval_")
                            || low_k == "ppl")
                    {
                        line_vals.push(format!("{key}={val}"));
                    } else if !emitted_perf
                        && !is_counter_metric(&low_k)
                        && (low_k.contains("tok/s")
                            || low_k.contains("tok_s")
                            || low_k.contains("tokens_per_sec")
                            || low_k == "tps"
                            || low_k.contains("step_time")
                            || low_k.contains("peak_mem")
                            || low_k.contains("grad_norm")
                            || low_k == "train/loss"
                            || low_k == "loss")
                    {
                        let numeric =
                            val.trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '/');
                        if let Ok(f) = numeric.parse::<f64>() {
                            parsed_perf.entry(key.to_owned()).or_default().push(f);
                        }
                    }
                } else if tok.eq_ignore_ascii_case("step") {
                    if let Some(next_tok) = tokens.get(idx + 1) {
                        if next_tok.chars().all(|c| c.is_ascii_digit()) {
                            step_tok = Some((*next_tok).to_owned());
                        }
                    }
                }
            }
            if !emitted_milestones && !line_vals.is_empty() {
                let label = match step_tok {
                    Some(s) => format!("s={s}: {}", line_vals.join(" ")),
                    None => line_vals.join(" "),
                };
                parsed_milestones.push(label);
            }
        }
        if !emitted_milestones && !parsed_milestones.is_empty() {
            let start = parsed_milestones.len().saturating_sub(4);
            out_lines.push("Milestones:".into());
            for m in &parsed_milestones[start..] {
                let c = truncate_cell(m, 200);
                out_lines.push(format!("  {c}"));
                milestones_out.push(c);
            }
        }
        if !emitted_perf && !parsed_perf.is_empty() {
            let mut perf_items: Vec<String> = Vec::new();
            for (k, vals) in parsed_perf.into_iter().take(5) {
                let tail: &[f64] = &vals[vals.len().saturating_sub(3)..];
                let avg = tail.iter().sum::<f64>() / tail.len().max(1) as f64;
                perf_items.push(format!("{k}={avg:.4}"));
                recent_avg_map.insert(k, json!((avg * 10000.0).round() / 10000.0));
            }
            out_lines.push(format!("Recent(avg 3): {}", perf_items.join(" · ")));
        }
    }

    // 3. Last 2 stdout lines
    let latest_stdout_out: Vec<String> = stdout[stdout.len().saturating_sub(2)..]
        .iter()
        .map(|l| truncate_cell(&compact_cluster_paths(l), 200))
        .collect();
    if !latest_stdout_out.is_empty() {
        out_lines.push("Latest stdout:".into());
        for l in &latest_stdout_out {
            out_lines.push(format!("  {l}"));
        }
    }

    // 4. Anomalies / collapsed stderr count
    let folded_err = fold_repeated_stderr(&stderr);
    let mut anomalies_out: Vec<String> = Vec::new();
    if let Some(msg) = format_launch_error(
        &logs_val["launch_error"],
        logs_val["launch_command"].as_str(),
    ) {
        anomalies_out.push(truncate_cell(&msg, 160));
    }
    anomalies_out.extend(
        stdout
            .iter()
            .chain(folded_err.iter())
            .map(String::as_str)
            .filter(|l| {
                let low = l.to_ascii_lowercase();
                low.contains("traceback")
                    || low.contains("out of memory")
                    || low.contains("cuda error")
                    || low.contains("nan")
                    || low.contains("runtimeerror")
            })
            .take(3)
            .map(|a| truncate_cell(a.trim(), 160)),
    );
    if !anomalies_out.is_empty() {
        out_lines.push("Alerts:".into());
        for a in &anomalies_out {
            out_lines.push(format!("  {a}"));
        }
    } else if !stderr.is_empty() {
        out_lines.push(format!(
            "Stderr: {} raw line(s) collapsed to {} unique warning(s)",
            stderr.len(),
            folded_err.len()
        ));
    }

    let summary_text = out_lines.join("\n");
    json!({
        "run_id": run_id,
        "startup": startup_out,
        "milestones": milestones_out,
        "recent_avg": Value::Object(recent_avg_map),
        "latest_stdout": latest_stdout_out,
        "alerts": anomalies_out,
        "stderr_raw_lines": stderr.len(),
        "stderr_unique_warnings": folded_err.len(),
        "summary": summary_text,
    })
}

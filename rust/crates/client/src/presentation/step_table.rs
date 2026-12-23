//! Metric comparison at chosen steps, and the displayed state.
use super::*;

/// Align structured metrics by step; when `exact_steps` is non-empty, outputs a
/// compact Markdown pipe table pinned to those milestone steps.
pub fn metrics_compare_at_steps(
    runs: &[(String, Value)],
    requested_keys: &[String],
    exact_steps: &[i64],
    max_rows: usize,
) -> String {
    use std::collections::BTreeMap;

    if runs.is_empty() {
        return "No Runs selected.".into();
    }
    let keys = resolve_compare_keys(runs, requested_keys);
    if keys.is_empty() {
        let names: Vec<&str> = runs.iter().map(|(r, _)| r.as_str()).collect();
        return format!("Runs: {} (no metric points recorded yet)", names.join(", "));
    }

    // step -> (run_idx, key_idx) -> formatted value
    let mut by_step: BTreeMap<i64, BTreeMap<(usize, usize), String>> = BTreeMap::new();
    let mut per_series: SeriesGrid = SeriesGrid::new();
    for (r_idx, (_, payload)) in runs.iter().enumerate() {
        let Some(records) = get(payload, "records").as_array() else {
            continue;
        };
        for (seq, rec) in records.iter().enumerate() {
            let Some(name) = rec.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(k_idx) = keys.iter().position(|k| k == name) else {
                continue;
            };
            let step = rec
                .get("step")
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
                .unwrap_or(seq as i64);
            let raw_val = rec.get("value").unwrap_or(&Value::Null);
            let val_str = fmt_metric_number(raw_val);
            by_step
                .entry(step)
                .or_default()
                .insert((r_idx, k_idx), val_str.clone());
            per_series
                .entry((r_idx, k_idx))
                .or_default()
                .insert(step, (raw_val.as_f64(), val_str));
        }
    }

    if by_step.is_empty() {
        return format!("No matching metric points for keys: {}", keys.join(", "));
    }

    // Strip shared run prefix (at `-`/`_` boundary) when comparing >= 2 long Run names
    // so headers stay compact and never collide after truncation.
    let shared_prefix = if runs.len() >= 2 {
        let first = runs[0].0.as_bytes();
        let mut common_len = first.len();
        for (name, _) in &runs[1..] {
            let bytes = name.as_bytes();
            common_len = common_len.min(bytes.len());
            for i in 0..common_len {
                if first[i] != bytes[i] {
                    common_len = i;
                    break;
                }
            }
        }
        let raw_prefix = &runs[0].0[..common_len];
        // Cut back to a `-` or `_` separator so suffixes remain readable words.
        let cut = raw_prefix.rfind(['-', '_']).map(|i| i + 1).unwrap_or(0);
        if cut >= 8 && runs.iter().all(|(n, _)| n.len() > cut) {
            &runs[0].0[..cut]
        } else {
            ""
        }
    } else {
        ""
    };
    fn short_run<'a>(name: &'a str, shared_prefix: &str) -> &'a str {
        name.strip_prefix(shared_prefix).unwrap_or(name)
    }

    let is_markdown = !exact_steps.is_empty();
    let mut headers = vec!["STEP".to_owned()];
    let mut header_notes: Vec<String> = Vec::new();
    if !shared_prefix.is_empty() {
        header_notes.push(format!("Runs prefix: {shared_prefix}*"));
    }
    if runs.len() == 1 {
        header_notes.push(format!("Run: {}", runs[0].0));
        for k in &keys {
            headers.push(if is_markdown {
                k.clone()
            } else {
                truncate_cell(k, 36)
            });
        }
    } else if keys.len() == 1 {
        header_notes.push(format!("Metric: {}", keys[0]));
        for (run_name, _) in runs {
            let label = short_run(run_name, shared_prefix);
            headers.push(if is_markdown {
                label.to_owned()
            } else {
                truncate_cell(label, 36)
            });
        }
    } else {
        for (run_name, _) in runs {
            let label = short_run(run_name, shared_prefix);
            for k in &keys {
                if is_markdown {
                    headers.push(format!("{label}:{k}"));
                } else {
                    // Never truncate the metric name; only shorten the run part if needed.
                    let run_part = truncate_cell(label, 24);
                    headers.push(format!("{run_part}:{k}"));
                }
            }
        }
    }
    let header_note = header_notes.join(" · ");

    type StepCells = BTreeMap<(usize, usize), String>;
    let selected: Vec<(i64, StepCells)> = if !exact_steps.is_empty() {
        exact_steps
            .iter()
            .copied()
            .map(|target| {
                let mut cells = StepCells::new();
                for r_idx in 0..runs.len() {
                    for k_idx in 0..keys.len() {
                        if let Some((obs_step, (_, val_str), is_exact)) = per_series
                            .get(&(r_idx, k_idx))
                            .and_then(|series| nearest_step_entry(series, target))
                        {
                            let cell = if is_exact {
                                val_str.clone()
                            } else {
                                format!("{val_str} (@{obs_step})")
                            };
                            cells.insert((r_idx, k_idx), cell);
                        }
                    }
                }
                (target, cells)
            })
            .collect()
    } else {
        let all_steps: Vec<_> = by_step.into_iter().collect();
        let start = all_steps.len().saturating_sub(max_rows.max(1));
        all_steps[start..].to_vec()
    };
    let mut rows = Vec::new();
    for (step, cells_map) in &selected {
        let mut row = vec![step.to_string()];
        for r_idx in 0..runs.len() {
            for k_idx in 0..keys.len() {
                row.push(
                    cells_map
                        .get(&(r_idx, k_idx))
                        .cloned()
                        .unwrap_or_else(|| "-".into()),
                );
            }
        }
        rows.push(row);
    }

    if !exact_steps.is_empty() {
        let mut md = Vec::with_capacity(rows.len() + 3);
        if !header_note.is_empty() {
            md.push(header_note);
        }
        md.push(format!("| {} |", headers.join(" | ")));
        md.push(format!(
            "| {} |",
            headers
                .iter()
                .map(|_| "---")
                .collect::<Vec<_>>()
                .join(" | ")
        ));
        for row in rows {
            md.push(format!("| {} |", row.join(" | ")));
        }
        return md.join("\n");
    }

    if header_note.is_empty() {
        fmt_table(&headers, &rows)
    } else {
        format!("{header_note}\n{}", fmt_table(&headers, &rows))
    }
}

pub(super) fn displayed_status<'a>(value: &'a Value, fallback: &'static str) -> &'a str {
    let scheduler = &value["scheduler"];
    let raw = value["run_state"].as_str().unwrap_or_else(|| {
        if value["training"]["diagnostic"] == "SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT" {
            "UNVERIFIED"
        } else {
            scheduler["state"].as_str().unwrap_or(fallback)
        }
    });
    let native = scheduler["native_state"].as_str().unwrap_or_default();
    let model = &value["model"];
    let metrics = !model["step"].is_null() || model["last_metric"]["name"].is_string();
    let phase = value["worker_phase"]["phase"].as_str();
    let worker = phase.or_else(|| value["worker"]["state"].as_str());
    let live = metrics || matches!(worker, Some("STARTED" | "RUNNING" | "FINISHED"));
    let stopping = matches!(native, "Stopping" | "Terminating" | "Cancelling");
    match raw {
        "RUNNING" | "UNKNOWN" | "" if stopping => "STOPPING",
        "STARTING" | "QUEUED" if live => "RUNNING",
        _ => raw,
    }
}

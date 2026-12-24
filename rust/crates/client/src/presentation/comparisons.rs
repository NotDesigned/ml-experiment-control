//! Active Runs and metric comparison by step.
use super::*;

pub fn run_list_with_options(value: &Value, hide_unsubmitted: bool, wide: bool) -> String {
    let project = text(get(value, "project"), "unknown");
    let group_filter = get(value, "group").as_str().filter(|s| !s.is_empty());
    let scope_label = match group_filter {
        Some(g) => format!("Project: {project} · Group: {g}"),
        None => format!("Project: {project}"),
    };
    let total = get(value, "total_matched").as_u64().unwrap_or(0);
    let Some(all_rows) = get(value, "runs").as_array() else {
        return format!("{scope_label} (0 runs)");
    };
    let hidden_unsubmitted = if hide_unsubmitted {
        all_rows
            .iter()
            .filter(|r| get(r, "state").as_str() == Some("NOT_SUBMITTED"))
            .count()
    } else {
        0
    };
    let rows: Vec<&Value> = all_rows
        .iter()
        .filter(|r| !hide_unsubmitted || get(r, "state").as_str() != Some("NOT_SUBMITTED"))
        .collect();
    if rows.is_empty() {
        return if hidden_unsubmitted > 0 {
            format!(
                "{scope_label} (0 submitted runs; {hidden_unsubmitted} NOT_SUBMITTED hidden, pass --all)"
            )
        } else {
            format!("{scope_label} (0 matching runs)")
        };
    }
    let custom_cols: Vec<String> = get(value, "metric_columns")
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let show_group_col = group_filter.is_none()
        && rows
            .iter()
            .any(|r| get(r, "group").as_str().is_some_and(|g| !g.is_empty()));

    let mut header = if hidden_unsubmitted > 0 {
        format!(
            "{scope_label} (showing {} of {total}; {hidden_unsubmitted} NOT_SUBMITTED hidden, pass --all)",
            rows.len()
        )
    } else {
        format!("{scope_label} (showing {} of {total})", rows.len())
    };
    let mut headers = vec!["RUN".to_owned()];
    if show_group_col {
        headers.push("GROUP".to_owned());
    }
    headers.push("STATE".to_owned());
    headers.push("GPUS(ALLOC)".to_owned());
    if custom_cols.is_empty() {
        headers.push("STEP / LATEST_METRIC".into());
    } else {
        headers.push("STEP".into());
        for col in &custom_cols {
            headers.push(truncate_cell(col, if wide { 0 } else { 24 }));
        }
    }
    headers.push("ELAPSED".into());
    headers.push("QUEUE / NOTE".into());

    let raw_run_ids: Vec<String> = rows
        .iter()
        .map(|row| text(get(row, "run_id"), "-"))
        .collect();
    let display_run_ids = smart_truncate_ids(&raw_run_ids, if wide { 0 } else { 38 });

    let mut table: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    for (row, run_id) in rows.into_iter().zip(display_run_ids) {
        let state = text(get(row, "state"), "UNKNOWN");
        let gpus = match (get(row, "gpus").as_u64(), get(row, "allocation").as_str()) {
            (Some(g), Some(alloc)) => format!("{g}({alloc})"),
            (Some(g), None) => g.to_string(),
            _ => text(get(row, "executor"), "-"),
        };
        let mut cells = vec![run_id];
        if show_group_col {
            cells.push(truncate_cell(
                &text(get(row, "group"), "-"),
                if wide { 0 } else { 20 },
            ));
        }
        cells.push(state);
        cells.push(gpus);
        if custom_cols.is_empty() {
            cells.push(format_progress_metric_cell(
                row,
                if wide { 120 } else { 34 },
            ));
        } else {
            let step = get(row, "step")
                .as_i64()
                .map(|s| s.to_string())
                .or_else(|| get(row, "step").as_u64().map(|s| s.to_string()))
                .unwrap_or_else(|| "-".into());
            cells.push(step);
            let metrics_obj = get(row, "metrics");
            for col in &custom_cols {
                let v = metrics_obj.get(col.as_str()).unwrap_or(&Value::Null);
                cells.push(if v.is_null() {
                    "-".into()
                } else {
                    fmt_metric_number(v)
                });
            }
        }
        cells.push(format_duration_short(get(row, "elapsed_seconds").as_u64()));
        cells.push(run_note(row, if wide { 0 } else { 32 }));
        table.push(cells);
    }
    header.push('\n');
    header.push_str(&fmt_table(&headers, &table));
    header
}

/// Cross-project active Runs table + resource/quota summary for `ml-exp ps` and `list/status -A`.
pub fn active_runs(value: &Value) -> String {
    active_runs_with_options(value, false)
}

pub fn active_runs_with_options(value: &Value, wide: bool) -> String {
    let total = get(value, "total_matched").as_u64().unwrap_or(0);
    let scanned = get(value, "projects_scanned").as_u64().unwrap_or(0);
    let group_filter = get(value, "group").as_str().filter(|s| !s.is_empty());
    let exec_filter = get(value, "executor").as_str().filter(|s| !s.is_empty());
    let mut filter_parts = Vec::new();
    if let Some(g) = group_filter {
        filter_parts.push(format!("group={g}"));
    }
    if let Some(e) = exec_filter {
        filter_parts.push(format!("executor={e}"));
    }
    let filter_suffix = if filter_parts.is_empty() {
        String::new()
    } else {
        format!(" [{}]", filter_parts.join(", "))
    };
    let rows = get(value, "runs")
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if rows.is_empty() {
        return format!("No active Runs across {scanned} project(s){filter_suffix}.");
    }
    let show_group_col = rows
        .iter()
        .any(|r| get(r, "group").as_str().is_some_and(|g| !g.is_empty()));
    let mut headers = vec!["PROJECT".to_owned(), "RUN".to_owned()];
    if show_group_col {
        headers.push("GROUP".to_owned());
    }
    headers.extend([
        "STATE".to_owned(),
        "EXECUTOR".to_owned(),
        "GPUS(ALLOC)".to_owned(),
        "STEP / LATEST_METRIC".to_owned(),
        "ELAPSED".to_owned(),
        "NOTE".to_owned(),
    ]);
    let raw_run_ids: Vec<String> = rows
        .iter()
        .map(|row| text(get(row, "run_id"), "-"))
        .collect();
    let display_run_ids = smart_truncate_ids(&raw_run_ids, if wide { 0 } else { 36 });

    let mut table: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    for (row, run_id) in rows.iter().zip(display_run_ids) {
        let proj = truncate_cell(&text(get(row, "project"), "-"), if wide { 0 } else { 24 });
        let state = text(get(row, "state"), "UNKNOWN");
        let exec = truncate_cell(&text(get(row, "executor"), "-"), if wide { 0 } else { 16 });
        let gpus = match (get(row, "gpus").as_u64(), get(row, "allocation").as_str()) {
            (Some(g), Some(alloc)) => format!("{g}({alloc})"),
            (Some(g), None) => g.to_string(),
            _ => "-".into(),
        };
        let metric_col = format_progress_metric_cell(row, if wide { 120 } else { 32 });
        let elapsed = format_duration_short(get(row, "elapsed_seconds").as_u64());
        let note = run_note(row, if wide { 0 } else { 26 });
        let mut cells = vec![proj, run_id];
        if show_group_col {
            cells.push(truncate_cell(
                &text(get(row, "group"), "-"),
                if wide { 0 } else { 18 },
            ));
        }
        cells.extend([state, exec, gpus, metric_col, elapsed, note]);
        table.push(cells);
    }

    let mut out = format!(
        "Active Runs across {scanned} project(s) (showing {} of {total}){filter_suffix}\n",
        rows.len()
    );
    out.push_str(&fmt_table(&headers, &table));

    if let Some(by_exec) = value
        .pointer("/summary/by_executor")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
    {
        let mut parts = Vec::new();
        for (exec, info) in by_exec {
            let gpus = info["gpus"].as_u64().unwrap_or(0);
            let runs_n = info["runs"].as_u64().unwrap_or(0);
            let unit = if exec.contains("ascend") { "npu" } else { "g" };
            let alloc_detail = info["by_allocation"]
                .as_object()
                .map(|m| {
                    m.iter()
                        .map(|(k, v)| format!("{} {k}", v.as_u64().unwrap_or(0)))
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            if gpus > 0 && !alloc_detail.is_empty() {
                parts.push(format!("{exec}: {gpus}{unit} ({alloc_detail})"));
            } else {
                parts.push(format!("{exec}: {runs_n} run(s)"));
            }
        }
        out.push_str(&format!(
            "\nResources: {} · total {total} run(s)",
            parts.join(" · ")
        ));
    }
    out
}

/// Align structured metric records across one or more Runs by `step`.
pub fn metrics_compare(
    runs: &[(String, Value)],
    requested_keys: &[String],
    max_rows: usize,
) -> String {
    metrics_compare_at_steps(runs, requested_keys, &[], max_rows)
}

pub(super) fn resolve_compare_keys(
    runs: &[(String, Value)],
    requested_keys: &[String],
) -> Vec<String> {
    use std::collections::BTreeSet;
    if !requested_keys.is_empty() {
        return requested_keys.to_vec();
    }
    let mut discovered = BTreeSet::new();
    for (_, payload) in runs {
        if let Some(records) = get(payload, "records").as_array() {
            for rec in records {
                if let Some(name) = rec.get("name").and_then(Value::as_str) {
                    discovered.insert(name.to_owned());
                }
            }
        }
    }
    if runs.len() >= 2 {
        let val_or_eval: Vec<String> = discovered
            .iter()
            .filter(|k| {
                let low = k.to_ascii_lowercase();
                low.starts_with("val/") || low.starts_with("eval/")
            })
            .take(6)
            .cloned()
            .collect();
        if !val_or_eval.is_empty() {
            return val_or_eval;
        }
    }
    discovered.into_iter().take(6).collect()
}

pub(super) type StepPoint = (Option<f64>, String);

pub(super) type StepSeries = std::collections::BTreeMap<i64, StepPoint>;

pub(super) type SeriesGrid = std::collections::BTreeMap<(usize, usize), StepSeries>;

pub(super) fn nearest_step_entry(
    series: &StepSeries,
    target: i64,
) -> Option<(i64, &StepPoint, bool)> {
    if let Some(exact) = series.get(&target) {
        return Some((target, exact, true));
    }
    let tolerance = (target.abs() / 20).clamp(5, 100);
    let before = series.range(..=target).next_back();
    let after = series.range(target..).next();
    let best = match (before, after) {
        (Some((sb, vb)), Some((sa, va))) => {
            if (target - *sb).abs() <= (*sa - target).abs() {
                (*sb, vb)
            } else {
                (*sa, va)
            }
        }
        (Some((sb, vb)), None) => (*sb, vb),
        (None, Some((sa, va))) => (*sa, va),
        (None, None) => return None,
    };
    if (best.0 - target).abs() <= tolerance {
        Some((best.0, best.1, false))
    } else {
        None
    }
}

/// Every point of the wanted keys, by Run and key, then by step.
pub(super) fn series_grid(runs: &[(String, Value)], keys: &[String]) -> SeriesGrid {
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
            let num = raw_val.as_f64();
            let val_str = fmt_metric_number(raw_val);
            per_series
                .entry((r_idx, k_idx))
                .or_default()
                .insert(step, (num, val_str));
        }
    }
    per_series
}

/// Structured JSON matrix for `ml-exp compare --at-steps 500,1000,2000 --json`.
pub fn metrics_compare_at_steps_json(
    runs: &[(String, Value)],
    requested_keys: &[String],
    exact_steps: &[i64],
) -> Value {
    let keys = resolve_compare_keys(runs, requested_keys);
    let per_series = series_grid(runs, &keys);

    let run_names: Vec<String> = runs.iter().map(|(r, _)| r.clone()).collect();
    let mut rows_out = Vec::with_capacity(exact_steps.len());
    for &target in exact_steps {
        let mut values_by_run = serde_json::Map::new();
        let mut observed_by_run = serde_json::Map::new();
        for (r_idx, (run_name, _)) in runs.iter().enumerate() {
            let mut m_vals = serde_json::Map::new();
            let mut m_steps = serde_json::Map::new();
            for (k_idx, key) in keys.iter().enumerate() {
                if let Some((obs_step, (num, txt), _)) = per_series
                    .get(&(r_idx, k_idx))
                    .and_then(|series| nearest_step_entry(series, target))
                {
                    m_vals.insert(
                        key.clone(),
                        num.map(|f| json!(f)).unwrap_or_else(|| json!(txt)),
                    );
                    m_steps.insert(key.clone(), json!(obs_step));
                    continue;
                }
                m_vals.insert(key.clone(), Value::Null);
                m_steps.insert(key.clone(), Value::Null);
            }
            values_by_run.insert(run_name.clone(), Value::Object(m_vals));
            observed_by_run.insert(run_name.clone(), Value::Object(m_steps));
        }
        rows_out.push(json!({
            "step": target,
            "values": values_by_run,
            "observed_steps": observed_by_run,
        }));
    }

    json!({
        "runs": run_names,
        "metrics": keys,
        "steps": exact_steps,
        "rows": rows_out,
    })
}

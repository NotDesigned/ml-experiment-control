//! Dataset, Runtime, update, preflight and wait summaries.
use super::*;

pub fn dataset_list(value: &Value) -> String {
    let project = text(get(value, "project"), "unknown");
    let executor = text(get(value, "executor"), "-");
    let reverse_aliases: std::collections::BTreeMap<String, Vec<String>> = {
        let mut m: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        if let Some(obj) = get(value, "aliases").as_object() {
            for (alias, asset_val) in obj {
                if let Some(asset) = asset_val.as_str() {
                    m.entry(asset.to_owned())
                        .or_default()
                        .push(format!("@{alias}"));
                }
            }
        }
        m
    };
    let rows_arr = get(value, "datasets")
        .as_array()
        .or_else(|| get(value, "assets").as_array());
    let Some(items) = rows_arr else {
        return format!("Project: {project} · Executor: {executor} (0 datasets)");
    };
    if items.is_empty() {
        return format!("Project: {project} · Executor: {executor} (0 datasets)");
    }
    let headers = vec![
        "ALIAS".to_owned(),
        "ASSET_ID".to_owned(),
        "STATUS".to_owned(),
        "SIZE".to_owned(),
        "FILES".to_owned(),
    ];
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
        let asset = text(get(item, "asset_id"), "-");
        let alias_str = reverse_aliases
            .get(&asset)
            .map(|v| v.join(","))
            .unwrap_or_else(|| "-".into());
        let status = text(
            first(&[get(item, "status"), get(item, "delivery_status")]),
            "READY",
        );
        let size_val = first(&[
            get(item, "archive_bytes"),
            get(object(get(item, "definition")), "archive_bytes"),
        ]);
        let size = bytes(size_val).unwrap_or_else(|_| "-".into());
        let files = get(item, "file_count")
            .as_u64()
            .or_else(|| {
                get(object(get(item, "definition")), "files")
                    .as_array()
                    .map(|a| a.len() as u64)
            })
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".into());
        rows.push(vec![
            // Keep both forms of --data copyable while sanitizing terminal text.
            truncate_cell(&alias_str, 0),
            truncate_cell(&asset, 0),
            status,
            size,
            files,
        ]);
    }
    format!(
        "Project: {project} · Executor: {executor} ({} dataset(s))\n{}",
        items.len(),
        fmt_table(&headers, &rows)
    )
}

pub fn dataset_upload(value: &Value) -> String {
    let asset = text(get(value, "asset_id"), "unknown");
    let status = text(get(value, "status"), "UPLOADED");
    if let Some(alias) = get(value, "alias").as_str() {
        format!("Dataset {status}: {asset} (bound as @{alias} — use `--data name=@{alias}`)")
    } else {
        format!("Dataset {status}: {asset}")
    }
}

pub fn runtime_view(value: &Value) -> String {
    if let Some(lines) = get(value, "lines").as_array() {
        let body: Vec<String> = lines
            .iter()
            .filter_map(Value::as_str)
            .map(clean_log_line)
            .collect();
        if !body.is_empty() {
            return body.join("\n");
        }
    }
    if let Some(items) = get(value, "runtimes")
        .as_array()
        .or_else(|| value.as_array())
    {
        if items.is_empty() {
            return "0 runtime environments recorded.".into();
        }
        let headers = vec![
            "RUNTIME_ID".to_owned(),
            "STATUS".to_owned(),
            "EXECUTOR".to_owned(),
            "DOCKERFILE".to_owned(),
        ];
        let mut rows = Vec::new();
        for item in items {
            let id = truncate_cell(&text(get(item, "runtime_id"), "-"), 28);
            let status = text(get(item, "status"), "-");
            let def = object(get(item, "definition"));
            let ex = text(first(&[get(item, "executor"), get(def, "executor")]), "-");
            let df = text(
                first(&[get(item, "dockerfile"), get(def, "dockerfile")]),
                "Dockerfile",
            );
            rows.push(vec![id, status, ex, df]);
        }
        return fmt_table(&headers, &rows);
    }
    let id = text(get(value, "runtime_id"), "unknown");
    let status = text(get(value, "status"), "UNKNOWN");
    if value["image_reused"] == true {
        return format!("Runtime: {id} ({status}, verified PAI image reused)");
    }
    format!("Runtime: {id} ({status})")
}

pub fn update_summary(value: &Value) -> String {
    let ver = text(get(value, "version"), "unknown");
    let target = text(get(value, "target"), "");
    if get(value, "installed") == true {
        format!("Updated ml-exp to v{ver} ({target}).")
    } else if get(value, "up_to_date") == true
        || (!ver.is_empty() && ver == env!("CARGO_PKG_VERSION"))
    {
        format!("ml-exp is up to date (v{ver}, {target}).")
    } else {
        format!("Latest available release: v{ver} ({target}) — run `ml-exp update` to install.")
    }
}

/// Format an archive file listing (`ml-exp cat <RUN>` / `ml-exp state ls <RUN>`),
/// collapsing noisy cache trees (`cache/triton/*`, `__pycache__/*`, `wandb/*`) into
/// single summary lines unless `show_all` is true.
pub fn archive_file_list(project: &str, run: &str, listed: &Value, show_all: bool) -> String {
    fn noise_group(path: &str) -> Option<String> {
        let trimmed = path.trim_start_matches("./").trim_start_matches('/');
        let mut parts = trimmed.split('/');
        let first = parts.next()?;
        let second = parts.next();
        let is_noise = matches!(
            first,
            "cache" | ".cache" | "triton" | ".triton" | "__pycache__" | "wandb" | "tmp" | ".tmp"
        ) || second
            .is_some_and(|s| matches!(s, "triton" | ".triton" | "__pycache__"));
        if !is_noise {
            return None;
        }
        match second {
            Some(s) if parts.next().is_some() => Some(format!("{first}/{s}/")),
            _ => Some(format!("{first}/")),
        }
    }
    fn fmt_bytes(b: u64) -> String {
        if b >= 1024 * 1024 {
            format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0))
        } else if b >= 1024 {
            format!("{:.1} KiB", b as f64 / 1024.0)
        } else {
            format!("{b} B")
        }
    }

    let mut lines = vec![format!("Files in {project}/{run}:")];
    let Some(files) = listed["files"].as_array() else {
        lines.push("  (no files)".into());
        return lines.join("\n");
    };
    if files.is_empty() {
        lines.push("  (no files)".into());
        return lines.join("\n");
    }

    let mut collapsed: std::collections::BTreeMap<String, (usize, u64)> =
        std::collections::BTreeMap::new();
    let mut kept: Vec<(&str, u64)> = Vec::new();
    for f in files {
        let p = f["path"].as_str().unwrap_or("-");
        let bytes = f["bytes"].as_u64().unwrap_or(0);
        if !show_all {
            if let Some(group) = noise_group(p) {
                let entry = collapsed.entry(group).or_insert((0, 0));
                entry.0 += 1;
                entry.1 = entry.1.saturating_add(bytes);
                continue;
            }
        }
        kept.push((p, bytes));
    }

    for (p, bytes) in &kept {
        lines.push(format!("  {p:<48} {:>10}", fmt_bytes(*bytes)));
    }
    for (group, (count, total_bytes)) in &collapsed {
        lines.push(format!(
            "  {group:<48} ({count} files, {} — pass --all to expand)",
            fmt_bytes(*total_bytes)
        ));
    }
    lines.join("\n")
}

pub fn preflight_summary(value: &Value) -> String {
    let mut lines = vec![format!(
        "Preflight: {} ({}/{})",
        text(get(value, "preflight"), "OK"),
        text(get(value, "project"), "-"),
        text(get(value, "run_id"), "-")
    )];
    if let Some(hint) = value["metrics_hint"].as_str() {
        lines.push(hint.to_owned());
    }
    let gpus = get(value, "gpus").as_u64().unwrap_or(0);
    let cpus = get(value, "cpus").as_u64().unwrap_or(0);
    let mem = get(value, "memory_gb").as_u64().unwrap_or(0);
    let wall = format_duration_short(get(value, "walltime_seconds").as_u64());
    let alloc = get(value, "allocation")
        .as_str()
        .map(|a| format!(" · allocation {a}"))
        .unwrap_or_default();
    lines.push(format!(
        "Executor: {} ({gpus} GPU, {cpus} CPU, {mem} GiB, time {wall}{alloc})",
        text(get(value, "executor"), "-")
    ));
    if let Some(img) = get(value, "base_image").as_str() {
        if get(value, "dockerfile").is_null() {
            lines.push(format!("Image: prebuilt ({img})"));
        } else {
            lines.push(format!(
                "Image: {} (base {img})",
                text(get(value, "dockerfile"), "Dockerfile")
            ));
        }
    }
    if let Some(data) = get(value, "data").as_array().filter(|a| !a.is_empty()) {
        let names: Vec<String> = data
            .iter()
            .filter_map(|d| {
                Some(format!(
                    "{}={}",
                    d["name"].as_str()?,
                    d["asset_id"].as_str()?
                ))
            })
            .collect();
        if !names.is_empty() {
            lines.push(format!("Data: {}", names.join(", ")));
        }
    }
    if let Some(shared) = get(value, "shared_datasets")
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let items: Vec<String> = shared
            .iter()
            .filter_map(|d| {
                let name = d["name"].as_str()?;
                if d["available"] == true {
                    Some(format!(
                        "{name}={} -> ./data/{name} (OK)",
                        d["path"].as_str().unwrap_or("-")
                    ))
                } else {
                    Some(format!("{name} (MISSING)"))
                }
            })
            .collect();
        if !items.is_empty() {
            lines.push(format!("Shared Data: {}", items.join(", ")));
        }
    }
    if let Some(rf) = get(value, "resume_from").as_object() {
        let run_id = rf.get("run_id").and_then(Value::as_str).unwrap_or("-");
        let cid = rf
            .get("checkpoint_id")
            .and_then(Value::as_str)
            .unwrap_or("-");
        let short_cid = if cid.len() > 24 {
            format!("{}…", &cid[..24])
        } else {
            cid.to_owned()
        };
        let step_part = rf
            .get("step")
            .and_then(Value::as_u64)
            .map(|s| format!("step {s}, "))
            .unwrap_or_default();
        let cross = rf
            .get("cross_executor")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let src = rf
            .get("source_executor")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let dst = rf
            .get("target_executor")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let oss = rf
            .get("oss_archived")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mode = if cross {
            if oss {
                format!("cross-executor {src} -> {dst} via OSS archive: OK")
            } else {
                format!("cross-executor {src} -> {dst}: NOT archived in OSS")
            }
        } else if oss {
            format!("same-executor {dst}, OSS archived: yes")
        } else {
            format!("same-executor {dst}, local storage")
        };
        lines.push(format!("Resume: {run_id}:{short_cid} ({step_part}{mode})"));
    }
    if let Some(cmd) = get(value, "resolved_command")
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let argv: Vec<&str> = cmd.iter().filter_map(Value::as_str).collect();
        if !argv.is_empty() {
            lines.push(format!("Command: {}", argv.join(" ")));
        }
    }
    if let Some(expanded) = get(value, "expanded_runs")
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let runs: Vec<&str> = expanded.iter().filter_map(Value::as_str).collect();
        let delivery = get(value, "seed_delivery")
            .as_str()
            .map(|d| format!(" ({d})"))
            .unwrap_or_default();
        lines.push(format!("Expanded Runs: {}{delivery}", runs.join(", ")));
    }
    if let Some(message) = get(value, "backfill_hint").as_str() {
        lines.push(message.to_owned());
    }
    if let Some(warnings) = get(value, "warnings").as_array().filter(|a| !a.is_empty()) {
        for w in warnings {
            if let Some(msg) = w.as_str() {
                lines.push(format!("Warning: {msg}"));
            }
        }
    }
    if let Some(backend) = value.get("backend").filter(|v| v.is_object()) {
        lines.push(backend_details(
            backend,
            !value["backfill_hint"].is_string(),
        ));
    }
    lines.join("\n")
}

pub fn wait_summary(value: &Value) -> String {
    let status = text(get(value, "status"), "UNKNOWN");
    let until = text(get(value, "until"), "terminal");
    let elapsed = format_duration_short(get(value, "elapsed_seconds").as_u64());
    let mut lines = vec![format!("Wait: {status} (until {until}, elapsed {elapsed})")];
    if let Some(runs) = get(value, "runs").as_array() {
        for r in runs {
            let run_id = text(get(r, "run_id"), "-");
            let state = text(get(r, "state"), "UNKNOWN");
            let outcome = text(get(r, "outcome"), "-");
            let step = get(r, "step")
                .as_i64()
                .map(|s| format!(" · step {s}"))
                .unwrap_or_default();
            lines.push(format!("  {run_id}: {outcome} ({state}{step})"));
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod dataset_list_tests {
    #[test]
    fn listed_dataset_can_be_copied_into_submit() {
        let asset = format!("asset.{}", "a".repeat(64));
        let alias = "training-snapshot-version-42";
        let value = serde_json::json!({
            "project": "demo", "executor": "compute",
            "aliases": {(alias): asset},
            "datasets": [{"asset_id": asset, "status": "READY", "archive_bytes": 512, "file_count": 1}]
        });
        let output = super::dataset_list(&value);
        let mut cells = output.lines().next_back().unwrap().split_whitespace();
        let displayed_alias = cells.next().unwrap();
        let displayed_asset = cells.next().unwrap();
        let binding = crate::submit::parse_data(&format!("train={displayed_asset}")).unwrap();
        crate::datasets::validate_submit_dataset_rows(
            &[binding],
            value["datasets"].as_array().unwrap(),
        )
        .unwrap();
        assert_eq!(displayed_alias, format!("@{alias}"));
    }
}

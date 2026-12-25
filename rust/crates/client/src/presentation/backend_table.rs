//! The table of several backends and shared datasets.
use super::{compact_status::shell_quote_arg, *};

/// Format compact `STEP / LATEST_METRIC` cell for `list` and `ps`, appending
/// `/total_steps (pct%, ~ETA)` and `tok/s` when available on active Runs.
pub(super) fn format_progress_metric_cell(row: &Value, max_width: usize) -> String {
    let step_num = get(row, "step").as_u64().or_else(|| {
        get(row, "step")
            .as_i64()
            .filter(|&s| s >= 0)
            .map(|s| s as u64)
    });
    let total_steps = get(row, "total_steps").as_u64().filter(|&t| t > 0);
    let elapsed = get(row, "elapsed_seconds").as_u64();
    let is_active = matches!(
        get(row, "state").as_str().unwrap_or(""),
        "RUNNING" | "STARTING" | "QUEUED" | "BUILDING" | "PREPARING_IMAGE" | "AWAITING_SUBMISSION"
    );
    let step_part = match (step_num, total_steps) {
        (Some(s), Some(tot)) if tot >= s => {
            let pct = (s.saturating_mul(100)) / tot;
            let eta = if is_active && s > 0 && tot > s {
                elapsed.filter(|&e| e >= 60).map(|e| {
                    let rem = (e as f64) * ((tot - s) as f64) / (s as f64);
                    format!(" ~{}", format_duration_short(Some(rem as u64)))
                })
            } else {
                None
            };
            format!("s={s}/{tot}({pct}%{})", eta.unwrap_or_default())
        }
        (Some(s), _) => format!("s={s}"),
        (None, _) => String::new(),
    };
    let tps_part = if is_active {
        get(row, "tok_per_sec")
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|tps| {
                if tps >= 1_000_000.0 {
                    format!("{:.2}M/s", tps / 1_000_000.0)
                } else if tps >= 1_000.0 {
                    format!("{:.0}k/s", tps / 1_000.0)
                } else {
                    format!("{:.0}/s", tps)
                }
            })
    } else {
        None
    };
    let m = get(row, "latest_metric");
    let m_str = if m.is_object() && m["name"].is_string() {
        let name = text(&m["name"], "");
        let val = fmt_metric_number(&m["value"]);
        Some(format!("{name}={val}"))
    } else {
        None
    };
    let mut parts = Vec::new();
    if !step_part.is_empty() {
        parts.push(step_part);
    }
    if let Some(tps) = tps_part {
        parts.push(tps);
    } else if let Some(ms) = m_str {
        parts.push(ms);
    }
    if parts.is_empty() {
        "-".into()
    } else {
        truncate_cell(&parts.join(" "), max_width)
    }
}

/// Compact multi-executor capacity table for `ml-exp backend [--refresh] e1 e2 e3 ...`.
pub fn backend_multi_table(results: &[Value]) -> String {
    let headers = vec![
        "EXECUTOR".to_owned(),
        "GPUS(FREE/TOT)".to_owned(),
        "SLOTS(8/4/2/1)".to_owned(),
        "SELF(GUAR|IDLE|CPU)".to_owned(),
        "Q".to_owned(),
        "STORAGE".to_owned(),
        "NOTE".to_owned(),
    ];
    let mut rows: Vec<Vec<String>> = Vec::with_capacity(results.len());
    for doc in results {
        let exec = text(get(doc, "executor_id"), "-");
        let status = text(get(doc, "status"), "");
        let data = get(doc, "data");
        if capacity_is_offline(doc) {
            let reason = if doc.pointer("/data/agent").is_some()
                || doc.pointer("/data/kind").and_then(Value::as_str) == Some("agent")
            {
                "no active agent session"
            } else {
                doc.pointer("/gateway_health/last_error")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("gateway unreachable")
            };
            rows.push(vec![
                exec,
                "OFFLINE".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                truncate_cell(&format!("OFFLINE ({reason})"), 42),
            ]);
            continue;
        }
        if status == "ERROR" || data.is_null() {
            let diag = truncate_cell(&text(get(doc, "diagnostic"), "unavailable"), 36);
            rows.push(vec![
                exec,
                "-".into(),
                "-".into(),
                "-".into(),
                "-".into(),
                shared_storage_label(doc).unwrap_or_else(|| "-".into()),
                diag,
            ]);
            continue;
        }
        let is_slurm = matches!(get(data, "source").as_str(), Some("slurm" | "baremetal"))
            || get(data, "nodes").is_array();
        let computed_slurm = if is_slurm && get(data, "queue_summary").is_null() {
            serde_json::from_value::<ml_exp_core::slurm::AllocationSnapshot>(data.clone())
                .ok()
                .map(|snap| ml_exp_core::slurm::summarize_allocation(&snap))
        } else {
            None
        };
        let qs = computed_slurm
            .as_ref()
            .unwrap_or_else(|| get(data, "queue_summary"));
        let gpus_cell = if is_slurm {
            let free = qs["usable_gpus_free"]
                .as_u64()
                .or_else(|| get(data, "summary")["gpus_free"].as_u64());
            let total = data
                .pointer("/resources/gpus/total")
                .and_then(Value::as_u64)
                .or_else(|| get(data, "summary")["gpus_total"].as_u64());
            match (free, total) {
                (Some(f), Some(t)) => format!("{f}/{t}"),
                _ => "-".into(),
            }
        } else {
            let g = get(get(data, "resources"), "gpus");
            let free = qs["usable_gpus_free"]
                .as_u64()
                .or_else(|| g["unallocated"].as_u64());
            let total = g["total"].as_u64();
            match (free, total) {
                (Some(f), Some(t)) => format!("{f}/{t}"),
                _ => "-".into(),
            }
        };
        let slots_cell = if let Some(s) = qs.get("slots_by_gpus").and_then(Value::as_object) {
            format!(
                "{}/{}/{}/{}",
                s.get("8").and_then(Value::as_u64).unwrap_or(0),
                s.get("4").and_then(Value::as_u64).unwrap_or(0),
                s.get("2").and_then(Value::as_u64).unwrap_or(0),
                s.get("1").and_then(Value::as_u64).unwrap_or(0),
            )
        } else {
            "-".into()
        };
        let qos = &qs["slurm_qos"];
        let self_cell = if let (Some(used), Some(limit)) = (
            qos["personal_gpus_used"].as_u64(),
            qos["personal_gpu_limit"].as_u64(),
        ) {
            format!("{used}/{limit} QoS")
        } else if let Some(sq) = qs.get("self_quota").and_then(Value::as_object) {
            let gr = sq
                .get("guaranteed_running_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let gc = sq.get("guaranteed_cap_gpus").and_then(Value::as_u64);
            let g_part = match gc {
                Some(c) => format!("{gr}/{c}g"),
                None => format!("{gr}g"),
            };
            let ir = sq
                .get("idle_running_gpus")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let i_part = format!("{ir}i");
            let cr = sq.get("running_cpus").and_then(Value::as_u64);
            let cc = sq.get("cpu_cap").and_then(Value::as_u64);
            match (cr, cc) {
                (Some(u), Some(c)) => format!("{g_part}|{i_part}|{u}/{c}c"),
                (Some(u), None) if u > 0 => format!("{g_part}|{i_part}|{u}c"),
                _ => format!("{g_part}|{i_part}"),
            }
        } else {
            "-".into()
        };
        let q_cell = qs["queued_workloads"]
            .as_u64()
            .or_else(|| get(data, "pending_queue_entries").as_u64())
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".into());
        let cpfs_cell = if let Some(label) = shared_storage_label(doc) {
            label
        } else if let Some(avail) = get(get(data, "storage"), "fs_avail_bytes").as_u64() {
            const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
            const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
            if (avail as f64) >= TIB {
                format!("{:.1}T", avail as f64 / TIB)
            } else {
                format!("{:.0}G", avail as f64 / GIB)
            }
        } else {
            "-".into()
        };
        let hint = if let Some(ag) = get(data, "agent").as_object() {
            let sess = ag.get("session_count").and_then(Value::as_u64).unwrap_or(0);
            let max_s = ag.get("max_sessions").and_then(Value::as_u64).unwrap_or(1);
            let model = ag
                .get("gpu_models")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_str)
                .unwrap_or("agent");
            let dl = ag
                .get("min_seconds_until_deadline")
                .and_then(Value::as_u64)
                .map(|s| format!(" {}", format_duration_short(Some(s))))
                .unwrap_or_default();
            format!("{model} ({sess}/{max_s}s{dl})")
        } else if let (Some(standard), Some(preemptible)) = (
            qos["standard_gpus_allocated"].as_u64(),
            qos["preemptible_gpus_allocated"].as_u64(),
        ) {
            format!("{standard} standard, {preemptible} preemptible")
        } else {
            qs["dispatch_hint"]
                .as_str()
                .or_else(|| get(doc, "diagnostic").as_str())
                .unwrap_or("-")
                .to_owned()
        };
        rows.push(vec![
            exec,
            gpus_cell,
            slots_cell,
            self_cell,
            q_cell,
            cpfs_cell,
            truncate_cell(&hint, 42),
        ]);
    }
    fmt_table(&headers, &rows)
}

/// Render operator-registered read-only shared datasets across executors (`ml-exp data ls --shared`).
pub fn shared_datasets_table(executors_doc: &Value, filter_executor: Option<&str>) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut incomplete = "";
    for ex in get(executors_doc, "executors")
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        let eid = text(get(ex, "executor_id"), "-");
        if filter_executor.is_some_and(|want| want != eid) {
            continue;
        }
        if ex.pointer("/capabilities/shared_datasets_incomplete") == Some(&Value::Bool(true)) {
            incomplete =
                "\nThe server could not list all OSS directories just now, so some may be missing.";
        }
        for ds in ex
            .pointer("/capabilities/shared_datasets")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[])
        {
            rows.push(vec![
                eid.clone(),
                text(get(ds, "name"), "-"),
                text(get(ds, "path"), "-"),
                truncate_cell(&text(get(ds, "description"), "-"), 40),
            ]);
        }
    }
    if rows.is_empty() {
        return match filter_executor {
            Some(ex) => {
                format!("No shared read-only datasets registered on executor `{ex}`.{incomplete}")
            }
            None => format!("No shared read-only datasets registered on any executor.{incomplete}"),
        };
    }
    let headers = vec![
        "EXECUTOR".to_owned(),
        "DATASET".to_owned(),
        "PATH".to_owned(),
        "DESCRIPTION".to_owned(),
    ];
    format!(
        "Shared read-only datasets ({} entry/entries)\n{}{incomplete}",
        rows.len(),
        fmt_table(&headers, &rows)
    )
}

/// One directory of the OSS bucket: its directories, its files and where to go on.
pub fn oss_listing(value: &Value) -> String {
    let bucket = text(get(value, "bucket"), "unknown");
    let here = format!("oss://{bucket}/{}", text(get(value, "prefix"), ""));
    let list = |name: &str| {
        get(value, name)
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
    };
    let (directories, files) = (list("directories"), list("files"));
    let mut out = format!(
        "{here} ({} directories, {} files)",
        directories.len(),
        files.len()
    );
    let mut rows: Vec<Vec<String>> = directories
        .iter()
        .map(|name| vec![text(name, "-"), "-".to_owned(), "-".to_owned()])
        .collect();
    rows.extend(files.iter().map(|file| {
        vec![
            text(get(file, "name"), "-"),
            bytes(get(file, "bytes")).unwrap_or_else(|_| "-".to_owned()),
            text(get(file, "modified"), "-"),
        ]
    }));
    if !rows.is_empty() {
        let headers = ["NAME", "SIZE", "MODIFIED"].map(str::to_owned);
        out.push_str(&format!("\n{}", fmt_table(&headers, &rows)));
    }
    // Whoever fills the bucket chose these names, and a reader may paste the command. A
    // name that a terminal cannot show whole gets no command, because another one would
    // list another directory.
    let bucket_raw = get(value, "bucket").as_str().unwrap_or_default();
    let prefix = get(value, "prefix").as_str().unwrap_or_default();
    let command = |raw: &str| {
        (text(&Value::from(raw), "") == raw)
            .then(|| format!("ml-exp data ls --oss {}", shell_quote_arg(raw)))
    };
    let place = format!("oss://{bucket_raw}/{prefix}");
    let inside = directories
        .iter()
        .filter_map(Value::as_str)
        .find_map(|name| command(&format!("{place}{name}")));
    if let Some(inside) = inside {
        out.push_str(&format!("\nLook inside: {inside}"));
    }
    if let Some(next) = get(value, "next").as_str() {
        out.push_str(&match command(&place) {
            Some(again) if next.bytes().all(|b| b.is_ascii_graphic()) => format!(
                "\nMore names follow: {again} --page {}",
                shell_quote_arg(next)
            ),
            _ => "\nMore names follow: use --json for the next page token".to_owned(),
        });
    }
    for root in list("roots") {
        if root.as_str().is_some_and(|root| !prefix.starts_with(root)) {
            out.push_str(&format!("\nAlso: oss://{bucket}/{}", text(root, "")));
        }
    }
    out
}

pub fn dataset_aliases(value: &Value) -> String {
    let project = text(get(value, "project"), "unknown");
    let Some(aliases) = get(value, "aliases").as_object() else {
        return format!("Project: {project} (0 aliases)");
    };
    if aliases.is_empty() {
        return format!("Project: {project} (0 aliases)");
    }
    let mut out = format!("Project: {project} ({} alias(es))", aliases.len());
    for (alias, asset) in aliases {
        out.push_str(&format!(
            "\n  @{} -> {}",
            truncate_cell(alias, 64),
            text(asset, "unknown")
        ));
    }
    out
}

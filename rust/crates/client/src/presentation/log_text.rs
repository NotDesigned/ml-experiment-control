//! Log cleaning, filtering and repeated-line folding.
use super::*;

/// `ml-exp run checkpoints`: the Run first, then each checkpoint with the id that
/// `--checkpoint` takes. `named` shows the Attempt the reader chose.
pub fn checkpoints(value: &Value, named: bool) -> String {
    let mut lines = vec![heading(value, named)];
    let row = |document: &Value, archived: bool| {
        let files = get(document, "files").as_array().map_or(0, Vec::len);
        format!(
            "{} · step {} · {files} file{} · registered {}{}",
            show(get(document, "checkpoint_id")),
            show(get(document, "step")),
            if files == 1 { "" } else { "s" },
            text(get(document, "registered_at"), "at an unrecorded time"),
            if archived {
                " · object-store copy verified"
            } else {
                ""
            }
        )
    };
    if let Some(sync) = value.get("checkpoint_sync") {
        lines.push(format!(
            "Checkpoint sync · {} · {} · failures {}",
            show(&sync["status"]),
            show(&sync["phase"]),
            show(&sync["failures"])
        ));
    }
    let purge = &value["state_purge"];
    if let Some(keep) = purge["keep_latest"].as_u64() {
        let mut line = format!(
            "Slurm state · {} · keep latest {keep} · {} pruned · {} bytes reclaimed by pruning",
            show(&purge["status"]),
            purge["pruned"].as_array().map_or(0, Vec::len),
            show(&purge["removed_bytes"])
        );
        if let Some(at) = purge["purge_at"]
            .as_str()
            .filter(|_| purge["status"] == "SCHEDULED")
        {
            line.push_str(&format!(" · due {at}"));
        }
        lines.push(line);
    }
    let others = &purge["state_files"];
    if let Some(id) = others["checkpoint_id"].as_str() {
        lines.push(format!(
            "Other files of state/ · {} · {} bytes · object-store copy verified · download links: ml-exp checkpoints {}/{} --checkpoint {id} --json",
            others["files"].as_array().map_or(0, Vec::len),
            show(&others["bytes"]),
            show(&value["project"]),
            show(&value["run_id"]),
        ));
    }
    if others["held"] == true && purge["status"] != "PURGED" {
        lines.push("Slurm state is kept: it holds a link, a hidden name, unregistered weights, or more than 1000 other files or 1 GiB. Remove those from state/ to release it.".into());
    }
    match get(value, "checkpoints").as_array() {
        // One exact checkpoint is its own document.
        None => lines.push(format!("Checkpoint: {}", row(value, false))),
        Some(rows) if rows.is_empty() => lines.push("Checkpoints: none registered".into()),
        Some(rows) => {
            lines.push(format!("Checkpoints: {}", rows.len()));
            let archives = object(get(value, "archives"));
            for document in rows {
                let id = get(document, "checkpoint_id").as_str().unwrap_or_default();
                let local_removed = purge["status"] == "PURGED"
                    || purge["pruned"]
                        .as_array()
                        .is_some_and(|ids| ids.iter().any(|v| v == id));
                lines.push(format!(
                    "  {}{}",
                    row(document, truth(get(archives, id))),
                    if local_removed {
                        " · local copy removed"
                    } else {
                        ""
                    }
                ));
            }
            lines.push(if purge.get("keep_latest").is_some() {
                "Use --resume-from on a new Run to restore a verified OSS checkpoint.".into()
            } else {
                "Resume from one: ml-exp retry --checkpoint ID (the Run continues as a new Attempt)"
                    .into()
            });
        }
    }
    lines.join("\n")
}

/// `ml-exp run tracking`: the Run's W&B destination and how much of it is confirmed.
/// One line per W&B Run, named by its Attempt only when the Run has more than one.
pub fn tracking(value: &Value) -> String {
    let mut lines = vec![heading(value, false)];
    if let Some(view) = value.get("workspace") {
        lines.push(format!(
            "Workspace {}  {}",
            show(&view["state"]),
            view["url"].as_str().unwrap_or("")
        ));
    }
    let route = object(get(value, "wandb"));
    lines.push(if get(route, "enabled") == true {
        format!(
            "W&B: {}/{}",
            show(get(route, "entity")),
            show(get(route, "project"))
        )
    } else {
        "W&B: disabled for this Run".into()
    });
    let scopes = get(value, "scopes").as_array().cloned().unwrap_or_default();
    let several = scopes.len() > 1;
    for scope in &scopes {
        let mut line = String::new();
        if several {
            line.push_str(&format!("{}: ", text(get(scope, "attempt"), "Attempt")));
        }
        line.push_str(&format!(
            "{} · {} of {} records confirmed · {}",
            text(
                get(scope, "url"),
                &text(get(scope, "wandb_id"), "no W&B Run")
            ),
            text(get(scope, "confirmed"), "0"),
            text(get(scope, "total"), "0"),
            show(get(scope, "status"))
        ));
        if let Some(error) = get(scope, "error").as_str().filter(|e| !e.is_empty()) {
            line.push_str(&format!(" · {}", text(&json!(error), "")));
        }
        lines.push(line);
    }
    if scopes.is_empty() {
        lines.push("Records: none published yet".into());
    }
    lines.join("\n")
}

/// `ml-exp results`: the Run, where its verified results are and what the server kept.
pub fn results(project: &str, run: &str, value: &Value) -> String {
    let mut lines = vec![heading(&json!({"project":project,"run_id":run}), false)];
    if !get(value, "extracted_dir").is_null() {
        let count = get(value, "files_extracted").as_u64().unwrap_or(0);
        if let Some(globs) = get(value, "glob_patterns")
            .as_array()
            .filter(|a| !a.is_empty())
        {
            let total = get(value, "total_archive_files").as_u64().unwrap_or(count);
            let pats: Vec<&str> = globs.iter().filter_map(Value::as_str).collect();
            lines.push(format!(
                "Results: unpacked {count} of {total} verified file(s) matching [{}] into {}",
                pats.join(", "),
                show(get(value, "extracted_dir"))
            ));
            if let Some(matched) = get(value, "matched_files")
                .as_array()
                .filter(|a| !a.is_empty() && a.len() <= 8)
            {
                let names: Vec<&str> = matched.iter().filter_map(Value::as_str).collect();
                lines.push(format!("Matched: {}", names.join(", ")));
            }
        } else {
            lines.push(format!(
                "Results: unpacked {count} verified file(s) into {}",
                show(get(value, "extracted_dir"))
            ));
        }
    } else if get(value, "local_archive").is_null() {
        // `--collect` starts publication; the download comes after.
        if let Some(summary) = value.get("collector") {
            lines.push(crate::artifacts::collector_message(summary));
        }
        lines.push(if value["collector"]["outcome"].is_string() {
            "Results: not published".into()
        } else {
            format!(
                "Results: {}; `ml-exp results` downloads them once published",
                text(get(value, "status"), "collection requested")
            )
        });
        return lines.join("\n");
    } else {
        lines.push(format!(
            "Results: {}; every file verified{}",
            show(get(value, "local_archive")),
            if get(value, "reused_existing_archive") == true {
                " (the archive already here)"
            } else {
                ""
            }
        ));
    }
    if let Some(skipped) = get(value, "skipped").as_array().filter(|s| !s.is_empty()) {
        lines.push(format!(
            "Not published: {} file(s), see --json",
            skipped.len()
        ));
    }
    lines.push(
        if get(value, "release_requested") == true {
            "Server copy: released"
        } else {
            "Server copy: kept"
        }
        .into(),
    );
    if get(value, "keep_state") == true {
        lines.push("Backend state/: kept (auto-purge paused)".into());
    }
    lines.join("\n")
}

pub(super) fn clean_log_line(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c == '\t' || terminal_safe(c) {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
}

/// Filter log streams in-place by substring and retain at most `max_lines` per stream.
pub fn filter_logs(value: &mut Value, grep: &str, max_lines: usize) {
    let trim_rows = |rows: &mut Vec<Value>| -> usize {
        let mut matched: Vec<Value> = rows
            .drain(..)
            .filter(|v| v.as_str().is_some_and(|line| line.contains(grep)))
            .collect();
        if matched.len() > max_lines {
            matched.drain(..matched.len() - max_lines);
        }
        let count = matched.len();
        *rows = matched;
        count
    };
    if let Some(streams) = value.get_mut("streams").and_then(Value::as_object_mut) {
        for stream in streams.values_mut() {
            if let Some(rows) = stream.get_mut("lines").and_then(Value::as_array_mut) {
                let count = trim_rows(rows);
                if let Some(obj) = stream.as_object_mut() {
                    obj.insert("matched_lines".into(), json!(count));
                }
            }
        }
    }
    for flat in ["stdout", "stderr"] {
        if let Some(rows) = value.get_mut(flat).and_then(Value::as_array_mut) {
            trim_rows(rows);
        }
    }
}

/// Render bounded Attempt log streams as plain text for terminal inspection.
pub fn logs(value: &Value, stream: &str) -> String {
    logs_with_options(value, stream, false)
}

pub(super) fn normalize_warning_key(line: &str) -> String {
    let s = line.trim();
    // Strip leading multi-rank prefixes like `[rank0]:`, `[rank 3]`, `rank0:`
    let s = if let Some(rest) = s.strip_prefix("[rank") {
        rest.find(']')
            .map(|i| rest[i + 1..].trim_start_matches([':', ' ']))
            .unwrap_or(s)
    } else if let Some(rest) = s.strip_prefix("rank") {
        let digits_end = rest
            .find(|c: char| !c.is_ascii_digit() && c != ' ')
            .unwrap_or(0);
        if digits_end > 0 && rest[digits_end..].starts_with(':') {
            rest[digits_end + 1..].trim_start()
        } else {
            s
        }
    } else {
        s
    };
    s.to_owned()
}

/// Collapse repeated identical lines (including identical PyTorch/Triton warnings
/// duplicated across multi-GPU torchrun ranks) into `[xN] <line>`.
pub fn fold_repeated_stderr(lines: &[String]) -> Vec<String> {
    let mut order: Vec<String> = Vec::new();
    let mut counts: std::collections::HashMap<String, (usize, String)> =
        std::collections::HashMap::new();
    for line in lines {
        let key = normalize_warning_key(line);
        if key.is_empty() {
            continue;
        }
        if let Some((cnt, _)) = counts.get_mut(&key) {
            *cnt += 1;
        } else {
            order.push(key.clone());
            counts.insert(key, (1, line.clone()));
        }
    }
    order
        .into_iter()
        .filter_map(|key| {
            let (cnt, sample) = counts.remove(&key)?;
            if cnt > 1 {
                Some(format!("[x{cnt}] {key}"))
            } else {
                Some(sample)
            }
        })
        .collect()
}

/// Render Attempt logs with optional stderr duplicate folding (enabled by default in CLI).
pub fn logs_with_options(value: &Value, stream: &str, fold_stderr: bool) -> String {
    let streams = if value["streams"].is_object() {
        &value["streams"]
    } else if value["data"]["streams"].is_object() {
        &value["data"]["streams"]
    } else {
        &Value::Null
    };
    let extract = |name: &str| -> Vec<String> {
        streams[name]["lines"]
            .as_array()
            .or_else(|| value[name].as_array())
            .map(|rows| {
                rows.iter()
                    .filter_map(Value::as_str)
                    .map(clean_log_line)
                    .collect()
            })
            .unwrap_or_default()
    };
    let render_err = || -> Vec<String> {
        let raw = extract("stderr");
        if fold_stderr {
            fold_repeated_stderr(&raw)
        } else {
            raw
        }
    };
    match stream {
        "stdout" => extract("stdout").join("\n"),
        "stderr" => render_err().join("\n"),
        _ => {
            let out = extract("stdout");
            let err = render_err();
            match (out.is_empty(), err.is_empty()) {
                (false, true) => out.join("\n"),
                (true, false) => format!("--- stderr ---\n{}", err.join("\n")),
                (false, false) => format!("{}\n--- stderr ---\n{}", out.join("\n"), err.join("\n")),
                (true, true) => String::new(),
            }
        }
    }
}

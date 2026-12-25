//! Logs, metrics and collection of an Attempt.
use super::*;

pub(super) fn stream_view(
    tail: &LogTail,
    process: &Value,
    name: &str,
    lines: usize,
    head: bool,
) -> Result<Value> {
    loaded(&tail.diagnostics)?;
    let local = tail.source.is_some();
    let archived = process
        .get(format!("{name}_tail"))
        .and_then(Value::as_array);
    let selected = if local {
        if head {
            // The pinned head is short. A tail that still holds the whole file has more.
            let whole = tail.offset_bytes == 0
                && tail.available_lines == tail.lines.len()
                && tail.lines.len() >= tail.head_lines.len();
            let src = if tail.head_lines.is_empty() || whole {
                &tail.lines
            } else {
                &tail.head_lines
            };
            src.iter().take(lines).cloned().collect::<Vec<_>>()
        } else {
            tail.lines
                .iter()
                .rev()
                .take(lines)
                .rev()
                .cloned()
                .collect::<Vec<_>>()
        }
    } else {
        archived
            .map(|items| {
                if head {
                    items.iter().take(lines).map(json_text).collect()
                } else {
                    items
                        .iter()
                        .rev()
                        .take(lines)
                        .rev()
                        .map(json_text)
                        .collect()
                }
            })
            .unwrap_or_default()
    };
    let cleaned = selected
        .iter()
        .map(|line| experiment_redact::redact_lines(line))
        .collect::<Vec<_>>();
    Ok(
        json!({"source":if local{json!(tail.source)}else{process["sources"][name].clone()},
        "mode":if local{"local_file"}else{"collected_tail"},"lines":cleaned,
        "available_lines":if local{tail.available_lines}else{archived.map_or(0,Vec::len)},"truncated":tail.truncated,
        "offset_bytes":tail.offset_bytes,"sampled_bytes":tail.sampled_bytes,
        "diagnostics":tail.diagnostics,"file_modified_at_unix":tail.modified_at_unix}),
    )
}

pub(super) fn spawned_argv0(run_meta: &Map<String, Value>) -> Option<String> {
    let is_torchrun = run_meta
        .get("native_cloud")
        .and_then(|v| v.get("torchrun"))
        .and_then(Value::as_bool)
        == Some(true)
        || run_meta
            .get("native_creation")
            .and_then(|v| v.get("torchrun"))
            .and_then(Value::as_bool)
            == Some(true);
    if is_torchrun {
        return Some("torchrun".into());
    }
    run_meta
        .get("command")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(experiment_redact::redact_line)
}

pub fn attempt_logs(snapshot: &Snapshot, attempt_id: &str, query: &LogQuery) -> Result<Value> {
    query.validate()?;
    let attempt = exact(snapshot, attempt_id)?;
    let collected = map(&attempt.collection);
    let mut streams = Map::new();
    for (name, tail) in [("stdout", &attempt.stdout), ("stderr", &attempt.stderr)] {
        if query.stream == LogStream::Both
            || query.stream
                == if name == "stdout" {
                    LogStream::Stdout
                } else {
                    LogStream::Stderr
                }
        {
            streams.insert(
                name.into(),
                stream_view(
                    tail,
                    &collected["process_evidence"],
                    name,
                    query.lines,
                    query.head,
                )?,
            );
        }
    }
    let mut payload = json!({
        "project": snapshot.project,
        "run_id": snapshot.run_id,
        "attempt_id": attempt_id,
        "streams": streams,
        "follow_supported": false,
        "read_mode": "bounded_exact_attempt",
        "diagnostics": snapshot.diagnostics
    });
    if ml_exp_core::records::RunKind::of(&snapshot.run.metadata)
        == ml_exp_core::records::RunKind::Slurm
    {
        let state = collected
            .get("native_artifacts")
            .map(|v| {
                serde_json::from_value::<ml_exp_core::artifacts::publication::State>(v.clone())
            })
            .transpose()
            .map_err(why!(Error::Identity))?;
        payload["archive_ready"] = json!(
            state
                .as_ref()
                .is_some_and(|s| s.available().unwrap_or(false))
        );
        if let Some(s) = state {
            for name in ["stdout", "stderr"] {
                let path = format!("{name}.log");
                if let Some(file) = s.bundle.archive.files.iter().find(|f| f.path == path) {
                    if let Some(stream) = payload["streams"][name].as_object_mut() {
                        stream.insert("archive_bytes".into(), json!(file.bytes));
                    }
                }
            }
        }
    }
    if collected["process_evidence"]["launch_error"].is_object() {
        payload["launch_error"] = sanitize(&collected["process_evidence"]["launch_error"]);
        if let Some(cmd) = spawned_argv0(&snapshot.run.metadata) {
            payload["launch_command"] = json!(cmd);
        }
    }
    finish(payload)
}

pub fn attempt_metrics(
    snapshot: &Snapshot,
    attempt_id: &str,
    query: &MetricQuery,
    live: Option<LiveMetrics<'_>>,
) -> Result<Value> {
    query.validate()?;
    let attempt = exact(snapshot, attempt_id)?;
    loaded(&attempt.metrics.diagnostics)?;
    if attempt
        .metrics
        .source_attempt_id
        .as_deref()
        .is_some_and(|id| id != attempt_id)
        || live.as_ref().is_some_and(|v| v.attempt_id != attempt_id)
    {
        return Err(Error::Identity);
    }
    let contract = snapshot
        .run
        .metadata
        .get("evaluation")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let live = live.map(|v| v.records).unwrap_or_default();
    let merged = if !live.is_empty() {
        merge_metrics(
            &attempt.metrics.records,
            live,
            &contract,
            attempt.metrics.source.as_deref(),
        )?
    } else {
        Vec::new()
    };
    let records = if live.is_empty() {
        attempt.metrics.records.as_slice()
    } else {
        merged.as_slice()
    };
    let mut value = metric_payload(
        records,
        query,
        &contract,
        if live.is_empty() {
            attempt.metrics.source.as_deref()
        } else {
            Some("canonical_record_journal")
        },
        Some(attempt_id),
        !live.is_empty(),
    )?;
    value["project"] = json!(snapshot.project);
    value["run_id"] = json!(snapshot.run_id);
    value["attempt_id"] = json!(attempt_id);
    let incomplete = attempt.metrics.truncated || !attempt.metrics.diagnostics.is_empty();
    if incomplete {
        value["validation"]["coverage"] = json!("bounded_partial_history");
        if value["validation"]["state"] != "FAILED" {
            value["validation"]["state"] = json!("PARTIAL");
        }
    }
    value["validation"]["complete_history"] = json!(!incomplete);
    value["truncated"] = json!(attempt.metrics.truncated);
    value["diagnostics"] = json!(attempt.metrics.diagnostics);
    if let Some(records) = value.get_mut("records").and_then(Value::as_array_mut) {
        for record in records {
            clean_record_metadata(record);
        }
    }
    // Arbitrary scientific names, units, contexts and values remain intact.
    // Raw manifests use the full metadata policy; this normalized metric view
    // only redacts explicit source/error metadata, never schema or metric data.
    bounded(value)
}

/// Process and native artifact evidence remain independent. Only a validated
/// exact bundle registry may establish publication or verified downloadability.
pub fn attempt_collection(snapshot: &Snapshot, attempt_id: &str, now_unix: f64) -> Result<Value> {
    clock(now_unix)?;
    let attempt = exact(snapshot, attempt_id)?;
    let collected_doc = &attempt.collection;
    let collected = map(&attempt.collection);
    let process = object(&collected["process_evidence"]);
    let process_state = collected["process_state"].clone();
    let exit_code = first_present(&[
        process["exit_code"].clone(),
        process["return_code"].clone(),
        attempt
            .manifest
            .metadata
            .get("return_code")
            .cloned()
            .unwrap_or(Value::Null),
    ]);
    let exit_code = exit_code.as_i64().filter(|v| (-255..=255).contains(v));
    let terminal = matches!(
        process_state.as_str().map(str::to_uppercase).as_deref(),
        Some("SUCCEEDED" | "COMPLETED" | "FAILED" | "PREEMPTED" | "CANCELLED")
    );
    let normalized_state = process_state.as_str().map(str::to_uppercase);
    let conflicting = match (normalized_state.as_deref(), exit_code) {
        (Some("SUCCEEDED"), Some(code)) => code != 0,
        (Some("FAILED" | "PREEMPTED" | "CANCELLED"), Some(0)) => true,
        (Some("RUNNING"), Some(_)) => true,
        _ => false,
    };
    let managed_training =
        if process["managed_contract"] == ml_exp_core::managed::evidence::CONTRACT {
            serde_json::from_value::<ml_exp_core::managed::evidence::Training>(
                process["managed_training"].clone(),
            )
            .ok()
        } else {
            None
        };
    let has_launch_error = process["launch_error"].is_object();
    let training = if let Some(managed) = managed_training {
        match managed {
            ml_exp_core::managed::evidence::Training::Completed
                if exit_code == Some(0) && !conflicting && !has_launch_error =>
            {
                "COMPLETED"
            }
            ml_exp_core::managed::evidence::Training::Failed => "FAILED",
            ml_exp_core::managed::evidence::Training::TimedOut => "TIMED_OUT",
            ml_exp_core::managed::evidence::Training::Cancelled => "CANCELLED",
            _ if has_launch_error => "FAILED",
            _ => "UNKNOWN",
        }
    } else if conflicting {
        "UNKNOWN"
    } else if has_launch_error {
        "FAILED"
    } else if terminal && exit_code.is_some() {
        if exit_code == Some(0) {
            "COMPLETED"
        } else {
            "FAILED"
        }
    } else if process_state == "RUNNING" {
        "RUNNING"
    } else {
        "UNKNOWN"
    };
    let evidence = layers(snapshot, attempt, now_unix, None)?;
    let detail = evidence["model"]["detail"].clone();
    let mut value = sanitize(
        &json!({"contract":"result-collection-read.v1","project":snapshot.project,"run_id":snapshot.run_id,"attempt_id":attempt_id,
        "status":"NOT_OBSERVED","phase":"NOT_OBSERVED","training":{"status":training,"exit_code":exit_code,
            "process_state":process_state,"diagnostic":if conflicting{json!("PROCESS_STATE_EXIT_CODE_CONFLICT")}else{Value::Null},
            "evidence":if collected_doc.metadata().is_some(){json!("exact_attempt_process_evidence")}else{Value::Null}},
        "verification":"PENDING","download_available":false,"publication":null,
        "diagnostic":"ARTIFACT_PUBLICATION_NOT_OBSERVED",
        "evidence_availability":evidence_view(&attempt.collection),"evidence":evidence,
        "process":process,"diagnostics":snapshot.diagnostics}),
    );
    if has_launch_error {
        value["training"]["launch_error"] = sanitize(&process["launch_error"]);
        if let Some(cmd) = spawned_argv0(&snapshot.run.metadata) {
            value["training"]["launch_command"] = json!(cmd);
        }
    }
    value["evidence"]["model"]["detail"] = detail;
    if let Some(native) = map(&attempt.collection).get("native_artifacts") {
        let state: ml_exp_core::artifacts::publication::State =
            serde_json::from_value(native.clone()).map_err(why!(Error::Evidence))?;
        state.validate().map_err(why!(Error::Identity))?;
        if state.bundle.archive.project != snapshot.project
            || state.bundle.archive.run_id != snapshot.run_id
            || state.bundle.archive.attempt_id != attempt_id
        {
            return Err(Error::Identity);
        }
        let available = state.available().map_err(why!(Error::Identity))?;
        let status = if available {
            "AVAILABLE"
        } else if state.retention.status == ml_exp_core::artifacts::RetentionStatus::Released {
            "RELEASED"
        } else {
            "RELEASING"
        };
        value["status"] = json!(status);
        value["phase"] = json!(status);
        value["verification"] = json!("SHA256_VERIFIED");
        value["download_available"] = json!(available);
        value["publication"] = json!({"status":status,"archive_sha256":state.bundle.archive.sha256,"archive_bytes":state.bundle.archive.bytes,"files":state.bundle.archive.files,"retention":state.retention});
        value["diagnostic"] = Value::Null;
    }
    bounded(value)
}

/// A lightweight metadata projection for project aggregation. No scientific
/// payload or indexed collector state is substituted for missing evidence.
pub fn run_summary(snapshot: &Snapshot, now_unix: f64) -> Result<Value> {
    clock(now_unix)?;
    let evidence = match current(snapshot)? {
        Some(attempt) => layers(snapshot, attempt, now_unix, None)?,
        None => json!({}),
    };
    let state = &evidence["scheduler"]["state"];
    if !state.is_null() && !state.is_string() {
        return Err(Error::Evidence);
    }
    let stale = ["scheduler", "worker", "process", "model", "evaluation"]
        .iter()
        .any(|name| evidence[name]["stale"] == true);
    bounded(
        json!({"project":snapshot.project,"run_id":snapshot.run_id,"scheduler_state":state,"evidence_stale":stale}),
    )
}

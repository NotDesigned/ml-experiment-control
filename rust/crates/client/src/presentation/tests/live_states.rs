//! Displayed states, warnings and exit reasons.
use super::*;

#[test]
fn compare_strips_common_run_prefix_and_preserves_metric_names() {
    let runs = vec![
        (
            "pc-rgdn-postb-softcasc-1g-500m-alpha".into(),
            json!({
                "records": [
                    {"step": 500, "name": "val/loss", "value": 4.2},
                    {"step": 500, "name": "val/bpb", "value": 1.38}
                ]
            }),
        ),
        (
            "pc-rgdn-postb-softcasc-1g-500m-beta".into(),
            json!({
                "records": [
                    {"step": 500, "name": "val/loss", "value": 4.1},
                    {"step": 500, "name": "val/bpb", "value": 1.35}
                ]
            }),
        ),
    ];
    let md = metrics_compare_at_steps(&runs, &["val/loss".into(), "val/bpb".into()], &[500], 20);
    assert!(
        md.contains("Runs prefix: pc-rgdn-postb-softcasc-1g-500m-*"),
        "{md}"
    );
    assert!(md.contains("alpha:val/loss"), "{md}");
    assert!(md.contains("alpha:val/bpb"), "{md}");
    assert!(md.contains("beta:val/loss"), "{md}");
    assert!(md.contains("beta:val/bpb"), "{md}");
}

#[test]
fn update_summary_reports_up_to_date_when_equal() {
    let up = json!({"version": "0.18.3", "current": "0.18.3", "up_to_date": true, "target": "x86_64-unknown-linux-musl", "installed": false});
    let s = update_summary(&up);
    assert!(s.contains("up to date (v0.18.3"), "{s}");

    let newer = json!({"version": "99.0.0", "current": "0.18.3", "up_to_date": false, "target": "x86_64-unknown-linux-musl", "installed": false});
    let s2 = update_summary(&newer);
    assert!(s2.contains("Latest available release: v99.0.0"), "{s2}");
}

#[test]
fn logs_summary_structured_uses_head_prioritizes_val_loss_and_skips_token_counters() {
    let head = json!({
        "streams": {
            "stdout": {
                "lines": [
                    "[train] params=500M world_size=1 steps=1908 accum=8 warmup=100"
                ]
            },
            "stderr": { "lines": [] }
        }
    });
    let tail = json!({
        "streams": {
            "stdout": {
                "lines": [
                    "global_step=1908 train/loss=2.91"
                ]
            },
            "stderr": { "lines": [] }
        }
    });
    let metrics = json!({
        "records": [
            {"step": 500, "name": "val/tokens", "value": 1998848.0},
            {"step": 1908, "name": "val/loss", "value": 3.01},
            {"step": 1908, "name": "val/bpb", "value": 1.1973},
            {"step": 1908, "name": "eval/passkey_acc_mean", "value": 0.85},
            {"step": 1908, "name": "eval/dacc_k4_len1024", "value": 0.42},
            {"step": 100, "name": "train/tokens", "value": 1000000.0},
            {"step": 1908, "name": "train/tokens", "value": 500000000.0},
            {"step": 1906, "name": "perf/tokens_per_sec", "value": 66000.0},
            {"step": 1907, "name": "perf/tokens_per_sec", "value": 66500.0},
            {"step": 1908, "name": "perf/tokens_per_sec", "value": 67000.0}
        ]
    });
    let doc = logs_summary_structured(
        "long-run",
        Some(&head),
        &tail,
        Some(&metrics),
        &["val/loss".into()],
    );
    let summary = doc["summary"].as_str().unwrap();
    assert!(summary.contains("params=500M"), "{summary}");
    assert!(summary.contains("val/loss=3.0100 (@s=1908)"), "{summary}");
    assert!(
        summary.contains("eval/passkey_acc_mean=0.8500"),
        "{summary}"
    );
    assert!(!summary.contains("val/tokens"), "{summary}");
    assert!(!summary.contains("train/tokens"), "{summary}");
    assert_eq!(doc["recent_avg"]["perf/tokens_per_sec"], json!(66500.0));
}

#[test]
fn baremetal_ascend_backend_summary_renders_npu_slots_and_free_ids() {
    let cap = json!({
        "executor_id": "ascend-950dt",
        "status": "OBSERVED",
        "observed_at": "2026-12-02T08:00:00Z",
        "data": {
            "source": "baremetal",
            "scope": "node",
            "accelerator": "npu",
            "device_model": "Ascend950DT",
            "resources": {
                "gpus": {"total": 8, "allocated": 1, "unallocated": 7},
                "cpus": {"total": 192, "allocated": 16, "unallocated": 176},
                "memory_bytes": {"total": 2_199_023_255_552u64, "allocated": 0, "unallocated": 2_199_023_255_552u64}
            },
            "nodes": [{
                "node": "hidevlab-bj",
                "state": "MIXED",
                "resources": {
                    "gpus": {"total": 8, "allocated": 1, "unallocated": 7},
                    "cpus": {"total": 192, "allocated": 16, "unallocated": 176},
                    "memory_bytes": {"total": 2_199_023_255_552u64, "allocated": 0, "unallocated": 2_199_023_255_552u64}
                }
            }],
            "pending_queue_entries": 0,
            "queue_summary": {
                "usable_gpus_free": 7,
                "unavailable_gpus_free": 0,
                "unavailable_nodes": 0,
                "max_single_node_free_gpus": 7,
                "slots_by_gpus": {"8": 0, "4": 1, "2": 3, "1": 7}
            },
            "ascend": {
                "free_npu_ids": [0, 2, 3, 4, 5, 6, 7],
                "devices": [
                    {"npu_id": 0, "owner": "free", "hbm_used_mb": 4818, "hbm_total_mb": 98304},
                    {"npu_id": 1, "owner": "external", "hbm_used_mb": 65536, "hbm_total_mb": 98304}
                ]
            }
        }
    });
    let rendered = backend_summary(&cap);
    assert!(rendered.contains("Device: Ascend950DT"), "{rendered}");
    assert!(
        rendered.contains("Usable NPUs: 7 free / 8 total"),
        "{rendered}"
    );
    assert!(
        rendered.contains("Slots Now: 8-NPU: 0 · 4-NPU: 1"),
        "{rendered}"
    );
    assert!(
        rendered.contains("Free NPUs: 0, 2, 3, 4, 5, 6, 7"),
        "{rendered}"
    );
    assert!(rendered.contains("1:external(64.0/96G)"), "{rendered}");
}

#[test]
fn active_runs_renders_cross_project_table_with_groups_and_resource_summary() {
    let payload = json!({
        "total_matched": 2,
        "projects_scanned": 5,
        "runs": [
            {
                "project": "r-gdn",
                "run_id": "gdn2-350m-s0",
                "group": "clean-mainline",
                "state": "RUNNING",
                "executor": "pai-h200",
                "gpus": 2,
                "allocation": "guaranteed",
                "step": 6320,
                "latest_metric": {"name": "val/loss", "value": 3.45},
                "elapsed_seconds": 3700,
                "queue_reason": "Running"
            },
            {
                "project": "slowrun-restart",
                "run_id": "sbm-ascend-s0",
                "group": null,
                "state": "RUNNING",
                "executor": "ascend-950dt",
                "gpus": 4,
                "allocation": "ascend950dt",
                "step": null,
                "latest_metric": null,
                "elapsed_seconds": 900,
                "queue_reason": "RUNNING"
            }
        ],
        "summary": {
            "total_runs": 2,
            "total_gpus": 6,
            "by_executor": {
                "ascend-950dt": {"runs": 1, "gpus": 4, "by_allocation": {"ascend950dt": 4}},
                "pai-h200": {"runs": 1, "gpus": 2, "by_allocation": {"guaranteed": 2}}
            }
        }
    });
    let rendered = active_runs(&payload);
    assert!(rendered.contains("PROJECT"), "{rendered}");
    assert!(rendered.contains("GROUP"), "{rendered}");
    assert!(rendered.contains("clean-mainline"), "{rendered}");
    assert!(
        rendered.contains("ascend-950dt: 4npu (4 ascend950dt)"),
        "{rendered}"
    );
    assert!(
        rendered.contains("pai-h200: 2g (2 guaranteed)"),
        "{rendered}"
    );
}

#[test]
fn empty_logs_hint_explains_empty_stream_and_other_stream_lines() {
    let payload = json!({
        "streams": {
            "stdout": {"mode": "local_file", "lines": [], "available_lines": 0},
            "stderr": {"mode": "local_file", "lines": ["err"], "available_lines": 1}
        }
    });
    let hint = empty_logs_hint(&payload, "stdout", None);
    assert!(hint.contains("stderr has 1 line(s)"), "{hint}");
    let empty = json!({
        "streams": {
            "stdout": {"mode": "local_file", "lines": [], "available_lines": 0},
            "stderr": {"mode": "local_file", "lines": [], "available_lines": 0}
        }
    });
    let hint2 = empty_logs_hint(&empty, "both", None);
    assert!(hint2.contains("mode=local_file"), "{hint2}");
}

#[test]
fn failed_slurm_job_without_a_receipt_shows_the_scheduler_exit() {
    for (state, exit, expected) in [
        (
            "FAILED",
            "1:0",
            Some(
                "Slurm reported FAILED with exit code 1; no exit receipt from the worker has reached the server",
            ),
        ),
        (
            "OUT_OF_MEMORY",
            "0:125",
            Some("OUT_OF_MEMORY with signal 125"),
        ),
        ("NODE_FAIL", "0:0", Some("Slurm reported NODE_FAIL")),
        ("FAILED", "0:0", None),
    ] {
        let mut doc = json!({
            "project":"demo", "run_id":"failed", "attempt_id":"attempt-001",
            "scheduler":{"state":"FAILED","native_state":state,"exit_code":exit},
            "training":{"status":"UNKNOWN","exit_code":null}
        });
        let view = concise_status_for(&doc, true).unwrap();
        match expected {
            Some(text) => assert!(view.contains(text), "{view}"),
            None => assert!(!view.contains("Reason:"), "{view}"),
        }
        doc["training"]["exit_code"] = json!(7);
        let view = concise_status_for(&doc, true).unwrap();
        assert!(view.contains("process exited with code 7"), "{view}");
        assert!(!view.contains("Slurm reported"), "{view}");
    }
}

#[test]
fn progress_warnings_follow_displayed_state_per_run() {
    let doc = |id: &str, state: &str, native: &str| {
        json!({
            "project":"demo", "run_id":id, "attempt_id":"attempt-001",
            "scheduler":{"state":state, "native_state":native},
            "model":{"step":1.5},
            "metrics":{"progress":{"no_progress_minutes":15,"traceback_seen":true}}
        })
    };
    let mut resumed = doc("resumed", "RUNNING", "Running");
    resumed["model"]["step"] = json!(1.75);
    resumed["metrics"]["progress"] = json!({});
    let statuses = [
        doc("starting", "STARTING", "Creating"),
        doc("queued", "QUEUED", "Pending"),
        doc("stopping", "RUNNING", "Stopping"),
        resumed,
    ];
    for (index, status) in statuses.iter().enumerate() {
        let expected = if index == 2 { "STOPPING" } else { "RUNNING" };
        for view in [
            concise_status_for(status, true).unwrap(),
            status_summary(status).unwrap(),
        ] {
            assert!(view.contains(expected), "{view}");
            assert_eq!(view.contains("no progress for 15 min"), index < 2, "{view}");
            assert_eq!(view.contains("Traceback seen"), index < 2, "{view}");
        }
    }
    for wide in [false, true] {
        let table = compact_status_table_with_options(&statuses, wide);
        for (index, status) in statuses.iter().enumerate() {
            let id = status["run_id"].as_str().unwrap();
            let row = table.lines().find(|line| line.contains(id)).unwrap();
            assert_eq!(row.contains("no progress for 15 min"), index < 2, "{row}");
            assert_eq!(row.contains("Traceback seen"), index < 2, "{row}");
        }
        let clear = compact_status_table_with_options(&statuses[2..], wide);
        assert!(!clear.contains("WARNING"), "{clear}");
    }
}

#[test]
fn concise_status_and_table_promote_starting_to_running_when_metrics_are_live() {
    let doc = json!({
        "project": "pc-rgdn-clean",
        "run_id": "pai-live-step",
        "attempt_id": "attempt-001",
        "scheduler": { "state": "STARTING" },
        "model": {
            "step": 6020,
            "last_metric": { "name": "train/loss", "value": 3.41 }
        }
    });
    let summary = concise_status_for(&doc, true).unwrap();
    assert!(summary.contains("RUNNING"), "{summary}");
    let table = compact_status_table(&[doc]);
    assert!(table.contains("RUNNING"), "{table}");
}

#[test]
fn concise_status_and_table_show_stopping_instead_of_unknown() {
    let doc = json!({
        "project": "pc-rgdn-clean",
        "run_id": "gdn2-350m-15b-s0",
        "attempt_id": "attempt-001",
        "scheduler": {
            "state": "RUNNING",
            "backend": "pai-h200",
            "job_id": "dlc123",
            "native_state": "Stopping"
        }
    });
    let summary = concise_status_for(&doc, true).unwrap();
    assert!(summary.contains("State: STOPPING"), "{summary}");
    let table = compact_status_table(&[doc]);
    assert!(table.contains("STOPPING"), "{table}");
}

#[test]
fn concise_status_and_table_promote_queued_to_running_when_worker_is_live() {
    let doc = json!({
        "project": "pc-rgdn-clean",
        "run_id": "s1-a0-gdn2-s0-c62fd0a",
        "attempt_id": "attempt-001",
        "scheduler": { "state": "QUEUED", "native_state": "Creating" },
        "worker_phase": { "phase": "STARTED" }
    });
    let summary = concise_status_for(&doc, true).unwrap();
    assert!(summary.contains("State: RUNNING"), "{summary}");
    let table = compact_status_table(&[doc]);
    assert!(table.contains("RUNNING"), "{table}");
}

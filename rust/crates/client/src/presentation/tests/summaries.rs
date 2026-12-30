//! Log summaries, compact tables and comparisons.
use super::*;

#[test]
fn pai_ready_slots_do_not_prove_quota_eligibility() {
    let running = json!({"Workloads": [
        {"WorkloadId": "mine", "Status": "Dequeued", "WorkloadStatus": "Running",
         "UserId": "owner", "Resource": {"GPU": "7"}, "UseOversoldResource": false},
        {"WorkloadId": "other", "Status": "Dequeued", "WorkloadStatus": "Running",
         "UserId": "peer", "Resource": {"GPU": "52"}, "UseOversoldResource": false}
    ]});
    let waiting = json!({"Workloads": [
        {"WorkloadId": "waiting", "Status": "Enqueued", "WorkloadStatus": "Queuing",
         "UserId": "owner", "Resource": {"GPU": "2"}, "Code": "CheckSelfQuotaFailed",
         "Reason": "GuaranteedCheckSelfFail"}
    ]});
    let nodes = json!({"Nodes": [
        {"NodeName": "rg-sample", "NodeStatus": "Ready", "IsBound": true,
         "AllocatableGPU": "8", "RequestGPU": "4"}
    ]});
    let summary = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
        Some(&running),
        Some(&waiting),
        Some(&nodes),
        5,
        Some(64),
        Some("owner"),
        Some(8),
        None,
        &[],
    );
    let rendered = backend_summary(&json!({
        "executor_id": "pai-sample", "status": "OBSERVED",
        "data": {
            "source": "pai-quota",
            "resources": {"gpus": {"total": 64, "allocated": 59, "unallocated": 5}},
            "queue_summary": summary
        }
    }));
    assert!(
        rendered.contains("Workspace Pool: 5 free / 64 total"),
        "{rendered}"
    );
    assert!(rendered.contains("sample(Ready 4/8g)"), "{rendered}");
    assert!(rendered.contains("personal guaranteed cap reached for queued 2g job"));
    assert!(rendered.contains("allow_idle permits preemptible use but can still queue"));
    assert!(!rendered.contains("use --allocation allow_idle"));
}

#[test]
fn concise_status_guides_unconfirmed_submission_only() {
    let mut value = json!({
        "project": "sample",
        "run_id": "example",
        "attempt_id": "attempt-001",
        "scheduler": {"state": "UNKNOWN"},
        "progress": {
            "availability": "UNAVAILABLE",
            "diagnostic": "NO_EXACT_SUBMISSION"
        }
    });
    let rendered = concise_status_for(&value, false).unwrap();
    assert!(rendered.contains("State: UNKNOWN"));
    assert!(rendered.contains("Check the scheduler before resubmitting"));
    assert!(!rendered.contains("reconcile"));
    value["progress"]["diagnostic"] = json!("AMBIGUOUS_SUBMISSIONS");
    assert!(
        !concise_status_for(&value, false)
            .unwrap()
            .contains("reconcile")
    );
    value["progress"] = json!({});
    value["reconcile_submission"] = json!("action-0123456789abcdef");
    assert!(
        concise_status_for(&value, false)
            .unwrap()
            .contains("ml-exp run reconcile action-0123456789abcdef")
    );
    value["scheduler"]["state"] = json!("RUNNING");
    assert!(
        !concise_status_for(&value, true)
            .unwrap()
            .contains("reconcile")
    );
}

#[test]
fn a_failed_attempt_shows_its_exit_before_what_was_not_found() {
    let mut value = json!({"project":"demo","run_id":"r","attempt_id":"attempt-001",
        "scheduler":{"state":"FAILED"},"training":{"exit_code":1},
        "progress":{"diagnostic":"NO_EXACT_SUBMISSION"}});
    let reason = |value: &Value| {
        let shown = concise_status_for(value, true).unwrap();
        let mut found = shown.lines().filter(|line| line.starts_with("Reason: "));
        let line = found.next().map(str::to_owned);
        assert!(found.next().is_none(), "{shown}");
        line
    };
    let exit = Some("Reason: process exited with code 1".to_owned());
    assert_eq!(reason(&value), exit);
    value["progress"]["diagnostic"] = json!("SUBMISSION_PROGRESS_UNAVAILABLE");
    assert_eq!(reason(&value), exit);
    value["training"] = json!({});
    assert_eq!(
        reason(&value).unwrap(),
        "Reason: SUBMISSION_PROGRESS_UNAVAILABLE"
    );
    value["progress"]["diagnostic"] = json!("NO_EXACT_SUBMISSION");
    assert_eq!(reason(&value), None);
}

#[test]
fn concise_eval_respects_rules_and_keeps_raw_scores() {
    let doc = json!({"project":"demo","run_id":"r","scheduler":{"state":"RUNNING"},
            "eval_metrics":{"eval/raw":1,"eval/main":2},
            "display":{"eval/*":{"visible":false},"eval/main":{"primary":true}}});
    let view = concise_status_for(&doc, false).unwrap();
    assert!(view.contains("eval/main="));
    assert!(!view.contains("eval/raw"));
    assert_eq!(doc["eval_metrics"]["eval/raw"], 1);
}

#[test]
fn concise_status_renders_stepped_down_shape() {
    let val = json!({
        "project": "demo",
        "run_id": "run-stepdown",
        "attempt_id": "attempt-002",
        "scheduler": {"state": "RUNNING", "backend": "pai-h200", "job_id": "dlc-123"},
        "shape": {
            "gpus": 1,
            "requested_gpus": 2,
            "min_gpus": 1,
            "allocation": "allow_idle",
            "stepped_down": true,
            "history": [{"attempt_id": "attempt-002", "from_gpus": 2, "to_gpus": 1}]
        }
    });
    let rendered = concise_status_for(&val, false).unwrap();
    assert!(
        rendered.contains("Shape: 1 GPU (stepped down from 2 GPUs · min 1 · allow_idle)"),
        "{rendered}"
    );

    let with_timing = json!({
        "project": "demo",
        "run_id": "run-timing",
        "scheduler": {"state": "RUNNING", "backend": "pai-h200"},
        "timing": {
            "queued_seconds": 240,
            "running_seconds": 4320,
            "remaining_seconds": 10080,
            "walltime_seconds": 14400
        }
    });
    let t_rendered = concise_status_for(&with_timing, false).unwrap();
    assert!(
        t_rendered.contains("Timing: running 1h12m (queued 4m00s) · 2h48m left"),
        "{t_rendered}"
    );
}

#[test]
fn fold_repeated_stderr_collapses_ranks_and_duplicates() {
    let lines: Vec<String> = vec![
        "[rank0]: UserWarning: tl.make_block_ptr is deprecated".into(),
        "[rank1]: UserWarning: tl.make_block_ptr is deprecated".into(),
        "[rank2]: UserWarning: tl.make_block_ptr is deprecated".into(),
        "unique error line".into(),
        "same warning".into(),
        "same warning".into(),
    ];
    let folded = fold_repeated_stderr(&lines);
    assert_eq!(folded.len(), 3);
    assert!(folded[0].starts_with("[x3] "), "{:?}", folded);
    assert_eq!(folded[1], "unique error line");
    assert_eq!(folded[2], "[x2] same warning");
}

#[test]
fn logs_summary_extracts_startup_milestones_and_alerts() {
    let logs = json!({
        "streams": {
            "stdout": {
                "lines": [
                    "Starting run: params=340M world_size=4 lr=3e-4 warmup=200",
                    "step 100 | train/loss=4.12 | tok/s=120000",
                    "step 500 | val/loss=3.45 | ppl=31.5",
                    "step 1000 | val/loss=3.10 | ppl=22.2"
                ]
            },
            "stderr": {
                "lines": [
                    "UserWarning: deprecated",
                    "UserWarning: deprecated",
                    "CUDA out of memory near step 1001"
                ]
            }
        }
    });
    let metrics = json!({
        "records": [
            {"step": 500, "name": "val/loss", "value": 3.45},
            {"step": 1000, "name": "val/loss", "value": 3.10},
            {"step": 998, "name": "perf/tok_s", "value": 120000.0},
            {"step": 999, "name": "perf/tok_s", "value": 121000.0},
            {"step": 1000, "name": "perf/tok_s", "value": 122000.0}
        ]
    });
    let summary = logs_summary("rgdn-demo", &logs, Some(&metrics));
    assert!(summary.contains("Log Summary: rgdn-demo"), "{summary}");
    assert!(summary.contains("Startup:"), "{summary}");
    assert!(summary.contains("Milestones:"), "{summary}");
    assert!(summary.contains("Recent(avg 3):"), "{summary}");
    assert!(summary.contains("Alerts:"), "{summary}");
}

#[test]
fn compact_status_json_strips_nulls_and_long_hashes() {
    let raw = json!({
        "project": "demo",
        "run_id": "r1",
        "attempt_id": "attempt-001",
        "scheduler": {
            "state": "RUNNING",
            "backend": "pai-h200",
            "reason": null,
            "native_state": "UNKNOWN"
        },
        "preparation": {
            "status": "NOT_OBSERVED",
            "phase": null,
            "runtime_id": "runtime.45924380e3a53d0580db73fce99f5f778cc44357f2542ba4626347785b095345"
        },
        "identity": {
            "protocol_id": "45924380e3a53d0580db73fce99f5f778cc44357f2542ba4626347785b095345"
        },
        "queue": null,
        "model": { "step": 500, "state": "step 500" }
    });
    let compact = compact_status_json(&raw);
    assert_eq!(compact["project"], "demo");
    assert_eq!(compact["scheduler"]["state"], "RUNNING");
    assert!(compact["scheduler"].get("reason").is_none());
    assert!(compact["scheduler"].get("native_state").is_none());
    assert!(compact.get("identity").is_none());
    assert!(compact.get("queue").is_none());
    assert!(compact.get("preparation").is_none());
}

#[test]
fn compact_status_table_and_glob_match_work() {
    assert!(glob_match("pc-rgdn-*", "pc-rgdn-postb-1"));
    assert!(glob_match("run-?-a", "run-2-a"));
    assert!(!glob_match("pc-rgdn-*", "other-1"));

    let statuses = vec![
        json!({
            "run_id": "r-a",
            "scheduler": {"state": "RUNNING", "backend": "pai-h200"},
            "shape": {"gpus": 4},
            "model": {"step": 500, "last_metric": {"name": "val/loss", "value": 3.12}},
            "timing": {"running_seconds": 3600, "walltime_seconds": 14400, "remaining_seconds": 10800}
        }),
        json!({
            "run_id": "r-b",
            "scheduler": {"state": "SUCCEEDED", "backend": "wyd-h200"},
            "shape": {"gpus": 2},
            "model": {"step": 1000},
            "timing": {"running_seconds": 7200}
        }),
    ];
    let table = compact_status_table(&statuses);
    assert!(table.contains("RUN"), "{table}");
    assert!(table.contains("r-a"), "{table}");
    assert!(table.contains("r-b"), "{table}");
    assert!(table.contains("RUNNING"), "{table}");
    assert!(table.contains("SUCCEEDED"), "{table}");
}

#[test]
fn metrics_compare_at_steps_renders_markdown_pipe_table() {
    let runs = vec![
        (
            "base".into(),
            json!({
                "records": [
                    {"step": 500, "name": "val/loss", "value": 3.5},
                    {"step": 1000, "name": "val/loss", "value": 3.1}
                ]
            }),
        ),
        (
            "exp".into(),
            json!({
                "records": [
                    {"step": 500, "name": "val/loss", "value": 3.4},
                    {"step": 1000, "name": "val/loss", "value": 2.95}
                ]
            }),
        ),
    ];
    let md = metrics_compare_at_steps(&runs, &["val/loss".into()], &[500, 1000], 20);
    assert!(md.contains("| STEP |"), "{md}");
    assert!(md.contains("| --- |"), "{md}");
    assert!(md.contains("| 500 |"), "{md}");
    assert!(md.contains("| 1000 |"), "{md}");
}

#[test]
fn run_list_filtered_hides_unsubmitted_by_default() {
    let payload = json!({
        "project": "demo",
        "runs": [
            {"run_id": "good-run", "state": "RUNNING", "executor": "pai-h200"},
            {"run_id": "abandoned-run", "state": "NOT_SUBMITTED", "executor": "pai-h200"}
        ]
    });
    let filtered = run_list_filtered(&payload, true);
    assert!(filtered.contains("good-run"), "{filtered}");
    assert!(!filtered.contains("abandoned-run"), "{filtered}");
    let full = run_list_filtered(&payload, false);
    assert!(full.contains("abandoned-run"), "{full}");
}

#[test]
fn run_list_hints_at_all_only_when_rows_are_hidden() {
    let payload = json!({
        "project": "demo",
        "total_matched": 3,
        "runs": [
            {"run_id": "running", "state": "RUNNING"},
            {"run_id": "draft-one", "state": "NOT_SUBMITTED"},
            {"run_id": "draft-two", "state": "NOT_SUBMITTED"}
        ]
    });
    let filtered = run_list_filtered(&payload, true);
    assert_eq!(
        filtered.lines().next(),
        Some("Project: demo (showing 1 of 3; 2 NOT_SUBMITTED hidden, pass --all)")
    );
    let full = run_list_filtered(&payload, false);
    assert_eq!(full.lines().next(), Some("Project: demo (showing 3 of 3)"));
    assert!(full.contains("draft-one") && full.contains("draft-two"));
}

#[test]
fn archive_file_list_collapses_triton_cache_by_default() {
    let listed = json!({
        "files": [
            {"path": "cache/triton/abc123/kernel.json", "bytes": 1024},
            {"path": "cache/triton/def456/kernel.json", "bytes": 2048},
            {"path": "eval_results.json", "bytes": 512},
            {"path": "metrics.jsonl", "bytes": 4096}
        ]
    });
    let compact = archive_file_list("demo", "r1", &listed, false);
    assert!(compact.contains("eval_results.json"), "{compact}");
    assert!(compact.contains("metrics.jsonl"), "{compact}");
    assert!(compact.contains("cache/triton/"), "{compact}");
    assert!(compact.contains("2 files"), "{compact}");
    assert!(!compact.contains("abc123"), "{compact}");

    let expanded = archive_file_list("demo", "r1", &listed, true);
    assert!(
        expanded.contains("cache/triton/abc123/kernel.json"),
        "{expanded}"
    );
    assert!(
        expanded.contains("cache/triton/def456/kernel.json"),
        "{expanded}"
    );
}

#[test]
fn logs_summary_parses_stdout_key_val_milestones_and_compacts_paths() {
    let logs = json!({
        "streams": {
            "stdout": {
                "lines": [
                    "[pai] launching training (1 GPU): /opt/venv/bin/python /mnt/workspace/ml-expd/v2/runs/pc-rgdn/r1/attempt-001/code/src/train.py --config /mnt/workspace/ml-expd/v2/runs/pc-rgdn/r1/attempt-001/code/cfg.yaml",
                    "[train] params=500M steps=1908 accum=8 warmup=100 lr=3e-4",
                    "global_step=500 val/loss=4.2399 val/bpb=1.3838 tok/s=98500",
                    "global_step=1000 val/loss=3.8120 val/bpb=1.2450 tok/s=99100"
                ]
            },
            "stderr": { "lines": [] }
        }
    });
    let summary = logs_summary("r1", &logs, None);
    assert!(
        summary.contains("params=500M steps=1908 accum=8 warmup=100"),
        "{summary}"
    );
    assert!(summary.contains("<code/>src/train.py"), "{summary}");
    assert!(summary.contains("Milestones:"), "{summary}");
    assert!(
        summary.contains("s=500: val/loss=4.2399 val/bpb=1.3838"),
        "{summary}"
    );
    assert!(
        summary.contains("s=1000: val/loss=3.8120 val/bpb=1.2450"),
        "{summary}"
    );
    assert!(
        summary.contains("Recent(avg 3): tok/s=98800.0000"),
        "{summary}"
    );
}

#[test]
fn logs_summary_prioritizes_eval_val_loss_and_acc_mean_over_submetrics() {
    let mut records = vec![
        json!({"step": 1500, "name": "val/loss", "value": 3.7225}),
        json!({"step": 1908, "name": "eval/val_loss", "value": 3.6410}),
        json!({"step": 1908, "name": "eval/passkey_acc_mean", "value": 0.9125}),
        json!({"step": 1908, "name": "eval/mq_niah_acc_mean", "value": 0.2274}),
    ];
    for i in 0..12 {
        records.push(json!({
            "step": 1908,
            "name": format!("eval/aaa_subtask_{i:02}_len1024"),
            "value": 0.5
        }));
    }
    let metrics = json!({"records": records});
    let logs = json!({"stdout": [], "stderr": []});
    let summary = logs_summary("demo-run", &logs, Some(&metrics));
    assert!(
        summary.contains("eval/val_loss=3.6410 (@s=1908)"),
        "{summary}"
    );
    assert!(
        summary.contains("eval/passkey_acc_mean=0.9125 (@s=1908)"),
        "{summary}"
    );
    assert!(
        summary.contains("eval/mq_niah_acc_mean=0.2274 (@s=1908)"),
        "{summary}"
    );
    assert!(summary.contains("val/loss=3.7225 (@s=1500)"), "{summary}");
}

#[test]
fn the_other_files_of_a_slurm_state_name_their_copy_or_what_keeps_the_state() {
    let view = |state_files: Value| {
        checkpoints(
            &json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","checkpoints":[],
                "archives":{},"state_purge":{"status":"PURGED","keep_latest":2,"pruned":[],
                    "removed_bytes":0,"state_files":state_files}}),
            false,
        )
    };
    let id = format!("checkpoint.{}", "a".repeat(64));
    let text = view(json!({"held":false,"checkpoint_id":id,"bytes":64,"files":[{},{}]}));
    assert!(
        text.contains("Other files of state/ · 2 · 64 bytes"),
        "{text}"
    );
    let command = format!("ml-exp checkpoints demo/train --checkpoint {id} --json");
    assert!(text.contains(&command), "{text}");
    assert!(!view(json!({"held":true})).contains("is kept"));
}

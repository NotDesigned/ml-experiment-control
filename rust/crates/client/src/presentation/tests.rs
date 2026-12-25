use super::*;
use serde_json::json;

mod backends;
mod live_states;
mod shortening;
mod summaries;

#[test]
fn sdk_format_warning_explains_possible_overwrite_even_with_valid_records() {
    let render = |records: u64, reason: &str| {
        metric_health_lines(&json!({"metrics": {
            "records": records, "invalid": 2,
            "issues": [{"name": "metrics.jsonl", "reason": reason, "count": 2}]
        }}))
    };
    for records in [0, 3] {
        let lines = render(records, "ML_EXP_SDK_REQUIRED");
        assert_eq!(lines[0], format!("Metrics: {records} records · 2 invalid"));
        assert_eq!(
            lines[1],
            "  WARNING metrics.jsonl  ML_EXP_SDK_REQUIRED (×2)"
        );
        let advice = lines[2..].join(" ");
        assert!(advice.contains("overwrote $OUTPUT_DIR/metrics.jsonl"));
        assert!(advice.contains("history.jsonl"));
        assert!(advice.contains("ml_exp.log()"));
    }
    let malformed = render(0, "INVALID_METRIC_JSONL");
    assert_eq!(malformed.len(), 2);
    assert!(malformed[1].contains("INVALID_METRIC_JSONL"));
}

#[test]
fn bidi_overrides_and_other_unsafe_characters_are_refused_for_the_terminal() {
    for c in [
        '\u{202a}',
        '\u{202b}',
        '\u{202c}',
        '\u{202d}',
        '\u{202e}',
        '\u{2066}',
        '\u{2067}',
        '\u{2068}',
        '\u{2069}',
        '\u{200b}',
        '\u{200f}',
        '\u{ad}',
        '\u{feff}',
        '\u{e0041}',
        '\u{e000}',
        '\u{f0000}',
        '\u{10fffd}',
        '\n',
        '\t',
        '\u{1b}',
        '\u{7f}',
        '\u{85}',
        '\u{a0}',
        '\u{2003}',
        '\u{2028}',
        '\u{2029}',
        '\u{3000}',
    ] {
        assert!(!terminal_safe(c), "{:x}", u32::from(c));
        let word = format!("rm{c}file");
        assert_eq!(command(&json!(["run", word])), None);
        assert_eq!(text(&json!(word), "default"), "rm file");
    }
    for c in [' ', 'a', '~', 'é', '训', '😀', '\u{378}'] {
        assert!(terminal_safe(c), "{:x}", u32::from(c));
    }
    assert_eq!(
        command(&json!(["run", "训练 😀"])).unwrap(),
        "run '训练 😀'"
    );
}

#[test]
fn draining_pool_and_waiting_job_show_the_server_claim_requirement() {
    let reason = "agent executor is draining; training claims require ml-exp-worker-rs >= 0.39.0";
    let detail = backend_summary(&json!({
        "executor_id":"pool","status":"DRAINING","availability":"available",
        "data":{"kind":"agent","agent":{"online":true,"draining":true,
            "session_count":1,"free_gpus":2,"total_gpus":2,"running_jobs":0,
            "queued_jobs":1,"claim_blocker":reason}}
    }));
    assert!(
        detail.contains(&format!("Training blocked: {reason}")),
        "{detail}"
    );
    let catalogue = backend_summary(&json!({"executors":[{
        "executor_id":"pool","kind":"agent","health":{"status":"DRAINING"},
        "capabilities":{"agent":{"claim_blocker":reason}}
    }]}));
    assert!(catalogue.contains(reason), "{catalogue}");
    let status = status_summary(&json!({
        "project":"demo","run_id":"trial","scheduler":{"state":"QUEUED"},
        "queue":{"code":"AGENT_DRAINING","reason":reason,"position":1}
    }))
    .unwrap();
    assert!(status.contains(&format!("Waiting: {reason}")), "{status}");
}

#[test]
fn a_startup_failure_is_one_line_in_status_and_diagnose() {
    let failure = json!({"message":"managed launch storage failed at crates/worker/src/cloud.rs:123: denied\nnext","received_at":"2026-11-07T00:00:00Z"});
    let expected = "Startup failure: managed launch storage failed at crates/worker/src/cloud.rs:123: denied next (reported 2026-11-07T00:00:00Z)";
    let status = status_summary(
        &json!({"project":"p","run_id":"r","attempt_id":"attempt-001","startup_failure":failure}),
    )
    .unwrap();
    assert!(status.lines().any(|line| line == expected), "{status}");
    let diagnose = provider_diagnostics(
        &json!({"project":"p","run_id":"r","attempt_id":"attempt-001",
            "backend":"pai-dlc","diagnostic":"NO_PROVIDER_JOB_RECORDED","startup_failure":failure}),
    );
    assert!(diagnose.lines().any(|line| line == expected), "{diagnose}");
    assert!(diagnose.contains("Provider not read"));
    for absent in [json!(null), json!({}), json!({"message":""}), json!("text")] {
        assert!(startup_failure_line(&absent).is_none());
    }
    assert!(
        !status_summary(&json!({"project":"p","run_id":"r"}))
            .unwrap()
            .contains("Startup failure")
    );
}

#[test]
fn diagnose_never_passes_a_control_character_to_the_terminal() {
    let shown = provider_diagnostics(&json!({"project":"p","run_id":"r","backend":"pai-dlc",
        "provider":{"job_id":"dlc1","provider_state":"Failed","sub_status":"\u{1b}[2J",
            "reason_code":"Error","reason_message":"out of\nmemory\u{1b}]0;title\u{7}",
            "pods":[{"pod_id":"pod-1","type":"Worker","status":"Failed",
                "logs":["step 1\r\u{1b}[1Astep 2"]}],
            "pods_total":1,"events":["pulled\u{9b}2K image"]}}));
    assert!(shown.contains("out of memory"), "{shown:?}");
    assert!(shown.contains("step 2"), "{shown:?}");
    assert!(
        shown.chars().all(|c| c == '\n' || !c.is_control()),
        "{shown:?}"
    );
}

#[test]
fn stage_line_compares_a_phase_by_its_canonical_bytes() {
    let worker = json!({"phase":"TRAINING"});
    assert!(stage_line(&json!("TRAINING"), &worker).contains("not a heartbeat"));
    assert!(!stage_line(&json!("OTHER"), &worker).contains("not a heartbeat"));
    let numeric = json!({"phase":1});
    assert!(stage_line(&json!(1), &numeric).contains("not a heartbeat"));
    assert!(!stage_line(&json!(1.0), &numeric).contains("not a heartbeat"));
}

#[test]
fn logs_and_run_list_render_plain_text_and_filter_substrings() {
    let mut payload = json!({
        "streams": {
            "stdout": { "lines": ["step 1 loss=4.2", "step 2 val/loss=3.1", "step 3 val/loss=2.8"] },
            "stderr": { "lines": ["warn 1"] }
        }
    });
    filter_logs(&mut payload, "val/loss", 1);
    assert_eq!(logs(&payload, "both"), "step 3 val/loss=2.8");

    let list = json!({
        "project": "r-gdn",
        "total_matched": 2,
        "runs": [
            {
                "run_id": "rgdn-s0",
                "state": "RUNNING",
                "gpus": 4,
                "allocation": "allow_idle",
                "step": 1200,
                "latest_metric": { "name": "val/loss", "value": 2.75 },
                "elapsed_seconds": 3720,
                "queue_reason": "Running"
            }
        ]
    });
    let rendered = run_list(&list);
    assert!(rendered.contains("Project: r-gdn (showing 1 of 2)"));
    assert!(rendered.contains("4(allow_idle)"));
    assert!(rendered.contains("s=1200 val/loss=2.7500"));
    assert!(rendered.contains("1h02m"));
}

#[test]
fn slurm_backend_summary_shows_usable_slots_fragmentation_and_drained_nodes() {
    let raw = concat!(
        "NodeName=gpu01 Partitions=h200 CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
        "NodeName=gpu02 Partitions=h200 CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
        "NodeName=gpu03 Partitions=h200 CfgTRES=cpu=64,gres/gpu=8 AllocTRES= CPUTot=64 CPUAlloc=0 RealMemory=512000 AllocMem=0 State=IDLE+DRAIN\n",
        "\nML_EXPD_QUEUE\n2001\n2002\n2003\n"
    );
    let snap = ml_exp_core::slurm::parse_allocation(raw, "h200").unwrap();
    let mut data = serde_json::to_value(&snap).unwrap();
    data["source"] = json!("slurm");
    data["partition"] = json!("h200");
    data["queue_summary"] = ml_exp_core::slurm::summarize_allocation(&snap);
    let rendered = backend_summary(&json!({
        "executor_id": "wyd-h200",
        "status": "OBSERVED",
        "data": data,
        "observed_at": "2026-12-01T12:00:00Z"
    }));
    assert!(
        rendered.contains("Backend: wyd-h200 (OBSERVED · partition h200)"),
        "{rendered}"
    );
    assert!(
        rendered
            .contains("Usable GPUs: 8 free / 24 total (8 allocated, 8 on 1 unavailable node(s))"),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "Slots Now: 8-GPU: 0 (fragmented, max 4/node) · 4-GPU: 2 · 2-GPU: 4 · 1-GPU: 8"
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "Free Nodes: gpu01(MIXED 4/8g), gpu02(MIXED 4/8g) [unavailable: gpu03(IDLE+DRAIN 8/8g)]"
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains("Queue Insight: 3 pending in partition; 8-GPU contiguous: 0"),
        "{rendered}"
    );
}

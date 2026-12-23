//! Capacity views and preparation states.
use super::*;

#[test]
fn pai_backend_summary_renders_two_layer_quota_and_per_node_slots() {
    let dequeued = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "3"}},
            {"WorkloadId": "dlc-other-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": true, "Resource": {"GPU": "4"}}
        ]
    });
    let enqueued = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine-q", "Status": "Enqueued", "WorkloadStatus": "Queuing", "UserId": "u1", "Resource": {"GPU": "1"}, "Code": "CheckSelfQuotaFailed", "Reason": "GuaranteedCheckSelfFail"}
        ]
    });
    let nodes = json!({
        "Nodes": [
            {"NodeName": "rg-node0", "NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "7"},
            {"NodeName": "rg-node1", "NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "8"}
        ]
    });
    // Case 1: No configured personal cap + GuaranteedCheckSelfFail must NEVER fabricate `3 / 3`.
    let qs_unconfigured = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
        Some(&dequeued),
        Some(&enqueued),
        Some(&nodes),
        1,
        Some(64),
        None,
        None,
        None,
        &["dlc-mine-1".into()],
    );
    let rendered = backend_summary(&json!({
        "executor_id": "pai-h200",
        "status": "OBSERVED",
        "data": {
            "source": "pai-quota",
            "resources": {
                "gpus": {"total": 64, "allocated": 63, "unallocated": 1}
            },
            "queue_summary": qs_unconfigured
        },
        "observed_at": "2026-12-02T03:00:00Z"
    }));
    assert!(
        rendered.contains("Self Guaranteed: 3 running (sub-quota/guaranteed blocked)"),
        "{rendered}"
    );
    assert!(
        rendered.contains("Self Allow-Idle: 0 running"),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "Workspace Pool: 1 free / 64 total (63 allocated; 3/64 guaranteed, 4 idle-preemptible)"
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains("Slots Now: 8-GPU: 0 · 4-GPU: 0 · 2-GPU: 0 · 1-GPU: 1"),
        "{rendered}"
    );
    assert!(
        rendered.contains("Free Nodes: node0(Ready 1/8g)"),
        "{rendered}"
    );

    // Case 2: Two-gate oversubscribed quota (10×8g = 80g > 64g shared pool):
    // 7/8 personal running + 2g queued job -> blocked by personal cap (1g free < 2g queued)
    // even when shared pool is 59/64 guaranteed (5g pool free).
    let dequeued_7g = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "7"}},
            {"WorkloadId": "dlc-team-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": false, "Resource": {"GPU": "52"}},
            {"WorkloadId": "dlc-team-idle", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u3", "UseOversoldResource": true, "Resource": {"GPU": "4"}}
        ]
    });
    let enqueued_2g = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine-q", "Status": "Enqueued", "WorkloadStatus": "Queuing", "UserId": "u1", "Resource": {"GPU": "2"}, "Code": "CheckSelfQuotaFailed", "Reason": "GuaranteedCheckSelfFail, limited quotaName:quota6ansazrfpce"}
        ]
    });
    let nodes_4g = json!({
        "Nodes": [
            {"NodeName": "rg-node0", "NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "4"}
        ]
    });
    let qs_personal = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
        Some(&dequeued_7g),
        Some(&enqueued_2g),
        Some(&nodes_4g),
        4,
        Some(64),
        None,
        Some(8),
        Some(200),
        &["dlc-mine-1".into()],
    );
    let rendered_personal = backend_summary(&json!({
        "executor_id": "pai-h200",
        "status": "OBSERVED",
        "data": {
            "source": "pai-quota",
            "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
            "queue_summary": qs_personal
        },
        "observed_at": "2026-12-09T01:40:00Z"
    }));
    assert!(
        rendered_personal
            .contains("Self Guaranteed: 7 / 8 running (1 free, personal cap < 2g queued)"),
        "{rendered_personal}"
    );
    assert!(
        rendered_personal.contains(
            "Workspace Pool: 4 free / 64 total (60 allocated; 59/64 guaranteed, 4 idle-preemptible)"
        ),
        "{rendered_personal}"
    );
    assert!(
            rendered_personal.contains(
                "Queue Insight: personal guaranteed cap reached for queued 2g job (you: 7/8g running, 1g free; shared pool: 59/64g guaranteed)"
            ),
            "{rendered_personal}"
        );

    // Case 3: 5/8 personal running (3g free >= 2g queued), but shared 64g pool is 63/64 guaranteed.
    let dequeued_pool_full = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "5"}},
            {"WorkloadId": "dlc-team-1", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": false, "Resource": {"GPU": "58"}}
        ]
    });
    let qs_pool_full = ml_exp_core::cloud::pai::quota_capacity_summary_with_quota(
        Some(&dequeued_pool_full),
        Some(&enqueued_2g),
        Some(&nodes),
        1,
        Some(64),
        None,
        Some(8),
        None,
        &["dlc-mine-1".into()],
    );
    let rendered_pool_full = backend_summary(&json!({
        "executor_id": "pai-h200",
        "status": "OBSERVED",
        "data": {
            "source": "pai-quota",
            "resources": {"gpus": {"total": 64, "allocated": 63, "unallocated": 1}},
            "queue_summary": qs_pool_full
        },
        "observed_at": "2026-12-09T01:40:00Z"
    }));
    assert!(
        rendered_pool_full.contains("Self Guaranteed: 5 / 8 running (3 free, sub-quota pool full)"),
        "{rendered_pool_full}"
    );
    assert!(
            rendered_pool_full.contains(
                "Queue Insight: shared sub-quota guaranteed pool full for queued 2g job (shared pool: 63/64g guaranteed; you: 5/8g running, 3g free)"
            ),
            "{rendered_pool_full}"
        );

    let no_cap_rendered = backend_summary(&json!({
        "executor_id": "pai-h200",
        "status": "OBSERVED",
        "data": {
            "source": "pai-quota",
            "resources": {"gpus": {"total": 64, "allocated": 62, "unallocated": 2}},
            "queue_summary": {
                "self_quota": {
                    "guaranteed_running_gpus": 6,
                    "idle_running_gpus": 0,
                    "self_quota_blocked": false
                }
            }
        }
    }));
    assert!(
        no_cap_rendered.contains("Self Guaranteed: 6 running\n"),
        "{no_cap_rendered}"
    );
}

#[test]
fn slurm_preemption_and_user_quota_stay_separate_from_free_gpus() {
    let doc = json!({
        "executor_id":"cluster", "status":"FRESH",
        "data":{"source":"slurm", "partition":"gpu",
            "resources":{"gpus":{"allocated":128,"total":128,"unallocated":0}},
            "queue_summary":{"usable_gpus_free":0, "slurm_qos":{
                "standard_gpus_allocated":120, "preemptible_gpus_allocated":8,
                "personal_gpus_used":0, "personal_gpu_limit":32
            }}
        }
    });
    let single = backend_summary(&doc);
    assert!(single.contains("0 free / 128 total"), "{single}");
    assert!(single.contains("120 standard, 8 preemptible"), "{single}");
    assert!(
        single.contains("Your QoS GPU quota: 0 / 32 used"),
        "{single}"
    );
    let multi = backend_multi_table(&[doc]);
    assert!(multi.contains("0/128"), "{multi}");
    assert!(multi.contains("120 standard, 8 preemptible"), "{multi}");
    assert!(multi.contains("0/32 QoS"), "{multi}");
}

#[test]
fn offline_backend_hides_stale_slots_in_both_single_and_multi_views() {
    let stale_offline = json!({
        "executor_id": "wyd-l40s",
        "status": "OFFLINE",
        "diagnostic": "BACKEND_OFFLINE",
        "observed_at": "2026-12-07T23:34:23Z",
        "gateway_health": {
            "status": "OFFLINE",
            "offline_since": "2026-12-08T00:20:00Z",
            "last_error": "Connection reset by peer"
        },
        "data": {
            "source": "slurm",
            "partition": "l40s",
            "summary": {"gpus_free": 8, "gpus_total": 8},
            "queue_summary": {"usable_gpus_free": 8, "slots_by_gpus": {"8": 1, "4": 2, "2": 4, "1": 8}}
        }
    });
    let single = backend_summary(&stale_offline);
    assert!(
        single.contains("Backend: wyd-l40s (OFFLINE · partition l40s)"),
        "{single}"
    );
    assert!(single.contains("Status: OFFLINE"), "{single}");
    assert!(single.contains("Connection reset by peer"), "{single}");
    assert!(
        !single.contains("Slots Now:"),
        "stale slots must be hidden when OFFLINE: {single}"
    );

    let multi = backend_multi_table(&[stale_offline]);
    assert!(multi.contains("OFFLINE"), "{multi}");
    assert!(
        !multi.contains("1/2/4/8"),
        "stale slots must not appear in multi table: {multi}"
    );

    let catalogue = backend_summary(&json!({
        "executors": [
            {"executor_id": "pai-h200", "kind": "pai-dlc", "enabled": true, "online": true, "health": {"status": "ONLINE"}, "limits": {"gpus": 8, "cpus": 64, "memory_gb": 512}},
            {"executor_id": "wyd-l40s", "kind": "slurm", "enabled": true, "online": false, "health": {"status": "OFFLINE"}, "partition": "l40s", "limits": {"gpus": 8, "cpus": 128, "memory_gb": 693}}
        ]
    }));
    assert!(catalogue.contains("STATUS"), "{catalogue}");
    assert!(catalogue.contains("ONLINE"), "{catalogue}");
    assert!(catalogue.contains("OFFLINE"), "{catalogue}");
}

#[test]
fn concise_status_renders_preparing_image_for_oci_to_sif_and_failure() {
    let converting = json!({
        "project": "demo",
        "run_id": "run-sif",
        "scheduler": {"state": "NOT_SUBMITTED"},
        "preparation": {
            "status": "PREPARING",
            "phase": "ENVIRONMENT_PREPARATION",
            "frozen": {"executor": "wyd-h200"},
            "runtime": {
                "status": "EXECUTING",
                "build_error": {
                    "code": "OCI_TO_SIF_EXECUTING",
                    "phase": "OCI_TO_SIF",
                    "started_at": "2026-12-02T00:00:00Z"
                }
            }
        }
    });
    let rendered = concise_status_for(&converting, false).unwrap();
    assert!(
        rendered.contains("State: PREPARING_IMAGE (wyd-h200 · converting OCI -> SIF"),
        "{rendered}"
    );

    let failed = json!({
        "project": "demo",
        "run_id": "run-sif",
        "scheduler": {"state": "NOT_SUBMITTED"},
        "preparation": {
            "status": "PREPARING",
            "phase": "ENVIRONMENT_PREPARATION",
            "frozen": {"executor": "wyd-h200"},
            "runtime": {
                "status": "RECONCILE_REQUIRED",
                "build_error": {
                    "code": "OCI_TO_SIF_UNCONFIRMED",
                    "phase": "OCI_TO_SIF",
                    "stderr": "disk full in /tmp"
                }
            }
        }
    });
    let failed_rendered = concise_status_for(&failed, false).unwrap();
    assert!(
        failed_rendered.contains("State: FAILED (wyd-h200 · OCI -> SIF failed)"),
        "{failed_rendered}"
    );
    assert!(
        failed_rendered.contains("Image Error: OCI_TO_SIF_UNCONFIRMED — disk full in /tmp"),
        "{failed_rendered}"
    );
}

#[test]
fn confirmation_precedes_stale_preparation_and_retains_wait_time() {
    let mut value = json!({
        "project":"demo", "run_id":"sample","attempt_id":"attempt-001",
        "scheduler":{"state":"UNKNOWN"}, "preparation":{"status":"READY"},
        "submission_status":"EXECUTING","timing":{"confirmation_wait_seconds":120}
    });
    let shown = concise_status_for(&value, false).unwrap();
    assert!(shown.contains("SUBMITTING") && shown.contains("Waiting for submission confirmation"));
    value["submission_status"] = Value::Null;
    value["timing"]["confirmation_reason"] = json!("MISSING_SLURM_PREPARATION");
    let shown = concise_status_for(&value, false).unwrap();
    assert!(shown.contains("reconciliation is blocked"));
    value["scheduler"]["state"] = json!("RUNNING");
    let shown = concise_status_for(&value, false).unwrap();
    assert!(!shown.contains("reconciliation is blocked"));
}

#[test]
fn confirmation_wait_is_not_scheduler_queue_time() {
    let value = json!({
        "project":"sample", "run_id":"example", "attempt_id":"attempt-001",
        "scheduler":{"state":"UNKNOWN"},
        "progress":{"availability":"UNAVAILABLE","diagnostic":"NO_EXACT_SUBMISSION"},
        "timing":{"confirmation_wait_seconds":960,"confirmation_reason":"MISSING_SLURM_PREPARATION"}
    });
    let rendered = concise_status_for(&value, false).unwrap();
    assert!(rendered.contains("State: UNKNOWN"));
    assert!(rendered.contains(&format!(
        "Waiting for submission confirmation: {}",
        format_duration_short(Some(960))
    )));
    assert!(!rendered.contains("queued "));
    assert!(rendered.contains("reconciliation is blocked"));
}

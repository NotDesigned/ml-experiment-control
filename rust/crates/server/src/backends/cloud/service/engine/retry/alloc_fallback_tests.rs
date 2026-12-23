use super::*;

#[test]
fn detects_provider_code_and_blocker_fields_and_skips_cpu_only_cap() {
    assert!(is_self_gpu_quota_blocked_queue(&json!({
        "provider_code": "CheckSelfQuotaFailed",
        "reason": "GuaranteedCheckSelfFail"
    })));
    assert!(is_self_gpu_quota_blocked_queue(&json!({
        "provider_code": "CheckSelfQuotaFailed",
        "blocker": {"Code": "roleMaximumResource", "Reason": "Current Limit is CPU: 200 limited by Role PAI.AlgoDeveloper.GPU: 8 limited by Role PAI.AlgoDeveloper."}
    })));
    assert!(!is_self_gpu_quota_blocked_queue(&json!({
        "provider_code": "CheckSelfQuotaFailed",
        "reason": "Current Limit is CPU: 200 limited by Role PAI.AlgoDeveloper."
    })));
    assert!(!is_self_gpu_quota_blocked_queue(&json!({
        "provider_code": "InsufficientResource",
        "reason": "cluster full"
    })));
}

#[test]
fn idle_capacity_check_triggers_on_free_nodes_or_impossible_guaranteed_cap() {
    let with_idle = json!({
        "data": {
            "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
            "queue_summary": {"usable_gpus_free": 4, "max_single_node_free_gpus": 4}
        }
    });
    assert!(has_idle_capacity_for_fallback(&with_idle, 4));
    assert!(!has_idle_capacity_for_fallback(&with_idle, 8));

    let full_cluster_low_cap = json!({
        "data": {
            "resources": {"gpus": {"total": 64, "allocated": 64, "unallocated": 0}},
            "queue_summary": {
                "usable_gpus_free": 0,
                "self_quota": {"guaranteed_cap_gpus": 2}
            }
        }
    });
    assert!(has_idle_capacity_for_fallback(&full_cluster_low_cap, 4));
    assert!(!has_idle_capacity_for_fallback(&full_cluster_low_cap, 2));
}

#[test]
fn upfront_auto_evaluates_personal_and_shared_subquota_gates_independently() {
    // Gate 1: 7/8 personal running (1g free), 59/64 pool guaranteed (5g pool free), 4g usable free,
    // and a 2g queued job blocked on personal cap.
    let personal_tight = json!({
        "data": {
            "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
            "queue_summary": {
                "usable_gpus_free": 4,
                "max_single_node_free_gpus": 4,
                "workspace_guaranteed_gpus": 59,
                "workspace_guaranteed_total_gpus": 64,
                "workspace_guaranteed_free_gpus": 5,
                "self_quota": {
                    "guaranteed_cap_gpus": 8,
                    "guaranteed_running_gpus": 7,
                    "free_gpus": 1,
                    "self_quota_blocked": true,
                    "personal_gpu_quota_blocked": true,
                    "subquota_guaranteed_blocked": false,
                    "min_blocked_request_gpus": 2
                }
            }
        }
    });
    // 2g exceeds 1g personal free and 4g idle exists -> upfront allow_idle.
    assert!(should_use_allow_idle_upfront(&personal_tight, 2));
    // 1g still fits both 1g personal free and 5g pool free -> stay guaranteed!
    assert!(!should_use_allow_idle_upfront(&personal_tight, 1));

    // Gate 2: 5/8 personal running (3g personal free), but shared 64g pool has 63/64 guaranteed (1g free).
    let subquota_tight = json!({
        "data": {
            "resources": {"gpus": {"total": 64, "allocated": 60, "unallocated": 4}},
            "queue_summary": {
                "usable_gpus_free": 4,
                "max_single_node_free_gpus": 4,
                "workspace_guaranteed_gpus": 63,
                "workspace_guaranteed_total_gpus": 64,
                "workspace_guaranteed_free_gpus": 1,
                "self_quota": {
                    "guaranteed_cap_gpus": 8,
                    "guaranteed_running_gpus": 5,
                    "free_gpus": 3,
                    "self_quota_blocked": true,
                    "personal_gpu_quota_blocked": false,
                    "subquota_guaranteed_blocked": true,
                    "min_blocked_request_gpus": 2
                }
            }
        }
    });
    // 2g exceeds 1g shared pool guaranteed headroom -> upfront allow_idle.
    assert!(should_use_allow_idle_upfront(&subquota_tight, 2));
    // 1g fits both 3g personal free and 1g pool free -> stay guaranteed.
    assert!(!should_use_allow_idle_upfront(&subquota_tight, 1));

    // Unconfigured personal cap with GuaranteedCheckSelfFail must NOT fabricate cap=5 < 8.
    let unconfigured_cap = json!({
        "data": {
            "resources": {"gpus": {"total": 64, "allocated": 64, "unallocated": 0}},
            "queue_summary": {
                "usable_gpus_free": 0,
                "max_single_node_free_gpus": 0,
                "workspace_guaranteed_gpus": 64,
                "workspace_guaranteed_total_gpus": 64,
                "workspace_guaranteed_free_gpus": 0,
                "self_quota": {
                    "guaranteed_cap_gpus": null,
                    "guaranteed_running_gpus": 5,
                    "free_gpus": null,
                    "self_quota_blocked": true,
                    "personal_gpu_quota_blocked": false,
                    "subquota_guaranteed_blocked": true,
                    "min_blocked_request_gpus": 2
                }
            }
        }
    });
    assert!(!should_use_allow_idle_upfront(&unconfigured_cap, 8));

    let whole_node_free = json!({
        "data": {
            "resources": {"gpus": {"total": 64, "allocated": 52, "unallocated": 12}},
            "queue_summary": {
                "usable_gpus_free": 12,
                "max_single_node_free_gpus": 8,
                "workspace_guaranteed_free_gpus": 4,
                "self_quota": {
                    "guaranteed_cap_gpus": 8,
                    "guaranteed_running_gpus": 4,
                    "free_gpus": 4
                }
            }
        }
    });
    // Releasing 4 own guaranteed GPUs yields 4+4=8 personal & 4+4=8 pool guaranteed GPUs,
    // and max_single_node_free_gpus == 8 -> safe to upscale!
    assert!(has_contiguous_capacity_for_upscale(
        &whole_node_free,
        8,
        4,
        true
    ));
    // Fragmented 2x4 free nodes (max_single_node_free_gpus == 4) must NOT trigger 8-GPU upscale.
    let fragmented = json!({
        "data": {
            "queue_summary": {
                "usable_gpus_free": 8,
                "max_single_node_free_gpus": 4
            }
        }
    });
    assert!(!has_contiguous_capacity_for_upscale(
        &fragmented,
        8,
        4,
        false
    ));
}

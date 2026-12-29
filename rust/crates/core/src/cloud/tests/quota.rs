//! Quota summaries and restores across executors.
use super::*;

#[test]
fn pai_node_shortage_does_not_identify_a_shared_quota_shortage() {
    let running = json!({"Workloads": [
        {"WorkloadId": "active", "Status": "Dequeued", "WorkloadStatus": "Running",
         "UserId": "owner", "Resource": {"GPU": "7"}, "UseOversoldResource": false}
    ]});
    let waiting = json!({"Workloads": [
        {"WorkloadId": "waiting", "Status": "Enqueued", "WorkloadStatus": "Queuing",
         "UserId": "owner", "Resource": {"GPU": "2"}, "Code": "CheckSelfQuotaFailed",
         "Reason": "GuaranteedCheckSelfFail"}
    ]});
    let nodes = json!({"Nodes": [
        {"NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "7"}
    ]});
    for (total, cap, short, reason) in [
        (Some(12), 8, false, "personal guaranteed cap reached"),
        (Some(9), 8, false, "personal guaranteed cap reached"),
        (None, 8, false, "personal guaranteed cap reached"),
        (
            Some(8),
            8,
            true,
            "personal guaranteed cap & shared sub-quota pool blocked",
        ),
        (Some(9), 10, false, "guaranteed quota blocked"),
        (Some(8), 10, true, "shared sub-quota guaranteed pool full"),
    ] {
        let summary = pai::quota_capacity_summary_with_quota(
            Some(&running),
            Some(&waiting),
            Some(&nodes),
            1,
            total,
            Some("owner"),
            Some(cap),
            None,
            &[],
        );
        assert_eq!(summary["usable_gpus_free"], 1);
        assert_eq!(summary["self_quota"]["shared_pool_shortfall"], short);
        assert_eq!(summary["self_quota"]["self_quota_blocked"], true);
        let hint = summary["dispatch_hint"].as_str().unwrap();
        assert!(hint.starts_with(reason), "{hint}");
        assert!(hint.contains("can still queue"), "{hint}");
        assert!(!hint.contains("use --allocation"), "{hint}");
    }
}

#[test]
fn pai_two_gate_quota_summary_separates_personal_cap_and_shared_subquota_pool() {
    let nodes = json!({
        "Nodes": [
            {"NodeName": "rg-node0", "NodeStatus": "Ready", "IsBound": true, "AllocatableGPU": "8", "RequestGPU": "4"}
        ]
    });

    // 1. No configured personal cap + GuaranteedCheckSelfFail must NEVER fabricate cap = running.
    let dequeued_5g = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "5", "CPU": "40"}},
            {"WorkloadId": "dlc-other", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": false, "Resource": {"GPU": "58", "CPU": "464"}}
        ]
    });
    let enqueued_2g = json!({
        "Workloads": [
            {"WorkloadId": "dlc-q", "Status": "Enqueued", "WorkloadStatus": "Queuing", "UserId": "u1", "Resource": {"GPU": "2", "CPU": "16"}, "Code": "CheckSelfQuotaFailed", "Reason": "GuaranteedCheckSelfFail, limited quotaName:quota6ansazrfpce"}
        ]
    });
    let s_unconfigured = pai::quota_capacity_summary_with_quota(
        Some(&dequeued_5g),
        Some(&enqueued_2g),
        Some(&nodes),
        1,
        Some(64),
        None,
        None,
        Some(200),
        &["dlc-mine".into()],
    );
    assert!(s_unconfigured["self_quota"]["guaranteed_cap_gpus"].is_null());
    assert!(s_unconfigured["self_quota"]["free_gpus"].is_null());
    assert_eq!(s_unconfigured["self_quota"]["guaranteed_running_gpus"], 5);
    assert_eq!(
        s_unconfigured["self_quota"]["personal_gpu_quota_blocked"],
        false
    );
    assert_eq!(
        s_unconfigured["self_quota"]["subquota_guaranteed_blocked"],
        true
    );
    assert_eq!(s_unconfigured["self_quota"]["min_blocked_request_gpus"], 2);
    assert_eq!(s_unconfigured["workspace_guaranteed_gpus"], 63);
    assert_eq!(s_unconfigured["workspace_guaranteed_total_gpus"], 64);
    assert_eq!(s_unconfigured["workspace_guaranteed_free_gpus"], 1);

    // 2. Configured 8g personal cap + 5g running (3g free >= 2g queued) + 63/64 pool -> sub-quota pool blocked only.
    let s_pool_only = pai::quota_capacity_summary_with_quota(
        Some(&dequeued_5g),
        Some(&enqueued_2g),
        Some(&nodes),
        1,
        Some(64),
        None,
        Some(8),
        Some(200),
        &["dlc-mine".into()],
    );
    assert_eq!(s_pool_only["self_quota"]["guaranteed_cap_gpus"], 8);
    assert_eq!(s_pool_only["self_quota"]["free_gpus"], 3);
    assert_eq!(
        s_pool_only["self_quota"]["personal_gpu_quota_blocked"],
        false
    );
    assert_eq!(
        s_pool_only["self_quota"]["subquota_guaranteed_blocked"],
        true
    );

    // 3. Configured 8g personal cap + 5g running (3g free < 4g queued) + 62/64 pool (2g free < 4g queued) -> BOTH gates blocked.
    let dequeued_both = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "5", "CPU": "40"}},
            {"WorkloadId": "dlc-other", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u2", "UseOversoldResource": false, "Resource": {"GPU": "57", "CPU": "456"}}
        ]
    });
    let enqueued_4g = json!({
        "Workloads": [
            {"WorkloadId": "dlc-q4", "Status": "Enqueued", "WorkloadStatus": "Queuing", "UserId": "u1", "Resource": {"GPU": "4", "CPU": "32"}, "Code": "CheckSelfQuotaFailed", "Reason": "GuaranteedCheckSelfFail, limited quotaName:quota6ansazrfpce"}
        ]
    });
    let s_both = pai::quota_capacity_summary_with_quota(
        Some(&dequeued_both),
        Some(&enqueued_4g),
        Some(&nodes),
        2,
        Some(64),
        None,
        Some(8),
        Some(200),
        &["dlc-mine".into()],
    );
    assert_eq!(s_both["self_quota"]["personal_gpu_quota_blocked"], true);
    assert_eq!(s_both["self_quota"]["subquota_guaranteed_blocked"], true);
    assert!(
        s_both["dispatch_hint"]
            .as_str()
            .unwrap()
            .contains("personal guaranteed cap & shared sub-quota pool blocked for queued 4g job"),
        "{}",
        s_both["dispatch_hint"]
    );

    // 4. RoleMaximumResource printing BOTH CPU:200 and GPU:8 when only GPU overflowed (56/200 CPU, 7+2 > 8 GPU)
    //    must NOT falsely mark cpu_quota_blocked = true.
    let dequeued_7g = json!({
        "Workloads": [
            {"WorkloadId": "dlc-mine", "Status": "Dequeued", "WorkloadStatus": "Running", "UserId": "u1", "UseOversoldResource": false, "Resource": {"GPU": "7", "CPU": "56"}}
        ]
    });
    let enqueued_role = json!({
        "Workloads": [
            {"WorkloadId": "dlc-q-role", "Status": "Enqueued", "WorkloadStatus": "Queuing", "UserId": "u1", "Resource": {"GPU": "2", "CPU": "16"}, "Code": "CheckSelfQuotaFailed", "Reason": "Current Limit is CPU: 200 limited by Role PAI.AlgoDeveloper.GPU: 8 limited by Role PAI.AlgoDeveloper."}
        ]
    });
    let s_role_gpu = pai::quota_capacity_summary_with_quota(
        Some(&dequeued_7g),
        Some(&enqueued_role),
        Some(&nodes),
        4,
        Some(64),
        None,
        None,
        None,
        &["dlc-mine".into()],
    );
    assert_eq!(s_role_gpu["self_quota"]["guaranteed_cap_gpus"], 8);
    assert_eq!(s_role_gpu["self_quota"]["cpu_cap"], 200);
    assert_eq!(s_role_gpu["self_quota"]["cpu_quota_blocked"], false);
    assert_eq!(s_role_gpu["self_quota"]["personal_gpu_quota_blocked"], true);
    assert_eq!(
        s_role_gpu["self_quota"]["subquota_guaranteed_blocked"],
        false
    );
}

#[test]
fn cross_executor_resume_from_accepts_verified_source_scope_and_routes_to_agent_restore_dir() {
    let pai_scope = format!("sha256:{}", "1".repeat(64));
    let agent_scope = format!("sha256:{}", "2".repeat(64));
    let pai_state_root = "/mnt/workspace/ml-expd/runs/demo/src-pai/attempt-001/state";
    let agent_run_root = "/var/lib/ml-exp-agent/runs";
    let agent_data_root = "/var/lib/ml-exp-agent/datasets";

    let source_ctx = crate::checkpoints::Context {
        project: "demo".into(),
        run_id: "src-pai".into(),
        attempt_id: "attempt-001".into(),
        source_id: job().source_id,
        image_id: job().image,
        storage_scope: pai_scope.clone(),
        state_root: pai_state_root.into(),
    };
    let mut ckpt_doc = crate::checkpoints::document(
        &source_ctx,
        &json!({
            "step": 9537,
            "files": [{
                "path": "checkpoints/step-9537/weights.pt",
                "bytes": 128,
                "sha256": "a".repeat(64),
            }]
        }),
    )
    .unwrap();
    ckpt_doc["status"] = json!("REGISTERED");
    ckpt_doc["verification"] = json!("worker-sha256");
    ckpt_doc["registered_at"] = json!("2026-12-09T06:00:00Z");
    let ckpt_id = ckpt_doc["checkpoint_id"].as_str().unwrap().to_owned();

    let agent_runtime = run::Runtime {
        runtime_id: format!("runtime.{}", "9".repeat(64)),
        source_id: job().source_id,
        image: format!("agent/host@sha256:{}", "8".repeat(64)),
        source_dir: "/workspace".into(),
        worker_path: "/usr/local/bin/ml-exp-worker-rs".into(),
        worker_sha256: format!("sha256:{}", "7".repeat(64)),
        prebuilt: true,
        name: Some("host".into()),
        default: true,
    };
    let request: run::Create = serde_json::from_value(json!({
        "run_id": "eval-on-5090",
        "runtime_id": agent_runtime.runtime_id,
        "executor": "local-5090",
        "command": ["bash", "-c", "echo test"],
        "resources": {"gpus": 1, "cpus": 8, "memory_gb": 32},
        "walltime_seconds": 1800,
        "seed": 0,
        "code_source_id": job().source_id,
        "resume_from": {
            "run_id": "src-pai",
            "attempt_id": "attempt-001",
            "checkpoint_id": ckpt_id
        }
    }))
    .unwrap();
    let digest = format!("sha256:{}", "e".repeat(64));
    let target = helper::Target {
        backend_id: "local-5090".into(),
        profile_sha256: digest.clone(),
        storage_scope: agent_scope.clone(),
    };

    // Without verified cross-executor source scope, mismatched PAI scope is rejected.
    let err = run::documents(
        "demo",
        &request,
        &agent_runtime,
        run::Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            profile_sha256: &digest,
            tracking_route: &json!({"enabled": false}),
            target: &target,
            run_root: agent_run_root,
            data_root: agent_data_root,
            datasets: &[],
            checkpoint: Some(&ckpt_doc),
            checkpoint_source_scope: None,
        },
        "2026-12-09T06:35:00Z",
    )
    .err()
    .unwrap();
    assert_eq!(err.0, "cloud checkpoint scope");

    // With verified cross-executor source scope (OSS archive receipt verified by server),
    // Run authoring and package compilation succeed and route RESUME_DIR to agent local restore root.
    let mut docs = run::documents(
        "demo",
        &request,
        &agent_runtime,
        run::Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            profile_sha256: &digest,
            tracking_route: &json!({"enabled": false}),
            target: &target,
            run_root: agent_run_root,
            data_root: agent_data_root,
            datasets: &[],
            checkpoint: Some(&ckpt_doc),
            checkpoint_source_scope: Some((&pai_scope, pai_state_root)),
        },
        "2026-12-09T06:35:00Z",
    )
    .unwrap();
    let storage = json!({"mount": "/var/lib/ml-exp-agent", "runs": agent_run_root, "datasets": agent_data_root});
    docs.run["native_cloud"]["storage"] = storage.clone();
    docs.attempt["native_cloud"]["storage"] = storage;
    docs.run["native_cloud"]["checkpoint_archive"] = json!(true);
    docs.attempt["native_cloud"]["checkpoint_archive"] = json!(true);
    docs.run["native_cloud"]["worker_sha256"] = json!(agent_runtime.worker_sha256);
    docs.attempt["native_cloud"]["worker_sha256"] = json!(agent_runtime.worker_sha256);

    let binding = crate::first_submission::native::Binding {
        project: "demo".into(),
        run_id: "eval-on-5090".into(),
        attempt_id: "attempt-001".into(),
        project_sha256: digest.clone(),
        run_sha256: helper::sha256_bytes(&serde_json::to_vec(&docs.run).unwrap()),
        attempt_sha256: helper::sha256_bytes(&serde_json::to_vec(&docs.attempt).unwrap()),
        source_receipt_sha256: digest.clone(),
        backend_config_sha256: digest,
    };
    let exec = run::execution(
        &docs.run,
        &docs.attempt,
        binding,
        &agent_runtime,
        agent_run_root,
        &"0".repeat(32),
        pai::Allocation::Guaranteed,
        exchange::Channel {
            url: "https://api.example/api/worker-exchange/demo/eval-on-5090/attempt-001".into(),
            token: "f".repeat(64),
        },
    )
    .unwrap();
    let pkg = exec.package().unwrap();
    assert!(pkg.checkpoint_archive);
    let expected_restore_root =
        crate::checkpoints::archive::restore_root(&pkg.config.attempt_root, &ckpt_id)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
    let resume_dir = pkg.manifest.environment.get("RESUME_DIR").unwrap();
    assert_eq!(
        resume_dir,
        &format!("{expected_restore_root}/checkpoints/step-9537"),
    );
    assert_eq!(
        pkg.manifest
            .environment
            .get("RESUME_CHECKPOINT_ID")
            .map(String::as_str),
        Some(ckpt_id.as_str())
    );
    assert_eq!(
        pkg.manifest
            .environment
            .get("RESUME_STEP")
            .map(String::as_str),
        Some("9537")
    );
}

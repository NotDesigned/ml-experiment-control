//! Token pools, isolation and fencing.
use super::*;

#[tokio::test]
async fn prefix_token_pool_lifecycle_auth_isolation_and_fencing() {
    let f = setup();

    // 1. Operator creates a prefix token (`colab-`) with concurrent pool max_sessions=4.
    let (st, tok_resp) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/tokens",
        ADMIN_TOKEN,
        Some(json!({
            "executor_prefix": "colab-",
            "work_root": "/content/ml-exp",
            "max_gpus": 1,
            "max_cpus": 16,
            "max_memory_gb": 128,
            "ephemeral": true,
            "max_sessions": 4,
            "note": "Colab Pro+ pool"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "create token failed: {tok_resp}");
    let agent_token = tok_resp["token"].as_str().unwrap().to_owned();
    let token_id = tok_resp["token_id"].as_str().unwrap().to_owned();
    assert!(agent_token.starts_with("ml_exp_agt_"));

    // 2. Auth isolation: agent token MUST be rejected on operator routes, and admin token
    //    MUST be rejected on /api/agent/v1/*.
    let (st, _) = call_json(&f.router, Method::GET, "/api/executors", &agent_token, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _) = call_json(&f.router, Method::GET, "/api/agents", &agent_token, None).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        ADMIN_TOKEN,
        Some(sample_register(
            "auto",
            "vm-1",
            "NVIDIA A100-SXM4-40GB",
            "/content/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // 3. Register two concurrent Colab A100 notebooks with `executor_id = "auto"` ->
    //    auto-enrolls `colab-a100` pool with ZERO restart!
    let (st, reg1) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "auto",
            "colab-vm-1",
            "NVIDIA A100-SXM4-40GB",
            "/content/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "reg1 failed: {reg1}");
    assert_eq!(reg1["executor_id"], "colab-a100");
    let sess1 = reg1["session_id"].as_str().unwrap().to_owned();

    let (st, reg2) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some({
            let mut req = sample_register(
                "auto",
                "colab-vm-2",
                "NVIDIA A100-SXM4-40GB",
                "/content/ml-exp",
            );
            req["agent_version"] = json!("0.32.0");
            req
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "reg2 failed: {reg2}");
    assert_eq!(reg2["executor_id"], "colab-a100");
    let sess2 = reg2["session_id"].as_str().unwrap().to_owned();
    assert_ne!(sess1, sess2);

    // Also verify wrong work_root and out-of-prefix executor are cleanly refused.
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "colab-a100",
            "colab-vm-bad",
            "NVIDIA A100-SXM4-40GB",
            "/tmp/wrong",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "pai-h200",
            "colab-vm-bad",
            "NVIDIA A100-SXM4-40GB",
            "/content/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // 4. Verify `/api/executors` & `/api/backends/colab-a100/capacity` reflect live 2-session pool!
    let (st, ex_doc) = call_json(&f.router, Method::GET, "/api/executors", ADMIN_TOKEN, None).await;
    assert_eq!(st, StatusCode::OK);
    let colab = ex_doc["executors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["executor_id"] == "colab-a100")
        .expect("colab-a100 should appear dynamically in /api/executors");
    assert_eq!(colab["kind"], "agent");
    assert_eq!(colab["online"], true);
    assert_eq!(colab["capabilities"]["oci_images"], false);
    let host_rt = colab["capabilities"]["prebuilt_runtimes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "host")
        .expect("default host prebuilt runtime");
    let runtime_id = host_rt["runtime_id"].as_str().unwrap().to_owned();

    let (st, cap) = call_json(
        &f.router,
        Method::GET,
        "/api/backends/colab-a100/capacity",
        ADMIN_TOKEN,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(cap["availability"], "available");
    assert_eq!(cap["data"]["agent"]["session_count"], 2);
    assert_eq!(cap["data"]["agent"]["free_gpus"], 2);
    assert_eq!(cap["data"]["agent"]["total_gpus"], 2);

    // 5. Submit a zero-Dockerfile Run on `colab-a100` via cloud::Service and execute it!
    let create_req: ml_exp_core::cloud::run::Create = serde_json::from_value(json!({
        "run_id": "colab-smoke-1",
        "runtime_id": runtime_id,
        "executor": "colab-a100",
        "code_source_id": f.code_source_id,
        "command": ["python3", "train.py"],
        "resources": {"gpus": 1, "cpus": 8, "memory_gb": 32},
        "walltime_seconds": 3600,
        "seed": 42
    }))
    .unwrap();
    let now = "2026-12-08T16:00:00Z";
    let expires = "2026-12-08T18:00:00Z";
    f.cloud.create_run("demo", create_req, now).unwrap();
    let prepared = f
        .cloud
        .prepare(
            "demo",
            "colab-smoke-1",
            Approval {
                max_gpu_hours: 1.0,
                reason: "agent test".into(),
            },
            now,
            expires,
            &"1".repeat(32),
        )
        .unwrap();
    let action_id = prepared["submission_id"].as_str().unwrap().to_owned();
    let executed = f
        .cloud
        .execute(
            &action_id,
            &format!("EXECUTE {action_id}"),
            "colab agent smoke test",
            now,
            &"2".repeat(32),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(executed["execution"]["status"], "VERIFIED");
    assert_eq!(
        executed["cloud_observation"]["observation"]["state"],
        "QUEUED"
    );

    // A legacy session may stay online but cannot claim SDK training.
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/claim",
        &agent_token,
        Some(
            serde_json::to_value(ClaimRequest {
                session_id: sess2,
                free_gpu_indices: vec![0],
                free_cpus: 12,
                free_memory_mb: 80_000,
                disk_avail_bytes: 150 * 1024 * 1024 * 1024,
                supported_runtimes: vec!["host".into()],
                wait_seconds: 0,
                supports_exec: true,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    // 6. Session 1 claims the queued job via `/api/agent/v1/claim`!
    let (st, claim_resp) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/claim",
        &agent_token,
        Some(
            serde_json::to_value(ClaimRequest {
                session_id: sess1.clone(),
                free_gpu_indices: vec![0],
                free_cpus: 12,
                free_memory_mb: 80_000,
                disk_avail_bytes: 150 * 1024 * 1024 * 1024,
                supported_runtimes: vec!["host".into()],
                wait_seconds: 0,
                supports_exec: true,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "claim failed: {claim_resp}");
    let claimed = &claim_resp["job"];
    let job_id = claimed["job_id"].as_str().unwrap().to_owned();
    let lease_id = claimed["lease_id"].as_str().unwrap().to_owned();
    let pkg_token = claimed["package_token"].as_str().unwrap().to_owned();
    assert_eq!(claimed["run_id"], "colab-smoke-1");
    assert_eq!(claimed["assigned_gpu_indices"], json!([0]));

    // 7. Verify worker-exchange serves the frozen Package with host runtime env enabled!
    let (st, pkg) = call_json(
        &f.router,
        Method::GET,
        "/api/worker-exchange/demo/colab-smoke-1/attempt-001/package",
        &pkg_token,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "worker package fetch failed: {pkg}");
    assert_eq!(pkg["storage"]["mount"], "/content/ml-exp");
    assert_eq!(pkg["code_source_id"], f.code_source_id);
    assert!(
        pkg["config"]["runtime_environment"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k == "PATH"),
        "prebuilt agent package must forward ambient PATH via runtime_environment"
    );

    // 8. Stale lease fencing: wrong lease_id MUST fail with 409 STALE_LEASE!
    let (st, err) = call_json(
        &f.router,
        Method::POST,
        &format!("/api/agent/v1/jobs/{job_id}/state"),
        &agent_token,
        Some(
            serde_json::to_value(JobStateReport {
                session_id: sess1.clone(),
                lease_id: "lease_wrong".into(),
                state: AgentJobState::Running,
                exit_code: None,
                reason: None,
                worker_receipt_delivered: false,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT, "expected stale lease 409: {err}");

    // 9. Valid RUNNING -> SUCCEEDED transitions propagate cleanly to cloud::Service::refresh!
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        &format!("/api/agent/v1/jobs/{job_id}/state"),
        &agent_token,
        Some(
            serde_json::to_value(JobStateReport {
                session_id: sess1.clone(),
                lease_id: lease_id.clone(),
                state: AgentJobState::Running,
                exit_code: None,
                reason: None,
                worker_receipt_delivered: false,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = call_json(
        &f.router,
        Method::POST,
        &format!("/api/agent/v1/jobs/{job_id}/state"),
        &agent_token,
        Some(
            serde_json::to_value(JobStateReport {
                session_id: sess1.clone(),
                lease_id: lease_id.clone(),
                state: AgentJobState::Succeeded,
                exit_code: Some(0),
                reason: None,
                worker_receipt_delivered: true,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let refreshed = f
        .cloud
        .refresh(&action_id, now, &std::sync::atomic::AtomicBool::new(false))
        .unwrap();
    assert_eq!(
        refreshed["cloud_observation"]["observation"]["state"],
        "SUCCEEDED"
    );

    // 10. Drain executor & revoke token -> heartbeat returns disconnect=true and subsequent calls return 401!
    let (st, drain_resp) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/colab-a100/drain",
        ADMIN_TOKEN,
        Some(json!({"draining": true})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(drain_resp["draining"], true);

    let (st, hb) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/heartbeat",
        &agent_token,
        Some(
            serde_json::to_value(HeartbeatRequest {
                session_id: sess1.clone(),
                draining: false,
                uptime_secs: 30,
                seconds_until_deadline: Some(35970),
                gpus: vec![GpuHeartbeat {
                    index: 0,
                    memory_used_mb: 100,
                    memory_free_mb: 40860,
                    utilization_pct: Some(0),
                    external_busy: false,
                    leased_by_job_id: None,
                }],
                disk_avail_bytes: 150 * 1024 * 1024 * 1024,
                active_leases: Vec::new(),
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hb["executor_draining"], true);

    let (st, rev) = call_json(
        &f.router,
        Method::DELETE,
        &format!("/api/agents/tokens/{token_id}"),
        ADMIN_TOKEN,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(rev["disconnected_sessions"], 2);

    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/heartbeat",
        &agent_token,
        Some(
            serde_json::to_value(HeartbeatRequest {
                session_id: sess1,
                draining: false,
                uptime_secs: 45,
                seconds_until_deadline: None,
                gpus: Vec::new(),
                disk_avail_bytes: 100,
                active_leases: Vec::new(),
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
}

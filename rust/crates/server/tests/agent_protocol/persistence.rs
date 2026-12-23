//! Sessions that survive a restart.
use super::*;

#[tokio::test]
async fn session_persistence_lease_adoption_and_worker_upgrade_compatibility() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let registry = temp.path().join("registry");
    read_config::initialize(&registry).unwrap();
    let project_file = temp.path().join("project.json");
    let runs_dir = temp.path().join("runs");
    fs::create_dir(&runs_dir).unwrap();
    private(
        &project_file,
        &json!({"schema_version": 1, "project": "demo", "title": "Agent upgrade test", "run_roots": ["runs"]}),
    );
    let settings = read_config::Settings {
        schema_version: 1,
        registry_root: registry.clone(),
        projects_root: None,
        projects: vec![read_config::Project {
            project: "demo".into(),
            project_file,
            run_roots: vec![runs_dir],
            runs: Vec::new(),
            discover_runs: None,
        }],
        source_policy: Some(Policy::default()),
    };
    sources::Service::initialize(&settings).unwrap();
    let src_svc = Arc::new(sources::Service::open(&settings, None).unwrap());
    let bytes = code_archive();
    let published = src_svc
        .publish(
            "demo",
            &mut Cursor::new(&bytes),
            &ml_exp_core::slurm::helper::sha256_bytes(&bytes)[7..],
            "2026-12-11T00:00:00Z",
        )
        .unwrap();
    let code_source_id = published["source_id"].as_str().unwrap().to_owned();

    let signing_key = temp.path().join("worker-signing-key");
    ml_exp_io::write_atomic(
        &signing_key,
        b"synthetic-agent-exchange-key-0000000000000000000",
        true,
    )
    .unwrap();
    let token_file = temp.path().join("admin-token");
    ml_exp_io::write_atomic(&token_file, ADMIN_TOKEN.as_bytes(), true).unwrap();

    let worker_store = temp.path().join("workers");
    fs::create_dir(&worker_store).unwrap();
    fs::set_permissions(&worker_store, fs::Permissions::from_mode(0o700)).unwrap();
    let worker_v1_bytes = b"fake-worker-binary-v0.28.0";
    let worker_v2_bytes = b"fake-worker-binary-v0.29.2";
    let worker_v1_sha = ml_exp_core::slurm::helper::sha256_bytes(worker_v1_bytes);
    let worker_v2_sha = ml_exp_core::slurm::helper::sha256_bytes(worker_v2_bytes);
    ml_exp_io::write_atomic(
        &worker_store.join(&worker_v1_sha[7..]),
        worker_v1_bytes,
        true,
    )
    .unwrap();
    ml_exp_io::write_atomic(
        &worker_store.join(&worker_v2_sha[7..]),
        worker_v2_bytes,
        true,
    )
    .unwrap();
    let builder_sock = temp.path().join("builder.sock");

    let open_instance = |worker_sha: &str| {
        let cloud_cfg = json!({
            "schema_version": 1,
            "enabled": true,
            "allow_run_creation": true,
            "exchange": {
                "public_url": "https://api.example/ml-expd",
                "signing_key_file": signing_key
            },
            "builds": {
                "socket": builder_sock,
                "peer_uid": 0,
                "worker_sha256": worker_sha,
                "worker_store": worker_store
            },
            "backends": []
        });
        let cloud = Arc::new(
            Service::open(
                settings.clone(),
                Settings::from_slice(&serde_json::to_vec(&cloud_cfg).unwrap()).unwrap(),
                src_svc.clone(),
                None,
                Default::default(),
            )
            .unwrap(),
        );
        let api = Arc::new(
            Api::open(settings.clone())
                .unwrap()
                .with_sources(src_svc.clone())
                .unwrap()
                .with_cloud(cloud.clone())
                .unwrap(),
        );
        let auth = Auth::load(&token_file).unwrap();
        (cloud, app(auth, Some(api)))
    };

    Service::initialize(&settings).unwrap();
    let (cloud1, router1) = open_instance(&worker_v1_sha);

    // 1. Create token for `local-5090` and register session 1.
    let (st, tok_resp) = call_json(
        &router1,
        Method::POST,
        "/api/agents/tokens",
        ADMIN_TOKEN,
        Some(json!({
            "executor": "local-5090",
            "work_root": "/home/user/ml-exp",
            "max_gpus": 1,
            "max_cpus": 16,
            "max_memory_gb": 64,
            "ephemeral": false,
            "max_sessions": 1
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let agent_token = tok_resp["token"].as_str().unwrap().to_owned();

    let (st, reg1) = call_json(
        &router1,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "local-5090",
            "box-5090",
            "NVIDIA GeForce RTX 5090",
            "/home/user/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "reg1={reg1}");
    let sess1 = reg1["session_id"].as_str().unwrap().to_owned();
    assert_eq!(reg1["expected_worker_sha256"], worker_v1_sha);

    // 2. Submit & claim a job while server has `worker_v1_sha`.
    let host_rt = ml_exp_core::cloud::agent::prebuilt_runtime(
        "local-5090",
        "host",
        Some(&worker_v1_sha),
        true,
    )
    .unwrap();
    let now = "2026-12-11T04:30:00Z";
    let expires = "2026-12-11T06:30:00Z";
    let create_req: ml_exp_core::cloud::run::Create = serde_json::from_value(json!({
        "run_id": "loc-upgrade-run-1",
        "runtime_id": host_rt.runtime_id,
        "executor": "local-5090",
        "code_source_id": code_source_id,
        "command": ["python3", "train.py"],
        "resources": {"gpus": 1, "cpus": 4, "memory_gb": 16},
        "walltime_seconds": 600,
        "seed": 1
    }))
    .unwrap();
    cloud1.create_run("demo", create_req, now).unwrap();
    let prep = cloud1
        .prepare(
            "demo",
            "loc-upgrade-run-1",
            Approval {
                max_gpu_hours: 1.0,
                reason: "upgrade test".into(),
            },
            now,
            expires,
            &"5".repeat(32),
        )
        .unwrap();
    let action_id = prep["submission_id"].as_str().unwrap().to_owned();
    cloud1
        .execute(
            &action_id,
            &format!("EXECUTE {action_id}"),
            "upgrade test",
            now,
            &"6".repeat(32),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();

    let (st, claim_resp) = call_json(
        &router1,
        Method::POST,
        "/api/agent/v1/claim",
        &agent_token,
        Some(
            serde_json::to_value(ClaimRequest {
                session_id: sess1.clone(),
                free_gpu_indices: vec![0],
                free_cpus: 16,
                free_memory_mb: 64_000,
                disk_avail_bytes: 100 * 1024 * 1024 * 1024,
                supported_runtimes: vec!["host".into()],
                wait_seconds: 0,
                supports_exec: true,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let job_id = claim_resp["job"]["job_id"].as_str().unwrap().to_owned();
    let lease_id = claim_resp["job"]["lease_id"].as_str().unwrap().to_owned();

    let (st, _) = call_json(
        &router1,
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

    let meta = cloud1
        .run_list_meta("demo", "loc-upgrade-run-1", Some("attempt-001"))
        .unwrap()
        .unwrap();
    assert!(meta["agent_timing"]["enqueued_at"].is_string());
    assert!(meta["agent_timing"]["claimed_at"].is_string());
    let filtered = |executor| {
        cloud1
            .run_list_meta_filtered(
                "demo",
                "loc-upgrade-run-1",
                Some("attempt-001"),
                Some(executor),
            )
            .unwrap()
    };
    assert!(filtered("other-executor").is_none());
    let matched = filtered(meta["backend_id"].as_str().unwrap()).unwrap();
    assert_eq!(matched["attempt_id"], meta["attempt_id"]);
    assert_eq!(matched["backend_id"], meta["backend_id"]);

    // 3. Simulate `ml-expd` restart AND `builds.worker_sha256` upgrade to `worker_v2_sha`!
    cloud1.agent_broker().begin_shutdown().unwrap();
    drop(router1);
    drop(cloud1);
    let (cloud2, router2) = open_instance(&worker_v2_sha);

    // 3a. `GET /api/agent/v1/worker-binary` now serves `worker_v2_bytes`!
    let bin_req = Request::builder()
        .method(Method::GET)
        .uri("/api/agent/v1/worker-binary")
        .header("authorization", format!("Bearer {agent_token}"))
        .body(Body::empty())
        .unwrap();
    let bin_resp = router2.clone().oneshot(bin_req).await.unwrap();
    assert_eq!(bin_resp.status(), StatusCode::OK);
    assert_eq!(
        bin_resp
            .headers()
            .get("x-ml-exp-worker-sha256")
            .unwrap()
            .to_str()
            .unwrap(),
        worker_v2_sha
    );
    let bin_body = axum::body::to_bytes(bin_resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(&bin_body[..], worker_v2_bytes);

    // 3b. `sessions.json` persisted `sess1` across the daemon restart: claim with `sess1`
    //     succeeds (204 No Content) instead of 404 AGENT_SESSION_NOT_FOUND!
    let (st, _) = call_json(
        &router2,
        Method::POST,
        "/api/agent/v1/claim",
        &agent_token,
        Some(
            serde_json::to_value(ClaimRequest {
                session_id: sess1.clone(),
                free_gpu_indices: vec![],
                free_cpus: 12,
                free_memory_mb: 48_000,
                disk_avail_bytes: 100 * 1024 * 1024 * 1024,
                supported_runtimes: vec!["host".into()],
                wait_seconds: 0,
                supports_exec: true,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);

    // 3c. Existing Run authored under `worker_v1_sha` remains 100% valid (`get` & `refresh` pass)!
    let view = cloud2.get(&action_id, "2026-12-11T04:35:00Z").unwrap();
    assert_eq!(view["submission_id"], action_id);

    // 4. Agent re-registers from the same host while carrying `active_leases` ->
    //    server adopts `(job_id, lease_id)` onto `sess2` instead of marking it Preempted!
    let mut rereg_payload = sample_register(
        "local-5090",
        "box-5090",
        "NVIDIA GeForce RTX 5090",
        "/home/user/ml-exp",
    );
    rereg_payload["active_leases"] = serde_json::to_value(vec![ActiveLeaseReport {
        job_id: job_id.clone(),
        lease_id: lease_id.clone(),
        state: AgentJobState::Running,
        pid_alive: true,
    }])
    .unwrap();
    let (st, reg2) = call_json(
        &router2,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(rereg_payload),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "reg2={reg2}");
    let sess2 = reg2["session_id"].as_str().unwrap().to_owned();
    assert_ne!(sess1, sess2);

    let refreshed_running = cloud2
        .refresh(
            &action_id,
            "2026-12-11T04:36:00Z",
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(
        refreshed_running["cloud_observation"]["observation"]["state"],
        "RUNNING"
    );

    // 5. Even if an older waiter thread reports terminal `Succeeded` using the old `sess1`
    //    with the valid `(agent_token, lease_id)`, the server accepts it cleanly (no 409 STALE_LEASE)!
    let (st, done_resp) = call_json(
        &router2,
        Method::POST,
        &format!("/api/agent/v1/jobs/{job_id}/state"),
        &agent_token,
        Some(
            serde_json::to_value(JobStateReport {
                session_id: sess1,
                lease_id,
                state: AgentJobState::Succeeded,
                exit_code: Some(0),
                reason: None,
                worker_receipt_delivered: true,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "done_resp={done_resp}");

    let refreshed_done = cloud2
        .refresh(
            &action_id,
            "2026-12-11T04:37:00Z",
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(
        refreshed_done["cloud_observation"]["observation"]["state"],
        "SUCCEEDED"
    );
}

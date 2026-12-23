//! GPU guards, cancellation and diagnostics.
use super::*;

#[tokio::test]
async fn gpu_model_guard_and_cancellation_work() {
    let f = setup();
    let (st, tok_resp) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/tokens",
        ADMIN_TOKEN,
        Some(json!({
            "executor": "colab-a100",
            "work_root": "/content/ml-exp",
            "max_gpus": 1,
            "require_gpu_model": "A100",
            "ephemeral": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let agent_token = tok_resp["token"].as_str().unwrap().to_owned();

    // T4 fallback must be refused when executor requires A100!
    let (st, err) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "colab-a100",
            "colab-t4",
            "Tesla T4",
            "/content/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT, "expected GPU mismatch 409: {err}");

    // A100 registers cleanly!
    let (st, reg) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "colab-a100",
            "colab-a100-1",
            "NVIDIA A100-SXM4-40GB",
            "/content/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let sess = reg["session_id"].as_str().unwrap().to_owned();

    // Submit a job and cancel it BEFORE claim -> immediately transitions to CANCELLED!
    let host_rt =
        ml_exp_core::cloud::agent::prebuilt_runtime("colab-a100", "host", None, true).unwrap();
    let create_req: ml_exp_core::cloud::run::Create = serde_json::from_value(json!({
        "run_id": "colab-cancel-queued",
        "runtime_id": host_rt.runtime_id,
        "executor": "colab-a100",
        "code_source_id": f.code_source_id,
        "command": ["python3", "train.py"],
        "resources": {"gpus": 1, "cpus": 4, "memory_gb": 16},
        "walltime_seconds": 600,
        "seed": 1
    }))
    .unwrap();
    let now = "2026-12-08T16:00:00Z";
    let expires = "2026-12-08T18:00:00Z";
    f.cloud.create_run("demo", create_req, now).unwrap();
    let prep = f
        .cloud
        .prepare(
            "demo",
            "colab-cancel-queued",
            Approval {
                max_gpu_hours: 1.0,
                reason: "agent test".into(),
            },
            now,
            expires,
            &"3".repeat(32),
        )
        .unwrap();
    let action_id = prep["submission_id"].as_str().unwrap().to_owned();
    f.cloud
        .execute(
            &action_id,
            &format!("EXECUTE {action_id}"),
            "cancel test",
            now,
            &"4".repeat(32),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
    let cancelled = f
        .cloud
        .cancel(
            &action_id,
            &format!("CANCEL {action_id}"),
            now,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(
        cancelled["cloud_observation"]["observation"]["state"],
        "CANCELLED"
    );

    // Claim must now return 204 No Content (cancelled job is never handed to agent!).
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/claim",
        &agent_token,
        Some(
            serde_json::to_value(ClaimRequest {
                session_id: sess,
                free_gpu_indices: vec![0],
                free_cpus: 12,
                free_memory_mb: 80_000,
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
}

pub(super) async fn check_listing_hint(f: &Fixture, executor: &str, hidden: bool) {
    for (path, key) in [("/api/agents", "agents"), ("/api/executors", "executors")] {
        let (status, body) = call_json(&f.router, Method::GET, path, ADMIN_TOKEN, None).await;
        assert_eq!(status, StatusCode::OK);
        let row = body[key]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["executor_id"] == executor)
            .unwrap();
        assert_eq!(row["hidden_by_default"], hidden);
    }
}

#[tokio::test]
async fn agent_ephemeral_exec_and_capacity_status_work_end_to_end() {
    let f = setup();

    // 1. Create exact executor token and verify exec fails fast with 503 while offline.
    let (st, tok_resp) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/tokens",
        ADMIN_TOKEN,
        Some(json!({
            "executor": "colab-l4",
            "work_root": "/content/ml-exp",
            "max_gpus": 1,
            "max_cpus": 8,
            "max_memory_gb": 64,
            "ephemeral": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let agent_token = tok_resp["token"].as_str().unwrap().to_owned();

    check_listing_hint(&f, "colab-l4", true).await;
    let (st, offline_err) = call_json(
        &f.router,
        Method::POST,
        "/api/exec",
        ADMIN_TOKEN,
        Some(json!({
            "executor": "colab-l4",
            "command": ["python3", "-c", "print('hi')"]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "body={offline_err}");

    // 2. Register an online v0.27.0 session and verify capacity has top-level status=ONLINE.
    let (st, reg) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some({
            let mut req =
                sample_register("colab-l4", "colab-l4-host", "NVIDIA L4", "/content/ml-exp");
            req["agent_version"] = json!("0.27.0");
            req
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let sess = reg["session_id"].as_str().unwrap().to_owned();

    let cap = f
        .cloud
        .capacity("colab-l4", false, "2026-12-08T18:00:00Z")
        .unwrap();
    assert_eq!(cap["status"], "ONLINE");
    assert_eq!(cap["availability"], "available");

    check_listing_hint(&f, "colab-l4", false).await;

    // 3. Submit an ephemeral exec via POST /api/exec (no Docker image required!).
    let (st, started) = call_json(
        &f.router,
        Method::POST,
        "/api/exec",
        ADMIN_TOKEN,
        Some(json!({
            "executor": "colab-l4",
            "command": ["python3", "-c", "print('hello from colab exec')"],
            "cpus": 2,
            "memory_gb": 4
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={started}");
    assert_eq!(started["kind"], "agent");
    assert_eq!(started["state"], "QUEUED");
    let exec_id = started["exec_id"].as_str().unwrap().to_owned();

    // 4. An older v0.26.0 agent (`supports_exec: false`) must NOT receive the exec payload.
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/claim",
        &agent_token,
        Some(
            serde_json::to_value(ClaimRequest {
                session_id: sess.clone(),
                free_gpu_indices: vec![],
                free_cpus: 0,
                free_memory_mb: 0,
                disk_avail_bytes: 100 * 1024 * 1024 * 1024,
                supported_runtimes: vec!["host".into()],
                wait_seconds: 0,
                supports_exec: false,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);

    // 5. v0.27.0 agent (`supports_exec: true`) claims the exec even with 0 free GPUs!
    let (st, claimed) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/claim",
        &agent_token,
        Some(
            serde_json::to_value(ClaimRequest {
                session_id: sess.clone(),
                free_gpu_indices: vec![],
                free_cpus: 0,
                free_memory_mb: 0,
                disk_avail_bytes: 100 * 1024 * 1024 * 1024,
                supported_runtimes: vec!["host".into()],
                wait_seconds: 0,
                supports_exec: true,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={claimed}");
    assert!(claimed["job"].is_null());
    assert_eq!(claimed["exec"]["exec_id"], exec_id);
    let lease_id = claimed["exec"]["lease_id"].as_str().unwrap().to_owned();

    // 6. Stale lease on exec state is refused with 409.
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        &format!("/api/agent/v1/exec/{exec_id}/state"),
        &agent_token,
        Some(
            serde_json::to_value(ExecStateReport {
                session_id: sess.clone(),
                lease_id: "lease_wrong".into(),
                state: AgentJobState::Running,
                exit_code: None,
                log_lines: vec!["bad".into()],
                replace_logs: false,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT);

    // 7. Stream logs and complete exec cleanly.
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        &format!("/api/agent/v1/exec/{exec_id}/state"),
        &agent_token,
        Some(
            serde_json::to_value(ExecStateReport {
                session_id: sess.clone(),
                lease_id: lease_id.clone(),
                state: AgentJobState::Running,
                exit_code: None,
                log_lines: vec!["line 1".into()],
                replace_logs: false,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = call_json(
        &f.router,
        Method::POST,
        &format!("/api/agent/v1/exec/{exec_id}/state"),
        &agent_token,
        Some(
            serde_json::to_value(ExecStateReport {
                session_id: sess,
                lease_id,
                state: AgentJobState::Succeeded,
                exit_code: Some(0),
                log_lines: vec!["hello from colab exec".into()],
                replace_logs: false,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 8. GET /api/exec/{id} returns full streamed logs and exit_code=0.
    let (st, polled) = call_json(
        &f.router,
        Method::GET,
        &format!("/api/exec/{exec_id}?lines=100"),
        ADMIN_TOKEN,
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={polled}");
    assert_eq!(polled["kind"], "agent");
    assert_eq!(polled["state"], "SUCCEEDED");
    assert_eq!(polled["exit_code"], 0);
    assert_eq!(polled["logs"], json!(["line 1", "hello from colab exec"]));
}

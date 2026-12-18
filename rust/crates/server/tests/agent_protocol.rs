//! End-to-end HTTP & Service integration tests for the Reverse-Pull Worker Agent
//! protocol (`/api/agent/v1/*` and `/api/agents/*`).
use axum::{
    body::Body,
    http::{Method, Request, StatusCode},
};
use ml_exp_core::{
    cloud::agent::{
        ActiveLeaseReport, AgentJobState, ClaimRequest, ExecStateReport, GpuHeartbeat,
        GpuInventory, HeartbeatRequest, JobStateReport, RegisterRequest,
    },
    first_submission::native::Approval,
    sources::Policy,
};
use ml_exp_server::{
    Auth,
    api::Api,
    app,
    cloud_runs::{Service, Settings},
    read_config, sources,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Cursor, os::unix::fs::PermissionsExt, sync::Arc};
use tower::ServiceExt;

const ADMIN_TOKEN: &str = "admin-token-0123456789abcdef0123456789abcdef";

fn private(path: &std::path::Path, value: &Value) {
    ml_exp_io::write_atomic(path, &serde_json::to_vec(value).unwrap(), true).unwrap();
}

fn code_archive() -> Vec<u8> {
    let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let mut tar = tar::Builder::new(encoder);
    let mut header = tar::Header::new_gnu();
    let body = b"print('hello from colab agent')\n";
    header.set_size(body.len() as u64);
    header.set_mode(0o500);
    header.set_cksum();
    tar.append_data(&mut header, "train.py", &body[..]).unwrap();
    tar.into_inner().unwrap().finish().unwrap()
}

struct Fixture {
    _temp: tempfile::TempDir,
    router: axum::Router,
    cloud: Arc<Service>,
    code_source_id: String,
}

fn setup() -> Fixture {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let registry = temp.path().join("registry");
    read_config::initialize(&registry).unwrap();
    let project_file = temp.path().join("project.json");
    let runs_dir = temp.path().join("runs");
    fs::create_dir(&runs_dir).unwrap();
    private(
        &project_file,
        &json!({"schema_version": 1, "project": "demo", "title": "Agent test", "run_roots": ["runs"]}),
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
            "2026-12-08T00:00:00Z",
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

    // Agent-only cloud config: ZERO static PAI backends required!
    let cloud_cfg = json!({
        "schema_version": 1,
        "enabled": true,
        "allow_run_creation": true,
        "exchange": {
            "public_url": "https://api.example/ml-expd",
            "signing_key_file": signing_key
        },
        "backends": []
    });
    Service::initialize(&settings).unwrap();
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
        Api::open(settings)
            .unwrap()
            .with_sources(src_svc)
            .unwrap()
            .with_cloud(cloud.clone())
            .unwrap(),
    );
    let auth = Auth::load(&token_file).unwrap();
    let router = app(auth, Some(api));
    Fixture {
        _temp: temp,
        router,
        cloud,
        code_source_id,
    }
}

async fn call_json(
    router: &axum::Router,
    method: Method,
    path: &str,
    token: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header("authorization", format!("Bearer {token}"));
    let req = if let Some(b) = body {
        builder = builder.header("content-type", "application/json");
        builder
            .body(Body::from(serde_json::to_vec(&b).unwrap()))
            .unwrap()
    } else {
        builder.body(Body::empty()).unwrap()
    };
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)}))
    };
    (status, val)
}

fn sample_register(executor_id: &str, host: &str, gpu_name: &str, work_root: &str) -> Value {
    serde_json::to_value(RegisterRequest {
        executor_id: executor_id.into(),
        hostname: host.into(),
        agent_version: env!("CARGO_PKG_VERSION").into(),
        worker_sha256: format!("sha256:{}", "a".repeat(64)),
        work_root: work_root.into(),
        ephemeral: true,
        max_concurrent_jobs: 1,
        gpus: vec![GpuInventory {
            index: 0,
            uuid: format!("GPU-{host}-0"),
            name: gpu_name.into(),
            memory_total_mb: 40960,
            memory_free_mb: 40500,
        }],
        cpu_count: 12,
        memory_total_mb: 85_400,
        disk_total_bytes: 200 * 1024 * 1024 * 1024,
        disk_avail_bytes: 160 * 1024 * 1024 * 1024,
        runtimes: Vec::new(),
        shared_datasets: Vec::new(),
        session_deadline_unix: Some(time::OffsetDateTime::now_utc().unix_timestamp() + 36_000),
        labels: BTreeMap::from([("provider".into(), "google-colab".into())]),
        active_leases: Vec::new(),
    })
    .unwrap()
}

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

async fn check_listing_hint(f: &Fixture, executor: &str, hidden: bool) {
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

#[tokio::test]
async fn provisioner_standby_heartbeat_and_tpu_auto_enrollment_work() {
    let f = setup();

    // 1. Create a `colab-` prefix token.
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
            "max_sessions": 4
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let agent_token = tok_resp["token"].as_str().unwrap().to_owned();

    // 2. Operator provisioner (`google-colab-cli`) sends STANDBY heartbeat for GPU & TPU executors.
    let (st, hb) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/provisioner/heartbeat",
        ADMIN_TOKEN,
        Some(json!({
            "provider": "google-colab-cli",
            "executors": ["colab-tpu-v5e1", "colab-h100"],
            "balance_cu": 98.5,
            "usage_rate_hr": 5.37,
            "active_vms": 0,
            "max_vms": 2,
            "ttl_secs": 60
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "hb={hb}");
    assert_eq!(hb["ok"], true);
    assert_eq!(
        hb["enrolled_executors"],
        json!(["colab-tpu-v5e1", "colab-h100"])
    );

    // 3. Capacity immediately reports STANDBY + available + live Compute Units telemetry!
    let cap = f
        .cloud
        .capacity("colab-tpu-v5e1", false, "2026-12-08T18:45:00Z")
        .unwrap();
    assert_eq!(cap["status"], "STANDBY");
    check_listing_hint(&f, "colab-tpu-v5e1", false).await;
    assert_eq!(cap["availability"], "available");
    assert_eq!(cap["data"]["agent"]["autoscale_ready"], true);
    assert_eq!(
        cap["data"]["agent"]["provisioner"]["provider"],
        "google-colab-cli"
    );
    assert_eq!(cap["data"]["agent"]["provisioner"]["balance_cu"], 98.5);

    // 4. Agent token CANNOT call operator provisioner heartbeat (strict 401 isolation).
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/provisioner/heartbeat",
        &agent_token,
        Some(json!({
            "provider": "rogue",
            "executors": ["colab-tpu-v5e1"]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // 5. Register a Colab TPU v6e1 with `executor_id: "auto"` -> auto-enrolls `colab-tpu-v6e1`!
    let (st, reg) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "auto",
            "colab-tpu-host",
            "Google TPU v6e1",
            "/content/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "reg={reg}");
    assert_eq!(reg["executor_id"], "colab-tpu-v6e1");
    let cap_v6 = f
        .cloud
        .capacity("colab-tpu-v6e1", false, "2026-12-08T18:45:00Z")
        .unwrap();
    assert_eq!(cap_v6["status"], "ONLINE");
    assert_eq!(
        cap_v6["data"]["agent"]["gpu_models"],
        json!(["Google TPU v6e1"])
    );
}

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

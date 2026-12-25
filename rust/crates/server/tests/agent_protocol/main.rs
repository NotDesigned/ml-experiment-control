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
    backends::cloud::service::{Service, Settings},
    read_config, sources,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Cursor, os::unix::fs::PermissionsExt, sync::Arc};
use tower::ServiceExt;

mod enrolment;
mod execution;
mod persistence;
mod standby;
mod tokens;
use execution::check_listing_hint;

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

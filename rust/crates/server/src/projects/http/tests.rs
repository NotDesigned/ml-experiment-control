use super::*;
use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode},
};
use serde_json::json;
use std::fs;
use tower::ServiceExt;
const TOKEN: &str = "synthetic-lifecycle-http-secret-0000000000000000";
fn body(value: Value) -> Result<Bytes, BytesRejection> {
    Ok(Bytes::from(serde_json::to_vec(&value).unwrap()))
}
#[test]
fn lifecycle_body_validation_is_strict_and_never_echoes_payloads() {
    for value in [
        json!({}),
        json!({"project_file":"/approved","source":{"manifest_path":"/other"}}),
        json!({"source":{"kind":"url","manifest_path":"/private"}}),
        json!({"project_file":"","expected_revision":0}),
        json!({"project_file":"/private","expected_revision":true}),
        json!({"project_file":"/private","expected_revision":1.0}),
        json!({"project_file":"/private","token":"must-never-echo"}),
    ] {
        let result = request::<RegisterRequest>(body(value)).and_then(RegisterRequest::path);
        assert_eq!(
            result.err().unwrap().code,
            "INVALID_PROJECT_LIFECYCLE_REQUEST"
        );
    }
    for value in [
        json!({"project_file":"/approved","expected_revision":0}),
        json!({"source":{"kind":"daemon_path","manifest_path":"/approved"}}),
        json!({"source":{"manifest_path":"/approved"}}),
    ] {
        assert_eq!(
            request::<RegisterRequest>(body(value))
                .unwrap()
                .path()
                .unwrap()
                .0,
            "/approved"
        );
    }
    assert!(
        request::<LifecycleRequest>(body(json!({"reason":"x".repeat(4001)})))
            .unwrap()
            .validate()
            .is_err()
    );
    assert!(
        request::<LifecycleRequest>(body(
            json!({"reason":"汉".repeat(4000),"expected_revision":1})
        ))
        .unwrap()
        .validate()
        .is_ok()
    );
    assert!(
        request::<LifecycleRequest>(Ok(Bytes::from_static(
            b"{\"reason\":\"one\",\"reason\":\"two\"}"
        )))
        .is_err()
    );
    assert!(request::<LifecycleRequest>(Ok(Bytes::from(vec![b'x'; MAX_BODY + 1]))).is_err());
}

struct Fixture {
    temp: tempfile::TempDir,
    service: Arc<Service>,
    router: Router,
    project: String,
}
impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let registry = temp.path().join("registry");
        crate::read_config::initialize(&registry).unwrap();
        let project = temp.path().join("demo/project.json");
        fs::create_dir_all(temp.path().join("demo/runs")).unwrap();
        ml_exp_io::write_atomic(&project,&serde_json::to_vec(&json!({"schema_version":1,"project":"demo","title":"Synthetic lifecycle","run_roots":["runs"]})).unwrap(),true).unwrap();
        let settings=crate::read_config::Settings::from_json(&serde_json::to_vec(&json!({"schema_version":1,"registry_root":registry,"projects":[{"project":"demo","project_file":project,"run_roots":[temp.path().join("demo/runs")]}]})).unwrap()).unwrap();
        Service::initialize(&settings, "2026-10-27T00:00:00Z", &"1".repeat(32)).unwrap();
        let service = Arc::new(Service::open(&settings).unwrap());
        let api = crate::api::Api::open(settings)
            .unwrap()
            .with_lifecycle(service.clone())
            .unwrap();
        let router = crate::app(
            crate::Auth {
                token: TOKEN.into(),
            },
            Some(Arc::new(api)),
        );
        Self {
            temp,
            service,
            router,
            project: project.to_str().unwrap().into(),
        }
    }
    async fn raw(
        &self,
        method: Method,
        path: &str,
        bytes: Vec<u8>,
        auth: bool,
    ) -> (StatusCode, Value) {
        let mut request = Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json");
        if auth {
            request = request.header("authorization", format!("Bearer {TOKEN}"));
        }
        let response = self
            .router
            .clone()
            .oneshot(request.body(Body::from(bytes)).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), crate::read_model::MAX_RESPONSE_BYTES)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(!value.to_string().contains(TOKEN));
        (status, value)
    }
    async fn post(&self, path: &str, value: Value) -> (StatusCode, Value) {
        self.raw(
            Method::POST,
            path,
            serde_json::to_vec(&value).unwrap(),
            true,
        )
        .await
    }
    async fn get(&self, path: &str) -> Value {
        let (status, value) = self.raw(Method::GET, path, Vec::new(), true).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        value
    }
    fn files(&self) -> (Vec<u8>, Vec<u8>) {
        (
            fs::read(self.temp.path().join("registry/projects/registry.json")).unwrap(),
            fs::read(self.temp.path().join("registry/projects/events.jsonl")).unwrap(),
        )
    }
}
#[tokio::test]
async fn native_lifecycle_routes_preserve_cas_authority_and_active_health_without_jobs() {
    let fixture = Fixture::new();
    let initial = fixture.files();
    let health = fixture.get("/api/health").await;
    assert_eq!(health["projects"], 1);
    assert_eq!(health["scheduler_mutations"], false);
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("project-lifecycle.v1"))
    );
    let listed = fixture.get("/api/project-lifecycle").await;
    assert_eq!(listed["durability"]["revision"], 1);
    assert_eq!(fixture.files(), initial); // ordinary GET never repairs/writes
    let (status, value) = fixture
        .post(
            "/api/project-lifecycle/demo/pause",
            json!({"expected_revision":1}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["active"], false);
    assert_eq!(fixture.get("/api/health").await["projects"], 0);
    assert_eq!(fixture.get("/api/projects").await, json!([]));
    let paused = fixture.files();
    assert_eq!(
        fixture
            .post(
                "/api/project-lifecycle/demo/resume",
                json!({"expected_revision":1})
            )
            .await
            .0,
        StatusCode::CONFLICT
    );
    assert_eq!(fixture.files(), paused);
    for (action, reason, revision) in [
        ("resume", "", 2),
        ("archive", "completed", 3),
        ("restore", "", 4),
        ("resume", "", 5),
        ("unregister", "retire tracking", 6),
    ] {
        let (status, value) = fixture
            .post(
                &format!("/api/project-lifecycle/demo/{action}"),
                json!({"reason":reason,"expected_revision":revision}),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{action}: {value}");
    }
    assert_eq!(fixture.get("/api/health").await["projects"], 0);
    let (status,value)=fixture.post("/api/project-lifecycle/register",json!({"source":{"kind":"daemon_path","manifest_path":fixture.project},"expected_revision":7})).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(fixture.get("/api/health").await["projects"], 1);
    assert_eq!(
        fixture
            .post(
                "/api/project-lifecycle/unregister-all",
                json!({"expected_revision":8})
            )
            .await
            .0,
        StatusCode::OK
    );
    assert!(fixture.service.snapshot().unwrap().projects.is_empty());
    assert_eq!(fixture.get("/api/health").await["projects"], 0);
}
#[tokio::test]
async fn rejected_http_bodies_auth_queries_and_paths_do_not_mutate_or_echo() {
    let fixture = Fixture::new();
    let initial = fixture.files();
    let response = fixture
        .raw(
            Method::POST,
            "/api/project-lifecycle/demo/pause",
            b"{}".to_vec(),
            false,
        )
        .await;
    assert_eq!(response.0, StatusCode::UNAUTHORIZED);
    for (path, value, expected) in [
        (
            "/api/project-lifecycle/demo/pause",
            json!({"reason":TOKEN,"unknown":"discard"}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/api/project-lifecycle/demo/pause?token=not-accepted",
            json!({}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/api/project-lifecycle/demo/remove-database",
            json!({}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/api/project-lifecycle/register",
            json!({"project_file":"/unapproved/private/credential-path"}),
            StatusCode::CONFLICT,
        ),
        (
            "/api/project-lifecycle/unknown/pause",
            json!({}),
            StatusCode::NOT_FOUND,
        ),
    ] {
        let (status, value) = fixture.post(path, value).await;
        assert_eq!(status, expected, "{path}: {value}");
        assert!(
            !value
                .to_string()
                .contains("/unapproved/private/credential-path")
        );
    }
    assert_eq!(
        fixture
            .raw(
                Method::POST,
                "/api/project-lifecycle/demo/pause",
                vec![b'x'; MAX_BODY + 1],
                true
            )
            .await
            .0,
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert_eq!(
        fixture
            .raw(
                Method::POST,
                "/api/project-lifecycle/demo/pause",
                b"{\"reason\":\"one\",\"reason\":\"two\"}".to_vec(),
                true
            )
            .await
            .0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(fixture.files(), initial);
}
#[tokio::test]
async fn managed_project_creation_is_idempotent_and_immediately_usable() {
    let unconfigured = Fixture::new();
    let unconfigured_health = unconfigured.get("/api/health").await;
    assert!(
        !unconfigured_health["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("project-creation.v1"))
    );
    let (status, value) = unconfigured
        .post("/api/projects", json!({"project": "r-gdn"}))
        .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{value}");
    assert_eq!(value["code"], "PROJECT_CREATION_NOT_CONFIGURED");

    let temp = tempfile::tempdir().unwrap();
    let registry = temp.path().join("registry");
    crate::read_config::initialize(&registry).unwrap();
    let projects_root = temp.path().join("projects");
    ml_exp_io::create_private_dir(&projects_root).unwrap();
    let settings = crate::read_config::Settings::from_json(
        &serde_json::to_vec(&json!({
            "schema_version": 1,
            "registry_root": registry,
            "projects_root": projects_root,
            "projects": [],
        }))
        .unwrap(),
    )
    .unwrap();
    Service::initialize(&settings, "2026-10-27T00:00:00Z", &"1".repeat(32)).unwrap();
    let service = Arc::new(Service::open(&settings).unwrap());
    let api = crate::api::Api::open(settings)
        .unwrap()
        .with_lifecycle(service.clone())
        .unwrap();
    let fixture = Fixture {
        temp,
        service,
        router: crate::app(
            crate::Auth {
                token: TOKEN.into(),
            },
            Some(Arc::new(api)),
        ),
        project: String::new(),
    };
    let health = fixture.get("/api/health").await;
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("project-creation.v1"))
    );
    for bad in ["", "../escape", "a/b", ".hidden"] {
        let (status, value) = fixture.post("/api/projects", json!({"project": bad})).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad}: {value}");
        assert_eq!(value["code"], "INVALID_PROJECT_CREATE_REQUEST");
    }
    let (status, created) = fixture
        .post(
            "/api/projects",
            json!({"project": "r-gdn", "title": "R-GDN"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{created}");
    assert_eq!(created["created"], true);
    assert_eq!(created["project"]["project"], "r-gdn");
    assert_eq!(created["project"]["state"], "ACTIVE");
    assert_eq!(created["project"]["source"], "ONBOARDING");

    let (status, repeated) = fixture
        .post("/api/projects", json!({"project": "r-gdn"}))
        .await;
    assert_eq!(status, StatusCode::OK, "{repeated}");
    assert_eq!(repeated["created"], false);
    assert_eq!(repeated["project"]["state"], "ACTIVE");

    let listed = fixture.get("/api/projects").await;
    assert_eq!(
        listed,
        json!([{"project": "r-gdn", "title": "R-GDN", "run_counts": {}, "attention_count": 0}])
    );

    let (status, local) = fixture
        .post(
            "/api/projects/r-gdn/local-runs",
            json!({
                "run_id": "smoke-001",
                "execution_id": "0123456789abcdef0123456789abcdef",
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{local}");
    assert_eq!(local["run_id"], "smoke-001");
}

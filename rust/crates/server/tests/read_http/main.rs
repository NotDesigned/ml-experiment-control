//! Real TCP acceptance of the isolated native read service and native client.
//! All manifests, journals and credentials are synthetic private temp fixtures.
use ml_exp_client::{Client, Error as ClientError, observation::Selection, read, status, watch};
use ml_exp_core::records::{Event, normalized_metric};
use ml_exp_server::{Auth, api::Api, read_config, records};
use serde_json::{Value, json};
use std::{
    cell::Cell,
    fs,
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    os::unix::fs::{PermissionsExt, symlink},
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Duration,
};

mod clients;

const TOKEN: &str = "synthetic-native-http-token-0000000000000000000000";

fn private_directory(path: &Path) {
    fs::create_dir_all(path).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}
fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}

struct Fixture {
    _temp: tempfile::TempDir,
    project: PathBuf,
    registry: PathBuf,
    token: PathBuf,
    workspace: String,
    manifest: Value,
    journal_config: Value,
}
impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let project = temp.path().join("demo");
        private_directory(&project);
        private_directory(&project.join("runs"));
        private_directory(&project.join("runs/train"));
        private_directory(&project.join("runs/train/attempts"));
        write_json(
            &project.join("project.json"),
            &json!({"schema_version":1,"project":"demo","title":"Synthetic science"}),
        );
        let evaluation = json!({"protocol_id":"synthetic-protocol-v1"});
        let manifest = json!({"schema_version":1,"project":"demo","run_id":"train",
            "source_id":"source.fixture","image_id":"sha256:fixture","config_path":"config.json","seed":42,"campaign":"fixture",
            "created_at":"2026-10-27T00:00:00Z","evaluation":evaluation,"parameters":{"lr":0.001},
            "resources":{"gpus":1},"container":{"runtime_id":"runtime.fixture"},"backend":{"kind":"slurm"},"inputs":[]});
        write_json(&project.join("runs/train/manifest.json"), &manifest);
        for (attempt, state) in [("attempt-001", "SUCCEEDED"), ("attempt-002", "RUNNING")] {
            let directory = project.join("runs/train/attempts").join(attempt);
            private_directory(&directory);
            let mut attempt_manifest = manifest.clone();
            attempt_manifest["attempt_id"] = json!(attempt);
            write_json(&directory.join("attempt.json"), &attempt_manifest);
            write_json(
                &directory.join("status.json"),
                &json!({"project":"demo","run_id":"train","attempt_id":attempt,"state":state,
                "updated_at":"2026-10-27T00:03:00Z"}),
            );
            fs::write(
                directory.join("stdout.log"),
                format!("{attempt} exact output\n"),
            )
            .unwrap();
            fs::write(directory.join("stderr.log"), b"synthetic diagnostic\n").unwrap();
        }
        let registry = temp.path().join("registry");
        let workspace = read_config::initialize(&registry).unwrap();
        let token = temp.path().join("token");
        fs::write(&token, TOKEN).unwrap();
        fs::set_permissions(&token, fs::Permissions::from_mode(0o600)).unwrap();
        let journal_config = json!({"ml_expd":{"project":"demo","run_id":"train","source_id":manifest["source_id"],
            "image_id":manifest["image_id"],"resources":manifest["resources"],"evaluation":evaluation,
            "parameters":manifest["parameters"],"runtime_id":"runtime.fixture","backend":"slurm","inputs":[]}});
        let fixture = Self {
            _temp: temp,
            project,
            registry,
            token,
            workspace,
            manifest,
            journal_config,
        };
        fixture.current("attempt-001");
        fixture
    }
    fn run(&self) -> PathBuf {
        self.project.join("runs/train")
    }
    fn current(&self, attempt: &str) {
        write_json(
            &self.run().join("status.json"),
            &json!({"project":"demo","run_id":"train","attempt_id":attempt,
            "state":if attempt=="attempt-001"{"SUCCEEDED"}else{"RUNNING"},"updated_at":"2026-10-27T00:03:00Z"}),
        );
    }
    fn settings(&self) -> read_config::Settings {
        read_config::Settings::from_json(&serde_json::to_vec(&json!({"schema_version":1,"registry_root":self.registry,
            "projects":[{"project":"demo","project_file":self.project.join("project.json"),"run_roots":[self.project.join("runs")],
                "runs":[{"run_id":"train","root_index":0,"relative_components":["train"]}]}]})).unwrap()).unwrap()
    }
    fn journal(&self, seed: &str, config: &Value) {
        let store = records::Store::open(&self.registry, seed).unwrap();
        let guard = store.guard("demo", "train").unwrap();
        store
            .bind(&guard, &json!({"enabled":false}), config)
            .unwrap();
        for (attempt, value) in [("attempt-001", 2.5), ("attempt-002", 9.0)] {
            let scope = store.scope(&guard, attempt).unwrap();
            for (index, variant) in ["left", "right"].into_iter().enumerate() {
                let metric = json!({"name":"validation/loss","unit":"nats/token","value":value+index as f64,"step":7,
                    "variant_id":variant,"protocol_id":"synthetic-protocol-v1","dataset_id":"dataset.fixture","checkpoint_id":"checkpoint.fixture",
                    "numerator":250,"denominator":100});
                store
                    .append(
                        &guard,
                        &scope,
                        &[Event {
                            event_id: format!("{attempt}-{variant}"),
                            payload: normalized_metric(&metric, config).unwrap(),
                        }],
                    )
                    .unwrap();
            }
        }
    }
    fn journal_matching(&self) {
        self.journal(&self.workspace, &self.journal_config);
    }
    fn server(&self) -> Server {
        Server::start(
            Auth::load(&self.token).unwrap(),
            Api::open(self.settings()).unwrap(),
        )
    }
}

struct Server {
    address: SocketAddr,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<thread::JoinHandle<()>>,
}
impl Server {
    fn start(auth: Auth, api: Api) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let thread = thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async move {
                    let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                    let router = axum::Router::new()
                        .nest("/ml-expd", ml_exp_server::app(auth, Some(Arc::new(api))));
                    let serving =
                        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
                    let _ = stopped.await;
                    serving.abort();
                    let _ = serving.await;
                });
        });
        Self {
            address,
            stop: Some(stop),
            thread: Some(thread),
        }
    }
    fn client(&self) -> Client {
        Client::new(&format!("http://{}/ml-expd", self.address), TOKEN.into()).unwrap()
    }
    fn raw(&self, path: &str, headers: &str) -> (u16, Value) {
        self.request("GET", path, headers, "")
    }
    fn request(&self, method: &str, path: &str, headers: &str, body: &str) -> (u16, Value) {
        let mut connection = TcpStream::connect(self.address).unwrap();
        connection
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        connection
            .set_write_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        write!(
            connection,
            "{method} /ml-expd{path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Length: {}\r\n{headers}\r\n{body}",
            self.address,body.len()
        )
        .unwrap();
        let mut bytes = Vec::new();
        connection
            .take(8 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(bytes.len() <= 8 * 1024 * 1024);
        let split = bytes.windows(4).position(|v| v == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&bytes[..split]).unwrap();
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        let body = &bytes[split + 4..];
        (
            status,
            if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(body).unwrap()
            },
        )
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}
fn selected(attempt: Option<&str>) -> Selection<'_> {
    Selection {
        project: Some("demo"),
        run: Some("train"),
        attempt,
    }
}
fn headers() -> String {
    format!("Authorization: Bearer {TOKEN}\r\n")
}

#[test]
fn saved_submission_reads_committed_identity_without_bootstrap_or_latest_guess() {
    use ml_exp_server::operations;
    let fixture = Fixture::new();
    let actions = operations::Store::open(fixture.registry.join("actions")).unwrap();
    let id = "action-0123456789abcdef";
    let plan = json!({"action_id":id,"scope":{"project":"demo","scope_type":"run","object_id":"train"},
        "run_id":"train","attempt_id":"attempt-001","operation":"SUBMIT_RUN","ready":true,
        "gate_expires_at":"2100-01-01T00:00:00Z", "request_digest":format!("sha256:{}","a".repeat(64)),
        "intent_digest":format!("sha256:{}","b".repeat(64)),"command_preview":["do not expose"],
        "preflight_summary":{"git_commit":"frozen-commit"}});
    let prepared = actions
        .save_plan(&plan, "2026-10-28T00:00:00Z", &"1".repeat(32))
        .unwrap();
    let before_events = actions.database().journal(id, 100).unwrap();
    fixture.current("attempt-002");
    for _restart in 0..2 {
        let server = fixture.server();
        let client = server.client();
        let health = client.health().unwrap();
        let submission = client.get(&format!("/api/submissions/{id}")).unwrap();
        assert_eq!(submission["attempt_id"], "attempt-001");
        assert_eq!(submission["status"], "PREPARED");
        assert_eq!(submission["next_action"], "EXECUTE");
        assert!(submission.get("command_preview").is_none());
        let saved = json!({"server":format!("http://{}/ml-expd", server.address),"project":"demo","run_id":"train", "config_sha256":"synthetic",
            "submission":{"submission_id":id,"attempt_id":"attempt-001"}});
        let selected = Selection {
            project: None,
            run: None,
            attempt: None,
        };
        let view = status::observe(&client, &health, Some(&saved), selected, true).unwrap();
        assert_eq!(view["attempt_id"], "attempt-001");
        assert_eq!(view["preparation"]["status"], "PREPARED");
        let selected = Selection {
            project: None,
            run: None,
            attempt: None,
        };
        let logs = read::observe(
            &client,
            Some(&saved),
            selected,
            read::View::Logs {
                stream: "both".into(),
                lines: 80,
                head: false,
            },
        )
        .unwrap();
        assert!(logs.to_string().contains("attempt-001 exact output"));
        assert!(!logs.to_string().contains("attempt-002 exact output"));
        assert_eq!(
            actions.observe(id).unwrap()["execution"],
            prepared["execution"]
        );
        assert_eq!(actions.database().journal(id, 100).unwrap(), before_events);
        for bad in ["action-../bad", "action-a", "action-AAAAAAAAAAAAAAAA"] {
            let (_, body) = server.raw(&format!("/api/submissions/{bad}"), &headers());
            assert!(body.get("detail").is_some());
        }
        assert_eq!(
            server
                .raw(&format!("/api/submissions/{id}?repair=true"), &headers())
                .0,
            422
        );
        assert_eq!(server.raw(&format!("/api/submissions/{id}"), "").0, 401);
    }
    let mut foreign = plan.clone();
    foreign["action_id"] = json!("action-1111111111111111");
    foreign["scope"]["project"] = json!("foreign");
    actions
        .save_plan(&foreign, "2026-10-28T00:00:00Z", &"2".repeat(32))
        .unwrap();
    let server = fixture.server();
    assert_eq!(
        server
            .raw("/api/submissions/action-1111111111111111", &headers())
            .0,
        404
    );
    drop(server);
    let fence = ml_exp_server::deletion::RunFence::new(&fixture.registry);
    let guard = fence.exclusive(true).unwrap();
    guard
        .mark(
            "demo",
            "train",
            &serde_json::Map::new(),
            "2026-10-28T00:00:00Z",
        )
        .unwrap();
    drop(guard);
    let server = fixture.server();
    assert_eq!(
        server.raw(&format!("/api/submissions/{id}"), &headers()).0,
        409
    );
}
fn http_failure(error: ClientError, status: u16) -> Box<ml_exp_core::diagnostic::HttpFailure> {
    let ClientError::Http(error) = error else {
        panic!("expected HTTP failure: {error}")
    };
    assert_eq!(error.status, status);
    error
}

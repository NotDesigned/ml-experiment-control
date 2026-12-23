//! Refused preparations and the fake object store.
use super::*;

#[tokio::test]
async fn a_slurm_refusal_during_a_preparation_reaches_the_client_with_its_own_code() {
    // Run creation is off for this Project, which only Slurm knows.
    let f = Fixture::new(Kind::Pai);
    let side = slurm_preparation_side(&f, false);
    let app = routing_app(
        &f,
        routing_api(&f, Some(side.slurm.clone()), Some(side.cloud.clone())),
    );
    let request = slurm_preparation(&side.runtime_id, REQUEST_A, "disabled");
    let (show, advance, body) = prepared_over_http(&app, &request).await;
    let (status, refused) = routed(&app, "POST", &advance, &body).await;
    assert_eq!(
        (status, refused["code"].as_str()),
        (403, Some("RUN_CREATION_DISABLED"))
    );
    let (_, shown) = routed(&app, "GET", &show, "").await;
    assert_eq!(shown["submission"], Value::Null);

    // The request is valid until it meets this backend's limits, so admission
    // refuses it here, the same way direct Run creation does.
    let f = Fixture::new(Kind::Pai);
    let side = slurm_preparation_side(&f, true);
    let app = routing_app(
        &f,
        routing_api(&f, Some(side.slurm.clone()), Some(side.cloud.clone())),
    );
    let mut request = slurm_preparation(&side.runtime_id, REQUEST_A, "too-large");
    request["run"]["resources"]["memory_gb"] = json!(513);
    let (show, advance, body) = prepared_over_http(&app, &request).await;
    let id = preparation_request(request.clone()).id("demo").unwrap();
    let arm = json!({"confirmation":format!("AUTO_SUBMIT {id}")}).to_string();
    assert_eq!(
        routed(&app, "POST", &format!("{show}/auto-submit"), &arm)
            .await
            .0,
        200
    );
    let (status, refused) = routed(&app, "POST", &advance, &body).await;
    assert_eq!(
        (status, refused["code"].as_str()),
        (422, Some("RUN_CREATION_REJECTED"))
    );
    let (_, stopped) = routed(&app, "GET", &show, "").await;
    assert_eq!(stopped["status"], "ABANDONED", "{stopped}");
    assert!(
        stopped["abandoned_reason"]
            .as_str()
            .unwrap()
            .contains("RUN_CREATION_REJECTED")
    );
    assert!(side.cloud.pending_auto_submit_preparations().is_empty());
    assert_eq!(routed(&app, "POST", &advance, &body).await.1, stopped);
    assert!(!f.run_directory("too-large").exists());
    assert!(f.provider.calls().is_empty());
    assert!(!side.ssh_calls.exists());
}

#[test]
fn a_preparation_for_an_executor_nobody_runs_is_refused_before_any_effect() {
    let f = Fixture::new(Kind::Pai);
    let side = slurm_preparation_side(&f, true);
    let request = preparation_request(slurm_preparation(&side.runtime_id, REQUEST_A, "orphan"));
    let id = request.id("demo").unwrap();
    assert!(
        side.cloud
            .experiment_prepare("demo", request.clone(), None)
            .is_err()
    );
    assert!(side.cloud.experiment_status("demo", &id).is_err());

    // Saved while Slurm was configured, then continued without it.
    side.cloud
        .experiment_prepare("demo", request, Some(&external(&side.slurm)))
        .unwrap();
    assert!(
        side.cloud
            .experiment_continue(
                "demo",
                &id,
                &format!("PREPARE {id}"),
                None,
                open_gate(&f.transition()),
            )
            .is_err()
    );
    assert!(!f.run_directory("orphan").exists());

    // Slurm accepts the executor but not its script.
    let mut scripted = slurm_preparation(&side.runtime_id, REQUEST_B, "scripted");
    scripted["run"]["data_preparation"] = json!({"script":"prepare.py"});
    let refused = side
        .cloud
        .experiment_prepare(
            "demo",
            preparation_request(scripted),
            Some(&external(&side.slurm)),
        )
        .unwrap_err();
    assert_eq!(refused.code, "SCRIPT_PREPARATION_NOT_CONFIGURED");
}

/// Answers for the one Runtime it built, and refuses any other.
pub(super) struct Built(pub(super) native::Runtime);

impl slurm_service::RuntimeBuilder for Built {
    fn slurm_runtime(
        &self,
        project: &str,
        executor: &str,
        id: &str,
    ) -> Result<native::Runtime, slurm_service::Error> {
        assert_eq!((project, executor), ("demo", "slurm-test"));
        if id == self.0.runtime_id {
            Ok(self.0.clone())
        } else {
            Err(slurm_service::Error::Authority)
        }
    }
}

#[test]
fn a_slurm_run_finds_an_unlisted_runtime_only_through_its_builder() {
    let f = Fixture::new(Kind::Pai);
    let (target, runtime, profile) = slurm_parts(&f);
    let built = native::Runtime {
        runtime_id: format!("runtime.{}", "4".repeat(64)),
        ..runtime.clone()
    };
    let request = preparation_request(slurm_preparation(&built.runtime_id, REQUEST_A, "built"))
        .resolve("demo", &format!("sha256:{}", "0".repeat(64)))
        .unwrap();
    let open = |builder: Option<Arc<dyn slurm_service::RuntimeBuilder>>| {
        slurm_open(&f, target.clone(), runtime.clone(), profile.clone())
            .0
            .with_runtime_builder(builder)
            .with_run_creation(true)
            .unwrap()
    };
    let authority = |result: Result<Value, slurm_service::Error>| {
        assert!(matches!(result, Err(slurm_service::Error::Authority)));
    };

    authority(open(None).create_run("demo", request.clone(), T_CREATE));
    let cloud: Arc<dyn slurm_service::RuntimeBuilder> = Arc::new(f.open());
    authority(open(Some(cloud)).create_run("demo", request.clone(), T_CREATE));
    assert!(!f.run_directory("built").exists());

    let builder: Arc<dyn slurm_service::RuntimeBuilder> = Arc::new(Built(built));
    let created = open(Some(builder))
        .create_run("demo", request, T_CREATE)
        .unwrap();
    assert_eq!(created["creation_state"], "CREATED");
}

/// The object store behaviour direct upload relies on, over a real socket so that real
/// reqwest parses each reply. Real OSS also checks signatures and expiry; this cannot.
#[derive(Default)]
pub(super) struct FakeOss {
    pub(super) objects: Mutex<BTreeMap<String, Vec<u8>>>,
    /// While set, a HEAD waits to be let through: `reached` says one has arrived.
    pub(super) hold: Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
    /// The method of every request, in order.
    pub(super) methods: Mutex<Vec<String>>,
}

impl FakeOss {
    pub(super) fn start(self: &Arc<Self>) -> String {
        use std::io::{BufRead, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let oss = self.clone();
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                let oss = oss.clone();
                std::thread::spawn(move || {
                    let mut socket = socket.unwrap();
                    let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let mut words = line.split_whitespace();
                    let method = words.next().unwrap_or_default().to_owned();
                    let key = words
                        .next()
                        .unwrap_or_default()
                        .split('?')
                        .next()
                        .unwrap()
                        .to_owned();
                    let (mut length, mut forbid) = (0, false);
                    loop {
                        let mut header = String::new();
                        reader.read_line(&mut header).unwrap();
                        let lower = header.trim().to_lowercase();
                        if lower.is_empty() {
                            break;
                        }
                        if let Some(value) = lower.strip_prefix("content-length: ") {
                            length = value.parse().unwrap();
                        }
                        forbid |= lower == "x-oss-forbid-overwrite: true";
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).unwrap();
                    oss.methods.lock().unwrap().push(method.clone());
                    let held = if method == "HEAD" {
                        oss.hold.lock().unwrap().take()
                    } else {
                        None
                    };
                    if let Some((reached, release)) = held {
                        reached.send(()).unwrap();
                        release.recv().unwrap();
                    }
                    let mut objects = oss.objects.lock().unwrap();
                    // OSS reports its own CRC-64 of every stored object.
                    let crc = match objects.get(&key) {
                        Some(found) if matches!(method.as_str(), "HEAD" | "GET") => format!(
                            "x-oss-hash-crc64ecma: {}\r\n",
                            ml_exp_core::checkpoints::archive::crc64(found)
                        ),
                        _ => String::new(),
                    };
                    let (status, reply, size) = match method.as_str() {
                        "PUT" if forbid && objects.contains_key(&key) => {
                            ("409 Conflict", vec![], 0)
                        }
                        "PUT" => {
                            objects.insert(key, body);
                            ("200 OK", vec![], 0)
                        }
                        "DELETE" => {
                            objects.remove(&key);
                            ("204 No Content", vec![], 0)
                        }
                        _ => match objects.get(&key) {
                            None => ("404 Not Found", vec![], 0),
                            Some(found) if method == "HEAD" => ("200 OK", vec![], found.len()),
                            Some(found) => ("200 OK", found.clone(), found.len()),
                        },
                    };
                    drop(objects);
                    let _ = write!(
                        socket,
                        "HTTP/1.1 {status}\r\nContent-Length: {size}\r\n{crc}Connection: close\r\n\r\n"
                    );
                    let _ = socket.write_all(&reply);
                });
            }
        });
        origin
    }
    /// How many object bodies were read, through any host.
    pub(super) fn gets(&self) -> usize {
        self.methods
            .lock()
            .unwrap()
            .iter()
            .filter(|m| *m == "GET")
            .count()
    }
    /// Replace a stored object behind every record, as a corruption would.
    pub(super) fn tamper(&self) {
        for bytes in self.objects.lock().unwrap().values_mut() {
            bytes[0] ^= 1;
        }
    }
}

/// A service with an object store, one real tar and its Begin already done.
pub(super) struct DirectUpload {
    pub(super) f: Fixture,
    pub(super) oss: Arc<FakeOss>,
    pub(super) service: Service,
    pub(super) archive: Vec<u8>,
    pub(super) definition: Definition,
    pub(super) sha: String,
    pub(super) crc: u64,
}

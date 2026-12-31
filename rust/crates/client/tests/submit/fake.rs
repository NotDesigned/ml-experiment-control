//! A fake server that records every request.
use super::*;

impl World {
    pub(super) fn reply(&mut self, method: &str, path: &str, body: &[u8]) -> Option<(u16, Value)> {
        let route = path.split('?').next().unwrap_or(path);
        if let Some(page) = self.pages.get(route).filter(|_| method == "GET") {
            return Some(page.clone());
        }
        Some(match (method, route) {
            ("GET", "/api/health") => {
                let mut caps = vec![
                    "native-submissions.v1",
                    "source-archive.v1",
                    "native-experiment-preparations.v1",
                    "native-runtime-builds.v1",
                    "native-scheduler-observation.v1",
                    "native-attempt-retry.v1",
                    "native-cancellation.v1",
                    "native-datasets.v1",
                ];
                if self.lost_continue_status.is_some() || self.checkpoint_restore {
                    caps.push("native-preparation-auto-submit.v1");
                }
                if self.project_creation {
                    caps.push("project-lifecycle.v1");
                    caps.push("project-creation.v1");
                }
                let mut health = json!({"capabilities":caps,"scheduler_mutations":true,
                    "server_version":self.server_version});
                if let Some(range) = &self.client_versions {
                    health["client_versions"] = range.clone();
                }
                (200, health)
            }
            ("GET", "/api/projects") => (
                200,
                Value::Array(
                    self.created_projects
                        .iter()
                        .map(|p| json!({"project":p,"title":p,"run_count":0}))
                        .collect(),
                ),
            ),
            ("POST", "/api/projects") if self.project_creation => {
                let req: Value = serde_json::from_slice(body).unwrap();
                let name = req["project"].as_str().unwrap().to_owned();
                let created = !self.created_projects.contains(&name);
                if created {
                    self.created_projects.push(name.clone());
                }
                self.project = name.clone();
                (
                    200,
                    json!({"created":created,"project":{
                        "project":name,
                        "project_file":format!("/srv/projects/{name}/project.json"),
                        "state":"ACTIVE",
                        "source":"ONBOARDING",
                        "registered_at":"2026-11-27T00:00:00Z",
                        "updated_at":"2026-11-27T00:00:00Z",
                        "state_reason":""
                    }}),
                )
            }
            ("GET", "/api/projects/demo/datasets/pai") => match &self.datasets {
                Some(rows) => (
                    200,
                    json!({"project":"demo","executor":"pai","datasets":rows}),
                ),
                None => (503, json!({"code":"DATASETS_UNAVAILABLE"})),
            },
            ("GET", "/api/executors") if self.no_executors => (200, json!({"executors":[]})),
            ("GET", "/api/executors") => (
                200,
                json!({"executors":[{"executor_id":"pai","enabled":true,"run_creation":true,
                    "capabilities":if self.code_delivery {
                        json!({"code_delivery":{"worker_sha256":format!("sha256:{}","9".repeat(64))}})
                    } else {
                        json!({})
                    },
                    "limits":{"gpus":1,"cpus":self.cpu_limit,"memory_gb":32,"walltime_seconds":3600}}]}),
            ),
            ("GET", r) if r.contains("/runtimes/") && !r.ends_with("/progress") => {
                if self.runtime_ready {
                    (200, json!({"status":"READY"}))
                } else {
                    (404, json!({"code":"NOT_FOUND"}))
                }
            }
            ("GET", r) if r.contains("/source-imports/") => {
                if !self.reuse_archives {
                    return Some((404, json!({"code":"NOT_FOUND"})));
                }
                let digest = r.rsplit('/').next()?;
                (
                    200,
                    json!({
                        "project":self.project,
                        "source_id":format!("source.{digest}"),
                        "tree_digest":format!("sha256:{digest}"),
                        "observation":{"kind":"archive","sha256":digest},
                        "registration":{"existing":true}
                    }),
                )
            }
            ("POST", "/api/source-imports/archive") => {
                let sha = path.rsplit("sha256=").next().unwrap_or_default();
                let project = path
                    .split("project=")
                    .nth(1)
                    .and_then(|s| s.split('&').next())
                    .unwrap_or("demo");
                if self.project_creation && !self.created_projects.iter().any(|p| p == project) {
                    return Some((409, json!({"code":"SOURCE_IMPORT_CONFLICT"})));
                }
                // Told apart only where this matters: the real one hashes the tree.
                let digest = if self.code_delivery {
                    sha.to_owned()
                } else {
                    "2".repeat(64)
                };
                (
                    200,
                    json!({"source_id":format!("source.{digest}"),"project":project,
                        "tree_digest":format!("sha256:{digest}"),
                        "observation":{"kind":"archive","sha256":sha},
                        "registration":{"existing":true}}),
                )
            }
            ("GET", r) if r.contains("/experiment-preparations/") => {
                let project = r.split('/').nth(3).unwrap_or("demo");
                if self.project_creation && !self.created_projects.iter().any(|p| p == project) {
                    return Some((409, json!({"code":"CLOUD_EVIDENCE_INVALID"})));
                }
                if self.prepared {
                    (200, self.view(r))
                } else {
                    (404, json!({"code":"CLOUD_SUBMISSION_NOT_FOUND"}))
                }
            }
            ("POST", r) if r.ends_with("/experiment-preparations") => {
                let project = r.split('/').nth(3).unwrap_or("demo").to_owned();
                if self.project_creation && !self.created_projects.iter().any(|p| p == &project) {
                    return Some((409, json!({"code":"CLOUD_EVIDENCE_INVALID"})));
                }
                if self.prepare_never_arrives {
                    return None;
                }
                self.prepared = true;
                self.project = project.clone();
                let request: Value = serde_json::from_slice(body).unwrap();
                match &self.prepared_request {
                    Some(first) if *first != request => {
                        return Some((409, json!({"code":"CLOUD_EVIDENCE_INVALID"})));
                    }
                    _ => self.prepared_request = Some(request.clone()),
                }
                let id = ml_exp_core::preparation::id(&project, request["request_id"].as_str()?);
                (200, json!({"project":project,"preparation_id":id.unwrap()}))
            }
            ("POST", r) if r.ends_with("/auto-submit") => {
                let path = r.strip_suffix("/auto-submit")?;
                self.run_id = self.prepared_request.as_ref()?["run"]["run_id"]
                    .as_str()?
                    .to_owned();
                let mut saved = self.view(r);
                saved["auto_submit"] = json!(true);
                self.pages.insert(path.to_owned(), (200, saved.clone()));
                if self.lose_arm_reply {
                    return None;
                }
                (200, saved)
            }
            ("POST", r) if r.ends_with("/continue") => {
                if self.lose_arm_reply {
                    // Reject before advancing. Only the worker can progress this preparation.
                    let (status, code) = self.continue_http?;
                    return Some((status, json!({"code":code})));
                }
                self.continues += 1;
                if self.checkpoint_restore {
                    let mut view = self.view(r);
                    view["status"] = json!("READY");
                    view["attempt_id"] = json!("attempt-001");
                    view["auto_submit"] = json!(true);
                    view["submission"]["oss_checkpoint_restore"] = json!(true);
                    self.pages
                        .insert(r.strip_suffix("/continue")?.to_owned(), (200, view.clone()));
                    return Some((200, view));
                }
                if let Some((status, attempt, saved_revision)) = self.lost_continue_status.take() {
                    let mut saved = self.view(r);
                    if !saved["submission"].is_null() {
                        saved["status"] = json!("READY");
                        saved["attempt_id"] = json!("attempt-001");
                        saved["submission"]["execution"]["revision"] = json!(saved_revision);
                    }
                    saved["auto_submit"] = json!(true);
                    self.pages
                        .insert(r.strip_suffix("/continue")?.to_owned(), (200, saved));
                    self.attempt = attempt;
                    self.status = status;
                    self.next_action = if status == "VERIFIED" {
                        "NONE"
                    } else {
                        "RECONCILE"
                    };
                    self.continue_http?;
                }
                if let Some((status, code)) = self.continue_http {
                    return Some((status, json!({"code":code})));
                }
                (200, self.view(r))
            }
            ("GET", r) if r.starts_with("/api/submissions/") && r.matches('/').count() == 3 => {
                if let Some((status, revision)) = self.checkpoint_reads.pop_front() {
                    self.status = status;
                    self.next_action = match status {
                        "VERIFIED" => "NONE",
                        "PREPARED" => "EXECUTE",
                        _ => "RECONCILE",
                    };
                    let mut record = self.submission();
                    record["execution"]["revision"] = json!(revision);
                    return Some((200, record));
                }
                if let Some((status, attempt)) = self.after_failed_poll.take() {
                    let mut first = self.submission();
                    self.status = status;
                    self.attempt = attempt;
                    self.next_action = if status == "VERIFIED" {
                        "NONE"
                    } else {
                        "RECONCILE"
                    };
                    if let Some((reason, revision)) = self.poll_failure {
                        first["execution"]["revision"] = json!(revision);
                        first["delivery_failure"] = json!(reason);
                        return Some((200, first));
                    }
                    return Some((409, json!({"code":"LEDGER_UNAVAILABLE"})));
                }
                let mut value = self.submission();
                let id = r.rsplit('/').next().unwrap_or_default();
                value["submission_id"] = json!(id);
                value["confirmation"] = json!(format!("EXECUTE {id}"));
                // Slurm's view has the latest state; a cloud view waits for a refresh.
                if !self.cloud && self.polling && self.status == "VERIFIED" {
                    self.advance_job();
                }
                (200, value)
            }
            ("GET", r) if r.starts_with("/api/runs/") && r.ends_with("/submission") => {
                (200, self.submission())
            }
            ("POST", r) if r.ends_with("/continue-run") => self.continuation.clone()?,
            ("POST", r) if r.ends_with("/cancel") => {
                if self.continuation.is_some() {
                    self.job_states = vec![("CANCELLED", "Stopped")];
                    self.continuation = Some((422, json!({"code":"AFTER_THE_JOB_STOPPED"})));
                }
                (200, self.submission())
            }
            ("POST", r) if r.ends_with("/retry") => {
                let (state, _) = self.job_states[0];
                if !matches!(state, "SUCCEEDED" | "FAILED" | "CANCELLED") {
                    return Some((409, json!({"code":"CLOUD_EVIDENCE_INVALID"})));
                }
                let request: ml_exp_core::first_submission::native::retry::Request =
                    serde_json::from_slice(body).unwrap();
                let (run, _) = request.parent().unwrap();
                (
                    200,
                    json!({"parent_submission_id":self.action,"run_id":run,"attempt_id":"attempt-002",
                        "request_sha256":request.identity(self.action).unwrap(),
                        "resume_from":request.resume_from,"restart_from":request.restart_from,
                        "max_gpu_hours":request.max_gpu_hours,"retry_state":"CREATED",
                        "scheduler_mutation_performed":false,"next_action":"PREPARE_NEW_ACTION",
                        "reused":false,"project":"demo","reserved_gpu_seconds":0,
                        "run_sha256":format!("sha256:{}","5".repeat(64)),
                        "attempt_sha256":format!("sha256:{}","6".repeat(64))}),
                )
            }
            ("POST", r) if r.ends_with("/submissions") => {
                self.action = SECOND;
                self.attempt = "attempt-002";
                self.status = "PREPARED";
                self.next_action = "EXECUTE";
                (200, self.submission())
            }
            ("POST", r) if r.ends_with("/execute") => {
                if self.execute_never_arrives {
                    return None;
                }
                if self.execute_refused {
                    return Some((409, json!({"code":"SUBMISSION_EVIDENCE_UNAVAILABLE"})));
                }
                if self.delivers_first {
                    self.next_action = "WAIT";
                    return Some((200, self.submission()));
                }
                self.status = "EXECUTING";
                self.next_action = "RECONCILE";
                if self.lose_execute_reply {
                    return None;
                }
                self.status = "VERIFIED";
                self.next_action = "NONE";
                (200, self.submission())
            }
            ("POST", r) if r.ends_with("/reconcile") => {
                self.status = "VERIFIED";
                self.next_action = "NONE";
                (200, self.submission())
            }
            ("POST", r) if r.ends_with("/refresh") => {
                if self.reads_down {
                    return Some((503, json!({"code":"BUSY"})));
                }
                self.reads += 1;
                if self.reads > 1 {
                    self.advance_job();
                }
                (200, self.submission())
            }
            ("GET", r) if r.ends_with("/progress") => {
                self.progress_reads += 1;
                let lines = if self.progress_reads == 1 {
                    json!(["step 1"])
                } else {
                    json!(["step 1", "step 2"])
                };
                (
                    200,
                    json!({"runtime_id":RUNTIME,"lines":lines,
                        "progress":{"phase":"BUILDING_ON_DSW","message":"Docker build running",
                            "status":if self.builder_gone {"RECONCILE_REQUIRED"} else {"EXECUTING"}}}),
                )
            }
            _ => (404, json!({"code":"NOT_FOUND"})),
        })
    }
}

/// Method, path and body of each request, in order.
pub(super) type Requests = Mutex<Vec<(String, String, Vec<u8>)>>;

pub(super) struct Fake {
    pub(super) world: Arc<Mutex<World>>,
    pub(super) requests: Arc<Requests>,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) address: std::net::SocketAddr,
    pub(super) worker: Option<std::thread::JoinHandle<()>>,
}

impl Fake {
    pub(super) fn start(world: World) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let world = Arc::new(Mutex::new(world));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let worker = {
            let (world, requests, stop) = (world.clone(), requests.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((socket, _)) => serve(socket, &world, &requests),
                        Err(_) => std::thread::sleep(Duration::from_millis(1)),
                    }
                }
            })
        };
        Self {
            world,
            requests,
            stop,
            address,
            worker: Some(worker),
        }
    }
    pub(super) fn client(&self) -> Client {
        Client::new(
            &format!("http://{}", self.address),
            "synthetic-token".into(),
        )
        .unwrap()
    }
    pub(super) fn count(&self, method: &str, suffix: &str) -> usize {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, path, _)| m == method && path.split('?').next().unwrap().ends_with(suffix))
            .count()
    }
    pub(super) fn mutations(&self) -> usize {
        let requests = self.requests.lock().unwrap();
        requests.iter().filter(|(m, ..)| m == "POST").count()
    }
    pub(super) fn prepared_request(&self) -> Value {
        let requests = self.requests.lock().unwrap();
        let (.., body) = requests
            .iter()
            .find(|(m, path, _)| m == "POST" && path.ends_with("/experiment-preparations"))
            .unwrap();
        serde_json::from_slice(body).unwrap()
    }
    pub(super) fn execute_request(&self) -> Value {
        let requests = self.requests.lock().unwrap();
        let (.., body) = requests
            .iter()
            .find(|(m, path, _)| m == "POST" && path.ends_with("/execute"))
            .unwrap();
        serde_json::from_slice(body).unwrap()
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.worker.take().unwrap().join().unwrap();
    }
}

pub(super) fn serve(mut socket: TcpStream, world: &Mutex<World>, requests: &Requests) {
    socket.set_nonblocking(false).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        if socket.read_exact(&mut byte).is_err() {
            return;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).unwrap();
    let mut words = head.split_whitespace();
    let (method, path) = (words.next().unwrap(), words.next().unwrap());
    let size: usize = head
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length: ")
                .map(|size| size.parse().unwrap())
        })
        .unwrap_or(0);
    let mut body = vec![0; size];
    socket.read_exact(&mut body).unwrap();
    requests
        .lock()
        .unwrap()
        .push((method.into(), path.into(), body.clone()));
    let Some((status, value)) = world.lock().unwrap().reply(method, path, &body) else {
        return;
    };
    let named = match value["code"].as_str() {
        Some(code) if status >= 400 => format!("X-ML-Expd-Error-Code: {code}\r\n"),
        _ => String::new(),
    };
    let text = value.to_string();
    let _ = write!(
        socket,
        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n{named}Content-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    );
}

pub(super) struct Files {
    pub(super) root: tempfile::TempDir,
}

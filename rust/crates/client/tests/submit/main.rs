//! `submit` against a real loopback socket; no scheduler used. What matters most is
//! which requests it sends, and how many of them can start a job.
use ml_exp_client::{
    Client, Error,
    submit::{self, Hooks, Spec},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

mod batches;
mod code;
mod fake;
mod layers;
mod resuming;
mod submission;
mod watching;
use code::{ARCHIVE, delivering};
use fake::{Fake, Files};
use submission::{ended, quiet, submitted_train};

const ID: &str = "action-0123456789abcdef";
const SECOND: &str = "action-fedcba9876543210";
const RUNTIME: &str = "runtime.3333333333333333333333333333333333333333333333333333333333333333";
const IMAGE: &str = "docker.io/library/python@sha256:1111111111111111111111111111111111111111111111111111111111111111";

#[test]
fn resuming_confirms_once_after_a_verified_read_or_reconciliation() {
    for (status, action, reconciles) in [
        ("VERIFIED", "NONE", 0),
        ("RECONCILE_REQUIRED", "RECONCILE", 1),
    ] {
        for follow in [false, true] {
            let files = Files::new();
            let mut world = World::new();
            world.prepared = true;
            world.continues = 2;
            world.status = status;
            world.next_action = action;
            let mut spec = files.spec();
            spec.run_id = Some(world.run_id.clone());
            let fake = Fake::start(world);
            let mut lines = Vec::new();
            let report = submit::run(
                &fake.client(),
                &spec,
                &files.root.path().join("states"),
                Hooks {
                    follow,
                    progress: &mut |line| lines.push(line.to_owned()),
                    ..quiet(&mut |_| panic!("unexpected submission prompt"))
                },
            )
            .unwrap();
            assert_eq!(report["already_submitted"], true);
            assert_eq!(report["status"], "VERIFIED");
            assert_eq!(report["submission_id"], ID);
            assert_eq!(fake.count("POST", "/execute"), 0);
            assert_eq!(fake.count("POST", "/reconcile"), reconciles);
            let mut confirmations = lines
                .iter()
                .enumerate()
                .filter(|(_, line)| line.starts_with("Submission confirmed"));
            let (index, line) = confirmations.next().unwrap();
            assert_eq!(line, "Submission confirmed for demo/train (attempt-001).");
            assert!(confirmations.next().is_none());
            if follow {
                assert!(lines[index + 1..].iter().any(|s| s.starts_with("Ctrl-C")));
            }
        }
    }
}

#[test]
fn submit_without_wait_rejects_a_foreign_first_read_even_when_resuming() {
    for saved in [false, true] {
        for (field, other) in [
            ("project", "other-project"),
            ("run_id", "other-run"),
            ("attempt_id", "attempt-002"),
        ] {
            let files = Files::new();
            let states = files.root.path().join("states");
            let mut world = World::new();
            let mut spec = files.spec();
            spec.run_id = Some(world.run_id.clone());
            world.prepared = saved;
            world.continues = 2;
            world.status = "VERIFIED";
            world.next_action = "NONE";
            let mut reply = world.submission();
            reply[field] = json!(other);
            world
                .pages
                .insert(format!("/api/submissions/{ID}"), (200, reply));
            let fake = Fake::start(world);
            let mut lines = Vec::new();
            let result = submit::run(
                &fake.client(),
                &spec,
                &states,
                Hooks {
                    progress: &mut |line| lines.push(line.to_owned()),
                    ..quiet(&mut |_| Ok(true))
                },
            );
            assert!(matches!(result, Err(Error::SubmissionUnconfirmed { .. })));
            assert!(
                lines
                    .iter()
                    .any(|line| line.starts_with("Submission not confirmed.")
                        && line.contains("ml-exp status demo/train"))
            );
            assert!(
                !lines
                    .iter()
                    .any(|line| line.starts_with("Submission confirmed"))
            );
            assert_eq!(fake.count("POST", "/execute"), 0);
            assert_eq!(fake.count("POST", "/reconcile"), 0);
            if saved {
                assert_eq!(fake.mutations(), 0);
                assert!(submit::latest(&states).is_err());
            } else {
                let pending = submit::latest(&states).unwrap();
                assert!(pending.unsettled);
                assert_eq!(pending.submission_id.as_deref(), Some(ID));
            }
        }
    }
}

/// What the fake server knows. `None` as a reply closes the socket without answering.
struct World {
    client_versions: Option<Value>,
    server_version: &'static str,
    prepared: bool,
    continues: u32,
    continues_until_ready: u32,
    status: &'static str,
    next_action: &'static str,
    build_failed: bool,
    lose_execute_reply: bool,
    /// The request is lost on the way, so the server never acts on it.
    execute_never_arrives: bool,
    /// The server answers and refuses, as it does after a project edit.
    execute_refused: bool,
    release_execute: Option<std::sync::mpsc::Receiver<()>>,
    /// The server accepts a dispatch and delivers files before it submits the job.
    delivers_first: bool,
    /// The answer to a request to continue the Run.
    continuation: Option<(u16, Value)>,
    /// Cloud reports through its observation; Slurm through the Submission's result.
    cloud: bool,
    /// Whether the server's background polling reports a Slurm job's later states.
    polling: bool,
    /// A build left running by an API restart: no receipt yet, with the builder alive.
    restarted: bool,
    builder_gone: bool,
    no_executors: bool,
    cpu_limit: u32,
    /// The first prepared request, which any later one must equal.
    prepared_request: Option<Value>,
    /// A server and executor that can deliver code to a job.
    code_delivery: bool,
    /// The Runtime the client asks about has been built already.
    runtime_ready: bool,
    /// A failed provider read keeps the old state beside this.
    provider_read_failing: bool,
    prepare_never_arrives: bool,
    /// The backend's states, oldest first; the last one stays.
    job_states: Vec<(&'static str, &'static str)>,
    reads_down: bool,
    progress_reads: usize,
    reads: usize,
    /// What a preparation names, which stays the first Submission after a retry.
    preparation_submission: Option<&'static str>,
    action: &'static str,
    attempt: &'static str,
    run_id: String,
    project: String,
    project_creation: bool,
    created_projects: Vec<String>,
    /// The datasets that the executor lists. None once the list cannot be read.
    datasets: Option<Vec<Value>>,
    /// Answers to further reads, by path.
    pages: BTreeMap<String, (u16, Value)>,
}
impl World {
    fn new() -> Self {
        Self {
            client_versions: None,
            server_version: env!("CARGO_PKG_VERSION"),
            prepared: false,
            continues: 0,
            continues_until_ready: 1,
            status: "PREPARED",
            next_action: "EXECUTE",
            build_failed: false,
            lose_execute_reply: false,
            execute_never_arrives: false,
            execute_refused: false,
            release_execute: None,
            delivers_first: false,
            continuation: None,
            cloud: true,
            polling: true,
            restarted: false,
            builder_gone: false,
            no_executors: false,
            cpu_limit: 8,
            prepared_request: None,
            code_delivery: false,
            runtime_ready: false,
            provider_read_failing: false,
            prepare_never_arrives: false,
            job_states: vec![("RUNNING", "Running"), ("SUCCEEDED", "Succeeded")],
            reads_down: false,
            progress_reads: 0,
            reads: 0,
            preparation_submission: None,
            action: ID,
            attempt: "attempt-001",
            run_id: "train".into(),
            project: "demo".into(),
            project_creation: false,
            created_projects: vec!["demo".into()],
            datasets: None,
            pages: BTreeMap::new(),
        }
    }
    fn submission(&self) -> Value {
        let (state, own) = self.job_states[0];
        let revision = match self.status {
            "EXECUTING" => 2,
            "RECONCILE_REQUIRED" => 3,
            "VERIFIED" => 4,
            _ => 1,
        };
        let mut value = json!({"submission_id":self.action,"project":self.project,"run_id":self.run_id,
            "attempt_id":self.attempt,
            "operation":"SUBMIT_RUN","status":self.status,"next_action":self.next_action,
            "confirmation":format!("EXECUTE {}",self.action),
            "preflight_summary":{"backend":"pai","resources":{"gpus":1},"max_gpu_hours":0.5},
            "execution":{"status":self.status,"revision":revision,
                "result":{"submission":{"backend_job_id":"123"}}}});
        if self.status == "VERIFIED" {
            if self.cloud {
                value["cloud_observation"] = json!({"observation":{"job_id":"job",
                    "provider_state":own,"state":state,"queue":null},
                    "diagnostic":if self.provider_read_failing {json!("read failed")} else {Value::Null}});
            } else {
                let shown = if self.polling { state } else { "QUEUED" };
                value["execution"]["result"]["observation"] = json!({"status":{"state":shown}});
                if self.polling {
                    value["native_scheduler_observation"] = json!(true);
                }
            }
        }
        if self.next_action == "WAIT" {
            value["ready"] = json!(false);
            value["dispatch_phase"] = json!("DELIVERING_CODE");
        }
        if !self.cloud {
            value["cancellation"] = json!({"request_sha256":format!("sha256:{}","4".repeat(64)),
                "job_id":"123","requested_at":"2026-11-06T00:00:00Z",
                "termination_verified":false,"observation":null});
        }
        value
    }
    /// The backend moves on to its next state.
    fn advance_job(&mut self) {
        if self.job_states.len() > 1 {
            self.job_states.remove(0);
        }
    }
    fn view(&self, path: &str) -> Value {
        let id = path.rsplit('/').find(|p| p.starts_with("preparation-"));
        let ready = self.continues > self.continues_until_ready;
        json!({"project":self.project,"preparation_id":id,"run_id":self.run_id,
            "runtime":{"runtime_id":RUNTIME,
                "status":if self.build_failed || (self.restarted && !ready) {"RECONCILE_REQUIRED"} else if ready {"READY"} else {"EXECUTING"},
                "build_error":if self.build_failed {
                    json!({"code":"BUILD_RECEIPT_MISSING","build_failure":{"code":"BAD_DOCKERFILE"}})
                } else if self.restarted && !ready {
                    json!({"code":"BUILD_RECEIPT_MISSING"})
                } else {Value::Null}},
            "phase":"ENVIRONMENT_PREPARATION","status":"PREPARING",
            "confirmation":format!("PREPARE {}",id.unwrap_or_default()),
            "submission":if ready {
                let mut value = self.submission();
                if let Some(id) = self.preparation_submission {
                    value["submission_id"] = json!(id);
                }
                value
            } else {Value::Null},
            "frozen":self.prepared_request.as_ref().map(|request| {
                let resources = &request["run"]["resources"];
                json!({"executor":request["run"]["executor"],"gpus":resources["gpus"],
                    "cpus":resources["cpus"],"memory_gb":resources["memory_gb"],
                    "max_gpu_hours":request["approval"]["max_gpu_hours"]})
            }),
            "training_authorized":false,"scheduler_submitted":false})
    }
}

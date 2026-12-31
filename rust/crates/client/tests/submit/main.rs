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
    reuse_archives: bool,
    lose_arm_reply: bool,
    checkpoint_restore: bool,
    checkpoint_reads: std::collections::VecDeque<(&'static str, u64)>,
    /// Delivery diagnostic and ledger revision on the first failed poll.
    poll_failure: Option<(ml_exp_core::slurm::delivery::DeliveryFailure, u64)>,
    /// Let the worker reach this state after the first failed checkpoint poll.
    after_failed_poll: Option<(&'static str, &'static str)>,
    /// Fail each continue with this HTTP response, or drop the reply.
    continue_http: Option<(u16, &'static str)>,
    /// Save this ledger state before failing the first continue.
    lost_continue_status: Option<(&'static str, &'static str, u64)>,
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
#[test]
fn automatic_checkpoint_poll_recovers_only_the_original_verified_submission() {
    use ml_exp_core::slurm::delivery::DeliveryFailure::ConnectionFailed;

    let executing = Some(("EXECUTING", "attempt-001"));
    let verified = Some(("VERIFIED", "attempt-001"));
    for (poll_failure, after_failed_poll, confirmed) in [
        (None, None, false),
        (None, executing, false),
        (None, Some(("VERIFIED", "attempt-002")), false),
        (None, verified, true),
        (Some((ConnectionFailed, 1)), executing, false),
        (Some((ConnectionFailed, 1)), verified, true),
        // The frozen action is PREPARED at 1 and the recovery GET returns VERIFIED at 4.
        (Some((ConnectionFailed, 3)), verified, true),
        (Some((ConnectionFailed, 4)), verified, false),
        (Some((ConnectionFailed, 5)), verified, false),
    ] {
        let files = Files::new();
        files.dependencies_only();
        let mut world = World::new();
        world.code_delivery = true;
        world.reuse_archives = true;
        world.cloud = false;
        world.checkpoint_restore = true;
        world.continues_until_ready = 0;
        world.poll_failure = poll_failure;
        world.after_failed_poll = after_failed_poll;
        let fake = Fake::start(world);
        let items = if confirmed { &[1][..] } else { &[1, 2][..] };
        let mut dispatched = Vec::new();
        let outcomes: Vec<_> = submit::batch_outcomes(items, |item| {
            dispatched.push(*item);
            submit::run(
                &fake.client(),
                &files.spec(),
                &files.root.path().join("states"),
                Hooks {
                    confirm: &mut |_| Ok(true),
                    progress: &mut |_| {},
                    poll: Duration::ZERO,
                    deadline: Duration::ZERO,
                    follow: false,
                    silence: Duration::ZERO,
                    follow_poll: Duration::ZERO,
                },
            )
        })
        .collect();
        assert_eq!(dispatched, [1]);
        assert_eq!(outcomes.len(), 1);
        if confirmed {
            let value = outcomes[0].1.as_ref().unwrap();
            assert_eq!(value["submission_id"], ID);
            assert_eq!(value["status"], "VERIFIED");
        } else {
            let error = outcomes[0].1.as_ref().unwrap_err();
            let doc = ml_exp_client::error_document(error);
            assert_eq!(doc["error"]["status"], "UNCONFIRMED");
            assert_eq!(doc["error"]["submission_id"], ID);
            if let Some((reason, revision)) = poll_failure {
                let message = error.to_string();
                if revision >= 4 {
                    assert!(message.contains("ledger revision conflict"));
                }
                assert!(message.contains(reason.code()));
                assert!(message.contains(reason.detail()));
                assert!(message.contains("Check ml-exp status before retrying"));
            } else if after_failed_poll.is_some() {
                assert_eq!(doc["error"]["http_status"], 409);
                assert_eq!(doc["error"]["http_code"], "LEDGER_UNAVAILABLE");
            } else {
                assert!(
                    error
                        .to_string()
                        .contains("Slurm checkpoint delivery still pending")
                );
            }
        }
        assert_eq!(fake.count("GET", ID), 2);
        assert_eq!(fake.mutations(), 3);
        assert_eq!(fake.count("POST", "/auto-submit"), 1);
        assert_eq!(fake.count("POST", "/continue"), 1);
        assert_eq!(fake.count("POST", "/execute"), 0);
        assert_eq!(fake.count("POST", "/reconcile"), 0);
    }
}

#[test]
fn automatic_checkpoint_never_redispatches_after_a_claim() {
    for (first, next, confirmed) in [
        ("VERIFIED", ("PREPARED", 4), true),
        ("EXECUTING", ("PREPARED", 4), false),
        ("EXECUTING", ("VERIFIED", 4), false),
        ("EXECUTING", ("VERIFIED", 5), false),
        ("EXECUTING", ("VERIFIED", 6), true),
        ("RECONCILE_REQUIRED", ("EXECUTING", 6), false),
    ] {
        let files = Files::new();
        files.dependencies_only();
        let mut world = World::new();
        world.code_delivery = true;
        world.reuse_archives = true;
        world.cloud = false;
        world.checkpoint_restore = true;
        world.continues_until_ready = 0;
        world.checkpoint_reads = [(first, 5), next].into();
        let fake = Fake::start(world);
        let items = if confirmed { &[1][..] } else { &[1, 2][..] };
        let mut dispatched = Vec::new();
        let outcomes: Vec<_> = submit::batch_outcomes(items, |item| {
            dispatched.push(*item);
            files.run(&fake, true, &mut Vec::new())
        })
        .collect();
        assert_eq!(dispatched, [1]);
        assert_eq!(outcomes.len(), 1);
        if confirmed {
            let value = outcomes[0].1.as_ref().unwrap();
            assert_eq!(value["submission_id"], ID);
            assert_eq!(value["status"], "VERIFIED");
        } else {
            let error = outcomes[0].1.as_ref().unwrap_err();
            let doc = ml_exp_client::error_document(error);
            assert_eq!(doc["error"]["status"], "UNCONFIRMED");
            assert_eq!(doc["error"]["submission_id"], ID);
            assert!(error.to_string().contains("ledger revision conflict"));
        }
        assert_eq!(
            fake.count("GET", ID),
            if first == "VERIFIED" { 1 } else { 2 }
        );
        assert_eq!(fake.count("POST", "/execute"), 0);
        assert_eq!(fake.count("POST", "/reconcile"), 0);
        assert_eq!(fake.mutations(), 3);
    }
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
            reuse_archives: false,
            lost_continue_status: None,
            lose_arm_reply: false,
            checkpoint_restore: false,
            checkpoint_reads: Default::default(),
            poll_failure: None,
            after_failed_poll: None,
            continue_http: None,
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

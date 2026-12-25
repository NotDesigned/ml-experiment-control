//! Jobs and commands whose claim, end or agent was lost on the way.
use super::*;

/// One agent machine and the broker that it talks to.
struct Agent {
    root: tempfile::TempDir,
    broker: Arc<AgentBroker>,
    auth: AuthorizedToken,
    session: String,
}

impl Agent {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("slots")).unwrap();
        let broker = AgentBroker::open(root.path()).unwrap();
        let request = serde_json::from_value(json!({
            "executor":"box","work_root":"/work","max_gpus":2,"ephemeral":false,"max_sessions":2
        }))
        .unwrap();
        let (token, _) = broker.create_token(request, |_| false).unwrap();
        let auth = broker
            .authenticate_token(token["token"].as_str().unwrap())
            .unwrap();
        let mut agent = Self {
            root,
            broker,
            auth,
            session: String::new(),
        };
        agent.session = agent.register("GPU-1");
        agent
    }

    /// A machine called `ubuntu` with this GPU. Returns its session.
    fn register(&self, gpu: &str) -> String {
        let request = serde_json::from_value(json!({
            "executor_id":"box","hostname":"ubuntu","agent_version":"0.45.0",
            "worker_sha256":"worker","work_root":"/work","ephemeral":false,
            "max_concurrent_jobs":4,"cpu_count":8,"memory_total_mb":65536,
            "disk_total_bytes":4096,"disk_avail_bytes":2048,
            "gpus":[{"index":0,"uuid":gpu,"name":"GPU","memory_total_mb":1,"memory_free_mb":1}]
        }))
        .unwrap();
        let registered = self
            .broker
            .register(&self.auth, request, None, |_| false)
            .unwrap();
        registered.0.session_id
    }

    /// A job that this session took a minute ago.
    fn took(&self, job: &str, state: &str, cancel_requested: bool) {
        let (now, stamp) = now_utc();
        let record: AgentJobRecord = serde_json::from_value(json!({
            "job_id":job,"executor":"box","project":"demo","run_id":job,
            "attempt_id":"attempt-001","submission_token":"fixture","gpus":1,"cpus":1,
            "memory_gb":1,"max_time_seconds":60,"priority":1,"provider_state":state,
            "enqueued_at":stamp,"claimed_at":stamp,"updated_at":stamp,"updated_unix":now - 60,
            "session_id":self.session,"lease_id":"lease","cancel_requested":cancel_requested
        }))
        .unwrap();
        self.broker
            .state
            .lock()
            .unwrap()
            .jobs
            .insert(job.into(), record);
    }

    /// What the worker of a job reported: its start, and with `ended` also its success.
    fn worker_reported(&self, job: &str, ended: bool) {
        let identity = json!({"project":"demo","run_id":job,"attempt_id":"attempt-001"});
        let window = json!({"text":"","offset_bytes":0,"total_bytes":0,"problem":null});
        let receipt = json!({
            "contract":"receipt","identity":identity,"manifest_sha256":"","process":{
                "exit_code":0,"termination_signal":null,"timed_out":false,"cancelled":false,
                "error":null,"stdout_sha256":null,"stderr_sha256":null,
                "stdout_dropped_bytes":0,"stderr_dropped_bytes":0
            },"training":"COMPLETED","download_available":false
        });
        let saved = json!({
            "sequence":1,"packet_sha256":"","package_sha256":"","observed_at":"",
            "evidence":{
                "contract":"evidence","config_sha256":"","job_id":job,
                "worker":{
                    "contract":"worker","identity":identity,"manifest_sha256":"",
                    "phase":if ended {"FINISHED"} else {"STARTED"},"safe_to_retry":false,
                    "receipt":if ended {receipt} else {Value::Null},
                },
                "stdout":window,"stderr":window,"metrics":window
            },
            "cursor":null,"importer":null,"counts":{"records":0,"invalid_lines":0},
            "complete":ended,"inputs":[],"checkpoint_error":null
        });
        let slot = native::attempt_slot("demo", job, "attempt-001").unwrap();
        let path = self.root.path().join("slots");
        let path = path.join(format!("{slot}.json.exchange.json"));
        fs::write(path, serde_json::to_vec(&saved).unwrap()).unwrap();
    }

    /// A heartbeat that names these jobs, more than a lease after the one before.
    fn heartbeat(&self, held: &[&str]) {
        for job in self.broker.state.lock().unwrap().jobs.values_mut() {
            job.missing_since = job
                .missing_since
                .map(|since| since - agent::DEFAULT_LEASE_TTL_SECS as i64 - 1);
        }
        let held: Vec<_> = held
            .iter()
            .map(|job| json!({"job_id":job,"lease_id":"lease","state":"RUNNING","pid_alive":true}))
            .collect();
        let request = json!({
            "session_id":self.session,"disk_avail_bytes":2048,"active_leases":held
        });
        let request = serde_json::from_value(request).unwrap();
        self.broker.heartbeat(&self.auth, request, None).unwrap();
    }

    fn state(&self, job: &str) -> String {
        self.broker.state.lock().unwrap().jobs[job]
            .provider_state
            .clone()
    }

    /// A command that this session runs.
    fn runs_command(&self) -> String {
        let id = "a".repeat(32);
        let (none, no_env) = (BTreeMap::new(), BTreeMap::new());
        let command = vec!["true".into()];
        self.broker
            .enqueue_exec(
                id.clone(),
                "box".into(),
                "host".into(),
                0,
                1,
                1,
                60,
                command,
                None,
                none,
                no_env,
                None,
            )
            .unwrap();
        let claim = serde_json::from_value(json!({
            "session_id":self.session,"free_cpus":8,"free_memory_mb":65536,
            "disk_avail_bytes":2048,"supports_exec":true
        }))
        .unwrap();
        let claimed = self.broker.try_claim_exec(&self.auth, &claim).unwrap();
        assert_eq!(claimed.unwrap().exec_id, id);
        self.report(&id, "RUNNING", &[]);
        id
    }

    fn report(&self, exec: &str, state: &str, lines: &[String]) {
        let lease = self.broker.state.lock().unwrap().execs[exec]
            .lease_id
            .clone();
        let report = serde_json::from_value(json!({
            "session_id":self.session,"lease_id":lease,"state":state,"log_lines":lines
        }))
        .unwrap();
        self.broker
            .report_exec_state(&self.auth, exec, report)
            .unwrap();
    }

    fn command(&self, exec: &str) -> Value {
        self.broker.get_exec(exec, 4000).unwrap()
    }
}

#[test]
fn a_lost_claim_or_end_does_not_hold_the_slot_of_a_living_agent() {
    let agent = Agent::new();
    agent.took("claimed", "Claimed", false);
    agent.took("cancelled", "Claimed", true);
    agent.took("ended", "Running", false);
    agent.took("held", "Running", false);
    // One heartbeat without them proves nothing yet: a start or an end can be on its way.
    agent.heartbeat(&["held"]);
    assert_eq!(agent.state("claimed"), "Claimed");
    assert_eq!(agent.state("ended"), "Running");
    // A job that the agent names again starts anew.
    agent.heartbeat(&["held", "claimed", "cancelled", "ended"]);
    agent.heartbeat(&["held"]);
    assert_eq!(agent.state("claimed"), "Claimed");
    agent.heartbeat(&["held"]);
    assert_eq!(agent.state("claimed"), "QueuedForAgent");
    assert_eq!(agent.state("cancelled"), "Cancelled");
    assert_eq!(agent.state("ended"), "Preempted");
    assert_eq!(agent.state("held"), "Running");
    // The lost claim counts no more, should it arrive after all.
    let late = serde_json::from_value(json!({
        "session_id":agent.session,"lease_id":"lease","state":"RUNNING"
    }))
    .unwrap();
    let refused = agent.broker.report_job_state(&agent.auth, "claimed", late);
    assert_eq!(refused.unwrap_err().code, "STALE_LEASE");
}

#[test]
fn a_job_whose_worker_was_heard_never_runs_again() {
    let agent = Agent::new();
    agent.took("started", "Claimed", false);
    agent.worker_reported("started", false);
    agent.took("finished", "Claimed", true);
    agent.worker_reported("finished", true);
    agent.took("expired", "Running", false);
    agent.worker_reported("expired", true);
    agent.heartbeat(&["expired"]);
    agent.heartbeat(&["expired"]);
    assert_eq!(agent.state("started"), "Preempted");
    assert_eq!(agent.state("finished"), "Succeeded");
    // Its agent is gone, but the worker had said how it ended.
    let (now, stamp) = now_utc();
    let mut state = agent.broker.state.lock().unwrap();
    let later = now + agent::DEFAULT_LEASE_TTL_SECS as i64 + 60;
    agent.broker.reap_expired_locked(&mut state, later, &stamp);
    assert!(state.sessions.is_empty());
    assert_eq!(state.jobs["expired"].provider_state, "Succeeded");
}

#[test]
fn machines_with_one_hostname_keep_their_own_jobs() {
    let agent = Agent::new();
    agent.took("training", "Running", false);
    let other = agent.register("GPU-2");
    assert_eq!(agent.state("training"), "Running");
    // The agent of the first machine starts again.
    let again = agent.register("GPU-1");
    assert_eq!(agent.state("training"), "Preempted");
    let state = agent.broker.state.lock().unwrap();
    assert!(state.sessions.contains_key(&other));
    assert!(state.sessions.contains_key(&again));
    assert!(!state.sessions.contains_key(&agent.session));
}

#[test]
fn a_command_ends_with_its_agent_or_when_nobody_reports_it() {
    let agent = Agent::new();
    let exec = agent.runs_command();
    agent.register("GPU-1");
    let ended = agent.command(&exec);
    assert_eq!(
        (&ended["state"], &ended["exit_code"]),
        (&json!("FAILED"), &json!(1))
    );
    assert!(ended["logs"][0].as_str().unwrap().contains("restarted"));

    let agent = Agent::new();
    let exec = agent.runs_command();
    let silent = |seconds: i64| {
        let mut state = agent.broker.state.lock().unwrap();
        state.execs.get_mut(&exec).unwrap().updated_unix -= seconds;
    };
    // Its time limit is one minute, and a report can be late.
    silent(90);
    assert_eq!(agent.command(&exec)["state"], "RUNNING");
    silent(900);
    assert_eq!(agent.command(&exec)["state"], "FAILED");
}

#[test]
fn the_newest_output_of_a_command_is_kept_without_secrets() {
    let agent = Agent::new();
    let exec = agent.runs_command();
    let long: Vec<String> = (0..60)
        .map(|n| format!("{n} {}", "x".repeat(10_000)))
        .collect();
    agent.report(&exec, "RUNNING", &long);
    agent.report(&exec, "SUCCEEDED", &["password=synthetic".into()]);
    let ended = agent.command(&exec);
    let logs = ended["logs"].as_array().unwrap();
    assert_eq!(logs.last().unwrap(), "password=<redacted>");
    assert_eq!(logs[logs.len() - 2], json!(long[59]));
    let bytes: usize = logs.iter().map(|line| line.as_str().unwrap().len()).sum();
    assert!(bytes <= MAX_EXEC_LOG_BYTES && logs.len() > 50, "{bytes}");
}

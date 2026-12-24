//! One create for each execute.
use super::*;

impl Fixture {
    pub(super) fn new(kind: Kind) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let registry = temp.path().join("registry");
        read_config::initialize(&registry).unwrap();
        let project = temp.path().join("project.json");
        let runs = temp.path().join("runs");
        fs::create_dir(&runs).unwrap();
        private(
            &project,
            &json!({"schema_version":1,"project":"demo","title":"No-replay fixture","run_roots":["runs"]}),
        );
        let settings = read_config::Settings {
            schema_version: 1,
            registry_root: registry,
            projects_root: None,
            projects: vec![read_config::Project {
                project: "demo".into(),
                project_file: project,
                run_roots: vec![runs],
                runs: Vec::new(),
                discover_runs: None,
            }],
            source_policy: Some(Policy::default()),
        };
        sources::Service::initialize(&settings).unwrap();
        let sources = Arc::new(sources::Service::open(&settings, None).unwrap());
        let bytes = archive();
        let source = sources
            .publish(
                "demo",
                &mut Cursor::new(&bytes),
                &helper::sha256_bytes(&bytes)[7..],
                T_CREATE,
            )
            .unwrap();
        let runtime = Runtime {
            runtime_id: format!("runtime.{}", "1".repeat(64)),
            source_id: source["source_id"].as_str().unwrap().into(),
            image: format!("registry.example/team/code@sha256:{}", "2".repeat(64)),
            source_dir: "/workspace".into(),
            worker_path: "/opt/ml-expd/worker".into(),
            worker_sha256: format!("sha256:{}", "3".repeat(64)),
            prebuilt: false,
            name: None,
            default: false,
        };
        let signing_key = temp.path().join("worker-signing-key");
        ml_exp_io::write_atomic(
            &signing_key,
            b"synthetic-exchange-key-0000000000000000000000",
            true,
        )
        .unwrap();
        let (profile, executor, run_root) = provider_profile(kind);
        // No credential file exists, so a real client could not even be built.
        let config = serde_json::to_vec(&json!({"schema_version":1,"enabled":true,"allow_run_creation":true,
            "exchange":{"public_url":"https://api.example/ml-expd","signing_key_file":signing_key},
            "backends":[{"executor":executor,"profile":profile,"run_root":run_root,
                "credentials_file":temp.path().join("no-credentials-exist"),"registry_auth_file":null,
                "runtimes":{runtime.runtime_id.clone():runtime}}]}))
        .unwrap();
        Service::initialize(&settings).unwrap();
        Self {
            temp,
            settings,
            sources,
            config,
            executor,
            runtime,
            provider: Arc::new(FakeProvider {
                profile,
                world: Mutex::default(),
            }),
            transitions: AtomicU32::new(1),
        }
    }
    /// Opening again is how each test models a daemon restart.
    pub(super) fn open(&self) -> Service {
        Service::open_with_transport(
            self.settings.clone(),
            Settings::from_slice(&self.config).unwrap(),
            self.sources.clone(),
            None,
            Default::default(),
            self.provider.clone(),
        )
        .unwrap()
    }
    pub(super) fn transition(&self) -> String {
        format!("{:032x}", self.transitions.fetch_add(1, Ordering::Relaxed))
    }
    pub(super) fn run_directory(&self, run: &str) -> std::path::PathBuf {
        self.temp.path().join("runs").join(run)
    }
    pub(super) fn run_request(&self, run: &str) -> CreateRun {
        let request: CreateRun = serde_json::from_value(json!({"run_id":run,
            "runtime_id":self.runtime.runtime_id,"executor":self.executor,"command":["python","train.py"],
            "resources":{"gpus":1,"cpus":8,"memory_gb":64},"walltime_seconds":300,"seed":42}))
        .unwrap();
        assert!(!request.keep_state);
        request
    }
    /// A Run with a prepared first Action, ready to spend. The provider row
    /// is bound to this Run's job, though no provider request has been sent.
    pub(super) fn ready(&self, service: &Service, run: &str) -> (String, Execution) {
        self.ready_with_archive(service, run, false)
    }
    pub(super) fn ready_with_archive(
        &self,
        service: &Service,
        run: &str,
        archive: bool,
    ) -> (String, Execution) {
        let request = self.run_request(run);
        service.create_run("demo", request, T_CREATE).unwrap();
        if archive {
            // Model a Run authored with checkpoint copying frozen before preparation.
            for name in ["manifest.json", "attempts/attempt-001/attempt.json"] {
                let path = self.run_directory(run).join(name);
                let mut doc: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                doc["native_cloud"]["checkpoint_archive"] = json!(true);
                fs::write(path, serde_json::to_vec(&doc).unwrap()).unwrap();
            }
        }
        let prepared = self.prepare(service, run);
        assert_eq!(prepared["status"], "PREPARED");
        let action = prepared["submission_id"].as_str().unwrap().to_owned();
        let execution = self.saved(run, "attempt-001");
        self.provider.bind(&execution.job);
        (action, execution)
    }
    /// What the service saved for this Attempt before it sent anything.
    pub(super) fn saved(&self, run: &str, attempt: &str) -> Execution {
        let slot = self
            .settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!(
                "{}.json",
                native::attempt_slot("demo", run, attempt).unwrap()
            ));
        let saved: Value = serde_json::from_slice(&fs::read(slot).unwrap()).unwrap();
        serde_json::from_value(saved["execution"].clone()).unwrap()
    }
    pub(super) fn prepare(&self, service: &Service, run: &str) -> Value {
        service
            .prepare(
                "demo",
                run,
                Approval {
                    max_gpu_hours: 1.,
                    reason: String::new(),
                },
                T_PREPARE,
                GATE_EXPIRES,
                &self.transition(),
            )
            .unwrap()
    }
    pub(super) fn execute(&self, service: &Service, action: &str) -> cloud::Result<Value> {
        service.execute(
            action,
            &format!("EXECUTE {action}"),
            "owned fixture",
            T_EXECUTE,
            &self.transition(),
            &AtomicBool::new(false),
        )
    }
    pub(super) fn get(&self, service: &Service, action: &str) -> Value {
        service.get(action, T_RECONCILE).unwrap()
    }
    pub(super) fn reconcile(&self, service: &Service, action: &str) -> Value {
        service
            .reconcile(
                action,
                T_RECONCILE,
                &self.transition(),
                &AtomicBool::new(false),
            )
            .unwrap()
    }
    /// Everything `Runner::execute` does up to its claim, then the process dies.
    /// The Action stays EXECUTING and only the outbox handle survives the crash.
    pub(super) fn die_after_claim(&self, action: &str, execution: &Execution) -> Outbox {
        let registry = &self.settings.registry_root;
        let outbox = Outbox::open(&registry.join("cloud-submissions/effects")).unwrap();
        outbox
            .prepare(
                &self.provider.profile,
                &execution.job,
                execution.allocation,
                &|| Ok(()),
            )
            .unwrap();
        let claimed = Store::open_existing(registry.join("actions"))
            .unwrap()
            .claim(
                action,
                &format!("EXECUTE {action}"),
                &FrozenFiles {
                    execution_campaign_sha256: Some(execution.binding.run_sha256.clone()),
                    execution_manifest_sha256: Some(execution.binding.attempt_sha256.clone()),
                },
                ClaimContext {
                    now: T_EXECUTE,
                    transition_id: &self.transition(),
                    pid: std::process::id(),
                    reason: "owned fixture",
                },
            )
            .unwrap();
        assert!(claimed.execute);
        outbox
    }
}

pub(super) fn retry_request(run: &str) -> native::retry::Request {
    native::retry::Request {
        confirmation: String::new(),
        resume_from: None,
        restart_from: Some(native::retry::StartFrom {
            run_id: run.into(),
            attempt_id: "attempt-001".into(),
        }),
        max_gpu_hours: 1.,
        reason: String::new(),
    }
}

pub(super) fn renewal(action: &str) -> ml_exp_core::renewal::Request {
    ml_exp_core::renewal::Request {
        request_id: "c".repeat(32),
        confirmation: format!("RENEW {action}"),
    }
}

/// What the preparation route tells the cloud service about the Slurm executors.
pub(super) fn external(
    slurm: &slurm_service::Service,
) -> ml_exp_server::backends::cloud::service::ExternalExecutors {
    ml_exp_server::backends::cloud::service::ExternalExecutors {
        executors: slurm.executors(),
        code_delivery: slurm.code_executors(),
    }
}

pub(super) fn expired_gate(transition_id: &str) -> slurm_service::Context<'_> {
    slurm_service::Context {
        now: T_GATE_EXPIRED,
        expires: RENEWED_GATE_EXPIRES,
        transition_id,
    }
}

pub(super) fn open_gate(transition_id: &str) -> slurm_service::Context<'_> {
    slurm_service::Context {
        now: T_PREPARE,
        expires: GATE_EXPIRES,
        transition_id,
    }
}

#[test]
fn execute_creates_once_and_a_second_execute_makes_no_second_create() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (action, _) = f.ready(&service, "train");
        assert!(f.provider.calls().is_empty());
        let view = f.execute(&service, &action).unwrap();
        assert_eq!(view["status"], "VERIFIED");
        assert_eq!(view["cloud_observation"]["phase"], "OWNED");
        assert_eq!(view["cloud_observation"]["observation"]["state"], "RUNNING");
        assert_eq!(f.provider.creates(), 1);
        assert_eq!(f.execute(&service, &action).unwrap()["status"], "VERIFIED");
        assert_eq!(f.provider.creates(), 1);
        drop(service);
        let service = f.open();
        assert_eq!(f.execute(&service, &action).unwrap()["status"], "VERIFIED");
        assert_eq!(f.reconcile(&service, &action)["status"], "VERIFIED");
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn a_lost_reply_is_reconciled_after_reopen_with_one_create() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        f.provider.world().lose_create_reply = true;
        let service = f.open();
        let (action, _) = f.ready(&service, "train");
        let view = f.execute(&service, &action).unwrap();
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        assert_eq!(view["next_action"], "RECONCILE");
        assert_eq!(view["cloud_observation"]["phase"], "RECONCILE_REQUIRED");
        assert_eq!(view["cloud_observation"]["retry_safe"], false);
        assert_eq!(f.provider.creates(), 1);
        assert_eq!(
            f.execute(&service, &action).unwrap_err().code,
            "CLOUD_ACTION_UNAVAILABLE"
        );
        assert_eq!(f.provider.creates(), 1);
        drop(service);
        let service = f.open();
        // A failed read and a foreign row both leave the evidence uncertain.
        f.provider.world().down = true;
        let view = f.reconcile(&service, &action);
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        assert_eq!(
            view["cloud_observation"]["diagnostic"]["code"],
            "PROVIDER_DOWN"
        );
        {
            let mut world = f.provider.world();
            world.down = false;
            // The original create did reach the provider, under some other owner's tags.
            world.exists = true;
            world.foreign = true;
        }
        let view = f.reconcile(&service, &action);
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        assert_eq!(
            view["cloud_observation"]["diagnostic"]["code"],
            "CLOUD_EVIDENCE_INVALID"
        );
        assert_eq!(f.provider.creates(), 1);
        f.provider.world().foreign = false;
        let view = f.reconcile(&service, &action);
        assert_eq!(view["status"], "VERIFIED");
        assert_eq!(view["cloud_observation"]["phase"], "OWNED");
        assert!(view["cloud_observation"]["handle"]["job_id"].is_string());
        assert_eq!(f.execute(&service, &action).unwrap()["status"], "VERIFIED");
        assert_eq!(f.provider.creates(), 1);
    }
}

/// The create was confirmed and its handle saved, then the first observation
/// failed.
#[test]
fn a_failed_read_after_a_confirmed_create_recovers_with_one_create() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        // The create's own ownership read succeeds; the next read does not.
        f.provider.world().gets_left = Some(1);
        let service = f.open();
        let (action, _) = f.ready(&service, "train");
        let view = f.execute(&service, &action).unwrap();
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        assert_eq!(view["cloud_observation"]["phase"], "OWNED");
        assert_eq!(
            view["cloud_observation"]["diagnostic"]["code"],
            "PROVIDER_DOWN"
        );
        assert_eq!(f.provider.creates(), 1);
        drop(service);
        let service = f.open();
        let view = f.reconcile(&service, &action);
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        assert_eq!(f.provider.creates(), 1);
        f.provider.world().gets_left = None;
        let view = f.reconcile(&service, &action);
        assert_eq!(view["status"], "VERIFIED");
        assert_eq!(view["cloud_observation"]["observation"]["state"], "RUNNING");
        assert_eq!(f.execute(&service, &action).unwrap()["status"], "VERIFIED");
        assert_eq!(f.provider.creates(), 1);
    }
}

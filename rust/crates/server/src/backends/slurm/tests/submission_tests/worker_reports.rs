//! Worker reports, renewed gates and the delivery fixture.
use super::*;

#[test]
fn exact_worker_refresh_survives_restart_and_never_changes_submission_or_retrains() {
    check_worker_refresh(false);
}

#[test]
fn scheduler_outage_caches_worker_progress_before_confirming_completion() {
    check_worker_refresh(true);
}

fn check_worker_refresh(outage: bool) {
    let f = managed_fixture(
        "printf 'training started\\n'; printf '{\"step\":1,\"name\":\"custom/loss\",\"value\":2,\"unit\":\"nats/token\",\"variant_id\":\"a\"}\\n' > \"$OUTPUT_DIR/metrics.jsonl\"",
    );
    let service = f.service("ledger", true);
    let initial = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = initial["submission_id"].as_str().unwrap();
    assert!(service.refresh(id, NOW, &AtomicBool::new(false)).is_err());
    let prepared = f.prepared();
    f.tools(&prepared);
    let submitted = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    let bytes = fs::read(
        f.root
            .path()
            .join("project/runs/train/attempts/attempt-001/attempt.json"),
    )
    .unwrap();
    let plan = ml_exp_core::slurm::staging::admit(
        prepared.request.intent(),
        prepared.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap();
    let config = plan.managed.config;
    ml_exp_worker::managed::initialize(&config).unwrap();
    let (evidence, reference) = {
        let evidence = crate::experiments::Store::open(
            f.settings.bindings(),
            crate::deletion::RunFence::new(&f.settings.registry_root),
        )
        .unwrap();
        let reference = evidence
            .discover("demo")
            .unwrap()
            .runs
            .into_iter()
            .find(|r| r.reference.run_id == "train")
            .unwrap()
            .reference;
        (evidence, reference)
    };
    let flag = AtomicBool::new(false);
    let file = f.root.path().join("evidence");
    let running = fs::read_to_string(&file).unwrap();
    let job = running.replace("|RUNNING|0:01|", "|COMPLETED|00:00:54|");
    if outage {
        let initial = service.refresh(id, NOW, &flag).unwrap();
        assert_eq!(initial["worker_observation"]["phase"], "PREPARED");
        let mut before = evidence.snapshot(&reference).unwrap();
        service.apply_observation(&mut before).unwrap();
        assert!(before.attempts[0].metrics.records.is_empty());
    }
    ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();
    if outage {
        // The fixture's accounting query fails while the worker remains readable.
        fs::remove_file(&file).unwrap();
        let failure = crate::error::Error::from(service.refresh(id, NOW, &flag).unwrap_err());
        assert_eq!(failure.status, 503);
        assert_eq!(failure.code, "WORKER_OBSERVATION_UNAVAILABLE");
        assert!(
            failure
                .detail
                .contains("scheduler status is temporarily unavailable")
        );
        assert!(
            failure
                .detail
                .contains("worker sample was refreshed and cached")
        );
        assert!(!failure.detail.contains("worker evidence is unavailable"));

        let reader = f.service("ledger", false);
        let mut cached = evidence.snapshot(&reference).unwrap();
        reader.apply_observation(&mut cached).unwrap();
        assert_eq!(cached.attempts[0].metrics.records[0]["step"], 1);
        let meta = reader
            .run_list_meta("demo", "train", Some("attempt-001"))
            .unwrap()
            .unwrap();
        assert_eq!(meta["run_state"], "RUNNING");
        fs::write(file, job).unwrap();
        let recovered = service.refresh(id, NOW, &flag).unwrap();
        assert_eq!(recovered["worker_observation"]["phase"], "FINISHED");
        assert_eq!(reader.get(id, NOW).unwrap()["run_state"], "SUCCEEDED");
        assert_eq!(
            fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
            "call\n"
        );
        return;
    }
    // The job has finished on the cluster. Only sacct has been sampled.
    fs::write(file, job).unwrap();
    service
        .refresh_scheduler(id, NOW, &AtomicBool::new(false))
        .unwrap();
    let meta = service
        .run_list_meta("demo", "train", Some("attempt-001"))
        .unwrap()
        .unwrap();
    assert_eq!(meta["state"], "SUCCEEDED");
    assert_eq!(meta["run_state"], "FINALIZING");
    let filtered = |executor| {
        service
            .run_list_meta_filtered("demo", "train", Some("attempt-001"), Some(executor))
            .unwrap()
    };
    assert!(filtered("other-executor").is_none());
    assert_eq!(
        filtered(meta["backend_id"].as_str().unwrap()).unwrap(),
        meta
    );
    assert_eq!(meta["elapsed_seconds"], 54);
    assert_eq!(service.get(id, NOW).unwrap()["run_state"], "FINALIZING");
    let refreshed = service.refresh(id, NOW, &AtomicBool::new(false)).unwrap();
    let meta = service
        .run_list_meta("demo", "train", Some("attempt-001"))
        .unwrap()
        .unwrap();
    assert_eq!(meta["run_state"], "SUCCEEDED");
    assert_eq!(meta["elapsed_seconds"], 54);
    assert_eq!(service.get(id, NOW).unwrap()["run_state"], "SUCCEEDED");
    assert_eq!(refreshed["execution"], submitted["execution"]);
    assert_eq!(refreshed["worker_observation"]["phase"], "FINISHED");
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    let mut snapshot = evidence.snapshot(&reference).unwrap();
    service.apply_observation(&mut snapshot).unwrap();
    let collection =
        crate::read_model::attempt_collection(&snapshot, "attempt-001", 1793145600.).unwrap();
    assert_eq!(collection["training"]["status"], "COMPLETED");
    assert_eq!(collection["training"]["exit_code"], 0);
    assert_eq!(collection["download_available"], false);
    let logs = crate::read_model::attempt_logs(
        &snapshot,
        "attempt-001",
        &crate::read_model::LogQuery::default(),
    )
    .unwrap();
    assert_eq!(logs["streams"]["stdout"]["lines"][0], "training started");
    assert_eq!(snapshot.attempts[0].metrics.records[0]["variant_id"], "a");
    assert!(!snapshot.attempts[0].metrics.truncated);
    drop(service);
    let service = f.service("ledger", false);
    service.refresh(id, NOW, &AtomicBool::new(false)).unwrap(); // reads work with submissions disabled
    let mut after = evidence.snapshot(&reference).unwrap();
    service.apply_observation(&mut after).unwrap();
    assert_eq!(
        after.attempts[0].metrics.records,
        snapshot.attempts[0].metrics.records
    );
    // Temporarily missing worker state preserves the last accepted sample.
    let state = config.attempt_root.join(".managed-launch.lock");
    fs::rename(&state, state.with_extension("saved")).unwrap();
    assert!(matches!(
        service.refresh(id, NOW, &AtomicBool::new(false)),
        Err(ServiceError::ObservationUnavailable)
    ));
    let mut retained = evidence.snapshot(&reference).unwrap();
    service.apply_observation(&mut retained).unwrap();
    assert_eq!(
        retained.attempts[0].metrics.records,
        snapshot.attempts[0].metrics.records
    );
    assert_eq!(
        fs::read(
            f.root
                .path()
                .join("project/runs/train/attempts/attempt-001/attempt.json")
        )
        .unwrap(),
        bytes
    );
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

/// `ml-exp wait` refreshes every Run it watches, and most of them start in the queue.
#[test]
fn refreshing_a_queued_job_answers_from_the_scheduler_until_it_starts() {
    let f = managed_fixture("true");
    let service = f.service("ledger", true);
    let first = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = first["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    let file = f.root.path().join("evidence");
    let running = fs::read_to_string(&file).unwrap();
    fs::write(&file, running.replace("|RUNNING|0:01|", "|PENDING|0:00|")).unwrap();
    let flag = AtomicBool::new(false);
    service
        .execute(id, &format!("EXECUTE {id}"), "", context(3), &flag)
        .unwrap();
    let state = |view: &serde_json::Value| {
        view["execution"]["result"]["observation"]["status"]["state"].clone()
    };
    let queued = service.refresh(id, NOW, &flag).unwrap();
    assert_eq!(queued["submission_id"], id);
    assert_eq!(state(&queued), "QUEUED");
    assert!(queued["worker_observation"].is_null());
    // The job has started, but its worker has written nothing yet.
    fs::write(&file, &running).unwrap();
    assert!(matches!(
        service.refresh(id, NOW, &flag),
        Err(ServiceError::ObservationUnavailable)
    ));
    assert_eq!(state(&service.get(id, NOW).unwrap()), "RUNNING");
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

#[test]
fn expired_unsubmitted_gate_renewal_preserves_identity_and_survives_response_loss() {
    let f = Fixture::new();
    let service = f.service("ledger", false);
    let first = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let original = first["submission_id"].as_str().unwrap();
    let request = ml_exp_core::renewal::Request {
        request_id: "a".repeat(32),
        confirmation: format!("RENEW {original}"),
    };
    assert!(
        service
            .renew(original, request.clone(), context(3))
            .is_err()
    );
    let later = || Context {
        now: "2026-10-28T02:00:00Z",
        expires: "2026-10-28T02:30:00Z",
        transition_id: "00000000000000000000000000000004",
    };
    let before = f.prepared();
    let renewed = service.renew(original, request.clone(), later()).unwrap();
    let id = renewed["submission_id"].as_str().unwrap().to_owned();
    assert_ne!(id, original);
    assert_eq!(renewed["status"], "PREPARED");
    assert_eq!(renewed["scheduler_mutation_performed"], false);
    let after = f.prepared();
    assert!(before.binding == after.binding);
    assert!(before.request == after.request);
    assert_eq!(before.definition_sha256, after.definition_sha256);
    let old = service.get(original, later().now).unwrap();
    assert_eq!(old["status"], "PREPARED");
    assert_eq!(old["replacement_submission_id"], id);
    assert_eq!(
        service.get(&id, later().now).unwrap()["renewed_from"],
        original
    );
    drop(service);
    // The original stays refused past its gate, on a service that could execute it.
    let enabled = f.service("ledger", true);
    assert!(matches!(
        enabled.execute(
            original,
            &format!("EXECUTE {original}"),
            "expired",
            later(),
            &AtomicBool::new(false)
        ),
        Err(ServiceError::Runner(
            crate::backends::slurm::action::Error::Action(crate::operations::Error::Decision(
                ml_exp_core::operations::Error::Expired
            ))
        ))
    ));
    drop(enabled);
    let service = f.service("ledger", false);
    assert_eq!(
        service.renew(original, request.clone(), later()).unwrap()["submission_id"],
        id
    );
    assert_eq!(
        service.for_run("demo", "train", later().now).unwrap()["submission_id"],
        id
    );
    let mut another = request;
    another.request_id = "b".repeat(32);
    assert!(service.renew(original, another, later()).is_err());
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn an_expired_execute_makes_no_provider_call_and_renew_still_works() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let first = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let original = first["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    let later = |transition_id: &'static str| Context {
        now: "2026-10-28T02:00:00Z",
        expires: "2026-10-28T02:30:00Z",
        transition_id,
    };
    assert!(matches!(
        service.execute(
            original,
            &format!("EXECUTE {original}"),
            "too late",
            later("00000000000000000000000000000004"),
            &AtomicBool::new(false)
        ),
        Err(ServiceError::Runner(
            crate::backends::slurm::action::Error::Action(crate::operations::Error::Decision(
                ml_exp_core::operations::Error::Expired
            ))
        ))
    ));
    let unchanged = service.get(original, later("").now).unwrap();
    assert_eq!(unchanged["status"], "PREPARED");
    assert_eq!(unchanged["next_action"], "REPREPARE");
    assert!(unchanged["execution"]["started_at"].is_null());
    assert!(!f.root.path().join("calls").exists());
    assert!(!f.root.path().join("sbatch-calls").exists());
    let renewed = service
        .renew(
            original,
            ml_exp_core::renewal::Request {
                request_id: "a".repeat(32),
                confirmation: format!("RENEW {original}"),
            },
            later("00000000000000000000000000000005"),
        )
        .unwrap();
    assert_eq!(renewed["status"], "PREPARED");
    assert_eq!(renewed["next_action"], "EXECUTE");
    // The replacement is one job, sent once.
    let id = renewed["submission_id"].as_str().unwrap();
    let done = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "renewed",
            later("00000000000000000000000000000006"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

pub(super) const CODE_CHILD: &str = "ML_EXPD_SYNTHETIC_CODE_CHILD";

/// The gateway's `code-receive` in a delivery test: the real receiver, run in this test
/// binary by the worker script below. Its answer goes through files, because the test
/// harness writes to its own standard output.
#[test]
fn code_receive_child() {
    use ml_exp_core::slurm::delivery::{CODE_ABSENT, CODE_READY, CODE_REFUSED, CODE_REUSED};
    let Some(root) = std::env::var_os(CODE_CHILD) else {
        return;
    };
    let root = PathBuf::from(root);
    let args: Vec<String> = fs::read_to_string(root.join("code-args"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(args[..2], ["code-receive".to_owned(), "--root".into()]);
    let parent = PathBuf::from(&args[2]);
    let source = &args[4];
    let answer = if args.iter().any(|arg| arg == "--check") {
        ml_exp_worker::cloud_code::check_shared(&parent, source)
            .map(|ready| if ready { CODE_READY } else { CODE_ABSENT })
    } else {
        ml_exp_worker::cloud_code::receive_shared(&parent, source, &mut std::io::stdin().lock())
            .map(|reused| if reused { CODE_REUSED } else { CODE_READY })
    };
    let (line, exit) = match answer {
        Ok(line) => (line, 0),
        Err(error) => {
            fs::write(root.join("code-refusal"), error.to_string()).unwrap();
            (CODE_REFUSED, 1)
        }
    };
    // The gateway prints a login notice before both checks and transfers.
    fs::write(
        root.join("code-answer"),
        format!("Synthetic gateway notice\r\n{line}\n"),
    )
    .unwrap();
    fs::write(root.join("code-exit"), exit.to_string()).unwrap();
}

/// The server's store of every release's worker, counting what it sends.
pub(super) struct Workers {
    pub(super) store: PathBuf,
    pub(super) current: String,
    pub(super) sent: std::sync::atomic::AtomicUsize,
    /// Whether a job may restore a checkpoint from its copy in the object store.
    pub(super) archives: AtomicBool,
}

impl crate::backends::slurm::service::RuntimeBuilder for Workers {
    fn slurm_runtime(&self, _: &str, _: &str, _: &str) -> Result<Runtime, ServiceError> {
        Err(ServiceError::Authority)
    }
    fn supports_archive_restore(&self) -> bool {
        self.archives.load(Ordering::SeqCst)
    }
    fn current_worker(&self) -> Option<String> {
        Some(self.current.clone())
    }
    fn worker_file(&self, sha256: &str) -> Result<(u64, fs::File), ServiceError> {
        self.sent.fetch_add(1, Ordering::SeqCst);
        let file = fs::File::open(self.store.join(&sha256[7..]))
            .map_err(|_| ServiceError::WorkerUnavailable)?;
        Ok((file.metadata().unwrap().len(), file))
    }
}

/// A backend with a delivery root, and a worker store whose worker is a script.
pub(super) struct Delivering {
    pub(super) f: Fixture,
    pub(super) workers: Arc<Workers>,
    pub(super) bytes: Vec<u8>,
    pub(super) root: String,
    pub(super) helper: PathBuf,
}

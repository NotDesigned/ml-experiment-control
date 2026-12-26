//! The order of scheduler and worker reports.
use super::*;

impl ModelAttempt {
    pub(crate) fn new(command: &str) -> Self {
        Self::with_options(command, &json!({}))
    }

    /// The options are entries of the Run's `native_creation`.
    pub(crate) fn with_options(command: &str, options: &Value) -> Self {
        let fixture = managed_fixture(command);
        for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
            let path = fixture
                .root
                .path()
                .join("project/runs/train")
                .join(filename);
            let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            for (name, option) in options.as_object().unwrap() {
                value["native_creation"][name] = option.clone();
            }
            write(&path, &value);
        }
        let service = fixture.service("ledger", true);
        let initial = service
            .prepare("demo", "train", approval(), context(1))
            .unwrap();
        let id = initial["submission_id"].as_str().unwrap();
        let prepared = fixture.prepared();
        fixture.tools(&prepared);
        service
            .execute(
                id,
                &format!("EXECUTE {id}"),
                "",
                context(3),
                &AtomicBool::new(false),
            )
            .unwrap();
        service
            .refresh_scheduler(id, NOW, &AtomicBool::new(false))
            .unwrap();
        Self { fixture, prepared }
    }

    pub(crate) fn action(&self) -> &str {
        self.prepared.plan["action_id"].as_str().unwrap()
    }

    pub(crate) fn reopen(&self) -> Service {
        self.fixture.service("ledger", true)
    }

    pub(crate) fn complete_job(&self, service: &Service) {
        self.end_job(service, "COMPLETED");
    }

    pub(crate) fn end_job(&self, service: &Service, state: &str) {
        let file = self.fixture.root.path().join("evidence");
        let job = fs::read_to_string(&file)
            .unwrap()
            .replace("|RUNNING|0:01|", &format!("|{state}|00:00:54|"));
        fs::write(file, job).unwrap();
        service
            .refresh_scheduler(self.action(), NOW, &AtomicBool::new(false))
            .unwrap();
    }

    pub(crate) fn receive(&self, service: &Service) {
        let request = &self.prepared.request;
        let plan = ml_exp_core::slurm::staging::admit(
            request.intent(),
            request.prepared_content().unwrap().0.as_bytes(),
        )
        .unwrap();
        let config = plan.managed.config;
        ml_exp_worker::managed::initialize(&config).unwrap();
        ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();
        service
            .refresh(self.action(), NOW, &AtomicBool::new(false))
            .unwrap();
    }

    pub(crate) fn assert_display(&self, service: &Service, case: &crate::model::Case) {
        let meta = service
            .run_list_meta("demo", "train", Some("attempt-001"))
            .unwrap()
            .unwrap();
        assert_eq!(meta["run_state"], case.state["display"], "{case:?}");
        if case.state["schedulerOK"] == true {
            assert_eq!(
                service.get(self.action(), NOW).unwrap()["run_state"],
                case.state["display"],
                "{case:?}"
            );
        }
        assert_eq!(
            fs::read_to_string(self.fixture.root.path().join("sbatch-calls")).unwrap(),
            "call\n"
        );
    }

    pub(crate) fn initial(graph: &[crate::model::Case]) -> &crate::model::Case {
        graph
            .iter()
            .find(|c| c.state["schedulerOK"] == false && c.state["worker"] == "Missing")
            .unwrap()
    }

    pub(crate) fn receipt<'a>(
        graph: &'a [crate::model::Case],
        from: &crate::model::Case,
        worker: &str,
    ) -> &'a crate::model::Case {
        let mut targets = from.next["Receive"]
            .iter()
            .map(|&id| &graph[id])
            .filter(|c| c.state["worker"] == worker);
        let target = targets
            .next()
            .unwrap_or_else(|| panic!("no {worker} receipt from {from:?}"));
        assert!(targets.next().is_none());
        eprintln!("{} --Receive--> {}", from.state, target.state);
        target
    }
}

#[test]
fn service_get_projects_failed_slurm_job_without_worker_receipt_or_logs() {
    let attempt = ModelAttempt::new("exit 1");
    let service = attempt.reopen();
    let file = attempt.fixture.root.path().join("evidence");
    let failed = fs::read_to_string(&file)
        .unwrap()
        .replace("|RUNNING|0:01|0:0", "|FAILED|00:00:17|1:0");
    fs::write(file, failed).unwrap();
    service
        .refresh_scheduler(attempt.action(), NOW, &AtomicBool::new(false))
        .unwrap();

    let view = service.get(attempt.action(), NOW).unwrap();
    assert_eq!(view["run_state"], "FAILED");
    assert!(view["worker_observation"].is_null());
    assert_eq!(
        view["execution"]["result"]["observation"]["status"]["state"],
        "FAILED"
    );
    assert_eq!(
        view["execution"]["result"]["observation"]["status"]["raw_state"],
        "FAILED"
    );
    assert_eq!(
        view["execution"]["result"]["observation"]["status"]["exit_code"],
        "1:0"
    );
    assert!(
        view["execution"]["result"]["observation"]
            .get("logs")
            .is_none()
    );
}

#[test]
fn model_completion_receipt_order() {
    let graph = crate::model::graph("Completion");
    for (command, worker) in [("exit 0", "Clean"), ("exit 7", "Failed")] {
        for worker_first in [true, false] {
            let attempt = ModelAttempt::new(command);
            let service = attempt.reopen();
            let mut case = ModelAttempt::initial(&graph);
            attempt.assert_display(&service, case);
            for receive in [worker_first, !worker_first] {
                if receive {
                    attempt.receive(&service);
                    case = ModelAttempt::receipt(&graph, case, worker);
                } else {
                    attempt.complete_job(&service);
                    case = case.step(&graph, "JobCompleted");
                }
                attempt.assert_display(&service, case);
            }
            drop(service);
            attempt.assert_display(&attempt.reopen(), case);
        }
    }
}

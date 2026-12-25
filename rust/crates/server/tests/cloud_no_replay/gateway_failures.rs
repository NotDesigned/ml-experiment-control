//! Armed Slurm jobs whose delivery to the gateway fails before anything is sent.
use super::{
    armed::{armed, eventually, now, show},
    *,
};
use ml_exp_server::AutoSubmit;

struct Undelivered {
    cloud: Arc<Service>,
    slurm: Arc<slurm_service::Service>,
    api: Arc<Api>,
    calls: std::path::PathBuf,
    id: String,
    f: Fixture,
}

impl Undelivered {
    /// An armed job on a gateway that ends each command with `answer`.
    fn new(answer: &str) -> Self {
        let f = Fixture::new(Kind::Pai);
        let cloud = Arc::new(f.open());
        let (target, runtime, profile) = slurm_parts(&f);
        let runtime_id = runtime.runtime_id.clone();
        let (mut backend, calls) = slurm_backend(&f, target, runtime, profile);
        let script = format!(
            "#!/bin/sh\nprintf 'call\\n' >> '{}'\n{answer}\n",
            calls.display()
        );
        fs::write(&backend.ssh.ssh_binary, script).unwrap();
        let program = f.temp.path().join("worker");
        fs::write(&program, b"worker").unwrap();
        backend.delivery = Some(ml_exp_core::slurm::delivery::Settings {
            root: format!("{}/ml-exp", backend.profile.mount_root),
        });
        backend.worker_binary = Some(program);
        backend.worker_sha256 = Some(helper::sha256_bytes(b"worker"));
        let slurm = Arc::new(
            slurm_service::Service::open(
                f.settings.clone(),
                f.sources.clone(),
                None,
                vec![backend],
                true,
            )
            .unwrap()
            .with_run_creation(true)
            .unwrap(),
        );
        slurm.start_dispatchers().unwrap();
        let request = preparation_request(slurm_preparation(&runtime_id, REQUEST_A, "delivered"));
        let id = armed(&cloud, request, Some(&external(&slurm)));
        let api = routing_api(&f, Some(slurm.clone()), Some(cloud.clone()));
        Self {
            cloud,
            slurm,
            api,
            calls,
            id,
            f,
        }
    }
    fn tries(&self) -> usize {
        fs::read_to_string(&self.calls)
            .unwrap_or_default()
            .lines()
            .count()
    }
    fn action(&self) -> String {
        let view = show(&self.cloud, &self.id);
        view["submission"]["submission_id"]
            .as_str()
            .unwrap()
            .to_owned()
    }
    /// One pass, until the queue has dropped the job that the gateway did not take.
    fn fail_once(&self, worker: &mut AutoSubmit) -> Value {
        let before = self.tries();
        worker.pass(&self.api);
        assert_eq!(show(&self.cloud, &self.id)["auto_submitted"], false);
        let read = || self.slurm.get(&self.action(), &now()).unwrap();
        eventually("the failed delivery", || read()["dispatch_phase"].is_null());
        assert!(self.tries() > before);
        let current = read();
        assert_eq!(current["status"], "PREPARED");
        current["delivery_failure"].clone()
    }
}

#[tokio::test]
async fn a_failed_slurm_delivery_is_repeated_until_someone_cancels() {
    let job = Undelivered::new("exit 1");
    let mut worker = AutoSubmit::default();
    for _ in 0..2 {
        assert_eq!(job.fail_once(&mut worker), "UNCONFIRMED");
    }
    let tries = job.tries();
    let action = job.action();
    let app = routing_app(&job.f, job.api.clone());
    let (status, answer) = routed(
        &app,
        "POST",
        &format!("/api/submissions/{action}/cancel"),
        &json!({"confirmation":format!("CANCEL {action}")}).to_string(),
    )
    .await;
    assert_eq!(
        (status, answer["code"].as_str()),
        (409, Some("SUBMISSION_NOT_SENT"))
    );
    worker.pass(&job.api);
    assert!(job.cloud.pending_auto_submit_preparations().is_empty());
    assert_eq!(job.tries(), tries);
}

/// A gateway can lock an account whose login fails again and again.
#[test]
fn a_refused_gateway_login_is_not_repeated() {
    let job = Undelivered::new("echo 'Permission denied (publickey).' >&2\nexit 255");
    let mut worker = AutoSubmit::default();
    assert_eq!(job.fail_once(&mut worker), "AUTHENTICATION_FAILED");
    let tries = job.tries();
    worker.pass(&job.api);
    assert_eq!(show(&job.cloud, &job.id)["auto_submitted"], true);
    assert!(job.cloud.pending_auto_submit_preparations().is_empty());
    assert_eq!(job.tries(), tries);
}

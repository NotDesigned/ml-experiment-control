//! Metrics filled from a published archive.
use super::*;

/// A purge record saved just before the service stopped, so its job was never asked
/// for: the next request asks once, a repeat observes it, and only a job proven to have
/// failed leads to one further job running the same plan.
#[test]
fn a_submitted_purge_without_a_job_is_asked_once_and_a_failed_job_once_more() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let (action, execution) = c.f.ready(&service, "train");
    c.f.execute(&service, &action).unwrap();
    let request = canonical::digest(&json!([
        "native-state-purge.v1",
        "demo",
        "train",
        "attempt-001"
    ]))
    .unwrap();
    let plan = ml_exp_core::maintenance::Plan {
        contract: "native-storage-maintenance.v1".into(),
        config: execution.package().unwrap().config,
        selection: ml_exp_core::maintenance::Selection::State,
        request_id: request[..32].into(),
    };
    private(
        &c.f.settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!(
                "{}.json.state-purge.json",
                native::attempt_slot("demo", "train", "attempt-001").unwrap()
            )),
        &json!({"contract":"native-state-purge.v1","plan":plan,"trigger":"automatic",
            "eligible_at":T_RECONCILE,"submitted_at":T_RECONCILE}),
    );
    let purge = || {
        service
            .purge_state("demo", "train", "attempt-001", false, T_RECONCILE)
            .unwrap()
    };
    let maintenance = || {
        c.sync_entries()
            .into_iter()
            .filter(|entry| {
                entry["job"]["run_id"]
                    .as_str()
                    .unwrap()
                    .starts_with("maintenance-")
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(purge()["status"], "PURGING");
    assert_eq!(c.provider.creates(), 2);
    for _ in 0..2 {
        assert_eq!(purge()["status"], "PURGING");
    }
    drop(service);
    let service = c.open();
    assert_eq!(
        service
            .purge_state("demo", "train", "attempt-001", false, T_RECONCILE)
            .unwrap()["job_attempt"],
        0
    );
    assert_eq!(c.provider.creates(), 2);
    assert_eq!(maintenance().len(), 1);
    c.provider.set_state("FAILED");
    let view = service
        .purge_state("demo", "train", "attempt-001", false, T_RECONCILE)
        .unwrap();
    assert_eq!(view["job_attempt"], 1, "{view}");
    assert_eq!(view["status"], "PURGING");
    assert_eq!(c.provider.creates(), 3);
    service
        .purge_state("demo", "train", "attempt-001", false, T_RECONCILE)
        .unwrap();
    assert_eq!(c.provider.creates(), 3);
    let jobs = maintenance();
    assert_eq!(jobs.len(), 2);
    assert_ne!(jobs[0]["job"]["run_id"], jobs[1]["job"]["run_id"]);
    assert_ne!(
        jobs[0]["job"]["submission_token"],
        jobs[1]["job"]["submission_token"]
    );
    // The same plan, so the worker resumes or returns its receipt.
    assert_eq!(jobs[0]["job"]["command"], jobs[1]["job"]["command"]);
}

/// One record as Python's `json.dumps` writes it, which is how training code writes
/// `METRICS_PATH`.
pub(super) fn metric_line(text: &mut String, name: &str, value: f64, step: u64, dataset: &str) {
    text.push_str(&format!(
        "{{\"ml_exp\":1, \"name\": \"{name}\", \"value\": {value}, "
    ));
    text.push_str(&format!("\"unit\": \"nats/token\", \"step\": {step}, "));
    text.push_str(&format!("\"dataset_id\": \"{dataset}\"}}\n"));
}

/// A training loss each step and a validation loss every hundred: about ten pages.
pub(super) fn training_metrics() -> Vec<u8> {
    let mut text = String::new();
    for step in 1..=12_000u64 {
        let noise = ((step * 7919) % 97) as f64 / 10_000.0;
        let train = 2.0 + 8.0 / (step as f64 + 10.0) + noise;
        metric_line(&mut text, "train_loss", train, step, "training-v1");
        if step % 100 == 0 {
            let validation = 2.1 + 8.0 / (step as f64 + 12.0);
            metric_line(
                &mut text,
                "validation_loss",
                validation,
                step,
                "validation-v1",
            );
        }
    }
    text.into_bytes()
}

pub(super) const PAGE: usize = ml_exp_core::managed::history::PAGE_BYTES;

/// A PAI Run whose worker streamed `metrics.jsonl` one page per tick and ran out of
/// drain time, then published its result archive to the object store.
pub(super) struct MetricGap {
    pub(super) f: Fixture,
    pub(super) oss: Arc<FakeOss>,
    pub(super) origin: String,
    pub(super) service: Service,
    pub(super) action: String,
    pub(super) package: ml_exp_core::cloud::launch::Package,
    pub(super) metrics: Vec<u8>,
}

impl MetricGap {
    pub(super) fn new() -> Self {
        Self::with_archive(false)
    }

    pub(super) fn with_archive(archive: bool) -> Self {
        let f = Fixture::new(Kind::Pai);
        let oss = Arc::new(FakeOss::default());
        let origin = oss.start();
        let service = Self::open_with(&f, &origin);
        let (action, execution) = f.ready_with_archive(&service, "train", archive);
        f.execute(&service, &action).unwrap();
        let package = execution.package().unwrap();
        assert!(package.result_upload);
        Self {
            f,
            oss,
            origin,
            service,
            action,
            package,
            metrics: training_metrics(),
        }
    }

    /// A service with the object store, as the daemon opens it, also after a restart.
    pub(super) fn open_with(f: &Fixture, origin: &str) -> Service {
        let credentials = f.temp.path().join("oss-credentials");
        // Written once; a restart reads the same file.
        if !credentials.exists() {
            private(
                &credentials,
                &json!({"access_key_id":"id","access_key_secret":"secret"}),
            );
        }
        let mut config: Value = serde_json::from_slice(&f.config).unwrap();
        config["artifacts"] = json!({"endpoint":"oss-cn-example.aliyuncs.com","bucket":"bucket",
            "prefix":"users/alice/ml-expd/","credentials_file":credentials});
        let mut service = Service::open_with_transport(
            f.settings.clone(),
            Settings::from_slice(&serde_json::to_vec(&config).unwrap()).unwrap(),
            f.sources.clone(),
            None,
            Default::default(),
            f.provider.clone(),
        )
        .unwrap();
        service.redirect_objects_for_tests(origin.into());
        service
    }

    pub(super) fn restart(&mut self) {
        self.service = Self::open_with(&self.f, &self.origin);
    }

    /// What an explicit fill of the Action answers.
    pub(super) fn fill(&self, now: &str) -> Value {
        self.service.fill_metric_gap_for(&self.action, now).unwrap()
    }

    /// The worker's cursor after the first `at` bytes of `metrics.jsonl`.
    pub(super) fn cursor(&self, at: usize) -> Value {
        let prefix = helper::sha256_bytes(&self.metrics[..at]);
        json!({"inode":4242,"offset_bytes":at,"prefix_sha256":prefix})
    }

    /// One exchange packet: the page `[start, end)` of the file while it was `written`
    /// bytes long, and its last 128 KiB as the worker's metrics window.
    pub(super) fn packet(
        &self,
        sequence: u64,
        previous: Option<String>,
        (start, end, written): (usize, usize, usize),
        finished: bool,
    ) -> ml_exp_core::cloud::exchange::Packet {
        let sha = helper::sha256_bytes;
        let package = &self.package;
        let config_sha256 = sha(&serde_json::to_vec(&package.config).unwrap());
        let binding = package.config.binding().unwrap();
        let environment = (!package.config.runtime_environment.is_empty()).then(|| "a".repeat(64));
        let receipt = if finished {
            json!({"contract":ml_exp_core::managed::evidence::CONTRACT,
                "identity":binding.identity,"manifest_sha256":binding.sha256,
                "process":{"exit_code":0,"termination_signal":null,"timed_out":false,
                    "cancelled":false,"error":null,"stdout_sha256":sha(b"step 12000\n"),
                    "stderr_sha256":sha(b""),"stdout_dropped_bytes":0,"stderr_dropped_bytes":0},
                "training":"COMPLETED","download_available":false,
                "runtime_environment_sha256":environment})
        } else {
            Value::Null
        };
        let file = &self.metrics[..written];
        let tail = written.saturating_sub(128 * 1024);
        let window = json!({"text":String::from_utf8(file[tail..].to_vec()).unwrap(),
            "offset_bytes":tail,"total_bytes":written,
            "problem":if tail > 0 {json!("TRUNCATED")} else {Value::Null}});
        let value = json!({"contract":ml_exp_core::cloud::exchange::CONTRACT,
            "sequence":sequence,"previous_sha256":previous,
            "package_sha256":sha(&serde_json::to_vec(package).unwrap()),
            "evidence":{"contract":ml_exp_core::managed::remote::OBSERVATION_CONTRACT,
                "config_sha256":config_sha256,"job_id":binding.sha256,
                "worker":{"contract":ml_exp_core::managed::evidence::CONTRACT,
                    "identity":binding.identity,"manifest_sha256":binding.sha256,
                    "phase":if finished {"FINISHED"} else {"STARTED"},"safe_to_retry":false,
                    "receipt":receipt,"runtime_environment_sha256":environment},
                "stdout":{"text":"step 12000\n","offset_bytes":0,"total_bytes":11,"problem":null},
                "stderr":{"text":"","offset_bytes":0,"total_bytes":0,"problem":null},
                "metrics":window},
            "history":{"contract":ml_exp_core::managed::history::CONTRACT,
                "config_sha256":config_sha256,
                "start":if start == 0 {Value::Null} else {self.cursor(start)},
                "next":self.cursor(end),"bytes":file[start..end],"total_bytes":written,
                "process_finished":finished},
            "checkpoint":null});
        serde_json::from_value(value).unwrap()
    }

    pub(super) fn receive(&self, packet: &ml_exp_core::cloud::exchange::Packet) {
        self.service
            .receive(
                "demo",
                "train",
                "attempt-001",
                &self.package.channel.token,
                packet,
                T_RECONCILE,
            )
            .unwrap();
    }

    /// Two pages while training, then one after it finished: the drain budget ran out
    /// with most of the file still unsent.
    pub(super) fn stream(&self) {
        let total = self.metrics.len();
        assert!(total > 8 * PAGE, "{total}");
        let first = self.packet(1, None, (0, PAGE, PAGE + 9000), false);
        self.receive(&first);
        let second = self.packet(
            2,
            Some(first.sha256().unwrap()),
            (PAGE, 2 * PAGE, 2 * PAGE + 500),
            false,
        );
        self.receive(&second);
        let last = self.packet(
            3,
            Some(second.sha256().unwrap()),
            (2 * PAGE, 3 * PAGE, total),
            true,
        );
        self.receive(&last);
    }

    /// Every page of the file. With `drained` the last one comes after training finished
    /// and completes the stream; without it the cursor reaches the end while training
    /// runs, and the finished packet that follows carries no page.
    pub(super) fn stream_whole(&self, drained: bool) {
        let total = self.metrics.len();
        let (mut start, mut sequence, mut previous) = (0, 1, None);
        while start < total {
            let end = (start + PAGE).min(total);
            let finished = drained && end == total;
            let packet = self.packet(sequence, previous, (start, end, total), finished);
            self.receive(&packet);
            previous = Some(packet.sha256().unwrap());
            (start, sequence) = (end, sequence + 1);
        }
        if !drained {
            let mut last = self.packet(sequence, previous, (total, total, total), true);
            last.history = None;
            self.receive(&last);
        }
    }

    /// What the worker does after training: pack `OUTPUT_DIR`, send the archive's part
    /// to the object store with its ticket, and complete. `archived` is the
    /// `metrics.jsonl` that `OUTPUT_DIR` held by then.
    pub(super) fn publish(&self, archived: &[u8]) {
        self.try_publish(archived).unwrap();
    }

    pub(super) fn try_publish(&self, archived: &[u8]) -> cloud::Result<()> {
        use ml_exp_core::{
            artifacts::{ArchiveReceipt, publication::Bundle},
            cloud::exchange::{ArtifactOperation, ArtifactRequest},
        };
        use std::io::{Read, Seek};
        let outputs = tempfile::tempdir().unwrap();
        let root = outputs.path();
        fs::write(root.join("checkpoint.ready.json"), b"{\"step\": 12000}\n").unwrap();
        // A name past the 100 bytes a tar header holds, before `metrics.jsonl`.
        let long = "per_example_scores_validation_v1_".repeat(4);
        let long = format!("eval/{long}.jsonl");
        fs::create_dir_all(root.join("eval")).unwrap();
        fs::write(root.join(&long), b"{\"id\": 1, \"nll\": 2.5}\n").unwrap();
        fs::write(root.join("metrics.jsonl"), archived).unwrap();
        fs::create_dir_all(root.join("model")).unwrap();
        let weights: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        fs::write(root.join("model/final.safetensors"), weights).unwrap();
        let mut tar = tempfile::tempfile().unwrap();
        let (sha256, bytes, files, skipped) = ml_exp_io::artifacts::pack(
            &Directory::open(root, false).unwrap(),
            &mut tar,
            &Default::default(),
        )
        .unwrap();
        let mut archive = Vec::new();
        tar.rewind().unwrap();
        tar.read_to_end(&mut archive).unwrap();
        let package_sha256 = helper::sha256_bytes(&serde_json::to_vec(&self.package).unwrap());
        let bundle = Bundle {
            contract: ml_exp_core::artifacts::publication::CONTRACT.into(),
            intent_sha256: package_sha256.clone(),
            config_sha256: helper::sha256_bytes(&serde_json::to_vec(&self.package.config).unwrap()),
            archive: ArchiveReceipt {
                project: "demo".into(),
                run_id: "train".into(),
                attempt_id: "attempt-001".into(),
                object_key: format!("demo/train/attempt-001/{sha256}.tar"),
                sha256,
                bytes,
                files,
            },
            skipped,
        };
        let send = |operation| {
            self.service.receive_artifacts(
                "demo",
                "train",
                "attempt-001",
                &self.package.channel.token,
                ArtifactRequest {
                    package_sha256: package_sha256.clone(),
                    operation,
                },
                T_RECONCILE,
            )
        };
        send(ArtifactOperation::Prepare {
            bundle: Box::new(bundle),
        })?;
        let ticket = send(ArtifactOperation::Ticket { part: 0 }).unwrap();
        let status = reqwest::blocking::Client::new()
            .put(ticket["url"].as_str().unwrap())
            .header("x-oss-forbid-overwrite", "true")
            .body(archive.clone())
            .send()
            .unwrap()
            .status();
        assert_eq!(status.as_u16(), 200);
        let crc = ml_exp_core::checkpoints::archive::crc64(&archive);
        let published = send(ArtifactOperation::Complete {
            part_crc64: vec![crc],
        })
        .unwrap();
        assert_eq!(published["published"], true);
        Ok(())
    }
}

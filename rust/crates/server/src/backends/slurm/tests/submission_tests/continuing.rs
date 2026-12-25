//! Continue a Run with new code or resources.
use super::*;

impl Delivering {
    pub(super) fn new() -> Self {
        let f = Fixture::new();
        let base = f.root.path().to_owned();
        let bytes = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {args}\n{CODE_CHILD}={root} {exe} --exact backends::slurm::tests::submission_tests::worker_reports::code_receive_child --nocapture > {log} 2>&1\ncat {answer}\nexit \"$(cat {exit})\"\n",
            args = quote(&base.join("code-args")),
            root = quote(&base),
            exe = quote(&std::env::current_exe().unwrap()),
            log = quote(&base.join("code-harness.log")),
            answer = quote(&base.join("code-answer")),
            exit = quote(&base.join("code-exit")),
        )
        .into_bytes();
        let current = helper::sha256_bytes(&bytes);
        let store = base.join("worker-store");
        fs::create_dir(&store).unwrap();
        fs::write(store.join(&current[7..]), &bytes).unwrap();
        fs::create_dir(base.join("gateway-bin")).unwrap();
        let root = format!("{}/ml-exp", f.profile.mount_root);
        Self {
            workers: Arc::new(Workers {
                store,
                current,
                sent: Default::default(),
                archives: Default::default(),
            }),
            bytes,
            root,
            helper: base.join("gateway-bin/ml-exp-worker-rs"),
            f,
        }
    }
    pub(super) fn service(&self) -> Service {
        self.service_with(vec![self.backend()])
    }
    pub(super) fn backend(&self) -> Backend {
        let mut ssh = config(self.f.root.path(), "ledger");
        ssh.helper_path = self.helper.to_str().unwrap().into();
        for name in ["ssh-config", "known-hosts"] {
            fs::set_permissions(
                self.f.root.path().join(name),
                fs::Permissions::from_mode(0o600),
            )
            .unwrap();
        }
        Backend {
            profile: self.f.profile.clone(),
            ssh,
            runtimes: BTreeMap::from([(self.f.runtime.runtime_id.clone(), self.f.runtime.clone())]),
            data_helper_config: None,
            script_preparation: false,
            delivery: Some(ml_exp_core::slurm::delivery::Settings {
                root: self.root.clone(),
            }),
            worker_binary: None,
            worker_sha256: None,
            platform: None,
            accelerator: None,
            device_model: None,
            default_runtime: None,
            shared_datasets: Vec::new(),
        }
    }
    pub(super) fn service_with(&self, backends: Vec<Backend>) -> Service {
        let builder: Arc<dyn crate::backends::slurm::service::RuntimeBuilder> =
            self.workers.clone();
        Service::open(
            self.f.settings.clone(),
            self.f.source.clone(),
            None,
            backends,
            true,
        )
        .unwrap()
        .with_runtime_builder(Some(builder))
        .with_run_creation(true)
        .unwrap()
    }
    pub(super) fn worker_path(&self) -> String {
        format!("{}/bin/workers/{}", self.root, &self.workers.current[7..])
    }
    pub(super) fn sent(&self) -> usize {
        self.workers.sent.load(Ordering::SeqCst)
    }
    /// The delivery commands the gateway ran, in order.
    pub(super) fn deliveries(&self) -> Vec<String> {
        fs::read_to_string(self.f.root.path().join("deliveries"))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }
    pub(super) fn sbatch_calls(&self) -> usize {
        fs::read_to_string(self.f.root.path().join("sbatch-calls"))
            .unwrap_or_default()
            .lines()
            .count()
    }
    pub(super) fn slot(&self, run: &str) -> Prepared {
        self.attempt_slot(run, "attempt-001")
    }
    pub(super) fn attempt_slot(&self, run: &str, attempt: &str) -> Prepared {
        serde_json::from_slice(
            &fs::read(
                self.f
                    .settings
                    .registry_root
                    .join("submissions/slots")
                    .join(format!(
                        "{}.json",
                        native::attempt_slot("demo", run, attempt).unwrap()
                    )),
            )
            .unwrap(),
        )
        .unwrap()
    }
    /// sbatch answers with this job, and sacct shows it running under the Attempt's name.
    pub(super) fn observed(&self, prepared: &Prepared, job: &str) {
        let sbatch = self.f.root.path().join("sbatch");
        fs::write(
            &sbatch,
            format!(
                "#!/bin/sh\ncat >/dev/null; printf 'call\\n' >> \"$COUNTER\"; printf '{job}\\n'\n"
            ),
        )
        .unwrap();
        fs::set_permissions(&sbatch, fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(
            self.f.root.path().join("evidence"),
            format!(
                "{job}|{}|{}|h100|RUNNING|0:01|0:0",
                scheduler_job_name(&prepared.binding.run_id, &prepared.binding.attempt_id).unwrap(),
                ml_exp_core::identity::submission_marker(
                    &prepared.request.intent().submission_token
                )
                .unwrap()
            ),
        )
        .unwrap();
    }
}

pub(super) fn at(transition_id: &'static str) -> Context<'static> {
    Context {
        now: NOW,
        expires: "2026-10-28T01:00:00Z",
        transition_id,
    }
}

pub(super) fn running_diagnostic() -> (Delivering, Arc<Service>, String) {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let mut parent = creation_request(&d.f);
    parent.run_id = "diagnostic".into();
    parent.command.push("eval.checkpoint=old".into());
    service.create_run("demo", parent, NOW).unwrap();
    let prepared = service
        .prepare(
            "demo",
            "diagnostic",
            approval(),
            at("00000000000000000000000000000021"),
        )
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let slot = d.slot("diagnostic");
    d.f.tools(&slot);
    d.observed(&slot, "24829");
    let result = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000022"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(result["status"], "VERIFIED");
    (d, service, id.to_owned())
}

pub(super) fn fail_diagnostic(d: &Delivering) {
    let evidence = d.f.root.path().join("evidence");
    let running = fs::read_to_string(&evidence).unwrap();
    fs::write(
        evidence,
        running.replace("|RUNNING|0:01|0:0", "|FAILED|0:01|1:0"),
    )
    .unwrap();
}

#[tokio::test]
async fn native_continue_checks_the_job_and_freezes_updated_code_and_overrides_once() {
    let (d, service, id) = running_diagnostic();
    let app = http_app_with_service(&d.f, service.clone());
    let path = "/api/runs/demo/diagnostic/continue-run";
    let tree = d.f.root.path().join("updated-code");
    fs::create_dir(&tree).unwrap();
    fs::write(tree.join("train.py"), "# corrected diagnostic\n").unwrap();
    let mut archive = ml_exp_client::sources::pack_directory(&tree).unwrap();
    let receipt =
        d.f.source
            .publish("demo", &mut archive.file, &archive.sha256, NOW)
            .unwrap();
    let updated = receipt["source_id"].as_str().unwrap();
    assert_ne!(updated, d.f.runtime.source_id.as_str());
    let body = json!({"parent_submission_id":id, "code_source_id":updated,
        "overrides":["eval.checkpoint=corrected"]})
    .to_string();
    let (active, _) = http_request(app.clone(), "POST", path, &body).await;
    assert_ne!(active, 200);
    fail_diagnostic(&d);
    let mut stale: Value = serde_json::from_str(&body).unwrap();
    stale["parent_submission_id"] = json!("another-submission");
    let (status, _) = http_request(app.clone(), "POST", path, &stale.to_string()).await;
    assert_ne!(status, 200);
    let (status, created) = http_request(app.clone(), "POST", path, &body).await;
    assert_eq!(status, 200, "{created}");
    assert_eq!(created["reused"], false);
    assert_eq!(created["scheduler_mutation_performed"], false);
    assert_eq!(created["max_gpu_hours"], 0.09);
    let child = created["run_id"].as_str().unwrap();
    assert_ne!(child, "diagnostic");
    let request: Value = serde_json::from_slice(
        &fs::read(
            d.f.root
                .path()
                .join("project/runs")
                .join(child)
                .join("request.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        request["resume_state_from"],
        json!({"run_id":"diagnostic","attempt_id":"attempt-001"})
    );
    assert_eq!(request["code_source_id"], updated);
    let manifest: Value = serde_json::from_slice(
        &fs::read(
            d.f.root
                .path()
                .join("project/runs")
                .join(child)
                .join("manifest.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["code_source_id"], updated);
    assert_eq!(
        manifest["execution"]["workdir"],
        format!("{}/code/{updated}/code", d.root)
    );
    assert_eq!(request["parameters"]["eval.checkpoint"], "corrected");
    assert_eq!(request["command"][3], "eval.checkpoint=corrected");
    let (status, again) = http_request(app, "POST", path, &body).await;
    assert_eq!(status, 200, "{again}");
    assert_eq!(again["run_id"], child);
    assert_eq!(again["reused"], true);
    assert!(
        service
            .submissions_for_attempt("demo", child, None)
            .unwrap()
            .is_empty()
    );
}

/// The client stops the job once the server names it as what stands in the way.
#[test]
fn native_continue_refuses_a_size_above_the_limits_without_looking_at_the_job() {
    let (_d, service, id) = running_diagnostic();
    let size = |gpus, walltime_seconds| crate::runs::continuation::ContinueRequest {
        parent_submission_id: Some(id.clone()),
        gpus,
        walltime_seconds,
        ..Default::default()
    };
    for changes in [size(Some(4000), None), size(None, Some(3_000_000))] {
        assert!(matches!(
            service.continue_run("demo", "diagnostic", changes, NOW),
            Err(ServiceError::Admission(_))
        ));
    }
}

#[test]
fn native_continue_refuses_an_unregistered_checkpoint_before_publication() {
    let (d, service, id) = running_diagnostic();
    fail_diagnostic(&d);
    let changes = crate::runs::continuation::ContinueRequest {
        parent_submission_id: Some(id),
        new_run_id: Some("missing-checkpoint".into()),
        checkpoint_id: Some(format!("checkpoint.{}", "a".repeat(64))),
        ..Default::default()
    };
    assert!(matches!(
        service.continue_run("demo", "diagnostic", changes, NOW),
        Err(ServiceError::CheckpointMissing)
    ));
    assert!(
        !d.f.root
            .path()
            .join("project/runs/missing-checkpoint")
            .exists()
    );
}

#[test]
fn native_continue_freezes_an_earlier_checkpoint_and_the_current_parent_separately() {
    let (d, service, first) = running_diagnostic();
    let slot = d.slot("diagnostic");
    let context = ml_exp_core::slurm::staging::checkpoint_context(
        slot.request.intent(),
        slot.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap();
    let ready = json!({"step":4,"files":[{"path":"checkpoints/step-4/state.bin",
        "bytes":7,"sha256":"d".repeat(64)}]});
    let document = crate::checkpoints::Store::open_existing(&d.f.settings.registry_root)
        .unwrap()
        .register(&context, &ready, NOW)
        .unwrap();
    let checkpoint = document["checkpoint_id"].as_str().unwrap();
    fail_diagnostic(&d);
    let restart = serde_json::from_value(json!({"restart_from":{"run_id":"diagnostic"}})).unwrap();
    let cancelled = AtomicBool::new(false);
    service.retry(&first, restart, NOW, &cancelled).unwrap();
    let next = service
        .prepare(
            "demo",
            "diagnostic",
            approval(),
            at("00000000000000000000000000000023"),
        )
        .unwrap();
    let second = next["submission_id"].as_str().unwrap();
    d.observed(&d.attempt_slot("diagnostic", "attempt-002"), "24830");
    let result = service
        .execute(
            second,
            &format!("EXECUTE {second}"),
            "",
            at("00000000000000000000000000000024"),
            &cancelled,
        )
        .unwrap();
    assert_eq!(result["status"], "VERIFIED");
    fail_diagnostic(&d);
    let mut changes = crate::runs::continuation::ContinueRequest {
        checkpoint_id: Some(checkpoint.into()),
        parent_submission_id: Some(first),
        ..Default::default()
    };
    assert!(matches!(
        service.continue_run("demo", "diagnostic", changes.clone(), NOW),
        Err(ServiceError::Conflict)
    ));
    changes.parent_submission_id = Some(second.into());
    let created = service
        .continue_run("demo", "diagnostic", changes.clone(), NOW)
        .unwrap();
    let child = created["run_id"].as_str().unwrap();
    let mut frozen: native::creation::Request = serde_json::from_slice(
        &fs::read(
            d.f.root
                .path()
                .join("project/runs")
                .join(child)
                .join("request.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        json!(frozen.resume_from),
        json!({"run_id":"diagnostic",
        "attempt_id":"attempt-001","checkpoint_id":checkpoint})
    );
    assert_eq!(
        json!(frozen.resume_state_from),
        json!({"run_id":"diagnostic","attempt_id":"attempt-002"})
    );
    frozen.run_id = "diagnostic".into();
    let digest =
        ml_exp_core::canonical::digest(&json!(["native-continuation.v1", "demo", frozen])).unwrap();
    assert_eq!(child, format!("diagnostic-c{}", &digest[..6]));
    let repeated = service
        .continue_run("demo", "diagnostic", changes.clone(), NOW)
        .unwrap();
    assert_eq!(repeated["run_id"], child);
    assert_eq!(repeated["reused"], true);

    // A continuation created under the earlier naming is found, not duplicated.
    let earlier = format!("continue-{digest}");
    let mut named = changes.clone();
    named.new_run_id = Some(earlier.clone());
    service
        .continue_run("demo", "diagnostic", named, NOW)
        .unwrap();
    let repeated = service
        .continue_run("demo", "diagnostic", changes, NOW)
        .unwrap();
    assert_eq!(repeated["run_id"], earlier);
    assert_eq!(repeated["reused"], true);
}

//! One delivery for each worker and source.
use super::*;

#[test]
fn delivered_worker_and_code_go_once_by_content_and_every_later_run_reuses_them() {
    let d = Delivering::new();
    let service = d.service();
    // What a client needs to name the Runtime before it uploads anything.
    assert_eq!(
        service.catalogue()[0]["capabilities"]["code_delivery"]["worker_sha256"],
        d.workers.current.as_str()
    );
    let code = d.f.runtime.source_id.clone();
    let run = |id: &str| {
        let mut request = creation_request(&d.f);
        request.run_id = id.into();
        request.code_source_id = Some(code.clone());
        request
    };
    let created = service.create_run("demo", run("first"), NOW).unwrap();
    assert_eq!(created["creation_state"], "CREATED");
    let manifest: Value = serde_json::from_slice(
        &fs::read(d.f.root.path().join("project/runs/first/manifest.json")).unwrap(),
    )
    .unwrap();
    let workdir = format!("{}/code/{code}/code", d.root);
    assert_eq!(manifest["execution"]["workdir"], workdir.as_str());
    assert_eq!(manifest["code_source_id"], code.as_str());
    assert_eq!(
        manifest["native_slurm_delivery"]["worker_sha256"],
        d.workers.current.as_str()
    );
    // Created and prepared, nothing has reached the gateway yet.
    let id = service
        .prepare(
            "demo",
            "first",
            approval(),
            at("00000000000000000000000000000011"),
        )
        .unwrap()["submission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let prepared = d.slot("first");
    let (_, script) = prepared.request.prepared_content().unwrap();
    let worker = d.worker_path();
    assert!(
        script.contains(&format!("{worker} managed-launch")),
        "{script}"
    );
    assert!(script.contains("ML_EXPD_WORKER=VERIFIED"));
    assert!(!script.contains("/opt/ml-expd/bin/ml-exp-worker-rs"));
    assert!(d.deliveries().is_empty());
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");
    // The synthetic gateway must append its delivery log before it can reply.
    // Block that write for one request, then retry the same prepared Action.
    let log = d.f.root.path().join("deliveries");
    fs::create_dir(&log).unwrap();
    assert!(matches!(
        service.execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000010"),
            &AtomicBool::new(false),
        ),
        Err(ServiceError::DeliveryUnavailable)
    ));
    let failed = service.get(&id, NOW).unwrap();
    assert_eq!(failed["status"], "PREPARED");
    assert_eq!(failed["delivery_failure"], "UNCONFIRMED");
    assert!(!failed.to_string().contains(log.to_str().unwrap()));
    // Nothing was claimed, so nothing is uncertain and the reason stays readable.
    let settled = service
        .reconcile(&id, NOW, &AtomicBool::new(false))
        .unwrap();
    assert_eq!(settled["status"], "PREPARED");
    assert_eq!(settled["delivery_failure"], "UNCONFIRMED");
    let run_view = || {
        let submission = service.for_run("demo", "first", NOW).unwrap();
        native::project_run(
            json!({"project":"demo","run_id":"first","current_attempt_id":"attempt-001",
                "evidence":{"scheduler":{"state":"NOT_SUBMITTED"}}}),
            &submission,
        )
        .unwrap()
    };
    let pending = run_view();
    assert_eq!(pending["native_submission"]["submission_id"], id);
    assert_eq!(pending["native_submission"]["status"], "PREPARED");
    assert_eq!(
        pending["native_submission"]["delivery_failure"],
        "UNCONFIRMED"
    );
    assert_eq!(pending["evidence"]["scheduler"]["state"], "NOT_SUBMITTED");
    assert_eq!(d.sbatch_calls(), 0);
    fs::remove_dir(&log).unwrap();

    let done = service
        .execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000012"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    let recovered = service.get(&id, NOW).unwrap();
    assert_eq!(recovered["status"], "VERIFIED");
    assert!(recovered.get("delivery_failure").is_none());
    let running = run_view();
    assert_eq!(running["native_submission"]["status"], "VERIFIED");
    assert!(
        running["native_submission"]
            .get("delivery_failure")
            .is_none()
    );
    assert_eq!(running["evidence"]["scheduler"]["state"], "RUNNING");
    // The worker went once, under its hash, and the gateway's helper is now that worker:
    // nothing is uploaded by hand.
    assert_eq!(fs::read(&worker).unwrap(), d.bytes);
    assert_eq!(
        fs::metadata(&worker).unwrap().permissions().mode() & 0o777,
        0o555
    );
    assert_eq!(fs::read(&d.helper).unwrap(), d.bytes);
    assert_eq!(d.sent(), 1);
    // The code is the frozen tree, sealed, beside its listing.
    let train = Path::new(&workdir).join("train.py");
    assert_eq!(
        fs::read(&train).unwrap(),
        b"raise RuntimeError('source must not execute during admission')\n"
    );
    assert_eq!(
        fs::metadata(&train).unwrap().permissions().mode() & 0o777,
        0o400
    );
    assert!(
        Path::new(&workdir)
            .parent()
            .unwrap()
            .join(".code-manifest.json")
            .exists()
    );
    // Checked, placed, proven with the helper; code checked, then received.
    assert_eq!(d.deliveries().len(), 5, "{:?}", d.deliveries());
    assert_eq!(d.sbatch_calls(), 1);

    // Another Run of the same code reuses both copies: two checks, and nothing is sent.
    service.create_run("demo", run("second"), NOW).unwrap();
    let id = service
        .prepare(
            "demo",
            "second",
            approval(),
            at("00000000000000000000000000000013"),
        )
        .unwrap()["submission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    d.observed(&d.slot("second"), "24828");
    let done = service
        .execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000014"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    let deliveries = d.deliveries();
    assert_eq!(deliveries.len(), 7, "{deliveries:?}");
    assert!(deliveries[6].ends_with("--check"), "{deliveries:?}");
    assert_eq!(d.sent(), 1);
    assert_eq!(d.sbatch_calls(), 2);

    // A delivered file changed afterwards, even keeping its size, stops the next
    // submission before the scheduler, and is never overwritten.
    fs::set_permissions(&train, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(
        &train,
        b"Raise RuntimeError('source must not execute during admission')\n",
    )
    .unwrap();
    fs::set_permissions(&train, fs::Permissions::from_mode(0o400)).unwrap();
    service.create_run("demo", run("third"), NOW).unwrap();
    let id = service
        .prepare(
            "demo",
            "third",
            approval(),
            at("00000000000000000000000000000015"),
        )
        .unwrap()["submission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(matches!(
        service.execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000016"),
            &AtomicBool::new(false),
        ),
        Err(ServiceError::DeliveryRefused)
    ));
    let refusal = fs::read_to_string(d.f.root.path().join("code-refusal")).unwrap();
    assert!(refusal.contains("code file train.py"), "{refusal}");
    assert_eq!(service.get(&id, NOW).unwrap()["status"], "PREPARED");
    assert_eq!(d.sbatch_calls(), 2);
    assert!(fs::read(&train).unwrap().starts_with(b"Raise"));
}

#[test]
fn a_run_frozen_before_delivery_keeps_its_image_worker_while_the_helper_is_kept_current() {
    let d = Delivering::new();
    let service = d.service();
    // `train` was written without a delivery, as every Run before this change was.
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let prepared = d.f.prepared();
    let (_, script) = prepared.request.prepared_content().unwrap();
    assert!(script.contains("/opt/ml-expd/bin/ml-exp-worker-rs managed-launch"));
    assert!(!script.contains("bin/workers"));
    assert!(!script.contains("ML_EXPD_WORKER=VERIFIED"));
    assert_eq!(
        prepared.request.intent().staging.worker.program,
        "/opt/ml-expd/bin/ml-exp-worker-rs"
    );
    d.f.tools(&prepared);
    let id = prepared.plan["action_id"].as_str().unwrap().to_owned();
    let done = service
        .execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    // Only the helper: checked, placed and proven. No code goes for this Run.
    let deliveries = d.deliveries();
    assert_eq!(deliveries.len(), 3, "{deliveries:?}");
    assert!(deliveries.iter().all(|line| !line.contains("code-receive")));
    assert_eq!(fs::read(&d.helper).unwrap(), d.bytes);
}

#[test]
fn without_a_delivery_root_or_a_worker_store_code_stays_in_the_image() {
    let f = Fixture::new();
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    assert!(
        service.catalogue()[0]["capabilities"]
            .get("code_delivery")
            .is_none()
    );
    let mut request = creation_request(&f);
    request.code_source_id = Some(f.runtime.source_id.clone());
    match service.create_run("demo", request, NOW) {
        Err(ServiceError::Admission(cause)) => {
            assert_eq!(cause.0, native::creation::CODE_DELIVERY_UNSUPPORTED)
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    // A root alone is not enough: the server must keep the workers it would send.
    let d = Delivering::new();
    let mut ssh = config(d.f.root.path(), "ledger");
    ssh.helper_path = d.helper.to_str().unwrap().into();
    for name in ["ssh-config", "known-hosts"] {
        fs::set_permissions(
            d.f.root.path().join(name),
            fs::Permissions::from_mode(0o600),
        )
        .unwrap();
    }
    let storeless = Service::open(
        d.f.settings.clone(),
        d.f.source.clone(),
        None,
        vec![Backend {
            profile: d.f.profile.clone(),
            ssh,
            runtimes: BTreeMap::new(),
            data_helper_config: None,
            script_preparation: false,
            delivery: Some(ml_exp_core::slurm::delivery::Settings {
                root: d.root.clone(),
            }),
            worker_binary: None,
            worker_sha256: None,
            platform: None,
            accelerator: None,
            device_model: None,
            default_runtime: None,
            shared_datasets: Vec::new(),
        }],
        true,
    )
    .unwrap();
    assert!(!storeless.delivers_code("slurm-test"));
    assert!(
        storeless.catalogue()[0]["capabilities"]
            .get("code_delivery")
            .is_none()
    );
}

#[test]
fn cancel_busy_preserves_delivering_worker_queue_entry() {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let mut request = creation_request(&d.f);
    request.run_id = "cancel-busy".into();
    request.code_source_id = Some(d.f.runtime.source_id.clone());
    service.create_run("demo", request, NOW).unwrap();
    let value = service
        .prepare("demo", "cancel-busy", approval(), context(1))
        .unwrap();
    let id = value["submission_id"].as_str().unwrap();
    let prepared = d.slot("cancel-busy");
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");

    let hold = d.f.root.path().join("cancel-busy-hold");
    fs::write(&hold, "").unwrap();
    let script = d.f.root.path().join("fake-ssh");
    let original = fs::read_to_string(&script).unwrap();
    fs::write(
        &script,
        original.replacen(
            "#!/bin/sh\n",
            &format!(
                "#!/bin/sh\nwhile test -f {}; do sleep 0.02; done\n",
                quote(&hold)
            ),
            1,
        ),
    )
    .unwrap();
    service.start_dispatchers().unwrap();
    let send = || {
        service
            .dispatch(
                id,
                &format!("EXECUTE {id}"),
                "",
                context(1),
                &AtomicBool::new(false),
            )
            .unwrap()
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        let view = send();
        if view["dispatch_phase"] == "DELIVERING_WORKER" {
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    let queue =
        d.f.settings
            .registry_root
            .join("submissions/slots")
            .join(format!(
                "dispatch-{}.json",
                prepared.request.intent().target.backend_id
            ));
    let queued = fs::read(&queue).unwrap();
    assert_eq!(
        serde_json::from_slice::<Vec<Value>>(&queued).unwrap()[0]["action"],
        id
    );
    let flag = AtomicBool::new(false);
    assert!(matches!(
        service.cancel(id, &format!("CANCEL {id}"), NOW, &flag),
        Err(ServiceError::Busy)
    ));
    assert_eq!(fs::read(&queue).unwrap(), queued);
    assert!(service.get(id, NOW).unwrap().get("cancellation").is_none());

    fs::remove_file(hold).unwrap();
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(d.sbatch_calls(), 1);
}

#[test]
fn dispatcher_records_gateway_503_and_retries_after_queue_recovery() {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let (now, transition_id) = crate::projects::transition_context().unwrap();
    let expires = crate::renewal::expiry(&now).unwrap();
    let clock = || Context {
        now: &now,
        expires: &expires,
        transition_id: &transition_id,
    };
    let mut request = creation_request(&d.f);
    request.run_id = "gateway-503".into();
    request.code_source_id = Some(d.f.runtime.source_id.clone());
    service.create_run("demo", request, &now).unwrap();
    let id = service
        .prepare("demo", "gateway-503", approval(), clock())
        .unwrap()["submission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let prepared = d.slot("gateway-503");
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");

    let mode = d.f.root.path().join("mode");
    fs::write(&mode, "normal").unwrap();
    service.start_dispatchers().unwrap();
    let started_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !d.f.root.path().join("started").exists() {
        assert!(std::time::Instant::now() < started_deadline);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    crate::backends::slurm::service::set_delivery_limit_for_test(Some(
        std::time::Duration::from_millis(100),
    ));
    fs::write(&mode, "gateway-timeout").unwrap();

    let send = || {
        service
            .dispatch(
                &id,
                &format!("EXECUTE {id}"),
                "",
                clock(),
                &AtomicBool::new(false),
            )
            .unwrap()
    };
    let queue =
        d.f.settings
            .registry_root
            .join("submissions/slots")
            .join(format!(
                "dispatch-{}.json",
                prepared.request.intent().target.backend_id
            ));
    let _ = send();
    let failure_deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(std::time::Instant::now() < failure_deadline);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let failed = service.get(&id, &now).unwrap();
    assert_eq!(failed["status"], "PREPARED");
    assert_eq!(failed["delivery_failure"], "GATEWAY_TIMED_OUT");
    let http = crate::error::Error::from(ServiceError::DeliveryGateway(
        ml_exp_core::slurm::delivery::DeliveryFailure::GatewayTimedOut,
    ));
    assert_eq!(
        (http.status, http.code),
        (503, "SLURM_DELIVERY_UNCONFIRMED")
    );
    assert_eq!(d.sbatch_calls(), 0);

    crate::backends::slurm::service::set_delivery_limit_for_test(None);
    fs::write(&mode, "normal").unwrap();
    let _ = send();
    let retry_deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(std::time::Instant::now() < retry_deadline);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(service.get(&id, &now).unwrap()["status"], "VERIFIED");
    assert!(
        service
            .get(&id, &now)
            .unwrap()
            .get("delivery_failure")
            .is_none()
    );
    assert_eq!(d.sbatch_calls(), 1);
}

/// Real persisted attempt and worker. Only SSH and the scheduler are local doubles.
pub(crate) struct ModelAttempt {
    pub(super) fixture: Fixture,
    pub(crate) prepared: Prepared,
}

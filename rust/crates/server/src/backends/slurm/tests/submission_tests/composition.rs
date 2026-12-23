//! Shared services, deletion and checkpoints.
use super::*;

#[test]
fn submission_composition_requires_the_same_complete_read_scope() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true).with_run_creation(true).unwrap());
    let mut changed = f.settings.clone();
    changed.projects[0].discover_runs = Some(false);
    let api = crate::read_api::Api::open(changed)
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap();
    assert!(api.with_submissions(service).is_err());
}

#[test]
fn competing_run_creators_and_deletion_fence_cannot_replace_an_identity() {
    let f = Fixture::new();
    let a = f.service("ledger", true).with_run_creation(true).unwrap();
    let b = f.service("ledger", true).with_run_creation(true).unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let jobs = [a, b]
        .into_iter()
        .enumerate()
        .map(|(i, service)| {
            let barrier = barrier.clone();
            let mut request = creation_request(&f);
            request.seed = 42 + i as i64;
            std::thread::spawn(move || {
                barrier.wait();
                service.create_run("demo", request, NOW)
            })
        })
        .collect::<Vec<_>>();
    let results = jobs
        .into_iter()
        .map(|job| job.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert!(
        results
            .iter()
            .any(|r| matches!(r, Err(ServiceError::Busy | ServiceError::Conflict)))
    );
    let directory = f.root.path().join("project/runs/created");
    let original = fs::read(directory.join("manifest.json")).unwrap();
    let fence = crate::deletion::RunFence::new(&f.settings.registry_root);
    let guard = fence.exclusive_existing(false).unwrap();
    guard
        .mark("demo", "created", &serde_json::Map::new(), NOW)
        .unwrap();
    drop(guard);
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    assert!(matches!(
        service.create_run("demo", creation_request(&f), NOW),
        Err(ServiceError::Authority)
    ));
    assert_eq!(fs::read(directory.join("manifest.json")).unwrap(), original);
    assert!(
        fs::read_dir(f.settings.registry_root.join("submissions/slots"))
            .unwrap()
            .next()
            .is_none()
    );
}

#[test]
fn trusted_image_worker_changes_only_launch_entry_and_keeps_scientific_command_frozen() {
    let mut f = Fixture::new();
    f.runtime.worker = ml_exp_core::slurm::managed::Runtime {
        program: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
        base_environment: BTreeMap::from([("PATH".into(), "/opt/venv/bin:/usr/bin:/bin".into())]),
        runtime_environment: vec!["CUDA_VISIBLE_DEVICES".into()],
    };
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let prepared = f.prepared();
    let (manifest, script) = prepared.request.prepared_content().unwrap();
    let original: Value = serde_json::from_str(manifest).unwrap();
    assert_eq!(
        original["command"],
        json!(["python", "-u", "/workspace/train.py"])
    );
    let package = ml_exp_core::slurm::staging::plan(prepared.request.intent(), manifest.as_bytes())
        .unwrap()
        .unwrap()
        .managed
        .unwrap();
    assert_eq!(
        package.manifest.argv,
        vec!["python", "-u", "/workspace/train.py"]
    );
    assert!(script.contains("/opt/ml-expd/bin/ml-exp-worker-rs managed-launch --config"));
    assert!(script.contains("--initialize-and-run"));
    assert!(script.contains(&helper::sha256_bytes(&package.config_bytes().unwrap())[7..]));
    assert!(package.config.endpoint.is_empty());
    assert_eq!(
        package.config.local_binding.unwrap().identity.attempt_id,
        "attempt-001"
    );
    assert!(!f.root.path().join("sbatch-calls").exists());
}

#[test]
fn backend_checkpoint_registration_and_explicit_new_run_restore_are_scoped_and_immutable() {
    let mut f = Fixture::new();
    let workdir = f.root.path().join("code");
    f.runtime.source_dir = workdir.to_str().unwrap().into();
    let ready = json!({"step":4,"files":[{"path":"checkpoints/step-4/state.bin","bytes":7,"sha256":"9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c"}]});
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["execution"]["workdir"] = json!(workdir);
        value["command"] = json!([
            "/bin/sh",
            "-c",
            format!(
                "mkdir -p \"$STATE_DIR/checkpoints/step-4\"; printf weights > \"$STATE_DIR/checkpoints/step-4/state.bin\"; printf %s {} > \"$STATE_DIR/checkpoint.ready.json\"",
                ml_exp_core::slurm::shell_quote(&ready.to_string()).unwrap()
            )
        ]);
        write(&path, &value);
    }
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let frozen = f.prepared();
    f.tools(&frozen);
    assert!(
        service
            .refresh_checkpoint(id, NOW, &AtomicBool::new(false))
            .is_err()
    );
    service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .unwrap()["checkpoints"],
        json!([])
    );
    let plan = ml_exp_core::slurm::staging::plan(
        frozen.request.intent(),
        frozen.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap()
    .unwrap();
    let config = plan.managed.unwrap().config;
    ml_exp_worker::managed::initialize(&config).unwrap();
    ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();
    let registered = service
        .refresh_checkpoint(id, NOW, &AtomicBool::new(false))
        .unwrap();
    let document = registered["checkpoint"].clone();
    let checkpoint_id = document["checkpoint_id"].as_str().unwrap();
    assert_eq!(document["step"], 4);
    assert_eq!(registered["scheduler_mutation_performed"], false);
    assert_eq!(
        service
            .refresh_checkpoint(id, NOW, &AtomicBool::new(false))
            .unwrap(),
        registered
    );
    assert_eq!(
        service
            .checkpoints("demo", "train", "attempt-001", Some(checkpoint_id))
            .unwrap(),
        document
    );
    assert!(
        service
            .checkpoints("demo", "train", "attempt-002", Some(checkpoint_id))
            .is_err()
    );
    let original = fs::read(
        f.root
            .path()
            .join("project/runs/train/attempts/attempt-001/attempt.json"),
    )
    .unwrap();
    let mut request = creation_request(&f);
    request.command=vec!["/bin/sh".into(),"-c".into(),"test \"$(cat \"$RESUME_DIR/state.bin\")\" = weights; test \"$RESUME_STEP\" = 4; printf restored".into()];
    request.resume_from = Some(ml_exp_core::checkpoints::Reference {
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        checkpoint_id: checkpoint_id.into(),
    });
    let created = service.create_run("demo", request.clone(), NOW).unwrap();
    assert!(!created["reused"].as_bool().unwrap());
    assert_eq!(
        service.create_run("demo", request.clone(), NOW).unwrap()["reused"],
        true
    );
    // Named by the Run alone, the checkpoint resolves to the same frozen reference,
    // so the same Run is found with the same request identity.
    let mut run_only = request.clone();
    run_only.resume_from.as_mut().unwrap().attempt_id = String::new();
    let again = service.create_run("demo", run_only, NOW).unwrap();
    assert_eq!(again["reused"], true);
    assert_eq!(again["request_sha256"], created["request_sha256"]);
    assert_eq!(again["run_sha256"], created["run_sha256"]);
    assert_eq!(again["resume_from"], json!(request.resume_from));
    // A named Attempt that did not register the checkpoint is refused.
    let mut wrong = request.clone();
    wrong.run_id = "created-wrong".into();
    wrong.resume_from.as_mut().unwrap().attempt_id = "attempt-002".into();
    assert!(service.create_run("demo", wrong, NOW).is_err());
    assert_eq!(
        service
            .run_checkpoints("demo", "train", Some(checkpoint_id))
            .unwrap(),
        document
    );
    assert_eq!(
        service.run_checkpoints("demo", "train", None).unwrap(),
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .unwrap()
    );
    let value: Value = serde_json::from_slice(
        &fs::read(f.root.path().join("project/runs/created/manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(value["native_checkpoint"], document);
    let spec = native::job(
        &value,
        &native::Binding {
            project: "demo".into(),
            run_id: "created".into(),
            attempt_id: "attempt-001".into(),
            project_sha256: "".into(),
            run_sha256: "".into(),
            attempt_sha256: "".into(),
            source_receipt_sha256: "".into(),
            backend_config_sha256: "".into(),
        },
    )
    .unwrap();
    let mut package = ml_exp_core::slurm::managed::plan_restoring(
        &helper::Scope {
            project: "demo".into(),
            run_id: "created".into(),
            attempt_id: "attempt-001".into(),
        },
        &spec,
        &f.runtime.worker,
        Some(&document),
    )
    .unwrap();
    let encoded = ml_exp_core::canonical::bytes(&document).unwrap();
    let reordered: Value = serde_json::from_slice(&encoded).unwrap();
    let other = ml_exp_core::slurm::managed::plan_restoring(
        &helper::Scope {
            project: "demo".into(),
            run_id: "created".into(),
            attempt_id: "attempt-001".into(),
        },
        &spec,
        &f.runtime.worker,
        Some(&reordered),
    )
    .unwrap();
    assert_eq!(
        package.config_bytes().unwrap(),
        other.config_bytes().unwrap()
    );
    // Local effect shell exercises the actual restore check without a second scheduler job.
    package.config.workdir = workdir.clone();
    package.manifest.workdir = workdir.to_str().unwrap().into();
    let restore = f.root.path().join("restore-local");
    fs::create_dir(&restore).unwrap();
    package.config.attempt_root = restore.join("worker");
    package.config.output_directory = Some(restore.join("outputs"));
    package.manifest.environment.insert(
        "OUTPUT_DIR".into(),
        restore.join("outputs").to_str().unwrap().into(),
    );
    package.config.manifest_path = restore.join("manifest.json");
    let bytes = package.manifest.encode().unwrap();
    fs::write(&package.config.manifest_path, &bytes).unwrap();
    fs::set_permissions(
        &package.config.manifest_path,
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    package.config.local_binding = Some(ml_exp_core::launch::Binding {
        identity: package.manifest.identity.clone(),
        sha256: helper::sha256_bytes(&bytes)[7..].into(),
    });
    ml_exp_worker::managed::initialize(&package.config).unwrap();
    let finished = ml_exp_worker::managed::run(&package.config, &AtomicBool::new(false)).unwrap();
    assert_eq!(
        finished.receipt.unwrap().training,
        ml_exp_worker::managed::Training::Completed
    );
    let checkpoint_file = std::path::Path::new(document["state_root"].as_str().unwrap())
        .join("checkpoints/step-4/state.bin");
    fs::set_permissions(&checkpoint_file, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&checkpoint_file, b"changed").unwrap();
    package.config.attempt_root = restore.join("rejected-worker");
    package.config.output_directory = Some(restore.join("rejected-outputs"));
    package.manifest.environment.insert(
        "OUTPUT_DIR".into(),
        restore.join("rejected-outputs").to_str().unwrap().into(),
    );
    let bytes = package.manifest.encode().unwrap();
    fs::write(&package.config.manifest_path, &bytes).unwrap();
    package.config.local_binding.as_mut().unwrap().sha256 =
        helper::sha256_bytes(&bytes)[7..].into();
    ml_exp_worker::managed::initialize(&package.config).unwrap();
    assert!(matches!(
        ml_exp_worker::managed::run(&package.config, &AtomicBool::new(false)),
        Err(ml_exp_worker::managed::Error::Binding)
    ));
    assert!(!restore.join("rejected-outputs").exists());
    assert!(matches!(
        service.refresh_checkpoint(id, NOW, &AtomicBool::new(false)),
        Err(ServiceError::CheckpointUnavailable)
    ));
    assert_eq!(
        service
            .checkpoints("demo", "train", "attempt-001", Some(checkpoint_id))
            .unwrap(),
        document
    );
    let listing = || {
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .unwrap()
    };
    let registered_only = listing();
    assert_eq!(registered_only["archives"], json!({}));
    assert_eq!(registered_only["checkpoints"][0], document);

    use ml_exp_core::checkpoints::{self, archive};
    let (source, _) = checkpoints::validate_document(&document, None, Some(checkpoint_id)).unwrap();
    let receipt = archive::Receipt::new(&document, NOW, vec![archive::crc64(b"weights")]).unwrap();
    crate::checkpoints::Store::open_existing(&f.settings.registry_root)
        .unwrap()
        .record_archive(&source, &receipt)
        .unwrap();
    let archived = listing();
    assert_eq!(archived["checkpoints"], registered_only["checkpoints"]);
    assert_eq!(archived["archives"][checkpoint_id], json!(receipt));
    assert!(serde_json::from_value::<archive::Receipt>(json!(true)).is_err());
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    assert_eq!(
        fs::read(
            f.root
                .path()
                .join("project/runs/train/attempts/attempt-001/attempt.json")
        )
        .unwrap(),
        original
    );
}

pub(super) fn managed_fixture(command: &str) -> Fixture {
    let mut f = Fixture::new();
    let workdir = f.root.path().join("code");
    f.runtime.source_dir = workdir.to_str().unwrap().into();
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["execution"]["workdir"] = json!(workdir);
        value["command"] = json!(["/bin/sh", "-c", command]);
        write(&path, &value);
    }
    f
}

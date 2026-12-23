//! Staged launches, environments and restores.
use super::*;

#[test]
fn long_preparation_releases_metadata_lock_and_honors_cancellation_without_dispatch() {
    let (root, helper, request) = staged_fixture();
    drop(helper);
    let mut doc: Value = serde_json::from_str(request.prepared_content().unwrap().0).unwrap();
    doc["source_id"] = json!(format!("source.{}", "2".repeat(64)));
    doc["image_id"] = json!(format!("sha256:{}", "3".repeat(64)));
    doc["backend"]["oci_image"] =
        json!(format!("registry.example/image@sha256:{}", "3".repeat(64)));
    doc["data_preparation"] = json!({"script":"fetch.py","timeout_seconds":5});
    let manifest = doc.to_string();
    let mut intent = request.intent().clone();
    intent.manifest_sha256 = helper::sha256_bytes(manifest.as_bytes());
    let request = Request::prepare(
        intent,
        manifest,
        request.prepared_content().unwrap().1.into(),
    )
    .unwrap();
    let program = root.path().join("apptainer");
    fs::write(
        &program,
        "#!/bin/sh\nprintf started > \"$PROBE_STARTED\"\nwhile :; do sleep .02; done\n",
    )
    .unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
    let marker = root.path().join("download-started");
    let mut config = config(root.path());
    config.shared_run_root = Some(root.path().join("shared-runs"));
    config.data_preparer = Some(program);
    config
        .environment
        .insert("PROBE_STARTED".into(), marker.display().to_string());
    let helper = Helper::open(config).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let job = std::thread::spawn(move || helper.handle(&request, &flag));
    let deadline = Instant::now() + Duration::from_secs(3);
    while !marker.exists() && !job.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let started = marker.exists();
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(root.path().join("helper/.slurm-helper.lock"))
        .unwrap();
    let available = fs2::FileExt::try_lock_exclusive(&lock).is_ok();
    if available {
        fs2::FileExt::unlock(&lock).unwrap();
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(job.join().unwrap().is_err());
    assert!(started, "download was not started");
    assert!(available, "a download held the global helper metadata lock");
    let diagnostic: Value = serde_json::from_slice(
        &fs::read(claim(root.path()).join("data-preparation.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(diagnostic["cancelled"], true);
    assert_eq!(diagnostic["scheduler_submitted"], false);
    assert!(!claim(root.path()).join("state.json").exists());
    assert!(!claim(root.path()).join("submit.started.json").exists());
    assert_eq!(calls(root.path()), 0);
}

#[test]
fn managed_launch_is_staged_with_exact_local_binding_and_keeps_control_outputs_fresh() {
    let (root, helper, request) = staged_fixture();
    assert_eq!(handle(&helper, &request).outcome, ReplyOutcome::Prepared);
    let plan = ml_exp_core::slurm::staging::plan(
        request.intent(),
        request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap()
    .unwrap();
    let package = plan.managed.unwrap();
    let config: ml_exp_core::managed::Config = serde_json::from_slice(
        &fs::read(attempt(root.path()).join("managed-config.json")).unwrap(),
    )
    .unwrap();
    assert!(config.endpoint.is_empty());
    let binding = config.local_binding.as_ref().unwrap();
    assert_eq!(binding.identity.project, "demo");
    assert_eq!(binding.identity.run_id, "train");
    assert_eq!(binding.identity.attempt_id, "attempt-001");
    assert_eq!(
        binding.sha256,
        helper::sha256_bytes(&package.manifest_bytes().unwrap())[7..]
    );
    assert_eq!(package.manifest.argv, vec!["python", "train.py"]);
    assert_eq!(config.runtime_environment, vec!["CUDA_VISIBLE_DEVICES"]);
    assert!(!attempt(root.path()).join("worker").exists());
    assert!(!attempt(root.path()).join("outputs").exists());
    assert_eq!(
        handle(&helper, &Request::submit(request.intent().clone()).unwrap()).outcome,
        ReplyOutcome::Submitted {
            job_id: "12345".into()
        }
    );
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn changed_launch_package_or_preexisting_worker_never_dispatches() {
    for change in ["config", "launch", "control", "outputs", "state"] {
        let (root, helper, request) = staged_fixture();
        assert_eq!(handle(&helper, &request).outcome, ReplyOutcome::Prepared);
        let path = attempt(root.path());
        match change {
            "config" => fs::write(path.join("managed-config.json"), b"{}").unwrap(),
            "launch" => fs::write(path.join("launch-manifest.json"), b"{}").unwrap(),
            "control" => fs::create_dir(path.join("worker")).unwrap(),
            "outputs" => fs::create_dir(path.join("outputs")).unwrap(),
            "state" => fs::write(path.join("state/stale"), b"").unwrap(),
            _ => unreachable!(),
        }
        let submit = Request::submit(request.intent().clone()).unwrap();
        assert_eq!(
            handle(&helper, &submit).outcome,
            ReplyOutcome::Unknown {
                reason: UnknownReason::StorageUnavailable
            },
            "{change}"
        );
        assert_eq!(calls(root.path()), 0, "{change}");
        assert!(
            !claim(root.path()).join("submit.started.json").exists(),
            "{change}"
        );
    }
}

#[test]
fn managed_environment_admission_and_large_sealed_configuration_are_checked_before_dispatch() {
    let (root, helper, mut request) = staged_fixture();
    let mut intent = request.intent().clone();
    intent.staging.worker.base_environment.clear();
    assert!(
        ml_exp_core::slurm::staging::plan(
            &intent,
            request.prepared_content().unwrap().0.as_bytes()
        )
        .is_err()
    );
    let mut intent = request.intent().clone();
    intent
        .staging
        .worker
        .base_environment
        .insert("SYNTHETIC_LARGE_VALUE".into(), "x".repeat(40 * 1024));
    let (manifest, script) = request.prepared_content().unwrap();
    request = Request::prepare(intent, manifest.into(), script.into()).unwrap();
    assert_eq!(handle(&helper, &request).outcome, ReplyOutcome::Prepared);
    assert_eq!(
        handle(&helper, &Request::submit(request.intent().clone()).unwrap()).outcome,
        ReplyOutcome::Submitted {
            job_id: "12345".into()
        }
    );
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn archived_restore_is_private_and_staged_before_spend() {
    use ml_exp_core::{
        checkpoints::{self, archive},
        slurm::staging,
    };
    for leaf in [
        "work/train/checkpoints/step_9537.pt",
        "checkpoints/s1/model.pt",
    ] {
        let (root, helper, request) = staged_fixture();
        let mut intent = request.intent().clone();
        let (raw, script) = request.prepared_content().unwrap();
        let mut doc: Value = serde_json::from_str(raw).unwrap();
        let source = checkpoints::Context {
            project: "demo".into(),
            run_id: "cloud".into(),
            attempt_id: "attempt-002".into(),
            state_root: "/foreign/does-not-exist/state".into(),
            storage_scope: helper::sha256_bytes(b"foreign"),
            source_id: format!("source.{}", "c".repeat(64)),
            image_id: helper::sha256_bytes(b"image"),
        };
        let now = "2026-12-18T00:00:00Z";
        let ready = json!({"step":9537,"files":[{"path":leaf,"bytes":0,"sha256":&helper::sha256_bytes(b"")[7..]}]});
        let document =
            checkpoints::register(&checkpoints::document(&source, &ready).unwrap(), now).unwrap();
        let receipt = archive::Receipt::new(&document, now, vec![]).unwrap();
        doc["resume_from"] = json!({"run_id":"cloud","attempt_id":"attempt-002","checkpoint_id":receipt.checkpoint_id});
        doc["native_checkpoint"] = document.clone();
        let without = serde_json::to_vec(&doc).unwrap();
        intent.manifest_sha256 = helper::sha256_bytes(&without);
        assert!(staging::admit(&intent, &without).is_err());
        doc[staging::ARCHIVE] = json!(receipt);
        let manifest = serde_json::to_string(&doc).unwrap();
        intent.manifest_sha256 = helper::sha256_bytes(manifest.as_bytes());
        let plan = staging::admit(&intent, manifest.as_bytes()).unwrap();
        let transfer = staging::Transfer {
            runs_root: intent.staging.runs_root.clone(),
            scope: intent.scope.clone(),
            document,
            receipt,
            urls: vec![],
        };
        let input = serde_json::to_vec(&transfer).unwrap();
        crate::cloud_checkpoints::receive_slurm(input.as_slice()).unwrap();
        crate::cloud_checkpoints::receive_slurm(input.as_slice()).unwrap();
        let path = attempt(root.path());
        assert!(!path.exists());
        let req = Request::prepare(intent.clone(), manifest, script.into()).unwrap();
        assert_eq!(handle(&helper, &req).outcome, ReplyOutcome::Prepared);
        let own = archive::restore_root(&path, &transfer.receipt.checkpoint_id).unwrap();
        assert!(own.join(leaf).is_file());
        let expected = if leaf.starts_with("work") {
            own
        } else {
            own.join("checkpoints/s1")
        };
        assert_eq!(
            plan.managed.manifest.environment["RESUME_DIR"],
            expected.to_str().unwrap()
        );
        assert_eq!(plan.managed.manifest.environment["RESUME_STEP"], "9537");
        assert_eq!(calls(root.path()), 0);
        assert_eq!(
            handle(&helper, &Request::submit(intent).unwrap()).outcome,
            ReplyOutcome::Submitted {
                job_id: "12345".into()
            }
        );
        assert_eq!(calls(root.path()), 1);
    }
}

#[test]
fn model_restore_target_replay() {
    use ml_exp_core::{
        checkpoints::{self, archive},
        slurm::staging,
    };
    let graph = crate::model::graph("Restore");
    let restoring = graph.iter().find(|c| c.allows("RestoreOK")).unwrap();
    for action in restoring.next.keys() {
        let outcome = restoring.step(&graph, action);
        let (root, helper, request) = staged_fixture();
        let mut intent = request.intent().clone();
        let (raw, script) = request.prepared_content().unwrap();
        let mut doc: Value = serde_json::from_str(raw).unwrap();
        let source = checkpoints::Context {
            project: "demo".into(),
            run_id: "cloud".into(),
            attempt_id: "attempt-002".into(),
            state_root: "/foreign/does-not-exist/state".into(),
            storage_scope: helper::sha256_bytes(b"foreign"),
            source_id: format!("source.{}", "c".repeat(64)),
            image_id: helper::sha256_bytes(b"image"),
        };
        let files = ["a.pt", "b.pt"].map(|path| {
            json!({
                "path":path, "bytes":4, "sha256":&helper::sha256_bytes(b"good")[7..]
            })
        });
        let ready = json!({"step":10,"files":files});
        let now = "2026-12-20T00:00:00Z";
        let document =
            checkpoints::register(&checkpoints::document(&source, &ready).unwrap(), now).unwrap();
        let receipt =
            archive::Receipt::new(&document, now, vec![archive::crc64(b"good"); 2]).unwrap();
        doc["resume_from"] = json!({"run_id":"cloud","attempt_id":"attempt-002","checkpoint_id":receipt.checkpoint_id});
        doc["native_checkpoint"] = document.clone();
        doc[staging::ARCHIVE] = json!(receipt);
        let manifest = serde_json::to_string(&doc).unwrap();
        intent.manifest_sha256 = helper::sha256_bytes(manifest.as_bytes());

        // Resume after both files landed but before the wrapper was sealed.
        // Inert tickets make a fresh download fail closed without network I/O.
        let path = attempt(root.path());
        let incoming =
            staging::incoming_name(&intent.scope.attempt_id, &receipt.checkpoint_id).unwrap();
        let target = path
            .parent()
            .unwrap()
            .join(incoming)
            .join(receipt.checkpoint_id.strip_prefix("checkpoint.").unwrap());
        fs::create_dir_all(&target).unwrap();
        for leaf in ["a.pt", "b.pt"] {
            let data = if action == "Corrupt" && leaf == "b.pt" {
                b"oops"
            } else {
                b"good"
            };
            fs::write(target.join(leaf), data).unwrap();
            fs::set_permissions(target.join(leaf), fs::Permissions::from_mode(0o444)).unwrap();
        }
        let input = serde_json::to_vec(&staging::Transfer {
            runs_root: intent.staging.runs_root.clone(),
            scope: intent.scope.clone(),
            document,
            receipt,
            urls: vec![String::new(); 2],
        })
        .unwrap();
        let receive = || crate::cloud_checkpoints::receive_slurm(input.as_slice());
        let first = receive();
        let replay = receive();
        for result in [&first, &replay] {
            assert_eq!(
                outcome.state["targetOK"],
                result.is_ok(),
                "{action} {outcome:?}"
            );
            assert!(!path.exists());
            assert_eq!(calls(root.path()), 0);
        }
        assert_eq!(replay.is_ok(), outcome.allows("Launch"));
        if replay.is_ok() {
            let req = Request::prepare(intent.clone(), manifest, script.into()).unwrap();
            assert_eq!(handle(&helper, &req).outcome, ReplyOutcome::Prepared);
            assert_eq!(calls(root.path()), 0);
            let submission = handle(&helper, &Request::submit(intent).unwrap());
            assert_eq!(
                outcome.step(&graph, "Launch").state["started"],
                matches!(submission.outcome, ReplyOutcome::Submitted { .. })
            );
            assert_eq!(calls(root.path()), 1);
        }
    }
}

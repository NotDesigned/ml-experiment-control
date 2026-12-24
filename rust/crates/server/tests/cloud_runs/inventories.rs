//! Dataset inventories in the worker package.
use super::*;

/// What the server later serves to the worker.
pub(super) struct Inventory {
    pub(super) listed_asset: String,
    pub(super) package: ml_exp_core::cloud::launch::Package,
    pub(super) bytes: Vec<u8>,
    pub(super) saved: Value,
    pub(super) slot: PathBuf,
}

pub(super) fn a_full_inventory_reaches_the_package(
    fixture: &Fixture,
    service: &Service,
    request: &Request,
) -> Inventory {
    let Fixture {
        registry,
        runs,
        settings,
        runtime,
        profile,
        config,
        ..
    } = fixture;
    // CPU Runs use the same durable preparation path, with the storage plan frozen.
    let mut cpu = request.clone();
    cpu.run_id = "cpu-only".into();
    cpu.resources.gpus = 0;
    cpu.env
        .insert("EXPERIMENT_LABEL".into(), "frozen literal $(text)".into());
    service
        .create_run("demo", cpu.clone(), "2026-10-29T00:00:00Z")
        .unwrap();
    let cpu_manifest = runs.join("cpu-only/manifest.json");
    let frozen: Value = serde_json::from_slice(&fs::read(&cpu_manifest).unwrap()).unwrap();
    assert_eq!(frozen["env"]["EXPERIMENT_LABEL"], "frozen literal $(text)");
    assert_eq!(
        frozen["evaluation"]["protocol"]["env"],
        serde_json::json!(cpu.env)
    );
    assert_eq!(frozen["native_cloud"]["storage"]["mount"], "/mnt/workspace");
    assert_eq!(
        service
            .create_run("demo", cpu.clone(), "2026-10-29T00:01:00Z")
            .unwrap()["reused"],
        true
    );
    let cpu_plan = service
        .prepare(
            "demo",
            "cpu-only",
            Approval {
                max_gpu_hours: 1.,
                reason: "CPU test".into(),
            },
            "2026-10-29T00:01:00Z",
            "2026-10-29T01:01:00Z",
            &"9".repeat(32),
        )
        .unwrap();
    assert_eq!(cpu_plan["status"], "PREPARED");
    let action = cpu_plan["submission_id"].as_str().unwrap();
    let error = service.artifacts(action).unwrap_err();
    assert_eq!(error.code, "ARTIFACT_NOT_PUBLISHED");
    assert_eq!(error.http_status, Some(409));
    assert_eq!(
        service
            .artifacts("action-0000000000000000")
            .unwrap_err()
            .http_status,
        Some(404)
    );
    assert_eq!(
        service.dataset_list("demo", "pai-h200").unwrap()["datasets"],
        json!([])
    );
    let dataset = ml_exp_core::datasets::State::new(
        "demo".into(),
        serde_json::from_value(frozen["native_cloud"]["target"].clone()).unwrap(),
        ml_exp_core::datasets::Definition {
            sha256: "a".repeat(64),
            archive_bytes: 4096,
            files: vec![ml_exp_core::artifacts::FileReceipt {
                path: "train.bin".into(),
                bytes: 5,
                sha256: "b".repeat(64),
            }],
        },
    )
    .unwrap();
    let name = format!(
        "dataset-{}.json",
        ml_exp_core::canonical::digest(&json!(["demo", "pai-h200", dataset.asset_id])).unwrap()
    );
    let dataset_file = settings
        .registry_root
        .join("cloud-submissions/slots")
        .join(name);
    private(
        &dataset_file,
        &json!({"state":dataset,"archive_verified":false,"image_recipe":null,"image_started":false,"image":null,"copy_request_id":null,"copy_status":null,"diagnostic":null}),
    );
    let dataset_bytes = fs::read(&dataset_file).unwrap();
    let catalog = service.dataset_list("demo", "pai-h200").unwrap();
    assert_eq!(catalog["datasets"][0]["status"], "UPLOADING");
    assert_eq!(catalog["datasets"][0]["received_parts"], 0);
    assert_eq!(fs::read(&dataset_file).unwrap(), dataset_bytes);
    // A real store compiles the full worker package, including all 304 hashes.
    // These are synthetic receipt fixtures, not claims about a provider tree.
    let definition = ml_exp_core::datasets::Definition {
        sha256: "e".repeat(64),
        archive_bytes: 1024 * 1024,
        files: (0..304)
            .map(|i| ml_exp_core::artifacts::FileReceipt {
                path: format!("dataset/full-inventory/part-{i:04}.bin"),
                bytes: 128,
                sha256: "f".repeat(64),
            })
            .collect(),
    };
    let mut ready = ml_exp_core::datasets::State::new(
        "demo".into(),
        dataset.target.clone(),
        definition.clone(),
    )
    .unwrap();
    ready.parts.insert(
        0,
        ml_exp_core::multipart::PartRecord {
            bytes: definition.archive_bytes,
            sha256: "d".repeat(64),
        },
    );
    let receipt = ml_exp_core::datasets::Receipt {
        contract: ml_exp_core::datasets::CONTRACT.into(),
        project: "demo".into(),
        target: ready.target.clone(),
        asset_id: ready.asset_id.clone(),
        definition: definition.clone(),
        root: format!(
            "/mnt/workspace/ml-expd/datasets/demo/{}/tree",
            ready.asset_id
        ),
    };
    ready = ready.publish(receipt).unwrap();
    let ready_file = registry.join("cloud-submissions/slots").join(format!(
        "dataset-{}.json",
        ml_exp_core::canonical::digest(&json!(["demo", "pai-h200", ready.asset_id])).unwrap()
    ));
    private(
        &ready_file,
        &json!({"state":ready,"archive_verified":true,"image_recipe":null,"image_started":false,"image":null,"copy_request_id":null,"copy_status":null,"diagnostic":null}),
    );
    let mut large = request.clone();
    large.run_id = "full-inventory".into();
    large.data = vec![ml_exp_core::datasets::Input {
        asset_id: ready.asset_id.clone(),
        name: "data".into(),
    }];
    service
        .create_run("demo", large, "2026-10-29T00:00:00Z")
        .unwrap();
    let large_plan = service
        .prepare(
            "demo",
            "full-inventory",
            Approval {
                max_gpu_hours: 1.,
                reason: String::new(),
            },
            "2026-10-29T00:01:00Z",
            "2026-10-29T01:01:00Z",
            &"8".repeat(32),
        )
        .unwrap();
    let large_slot = registry.join("cloud-submissions/slots").join(format!(
        "{}.json",
        ml_exp_core::first_submission::native::attempt_slot(
            "demo",
            "full-inventory",
            "attempt-001"
        )
        .unwrap()
    ));
    let stored: Value = serde_json::from_slice(&fs::read(large_slot).unwrap()).unwrap();
    let execution: ml_exp_core::cloud::action::Execution =
        serde_json::from_value(stored["execution"].clone()).unwrap();
    let package = execution.package().unwrap();
    assert_eq!(package.config.datasets[0].receipt.definition, definition);
    assert!(package.imports.is_empty());
    let ready_bytes = fs::read(&ready_file).unwrap();
    // A verified upload with no backend READY receipt carries the full import
    // inventory too, which is why the provider command only names the package.
    let mut staging = ready.clone();
    staging.ready = None;
    fs::write(
        &ready_file,
        serde_json::to_vec(&json!({"state":staging,"archive_verified":true,"image_recipe":null,"image_started":false,"image":null,"copy_request_id":null,"copy_status":null,"diagnostic":null})).unwrap(),
    )
    .unwrap();
    let mut download_run = request.clone();
    download_run.run_id = "download-inventory".into();
    download_run.data = vec![ml_exp_core::datasets::Input {
        asset_id: ready.asset_id.clone(),
        name: "data".into(),
    }];
    service
        .create_run("demo", download_run, "2026-10-29T00:00:00Z")
        .unwrap();
    let prepare_download = || {
        service
            .prepare(
                "demo",
                "download-inventory",
                Approval {
                    max_gpu_hours: 1.,
                    reason: String::new(),
                },
                "2026-10-29T00:01:00Z",
                "2026-10-29T01:01:00Z",
                &"6".repeat(32),
            )
            .unwrap()
    };
    let download_plan = prepare_download();
    assert_eq!(
        prepare_download()["submission_id"],
        download_plan["submission_id"]
    );
    let download_slot = registry.join("cloud-submissions/slots").join(format!(
        "{}.json",
        ml_exp_core::first_submission::native::attempt_slot(
            "demo",
            "download-inventory",
            "attempt-001"
        )
        .unwrap()
    ));
    let download_saved: Value = serde_json::from_slice(&fs::read(&download_slot).unwrap()).unwrap();
    let download_execution: ml_exp_core::cloud::action::Execution =
        serde_json::from_value(download_saved["execution"].clone()).unwrap();
    let download_package = download_execution.package().unwrap();
    let download_bytes =
        serde_json::to_vec(&serde_json::to_value(&download_package).unwrap()).unwrap();
    assert!(download_bytes.len() > 65536);
    assert_eq!(download_package.imports.len(), 1);
    assert_eq!(
        download_package.config.datasets[0]
            .receipt
            .definition
            .files
            .len(),
        304
    );
    assert_eq!(download_execution.job.command[2], "--package-url");
    assert!(download_execution.job.command.join(" ").len() < 1024);
    assert_eq!(
        download_execution.job.command[7],
        ml_exp_core::slurm::helper::sha256_bytes(&download_bytes)
    );
    fs::write(&ready_file, &ready_bytes).unwrap();
    // Simulate a stop after the complete copy intent was saved but before its
    // outbox entry. A later API URL or launcher must not rebuild this command.
    let storage = Settings::from_slice(&serde_json::to_vec(config).unwrap())
        .unwrap()
        .backends[0]
        .storage_layout()
        .unwrap();
    let channel = ml_exp_core::datasets::import::DataChannel {
        url: format!(
            "https://previous.example/api/dataset-exchange/demo/pai-h200/{}",
            ready.asset_id
        ),
        token: "9".repeat(64),
    };
    let import = ml_exp_core::datasets::import::Config {
        root: storage.datasets.to_string_lossy().into(),
        target: ready.target.clone(),
        project: "demo".into(),
        definition: definition.clone(),
        source: ml_exp_core::datasets::import::Source::DatasetParts {
            channel: channel.clone(),
        },
        timeout_seconds: 3600,
    };
    let mut copy = ml_exp_core::cloud::data::materialization_job(
        runtime,
        &import,
        &channel,
        &storage,
        &"7".repeat(32),
    )
    .unwrap();
    copy.command[3] = "# original frozen launcher\n".to_owned() + &copy.command[3];
    let frozen_copy = json!({"state":ready,"archive_verified":true,"image_recipe":null,"image_started":false,"image":null,"copy_status":null,"diagnostic":null,"copy_runtime":runtime,"copy_storage":storage,"copy_request_id":"7".repeat(32),"copy_intent":copy});
    fs::write(&ready_file, serde_json::to_vec(&frozen_copy).unwrap()).unwrap();
    let intent_bytes = fs::read(&ready_file).unwrap();
    let restarted = fixture.open();
    assert_eq!(
        restarted
            .dataset_state("demo", "pai-h200", &ready.asset_id)
            .unwrap()["runtime_id"],
        runtime.runtime_id
    );
    assert_eq!(fs::read(&ready_file).unwrap(), intent_bytes);
    let outbox = ml_exp_server::backends::cloud::outbox::Outbox::open(
        &registry.join("cloud-submissions/sync-effects"),
    )
    .unwrap();
    assert!(outbox.optional_status(&copy).unwrap().is_none());
    outbox
        .prepare(
            &ml_exp_server::backends::cloud::adapter::Profile::Pai(profile.clone()),
            &copy,
            pai::Allocation::Guaranteed,
            &|| Ok(()),
        )
        .unwrap();
    assert_eq!(outbox.status(&copy).unwrap()["retry_safe"], true);
    // Preparation after the simulated crash retains exactly the original Job.
    assert_eq!(
        restarted
            .dataset_state("demo", "pai-h200", &ready.asset_id)
            .unwrap()["materialization"],
        "READY"
    );
    let mut missing_intent = frozen_copy.clone();
    missing_intent
        .as_object_mut()
        .unwrap()
        .remove("copy_intent");
    fs::write(&ready_file, serde_json::to_vec(&missing_intent).unwrap()).unwrap();
    assert!(
        restarted
            .dataset_state("demo", "pai-h200", &ready.asset_id)
            .is_err()
    );
    fs::write(&ready_file, &ready_bytes).unwrap();
    let mut absent = ready.clone();
    absent.ready = None;
    fs::write(
        &ready_file,
        serde_json::to_vec(&json!({"state":absent,"archive_verified":true,"image_recipe":null,"image_started":false,"image":null,"copy_request_id":null,"copy_status":null,"diagnostic":null})).unwrap(),
    )
    .unwrap();
    // Reading returns the same frozen Submission after the inventory is recomputed.
    assert_eq!(
        service
            .for_run("demo", "full-inventory", "2026-10-29T00:02:00Z")
            .unwrap()["submission_id"],
        large_plan["submission_id"]
    );
    let mut partial = ready.clone();
    partial.parts.clear();
    fs::write(
        &ready_file,
        serde_json::to_vec(&json!({"state":partial,"archive_verified":true,"image_recipe":null,"image_started":false,"image":null,"copy_request_id":null,"copy_status":null,"diagnostic":null})).unwrap(),
    )
    .unwrap();
    // Reading stays with the frozen Submission; only a first spend looks at the
    // data delivery state as it is now.
    assert_eq!(
        service
            .for_run("demo", "full-inventory", "2026-10-29T00:02:00Z")
            .unwrap()["submission_id"],
        large_plan["submission_id"]
    );
    assert!(
        service
            .prepare(
                "demo",
                "full-inventory",
                Approval {
                    max_gpu_hours: 1.,
                    reason: String::new(),
                },
                "2026-10-29T00:02:00Z",
                "2026-10-29T01:01:00Z",
                &"a".repeat(32),
            )
            .is_err()
    );
    fs::write(&ready_file, ready_bytes).unwrap();
    assert_eq!(
        service
            .for_run("demo", "full-inventory", "2026-10-29T00:02:00Z")
            .unwrap()["submission_id"],
        large_plan["submission_id"]
    );
    let action = large_plan["submission_id"].as_str().unwrap();
    let progress = service.submission_progress(action).unwrap().unwrap();
    assert_eq!(progress["submission_id"], action);
    assert_eq!(progress["run_id"], "full-inventory");
    assert_eq!(progress["attempt_id"], "attempt-001");
    assert_eq!(progress["availability"], "NOT_REPORTED");
    assert!(progress.get("input_delivery").is_none());
    let listed = service
        .submissions_for_attempt("demo", "full-inventory", None)
        .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0]["submission_id"], action);
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(&cpu_manifest).unwrap()).unwrap()["native_cloud"]
            ["storage"],
        frozen["native_cloud"]["storage"]
    );
    Inventory {
        listed_asset: dataset.asset_id,
        package: download_package,
        bytes: download_bytes,
        saved: download_saved,
        slot: download_slot,
    }
}

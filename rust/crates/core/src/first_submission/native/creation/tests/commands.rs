//! Delivered commands and cloud policy.
use super::*;

pub(super) fn check_delivery_command(launcher: slurm::Launcher, with_data: bool, torchrun: bool) {
    let digest = format!("sha256:{}", "a".repeat(64));
    let target = slurm::helper::Target {
        backend_id: "slurm-test".into(),
        profile_sha256: digest.clone(),
        storage_scope: digest.clone(),
    };
    let profile = Profile {
        kind: super::super::super::BackendKind::Slurm,
        target,
        ssh_alias: "cluster".into(),
        partition: "gpu".into(),
        account: "team".into(),
        qos: "normal".into(),
        launcher,
        gpu_request: slurm::GpuRequest::GpusPerNode,
        gpu_type: "h200".into(),
        mount_root: "/shared".into(),
        run_root: "/shared/runs".into(),
        data_root: "/shared/datasets".into(),
        max_gpus: 8,
        max_cpus: 64,
        max_memory_gb: 512,
        max_walltime_seconds: 86400,
    };
    let mut runtime = Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id: format!("source.{}", "2".repeat(64)),
        image_id: digest.clone(),
        sif_path: "/shared/images/code.sif".into(),
        sif_sha256: digest.clone(),
        oci_image: format!("registry.example/team/code@{digest}"),
        worker: slurm::managed::Runtime {
            program: "/opt/ml-expd/worker".into(),
            base_environment: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
            runtime_environment: Vec::new(),
        },
        source_dir: "/workspace".into(),
        prebuilt: false,
        name: None,
    };
    if launcher == slurm::Launcher::HtRun {
        runtime.prebuilt = true;
        runtime.sif_path.clear();
        runtime.sif_sha256.clear();
        runtime.oci_image.clear();
        runtime
            .worker
            .runtime_environment
            .push("CUDA_VISIBLE_DEVICES".into());
    }
    let settings = slurm::delivery::Settings {
        root: "/shared/ml-exp".into(),
    };
    let hex = "9".repeat(64);
    let worker = format!("sha256:{hex}");
    let code = format!("source.{}", "3".repeat(64));
    let mut receipts = Vec::new();
    if with_data {
        let mut receipt =
            crate::datasets::oversized_receipt("demo", &profile.target, &profile.data_root);
        receipt.definition.files.truncate(1);
        receipt.asset_id = receipt.definition.asset_id();
        receipt.root = format!("{}/demo/{}/tree", profile.data_root, receipt.asset_id);
        receipts.push(receipt);
    }
    let authority = |delivery| Authority {
        project_sha256: &digest,
        source_receipt_sha256: &digest,
        backend_config_sha256: &digest,
        checkpoint: None,
        datasets: &receipts,
        tracking_route: None,
        delivery,
    };
    let offer = Delivery {
        settings: &settings,
        worker_sha256: &worker,
    };
    let mut value = request();
    value["code_source_id"] = json!(code);
    if with_data {
        value["data"] = json!([{"name":"train","asset_id":receipts[0].asset_id}]);
    }
    if torchrun {
        value["resources"]["gpus"] = json!(8);
        value["command"] = json!(["src/train.py"]);
        let direct: Request = serde_json::from_value(value.clone()).unwrap();
        let rejected = plan(
            "demo",
            &direct,
            &profile,
            &runtime,
            authority(Some(offer)),
            "2026-10-29T00:00:00Z",
        );
        assert!(matches!(rejected, Err(Error(reason)) if reason.contains("executable")));
        value["torchrun"] = json!(true);
    }
    let mut with_code: Request = serde_json::from_value(value).unwrap();
    with_code.checkpoint_glob = Some("work/train/step_*.pt".to_owned());
    // A foreign cloud path is never usable as a shared filesystem path.
    // Only verified delivery gives the job an Attempt-local RESUME_DIR.
    {
        use crate::checkpoints::{self, archive};
        let now = "2026-10-29T00:00:00Z";
        let source = checkpoints::Context {
            project: "demo".into(),
            run_id: "cloud".into(),
            attempt_id: "attempt-001".into(),
            source_id: code.clone(),
            image_id: digest.clone(),
            storage_scope: "cloud-oss".into(),
            state_root: "/cloud/runs/demo/cloud/state".into(),
        };
        let ready = json!({"step":9537,"files":[{"path":"work/train/step_9537.pt","bytes":7,"sha256":"a".repeat(64)}]});
        let doc =
            checkpoints::register(&checkpoints::document(&source, &ready).unwrap(), now).unwrap();
        let mut receipt = archive::Receipt::new(&doc, now, vec![123]).unwrap();
        let mut restored = with_code.clone();
        restored.resume_from = Some(checkpoints::Reference {
            run_id: source.run_id,
            attempt_id: source.attempt_id,
            checkpoint_id: receipt.checkpoint_id.clone(),
        });
        let plan_restore = |archive| {
            plan_with_archive(
                "demo",
                &restored,
                &profile,
                &runtime,
                Authority {
                    checkpoint: Some(&doc),
                    ..authority(Some(offer))
                },
                now,
                archive,
            )
        };
        assert!(plan_restore(None).is_err());
        let planned = plan_restore(Some(&receipt)).unwrap();
        assert_eq!(planned.attempt[slurm::staging::ARCHIVE], json!(receipt));
        receipt.bytes += 1;
        assert!(
            plan_with_archive(
                "demo",
                &restored,
                &profile,
                &runtime,
                Authority {
                    checkpoint: Some(&doc),
                    ..authority(Some(offer))
                },
                now,
                Some(&receipt)
            )
            .is_err()
        );
    }
    let documents = plan(
        "demo",
        &with_code,
        &profile,
        &runtime,
        authority(Some(offer)),
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    assert_eq!(
        documents.attempt["native_creation"]["checkpoint_glob"],
        "work/train/step_*.pt"
    );
    assert_eq!(
        documents.attempt["native_creation"]["checkpoint_archive"],
        "all"
    );
    let workdir = format!("/shared/ml-exp/code/{code}/code");
    assert_eq!(documents.run["execution"]["workdir"], workdir.as_str());
    assert_eq!(documents.run["execution"]["source_mount"], "/workspace");
    assert_eq!(documents.run["code_source_id"], code.as_str());
    assert_eq!(
        documents.run[slurm::delivery::KEY]["worker_sha256"],
        worker.as_str()
    );
    assert_eq!(
        documents.run["evaluation"]["protocol"]["code_source_id"],
        code.as_str()
    );
    let binding = Binding {
        project: "demo".into(),
        run_id: "trial".into(),
        attempt_id: "attempt-001".into(),
        project_sha256: digest.clone(),
        run_sha256: canonical::protocol_identity(&documents.run).unwrap(),
        attempt_sha256: canonical::protocol_identity(&documents.attempt).unwrap(),
        source_receipt_sha256: digest.clone(),
        backend_config_sha256: digest.clone(),
    };
    let prepared = super::super::super::prepare(
        &documents.run,
        &documents.attempt,
        binding,
        &profile,
        &runtime,
        Approval {
            max_gpu_hours: 1.0,
            reason: String::new(),
        },
        // Unlike the fixture hashes, so the plan cannot appear to contain it.
        &"0123456789abcdef".repeat(2),
        "2026-10-29T00:00:00Z",
        "2026-10-29T01:00:00Z",
    )
    .unwrap();
    let path = format!("/shared/ml-exp/bin/workers/{hex}");
    let (manifest, script) = prepared.request.prepared_content().unwrap();
    // The job proves the worker it froze, then starts that one and not the image's.
    assert!(script.contains(&format!("{hex} {path} | sha256sum --check --status")));
    assert!(script.contains(&format!("{path} managed-launch")));
    assert!(!script.contains("/opt/ml-expd/worker"));
    let intent = prepared.request.intent();
    assert_eq!(intent.staging.worker.program, path);
    let staged = slurm::staging::admit(intent, manifest.as_bytes()).unwrap();
    let package = staged.managed;
    assert_eq!(package.config.verify_dataset_contents, with_data);
    if with_data {
        assert_eq!(package.config.datasets[0].receipt, receipts[0]);
        let paths: Value =
            serde_json::from_str(&package.manifest.environment["DATASETS_JSON"]).unwrap();
        assert_eq!(paths["train"], receipts[0].root);
        assert!(!script.contains("--bind"));
    }
    assert_eq!(
        package.config.code_source_id.as_deref(),
        Some(code.as_str())
    );
    assert_eq!(package.config.workdir.to_str(), Some(workdir.as_str()));
    assert_eq!(package.manifest.workdir, workdir);
    assert_eq!(package.manifest.environment["SOURCE_DIR"], workdir);
    assert_eq!(package.manifest.environment["PYTHONDONTWRITEBYTECODE"], "1");
    if torchrun {
        assert_eq!(documents.attempt["command"], json!(["src/train.py"]));
        assert_eq!(
            package.manifest.argv,
            crate::cloud::run::wrap_torchrun(&with_code.command, 8)
        );
        assert_eq!(package.manifest.environment["PYTHONUNBUFFERED"], "1");
        crate::managed::execution_environment(&package.config, &package.manifest).unwrap();
    }

    if launcher == slurm::Launcher::HtRun {
        assert!(script.contains("srun --ntasks-per-node=1 --kill-on-bad-exit=1 ht-run "));
        assert!(script.contains("#SBATCH --gpus-per-node="));
        assert!(!script.contains("apptainer") && !script.contains("SIF_VERIFICATION"));
        let tmp = &package.manifest.environment["TMPDIR"];
        assert!(tmp.starts_with("/shared/") && script.contains(&format!("TMPDIR={tmp} ")));
        assert_eq!(documents.attempt["backend"]["launcher"], "ht-run");
        return;
    }
    assert!(documents.attempt["backend"].get("launcher").is_none());
    assert!(script.contains("SIF_VERIFICATION_FAILED"));
    // Without code the worker is still frozen, and the image holds the code.
    let plain: Request = serde_json::from_value(request()).unwrap();
    let documents = plan(
        "demo",
        &plain,
        &profile,
        &runtime,
        authority(Some(offer)),
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    assert_eq!(documents.run["execution"]["workdir"], "/workspace");
    assert!(documents.run.get("code_source_id").is_none());
    assert!(
        documents.run[slurm::delivery::KEY]
            .get("code_source_id")
            .is_none()
    );
    // Without delivery, nothing new is written into the Run.
    let documents = plan(
        "demo",
        &plain,
        &profile,
        &runtime,
        authority(None),
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    assert!(documents.run.get(slurm::delivery::KEY).is_none());
    // A root a job does not bind is refused before anything is written.
    let outside = slurm::delivery::Settings {
        root: "/elsewhere".into(),
    };
    let refused = plan(
        "demo",
        &with_code,
        &profile,
        &runtime,
        authority(Some(Delivery {
            settings: &outside,
            worker_sha256: &worker,
        })),
        "2026-10-29T00:00:00Z",
    )
    .err()
    .unwrap();
    assert_eq!(refused.0, "delivery root");
}

#[test]
fn optional_cloud_policy_is_identity_bound_and_omission_preserves_original_bytes() {
    let base = request();
    let original: Request = serde_json::from_value(base.clone()).unwrap();
    assert!(
        serde_json::to_value(&original)
            .unwrap()
            .get("scheduling")
            .is_none()
    );
    let mut changed = base;
    changed["scheduling"] = json!({"allocation":"allow_idle"});
    let idle: Request = serde_json::from_value(changed.clone()).unwrap();
    assert_eq!(idle.scheduling.as_ref().unwrap().priority, 5);
    assert_ne!(
        idle.identity("demo").unwrap(),
        original.identity("demo").unwrap()
    );
    changed["scheduling"]["priority"] = json!(0);
    assert!(
        serde_json::from_value::<Request>(changed.clone())
            .unwrap()
            .validate("demo")
            .is_err()
    );
    changed["scheduling"]["priority"] = json!(10);
    assert!(
        serde_json::from_value::<Request>(changed)
            .unwrap()
            .validate("demo")
            .is_err()
    );
}

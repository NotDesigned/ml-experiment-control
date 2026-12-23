use super::*;

mod commands;
use commands::check_delivery_command;

fn request() -> Value {
    json!({"run_id":"trial","runtime_id":format!("runtime.{}","1".repeat(64)),"executor":"slurm-test",
            "command":["python","train.py"],"resources":{"gpus":1,"cpus":2,"memory_gb":4},"walltime_seconds":300,"seed":42})
}
#[test]
fn run_input_refuses_ambiguous_config_and_preserves_metric_and_evaluation_identity() {
    let base = request();
    let parsed: Request = serde_json::from_value(base.clone()).unwrap();
    assert!(parsed.validate("demo").is_ok());
    assert!(serde_json::to_value(&parsed).unwrap().get("env").is_none());
    let mut configured = parsed.clone();
    configured.env.insert("OMP_NUM_THREADS".into(), "4".into());
    assert_ne!(
        parsed.identity("demo").unwrap(),
        configured.identity("demo").unwrap()
    );
    configured
        .env
        .insert("OUTPUT_DIR".into(), "/another/path".into());
    assert!(configured.validate("demo").is_err());
    for field in ["inputs", "resume_from", "backend", "storage"] {
        let mut bad = base.clone();
        bad[field] = json!({});
        assert!(Request::from_slice(&serde_json::to_vec(&bad).unwrap()).is_err());
    }
    let duplicate = base.to_string().replacen("{", "{\"seed\":1,", 1);
    assert!(Request::from_slice(duplicate.as_bytes()).is_err());
    let nested = base
        .to_string()
        .replacen("{", "{\"parameters\":{\"lr\":1,\"lr\":2},", 1);
    assert!(Request::from_slice(nested.as_bytes()).is_err());
    for field in ["cpus", "memory_gb"] {
        let mut bad = base.clone();
        bad["resources"][field] = json!(0);
        let bad: Request = serde_json::from_value(bad).unwrap();
        assert!(bad.validate("demo").is_err());
    }
    let mut cpu = parsed.clone();
    cpu.resources.gpus = 0;
    assert!(cpu.validate("demo").is_ok());
    // The Slurm GPU backend retains its separate positive-GPU constraint.
    assert!(cpu.resources.validate().is_err());
    assert_ne!(
        cpu.identity("demo").unwrap(),
        parsed.identity("demo").unwrap()
    );
    let mut alternate = base.clone();
    alternate["metrics_schema"] = json!({"definitions":{"loss":{"unit":"nats/token"}}});
    alternate["evaluation"] = json!({"variant_id":"v1","D_FT":0,"loss_mask":"prefix"});
    let one: Request = serde_json::from_value(alternate.clone()).unwrap();
    alternate["evaluation"]["variant_id"] = json!("v2");
    let two: Request = serde_json::from_value(alternate.clone()).unwrap();
    assert_ne!(one.identity("demo").unwrap(), two.identity("demo").unwrap());
    alternate["metrics_schema"]["definitions"]["loss"]["unit"] = json!("");
    assert!(Request::from_slice(&serde_json::to_vec(&alternate).unwrap()).is_err());
}
#[test]
fn a_respelled_repeat_is_the_same_creation_and_a_changed_value_is_not() {
    let parse = |text: String| serde_json::from_str::<Value>(&text).unwrap();
    let document = |lr: &str| {
        parse(format!(
            r#"{{"created_at":"2026-01-01T00:00:00Z","parameters":{{"lr":{lr}}}}}"#
        ))
    };
    let original = |lr: &str| parse(format!(r#"{{"parameters":{{"lr":{lr}}}}}"#));
    let expected = Documents {
        run: document("1.5"),
        attempt: document("1.5"),
        status: json!({}),
        request: original("1.5"),
    };
    let same = |lr: &str| same_creation(&expected, &document(lr), &document(lr), &original(lr));
    assert_ne!(expected.run, document("1.50"));
    assert!(same("1.5"));
    assert!(same("1.50"));
    assert!(same("15e-1"));
    assert!(!same("1.6"));
    // A float stays a float, because canonical bytes are also delivered.
    let whole = Documents {
        run: document("2.0"),
        attempt: document("2.0"),
        status: json!({}),
        request: original("2.0"),
    };
    assert!(!same_creation(
        &whole,
        &document("2"),
        &document("2"),
        &original("2")
    ));

    let spelled = |lr: &str| {
        let mut request = request();
        request["parameters"] = json!({});
        let text = request.to_string().replacen(
            r#""parameters":{}"#,
            &format!(r#""parameters":{{"lr":{lr}}}"#),
            1,
        );
        Request::from_slice(text.as_bytes())
            .unwrap()
            .identity("demo")
            .unwrap()
    };
    assert_eq!(spelled("1.5"), spelled("1.50"));
}
#[test]
fn planning_refuses_dataset_manifests_over_their_budget() {
    let digest = format!("sha256:{}", "a".repeat(64));
    let target = slurm::helper::Target {
        backend_id: "slurm-test".into(),
        profile_sha256: digest.clone(),
        storage_scope: digest.clone(),
    };
    let profile = Profile {
        kind: super::super::BackendKind::Slurm,
        target: target.clone(),
        ssh_alias: "cluster".into(),
        partition: "gpu".into(),
        account: "team".into(),
        qos: "normal".into(),
        launcher: Default::default(),
        gpu_request: Default::default(),
        gpu_type: "h200".into(),
        mount_root: "/shared".into(),
        run_root: "/shared/runs".into(),
        data_root: "/shared/datasets".into(),
        max_gpus: 8,
        max_cpus: 64,
        max_memory_gb: 512,
        max_walltime_seconds: 86400,
    };
    let runtime = Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id: format!("source.{}", "2".repeat(64)),
        image_id: digest.clone(),
        sif_path: "/shared/images/code.sif".into(),
        sif_sha256: digest.clone(),
        oci_image: format!("registry.example/team/code@{digest}"),
        worker: slurm::managed::Runtime {
            program: "/opt/ml-expd/worker".into(),
            base_environment: BTreeMap::new(),
            runtime_environment: Vec::new(),
        },
        source_dir: "/workspace".into(),
        prebuilt: false,
        name: None,
    };
    let receipt = crate::datasets::oversized_receipt("demo", &target, &profile.data_root);
    let mut value = request();
    value["data"] = json!([{"name":"train","asset_id":receipt.asset_id}]);
    let request: Request = serde_json::from_value(value).unwrap();
    let refused = plan(
        "demo",
        &request,
        &profile,
        &runtime,
        Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            backend_config_sha256: &digest,
            checkpoint: None,
            datasets: std::slice::from_ref(&receipt),
            tracking_route: None,
            delivery: None,
        },
        "2026-10-29T00:00:00Z",
    )
    .err()
    .unwrap();
    assert_eq!(refused.0, crate::datasets::ManifestsTooLarge::CAUSE);
}
#[test]
fn an_absent_code_source_changes_nothing_and_a_present_one_is_bound() {
    let parsed: Request = serde_json::from_value(request()).unwrap();
    assert!(
        serde_json::to_value(&parsed)
            .unwrap()
            .get("code_source_id")
            .is_none()
    );
    // Pinned: this is the identity of a Run stored before the field existed.
    assert_eq!(
        parsed.identity("demo").unwrap(),
        canonical::protocol_identity(&json!({"project":"demo","request":{
                "run_id":"trial","runtime_id":format!("runtime.{}","1".repeat(64)),
                "executor":"slurm-test","command":["python","train.py"],
                "resources":parsed.resources,"walltime_seconds":300,"seed":42,
                "parameters":{},"evaluation":{},"metrics_schema":parsed.metrics_schema}}))
        .unwrap()
    );
    let code = |digit: &str| {
        let mut value = request();
        value["code_source_id"] = json!(format!("source.{}", digit.repeat(64)));
        serde_json::from_value::<Request>(value).unwrap()
    };
    assert_ne!(
        code("a").identity("demo").unwrap(),
        parsed.identity("demo").unwrap()
    );
    assert_ne!(
        code("a").identity("demo").unwrap(),
        code("b").identity("demo").unwrap()
    );
    let mut bad = code("a");
    bad.code_source_id = Some("source.short".into());
    assert!(bad.validate("demo").is_err());
    for name in ["SOURCE_DIR", "PYTHONDONTWRITEBYTECODE"] {
        let mut reserved = code("a");
        reserved.env.insert(name.into(), "x".into());
        assert!(reserved.validate("demo").is_err(), "{name}");
        // Without delivery these stay ordinary names, as in old stored Runs.
        let mut plain = parsed.clone();
        plain.env.insert(name.into(), "x".into());
        assert!(plain.validate("demo").is_ok(), "{name}");
    }
    let mut preparing = code("a");
    preparing.data_preparation = serde_json::from_value(json!({"script":"fetch.py"})).unwrap();
    assert!(preparing.validate("demo").is_err());
}
#[test]
fn a_slurm_run_refuses_delivered_code_with_a_clear_cause() {
    let digest = format!("sha256:{}", "a".repeat(64));
    let target = slurm::helper::Target {
        backend_id: "slurm-test".into(),
        profile_sha256: digest.clone(),
        storage_scope: digest.clone(),
    };
    let profile = Profile {
        kind: super::super::BackendKind::Slurm,
        target,
        ssh_alias: "cluster".into(),
        partition: "gpu".into(),
        account: "team".into(),
        qos: "normal".into(),
        launcher: Default::default(),
        gpu_request: Default::default(),
        gpu_type: "h200".into(),
        mount_root: "/shared".into(),
        run_root: "/shared/runs".into(),
        data_root: "/shared/datasets".into(),
        max_gpus: 8,
        max_cpus: 64,
        max_memory_gb: 512,
        max_walltime_seconds: 86400,
    };
    let runtime = Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id: format!("source.{}", "2".repeat(64)),
        image_id: digest.clone(),
        sif_path: "/shared/images/code.sif".into(),
        sif_sha256: digest.clone(),
        oci_image: format!("registry.example/team/code@{digest}"),
        worker: slurm::managed::Runtime {
            program: "/opt/ml-expd/worker".into(),
            base_environment: BTreeMap::new(),
            runtime_environment: Vec::new(),
        },
        source_dir: "/workspace".into(),
        prebuilt: false,
        name: None,
    };
    let mut glob: Request = serde_json::from_value(request()).unwrap();
    glob.checkpoint_glob = Some("step_*.pt".into());
    let result = plan(
        "demo",
        &glob,
        &profile,
        &runtime,
        Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            backend_config_sha256: &digest,
            checkpoint: None,
            datasets: &[],
            tracking_route: None,
            delivery: None,
        },
        "2026-10-29T00:00:00Z",
    );
    assert!(matches!(result, Err(Error(reason)) if reason.contains("checkpoint_glob")));
    let mut value = request();
    value["code_source_id"] = json!(format!("source.{}", "3".repeat(64)));
    let request: Request = serde_json::from_value(value).unwrap();
    let refused = plan(
        "demo",
        &request,
        &profile,
        &runtime,
        Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            backend_config_sha256: &digest,
            checkpoint: None,
            datasets: &[],
            tracking_route: None,
            delivery: None,
        },
        "2026-10-29T00:00:00Z",
    )
    .err()
    .unwrap();
    assert_eq!(refused.0, CODE_DELIVERY_UNSUPPORTED);
}
#[test]
fn a_slurm_run_with_delivery_freezes_its_worker_and_works_in_its_delivered_code() {
    check_delivery(slurm::Launcher::Apptainer, false);
}

#[test]
fn host_steps_use_delivered_code_and_preserve_device_and_scratch_policy() {
    check_delivery(slurm::Launcher::HtRun, false);
}

#[test]
fn host_steps_verify_the_frozen_dataset_and_expose_its_path_without_binds() {
    check_delivery(slurm::Launcher::HtRun, true);
}

#[test]
fn host_torchrun_admits_a_relative_script_and_stages_one_wrapper() {
    check_delivery_command(slurm::Launcher::HtRun, false, true);
}

fn check_delivery(launcher: slurm::Launcher, with_data: bool) {
    check_delivery_command(launcher, with_data, false);
}

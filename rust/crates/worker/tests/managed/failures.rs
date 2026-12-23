//! Damaged state, killed workers and bindings.
use super::*;

#[test]
fn checksum_identity_path_budget_and_unsupported_features_are_checked_before_start() {
    for variant in [
        "checksum",
        "foreign-identity",
        "workdir",
        "output",
        "budget",
        "reserved-capability",
        "implicit-path",
    ] {
        let mut fixture = Fixture::new("complete");
        match variant {
            "checksum" => private_file(&fixture.config.manifest_path, b"changed"),
            "foreign-identity" => {
                fixture.document["identity"]["attempt_id"] = json!("attempt-002");
                fixture.seal();
            }
            "workdir" => {
                fixture.document["workdir"] = json!("/not-the-frozen-code");
                fixture.seal();
            }
            "output" => {
                fixture.document["environment"]["OUTPUT_DIR"] = json!("/not-the-frozen-output");
                fixture.seal();
            }
            "budget" => {
                fixture.document["timeout_seconds"] = json!(6);
                fixture.seal();
            }
            "reserved-capability" => {
                fixture.document["environment"]["ML_EXPD_INPUT_ASSETS"] = json!("[]");
                fixture.seal();
            }
            "implicit-path" => {
                fixture.document["argv"] = json!(["not-explicitly-resolved"]);
                fixture.seal();
            }
            _ => unreachable!(),
        }
        assert!(managed::initialize(&fixture.config).is_err(), "{variant}");
        assert!(!fixture.config.attempt_root.exists(), "{variant}");
        assert_eq!(fixture.count(), 0);
    }
}

#[test]
fn damaged_missing_foreign_and_aliased_state_are_not_repaired_or_replayed() {
    for variant in [
        "missing-lock",
        "partial-start",
        "foreign-config",
        "manifest-symlink",
        "workdir-replaced",
    ] {
        let mut fixture = Fixture::new("complete");
        fixture.initialize();
        let lock = fixture.config.attempt_root.join(".managed-launch.lock");
        match variant {
            "missing-lock" => fs::remove_file(&lock).unwrap(),
            "partial-start" => {
                OpenOptions::new()
                    .append(true)
                    .open(&lock)
                    .unwrap()
                    .write_all(b"{\"phase\":\"START")
                    .unwrap();
            }
            "foreign-config" => fixture.config.maximum_timeout_seconds = 4,
            "manifest-symlink" => {
                let manifest = fixture.config.attempt_root.join("launch-manifest.json");
                fs::remove_file(&manifest).unwrap();
                symlink(&fixture.config.manifest_path, &manifest).unwrap();
            }
            "workdir-replaced" => {
                fs::remove_dir(&fixture.config.workdir).unwrap();
                symlink(fixture._root.path(), &fixture.config.workdir).unwrap();
            }
            _ => unreachable!(),
        }
        assert!(
            managed::run(&fixture.config, &AtomicBool::new(false)).is_err(),
            "{variant}"
        );
        assert!(
            !fixture.config.attempt_root.join("outputs").exists(),
            "{variant}"
        );
        if variant == "missing-lock" {
            assert!(!lock.exists());
        }
    }
}

#[test]
fn post_execution_storage_failure_keeps_started_unknown_and_prevents_replay() {
    for mode in ["block-receipt", "replace-lock"] {
        let fixture = Fixture::new(mode);
        fixture.initialize();
        assert!(matches!(
            managed::run(&fixture.config, &AtomicBool::new(false)),
            Err(Error::Uncertain)
        ));
        assert_eq!(fixture.count(), 1);
        assert!(managed::run(&fixture.config, &AtomicBool::new(false)).is_err());
        assert_eq!(fixture.count(), 1);
        if mode == "block-receipt" {
            let result = managed::inspect(&fixture.config).unwrap();
            assert_eq!(result.phase, Phase::Started);
            assert!(result.receipt.is_none());
        }
    }
    let fixture = Fixture::new("complete");
    fixture.initialize();
    managed::run(&fixture.config, &AtomicBool::new(false)).unwrap();
    private_file(
        &fixture.config.attempt_root.join("managed-receipt.json"),
        b"corrupt",
    );
    assert!(managed::inspect(&fixture.config).is_err());
    assert!(managed::run(&fixture.config, &AtomicBool::new(false)).is_err());
    assert_eq!(fixture.count(), 1);
}

#[test]
fn a_flooded_log_exits_successfully_and_the_receipt_records_what_it_dropped() {
    let fixture = Fixture::new("flood");
    fixture.initialize();
    let executed = fixture.cli(None);
    assert!(
        executed.status.success(),
        "{}",
        String::from_utf8_lossy(&executed.stderr)
    );
    let reply: Value = serde_json::from_slice(&executed.stdout).unwrap();
    assert_eq!(reply["receipt"]["training"], "COMPLETED");
    let process = &reply["receipt"]["process"];
    assert!(process["error"].is_null());
    let seam = ml_exp_io::process::SEAM;
    for stream in ["stdout", "stderr"] {
        let log = fs::read(
            fixture
                .config
                .attempt_root
                .join(format!("outputs/{stream}.log")),
        )
        .unwrap();
        assert!(log.len() <= 8 * 1024 * 1024);
        assert_eq!(log[4 * 1024 * 1024..][..seam.len()], *seam);
        assert!(
            log[log.len() - 4096..]
                .windows(b"FLOOD_END".len())
                .any(|bytes| bytes == b"FLOOD_END")
        );
        assert_eq!(
            process[format!("{stream}_sha256").as_str()],
            format!("{:x}", Sha256::digest(&log))
        );
        assert!(process[format!("{stream}_dropped_bytes").as_str()].as_u64() > Some(0));
    }
    assert_eq!(fixture.count(), 1);
}

#[test]
fn killing_the_worker_leaves_the_end_of_the_log_on_disk() {
    let fixture = Fixture::new("flood-and-kill-worker");
    fixture.initialize();
    let executed = fixture.cli(None);
    assert!(!executed.status.success());
    let log = fs::read(fixture.config.attempt_root.join("outputs/stderr.log")).unwrap();
    assert!(log.len() <= 8 * 1024 * 1024);
    assert!(log.ends_with(b"FLOOD_END\n"));
    let seam = ml_exp_io::process::SEAM;
    assert_eq!(log[4 * 1024 * 1024..][..seam.len()], *seam);
    assert!(
        !fixture
            .config
            .attempt_root
            .join("managed-receipt.json")
            .exists()
    );
}

#[test]
fn operator_cli_only_loads_private_config_and_can_initialize_run_and_inspect() {
    let fixture = Fixture::new("complete");
    let initialized = fixture.cli(Some("--initialize"));
    assert!(
        initialized.status.success(),
        "{}",
        String::from_utf8_lossy(&initialized.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&initialized.stdout).unwrap()["phase"],
        "PREPARED"
    );
    let executed = fixture.cli(None);
    assert!(
        executed.status.success(),
        "{}",
        String::from_utf8_lossy(&executed.stderr)
    );
    let reply: Value = serde_json::from_slice(&executed.stdout).unwrap();
    assert_eq!(reply["phase"], "FINISHED");
    assert_eq!(reply["receipt"]["training"], "COMPLETED");
    assert_eq!(reply["receipt"]["download_available"], false);
    assert!(fixture.cli(Some("--inspect")).status.success());
    assert!(fixture.cli(None).status.success());
    assert_eq!(fixture.count(), 1);
    let override_attempt = Command::new(env!("CARGO_BIN_EXE_ml-exp-worker-rs"))
        .env_clear()
        .args(["managed-launch", "--config"])
        .arg(&fixture.config_file)
        .args(["--command", "/bin/true"])
        .output()
        .unwrap();
    assert!(!override_attempt.status.success());
    fs::set_permissions(&fixture.config_file, fs::Permissions::from_mode(0o644)).unwrap();
    let exposed_config = fixture.cli(None);
    assert!(!exposed_config.status.success());
    assert!(!String::from_utf8_lossy(&exposed_config.stderr).contains("scientific-value"));
    assert_eq!(fixture.count(), 1);
}

#[test]
fn local_sealed_launch_bootstraps_once_and_freezes_only_approved_runtime_environment() {
    let mut f = Fixture::new("complete");
    let shared = f._root.path().join("shared-attempt");
    private_directory(&shared);
    let outputs = shared.join("outputs");
    f.config.output_directory = Some(outputs.clone());
    f.config.runtime_environment = vec!["CUDA_VISIBLE_DEVICES".into()];
    f.document["environment"]["OUTPUT_DIR"] = json!(f.config.output_path());
    f.document["environment"]["EXPECTED_CUDA"] = json!("3,5");
    f.seal();
    let target = launch::endpoint(&f.config.endpoint).unwrap();
    f.config.endpoint.clear();
    f.config.local_binding = Some(launch::Binding {
        identity: target.identity,
        sha256: target.sha256,
    });
    let bytes = serde_json::to_vec(&f.config).unwrap();
    private_file(&f.config_file, &bytes);
    let hash = format!("{:x}", Sha256::digest(&bytes));
    let result = Command::new(env!("CARGO_BIN_EXE_ml-exp-worker-rs"))
        .env_clear()
        .env("CUDA_VISIBLE_DEVICES", "3,5")
        .env("ML_EXPD_BOOTSTRAP_TOKEN", "must-not-reach-child")
        .args(["managed-launch", "--config"])
        .arg(&f.config_file)
        .args(["--sha256", &hash, "--initialize-and-run"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let observation: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(observation["phase"], "FINISHED");
    assert_eq!(observation["receipt"]["training"], "COMPLETED");
    assert!(observation["receipt"]["runtime_environment_sha256"].is_string());
    assert_eq!(f.count(), 1);
    assert_eq!(
        fs::read(outputs.join("weights.bin")).unwrap(),
        b"synthetic model weights"
    );
    assert!(!f.config.attempt_root.join("outputs").exists());
    let context = f.config.attempt_root.join("runtime-environment.json");
    let saved: Value = serde_json::from_slice(&fs::read(&context).unwrap()).unwrap();
    assert_eq!(saved, json!({"CUDA_VISIBLE_DEVICES":"3,5"}));
    assert!(!f.cli(Some("--initialize-and-run")).status.success());
    assert_eq!(f.count(), 1);
    assert!(f.cli(Some("--inspect")).status.success());
    private_file(&context, b"{\"CUDA_VISIBLE_DEVICES\":\"99\"}");
    assert!(managed::inspect(&f.config).is_err());
    assert_eq!(f.count(), 1);
}

#[test]
fn staged_config_digest_and_existing_external_outputs_fail_before_payload_execution() {
    let f = Fixture::new("complete");
    let result = Command::new(env!("CARGO_BIN_EXE_ml-exp-worker-rs"))
        .env_clear()
        .args(["managed-launch", "--config"])
        .arg(&f.config_file)
        .args(["--sha256", &"0".repeat(64), "--initialize-and-run"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(!f.config.attempt_root.exists());
    assert_eq!(f.count(), 0);
    let mut f = Fixture::new("complete");
    let outputs = f._root.path().join("preexisting-outputs");
    private_directory(&outputs);
    private_file(&outputs.join("keep"), b"existing result must survive");
    f.config.output_directory = Some(outputs.clone());
    f.document["environment"]["OUTPUT_DIR"] = json!(outputs);
    f.seal();
    f.initialize();
    assert!(managed::run(&f.config, &AtomicBool::new(false)).is_err());
    assert_eq!(
        fs::read(outputs.join("keep")).unwrap(),
        b"existing result must survive"
    );
    assert_eq!(f.count(), 0);
}

#[test]
fn local_and_endpoint_bindings_are_exclusive_and_unset_fields_stay_out_of_the_configuration_bytes()
{
    let f = Fixture::new("complete");
    let old = json!({"manifest_path":f.config.manifest_path,"endpoint":f.config.endpoint,"attempt_root":f.config.attempt_root,
        "workdir":f.config.workdir,"maximum_timeout_seconds":5,"base_environment":{}});
    assert_eq!(serde_json::to_value(&f.config).unwrap(), old);
    assert_eq!(
        f.config.digest().unwrap(),
        ml_exp_core::canonical::digest(&old).unwrap()
    );
    let mut config = f.config.clone();
    let target = launch::endpoint(&config.endpoint).unwrap();
    config.local_binding = Some(launch::Binding {
        identity: target.identity,
        sha256: target.sha256,
    });
    assert!(config.validate().is_err());
    config.endpoint.clear();
    assert!(config.validate().is_ok());
    config.runtime_environment = vec!["HOME".into()];
    assert!(config.validate().is_err());
    config.runtime_environment = vec!["CUDA_VISIBLE_DEVICES".into()];
    config
        .base_environment
        .insert("CUDA_VISIBLE_DEVICES".into(), "1".into());
    assert!(config.validate().is_err());
    config.base_environment.clear();
    assert!(
        config
            .validate_runtime(&BTreeMap::from([(
                "ML_EXPD_API_TOKEN".into(),
                "not-a-real-token".into()
            )]))
            .is_err()
    );
}

#[test]
fn readonly_sampling_during_execution_never_unlocks_or_replays_the_process() {
    let mut fixture = Fixture::new("success");
    fixture.document["argv"] = json!([
        "/bin/sh",
        "-c",
        "printf live; while ! test -f \"$OUTPUT_DIR/release\"; do sleep 0.01; done; printf done"
    ]);
    fixture.seal();
    fixture.initialize();
    let config = fixture.config.clone();
    let child = thread::spawn(move || managed::run(&config, &AtomicBool::new(false)).unwrap());
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if fixture.config.output_path().join("stdout.log").exists() {
            break;
        }
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    let sample = managed::sample(&fixture.config).unwrap();
    assert_eq!(sample.phase, Phase::Started);
    assert!(sample.receipt.is_none());
    assert!(!sample.safe_to_retry);
    assert!(matches!(
        managed::inspect(&fixture.config),
        Err(Error::Busy)
    ));
    assert!(matches!(
        managed::run(&fixture.config, &AtomicBool::new(false)),
        Err(Error::Busy)
    ));
    fs::write(fixture.config.output_path().join("release"), b"").unwrap();
    let completed = child.join().unwrap();
    assert_eq!(completed.phase, Phase::Finished);
    assert_eq!(managed::sample(&fixture.config).unwrap(), completed);
}

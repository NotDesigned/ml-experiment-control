#![cfg(unix)]
use ml_exp_core::launch;
use ml_exp_worker::managed::{self, Config, Error, Phase, Training};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::{PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::AtomicBool,
    thread,
    time::{Duration, Instant},
};

mod drains;
mod failures;

fn private_directory(path: &Path) {
    fs::create_dir(path).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}
fn private_file(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}
struct Fixture {
    _root: tempfile::TempDir,
    config: Config,
    document: Value,
    config_file: PathBuf,
}
impl Fixture {
    fn new(mode: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        let workdir = root.path().join("code");
        private_directory(&workdir);
        let attempt = root.path().join("attempt-001");
        let manifest_path = root.path().join("source-manifest.json");
        let config_file = root.path().join("config.json");
        let document = json!({"contract":launch::CONTRACT,"identity":{"project":"demo","run_id":"train","attempt_id":"attempt-001"},
            "environment":{"OUTPUT_DIR":attempt.join("outputs"),"FIXTURE_MODE":mode,"FROZEN_PARAMETER":"scientific-value"},
            "argv":[std::env::current_exe().unwrap(),"--exact","managed_child","--ignored","--nocapture"],
            "workdir":workdir,"timeout_seconds":if mode=="timeout" {1}else{5}});
        let config = Config {
            manifest_path,
            attempt_root: attempt,
            workdir,
            maximum_timeout_seconds: 5,
            base_environment: BTreeMap::new(),
            local_binding: launch::Binding {
                identity: serde_json::from_value(document["identity"].clone()).unwrap(),
                sha256: String::new(),
            },
            output_directory: None,
            runtime_environment: Vec::new(),
            checkpoint_restore: None,
            verify_dataset_contents: false,
            datasets: Vec::new(),
            shared_datasets: BTreeMap::new(),
            data_preparation: None,
            code_source_id: None,
        };
        let mut fixture = Self {
            _root: root,
            config,
            document,
            config_file,
        };
        fixture.seal();
        fixture
    }
    fn seal(&mut self) {
        let bytes = launch::encode(&self.document).unwrap();
        self.config.local_binding.sha256 = format!("{:x}", Sha256::digest(&bytes));
        private_file(&self.config.manifest_path, &bytes);
        private_file(
            &self.config_file,
            &serde_json::to_vec(&self.config).unwrap(),
        );
    }
    fn initialize(&self) {
        let prepared = managed::initialize(&self.config).unwrap();
        assert_eq!(prepared.phase, Phase::Prepared);
        assert!(!prepared.safe_to_retry);
        assert!(prepared.receipt.is_none());
    }
    fn count(&self) -> usize {
        fs::read_to_string(self.config.workdir.join("executions"))
            .unwrap_or_default()
            .lines()
            .count()
    }
    fn cli(&self, action: Option<&str>) -> std::process::Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ml-exp-worker-rs"));
        command
            .env_clear()
            .args(["managed-launch", "--config"])
            .arg(&self.config_file);
        if let Some(action) = action {
            command.arg(action);
        }
        command.output().unwrap()
    }
}

/// A real native Rust training fixture, executed only as a sealed child.
#[test]
#[ignore = "subprocess fixture; run by the managed-launch acceptance tests"]
fn managed_child() {
    assert!(std::env::var_os("HOME").is_none());
    assert!(std::env::var_os("ML_EXPD_BOOTSTRAP_TOKEN").is_none());
    assert!(std::env::var_os("ML_EXPD_UPLOAD_TOKEN").is_none());
    assert_eq!(std::env::var("PROJECT_NAME").unwrap(), "demo");
    assert_eq!(std::env::var("RUN_ID").unwrap(), "train");
    assert_eq!(std::env::var("ATTEMPT_ID").unwrap(), "attempt-001");
    if let Ok(expected) = std::env::var("EXPECTED_CUDA") {
        assert_eq!(std::env::var("CUDA_VISIBLE_DEVICES").unwrap(), expected);
    }
    assert_eq!(
        std::env::var("FROZEN_PARAMETER").unwrap(),
        "scientific-value"
    );
    let output = PathBuf::from(std::env::var_os("OUTPUT_DIR").unwrap());
    let mut counter = OpenOptions::new()
        .create(true)
        .append(true)
        .open("executions")
        .unwrap();
    writeln!(counter, "one").unwrap();
    counter.sync_all().unwrap();
    fs::write(output.join("weights.bin"), b"synthetic model weights").unwrap();
    println!("SEALED_NATIVE_TRAINING=READY");
    match std::env::var("FIXTURE_MODE").unwrap().as_str() {
        "pause" => thread::sleep(Duration::from_millis(300)),
        "timeout" => thread::sleep(Duration::from_secs(30)),
        "fail" => std::process::exit(7),
        "block-receipt" => symlink(
            "outputs/weights.bin",
            output.parent().unwrap().join("managed-receipt.json"),
        )
        .unwrap(),
        "replace-lock" => {
            let lock = output.parent().unwrap().join(".managed-launch.lock");
            fs::remove_file(&lock).unwrap();
            private_file(&lock, b"replacement lock\n");
        }
        "complete" => {}
        mode @ ("flood" | "flood-and-kill-worker") => {
            let flood = vec![b'x'; 9 * 1024 * 1024];
            let mut out = std::io::stdout();
            out.write_all(&flood).unwrap();
            out.write_all(b"\nFLOOD_END\n").unwrap();
            out.flush().unwrap();
            let mut err = std::io::stderr();
            err.write_all(&flood).unwrap();
            err.write_all(b"\nFLOOD_END\n").unwrap();
            err.flush().unwrap();
            if mode == "flood-and-kill-worker" {
                let log = output.join("stderr.log");
                let started = Instant::now();
                while !fs::read(&log).unwrap().ends_with(b"FLOOD_END\n")
                    && started.elapsed() < Duration::from_secs(3)
                {
                    thread::sleep(Duration::from_millis(10));
                }
                // SAFETY: this sealed fixture's parent is the worker under test.
                unsafe { libc::kill(libc::getppid(), libc::SIGKILL) };
            }
        }
        mode => panic!("unknown synthetic fixture mode: {mode}"),
    }
}

#[test]
fn sealed_training_executes_once_with_explicit_environment_and_durable_receipt() {
    let fixture = Fixture::new("complete");
    assert!(managed::inspect(&fixture.config).is_err());
    assert!(!fixture.config.attempt_root.exists());
    fixture.initialize();
    assert!(managed::initialize(&fixture.config).is_err());
    let result = managed::run(&fixture.config, &AtomicBool::new(false)).unwrap();
    assert_eq!(result.phase, Phase::Finished);
    let receipt = result.receipt.unwrap();
    assert!(receipt.succeeded());
    assert_eq!(receipt.training, Training::Completed);
    assert!(
        serde_json::to_value(&receipt)
            .unwrap()
            .get("publication")
            .is_none()
    );
    assert!(!receipt.download_available);
    assert_eq!(receipt.identity.project, "demo");
    assert_eq!(receipt.identity.run_id, "train");
    assert_eq!(receipt.identity.attempt_id, "attempt-001");
    assert_eq!(fixture.count(), 1);
    for stream in ["stdout", "stderr"] {
        let actual = ml_exp_io::sha256_file(
            &fixture
                .config
                .attempt_root
                .join(format!("outputs/{stream}.log")),
        )
        .unwrap();
        let expected = if stream == "stdout" {
            receipt.process.stdout_sha256.as_ref()
        } else {
            receipt.process.stderr_sha256.as_ref()
        };
        assert_eq!(expected, Some(&actual));
    }
    // Retrieving after a lost successful response never starts training again.
    assert!(
        managed::run(&fixture.config, &AtomicBool::new(false))
            .unwrap()
            .receipt
            .unwrap()
            .succeeded()
    );
    assert_eq!(
        managed::inspect(&fixture.config).unwrap().phase,
        Phase::Finished
    );
    assert_eq!(fixture.count(), 1);
    let outward =
        fs::read_to_string(fixture.config.attempt_root.join("managed-receipt.json")).unwrap();
    assert!(!outward.contains("scientific-value"));
    assert!(!outward.contains(fixture.config.workdir.to_str().unwrap()));
}

/// Raw UTF-8 is the sealed form: only its exact bytes satisfy a binding.
#[test]
fn a_non_ascii_manifest_is_sealed_as_raw_utf8_and_only_those_bytes_bind() {
    let label = "基础\u{2028}模型😀";
    let argument = "--名称=模型😀";
    let root = "/srv/ml-expd-agreement";
    let document = json!({"contract":launch::CONTRACT,
        "identity":{"project":"demo","run_id":"train","attempt_id":"attempt-001"},
        "environment":{"OUTPUT_DIR":format!("{root}/outputs"),"LABEL":label},
        "argv":["python","训练.py",argument],"workdir":format!("{root}/代码"),"timeout_seconds":5});
    let bytes = launch::encode(&document).unwrap();
    let text = format!(
        r#"{{"argv":["python","训练.py","{argument}"],"contract":"launcher-manifest.v1","environment":{{"LABEL":"{label}","OUTPUT_DIR":"{root}/outputs"}},"identity":{{"attempt_id":"attempt-001","project":"demo","run_id":"train"}},"timeout_seconds":5,"workdir":"{root}/代码"}}"#
    );
    assert_eq!(std::str::from_utf8(&bytes).unwrap(), text);
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        sha256,
        "07fcd31bbe571ee13231732db9056fd547ed3c757cd182fab7e7285be844b6ae"
    );
    let binding = |sha256: String| launch::Binding {
        identity: launch::Identity {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
        },
        sha256,
    };
    assert_eq!(
        launch::verify_binding(&bytes, &binding(sha256))
            .unwrap()
            .environment["LABEL"],
        label
    );
    let mut escaped = String::new();
    for c in text.chars() {
        if c.is_ascii() {
            escaped.push(c);
        } else {
            for unit in c.encode_utf16(&mut [0; 2]).iter() {
                escaped.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    let escaped_sha256 = format!("{:x}", Sha256::digest(escaped.as_bytes()));
    assert!(launch::verify_binding(escaped.as_bytes(), &binding(escaped_sha256)).is_err());

    let mut fixture = Fixture::new("normal");
    fixture.document["environment"]["LABEL"] = json!(label);
    fixture.document["argv"]
        .as_array_mut()
        .unwrap()
        .push(json!(argument));
    fixture.seal();
    let sealed = fs::read(&fixture.config.manifest_path).unwrap();
    assert!(std::str::from_utf8(&sealed).unwrap().contains(label));
    fixture.initialize();
    assert_eq!(
        managed::inspect(&fixture.config).unwrap().manifest_sha256,
        format!("{:x}", Sha256::digest(&sealed))
    );
}

#[test]
fn real_process_exit_and_timeout_do_not_become_publication_success() {
    for (mode, training) in [("fail", Training::Failed), ("timeout", Training::TimedOut)] {
        let fixture = Fixture::new(mode);
        fixture.initialize();
        let started = Instant::now();
        let receipt = managed::run(&fixture.config, &AtomicBool::new(false))
            .unwrap()
            .receipt
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(6));
        assert_eq!(receipt.training, training);
        assert!(!receipt.succeeded());
        assert!(!receipt.download_available);
        if mode == "fail" {
            assert_eq!(receipt.process.exit_code, Some(7));
        } else {
            assert!(receipt.process.timed_out);
        }
        assert_eq!(fixture.count(), 1);
    }
}

#[test]
fn concurrent_launches_lost_responses_and_persisted_start_never_replay() {
    let fixture = Fixture::new("pause");
    fixture.initialize();
    thread::scope(|scope| {
        let first = scope.spawn(|| managed::run(&fixture.config, &AtomicBool::new(false)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while fixture.count() == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(fixture.count(), 1);
        assert!(matches!(
            managed::run(&fixture.config, &AtomicBool::new(false)),
            Err(Error::Busy)
        ));
        assert!(first.join().unwrap().unwrap().receipt.unwrap().succeeded());
    });
    let unstarted = Fixture::new("complete");
    unstarted.initialize();
    let lock = unstarted.config.attempt_root.join(".managed-launch.lock");
    let mut record: Value = serde_json::from_slice(&fs::read(&lock).unwrap()).unwrap();
    record["phase"] = json!("STARTED");
    let mut file = OpenOptions::new().append(true).open(&lock).unwrap();
    file.write_all(&serde_json::to_vec(&record).unwrap())
        .unwrap();
    file.write_all(b"\n").unwrap();
    file.sync_all().unwrap();
    assert_eq!(
        managed::inspect(&unstarted.config).unwrap().phase,
        Phase::Started
    );
    assert!(matches!(
        managed::run(&unstarted.config, &AtomicBool::new(false)),
        Err(Error::Uncertain)
    ));
    assert_eq!(unstarted.count(), 0);
}

#[test]
fn cancellation_before_start_preserves_prepared_state_without_spawning() {
    let fixture = Fixture::new("complete");
    fixture.initialize();
    assert!(matches!(
        managed::run(&fixture.config, &AtomicBool::new(true)),
        Err(Error::Cancelled)
    ));
    assert_eq!(
        managed::inspect(&fixture.config).unwrap().phase,
        Phase::Prepared
    );
    assert!(!fixture.config.attempt_root.join("outputs").exists());
    assert_eq!(fixture.count(), 0);
}

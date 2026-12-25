use super::*;
use serde_json::json;
use std::os::unix::fs::{MetadataExt, PermissionsExt};

fn context(root: &Path, attempt: &str) -> checkpoints::Context {
    checkpoints::Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: attempt.into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("sha256:{}", "c".repeat(64)),
        state_root: root
            .join(format!("demo/train/{attempt}/state"))
            .to_str()
            .unwrap()
            .into(),
    }
}

#[test]
fn a_restore_links_the_originals_sealed_file_and_then_finds_its_copy_ready() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let root = temp.path().join("runs");
    let original = root.join("demo/train/attempt-001/state/checkpoints/s1");
    std::fs::create_dir_all(&original).unwrap();
    std::fs::create_dir_all(root.join("demo/train/attempt-002/state")).unwrap();
    let bytes = b"weights".to_vec();
    std::fs::write(original.join("model.bin"), &bytes).unwrap();
    std::fs::set_permissions(
        original.join("model.bin"),
        std::fs::Permissions::from_mode(0o400),
    )
    .unwrap();
    let ready = json!({"step":1,"files":[{"path":"checkpoints/s1/model.bin","bytes":bytes.len(),
            "sha256":format!("{:x}", Sha256::digest(&bytes))}]});
    let document = checkpoints::register(
        &checkpoints::document(&context(&root, "attempt-001"), &ready).unwrap(),
        "2026-11-08T00:00:00Z",
    )
    .unwrap();
    let mut package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-002",
        workdir: temp.path().to_str().unwrap(),
        argv: &["/bin/true".into()],
        timeout_seconds: 60,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: ml_exp_core::cloud::launch::StorageLayout {
            mount: temp.path().into(),
            runs: root.clone(),
            datasets: temp.path().join("datasets"),
        },
        channel: ml_exp_core::cloud::exchange::Channel {
            url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-002".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    package.checkpoint_context = Some(context(&root, "attempt-002"));
    package.checkpoint_archive = true;
    package
        .attach(
            temp.path().join("datasets").to_str().unwrap(),
            Vec::new(),
            Some(document.clone()),
        )
        .unwrap();
    let hex = &document["checkpoint_id"].as_str().unwrap()["checkpoint.".len()..];
    let own = root.join(format!("demo/train/attempt-002/state/.restore/{hex}"));
    assert_eq!(
        package.manifest.environment["RESUME_DIR"],
        own.join("checkpoints/s1").to_str().unwrap()
    );
    restore(&package, &AtomicBool::new(false)).unwrap();
    let copy = own.join("checkpoints/s1/model.bin");
    assert_eq!(
        std::fs::metadata(&copy).unwrap().ino(),
        std::fs::metadata(original.join("model.bin")).unwrap().ino()
    );
    let (_, manifest) = checkpoints::validate_document(&document, None, None).unwrap();
    ml_exp_io::checkpoints::verify_sealed(&Directory::open(&own, false).unwrap(), &manifest)
        .unwrap();
    // Again, as after a restart: the sealed copy is found and nothing is fetched.
    restore(&package, &AtomicBool::new(false)).unwrap();
    // An Attempt frozen to read the original in place has nothing delivered.
    let mut in_place = package.clone();
    in_place.checkpoint_archive = false;
    in_place
        .attach(
            temp.path().join("datasets").to_str().unwrap(),
            Vec::new(),
            Some(document),
        )
        .unwrap();
    assert_eq!(
        in_place.manifest.environment["RESUME_DIR"],
        original.to_str().unwrap()
    );
    restore(&in_place, &AtomicBool::new(false)).unwrap();
}

#[test]
fn flexible_checkpoint_restore_copies_and_seals_relative_tree() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let root = temp.path().join("runs");
    let original_state = root.join("demo/train/attempt-001/state");
    std::fs::create_dir_all(original_state.join("work/train/checkpoints")).unwrap();
    std::fs::create_dir_all(root.join("demo/train/attempt-002/state")).unwrap();
    let pt_bytes = b"model-weights-1000".to_vec();
    let cfg_bytes = b"lr: 3e-4\n".to_vec();
    std::fs::write(
        original_state.join("work/train/checkpoints/step_0001000.pt"),
        &pt_bytes,
    )
    .unwrap();
    std::fs::write(original_state.join("work/train/config.yaml"), &cfg_bytes).unwrap();
    let ready = json!({
        "step": 1000,
        "files": [
            {"path": "work/train/checkpoints/step_0001000.pt", "bytes": pt_bytes.len(), "sha256": format!("{:x}", Sha256::digest(&pt_bytes))},
            {"path": "work/train/config.yaml", "bytes": cfg_bytes.len(), "sha256": format!("{:x}", Sha256::digest(&cfg_bytes))}
        ]
    });
    let document = checkpoints::register(
        &checkpoints::document(&context(&root, "attempt-001"), &ready).unwrap(),
        "2026-11-08T00:00:00Z",
    )
    .unwrap();
    let mut package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-002",
        workdir: temp.path().to_str().unwrap(),
        argv: &["/bin/true".into()],
        timeout_seconds: 60,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: ml_exp_core::cloud::launch::StorageLayout {
            mount: temp.path().into(),
            runs: root.clone(),
            datasets: temp.path().join("datasets"),
        },
        channel: ml_exp_core::cloud::exchange::Channel {
            url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-002".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    package.checkpoint_context = Some(context(&root, "attempt-002"));
    package.checkpoint_archive = true;
    package
        .attach(
            temp.path().join("datasets").to_str().unwrap(),
            Vec::new(),
            Some(document.clone()),
        )
        .unwrap();
    let hex = &document["checkpoint_id"].as_str().unwrap()["checkpoint.".len()..];
    let own = root.join(format!("demo/train/attempt-002/state/.restore/{hex}"));
    assert_eq!(
        package.manifest.environment["RESUME_DIR"],
        own.to_str().unwrap()
    );
    restore(&package, &AtomicBool::new(false)).unwrap();
    assert_eq!(
        std::fs::read(own.join("work/train/checkpoints/step_0001000.pt")).unwrap(),
        pt_bytes
    );
    assert_eq!(
        std::fs::read(own.join("work/train/config.yaml")).unwrap(),
        cfg_bytes
    );
    let (_, manifest) = checkpoints::validate_document(&document, None, None).unwrap();
    ml_exp_io::checkpoints::verify_sealed(&Directory::open(&own, false).unwrap(), &manifest)
        .unwrap();
}

/// A checkpoint whose trainer wrote on in its metrics file, and the snapshot of that file.
fn moved_on(root: &Path) -> Value {
    let state = root.join("demo/train/attempt-001/state");
    let snapshots = state.join(checkpoints::STAGING_DIRECTORY).join("step-7");
    for directory in [state.join("work"), snapshots.join("work")] {
        std::fs::create_dir_all(directory).unwrap();
    }
    std::fs::write(state.join("work/step_7.pt"), b"weights").unwrap();
    std::fs::write(state.join("work/metrics.jsonl"), b"{}\n{}\n").unwrap();
    std::fs::write(snapshots.join("work/metrics.jsonl"), b"{}\n").unwrap();
    let file = |path: &str, bytes: &[u8]| json!({"path":path,"bytes":bytes.len(),"sha256":format!("{:x}", Sha256::digest(bytes))});
    let ready = json!({"step":7,"files":[
        file("work/step_7.pt", b"weights"), file("work/metrics.jsonl", b"{}\n")]});
    checkpoints::register(
        &checkpoints::document(&context(root, "attempt-001"), &ready).unwrap(),
        "2026-12-25T00:00:00Z",
    )
    .unwrap()
}

fn restoring(temp: &Path, attempt: &str, archive: bool, document: &Value) -> Package {
    let root = temp.join("runs");
    let command = r#"cat "$RESUME_DIR/work/metrics.jsonl" > "$OUTPUT_DIR/metrics"
        printf %s "$RESUME_DIR" > "$OUTPUT_DIR/resume""#;
    let mut package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt,
        workdir: temp.to_str().unwrap(),
        argv: &["/bin/sh".into(), "-c".into(), command.into()],
        timeout_seconds: 60,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: ml_exp_core::cloud::launch::StorageLayout {
            mount: temp.into(),
            runs: root.clone(),
            datasets: temp.join("datasets"),
        },
        channel: ml_exp_core::cloud::exchange::Channel {
            url: format!("https://127.0.0.1:1/api/worker-exchange/demo/train/{attempt}"),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    package.checkpoint_context = Some(context(&root, attempt));
    package.checkpoint_archive = archive;
    package
        .attach(
            temp.join("datasets").to_str().unwrap(),
            Vec::new(),
            Some(document.clone()),
        )
        .unwrap();
    package
}

#[test]
fn a_restore_takes_the_snapshot_of_a_file_that_changed_since() {
    let temp = tempfile::tempdir().unwrap();
    let document = moved_on(&temp.path().join("runs"));
    let package = restoring(temp.path(), "attempt-002", true, &document);
    std::fs::create_dir_all(package.config.attempt_root.join("state")).unwrap();
    restore(&package, &AtomicBool::new(false)).unwrap();
    let own = Path::new(&package.manifest.environment["RESUME_DIR"]);
    assert_eq!(
        std::fs::read(own.join("work/metrics.jsonl")).unwrap(),
        b"{}\n"
    );
    let (_, manifest) = checkpoints::validate_document(&document, None, None).unwrap();
    ml_exp_io::checkpoints::verify_sealed(&Directory::open(own, false).unwrap(), &manifest)
        .unwrap();
}

/// Without a copy in the object store the frozen `RESUME_DIR` is the directory in which the
/// trainer went on writing.
#[test]
fn a_start_in_place_reads_a_verified_copy_and_never_other_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("runs");
    let document = moved_on(&root);
    let original = root.join("demo/train/attempt-001/state");
    let start = |attempt: &str| {
        let package = restoring(temp.path(), attempt, false, &document);
        assert_eq!(
            package.manifest.environment["RESUME_DIR"],
            original.to_str().unwrap()
        );
        let ended = crate::cloud::run(
            &package,
            &std::collections::BTreeMap::new(),
            &AtomicBool::new(false),
        );
        (package.config, ended)
    };
    let (config, ended) = start("attempt-002");
    assert!(ended.unwrap().succeeded());
    let output = config.output_path();
    assert_eq!(std::fs::read(output.join("metrics")).unwrap(), b"{}\n");
    let resumed = std::fs::read_to_string(output.join("resume")).unwrap();
    assert!(
        resumed.starts_with(config.attempt_root.join("state").to_str().unwrap()),
        "{resumed}"
    );
    assert!(!Path::new(&resumed).exists());

    std::fs::remove_dir_all(original.join(checkpoints::STAGING_DIRECTORY)).unwrap();
    let (config, ended) = start("attempt-003");
    assert!(matches!(
        ended,
        Err(Error::CheckpointRestore {
            code: "ORIGINAL_UNAVAILABLE"
        })
    ));
    assert!(!config.output_path().exists());
}

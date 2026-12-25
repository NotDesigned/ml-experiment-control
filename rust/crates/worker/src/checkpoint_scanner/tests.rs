use super::*;
use std::os::unix::fs::PermissionsExt;

#[test]
fn glob_matches_wildcards_and_double_star() {
    assert!(glob_matches(
        "work/train/checkpoints/step_*.pt",
        "work/train/checkpoints/step_0010000.pt"
    ));
    assert!(!glob_matches(
        "work/train/checkpoints/step_*.pt",
        "work/train/checkpoints/latest.txt"
    ));
    assert!(glob_matches("**/step_*.pt", "a/b/c/step_100.pt"));
    assert!(glob_matches("**/step_*.pt", "step_100.pt"));
    assert!(glob_matches("ckpt_?.bin", "ckpt_1.bin"));
    assert!(!glob_matches("ckpt_?.bin", "ckpt_12.bin"));
}

#[test]
fn infers_step_from_common_checkpoint_names() {
    assert_eq!(
        infer_step("work/train/checkpoints/step_0010000.pt", 1),
        10000
    );
    assert_eq!(infer_step("checkpoints/step-42/model.pt", 1), 1);
    assert_eq!(infer_step("work/ckpt_step-500.safetensors", 1), 500);
    assert_eq!(infer_step("work/model_0008000.pt", 1), 8000);
    assert_eq!(infer_step("work/final.pt", 7), 7);
}

#[test]
fn sidecar_discovers_checkpoint_stages_companions_and_survives_companion_mutation() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let ckpt_dir = temp.path().join("work/train/checkpoints");
    fs::create_dir_all(&ckpt_dir).unwrap();
    fs::write(ckpt_dir.join("step_0001000.pt"), b"weights-1000").unwrap();
    fs::write(ckpt_dir.join("step_0002000.pt.tmp"), b"in-progress").unwrap();
    fs::write(ckpt_dir.join("latest.txt"), b"step_0001000.pt\n").unwrap();
    fs::write(temp.path().join("work/train/config.yaml"), b"lr: 3e-4\n").unwrap();
    fs::write(
        temp.path().join("work/train/metrics.jsonl"),
        b"{\"step\":1000,\"loss\":2.9}\n",
    )
    .unwrap();

    let mut scanner = Scanner::new(Duration::ZERO);
    assert!(scanner.poll(temp.path(), Some("work/train/checkpoints/step_*.pt"), false));
    let ready_bytes = fs::read(temp.path().join("checkpoint.ready.json")).unwrap();
    let ready: serde_json::Value = serde_json::from_slice(&ready_bytes).unwrap();
    let manifest = checkpoints::manifest(&ready).unwrap();
    assert_eq!(manifest.step, 1000);
    assert!(!manifest.is_legacy());
    let paths: Vec<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "work/train/checkpoints/latest.txt",
            "work/train/checkpoints/step_0001000.pt",
            "work/train/config.yaml",
            "work/train/metrics.jsonl",
        ]
    );

    // Training continues appending metrics.jsonl and overwriting latest.txt!
    // Staged snapshots ensure `ml_exp_io::checkpoints::verify` STILL passes!
    fs::write(ckpt_dir.join("latest.txt"), b"step_0002000.pt\n").unwrap();
    fs::write(
        temp.path().join("work/train/metrics.jsonl"),
        b"{\"step\":1000,\"loss\":2.9}\n{\"step\":1010,\"loss\":2.8}\n",
    )
    .unwrap();
    let state_root = Directory::open(temp.path(), false).unwrap();
    ml_exp_io::checkpoints::verify(&state_root, &manifest, true).unwrap();

    // Training files remain writable (never chmod 0400/0500 in place).
    assert_ne!(
        fs::metadata(&ckpt_dir).unwrap().permissions().mode() & 0o200,
        0
    );
    // Polling again with no new file does not republish.
    assert!(!scanner.poll(temp.path(), Some("work/train/checkpoints/step_*.pt"), false));
}

/// The last scan starts without memory. It must name the registered step as it was, and
/// leave the snapshot that the upload still needs.
#[test]
fn a_new_scan_after_the_metrics_grew_finds_the_same_checkpoint() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let work = temp.path().join("work");
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("step_7.pt"), b"weights").unwrap();
    fs::write(work.join("metrics.jsonl"), b"{}\n").unwrap();
    let scan = || {
        assert!(Scanner::new(Duration::ZERO).poll(temp.path(), Some("work/step_*.pt"), true));
        fs::read(temp.path().join("checkpoint.ready.json")).unwrap()
    };
    let first = scan();
    fs::write(work.join("metrics.jsonl"), b"{}\n{}\n{}\n").unwrap();
    assert_eq!(scan(), first);
    fs::write(work.join("step_7.pt"), b"other weights").unwrap();
    assert_ne!(scan(), first);
}

#[test]
fn async_queue_registers_checkpoint_off_thread() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let ckpt_dir = temp.path().join("work/train/checkpoints");
    fs::create_dir_all(&ckpt_dir).unwrap();
    fs::write(ckpt_dir.join("step_0005000.pt"), b"weights-5000").unwrap();
    fs::write(ckpt_dir.join("latest.txt"), b"step_0005000.pt\n").unwrap();

    enqueue_async(
        temp.path(),
        &RegisterRequest {
            step: 5000,
            paths: vec!["work/train/checkpoints/step_0005000.pt".into()],
            include_companions: true,
        },
    )
    .unwrap();

    let mut scanner = Scanner::new(Duration::ZERO);
    assert!(scanner.poll(temp.path(), None, false));
    let ready: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.path().join("checkpoint.ready.json")).unwrap())
            .unwrap();
    let manifest = checkpoints::manifest(&ready).unwrap();
    assert_eq!(manifest.step, 5000);
    assert_eq!(manifest.files.len(), 2);
}

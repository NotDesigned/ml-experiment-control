use super::*;
#[test]
fn bootstrap_executes_once_and_preserves_complete_state_across_restarts() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("runs");
    let workdir = temp.path().join("code");
    std::fs::create_dir(&root).unwrap();
    std::fs::create_dir(&workdir).unwrap();
    let storage = ml_exp_core::cloud::launch::StorageLayout {
        mount: temp.path().into(),
        runs: root.clone(),
        datasets: temp.path().join("datasets"),
    };
    let argv=vec!["/bin/sh".into(),"-c".into(),r#"test -z "$METRICS_PATH" && test -f "$PYTHONPATH/ml_exp.py" && printf once >> "$STATE_DIR/count" && printf '{"ml_exp":1,"name":"loss","value":1,"unit":"nats/token","step":1}\n' > "$ML_EXP_METRICS_FILE""#.into()];
    let package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: workdir.to_str().unwrap(),
        argv: &argv,
        timeout_seconds: 3,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage,
        // Nothing listens here, so delivery defers without leaving this host.
        channel: ml_exp_core::cloud::exchange::Channel {
            url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    let receipt = run(&package, &BTreeMap::new(), &AtomicBool::new(false)).unwrap();
    assert_eq!(
        receipt.receipt.as_ref().unwrap().training,
        ml_exp_core::managed::evidence::Training::Completed
    );
    assert_eq!(
        run(&package, &BTreeMap::new(), &AtomicBool::new(false)).unwrap(),
        receipt
    );
    assert_eq!(
        std::fs::read(package.config.attempt_root.join("state/count")).unwrap(),
        b"once"
    );
    assert!(package.config.output_path().join("metrics.jsonl").is_file());
    let mut changed = package.clone();
    changed.manifest.argv = vec!["/bin/false".into()];
    assert!(prepare(&changed, &BTreeMap::new()).is_err());
    let ledger = package.config.attempt_root.join(".managed-launch.lock");
    let original = std::fs::read(&ledger).unwrap();
    let first_end = original.iter().position(|b| *b == b'\n').unwrap();
    let rest = &original[first_end + 1..];
    let second_end = rest.iter().position(|b| *b == b'\n').unwrap() + first_end + 2;
    std::fs::write(&ledger, &original[..second_end]).unwrap();
    assert!(run(&package, &BTreeMap::new(), &AtomicBool::new(false)).is_err());
    assert_eq!(
        std::fs::read(package.config.attempt_root.join("state/count")).unwrap(),
        b"once"
    );
}

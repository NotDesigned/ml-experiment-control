//! Launches from delivered code.
use super::*;

#[test]
fn the_real_launch_starts_in_the_delivered_tree_with_its_environment() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("runs");
    fs::create_dir(&root).unwrap();
    let (manifest, content) = train();
    let workdir = root.join("demo/train/attempt-001/code");
    let argv = vec![
        "/bin/sh".into(),
        "-c".into(),
        "pwd > \"$STATE_DIR/pwd\"; printf %s \"$SOURCE_DIR\" > \"$STATE_DIR/source\"; \
             printf %s \"$PYTHONDONTWRITEBYTECODE\" > \"$STATE_DIR/bytecode\"; \
             cat train.py > \"$STATE_DIR/code\""
            .into(),
    ];
    let mut package = launch::compile(launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: workdir.to_str().unwrap(),
        argv: &argv,
        timeout_seconds: 30,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: StorageLayout {
            mount: temp.path().into(),
            runs: root.clone(),
            datasets: temp.path().join("datasets"),
        },
        channel: Channel {
            url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    package.code_source_id = Some(manifest.source_id.clone());
    package.manifest.environment.extend([
        (
            "SOURCE_DIR".to_owned(),
            workdir.to_str().unwrap().to_owned(),
        ),
        ("PYTHONDONTWRITEBYTECODE".to_owned(), "1".to_owned()),
    ]);
    package
        .attach(
            temp.path().join("datasets").to_str().unwrap(),
            Vec::new(),
            None,
        )
        .unwrap();
    // The working directory cannot exist yet: it is inside the Attempt root.
    crate::cloud::prepare(&package, &BTreeMap::new()).unwrap();
    assert!(!workdir.exists());
    let cancelled = AtomicBool::new(false);
    assert!(crate::managed::run(&package.config, &AtomicBool::new(true)).is_err());
    // Without its code the launch fails before it records a start, and can go on.
    assert!(crate::managed::run(&package.config, &cancelled).is_err());
    assert_eq!(
        crate::managed::inspect(&package.config).unwrap().phase,
        crate::managed::Phase::Prepared
    );
    // A second worker cannot begin to deliver while the launch lock is held.
    {
        let _first = crate::managed::hold_unstarted(&package.config).unwrap();
        assert!(matches!(deliver(&package, &cancelled), Err(Error::Busy)));
    }
    let (url, thread) = server(vec![
        (200, serde_json::to_vec(&manifest).unwrap()),
        (200, content),
    ]);
    deliver_with(&url, &package.config.attempt_root, &manifest.source_id).unwrap();
    thread.join().unwrap();
    // The start refuses a tree that no longer matches what was published, and a
    // refusal leaves the Attempt able to go on.
    let marker = package.config.attempt_root.join(MANIFEST);
    let hidden = marker.with_extension("hidden");
    fs::rename(&marker, &hidden).unwrap();
    let refused = message(crate::managed::run(&package.config, &cancelled).unwrap_err());
    assert!(refused.contains("no published listing"), "{refused}");
    fs::rename(&hidden, &marker).unwrap();
    let file = workdir.join("train.py");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&file, b"short").unwrap();
    let refused = message(crate::managed::run(&package.config, &cancelled).unwrap_err());
    assert!(refused.contains("code file train.py"), "{refused}");
    fs::write(&file, b"print('one')\n").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o400)).unwrap();
    let receipt = crate::managed::run(&package.config, &cancelled).unwrap();
    assert_eq!(
        receipt.receipt.as_ref().unwrap().training,
        ml_exp_core::managed::evidence::Training::Completed
    );
    let state = package.config.attempt_root.join("state");
    let read = |name: &str| fs::read_to_string(state.join(name)).unwrap();
    assert_eq!(read("pwd").trim_end(), workdir.to_str().unwrap());
    assert_eq!(read("source"), workdir.to_str().unwrap());
    assert_eq!(read("bytecode"), "1");
    assert_eq!(read("code"), "print('one')\n");
}

#[test]
fn a_file_is_read_from_the_code_before_its_delivery() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("runs");
    let (manifest, content) = source(&[
        ("a.py", &b"1\n"[..], false),
        ("requirements-agent.txt", &b"einops\n"[..], false),
        ("train.py", &b"2\n"[..], false),
    ]);
    let mut package = launch::compile(launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: "/workspace",
        argv: &["/bin/true".into()],
        timeout_seconds: 30,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: StorageLayout {
            mount: temp.path().into(),
            runs: root.clone(),
            datasets: temp.path().join("datasets"),
        },
        channel: Channel {
            url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    package.code_source_id = Some(manifest.source_id.clone());
    let listing = serde_json::to_vec(&manifest).unwrap();
    let mut changed = content.clone();
    changed["1\n".len()] ^= 1;
    let mut read = |content: Vec<u8>| {
        let (url, thread) = server(vec![(200, listing.clone()), (200, content)]);
        package.channel = Channel {
            url,
            token: "fixture-token".into(),
        };
        let path = "requirements-agent.txt";
        let read = read_package_code_file(&package, path, 1024, &AtomicBool::new(false));
        assert_eq!(thread.join().unwrap(), ["/code", "/code-content"]);
        read
    };
    assert_eq!(read(content).unwrap().unwrap(), b"einops\n");
    let refused = message(read(changed).unwrap_err());
    assert!(refused.contains("SHA-256 mismatch"), "{refused}");
}

#[test]
fn delivered_code_with_datasets_and_mounted_runs_links_inputs_after_verification() {
    use ml_exp_core::{
        artifacts::FileReceipt,
        datasets::{self, Definition, Mount, Receipt},
        slurm::helper::{self, Target},
    };
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("runs");
    let data_root = temp.path().join("datasets");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&data_root).unwrap();

    let shard_bytes = b"toks";
    let shard_sha = helper::sha256_bytes(shard_bytes)[7..].to_owned();
    let definition = Definition {
        sha256: "e".repeat(64),
        archive_bytes: shard_bytes.len() as u64,
        files: vec![FileReceipt {
            path: "shard.txt".into(),
            bytes: shard_bytes.len() as u64,
            sha256: shard_sha,
        }],
    };
    let asset_id = definition.asset_id();
    let tree_path = data_root.join(format!("demo/{asset_id}/tree"));
    fs::create_dir_all(&tree_path).unwrap();
    let shard_file = tree_path.join("shard.txt");
    fs::write(&shard_file, shard_bytes).unwrap();
    fs::set_permissions(&shard_file, fs::Permissions::from_mode(0o400)).unwrap();
    let tree_dir = ml_exp_io::directory::Directory::open(&tree_path, false).unwrap();
    ml_exp_io::datasets::seal(&tree_dir).unwrap();

    let mr_target = temp.path().join("upstream_state");
    fs::create_dir_all(&mr_target).unwrap();
    fs::write(mr_target.join("ckpt.txt"), b"weights").unwrap();

    let (manifest, content) = train();
    let (url, thread) = server(vec![
        (200, serde_json::to_vec(&manifest).unwrap()),
        (200, content),
    ]);
    let workdir = root.join("demo/train/attempt-001/code");
    let argv = vec![
        "/bin/sh".into(),
        "-c".into(),
        "cat train.py > \"$STATE_DIR/code\"; \
             cat data/fineweb/shard.txt > \"$STATE_DIR/ds\"; \
             cat mounted_runs/base/ckpt.txt > \"$STATE_DIR/mr\""
            .into(),
    ];
    let mut package = launch::compile(launch::Input {
        root: root.to_str().unwrap(),
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: workdir.to_str().unwrap(),
        argv: &argv,
        timeout_seconds: 30,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: StorageLayout {
            mount: temp.path().into(),
            runs: root.clone(),
            datasets: data_root.clone(),
        },
        channel: Channel {
            url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    package.code_source_id = Some(manifest.source_id.clone());
    package.manifest.environment.extend([
        (
            "SOURCE_DIR".to_owned(),
            workdir.to_str().unwrap().to_owned(),
        ),
        ("PYTHONDONTWRITEBYTECODE".to_owned(), "1".to_owned()),
        (
            "MOUNTED_RUNS_JSON".to_owned(),
            serde_json::json!({"base": mr_target.to_str().unwrap()}).to_string(),
        ),
    ]);
    let target = Target {
        backend_id: "pai-h200".into(),
        profile_sha256: format!("sha256:{}", "c".repeat(64)),
        storage_scope: format!("sha256:{}", "d".repeat(64)),
    };
    package
        .attach(
            data_root.to_str().unwrap(),
            vec![Mount {
                name: "fineweb".into(),
                receipt: Receipt {
                    contract: datasets::CONTRACT.into(),
                    project: "demo".into(),
                    target,
                    asset_id,
                    root: tree_path.to_str().unwrap().into(),
                    definition,
                },
            }],
            None,
        )
        .unwrap();

    crate::cloud::prepare(&package, &BTreeMap::new()).unwrap();
    deliver_with(&url, &package.config.attempt_root, &manifest.source_id).unwrap();
    thread.join().unwrap();
    let receipt = crate::cloud::run(&package, &BTreeMap::new(), &AtomicBool::new(false)).unwrap();
    assert_eq!(
        receipt.receipt.as_ref().unwrap().training,
        ml_exp_core::managed::evidence::Training::Completed
    );
    let state = package.config.attempt_root.join("state");
    assert_eq!(
        fs::read_to_string(state.join("code")).unwrap(),
        "print('one')\n"
    );
    assert_eq!(fs::read_to_string(state.join("ds")).unwrap(), "toks");
    assert_eq!(fs::read_to_string(state.join("mr")).unwrap(), "weights");
    assert_eq!(
        fs::metadata(&workdir).unwrap().permissions().mode() & 0o222,
        0
    );
}

#[test]
fn identical_code_hash_reuses_hardlink_cache_without_redownload() {
    use std::os::unix::fs::MetadataExt;
    let temp = tempfile::tempdir().unwrap();
    let run_root = temp.path().join("runs");
    let a1 = run_root.join("demo/run-a/attempt-001");
    let a2 = run_root.join("demo/run-b/attempt-001");
    for d in [&a1, &a2] {
        fs::create_dir_all(d).unwrap();
        fs::set_permissions(d, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let (manifest, content) = source(&[("sub/train.py", b"print('cached')\n", false)]);
    let (url, thread) = server(vec![
        (200, serde_json::to_vec(&manifest).unwrap()),
        (200, content),
    ]);
    deliver_with(&url, &a1, &manifest.source_id).unwrap();
    thread.join().unwrap();

    // Second run with the exact same source_id hits `.code-cache` even with a dead URL!
    deliver_with("http://127.0.0.1:1/dead", &a2, &manifest.source_id).unwrap();
    let f1 = a1.join("code/sub/train.py");
    let f2 = a2.join("code/sub/train.py");
    assert_eq!(fs::read(&f2).unwrap(), b"print('cached')\n");
    assert_eq!(
        fs::metadata(&f1).unwrap().ino(),
        fs::metadata(&f2).unwrap().ino()
    );
}

use super::*;

#[test]
fn shared_code_mounts_are_private_to_each_attempt() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().canonicalize().unwrap();
    let source = base.join("code");
    let tree = Directory::open(&source, true).unwrap();
    tree.publish_new(OsStr::new("model.py"), b"model").unwrap();
    tree.source_mode(true).unwrap();
    for id in ["attempt-001", "attempt-002"] {
        let attempt = base.join(id).join("worker");
        let root = Directory::open(&attempt, true).unwrap();
        let state = base
            .join("training")
            .join("attempts")
            .join(id)
            .join("state");
        let checkpoints = state.join("outputs/full/checkpoints");
        let config: Config = serde_json::from_value(serde_json::json!({
            "manifest_path": attempt.join(MANIFEST),
            "attempt_root": attempt,
            "workdir": source,
            "maximum_timeout_seconds": 60,
            "local_binding": {
                "identity": {"project":"demo","run_id":"training","attempt_id":id},
                "sha256": "a".repeat(64),
            },
            "code_source_id": format!("source.{}", sha(b"model")),
        }))
        .unwrap();
        let lock = root
            .lock(
                OsStr::new(LOCK),
                LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut held = Held {
            file: lock.try_clone().unwrap(),
            _lock: Some(lock),
            binding: config.digest().unwrap(),
            root,
        };
        held.append(Phase::Prepared, None, None).unwrap();
        let env = BTreeMap::from([(
            "MOUNTED_RUNS_JSON".into(),
            serde_json::json!({"state": state}).to_string(),
        )]);
        let invalid = serde_json::json!({"../escape": state}).to_string();
        assert!(start_config(&held, &config, &env, &env, None).is_err());
        assert_eq!(held.state().unwrap().phase, Phase::Prepared);
        Directory::open(&checkpoints, true).unwrap();
        assert!(check_workspace(&held.root, &source, &invalid).is_err());
        let conflict = base.join(id).join("other-code");
        Directory::open(&conflict.join("mounted_runs"), true).unwrap();
        let conflicting = Config {
            workdir: conflict,
            ..config.clone()
        };
        assert!(matches!(
            start_config(&held, &conflicting, &env, &env, None),
            Err(Error::Binding)
        ));
        assert_eq!(held.state().unwrap().phase, Phase::Prepared);
        assert!(!held.root.entry_exists(OsStr::new("workspace")).unwrap());
        let duplicate = check_workspace(&held.root, &source, &env["MOUNTED_RUNS_JSON"]).unwrap();
        let launch = start_config(&held, &config, &env, &env, None).unwrap();
        assert_eq!(held.state().unwrap().phase, Phase::Started);
        assert_eq!(
            held.state().unwrap().binding_sha256,
            config.digest().unwrap()
        );
        assert_eq!(config.workdir, source);
        let cwd = launch.workdir.clone();
        assert_eq!(cwd, attempt.join("workspace"));
        assert_eq!(
            cwd.join("mounted_runs/state/outputs/full/checkpoints")
                .canonicalize()
                .unwrap(),
            checkpoints
        );
        assert_eq!(
            cwd.join("model.py").canonicalize().unwrap(),
            source.join("model.py")
        );
        assert!(!tree.entry_exists(OsStr::new("mounted_runs")).unwrap());
        assert_eq!(tree.mode().unwrap() & 0o222, 0);
        assert!(mounted_workspace(&held.root, &attempt, &source, duplicate).is_err());
        for dir in [cwd.join("mounted_runs"), cwd] {
            Directory::open(&dir, false)
                .unwrap()
                .source_mode(false)
                .unwrap();
        }
    }
    tree.source_mode(false).unwrap();
}

#[test]
fn virtual_env_and_path_prepend_preserve_host_path_with_user_entries_first() {
    let mut env = BTreeMap::from([
        ("PATH".into(), "/usr/local/cuda/bin:/usr/bin:/bin".into()),
        (
            "ML_EXP_PATH_PREPEND".into(),
            "/opt/venv/bin:/custom/bin".into(),
        ),
        ("CONDA_PREFIX".into(), "/home/u/miniconda3/envs/base".into()),
        ("VIRTUAL_ENV".into(), "/home/u/work/R-GDN/.venv".into()),
    ]);
    normalize_runtime_path(&mut env, true);
    assert_eq!(
        env["PATH"],
        "/opt/venv/bin:/custom/bin:/home/u/work/R-GDN/.venv/bin:/home/u/miniconda3/envs/base/bin:/usr/local/cuda/bin:/usr/bin:/bin"
    );
}

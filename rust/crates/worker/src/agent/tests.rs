use super::*;

#[test]
fn remote_upgrade_waits_for_idle_and_never_exits_as_a_local_drain() {
    assert_eq!(drain_action(1, false, false, true), DrainAction::Wait);
    assert_eq!(drain_action(0, false, false, true), DrainAction::Upgrade);
    assert_eq!(drain_action(0, false, false, false), DrainAction::Wait);
    assert_eq!(drain_action(0, true, true, true), DrainAction::Reexec);
    assert_eq!(drain_action(0, true, false, false), DrainAction::Exit);
}

#[test]
fn parses_nvidia_smi_csv_rows() {
    let sample = "\
0, GPU-1111, NVIDIA A100-SXM4-40GB, 40960, 512, 40448, 0\n\
1, GPU-2222, NVIDIA GeForce RTX 5090, 32768, 12400, 20368, 78\n";
    let gpus = parse_nvidia_smi_csv(sample);
    assert_eq!(gpus.len(), 2);
    assert_eq!(gpus[0].index, 0);
    assert_eq!(gpus[0].name, "NVIDIA A100-SXM4-40GB");
    assert_eq!(gpus[0].memory_used_mb, 512);
    assert_eq!(gpus[1].index, 1);
    assert_eq!(gpus[1].memory_used_mb, 12400);
    assert_eq!(gpus[1].utilization_pct, Some(78));
}

#[test]
fn runtime_env_overlay_detects_conda_and_venv() {
    let tmp = tempfile::tempdir().unwrap();
    let conda = tmp.path().join("pt26");
    fs::create_dir_all(conda.join("bin")).unwrap();
    fs::create_dir_all(conda.join("conda-meta")).unwrap();
    let py = conda.join("bin/python");
    let env = runtime_env_overlay(&py, "/usr/bin");
    assert_eq!(env["CONDA_PREFIX"], conda.to_string_lossy());
    assert_eq!(env["CONDA_DEFAULT_ENV"], "pt26");
    assert!(env["PATH"].starts_with(&format!("{}:", conda.join("bin").display())));

    let venv = tmp.path().join("myvenv");
    fs::create_dir_all(venv.join("bin")).unwrap();
    fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
    let env2 = runtime_env_overlay(
        &venv.join("bin/python"),
        &format!("/usr/bin:{}", venv.join("bin").display()),
    );
    assert_eq!(env2["VIRTUAL_ENV"], venv.to_string_lossy());
    assert_eq!(
        env2["PATH"],
        format!("{}:/usr/bin", venv.join("bin").display())
    );
}

#[test]
fn validates_server_url_schemes() {
    assert!(validate_server_url("https://ml-exp.adscn.dev/", false).is_ok());
    assert!(validate_server_url("http://127.0.0.1:18765", false).is_ok());
    assert!(validate_server_url("http://example.com:18765", false).is_err());
    assert!(validate_server_url("http://example.com:18765", true).is_ok());
}

#[test]
fn normalizes_tpu_pci_and_hint_models() {
    assert_eq!(tpu_pci_device_info("0x006f"), ("Google TPU v6e1", 32_768));
    assert_eq!(tpu_pci_device_info("0x0063"), ("Google TPU v5e1", 16_384));
    assert_eq!(
        normalize_tpu_model(Some("v5e1"), None),
        ("Google TPU v5e1".into(), 16_384)
    );
    assert_eq!(
        normalize_tpu_model(Some("v6e-1"), None),
        ("Google TPU v6e1".into(), 32_768)
    );
    assert_eq!(
        normalize_tpu_model(Some("v5litepod-1"), None),
        ("Google TPU v5e1".into(), 16_384)
    );
}

#[test]
fn vram_guard_and_persistent_gc_policies_work() {
    let g = GpuSample {
        index: 0,
        uuid: "GPU-1".into(),
        name: "NVIDIA GeForce RTX 5090".into(),
        memory_total_mb: 32_768,
        memory_used_mb: 2_500,
        memory_free_mb: 30_268,
        utilization_pct: Some(5),
    };
    assert!(gpu_is_externally_busy(&g, 1024, None));
    assert!(!gpu_is_externally_busy(&g, 1024, Some(16_384)));
    let busy = GpuSample {
        memory_used_mb: 22_768,
        memory_free_mb: 10_000,
        ..g
    };
    assert!(gpu_is_externally_busy(&busy, 1024, Some(16_384)));

    assert_eq!(parse_human_duration_secs("30m").unwrap(), 1800);
    assert_eq!(parse_human_duration_secs("48h").unwrap(), 48 * 3600);
    assert_eq!(parse_human_duration_secs("7d").unwrap(), 7 * 86_400);

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let a1 = root.join("runs/proj/r1/attempt-001");
    let a2 = root.join("runs/proj/r2/attempt-001");
    let active = root.join("runs/proj/r3/attempt-001");
    let cache = root.join("runs/.code-cache/source.abc");
    for d in [&a1, &a2, &active, &cache] {
        fs::create_dir_all(d).unwrap();
        fs::write(d.join("blob.bin"), vec![0u8; 4096]).unwrap();
    }
    let mut active_set = BTreeSet::new();
    active_set.insert(PathBuf::from("proj/r3/attempt-001"));
    let policy = GcPolicy {
        min_free_bytes: 0,
        max_work_bytes: Some(5000),
        max_age_secs: None,
        grace_secs: 0,
    };
    gc_completed_runs(root, &policy, &active_set);
    assert!(active.exists());
    assert!(cache.exists());
    assert_eq!(usize::from(a1.exists()) + usize::from(a2.exists()), 1);
}

fn running_job() -> RunningJob {
    RunningJob {
        job_id: "job".into(),
        lease_id: "lease".into(),
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        pid: 0,
        assigned_gpus: Vec::new(),
        cpus: 1,
        memory_gb: 1,
        drain_grace_secs: 180,
        state: AgentJobState::Running,
        cancel_requested: true,
        cancel_sent_at: Some(Instant::now()),
        drain_requested: false,
        drain_sent_at: None,
    }
}

#[test]
fn a_stopped_job_whose_training_has_ended_gets_time_to_deliver_its_checkpoint() {
    use ml_exp_core::cloud::{exchange, launch};
    let work = tempfile::tempdir().unwrap();
    let root = work.path().to_str().unwrap();
    // The place of the receipt is what the launch package says, as on a real agent.
    let package = launch::compile(launch::Input {
        root: &format!("{root}/runs"),
        project: "demo",
        run: "train",
        attempt: "attempt-001",
        workdir: "/workspace",
        argv: &["/bin/true".into()],
        timeout_seconds: 60,
        worker_sha256: &format!("sha256:{}", "a".repeat(64)),
        storage: launch::StorageLayout {
            mount: root.into(),
            runs: format!("{root}/runs").into(),
            datasets: format!("{root}/datasets").into(),
        },
        channel: exchange::Channel {
            url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        },
    })
    .unwrap();
    let job = running_job();
    assert_eq!(stop_grace(work.path(), &job), Duration::from_secs(15));
    let attempt = &package.config.attempt_root;
    fs::create_dir_all(attempt).unwrap();
    fs::write(attempt.join(crate::managed::RECEIPT), b"{}").unwrap();
    assert!(stop_grace(work.path(), &job) >= Duration::from_secs(600));
}

#[test]
fn a_rented_agent_waits_for_a_delivery_and_ends_with_the_last_job() {
    let work = tempfile::tempdir().unwrap();
    let job = running_job();
    let shared = Mutex::new(SharedState {
        session_id: "session".into(),
        executor_id: "colab".into(),
        heartbeat_interval_secs: 15,
        running: BTreeMap::from([(job.job_id.clone(), job)]),
        local_draining: false,
        server_draining: false,
        reexec_on_drain: false,
        upgrade_pending: false,
        need_reregister: false,
        fatal_disconnect: false,
        last_activity: Instant::now(),
        completed_jobs: 0,
    });
    thread::scope(|scope| {
        let waiting = scope.spawn(|| stop_children(&shared, work.path(), true));
        thread::sleep(Duration::from_millis(50));
        assert!(!waiting.is_finished());
        shared.lock().unwrap().running.clear();
        waiting.join().unwrap();
    });
}

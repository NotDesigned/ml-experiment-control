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

/// What the agent keeps after its registration.
pub(super) fn shared_state() -> Arc<Mutex<SharedState>> {
    Arc::new(Mutex::new(SharedState::new(RegisterResponse {
        session_id: "session".into(),
        executor_id: "colab".into(),
        heartbeat_interval_secs: 15,
        lease_ttl_secs: 120,
        expected_worker_sha256: None,
        work_root: "/work".into(),
        draining: false,
    })))
}

/// A server that gives these answers, one for each request, and hands on the path and the
/// body of each request.
fn answering(
    replies: impl Iterator<Item = (u16, String)> + Send + 'static,
) -> (String, mpsc::Receiver<(String, Vec<u8>)>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server = format!("http://{}", listener.local_addr().unwrap());
    let (heard, requests) = mpsc::channel();
    thread::spawn(move || {
        for (status, reply) in replies {
            let mut socket = BufReader::new(listener.accept().unwrap().0);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert!(socket.read_line(&mut head).unwrap() > 0);
            }
            let length = head
                .lines()
                .find_map(|line| {
                    let line = line.to_ascii_lowercase();
                    line.strip_prefix("content-length: ")?.parse().ok()
                })
                .unwrap();
            let mut body = vec![0; length];
            socket.read_exact(&mut body).unwrap();
            write!(
                socket.get_mut(),
                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
            let path = head.split_whitespace().nth(1).unwrap().to_owned();
            if heard.send((path, body)).is_err() {
                return;
            }
        }
    });
    (server, requests)
}

/// A server that accepts every report.
pub(super) fn accepting() -> (String, mpsc::Receiver<(String, Vec<u8>)>) {
    answering(std::iter::repeat((200, "{}".to_owned())))
}

pub(super) fn direct_client() -> reqwest::blocking::Client {
    build_http_client(Duration::from_secs(20), false).unwrap()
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
    let shared = shared_state();
    let job = running_job();
    let id = job.job_id.clone();
    shared.lock().unwrap().running.insert(id, job);
    thread::scope(|scope| {
        let waiting = scope.spawn(|| stop_children(&shared, work.path(), true));
        thread::sleep(Duration::from_millis(50));
        assert!(!waiting.is_finished());
        shared.lock().unwrap().running.clear();
        waiting.join().unwrap();
    });
}

#[test]
fn an_end_is_reported_until_the_server_has_answered() {
    // Four refused connections are what a restart of the server costs.
    let restarting = [503, 503, 503, 503, 200].map(|status| (status, "{}".to_owned()));
    let (server, requests) = answering(restarting.into_iter());
    let end = JobStateReport {
        session_id: "session".into(),
        lease_id: "lease".into(),
        state: AgentJobState::Failed,
        exit_code: Some(1),
        reason: None,
        worker_receipt_delivered: true,
    };
    post_job_state(&direct_client(), &server, "token", "job", &end);
    let heard: Vec<_> = requests.iter().collect();
    assert_eq!(heard.len(), 5);
    let (path, body) = heard.last().unwrap();
    assert_eq!(path, "/api/agent/v1/jobs/job/state");
    let last: JobStateReport = serde_json::from_slice(body).unwrap();
    assert_eq!(last, end);
}

#[test]
fn a_job_that_ends_well_in_a_drain_has_succeeded() {
    use std::os::unix::process::ExitStatusExt;
    let exited = |code: i32| Ok(std::process::ExitStatus::from_raw(code << 8));
    let state = |status, cancelled, drained| jobs::outcome(status, cancelled, drained).0;
    assert_eq!(state(exited(0), false, true), AgentJobState::Succeeded);
    assert_eq!(state(exited(99), false, true), AgentJobState::Preempted);
    let killed = Ok(std::process::ExitStatus::from_raw(libc::SIGTERM));
    assert_eq!(state(killed, false, true), AgentJobState::Preempted);
    assert_eq!(state(exited(0), true, true), AgentJobState::Cancelled);
    assert_eq!(state(exited(0), false, false), AgentJobState::Succeeded);
    let (state, code, why) = jobs::outcome(exited(3), false, false);
    assert_eq!((state, code), (AgentJobState::Failed, Some(3)));
    assert!(why.unwrap().contains("exit status: 3"));
}

#[test]
fn an_upgraded_agent_keeps_the_end_of_its_session() {
    let started = session_deadline(Some(11.0), 1_000, None).unwrap();
    assert_eq!(started, 1_000 + 11 * 3600);
    let argv = ["worker", "agent"].map(OsString::from);
    let upgraded = heartbeat::upgraded(Path::new("/bin/worker"), &argv, Some(started));
    let (_, inherited) = upgraded
        .get_envs()
        .find(|(name, _)| *name == DEADLINE_ENV)
        .unwrap();
    // Six hours later the machine still goes at the same time.
    let inherited = inherited.unwrap().to_str();
    let later = 1_000 + 6 * 3600;
    assert_eq!(
        session_deadline(Some(11.0), later, inherited),
        Some(started)
    );
    assert_eq!(session_deadline(None, later, inherited), None);
}

#[test]
fn a_second_agent_of_the_executor_does_not_start_in_the_same_directory() {
    let work = tempfile::tempdir().unwrap();
    let first = only_agent(work.path(), "local-5090").unwrap();
    assert!(first.is_some());
    let refused = only_agent(work.path(), "local-5090").unwrap_err();
    assert!(refused.contains("already runs"), "{refused}");
    assert!(only_agent(work.path(), "other").unwrap().is_some());
    drop(first);
    assert!(only_agent(work.path(), "local-5090").unwrap().is_some());
}

#[test]
fn a_drained_machine_without_work_still_ends_at_its_idle_limit() {
    let work = tempfile::tempdir().unwrap();
    let registered = serde_json::json!({
        "session_id":"session","executor_id":"runpod-a100","heartbeat_interval_secs":15,
        "lease_ttl_secs":120,"work_root":"/work","draining":true
    });
    let first = std::iter::once((200, registered.to_string()));
    let (server_url, _requests) = answering(first.chain(std::iter::repeat((200, "{}".to_owned()))));
    let config = AgentConfig {
        server_url,
        executor: "runpod-a100".into(),
        token: "token".into(),
        work_root: work.path().to_owned(),
        ephemeral: true,
        max_concurrent_jobs: Some(1),
        allow_gpus: None,
        require_gpu_model: None,
        tpu_model: None,
        external_vram_threshold_mb: 1024,
        min_free_vram_mb: None,
        runtimes: Vec::new(),
        shared_datasets: Vec::new(),
        max_session_hours: None,
        idle_shutdown_minutes: Some(0),
        min_free_disk_gb: 0,
        max_work_gb: None,
        gc_older_than_secs: None,
        claim_wait_secs: 1,
        use_proxy: false,
        allow_insecure_http: false,
        once: false,
        labels: BTreeMap::new(),
    };
    let (ended, end) = mpsc::channel();
    thread::spawn(move || ended.send(run(config)));
    let end = end.recv_timeout(Duration::from_secs(60));
    end.expect("the machine is still rented").unwrap();
}

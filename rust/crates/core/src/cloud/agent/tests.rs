use super::*;

#[test]
fn agent_profile_validates_and_compiles_requests() {
    let profile = Profile {
        executor: "colab-a100".into(),
        work_root: "/content/ml-exp".into(),
        max_gpus: 1,
        max_cpus: 16,
        max_memory_gb: 128,
        max_walltime_seconds: 86_400,
        ephemeral: true,
        require_gpu_model: Some("A100".into()),
        max_sessions: 1,
        lease_ttl_secs: DEFAULT_LEASE_TTL_SECS,
    };
    profile.validate().unwrap();
    let rt = prebuilt_runtime("colab-a100", "host", None, true).unwrap();
    assert!(rt.prebuilt);
    assert_eq!(rt.name.as_deref(), Some("host"));
    assert!(rt.default);
    let job = Job {
        project: "demo".into(),
        run_id: "r1".into(),
        attempt_id: "attempt-001".into(),
        submission_token: "a".repeat(32),
        source_id: rt.source_id.clone(),
        image: rt.image.clone(),
        command: vec!["python3".into(), "train.py".into()],
        gpus: 1,
        cpus: 8,
        memory_gb: 32,
        max_time_seconds: 3600,
        priority: 5,
        read_only_storage: false,
        oss_mounts: BTreeMap::new(),
    };
    let req = profile.create_request(&job).unwrap();
    assert_eq!(req.action, "CreateAgentJob");
    assert_eq!(req.endpoint.host().unwrap(), "colab-a100.agent.internal");
    let obs = profile
        .validate_job(
            &json!({
                "job_id": Profile::job_id_for(&job.submission_token).unwrap(),
                "executor": "colab-a100",
                "project": "demo",
                "run_id": "r1",
                "attempt_id": "attempt-001",
                "submission_token": job.submission_token,
                "provider_state": "QueuedForAgent",
                "queue_code": "AGENT_OFFLINE",
                "queue_reason": "waiting for agent session to connect",
                "queue_position": 1
            }),
            &job,
            None,
        )
        .unwrap();
    assert_eq!(obs.state, RunState::Queued);
    assert_eq!(
        obs.queue.as_ref().and_then(|q| q.code.as_deref()),
        Some("AGENT_OFFLINE")
    );
}

#[test]
fn parse_token_and_gpu_slug_work() {
    let tok = format!("{TOKEN_PREFIX}0123456789abcdef.{}", "a".repeat(64));
    let (tid, sec) = parse_agent_token(&tok).unwrap();
    assert_eq!(tid, "0123456789abcdef");
    assert_eq!(sec.len(), 64);
    assert!(parse_agent_token("bad").is_none());
    assert_eq!(gpu_model_slug("NVIDIA A100-SXM4-40GB"), "a100");
    assert_eq!(gpu_model_slug("NVIDIA GeForce RTX 5090"), "rtx5090");
    assert_eq!(gpu_model_slug("Tesla T4"), "t4");
    assert_eq!(gpu_model_slug("Google TPU v5e1"), "tpu-v5e1");
    assert_eq!(gpu_model_slug("v6e-1"), "tpu-v6e1");
    assert_eq!(gpu_model_slug("v5litepod-1"), "tpu-v5e1");
    assert_eq!(gpu_model_slug("NVIDIA RTX PRO 6000"), "g4");
    assert!(is_tpu_model("Google TPU v5e1"));
    assert!(is_tpu_model("v6e-1"));
    assert!(!is_tpu_model("NVIDIA A100-SXM4-40GB"));
    assert!(gpu_matches_requirement("NVIDIA A100-SXM4-40GB", "a100"));
    assert!(!gpu_matches_requirement("Tesla T4", "A100"));
    assert!(validate_requirements_path("requirements-agent.txt").is_ok());
    assert!(validate_requirements_path("envs/colab.txt").is_ok());
    assert!(validate_requirements_path("none").is_ok());
    assert!(validate_requirements_path("../escape.txt").is_err());
    assert!(validate_requirements_path("/etc/passwd").is_err());
    assert!(validate_requirements_path("").is_err());
    // Backward compatibility: ClaimResponse without `exec` omits `exec` on wire.
    let resp = ClaimResponse {
        job: None,
        exec: None,
    };
    let encoded = serde_json::to_string(&resp).unwrap();
    assert!(!encoded.contains("exec"));
    // Backward compatibility: RegisterRequest with empty `active_leases` omits field on wire,
    // and payloads without `active_leases` deserialize cleanly.
    let reg = RegisterRequest {
        executor_id: "local-5090".into(),
        hostname: "box".into(),
        agent_version: "0.29.2".into(),
        worker_sha256: format!("sha256:{}", "a".repeat(64)),
        work_root: "/work".into(),
        ephemeral: false,
        max_concurrent_jobs: 1,
        gpus: Vec::new(),
        cpu_count: 16,
        memory_total_mb: 65536,
        disk_total_bytes: 1000,
        disk_avail_bytes: 500,
        runtimes: Vec::new(),
        shared_datasets: Vec::new(),
        session_deadline_unix: None,
        labels: BTreeMap::new(),
        active_leases: Vec::new(),
    };
    let reg_json = serde_json::to_string(&reg).unwrap();
    assert!(!reg_json.contains("active_leases"));
    let decoded: RegisterRequest = serde_json::from_str(&reg_json).unwrap();
    assert!(decoded.active_leases.is_empty());
    // Backward compatibility: HeartbeatResponse with upgrade_requested=false omits new keys.
    let hb = HeartbeatResponse {
        ok: true,
        server_time: "2026-12-11T00:00:00Z".into(),
        queued_matching_jobs: 0,
        cancel_job_ids: Vec::new(),
        drain_job_ids: Vec::new(),
        executor_draining: false,
        disconnect: false,
        upgrade_requested: false,
        target_worker_sha256: None,
    };
    let hb_json = serde_json::to_string(&hb).unwrap();
    assert!(!hb_json.contains("upgrade_requested"));
    assert!(!hb_json.contains("target_worker_sha256"));
    assert!(!AgentJobState::Requeued.is_terminal());
    assert_eq!(AgentJobState::Requeued.provider_state(), "QueuedForAgent");
}

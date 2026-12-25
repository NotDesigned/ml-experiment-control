use super::*;
use ml_exp_core::cloud::agent::{DEFAULT_LEASE_TTL_SECS, LEGACY_DEFAULT_LEASE_TTL_SECS};

#[test]
fn keep_demand_and_autoscaling_visible_without_a_session() {
    let root = tempfile::tempdir().unwrap();
    let broker = AgentBroker::open(root.path()).unwrap();
    let mut snapshot = broker.executor_snapshot("pool");
    assert!(snapshot.idle_offline());
    snapshot.queued_jobs = 1;
    assert!(!snapshot.idle_offline());
    snapshot.queued_jobs = 0;
    snapshot.running_jobs = 1;
    assert!(!snapshot.idle_offline());
    snapshot.running_jobs = 0;
    snapshot.autoscale_ready = true;
    assert!(!snapshot.idle_offline());
}

#[test]
fn publisher_shutdown_beyond_ttl_does_not_expire_sessions() {
    let root = tempfile::tempdir().unwrap();
    let broker = AgentBroker::open(root.path()).unwrap();
    let (now, stamp) = now_utc();
    let session: LiveSession = serde_json::from_value(json!({
        "session_id":"test", "executor_id":"test", "token_id":"id", "hostname":"host",
        "agent_version":"0.41.0", "worker_sha256":"worker", "work_root":"/work",
        "registered_at":stamp, "last_heartbeat_at":stamp, "last_heartbeat_unix":now
    }))
    .unwrap();
    broker
        .state
        .lock()
        .unwrap()
        .sessions
        .insert("test".into(), session);
    broker.begin_shutdown().unwrap();
    {
        let mut state = broker.state.lock().unwrap();
        broker.reap_expired_locked(&mut state, now + 120, &stamp);
        assert!(state.sessions.contains_key("test"));
    }
    drop(broker);
    let restored = AgentBroker::open(root.path()).unwrap();
    let mut state = restored.state.lock().unwrap();
    // Opening starts a new lease at its own time, which may be a second later than `now`.
    let end = state.sessions["test"].last_heartbeat_unix + DEFAULT_LEASE_TTL_SECS as i64;
    restored.reap_expired_locked(&mut state, end, &stamp);
    assert!(state.sessions.contains_key("test"));
    restored.reap_expired_locked(&mut state, end + 1, &stamp);
    assert!(state.sessions.is_empty());
}

#[test]
fn legacy_persisted_ttl_is_migrated_for_executors_and_tokens() {
    let root = tempfile::tempdir().unwrap();
    let broker = AgentBroker::open(root.path()).unwrap();
    let legacy_profile = json!({
        "executor":"local-5090", "work_root":"/work", "max_gpus":1, "max_cpus":1,
        "max_memory_gb":1, "max_walltime_seconds":60, "ephemeral":false,
        "max_sessions":1, "lease_ttl_secs":LEGACY_DEFAULT_LEASE_TTL_SECS
    });
    let legacy_template = json!({
        "work_root":"/work", "max_gpus":1, "max_cpus":1, "max_memory_gb":1,
        "max_walltime_seconds":60, "ephemeral":false, "max_sessions":1,
        "lease_ttl_secs":LEGACY_DEFAULT_LEASE_TTL_SECS
    });
    broker
        .dir
        .replace_regular(
            OsStr::new(TOKENS_FILE),
            &serde_json::to_vec(&json!([{
                "token_id":"token", "secret_sha256":"hash", "executor":"local-5090",
                "template":legacy_template, "created_at":"2026-01-01T00:00:00Z"
            }]))
            .unwrap(),
        )
        .unwrap();
    broker
        .dir
        .replace_regular(
            OsStr::new(EXECUTORS_FILE),
            &serde_json::to_vec(&json!([{
                "profile":&legacy_profile, "created_at":"2026-01-01T00:00:00Z"
            }]))
            .unwrap(),
        )
        .unwrap();
    drop(broker);

    let restored = AgentBroker::open(root.path()).unwrap();
    let state = restored.state.lock().unwrap();
    assert_eq!(
        state.tokens[0].template.lease_ttl_secs,
        DEFAULT_LEASE_TTL_SECS
    );
    assert_eq!(
        state.executors["local-5090"].profile.lease_ttl_secs,
        DEFAULT_LEASE_TTL_SECS
    );
    drop(state);
    drop(restored);

    // What an Attempt froze under the earlier default is still the executor's profile.
    let mut frozen = legacy_profile;
    frozen["provider"] = json!("agent");
    let reopened = AgentBroker::open(root.path()).unwrap();
    let state = reopened.state.lock().unwrap();
    assert_eq!(
        Profile::Agent(state.executors["local-5090"].profile.clone())
            .digest()
            .unwrap(),
        ml_exp_core::canonical::protocol_identity(&frozen).unwrap()
    );
    assert_eq!(
        state.tokens[0].template.lease_ttl_secs,
        DEFAULT_LEASE_TTL_SECS
    );
    assert_eq!(
        state.executors["local-5090"].profile.lease_ttl_secs,
        DEFAULT_LEASE_TTL_SECS
    );
}

#[test]
fn default_ttl_survives_a_short_host_pause() {
    let root = tempfile::tempdir().unwrap();
    let broker = AgentBroker::open(root.path()).unwrap();
    let stamp = "2026-01-01T00:00:00Z";
    let now = 1_000_i64;
    let profile: SavedAgentExecutor = serde_json::from_value(json!({
        "profile": {
            "executor":"test", "work_root":"/work", "max_gpus":1, "max_cpus":1,
            "max_memory_gb":1, "max_walltime_seconds":60, "ephemeral":true,
            "max_sessions":1, "lease_ttl_secs":DEFAULT_LEASE_TTL_SECS
        },
        "created_at":stamp
    }))
    .unwrap();
    let session: LiveSession = serde_json::from_value(json!({
        "session_id":"session", "executor_id":"test", "token_id":"id", "hostname":"host",
        "agent_version":"0.41.0", "worker_sha256":"worker", "work_root":"/work",
        "registered_at":stamp, "last_heartbeat_at":stamp, "last_heartbeat_unix":now
    }))
    .unwrap();
    let job: AgentJobRecord = serde_json::from_value(json!({
        "job_id":"agent-job", "executor":"test", "project":"demo", "run_id":"trial",
        "attempt_id":"attempt-001", "submission_token":"fixture", "gpus":1, "cpus":1,
        "memory_gb":1, "max_time_seconds":60, "priority":1, "provider_state":"Running",
        "enqueued_at":stamp, "updated_at":stamp, "updated_unix":now,
        "session_id":"session"
    }))
    .unwrap();
    let mut state = broker.state.lock().unwrap();
    state.executors.insert("test".into(), profile);
    state.sessions.insert("session".into(), session);
    state.jobs.insert("agent-job".into(), job);
    broker.reap_expired_locked(&mut state, now + 60, stamp);
    assert_eq!(state.jobs["agent-job"].provider_state, "Running");
    assert!(state.sessions.contains_key("session"));
}

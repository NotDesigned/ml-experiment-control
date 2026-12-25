use super::*;

#[test]
fn queued_job_distinguishes_old_workers_from_draining_and_busy_pools() {
    let mut state = BrokerState::default();
    let job: AgentJobRecord = serde_json::from_value(json!({
        "job_id":"j","executor":"pool","project":"demo","run_id":"trial",
        "attempt_id":"attempt-002","submission_token":"synthetic",
        "gpus":1,"cpus":1,"memory_gb":1,"max_time_seconds":60,"priority":5,
        "provider_state":"QueuedForAgent","enqueued_at":"2026-01-01T00:00:00Z",
        "updated_at":"2026-01-01T00:00:00Z","updated_unix":1767225600
    }))
    .unwrap();
    let row = |state: &BrokerState| AgentBroker::job_row_locked(state, &job);
    let mut session: LiveSession = serde_json::from_value(json!({
        "session_id":"a","executor_id":"pool","token_id":"synthetic","hostname":"host",
        "agent_version":"0.32.0","worker_sha256":"synthetic","work_root":"synthetic",
        "registered_at":"2026-01-01T00:00:00Z","last_heartbeat_at":"2026-01-01T00:00:00Z",
        "last_heartbeat_unix":1767225600
    }))
    .unwrap();
    assert_eq!(row(&state)["queue_code"], "AGENT_OFFLINE");
    state.sessions.insert("a".into(), session.clone());
    assert_eq!(row(&state)["queue_code"], "AGENT_VERSION_REQUIRED");
    session.draining = true;
    state.sessions.insert("a".into(), session.clone());
    let waiting = row(&state);
    assert_eq!(waiting["queue_code"], "AGENT_DRAINING");
    assert!(
        waiting["queue_reason"]
            .as_str()
            .unwrap()
            .contains(">= 0.39.0")
    );
    session.agent_version = "0.39.0".into();
    session.session_id = "b".into();
    state.sessions.insert("b".into(), session.clone());
    assert_eq!(
        row(&state)["queue_reason"],
        "all active agent sessions are draining"
    );
    session.draining = false;
    state.sessions.insert("b".into(), session.clone());
    assert_eq!(row(&state)["queue_code"], "AGENT_BUSY");
    session.force_disconnect = true;
    state.sessions.insert("b".into(), session);
    assert_eq!(row(&state)["queue_reason"], waiting["queue_reason"]);
}

#[test]
fn queue_diagnostics_follow_claim_order_and_session_drain() {
    let mut state = BrokerState::default();
    let stamp = "2026-01-01T00:00:00Z";
    let job: AgentJobRecord = serde_json::from_value(json!({
        "job_id":"b","executor":"pool","project":"demo","run_id":"train",
        "attempt_id":"attempt-001","submission_token":"fixture",
        "gpus":1,"cpus":1,"memory_gb":1,"max_time_seconds":60,"priority":1,
        "provider_state":"QueuedForAgent","enqueued_at":stamp,"updated_at":stamp,"updated_unix":0
    }))
    .unwrap();
    for id in ["a", "b", "c", "high", "early", "cancelled", "foreign"] {
        let mut other = job.clone();
        other.job_id = id.into();
        match id {
            "high" => other.priority = 2,
            "early" => other.enqueued_at = "2025-12-31T23:59:59Z".into(),
            "cancelled" => {
                other.priority = 2;
                other.cancel_requested = true;
            }
            "foreign" => {
                other.priority = 2;
                other.executor = "another".into();
            }
            _ => {}
        }
        state.jobs.insert(id.into(), other);
    }
    for (id, position) in [("high", 1), ("early", 2), ("a", 3), ("b", 4), ("c", 5)] {
        let row = AgentBroker::job_row_locked(&state, &state.jobs[id]);
        assert_eq!(row["queue_position"], position);
        assert_eq!(row["queue_code"], "AGENT_OFFLINE");
    }
    for (id, draining, expected) in [
        ("one", true, "AGENT_DRAINING"),
        ("two", false, "AGENT_BUSY"),
    ] {
        let session: LiveSession = serde_json::from_value(json!({
            "session_id":id,"executor_id":"pool","token_id":"fixture","hostname":"host",
            "agent_version":"0.41.0","worker_sha256":"worker","work_root":"work",
            "registered_at":stamp,"last_heartbeat_at":stamp,"last_heartbeat_unix":0,
            "draining":draining
        }))
        .unwrap();
        state.sessions.insert(id.into(), session);
        assert_eq!(
            AgentBroker::job_row_locked(&state, &job)["queue_code"],
            expected
        );
    }
}

#[test]
fn the_agent_list_says_what_each_waiting_job_needs() {
    let root = tempfile::tempdir().unwrap();
    let broker = AgentBroker::open(root.path()).unwrap();
    let profile: agent::Profile = serde_json::from_value(json!({
        "executor":"pool", "work_root":"/work", "max_gpus":8, "max_cpus":64,
        "max_memory_gb":256, "max_walltime_seconds":60, "ephemeral":true,
        "max_sessions":4
    }))
    .unwrap();
    broker.ensure_static_executor(&profile).unwrap();
    let stamp = "2026-01-01T00:00:00Z";
    for (id, state, priority, gpus) in [
        ("small", "QueuedForAgent", 1, 1),
        ("running", "Running", 9, 1),
        ("urgent", "QueuedForAgent", 5, 2),
    ] {
        let job: AgentJobRecord = serde_json::from_value(json!({
            "job_id":id,"executor":"pool","project":"demo","run_id":id,
            "attempt_id":"attempt-001","submission_token":"fixture",
            "gpus":gpus,"cpus":8,"memory_gb":32,"max_time_seconds":60,"priority":priority,
            "provider_state":state,"enqueued_at":stamp,"updated_at":stamp,"updated_unix":0
        }))
        .unwrap();
        broker.state.lock().unwrap().jobs.insert(id.into(), job);
    }
    let row = &broker.list_agents_view()["agents"][0];
    assert_eq!(row["queued_jobs"], 2);
    assert_eq!(
        row["queue"],
        json!([
            {"job_id":"urgent","run":"demo/urgent","gpus":2,"cpus":8,"memory_gb":32},
            {"job_id":"small","run":"demo/small","gpus":1,"cpus":8,"memory_gb":32},
        ])
    );
}

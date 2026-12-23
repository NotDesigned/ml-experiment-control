use super::*;

#[test]
fn pending_skips_both_reads_until_dispatch_or_direct_completion() {
    let policy = Policy {
        enabled: true,
        interval_seconds: 10,
        rpc_timeout_seconds: 5,
    };
    let actions = BTreeSet::from(["trial".to_owned()]);
    let mut schedule = Schedule::slurm();
    let mut samples = Samples::default();
    let pending = PendingRounds::default();
    for round in 0..5 {
        for (offset, expected) in [Phase::Scheduler, Phase::Worker, Phase::History]
            .into_iter()
            .enumerate()
        {
            let now = round * 12 + offset as u64;
            let (next, selected) = schedule.select(&actions, now, &policy);
            let (action, phase) = selected.unwrap();
            assert_eq!(phase, expected);
            let confirmed = pending.begin_phase(&action, phase);
            schedule = match evidence_work(phase, RunState::Queued, "PENDING", None, confirmed) {
                Work::Skip => {
                    assert_ne!(phase, Phase::Scheduler);
                    next.skipped(&action, now, &policy)
                }
                Work::Probe => {
                    assert_eq!(phase, Phase::Scheduler);
                    pending.record(&action, phase, &pending_result());
                    samples.phases.insert(format!("{phase:?}"), sample(0));
                    next.outcome(&action, now, &policy, true, false)
                }
                Work::Collect => panic!("collection before dispatch"),
            };
        }
    }
    assert_eq!(samples.phases.len(), 1);
    assert!(!samples.stop_without_receipt(false));
    for phase in [Phase::Worker, Phase::History] {
        for (state, raw) in [
            (RunState::Running, "RUNNING"),
            (RunState::Succeeded, "COMPLETED"),
            (RunState::Failed, "FAILED"),
            (RunState::Queued, "REQUEUED"),
        ] {
            assert_eq!(evidence_work(phase, state, raw, None, true), Work::Probe);
        }
        assert_eq!(
            evidence_work(
                phase,
                RunState::Queued,
                "PENDING",
                Some(WorkerPhase::Started),
                true
            ),
            Work::Probe
        );
    }
    assert_eq!(
        evidence_work(
            Phase::History,
            RunState::Succeeded,
            "COMPLETED",
            Some(WorkerPhase::Finished),
            false
        ),
        Work::Collect
    );
}

fn pending_result() -> Result<Value> {
    Ok(json!({"scheduler_observation":{"status":{"state":"QUEUED","raw_state":"PENDING"}}}))
}

#[test]
fn failed_scheduler_refresh_restores_probes_despite_saved_pending() {
    let pending = PendingRounds::default();
    let action = "trial";
    let work = |phase, worker| {
        evidence_work(
            phase,
            RunState::Queued,
            "PENDING",
            worker,
            pending.begin_phase(action, phase),
        )
    };
    for key in [action, "other"] {
        pending.begin_phase(key, Phase::Scheduler);
        pending.record(key, Phase::Scheduler, &pending_result());
    }
    assert_eq!(work(Phase::Worker, None), Work::Skip);
    assert_eq!(work(Phase::History, None), Work::Skip);

    let mut worker = None;
    for observed in [WorkerPhase::Started, WorkerPhase::Finished] {
        pending.begin_phase(action, Phase::Scheduler);
        pending.record(
            action,
            Phase::Scheduler,
            &Err(Error::ObservationUnavailable),
        );
        assert_eq!(work(Phase::Worker, worker), Work::Probe);
        assert_eq!(work(Phase::History, worker), Work::Probe);
        worker = Some(observed);
        assert_eq!(work(Phase::History, worker), Work::Probe);
        assert!(pending.begin_phase("other", Phase::Worker));
    }
    assert_eq!(
        evidence_work(
            Phase::History,
            RunState::Succeeded,
            "COMPLETED",
            worker,
            false
        ),
        Work::Collect
    );
}

fn sample(failures: u32) -> Sample {
    Sample {
        at: "2026-12-06T17:00:00Z".into(),
        error: (failures > 0).then(|| "OBSERVATION_UNAVAILABLE".into()),
        failures,
        last_success_at: None,
    }
}

#[test]
fn terminal_attempt_with_repeated_history_or_worker_failures_settles() {
    let mut s = Samples::default();
    assert!(!s.stop_without_receipt(false));
    s.phases.insert("History".into(), sample(4));
    assert!(!s.stop_without_receipt(false));
    s.phases.insert("History".into(), sample(5));
    assert!(s.stop_without_receipt(false));
    assert!(!s.stop_without_receipt(true));
    s.receipt_misses = 5;
    assert!(s.stop_without_receipt(true));
    assert!(!s.exhausted("Collection", 5));
    assert_eq!(s.collection_status(), "NO_SAMPLE");
    s.phases.insert("Collection".into(), sample(4));
    assert_eq!(s.collection_status(), "LAST_FAILED");
    s.phases.insert("Collection".into(), sample(5));
    assert!(s.exhausted("Collection", 5));
    assert_eq!(s.collection_status(), "RETRIES_EXHAUSTED");
    assert!(!s.exhausted("History", 8));

    let mut w = Samples::default();
    w.phases.insert("Worker".into(), sample(5));
    assert!(w.stop_without_receipt(false));
}

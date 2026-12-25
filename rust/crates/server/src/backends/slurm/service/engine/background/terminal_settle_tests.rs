use super::*;
use crate::backends::slurm::tests::ModelAttempt;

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

/// The scheduler says that a job ended. Only its worker says why, so no other job goes first.
#[test]
fn the_worker_is_read_right_after_any_end_of_its_job() {
    for (command, state) in [("exit 0", "COMPLETED"), ("exit 7", "FAILED")] {
        let attempt = ModelAttempt::new(command);
        let service = Arc::new(attempt.reopen());
        let polling = Polling {
            service: Arc::clone(&service),
            pending: PendingRounds::default(),
            _checkpoints: std::array::from_fn(|_| Worker::spawn("idle", |_| ()).unwrap()),
            limit: std::time::Duration::from_secs(30),
        };
        let worker_is_next = || {
            matches!(
                polling.sample(attempt.action(), Phase::Scheduler, &AtomicBool::new(false)),
                crate::background::Sample::WorkerNext
            )
        };
        assert!(!worker_is_next(), "{state}: the job still runs");
        attempt.end_job(&service, state);
        assert!(worker_is_next(), "{state}");
        attempt.receive(&service);
        assert!(!worker_is_next(), "{state}: the receipt is known");
    }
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

#[test]
fn reads_that_fail_while_a_job_runs_leave_every_try_for_after_its_end() {
    let attempt = ModelAttempt::new("exit 7");
    let service = attempt.reopen();
    let fail = |phase: &str| {
        service
            .background_report(
                Some(attempt.action()),
                Some(phase),
                Err(&Error::ObservationUnavailable),
            )
            .unwrap();
    };
    let watched = || {
        service
            .background_candidates()
            .unwrap()
            .contains(attempt.action())
    };
    for _ in 0..20 {
        fail("Worker");
        fail("History");
    }
    attempt.end_job(&service, "FAILED");
    assert!(watched(), "abandoned before its receipt was read");

    attempt.receive(&service);
    for _ in 0..COLLECT_TRIES {
        fail("Collection");
    }
    for _ in 0..7 {
        fail("History");
    }
    assert!(watched(), "abandoned before its last history read");
    fail("History");
    assert!(!watched(), "polled for ever");

    // `ml-exp run history` still closes an Attempt that was given up.
    assert!(!service.journal_terminal_recorded(&attempt.prepared));
    let read = service
        .ingest_history(attempt.action(), &AtomicBool::new(false))
        .unwrap();
    assert_eq!(read["metrics_file"], "NOT_PRODUCED");
    assert!(service.journal_terminal_recorded(&attempt.prepared));
}

#[test]
fn a_settled_run_is_read_again_only_when_it_gets_another_attempt() {
    let attempt = ModelAttempt::new("exit 7");
    let service = attempt.reopen();
    attempt.end_job(&service, "FAILED");
    attempt.receive(&service);
    for (phase, tries) in [("Collection", COLLECT_TRIES), ("History", 8)] {
        for _ in 0..tries {
            let failed = Err(&Error::ObservationUnavailable);
            service
                .background_report(Some(attempt.action()), Some(phase), failed)
                .unwrap();
        }
    }
    // No pass finds work here. A record of this size shows whether the pass read the Run.
    let unreadable = vec![b'x'; 64 * 1024];
    let reads_the_run = |service: &Service| {
        let read = || {
            let io = std::fs::read_to_string("/proc/thread-self/io").unwrap();
            let count = io.lines().find_map(|line| line.strip_prefix("rchar: "));
            count.unwrap().parse::<usize>().unwrap()
        };
        let before = read();
        assert!(service.background_candidates().unwrap().is_empty());
        read() - before >= unreadable.len()
    };
    // This pass settles the Run, so it reads everything about it.
    assert!(service.background_candidates().unwrap().is_empty());

    let attempts = service.settings.projects[0].run_roots[0].join("train/attempts");
    let record = attempts.join("attempt-001/attempt.json");
    let saved = std::fs::read(&record).unwrap();
    std::fs::write(&record, &unreadable).unwrap();
    assert!(!reads_the_run(&service));
    // Another process has settled nothing yet, and a Run it cannot read stays unsettled.
    let restarted = attempt.reopen();
    assert!(reads_the_run(&restarted));
    assert!(reads_the_run(&restarted));
    std::fs::write(&record, saved).unwrap();

    // The first trace of a retry.
    std::fs::create_dir(attempts.join("attempt-002")).unwrap();
    std::fs::write(attempts.join("attempt-002/attempt.json"), &unreadable).unwrap();
    assert!(reads_the_run(&service));
}

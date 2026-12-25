use super::*;
use crate::backends::slurm::tests::ModelAttempt;
use crate::background::Sample as Seen;

/// The server stopped while a submission was on its way. Reading the ledger of the original
/// request says what became of it. After a day its owner has moved on.
#[test]
fn a_submission_cut_off_by_a_restart_is_looked_for_and_never_sent() {
    for (hours, sent) in [(2, true), (2, false), (25, true)] {
        let attempt = ModelAttempt::cut_off(hours, sent);
        let service = Arc::new(attempt.reopen());
        let polling = Polling {
            service: Arc::clone(&service),
            pending: PendingRounds::default(),
            _checkpoints: std::array::from_fn(|_| Worker::spawn("idle", |_| ()).unwrap()),
            limit: std::time::Duration::from_secs(30),
        };
        let watched = || polling.discover().unwrap().contains(attempt.action());
        let sample = |phase| polling.sample(attempt.action(), phase, &AtomicBool::new(false));
        let status = || {
            let (now, _) = crate::projects::transition_context().unwrap();
            service.get(attempt.action(), &now).unwrap()["status"].clone()
        };
        let case = format!("{hours} h, sent: {sent}");
        assert_eq!(watched(), hours < 24, "{case}");
        if hours < 24 {
            assert!(matches!(sample(Phase::Worker), Seen::Skipped), "{case}");
            let found = matches!(sample(Phase::Scheduler), Seen::Done);
            assert_eq!(found, sent, "{case}");
            let expected = if sent {
                "VERIFIED"
            } else {
                "RECONCILE_REQUIRED"
            };
            assert_eq!(status(), expected, "{case}");
            // A job that was found is watched as any other. The next look for one that was
            // not found waits longer than this one did.
            assert_eq!(watched(), sent, "{case}");
        } else {
            assert_eq!(status(), "EXECUTING", "{case}");
        }
        assert_eq!(attempt.sbatch_calls(), usize::from(sent), "{case}");
    }
}

#[test]
fn a_broken_record_leaves_all_other_jobs_watched() {
    for unreadable in [false, true] {
        let attempt = ModelAttempt::new("exit 0");
        attempt.break_another(unreadable);
        let found = attempt.reopen().background_candidates().unwrap();
        assert_eq!(
            found,
            BTreeSet::from([attempt.action().to_owned()]),
            "unreadable: {unreadable}"
        );
    }
}

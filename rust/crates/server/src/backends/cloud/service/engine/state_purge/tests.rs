use super::*;

/// Evidence under which every condition holds.
fn clear() -> Evidence {
    Evidence::first(true, true, false)
}
fn both(e: Evidence) -> (Vec<&'static str>, Vec<&'static str>) {
    (blocked_by(&e, false, false), blocked_by(&e, true, false))
}

#[test]
fn keep_state_blocks_automatic_purge_but_not_explicit_purge() {
    let kept = Evidence {
        keep_state: true,
        ..clear()
    };
    assert_eq!(both(kept), (vec!["KEEP_STATE_ENABLED"], vec![]));
}

#[test]
fn every_condition_holding_blocks_nothing_on_either_path() {
    assert_eq!(both(clear()), (vec![], vec![]));
    assert!(blocked_by(&clear(), true, true).is_empty());
}

#[test]
fn a_sync_not_proven_ended_blocks_both_paths_until_it_is() {
    let running = Evidence {
        sync_running: true,
        ..clear()
    };
    assert_eq!(
        both(running),
        (vec!["SYNC_IN_PROGRESS"], vec!["SYNC_IN_PROGRESS"])
    );
    assert_eq!(blocked_by(&running, true, true), vec!["SYNC_IN_PROGRESS"]);
    assert_eq!(both(clear()), (vec![], vec![]));
}

#[test]
fn an_unfinished_worker_needs_an_explicit_request_and_an_accepted_sync() {
    let unfinished = Evidence {
        worker_finished: false,
        unfinished_sync_delivered: false,
        ..clear()
    };
    // The automatic purge never accepts it, nor a request that does not say so.
    assert_eq!(
        both(unfinished),
        (vec!["WORKER_NOT_FINISHED"], vec!["WORKER_NOT_FINISHED"])
    );
    assert_eq!(
        blocked_by(&unfinished, false, true),
        vec!["WORKER_NOT_FINISHED"]
    );
    // PURGE UNFINISHED waits for a sync that delivered the state.
    assert_eq!(blocked_by(&unfinished, true, true), vec!["SYNC_REQUIRED"]);
    let delivered = Evidence {
        unfinished_sync_delivered: true,
        ..unfinished
    };
    assert!(blocked_by(&delivered, true, true).is_empty());
    assert_eq!(
        blocked_by(&delivered, false, false),
        vec!["WORKER_NOT_FINISHED"]
    );
    // A sync still running blocks even then.
    let running = Evidence {
        sync_running: true,
        ..delivered
    };
    assert_eq!(blocked_by(&running, true, true), vec!["SYNC_IN_PROGRESS"]);
}

#[test]
fn discard_mode_bypasses_sync_and_archive_blocks_but_still_guards_live_runs_and_syncs() {
    let unsynced_dead = Evidence {
        archive_enabled: false,
        training_ended: true,
        sync_running: false,
        worker_finished: false,
        unfinished_sync_delivered: false,
        last_checkpoint_unverified: true,
        results_pending: true,
        checkpoint_unarchived: true,
        keep_state: true,
        active_dependent: false,
    };
    // Standard and Unfinished both block on unsynced dead attempts.
    assert!(!blocked_by_mode(&unsynced_dead, true, PurgeMode::Standard).is_empty());
    assert!(!blocked_by_mode(&unsynced_dead, true, PurgeMode::Unfinished).is_empty());
    // Explicit Discard overrides archival/sync/worker blockers to free CPFS urgently.
    assert!(blocked_by_mode(&unsynced_dead, true, PurgeMode::Discard).is_empty());
    // Automatic path can never use Discard to bypass guards.
    assert!(!blocked_by_mode(&unsynced_dead, false, PurgeMode::Discard).is_empty());
    // Hard safety rails still block even under explicit Discard.
    let still_running = Evidence {
        training_ended: false,
        ..unsynced_dead
    };
    assert_eq!(
        blocked_by_mode(&still_running, true, PurgeMode::Discard),
        vec!["ATTEMPT_NOT_TERMINAL"]
    );
    let sync_active = Evidence {
        sync_running: true,
        ..unsynced_dead
    };
    assert_eq!(
        blocked_by_mode(&sync_active, true, PurgeMode::Discard),
        vec!["SYNC_IN_PROGRESS"]
    );
    // Active dependent Run blocks ALL modes including Discard so an active downstream
    // job mounting `state/` can never have its mounted files deleted mid-run.
    let mounted_active = Evidence {
        active_dependent: true,
        ..clear()
    };
    assert_eq!(
        blocked_by_mode(&mounted_active, false, PurgeMode::Standard),
        vec!["MOUNTED_BY_ACTIVE_RUN"]
    );
    assert_eq!(
        blocked_by_mode(&mounted_active, true, PurgeMode::Standard),
        vec!["MOUNTED_BY_ACTIVE_RUN"]
    );
    assert_eq!(
        blocked_by_mode(&mounted_active, true, PurgeMode::Unfinished),
        vec!["MOUNTED_BY_ACTIVE_RUN"]
    );
    assert_eq!(
        blocked_by_mode(&mounted_active, true, PurgeMode::Discard),
        vec!["MOUNTED_BY_ACTIVE_RUN"]
    );
}

#[test]
fn sync_effect_stale_handles_slot_names_with_or_without_json_suffix() {
    let dir = tempfile::tempdir().unwrap();
    let effects = dir.path().join("sync-effects");
    std::fs::create_dir_all(&effects).unwrap();
    let file = effects.join("abc123.json");
    std::fs::write(&file, b"{}").unwrap();
    // Fresh file (< 60s old) is not stale.
    assert!(!Service::sync_effect_stale(dir.path(), "abc123.json", 60));
    assert!(!Service::sync_effect_stale(dir.path(), "abc123", 60));
    // 0-second threshold proves both `abc123.json` and `abc123` resolve to the real file.
    assert!(Service::sync_effect_stale(dir.path(), "abc123.json", 0));
    assert!(Service::sync_effect_stale(dir.path(), "abc123", 0));
}

#[test]
fn a_synced_report_is_kept_only_after_training_with_every_copy() {
    assert!(accepts_unfinished_sync(true, true));
    assert!(!accepts_unfinished_sync(false, true));
    assert!(!accepts_unfinished_sync(true, false));
    assert!(!accepts_unfinished_sync(false, false));
}

#[test]
fn a_run_that_does_not_copy_is_never_purged_by_either_path() {
    let off = Evidence {
        archive_enabled: false,
        ..clear()
    };
    for (explicit, unfinished) in [(false, false), (true, false), (true, true)] {
        assert_eq!(
            blocked_by(&off, explicit, unfinished),
            vec!["CHECKPOINT_ARCHIVE_NOT_ENABLED"]
        );
    }
    // Whatever else holds, nothing tells the automatic purge to start.
    assert_eq!(automatic(true, None, 10_000, 0), Automatic::Nothing);
}

#[test]
fn every_other_condition_blocks_with_its_own_code() {
    for (evidence, code) in [
        (
            Evidence {
                training_ended: false,
                ..clear()
            },
            "ATTEMPT_NOT_TERMINAL",
        ),
        (
            Evidence {
                last_checkpoint_unverified: true,
                ..clear()
            },
            "LAST_CHECKPOINT_UNVERIFIED",
        ),
        (
            Evidence {
                results_pending: true,
                ..clear()
            },
            "RESULTS_NOT_PUBLISHED",
        ),
        (
            Evidence {
                checkpoint_unarchived: true,
                ..clear()
            },
            "CHECKPOINT_NOT_ARCHIVED",
        ),
    ] {
        assert_eq!(both(evidence), (vec![code], vec![code]), "{code}");
    }
}

#[test]
fn the_delay_starts_when_all_hold_and_restarts_after_a_condition_fails() {
    let delay = 900;
    assert_eq!(automatic(false, None, 1_000, delay), Automatic::StartDelay);
    assert_eq!(
        automatic(false, Some(1_000), 1_899, delay),
        Automatic::Nothing
    );
    assert_eq!(
        automatic(false, Some(1_000), 1_900, delay),
        Automatic::Submit
    );
    // A condition stops holding before the purge: the start is forgotten ...
    assert_eq!(
        automatic(true, Some(1_000), 1_500, delay),
        Automatic::ResetEligible
    );
    assert_eq!(automatic(true, None, 1_600, delay), Automatic::Nothing);
    // ... so holding again waits the whole delay from then.
    assert_eq!(automatic(false, None, 1_700, delay), Automatic::StartDelay);
    assert_eq!(
        automatic(false, Some(1_700), 1_900, delay),
        Automatic::Nothing
    );
    assert_eq!(
        automatic(false, Some(1_700), 2_600, delay),
        Automatic::Submit
    );
    // 0 purges at once.
    assert_eq!(automatic(false, None, 1_000, 0), Automatic::Submit);
}

#[test]
fn only_a_run_that_succeeded_is_purged_without_the_delay() {
    assert_eq!(purge_delay(true, Some(RunState::Succeeded), 900), 0);
    for state in [
        RunState::Failed,
        RunState::Preempted,
        RunState::Cancelled,
        RunState::Running,
    ] {
        assert_eq!(purge_delay(true, Some(state), 900), 900, "{state:?}");
    }
    assert_eq!(purge_delay(false, Some(RunState::Succeeded), 900), 900);
}

#[test]
fn a_purge_that_timed_out_on_an_agent_is_a_failed_job_and_is_tried_again() {
    let seen = |state: &str| ended(records::exec_observation("purge-0", state));
    assert_eq!(seen("TIMEOUT").unwrap(), Some(RunState::Failed));
    assert_eq!(seen("SUCCEEDED").unwrap(), Some(RunState::Succeeded));
    assert_eq!(seen("RUNNING").unwrap(), None);
    assert_eq!(
        after_job(seen("TIMEOUT").unwrap(), 0, AUTOMATIC_JOBS),
        AfterJob::Further
    );
}

#[test]
fn only_a_job_proven_failed_leads_to_one_further_job_and_the_automatic_limit_is_three() {
    for state in [None, Some(RunState::Running), Some(RunState::Succeeded)] {
        assert_eq!(after_job(state, 0, AUTOMATIC_JOBS), AfterJob::Observe);
    }
    for state in [RunState::Failed, RunState::Cancelled, RunState::Preempted] {
        assert_eq!(after_job(Some(state), 0, AUTOMATIC_JOBS), AfterJob::Further);
    }
    let failed = Some(RunState::Failed);
    assert_eq!(AUTOMATIC_JOBS, 3);
    assert_eq!(after_job(failed, 1, AUTOMATIC_JOBS), AfterJob::Further);
    // Jobs 0, 1 and 2 have run: no fourth.
    assert_eq!(after_job(failed, 2, AUTOMATIC_JOBS), AfterJob::GiveUp);
    assert_eq!(after_job(failed, 2, EXPLICIT_JOBS), AfterJob::Further);
    assert_eq!(after_job(failed, 9, EXPLICIT_JOBS), AfterJob::GiveUp);
}

#[test]
fn a_new_run_that_reads_in_place_cannot_resume_from_a_run_that_copies() {
    assert!(resume_refused(true, false, true));
    assert!(!resume_refused(true, true, true));
    assert!(!resume_refused(true, false, false));
    assert!(!resume_refused(true, true, false));
    // A Run that exists keeps what it was created with.
    assert!(!resume_refused(false, false, true));
}

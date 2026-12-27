use super::*;
use crate::backends::slurm::tests::ModelAttempt;
use std::sync::{Mutex, mpsc};

#[test]
fn independent_queues_restore_only_requested_backfills_and_never_double_dispatch() {
    let mut queues = Queues::default();
    let requested = json!({"backfill":true,"complete":false});
    queues.schedule("auto", None, true);
    queues.schedule("old", None, false);
    queues.schedule(
        "done",
        Some(&json!({"backfill":true,"complete":true})),
        false,
    );
    queues.schedule("manual", Some(&requested), false);
    queues.schedule("manual", Some(&requested), false);
    queues.schedule("manual", None, true);
    queues.schedule(
        "prune",
        Some(&json!({"complete":true,"retention_pending":true})),
        true,
    );
    assert_eq!(
        *queues.actions(Kind::Backfill),
        BTreeSet::from(["manual".to_owned()])
    );
    queues.actions(Kind::Backfill).remove("manual");
    assert_eq!(
        *queues.actions(Kind::Automatic),
        BTreeSet::from(["auto".to_owned(), "prune".to_owned()])
    );
    assert_eq!(queues.stage("auto"), Stage::Ended);
    assert_eq!(queues.stage("prune"), Stage::Drained);
    queues.mark("prune", true);
    assert_eq!(queues.stage("prune"), Stage::Running);
}

#[test]
fn backfill_uses_only_the_original_legacy_glob_and_never_overrides_policy() {
    let mut request: Request = serde_json::from_value(json!({
        "run_id":"train","runtime_id":format!("runtime.{}","1".repeat(64)),
        "executor":"slurm-test","command":["train"],"resources":{"gpus":1,"cpus":2,"memory_gb":4},
        "walltime_seconds":300,"seed":42,"checkpoint_glob":"work/step_*.pt"
    }))
    .unwrap();
    let mut manifest =
        json!({"native_creation":{"request_sha256":request.identity("demo").unwrap()}});
    assert_eq!(
        backfill_pattern(&manifest, "demo", &request).unwrap(),
        "work/step_*.pt"
    );
    assert!(backfill_pattern(&manifest, "other", &request).is_err());
    manifest["native_creation"]["checkpoint_glob"] = json!("work/step_*.pt");
    assert!(backfill_pattern(&manifest, "demo", &request).is_err());
    manifest["native_creation"]["checkpoint_glob"] = Value::Null;
    request.checkpoint_glob = Some("other/*.pt".into());
    assert!(backfill_pattern(&manifest, "demo", &request).is_err());
    request.checkpoint_archive = Some(Mode::Off);
    manifest["native_creation"]["request_sha256"] = json!(request.identity("demo").unwrap());
    assert!(backfill_pattern(&manifest, "demo", &request).is_err());
}

#[test]
fn archive_policy_distinguishes_pending_receipts_and_final_drain() {
    let context = checkpoints::Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("storage.{}", "c".repeat(64)),
        state_root: "/shared/demo/train/attempts/attempt-001/state".into(),
    };
    let make = |step| {
        checkpoints::document(&context,&json!({"step":step,"files":[{"path":format!("work/step_{step}.pt"),"bytes":2,"sha256":"a".repeat(64)}]})).unwrap()
    };
    let mut rows = vec![(make(20), None), (make(10), None)];
    assert!(pending(&rows, Mode::Off, true).is_none());
    assert!(pending(&rows, Mode::Final, false).is_none());
    assert_eq!(pending(&rows, Mode::Final, true).unwrap()["step"], 20);
    assert_eq!(pending(&rows, Mode::All, false).unwrap()["step"], 20);
    rows[0].1 = Some(Receipt::new(&rows[0].0, "2026-12-19T00:00:00Z", vec![1]).unwrap());
    assert!(pending(&rows, Mode::Final, true).is_none());
    assert_eq!(pending(&rows, Mode::All, true).unwrap()["step"], 10);
}

#[test]
fn deleted_older_weights_leave_the_queue_but_the_newest_never_does() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let store = Store::open(dir.path()).unwrap();
    let context = checkpoints::Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("storage.{}", "c".repeat(64)),
        state_root: "/shared/demo/train/attempts/attempt-001/state".into(),
    };
    let now = "2026-12-23T00:00:00Z";
    for step in [10, 20, 30] {
        let ready = json!({"step":step,"files":[
                {"path":format!("work/step_{step}.pt"),"bytes":1,"sha256":"a".repeat(64)}]});
        store.register(&context, &ready, now).unwrap();
    }
    let rows = || store.list_archived(&context).unwrap();
    let newest = pending(&rows(), Mode::All, true).unwrap().clone();
    assert_eq!(newest["step"], 30);
    let id = newest["checkpoint_id"].as_str().unwrap();
    assert!(matches!(
        withdraw_vanished(&store, &context, id, now),
        Err(Error::CheckpointMissing)
    ));
    let receipt = Receipt::new(&newest, now, vec![1]).unwrap();
    store.record_archive(&context, &receipt).unwrap();
    for step in [20, 10] {
        let doc = pending(&rows(), Mode::All, true).unwrap().clone();
        assert_eq!(doc["step"], step);
        let id = doc["checkpoint_id"].as_str().unwrap();
        // Somebody else writes to the registry just now. That is no conflict.
        let held = Directory::open(&dir.path().join("persistent-checkpoints"), false)
            .unwrap()
            .lock(OsStr::new(".checkpoints.lock"), LockOptions::default())
            .unwrap();
        assert!(matches!(
            withdraw_vanished(&store, &context, id, now),
            Err(Error::Busy)
        ));
        drop(held);
        assert!(matches!(
            withdraw_vanished(&store, &context, id, now),
            Ok(Progress::More)
        ));
    }
    assert!(pending(&rows(), Mode::All, true).is_none());
    assert_eq!(rows().len(), 1);
}

/// A service whose queue holds these actions, and whether the job of each still runs.
fn queued(attempt: &ModelAttempt, actions: &[(&str, bool)]) -> Arc<Service> {
    let service = Arc::new(attempt.reopen());
    let mut queues = service.checkpoint_queue.lock().unwrap();
    for (action, live) in actions {
        queues.schedule(action, None, true);
        queues.mark(action, *live);
    }
    drop(queues);
    service
}
const PATIENCE: Duration = Duration::from_secs(15);

#[test]
fn ended_attempts_do_not_wait_for_the_upload_of_a_running_one() {
    let attempt = ModelAttempt::new("exit 0");
    let service = queued(
        &attempt,
        &[("a-running", true), ("b-ended", false), ("c-ended", false)],
    );
    let (sender, served) = mpsc::channel();
    let (finish, upload) = mpsc::channel::<()>();
    let upload = Arc::new(Mutex::new(upload));
    let workers = service
        .start_checkpoint_workers(move |_, action, _| {
            if action == "a-running" {
                let _ = upload.lock().unwrap().recv_timeout(PATIENCE);
            }
            let _ = sender.send(action.to_owned());
            Ok(None)
        })
        .unwrap();
    let next = || served.recv_timeout(PATIENCE).unwrap();
    assert_eq!([next(), next()], ["b-ended", "c-ended"]);
    finish.send(()).unwrap();
    assert_eq!(next(), "a-running");
    drop(workers);
}

#[test]
fn a_clean_up_does_not_wait_for_the_upload_of_another_ended_attempt() {
    let attempt = ModelAttempt::new("exit 0");
    let service = queued(&attempt, &[("a-ended", false)]);
    let archived = json!({"complete":true,"retention_pending":true});
    service
        .checkpoint_queue
        .lock()
        .unwrap()
        .schedule("b-archived", Some(&archived), true);
    let (sender, served) = mpsc::channel();
    let (finish, upload) = mpsc::channel::<()>();
    let upload = Arc::new(Mutex::new(upload));
    let workers = service
        .start_checkpoint_workers(move |_, action, _| {
            if action == "a-ended" {
                let _ = upload.lock().unwrap().recv_timeout(PATIENCE);
            }
            let _ = sender.send(action.to_owned());
            Ok(None)
        })
        .unwrap();
    let next = || served.recv_timeout(PATIENCE).unwrap();
    assert_eq!(next(), "b-archived");
    finish.send(()).unwrap();
    assert_eq!(next(), "a-ended");
    drop(workers);
}

#[test]
fn an_attempt_that_ends_during_its_upload_is_never_served_twice_at_once() {
    let attempt = ModelAttempt::new("exit 0");
    let service = queued(&attempt, &[("a-job", true)]);
    let (sender, events) = mpsc::channel();
    let (finish, upload) = mpsc::channel::<()>();
    let upload = Arc::new(Mutex::new(upload));
    let workers = service
        .start_checkpoint_workers(move |_, action, _| {
            let _ = sender.send(format!("{action} begins"));
            if action == "a-job" {
                let _ = upload.lock().unwrap().recv_timeout(PATIENCE);
                let _ = sender.send(format!("{action} ends"));
            }
            Ok((action == "a-job").then_some(0))
        })
        .unwrap();
    let next = || events.recv_timeout(PATIENCE).unwrap();
    assert_eq!(next(), "a-job begins");
    {
        // The job ends. The worker of the ended ones meets it first, then the other one.
        let mut queues = service.checkpoint_queue.lock().unwrap();
        queues.mark("a-job", false);
        queues.schedule("b-ended", None, true);
    }
    assert_eq!(next(), "b-ended begins");
    finish.send(()).unwrap();
    assert_eq!([next(), next()], ["a-job ends", "a-job begins"]);
    finish.send(()).unwrap();
    drop(workers);
}

#[test]
fn state_with_unarchived_files_is_looked_at_once_a_day_across_restarts() {
    let attempt = ModelAttempt::new("exit 0");
    let service = attempt.reopen();
    let binding = &attempt.prepared.binding;
    let slot =
        native::attempt_slot(&binding.project, &binding.run_id, &binding.attempt_id).unwrap();
    let state = json!({"attempt_sha256":binding.attempt_sha256,"status":"UNARCHIVED_FILES",
        "readers":[],"keep_steps":[],"pruned":[],"candidates":[],"removed_bytes":0,
        "purge_after":null,"purging":false,"pruning":false});
    service
        .slots
        .replace_regular(
            OsStr::new(&format!("{slot}.retention.json")),
            state.to_string().as_bytes(),
        )
        .unwrap();
    // An earlier release held this state/ and never asked which files hold it.
    let looked_at = json!("2026-12-27T00:00:00Z");
    let pause = |service: &Service| service.retention_pause(&attempt.prepared, &looked_at);
    assert_eq!(pause(&service).unwrap(), None);
    let held = json!({"attempt_sha256":binding.attempt_sha256,"held":true});
    service
        .slots
        .replace_regular(
            OsStr::new(&format!("{slot}.state-files.json")),
            held.to_string().as_bytes(),
        )
        .unwrap();
    let next = |hours: i64| {
        let looked_at = time::OffsetDateTime::now_utc() - time::Duration::hours(hours);
        let looked_at = looked_at
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap();
        let status = json!({"status":"COMPLETE","complete":true,"retention_pending":true,
            "updated_at":looked_at,"attempt_sha256":binding.attempt_sha256});
        service
            .save_checkpoint_status(&attempt.prepared, &status)
            .unwrap();
        service
            .checkpoint_tick(attempt.action(), &AtomicBool::new(false))
            .unwrap()
    };
    let wait = next(2).expect("looked again after two hours");
    assert!((21 * 3600..=22 * 3600).contains(&wait), "{wait}");
    // This Run froze no retention policy, so the look itself ends its queue entry.
    assert_eq!(next(25), None);
}

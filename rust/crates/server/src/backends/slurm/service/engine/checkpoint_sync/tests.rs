use super::*;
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
        assert!(matches!(
            withdraw_vanished(&store, &context, id, now),
            Ok(Progress::More)
        ));
    }
    assert!(pending(&rows(), Mode::All, true).is_none());
    assert_eq!(rows().len(), 1);
}

//! Allocation of a retry, and purge rules.
use super::*;

/// A large archive has many parts, each HEAD crosses regions, and everything else needs
/// this lock.
#[test]
fn complete_does_not_hold_the_service_lock_while_it_asks_the_object_store() {
    let c = DirectUpload::new(Kind::Pai);
    assert_eq!(c.put(&c.archive), 200);
    c.uploaded().unwrap();
    let (reached, arrived) = std::sync::mpsc::channel();
    let (release, wait) = std::sync::mpsc::channel();
    *c.oss.hold.lock().unwrap() = Some((reached, wait));
    std::thread::scope(|scope| {
        let completing = scope.spawn(|| c.complete());
        arrived.recv().unwrap();
        // A Begin takes the lock. It would wait for its deadline if complete held it.
        let started = std::time::Instant::now();
        c.transfer(ml_exp_core::datasets::Command::Begin {
            definition: c.definition.clone(),
        })
        .unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        release.send(()).unwrap();
        assert_eq!(
            completing.join().unwrap().unwrap()["archive_verified"],
            true
        );
    });
}

/// Through the real service to what a job would be created with, for a Run stored with
/// no `scheduling` and for one that froze a choice, on the first Attempt and on a retry.
#[test]
fn a_retry_asks_for_the_allocation_its_run_froze() {
    for (scheduling, expected) in [
        (None, "guaranteed"),
        (Some(json!({"allocation":"allow_idle"})), "allow_idle"),
    ] {
        let f = Fixture::new(Kind::Pai);
        let service = f.open();
        let mut request = json!({"run_id":"train","runtime_id":f.runtime.runtime_id,
            "executor":f.executor,"command":["python","train.py"],
            "resources":{"gpus":1,"cpus":8,"memory_gb":64},"walltime_seconds":300,"seed":42});
        if let Some(scheduling) = scheduling {
            request["scheduling"] = scheduling;
        }
        service
            .create_run("demo", serde_json::from_value(request).unwrap(), T_CREATE)
            .unwrap();
        let slot = |attempt: &str| -> Value {
            let name = native::attempt_slot("demo", "train", attempt).unwrap();
            let path = f
                .settings
                .registry_root
                .join("cloud-submissions/slots")
                .join(format!("{name}.json"));
            serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
        };
        let prepared = f.prepare(&service, "train");
        let action = prepared["submission_id"].as_str().unwrap().to_owned();
        let first = slot("attempt-001");
        assert_eq!(first["execution"]["allocation"], expected);
        let execution: Execution = serde_json::from_value(first["execution"].clone()).unwrap();
        f.provider.bind(&execution.job);
        f.execute(&service, &action).unwrap();
        f.provider.world().terminal = true;
        let retried = service
            .retry(
                &action,
                retry_request("train"),
                T_RECONCILE,
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(retried["attempt_id"], "attempt-002");
        f.prepare(&service, "train");
        assert_eq!(slot("attempt-002")["execution"]["allocation"], expected);
    }
}

#[test]
fn a_preparation_shows_the_allocation_it_will_ask_for() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let view = c
        .open()
        .experiment_prepare("demo", dataset_setup(&c), None)
        .unwrap();
    assert_eq!(
        view["frozen"]["allocation"], "guaranteed",
        "saved before there was a choice"
    );

    let c = CopyFixture::new(Kind::Pai, 3);
    let mut chosen = dataset_setup(&c);
    chosen
        .run
        .insert("scheduling".into(), json!({"allocation":"allow_idle"}));
    let view = c.open().experiment_prepare("demo", chosen, None).unwrap();
    assert_eq!(view["frozen"]["allocation"], "allow_idle");
}

/// A Run that does not copy checkpoints keeps its state/ whoever asks, and a sync job
/// of the Attempt that is not proven ended stands in the way until it is.
#[test]
fn a_run_that_does_not_copy_is_never_purged_and_a_running_sync_blocks() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let (action, _) = c.f.ready(&service, "train");
    c.f.execute(&service, &action).unwrap();
    c.provider.world().rows[0]["Status"] = json!("Failed");
    service
        .refresh(&action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
    let blocked = |unfinished: bool| {
        let view = service
            .purge_state("demo", "train", "attempt-001", unfinished, T_RECONCILE)
            .unwrap();
        assert_eq!(view["status"], "BLOCKED", "{view}");
        view["blocked_by"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    for unfinished in [false, true] {
        let codes = blocked(unfinished);
        assert_eq!(codes[0], "CHECKPOINT_ARCHIVE_NOT_ENABLED");
        assert!(
            !codes.contains(&"ATTEMPT_NOT_TERMINAL".to_owned()),
            "{codes:?}"
        );
        assert!(!codes.contains(&"SYNC_IN_PROGRESS".to_owned()));
    }
    assert_eq!(c.provider.creates(), 1);
    let sync = || {
        service
            .synchronize(
                &action,
                &ml_exp_core::cloud::exchange::Sync {
                    request_id: REQUEST_A.into(),
                    confirmation: format!("SYNC {action}"),
                },
                T_RECONCILE,
                &AtomicBool::new(false),
            )
            .unwrap();
    };
    sync();
    assert_eq!(c.provider.creates(), 2);
    assert!(blocked(false).contains(&"SYNC_IN_PROGRESS".to_owned()));
    // Proven ended once the sync is observed again; observing it creates nothing.
    c.provider.set_state("FAILED");
    sync();
    assert_eq!(c.provider.creates(), 2);
    assert!(!blocked(false).contains(&"SYNC_IN_PROGRESS".to_owned()));
    // The automatic purge looks once, keeps it aside and asks for no job.
    let mut done = std::collections::BTreeSet::new();
    for _ in 0..2 {
        service.purge_pass("2026-10-30T00:00:00Z", &mut done);
    }
    assert_eq!(done.len(), 1);
    assert_eq!(c.provider.creates(), 2);
    assert!(!c.sync_entries().iter().any(|entry| {
        entry["job"]["run_id"]
            .as_str()
            .unwrap()
            .starts_with("maintenance-")
    }));
}

#[test]
fn discard_purge_reclaims_unsynced_dead_run_without_blocking_on_sync_required() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let (action, _) = c.f.ready(&service, "train");
    c.f.execute(&service, &action).unwrap();
    // Still running: even Discard refuses with ATTEMPT_NOT_TERMINAL.
    let while_running = service
        .purge_state_mode(
            "demo",
            "train",
            "attempt-001",
            cloud::service::PurgeMode::Discard,
            T_RECONCILE,
        )
        .unwrap();
    assert_eq!(while_running["status"], "BLOCKED");
    assert_eq!(while_running["blocked_by"], json!(["ATTEMPT_NOT_TERMINAL"]));
    assert_eq!(c.provider.creates(), 1);

    // Job dies without worker finish or sync.
    c.provider.world().rows[0]["Status"] = json!("Stopped");
    service
        .refresh(&action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
    // Unfinished mode still blocks on SYNC_REQUIRED / CHECKPOINT_ARCHIVE_NOT_ENABLED.
    let unfinished = service
        .purge_state("demo", "train", "attempt-001", true, T_RECONCILE)
        .unwrap();
    assert_eq!(unfinished["status"], "BLOCKED");
    assert!(
        unfinished["blocked_by"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "SYNC_REQUIRED"),
        "{unfinished}"
    );
    // Explicit Discard mode succeeds and dispatches the 0-GPU maintenance purge job.
    let discarded = service
        .purge_state_mode(
            "demo",
            "train",
            "attempt-001",
            cloud::service::PurgeMode::Discard,
            T_RECONCILE,
        )
        .unwrap();
    assert_eq!(discarded["status"], "PURGING", "{discarded}");
    assert_eq!(discarded["trigger"], "explicit_discard");
    assert_eq!(c.provider.creates(), 2);
    assert!(c.sync_entries().iter().any(|entry| {
        entry["job"]["run_id"]
            .as_str()
            .unwrap()
            .starts_with("maintenance-")
    }));
}

#[test]
fn usage_excludes_a_misplaced_slot_but_its_pin_still_consumes_quota() {
    let mut f = Fixture::new(Kind::Pai);
    let mut config: Value = serde_json::from_slice(&f.config).unwrap();
    config["checkpoint_archive"] = json!({"policy":{
        "enforce":true, "max_keep_state_per_project":1
    }});
    f.config = serde_json::to_vec(&config).unwrap();
    let service = f.open();
    let (_, execution) = f.ready(&service, "sample");
    let context = execution.package().unwrap().checkpoint_context.unwrap();
    let store = ml_exp_server::checkpoints::Store::open(&f.settings.registry_root).unwrap();
    let doc = store.register(&context, &json!({
        "step":1, "files":[{"path":"checkpoints/step-0001/state.bin","bytes":17,"sha256":"d".repeat(64)}]
    }), T_CREATE).unwrap();
    let receipt =
        ml_exp_core::checkpoints::archive::Receipt::new(&doc, T_CREATE, vec![17]).unwrap();
    store.record_archive(&context, &receipt).unwrap();

    let slots = f.settings.registry_root.join("cloud-submissions/slots");
    let original = native::attempt_slot("demo", "sample", "attempt-001").unwrap();
    let misplaced = native::attempt_slot("demo", "other", "attempt-001").unwrap();
    fs::copy(
        slots.join(format!("{original}.json")),
        slots.join(format!("{misplaced}.json")),
    )
    .unwrap();
    private(
        &slots.join(format!("{misplaced}.json.keep-state.json")),
        &json!({"keep_state":true}),
    );

    let inventory = service.storage_inventory(Some("demo"), true).unwrap();
    let rows = inventory["attempts"].as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["run_id"], "sample");
    assert_eq!(rows[0]["verified_archive_bytes"], 17);
    assert_eq!(rows[0]["keep_state"], false);

    let mut request = f.run_request("next");
    request.keep_state = true;
    request.checkpoint_glob = Some("checkpoints/*.bin".into());
    let error = service.create_run("demo", request, T_CREATE).unwrap_err();
    assert_eq!(error.code, "KEEP_STATE_QUOTA_EXCEEDED");
    assert_eq!(f.provider.creates(), 0);
}

#[test]
fn mounted_by_only_blocks_while_consumer_is_active_and_discard_stops_active_sync() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let (src_action, _) = c.f.ready(&service, "train");
    c.f.execute(&service, &src_action).unwrap();
    c.provider.world().rows[0]["Status"] = json!("Stopped");
    service
        .refresh(&src_action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();

    // Start a downstream consumer Run that mounts `train`'s `state/`.
    let (consumer_action, _) = c.f.ready(&service, "consumer");
    c.f.execute(&service, &consumer_action).unwrap();
    let src_slot = native::attempt_slot("demo", "train", "attempt-001").unwrap();
    private(
        &c.f.settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!("{src_slot}.json.mounted-by.json")),
        &json!({
            "project": "demo",
            "run_id": "train",
            "attempt_id": "attempt-001",
            "consumers": ["demo/consumer"]
        }),
    );

    // `mounted-by` does NOT mark `keep_state = true` in storage inventory, and while
    // `consumer` is still running EVEN `PurgeMode::Discard` protects `train` with
    // `MOUNTED_BY_ACTIVE_RUN`.
    let inv = service.storage_inventory(Some("demo"), true).unwrap();
    let train_row = inv["attempts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["run_id"] == "train")
        .unwrap();
    assert_eq!(train_row["keep_state"], false, "{train_row}");
    assert_eq!(train_row["active_dependents"], json!(["demo/consumer"]));

    let blocked_mount = service
        .purge_state_mode(
            "demo",
            "train",
            "attempt-001",
            cloud::service::PurgeMode::Discard,
            T_RECONCILE,
        )
        .unwrap();
    assert_eq!(blocked_mount["status"], "BLOCKED", "{blocked_mount}");
    assert!(
        blocked_mount["blocked_by"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "MOUNTED_BY_ACTIVE_RUN"),
        "{blocked_mount}"
    );

    // Once `consumer` ends, `MOUNTED_BY_ACTIVE_RUN` clears automatically without unpinning.
    c.provider.world().rows[1]["Status"] = json!("Succeeded");
    service
        .refresh(&consumer_action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
    let inv_after = service.storage_inventory(Some("demo"), true).unwrap();
    let train_after = inv_after["attempts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["run_id"] == "train")
        .unwrap();
    assert_eq!(train_after["keep_state"], false);
    assert_eq!(train_after["active_dependents"], json!([]));

    // Start a CPU sync job on `train` (still running in sync_outbox), then verify
    // `PurgeMode::Discard` (`ml-exp purge --force`) stops the active sync job and
    // proceeds directly to `PURGING` instead of deadlocking on `SYNC_IN_PROGRESS`.
    service
        .synchronize(
            &src_action,
            &ml_exp_core::cloud::exchange::Sync {
                request_id: REQUEST_A.into(),
                confirmation: format!("SYNC {src_action}"),
            },
            T_RECONCILE,
            &AtomicBool::new(false),
        )
        .unwrap();
    let std_blocked = service
        .purge_state("demo", "train", "attempt-001", true, T_RECONCILE)
        .unwrap();
    assert!(
        std_blocked["blocked_by"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "SYNC_IN_PROGRESS"),
        "{std_blocked}"
    );
    let discarded = service
        .purge_state_mode(
            "demo",
            "train",
            "attempt-001",
            cloud::service::PurgeMode::Discard,
            T_RECONCILE,
        )
        .unwrap();
    assert_eq!(discarded["status"], "PURGING", "{discarded}");
}

/// A state/ that only waits for its reader is looked at again, and purged after the whole
/// delay from the end of that reader, so that a stopped Run can still start again from it.
#[test]
fn an_unfinished_state_that_another_run_reads_is_purged_once_that_run_ended() {
    const LATER: &str = "2026-11-05T00:00:00Z";
    const ALMOST: &str = "2026-11-06T23:59:00Z";
    const AFTER_THE_DELAY: &str = "2026-11-07T00:00:00Z";
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let flag = AtomicBool::new(false);
    let (source, _) = c.f.ready_with_archive(&service, "train", true);
    c.f.execute(&service, &source).unwrap();
    c.provider.set_state("CANCELLED");
    service.refresh(&source, T_RECONCILE, &flag).unwrap();
    let (reader, _) = c.f.ready(&service, "reader");
    c.f.execute(&service, &reader).unwrap();
    let slot = native::attempt_slot("demo", "train", "attempt-001").unwrap();
    let slots = c.f.settings.registry_root.join("cloud-submissions/slots");
    let beside = |name: &str| slots.join(format!("{slot}.json.{name}.json"));
    private(
        &beside("mounted-by"),
        &json!({"project":"demo","run_id":"train","attempt_id":"attempt-001",
            "consumers":["demo/reader"]}),
    );
    // A sync delivered everything, although the worker never reported its end.
    private(
        &beside("syncs"),
        &json!({"unfinished_delivered_at":T_RECONCILE,"unfinished_terminal_since":T_RECONCILE}),
    );
    let mut done = std::collections::BTreeSet::new();
    for _ in 0..2 {
        service.purge_pass(LATER, &mut done);
    }
    assert_eq!(c.provider.creates(), 2, "no sync and no purge job");
    c.provider.set_state("SUCCEEDED");
    service.refresh(&reader, LATER, &flag).unwrap();
    for now in [LATER, ALMOST] {
        service.purge_pass(now, &mut done);
        assert_eq!(c.provider.creates(), 2, "{now}");
    }
    service.purge_pass(AFTER_THE_DELAY, &mut done);
    assert_eq!(c.provider.creates(), 3);
    let view = service
        .purge_state("demo", "train", "attempt-001", true, AFTER_THE_DELAY)
        .unwrap();
    assert_eq!(view["status"], "PURGING", "{view}");
    assert_eq!(view["trigger"], "automatic_unfinished");
}

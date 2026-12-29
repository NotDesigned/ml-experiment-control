use super::*;
use crate::backends::slurm::tests::ModelAttempt;
use ml_exp_core::checkpoints;

#[test]
fn mixed_inventory_keeps_slurm_retries_and_counts_hidden_purges() {
    let ended = Some(RunState::Succeeded);
    let mut state = State {
        status: "RECLAIM_UNCONFIRMED".into(),
        purging: true,
        ..State::default()
    };
    assert_eq!(State::storage_label(Some(&state), ended), "PURGE_PENDING");
    state.purging = false;
    state.status = "PURGED".into();
    for live_only in [false, true] {
        let mut inventory = crate::storage_http::Inventory::default();
        inventory.push(
            json!({"project":"demo","run_id":"other","attempt_id":"attempt-001",
            "executor":"cloud-test","state_storage":"ACTIVE","state_bytes":7}),
            live_only,
        );
        for (id, retention) in [("attempt-001", Some(&state)), ("attempt-002", None)] {
            inventory.push(
                json!({"project":"demo","run_id":"train","attempt_id":id,
                "executor":"slurm-test","state_storage":State::storage_label(retention, ended),
                "state_bytes":13}),
                live_only,
            );
        }
        let doc = inventory.finish();
        assert_eq!(
            doc["projects"],
            json!([{"project":"demo","total_attempts":3,
            "active":1,"live":1,"purge_pending":0,"purged":1,"pinned":0,"known_state_bytes":20}])
        );
        let rows = doc["attempts"].as_array().unwrap();
        assert_eq!(rows.len(), if live_only { 2 } else { 3 });
        assert_eq!(rows[0]["attempt_id"], "attempt-002");
        assert_eq!(rows[0]["executor"], "slurm-test");
        if !live_only {
            assert_eq!(rows[2]["state_storage"], "PURGED");
        }
    }
}

#[test]
fn live_inventory_supersedes_stale_empty_scan_without_overriding_holds() {
    let mut state = State {
        status: "NO_CHECKPOINTS".into(),
        ..State::default()
    };
    assert_eq!(state.display_status(0, 0), "NO_CHECKPOINTS");
    assert_eq!(state.display_status(1, 0), "AWAITING_ARCHIVE");
    assert_eq!(state.display_status(3, 2), "AWAITING_ARCHIVE");
    assert_eq!(state.display_status(4, 4), "WATCHING");
    assert_eq!(state.status, "NO_CHECKPOINTS");
    for status in [
        "IN_USE",
        "PRUNING",
        "PURGING",
        "PURGED",
        "UNARCHIVED_FILES",
        "RECLAIM_UNCONFIRMED",
    ] {
        state.status = status.into();
        assert_eq!(state.display_status(3, 2), status);
    }
}

#[test]
fn grace_period_survives_restart_and_never_moves_forward_on_poll() {
    let mut state = State::default();
    assert_eq!(state.remaining(100, DAY), 86400);
    let mut resumed: State = serde_json::from_value(json!(state)).unwrap();
    assert_eq!(resumed.remaining(101, DAY), 86399);
    assert_eq!(resumed.remaining(100 + DAY, DAY), 0);
    assert_eq!(State::default().remaining(100, 0), 0);
}

#[test]
fn no_implicit_upgrade_or_unverified_pruning() {
    let mut manifest =
        json!({"native_creation":{"checkpoint_glob":"*.pt","checkpoint_archive":"all"}});
    assert_eq!(delay(&manifest).unwrap(), None);
    manifest["native_creation"]["state_retention"] = json!({"keep_latest":2,"delay_seconds":86400});
    assert_eq!(delay(&manifest).unwrap(), Some(DAY));
    manifest["native_creation"]["checkpoint_archive"] = json!("final");
    assert!(delay(&manifest).is_err());
    let context = checkpoints::Context {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("sha256:{}", "c".repeat(64)),
        state_root: "/shared/demo/train/attempts/attempt-001/state".into(),
    };
    let mut rows = Vec::new();
    for step in [40, 10, 20, 30] {
        let doc=checkpoints::document(&context,&json!({"step":step,"files":[{"path":format!("step_{step}.pt"),"bytes":1,"sha256":"a".repeat(64)}]})).unwrap();
        let receipt = Receipt::new(&doc, "2026-12-19T00:00:00Z", vec![0]).unwrap();
        rows.push((doc, Some(receipt)));
    }
    let mut state = State::default();
    state.preview(&rows).unwrap();
    assert_eq!(state.keep_steps, [40, 30]);
    assert_eq!(state.candidates.len(), 2);
    state.pruned.append(&mut state.candidates);
    let mut state: State = serde_json::from_value(json!(state)).unwrap();
    state.preview(&rows).unwrap();
    assert!(state.candidates.is_empty());
    assert!(!state.local_available(rows[1].0["checkpoint_id"].as_str()));
    assert!(state.local_available(rows[0].0["checkpoint_id"].as_str()));
    state.purging = true;
    assert!(!state.local_available(None));
    rows[1].1 = None;
    assert!(state.preview(&rows).is_err());
}

#[test]
fn an_unconfirmed_prune_holds_only_the_checkpoints_that_it_named() {
    let set = |id: &str| BTreeSet::from([id.to_owned()]);
    let state = State {
        status: "TRAINING_NOT_SUCCESSFUL".into(),
        pruning: true,
        candidates: set("named"),
        pruned: set("gone"),
        ..State::default()
    };
    assert!(state.local_available(None));
    assert!(state.local_available(Some("latest")));
    assert!(!state.local_available(Some("named")));
    assert!(!state.local_available(Some("gone")));
}

#[test]
fn an_exec_keeps_the_state_it_mounts_and_refuses_state_that_is_being_removed() {
    let attempt = ModelAttempt::with_options(
        "exit 0",
        &json!({"checkpoint_glob":"*.pt","checkpoint_archive":"all",
            "state_retention":{"keep_latest":KEEP,"delay_seconds":DAY}}),
    );
    let service = attempt.reopen();
    let p = &attempt.prepared;
    let mounted = std::slice::from_ref(p);
    let mut state = service.retention_state(p).unwrap();

    let first = service.hold_mounted_state(mounted).unwrap();
    let second = service.hold_mounted_state(mounted).unwrap();
    drop(first);
    assert!(!service.claim_removal(p, &mut state, true).unwrap());
    assert!(!service.retention_state(p).unwrap().purging);
    drop(second);
    assert!(service.claim_removal(p, &mut state, true).unwrap());

    let exec = SlurmExecRequest {
        executor: p.request.intent().target.backend_id.clone(),
        project: Some("demo".into()),
        mount_runs: vec![("base".into(), "train".into())],
        command: vec!["true".into()],
        script: None,
        max_time_seconds: 10,
        env: BTreeMap::new(),
        code_source_id: None,
    };
    for status in ["PURGING", "PURGED"] {
        state.status = status.into();
        state.purging = status == "PURGING";
        service.save_retention(p, &state).unwrap();
        let refused = service.run_ephemeral_exec(exec.clone(), &AtomicBool::new(false));
        assert!(matches!(refused, Err(Error::Admission(_))), "{status}");
    }
    assert!(service.exec_readers.lock().unwrap().is_empty());
}

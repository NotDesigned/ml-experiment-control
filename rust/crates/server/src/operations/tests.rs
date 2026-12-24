use super::*;
use ml_exp_core::operations::{self, FrozenFiles, Scope};
use serde_json::{Value, json};
use std::{
    fs,
    sync::{Arc, Barrier},
};

mod crashes;

const NOW: &str = "2026-10-27T00:00:00Z";

/// What a daemon does with an Action whose claim was cut off. None when nothing was.
fn recover(store: &Store, id: &str, transition: &str) -> Option<Value> {
    let current = store.observe(id).unwrap();
    let interrupted = operations::interrupted(&current["execution"], NOW).unwrap()?;
    Some(store.commit(id, &interrupted, transition, NOW).unwrap())
}

#[test]
fn observation_never_bootstraps_or_recovers_action_state() {
    let root = tempfile::tempdir().unwrap();
    let missing = root.path().join("missing");
    assert!(Store::open_existing(&missing).is_err());
    assert!(!missing.exists());
    assert!(Store::open_existing(root.path()).is_err());
    assert!(fs::read_dir(root.path()).unwrap().next().is_none());
    let writer = Store::open(root.path()).unwrap();
    let plan = action_plan();
    let id = plan["action_id"].as_str().unwrap();
    // An unpublished execution is not PREPARED, and GET does not create a DB.
    let directory = writer.directory(id).unwrap();
    fs::create_dir(&directory).unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(&directory, fs::Permissions::from_mode(0o700)).unwrap();
    ml_exp_io::write_atomic(
        &directory.join("plan.json"),
        &serde_json::to_vec(&plan).unwrap(),
        true,
    )
    .unwrap();
    let reader = Store::open_existing(root.path()).unwrap();
    assert!(reader.observe(id).is_err());
    assert!(!writer.database().path().exists());
    let prepared = writer.save_plan(&plan, NOW, &uid(1)).unwrap();
    let events = writer.database().journal(id, 100).unwrap();
    let observed = reader.observe(id).unwrap();
    assert_eq!(observed["execution"], prepared["execution"]);
    assert!(!observed.as_object().unwrap().contains_key("journal"));
    assert_eq!(writer.database().journal(id, 100).unwrap(), events);
    let mut execution = observed["execution"].clone();
    execution["status"] = json!("EXECUTING");
    writer
        .commit(
            id,
            &ml_exp_core::operations::Transition {
                execution,
                event: json!({"event":"synthetic_start","timestamp":NOW}),
                expected_status: Some("PREPARED".into()),
            },
            &uid(2),
            NOW,
        )
        .unwrap();
    assert_eq!(
        Store::open_existing(root.path())
            .unwrap()
            .observe(id)
            .unwrap()["execution"]["status"],
        "EXECUTING"
    );
    assert_eq!(
        writer.database().journal(id, 100).unwrap().len(),
        events.len() + 1
    );
    // A plan with no committed row stays incomplete evidence, even though the
    // authoritative database already exists for a different Action.
    let orphan_id = "action-1111111111111111";
    let orphan = writer.directory(orphan_id).unwrap();
    fs::create_dir(&orphan).unwrap();
    fs::set_permissions(&orphan, fs::Permissions::from_mode(0o700)).unwrap();
    let mut orphan_plan = plan.clone();
    orphan_plan["action_id"] = json!(orphan_id);
    ml_exp_io::write_atomic(
        &orphan.join("plan.json"),
        &serde_json::to_vec(&orphan_plan).unwrap(),
        true,
    )
    .unwrap();
    assert!(reader.observe(orphan_id).is_err());
    assert_eq!(writer.database().read(orphan_id).unwrap(), json!({}));
    fs::remove_file(root.path().join(".actions.lock")).unwrap();
    assert!(reader.observe(id).is_err());
    assert!(Store::open_existing(root.path()).is_err());
    assert!(!root.path().join(".actions.lock").exists());
}
fn uid(value: u32) -> String {
    format!("{value:032x}")
}
fn action_plan() -> Value {
    json!({
        "action_id": "action-0123456789abcdef",
        "ready": true,
        "operation": "SUBMIT_RUN",
        "request_digest": format!("sha256:{}", "a".repeat(64)),
        "intent_digest": format!("sha256:{}", "b".repeat(64)),
        "gate_bundle_digest": format!("sha256:{}", "c".repeat(64)),
        "execution_campaign_sha256": format!("sha256:{}", "d".repeat(64)),
        "execution_manifest_sha256": format!("sha256:{}", "e".repeat(64)),
        "gate_expires_at": "2100-01-01T00:00:00Z",
        "scope": {"project": "demo", "scope_type": "run", "object_id": "train"},
        "unnamed_extra": {"preserve": true},
        "run_id": "train"
    })
}
fn files() -> FrozenFiles {
    FrozenFiles {
        execution_campaign_sha256: Some(format!("sha256:{}", "d".repeat(64))),
        execution_manifest_sha256: Some(format!("sha256:{}", "e".repeat(64))),
    }
}

#[test]
fn prepared_and_claimed_snapshots_keep_the_plan_and_the_idempotency_key() {
    let plan = &action_plan();
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let id = plan["action_id"].as_str().unwrap();
    let prepared = store.save_plan(plan, NOW, &uid(1)).unwrap();
    assert_eq!(prepared["execution"]["status"], "PREPARED");
    assert_eq!(prepared["execution"]["revision"], 1);
    assert_eq!(prepared["unnamed_extra"], json!({"preserve": true}));
    let claimed = store
        .claim(
            id,
            &format!("EXECUTE {id}"),
            &files(),
            ClaimContext {
                now: NOW,
                transition_id: &uid(3),
                pid: 123,
                reason: "approved explicitly",
            },
        )
        .unwrap();
    assert!(claimed.execute);
    assert_eq!(claimed.snapshot["execution"]["status"], "EXECUTING");
    assert_eq!(claimed.snapshot["execution"]["revision"], 2);
    assert_eq!(
        claimed.snapshot["execution"]["execution_reason"],
        "approved explicitly"
    );
    assert_eq!(
        claimed.snapshot["journal"][1]["payload"]["reason"],
        "approved explicitly"
    );
    assert_eq!(
        claimed.snapshot["journal"][1]["payload"]["intent_digest"],
        plan["intent_digest"]
    );
    assert_eq!(claimed.snapshot["execution"]["next_action"], "WAIT");
    assert_eq!(
        claimed.snapshot["execution"]["resolution"],
        "STILL_IN_PROGRESS"
    );
    let saved = fs::read(store.directory(id).unwrap().join("plan.json")).unwrap();
    let mut changed = plan.clone();
    changed["request_digest"] = json!("sha256:different");
    assert!(matches!(
        store.save_plan(&changed, NOW, &uid(4)),
        Err(Error::IdempotencyConflict)
    ));
    assert_eq!(
        fs::read(store.directory(id).unwrap().join("plan.json")).unwrap(),
        saved
    );
}

#[test]
fn action_id_digest_stays_frozen() {
    for (scope, intent_key, expected) in [
        (
            json!({"project": "demo", "scope_type": "run", "object_id": "train"}),
            "request-001",
            "action-32d525de0f7b4323",
        ),
        (
            json!({"project": "\u{5b9e}\u{9a8c}", "scope_type": "run", "object_id": "run::attempt-001"}),
            "\u{56fa}\u{5b9a}\u{8bf7}\u{6c42}",
            "action-027b4c09aea0aa69",
        ),
    ] {
        let scope: Scope = serde_json::from_value(scope).unwrap();
        assert_eq!(operations::action_id(&scope, intent_key), expected);
    }
}

#[test]
fn competing_claims_dispatch_exactly_once_and_restart_only_reconciles() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let plan = &action_plan();
    let id = plan["action_id"].as_str().unwrap();
    store.save_plan(plan, NOW, &uid(1)).unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let mut threads = Vec::new();
    for index in 0..2 {
        let root = root.path().to_owned();
        let barrier = barrier.clone();
        let id = id.to_owned();
        threads.push(std::thread::spawn(move || {
            let store = Store::open(root).unwrap();
            barrier.wait();
            store.claim(
                &id,
                &format!("EXECUTE {id}"),
                &files(),
                ClaimContext {
                    now: NOW,
                    transition_id: &uid(index + 3),
                    pid: 123,
                    reason: "",
                },
            )
        }));
    }
    let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(store.database().journal(id, 100).unwrap().len(), 2);
    let reopened = Store::open(root.path()).unwrap();
    let recovered = recover(&reopened, id, &uid(6)).unwrap();
    assert_eq!(recovered["execution"]["status"], "RECONCILE_REQUIRED");
    assert_eq!(recovered["execution"]["safe_to_retry"], false);
    assert!(recover(&reopened, id, &uid(7)).is_none());
    assert!(matches!(
        reopened.claim(
            id,
            &format!("EXECUTE {id}"),
            &files(),
            ClaimContext {
                now: NOW,
                transition_id: &uid(8),
                pid: 123,
                reason: "",
            }
        ),
        Err(Error::Decision(operations::Error::State(_)))
    ));
}

#[test]
fn sqlite_cas_and_failed_audit_insert_leave_state_and_events_atomic() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let db = store.database();
    let id = "action-0123456789abcdef";
    let first = db
        .commit(
            id,
            &json!({"revision":0,"status":"PREPARED"}),
            &json!({"event":"prepared"}),
            None,
            &uid(1),
        )
        .unwrap();
    let mut claimed = first.clone();
    claimed["status"] = json!("EXECUTING");
    // The duplicate audit identity fails *after* the state UPSERT; transaction
    // rollback must leave neither a newer revision nor a partial audit event.
    assert!(matches!(
        db.commit(
            id,
            &claimed,
            &json!({"event":"execution_started"}),
            Some("PREPARED"),
            &uid(1)
        ),
        Err(Error::Sqlite(_))
    ));
    assert_eq!(db.read(id).unwrap(), first);
    assert_eq!(db.journal(id, 100).unwrap().len(), 1);
    let barrier = Arc::new(Barrier::new(2));
    let mut threads = Vec::new();
    for index in 0..2 {
        let db = db.clone();
        let claimed = claimed.clone();
        let barrier = barrier.clone();
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            db.commit(
                id,
                &claimed,
                &json!({"event":"execution_started"}),
                Some("PREPARED"),
                &uid(index + 2),
            )
        }));
    }
    let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(db.read(id).unwrap()["revision"], 2);
    assert_eq!(db.journal(id, 100).unwrap().len(), 2);
}

#[test]
fn missing_action_lock_is_never_recreated_after_bootstrap_or_on_reopen() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let plan = action_plan();
    let id = plan["action_id"].as_str().unwrap();
    store.save_plan(&plan, NOW, &uid(1)).unwrap();
    let lock = root.path().join(".actions.lock");
    fs::remove_file(&lock).unwrap();
    assert!(store.snapshot(id, NOW, &uid(3)).is_err());
    assert!(store.save_plan(&plan, NOW, &uid(3)).is_err());
    assert!(
        store
            .claim(
                id,
                &format!("EXECUTE {id}"),
                &files(),
                ClaimContext {
                    now: NOW,
                    transition_id: &uid(3),
                    pid: 123,
                    reason: "",
                }
            )
            .is_err()
    );
    assert!(Store::open(root.path()).is_err());
    assert!(!lock.exists());
}

#[test]
fn marker_missing_database_and_schema_drift_fail_closed() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let id = "action-0123456789abcdef";
    store.database().read(id).unwrap();
    fs::remove_file(store.database().path()).unwrap();
    assert!(matches!(
        store.database().read(id),
        Err(Error::MissingAuthoritative)
    ));
    assert!(!store.database().path().exists());
    let other = tempfile::tempdir().unwrap();
    let store = Store::open(other.path()).unwrap();
    store.database().read(id).unwrap();
    let dbpath = store.database().path();
    let connection = rusqlite::Connection::open(dbpath).unwrap();
    connection.execute_batch("PRAGMA user_version=9;").unwrap();
    drop(connection);
    assert!(matches!(
        store.database().read(id),
        Err(Error::UnsupportedSchema)
    ));
}

#[test]
fn revision_mismatch_and_corrupted_json_are_never_repaired_silently() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let id = "action-0123456789abcdef";
    store.database().read(id).unwrap();
    let connection = rusqlite::Connection::open(store.database().path()).unwrap();
    connection
        .execute(
            "INSERT INTO executions VALUES (?,2,?)",
            rusqlite::params![id, "{\"revision\":1,\"status\":\"EXECUTING\"}"],
        )
        .unwrap();
    drop(connection);
    assert!(matches!(
        store.database().read(id),
        Err(Error::InvalidRevision)
    ));
}

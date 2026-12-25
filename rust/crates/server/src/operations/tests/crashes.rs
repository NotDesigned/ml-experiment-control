//! Crashes, expired gates and unsafe files.
use super::*;

#[test]
fn published_plan_without_initial_execution_can_be_claimed_after_restart() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let plan = &action_plan();
    let id = plan["action_id"].as_str().unwrap();
    fs::create_dir(store.directory(id).unwrap()).unwrap();
    fs::write(
        store.directory(id).unwrap().join("plan.json"),
        serde_json::to_vec(plan).unwrap(),
    )
    .unwrap();
    // The bootstrap row and the claim are two audit events under one request's identity,
    // and event keys are unique, so they must not share a transition ID.
    let claimed = store
        .claim(
            id,
            &format!("EXECUTE {id}"),
            &files(),
            ClaimContext {
                now: NOW,
                transition_id: &uid(1),
                pid: 123,
                reason: "approved after restart",
            },
        )
        .unwrap();
    assert!(claimed.execute);
    assert_eq!(claimed.snapshot["execution"]["status"], "EXECUTING");
    assert_eq!(claimed.snapshot["execution"]["revision"], 2);
    assert_eq!(claimed.snapshot["journal"].as_array().unwrap().len(), 2);
    assert_ne!(
        claimed.snapshot["journal"][0]["transition_id"],
        claimed.snapshot["journal"][1]["transition_id"]
    );
    assert_eq!(claimed.snapshot["journal"][0]["event"], "action_prepared");
    assert_eq!(claimed.snapshot["journal"][1]["transition_id"], uid(1));
}

#[test]
fn a_directory_without_a_plan_blocks_no_other_run_unless_it_was_committed() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let plan = action_plan();
    let id = plan["action_id"].as_str().unwrap();
    store.save_plan(&plan, NOW, &uid(1)).unwrap();
    let scope = |run: &str| -> Scope {
        let mut scope = plan["scope"].clone();
        scope["object_id"] = json!(run);
        serde_json::from_value(scope).unwrap()
    };
    // A stop after the directory was made, or a full disk.
    fs::create_dir(store.directory("action-1111111111111111").unwrap()).unwrap();
    assert!(!store.has_scope_history(&scope("other")).unwrap());
    assert!(store.has_scope_history(&scope("train")).unwrap());
    // A committed Action whose plan is gone may belong to any Run.
    fs::remove_file(store.directory(id).unwrap().join("plan.json")).unwrap();
    assert!(store.has_scope_history(&scope("other")).is_err());
}

#[test]
fn a_claim_past_the_gate_commits_nothing() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let mut plan = action_plan();
    plan["gate_expires_at"] = json!(NOW);
    let id = plan["action_id"].as_str().unwrap();
    let prepared = store.save_plan(&plan, NOW, &uid(1)).unwrap();
    assert!(matches!(
        store.claim(
            id,
            &format!("EXECUTE {id}"),
            &files(),
            ClaimContext {
                now: NOW,
                transition_id: &uid(2),
                pid: 123,
                reason: "",
            },
        ),
        Err(Error::Decision(operations::Error::Expired))
    ));
    assert_eq!(
        store.observe(id).unwrap()["execution"],
        prepared["execution"]
    );
    assert_eq!(store.database().journal(id, 100).unwrap().len(), 1);
    assert!(
        !store
            .directory(id)
            .unwrap()
            .join("execution.claim")
            .exists()
    );
}

#[test]
fn a_plan_that_is_not_ready_cannot_be_claimed() {
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let mut plan = action_plan();
    plan["ready"] = json!(false);
    let id = plan["action_id"].as_str().unwrap();
    assert_eq!(
        store.save_plan(&plan, NOW, &uid(1)).unwrap()["execution"]["status"],
        "BLOCKED"
    );
    assert!(matches!(
        store.claim(
            id,
            &format!("EXECUTE {id}"),
            &files(),
            ClaimContext {
                now: NOW,
                transition_id: &uid(2),
                pid: 123,
                reason: "",
            },
        ),
        Err(Error::Decision(operations::Error::State(_)))
    ));
    assert_eq!(store.observe(id).unwrap()["execution"]["status"], "BLOCKED");
}

#[test]
fn sqlite_crash_fixture_child() {
    let Ok(root) = std::env::var("ML_EXPD_TEST_CRASH_ACTION_DB") else {
        return;
    };
    let root = std::path::PathBuf::from(root);
    let mut connection = rusqlite::Connection::open(root.join("actions.sqlite3")).unwrap();
    let transaction = connection
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .unwrap();
    transaction
        .execute("UPDATE executions SET revision=999,payload='{}'", [])
        .unwrap();
    fs::write(root.join("transaction-started"), b"ready").unwrap();
    loop {
        std::thread::park();
    }
}

#[test]
fn killed_sqlite_writer_rolls_back_uncommitted_state_without_replaying() {
    use std::{
        process::{Child, Command, Stdio},
        time::{Duration, Instant},
    };
    struct Guard(Child);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let plan = action_plan();
    let id = plan["action_id"].as_str().unwrap();
    let before = store.save_plan(&plan, NOW, &uid(1)).unwrap();
    let mut child = Guard(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "operations::tests::crashes::sqlite_crash_fixture_child",
                "--nocapture",
            ])
            .env("ML_EXPD_TEST_CRASH_ACTION_DB", root.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let start = Instant::now();
    while !root.path().join("transaction-started").exists() {
        assert!(
            child.0.try_wait().unwrap().is_none(),
            "crash fixture exited before starting transaction"
        );
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "crash fixture never began transaction"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    child.0.kill().unwrap();
    assert!(!child.0.wait().unwrap().success());
    let reopened = Store::open(root.path()).unwrap();
    assert_eq!(reopened.snapshot(id, NOW, &uid(2)).unwrap(), before);
    assert!(recover(&reopened, id, &uid(3)).is_none());
}

#[cfg(unix)]
#[test]
fn database_marker_and_json_symlinks_or_fifos_are_rejected_without_blocking() {
    use std::{
        os::unix::fs::symlink,
        process::Command,
        time::{Duration, Instant},
    };
    for name in ["actions.sqlite3", ".sqlite-authoritative"] {
        for fifo in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let store = Store::open(root.path()).unwrap();
            let path = root.path().join(name);
            if fifo {
                assert!(
                    Command::new("mkfifo")
                        .arg(&path)
                        .status()
                        .unwrap()
                        .success()
                );
            } else {
                let target = root.path().join("target");
                fs::write(&target, "private target").unwrap();
                symlink(&target, &path).unwrap();
            }
            let start = Instant::now();
            assert!(store.database().read("action-0123456789abcdef").is_err());
            assert!(start.elapsed() < Duration::from_secs(2));
        }
    }
    let root = tempfile::tempdir().unwrap();
    let store = Store::open(root.path()).unwrap();
    let id = "action-0123456789abcdef";
    fs::create_dir(store.directory(id).unwrap()).unwrap();
    let target = root.path().join("foreign.json");
    fs::write(&target, serde_json::to_vec(&action_plan()).unwrap()).unwrap();
    symlink(&target, store.directory(id).unwrap().join("plan.json")).unwrap();
    assert!(store.snapshot(id, NOW, &uid(1)).is_err());
}

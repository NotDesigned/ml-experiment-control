use super::*;
use serde_json::json;
use std::{fs, os::unix::fs::PermissionsExt};

fn context() -> Context {
    Context {
        project: "demo".into(),
        run_id: "trial".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("storage.{}", "c".repeat(64)),
        state_root: "/data/demo/trial/attempt-001/state".into(),
    }
}

fn ready(step: u64, generation: &str, bytes: u64) -> Value {
    json!({
        "step":step,
        "files":[{"path":format!("checkpoints/{generation}/state.bin"),"bytes":bytes,"sha256":"d".repeat(64)}]
    })
}

#[test]
fn registration_is_idempotent_and_reads_exact_attempt() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = Store::open(temp.path()).unwrap();
    let context = context();
    let first = store
        .register(&context, &ready(4, "step-0004", 7), "2026-10-28T00:00:00Z")
        .unwrap();
    assert_eq!(
        store
            .register(&context, &ready(4, "step-0004", 7), "2026-10-28T00:01:00Z")
            .unwrap(),
        first
    );
    assert_eq!(store.list(&context).unwrap(), vec![first.clone()]);
    assert_eq!(
        store
            .read(&context, first["checkpoint_id"].as_str().unwrap())
            .unwrap(),
        Some(first)
    );
}

#[test]
fn a_checkpoint_names_its_attempt_and_a_named_one_is_kept() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = Store::open(temp.path()).unwrap();
    let first = context();
    let second = Context {
        attempt_id: "attempt-002".into(),
        state_root: "/data/demo/trial/attempt-002/state".into(),
        ..context()
    };
    let one = store
        .register(&first, &ready(4, "step-0004", 7), "2026-10-28T00:00:00Z")
        .unwrap();
    let two = store
        .register(&second, &ready(8, "step-0008", 7), "2026-10-28T00:00:00Z")
        .unwrap();
    for (document, attempt) in [(&one, "attempt-001"), (&two, "attempt-002")] {
        let id = document["checkpoint_id"].as_str().unwrap();
        let mut received = checkpoints::Reference {
            run_id: "trial".into(),
            attempt_id: String::new(),
            checkpoint_id: id.into(),
        };
        assert!(resolve(temp.path(), "demo", &mut received).unwrap());
        assert_eq!(received.attempt_id, attempt);
        let mut explicit = received.clone();
        assert!(resolve(temp.path(), "demo", &mut explicit).unwrap());
        assert_eq!(explicit, received);
        // A named Attempt is never replaced: the exact read refuses a wrong one.
        let mut wrong = checkpoints::Reference {
            attempt_id: "attempt-009".into(),
            ..received.clone()
        };
        assert!(resolve(temp.path(), "demo", &mut wrong).unwrap());
        assert_eq!(wrong.attempt_id, "attempt-009");
    }
    let unknown = format!("checkpoint.{}", "f".repeat(64));
    for (project, run) in [("demo", "trial"), ("demo", "other"), ("else", "trial")] {
        let mut reference = checkpoints::Reference {
            run_id: run.into(),
            attempt_id: String::new(),
            checkpoint_id: unknown.clone(),
        };
        assert!(!resolve(temp.path(), project, &mut reference).unwrap());
        assert!(reference.unresolved());
    }
    let mut restart: ml_exp_core::first_submission::native::retry::Request =
        serde_json::from_value(json!({"restart_from":{"run_id":"trial"}})).unwrap();
    assert!(resolve_retry(temp.path(), "demo", "attempt-002", &mut restart).unwrap());
    assert_eq!(restart.restart_from.unwrap().attempt_id, "attempt-002");
    let empty = tempfile::tempdir().unwrap();
    fs::set_permissions(empty.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let mut reference = checkpoints::Reference {
        run_id: "trial".into(),
        attempt_id: String::new(),
        checkpoint_id: unknown,
    };
    assert!(!resolve(empty.path(), "demo", &mut reference).unwrap());
}

#[test]
fn an_archive_receipt_is_kept_once_beside_its_document() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = Store::open(temp.path()).unwrap();
    let context = context();
    let document = store
        .register(&context, &ready(4, "step-0004", 7), "2026-10-28T00:00:00Z")
        .unwrap();
    let id = document["checkpoint_id"].as_str().unwrap().to_owned();
    let id = id.as_str();
    assert_eq!(
        store.archived(&context, id).unwrap(),
        Some((document.clone(), None))
    );
    let receipt =
        checkpoints::archive::Receipt::new(&document, "2026-11-08T00:00:00Z", vec![7]).unwrap();
    assert_eq!(store.record_archive(&context, &receipt).unwrap(), receipt);
    let later =
        checkpoints::archive::Receipt::new(&document, "2026-11-09T00:00:00Z", vec![7]).unwrap();
    assert_eq!(store.record_archive(&context, &later).unwrap(), receipt);
    assert_eq!(
        store.list_archived(&context).unwrap(),
        vec![(document.clone(), Some(receipt.clone()))]
    );
    // The receipt is not a checkpoint document and is never listed as one.
    assert_eq!(store.list(&context).unwrap(), vec![document]);
    let mut wrong = receipt.clone();
    wrong.bytes = 8;
    assert!(store.record_archive(&context, &wrong).is_err());
    // A stop between publication and sealing: the receipt is sealed on the next read.
    let path = temp.path().join(format!(
        "persistent-checkpoints/demo/trial/attempt-001/archive.{id}.json"
    ));
    assert_eq!(store.verified_archive_bytes(&context).unwrap(), Some(7));
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(store.verified_archive_bytes(&context).is_err());
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        store.archived(&context, id).unwrap().unwrap().1,
        Some(receipt)
    );
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o400
    );
}

#[test]
fn a_stop_before_a_document_is_sealed_does_not_block_its_attempt() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = Store::open(temp.path()).unwrap();
    let context = context();
    let now = "2026-10-28T00:00:00Z";
    let first = store
        .register(&context, &ready(1, "step-1", 7), now)
        .unwrap();
    let id = first["checkpoint_id"].as_str().unwrap();
    let path = temp.path().join(format!(
        "persistent-checkpoints/demo/trial/attempt-001/{id}.json"
    ));
    let mode = || fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    // The worker sends the same packet again, and then the next one.
    let again = store.register(&context, &ready(1, "step-1", 7), "2026-10-28T00:01:00Z");
    assert_eq!(again.unwrap(), first);
    assert_eq!(mode(), 0o400);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    store
        .register(&context, &ready(2, "step-2", 7), now)
        .unwrap();
    assert_eq!(store.list(&context).unwrap().len(), 2);
    assert_eq!(mode(), 0o400);
    // Another content under this name stays refused, and stays as it was found.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&path, b"{}").unwrap();
    assert!(matches!(store.list(&context), Err(Error::Document)));
    assert_eq!(mode(), 0o600);
}

#[test]
fn archive_usage_is_unknown_after_withdrawal_before_deletion() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = Store::open(temp.path()).unwrap();
    let context = context();
    let now = "2026-10-28T00:00:00Z";
    for step in 1..=3 {
        let doc = store
            .register(&context, &ready(step, &format!("step-{step}"), step), now)
            .unwrap();
        if step == 3 {
            break;
        }
        let receipt = checkpoints::archive::Receipt::new(&doc, now, vec![step]).unwrap();
        store.record_archive(&context, &receipt).unwrap();
    }
    assert_eq!(store.verified_archive_bytes(&context).unwrap(), Some(3));
    let docs = store.list_archived(&context).unwrap();
    let receipt = docs
        .iter()
        .find_map(|(_, receipt)| receipt.as_ref())
        .unwrap();
    store
        .withdraw(&context, &receipt.checkpoint_id, &"a".repeat(64))
        .unwrap();
    assert_eq!(store.verified_archive_bytes(&context).unwrap(), None);
}

#[test]
fn generation_collision_and_corrupt_receipt_fail_closed() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path()).unwrap();
    let context = context();
    let first = store
        .register(&context, &ready(4, "step-0004", 7), "2026-10-28T00:00:00Z")
        .unwrap();
    assert!(matches!(
        store.register(&context, &ready(5, "step-0004", 8), "2026-10-28T00:00:00Z"),
        Err(Error::GenerationConflict {
            same_weights: false
        })
    ));
    let path = temp.path().join(format!(
        "persistent-checkpoints/demo/trial/attempt-001/{}.json",
        first["checkpoint_id"].as_str().unwrap()
    ));
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&path, b"{}").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
    assert!(matches!(store.list(&context), Err(Error::Document)));
}

#[test]
fn withdraw_vanished_allows_older_unarchived_only_when_newer_step_exists() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = Store::open(temp.path()).unwrap();
    let context = context();
    let older = store
        .register(
            &context,
            &ready(1000, "step-1000", 7),
            "2026-10-28T00:00:00Z",
        )
        .unwrap();
    let older_id = older["checkpoint_id"].as_str().unwrap();
    // Cannot withdraw when it is the latest step.
    assert!(
        !store
            .withdraw_vanished(&context, older_id, "2026-10-28T00:01:00Z")
            .unwrap()
    );
    // Register a newer step: now the older unarchived step can be withdrawn.
    let newer = store
        .register(
            &context,
            &ready(2000, "step-2000", 7),
            "2026-10-28T00:02:00Z",
        )
        .unwrap();
    let newer_id = newer["checkpoint_id"].as_str().unwrap();
    assert!(
        store
            .withdraw_vanished(&context, older_id, "2026-10-28T00:03:00Z")
            .unwrap()
    );
    // Latest step still cannot be withdrawn.
    assert!(
        !store
            .withdraw_vanished(&context, newer_id, "2026-10-28T00:04:00Z")
            .unwrap()
    );
    let listed = store.list_archived(&context).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].0["checkpoint_id"], newer_id);
}

use std::fs;

use ml_exp_core::records::{Event, JsonlImporter, Scope, normalized_metric};
use rusqlite::Connection;
use serde_json::{Value, json};

use super::{Error, Store};
use crate::deletion::RunFence;

mod bounds;
mod cases;
mod derived_rows;
mod importing;
use bounds::derived_file;
use cases::import_cases;
use importing::{
    Encoding, ImportCase, PLAIN, diagnostic_row, encoded, encoded_as, failed_observation,
    invalid_value_case, long_history, metric_row, oversized_then_empty, padded_line, plain_line,
    plain_observation, small_observation,
};

const SEED: &str = "0123456789abcdef0123456789abcdef";
fn metric(value: f64, step: u64) -> Value {
    normalized_metric(
        &json!({"name":"custom/loss","unit":"nats/token","value":value,"step":step}),
        &json!({}),
    )
    .unwrap()
}
fn event(id: &str, payload: Value) -> Event {
    Event {
        event_id: id.into(),
        payload,
    }
}
fn bound(store: &Store, run: &str, route: Value, config: Value) -> String {
    let guard = store.guard("demo", run).unwrap();
    store.bind(&guard, &route, &config).unwrap();
    store.scope(&guard, "attempt-001").unwrap()
}
fn enabled() -> Value {
    json!({"enabled":true,"entity":"fixture-team","project":"fixture-science"})
}

#[test]
fn frozen_binding_batch_atomicity_and_metric_dedup_preserve_event_identities() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", enabled(), json!({}));
    let guard = store.guard("demo", "run-a").unwrap();
    let payload = metric(2.5, 1);
    assert_eq!(
        store
            .append(&guard, &scope, &[event("m1", payload.clone())])
            .unwrap(),
        1
    );
    assert_eq!(
        store
            .append(
                &guard,
                &scope,
                &[event("m1", payload.clone()), event("archive-copy", payload)]
            )
            .unwrap(),
        1
    );
    assert_eq!(
        store.events(&guard, &scope, 0, 128).unwrap()[0].event_id,
        "m1"
    );
    assert_eq!(
        store
            .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
            .unwrap()[0]["value"],
        2.5
    );
    assert!(matches!(
        store.append(
            &guard,
            &scope,
            &[
                event("new", json!({"kind":"lifecycle","data":{}})),
                event("m1", metric(9.0, 1))
            ]
        ),
        Err(Error::EventConflict)
    ));
    assert_eq!(store.total(&guard, &scope).unwrap(), 1);
    assert!(matches!(
        store.append(&guard, &scope, &[event("archive-copy", metric(9.0, 1))]),
        Err(Error::EventConflict)
    ));
    // The skipped content duplicate still permanently owns its event ID.
    let connection = Connection::open(store.path()).unwrap();
    assert_eq!(
        connection
            .query_row("SELECT COUNT(*) FROM event_ids", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        2
    );
    assert!(matches!(
        store.bind(&guard, &json!({"enabled":false}), &json!({})),
        Err(Error::FrozenIdentity)
    ));
    let unknown = Scope::new("demo", "run-a", "attempt-999")
        .encoded()
        .unwrap();
    assert!(matches!(
        store.append(&guard, &unknown, &[event("orphan", metric(1.0, 1))]),
        Err(Error::Scope)
    ));
    let second = Store::open(temp.path(), "ffffffffffffffffffffffffffffffff").unwrap();
    assert!(matches!(
        second.append(&guard, &scope, &[event("wrong-store", metric(1.0, 1))]),
        Err(Error::Guard)
    ));
}

#[test]
fn a_publication_cursor_stays_in_its_journal_and_never_deletes_canonical_records() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", enabled(), json!({}));
    let guard = store.guard("demo", "run-a").unwrap();
    store
        .append(
            &guard,
            &scope,
            &[
                event("m1", metric(2.5, 1)),
                event(
                    "state",
                    json!({"kind":"lifecycle","data":{"state":"RUNNING"}}),
                ),
            ],
        )
        .unwrap();
    assert_eq!(store.pending(&guard).unwrap().len(), 1);
    let id = store.scope_status(&guard, &scope).unwrap().unwrap()["wandb_id"]
        .as_str()
        .unwrap()
        .to_owned();
    // Another W&B id (a rebuild moved the scope) or a cursor past the journal.
    for (wandb_id, through) in [("foreign", 1), (id.as_str(), 3), (id.as_str(), -1)] {
        assert!(matches!(
            store.advance_publication(&guard, &scope, wandb_id, through, false, "bad"),
            Err(Error::Confirmation)
        ));
        assert_eq!(
            store.scope_status(&guard, &scope).unwrap().unwrap()["confirmed"],
            0
        );
    }
    store
        .advance_publication(&guard, &scope, &id, 1, false, "t1")
        .unwrap();
    let state = store.scope_status(&guard, &scope).unwrap().unwrap();
    assert_eq!(state["confirmed"], 1);
    assert_eq!(state["status"], "PENDING");
    store
        .advance_publication(&guard, &scope, &id, 2, false, "t2")
        .unwrap();
    assert_eq!(
        store.scope_status(&guard, &scope).unwrap().unwrap()["status"],
        "SYNCED"
    );
    assert_eq!(store.pending(&guard).unwrap().len(), 1); // The display is still to send.
    store
        .advance_publication(&guard, &scope, &id, 2, true, "t3")
        .unwrap();
    assert!(store.pending(&guard).unwrap().is_empty());
    let before = store.events(&guard, &scope, 0, 128).unwrap();
    assert!(matches!(
        store.advance_publication(&guard, &scope, &id, 1, false, "stale"),
        Err(Error::Confirmation)
    ));
    assert_eq!(store.events(&guard, &scope, 0, 128).unwrap(), before);
    store
        .append(&guard, &scope, &[event("m2", metric(1.5, 2))])
        .unwrap();
    assert_eq!(
        store.scope_status(&guard, &scope).unwrap().unwrap()["status"],
        "PENDING"
    );
    store
        .publication_failure(&guard, &scope, "PUBLISHER_UNAVAILABLE", "t4")
        .unwrap();
    let state = store.scope_status(&guard, &scope).unwrap().unwrap();
    assert_eq!(state["confirmed"], 2);
    assert_eq!(state["failures"], 1);
    assert_eq!(store.total(&guard, &scope).unwrap(), 3);
    assert_eq!(
        store
            .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn deletion_fences_proven_companions_and_keeps_independent_suffix_runs() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    for run in ["run-a", "run-a--preparation", "run-a--backfill"] {
        let config = if run == "run-a" {
            json!({})
        } else {
            json!({"ml_expd":{"run_id":"run-a","record_type":run.rsplit("--").next().unwrap()}})
        };
        let scope = bound(&store, run, enabled(), config);
        let guard = store.guard("demo", run).unwrap();
        store
            .append(&guard, &scope, &[event("m1", metric(2.5, 1))])
            .unwrap();
    }
    RunFence::new(temp.path())
        .mark("demo", "run-a", &serde_json::Map::new(), "t1")
        .unwrap();
    for run in ["run-a", "run-a--preparation", "run-a--backfill"] {
        assert!(store.guard("demo", run).is_err());
    }
    for run in ["trial", "trial--preparation", "trial--backfill"] {
        let scope = bound(
            &store,
            run,
            json!({"enabled":false}),
            json!({"ml_expd":{"run_id":run}}),
        );
        let guard = store.guard("demo", run).unwrap();
        store
            .append(
                &guard,
                &scope,
                &[event("real", json!({"kind":"lifecycle","data":{}}))],
            )
            .unwrap();
    }
    RunFence::new(temp.path())
        .mark("demo", "trial", &serde_json::Map::new(), "t4")
        .unwrap();
    for run in ["trial--preparation", "trial--backfill"] {
        let guard = store.guard("demo", run).unwrap();
        let scope = store.scope(&guard, "attempt-001").unwrap();
        store
            .append(
                &guard,
                &scope,
                &[event("late", json!({"kind":"lifecycle","data":{}}))],
            )
            .unwrap();
        assert_eq!(store.total(&guard, &scope).unwrap(), 2);
    }
    let guard = store.guard("demo", "trial--newalias").unwrap();
    assert!(matches!(
        store.bind(
            &guard,
            &enabled(),
            &json!({"ml_expd":{"run_id":"trial","record_type":"backfill"}})
        ),
        Ok(())
    )); // No suffix proof.
}

#[test]
fn new_companion_bind_cannot_bypass_an_already_fenced_parent() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    RunFence::new(temp.path())
        .mark("demo", "parent", &serde_json::Map::new(), "t1")
        .unwrap();
    let guard = store.guard("demo", "parent--preparation").unwrap();
    assert!(
        store
            .bind(
                &guard,
                &enabled(),
                &json!({"ml_expd":{"run_id":"parent","record_type":"preparation"}})
            )
            .is_err()
    );
    assert!(store.binding(&guard).unwrap().is_none());
}

#[test]
fn readonly_constructor_and_reads_do_not_create_or_migrate_journal_state() {
    let temp = tempfile::tempdir().unwrap();
    let absent = temp.path().join("absent");
    let missing = Store::read_only(&absent);
    assert!(missing.guard("demo", "run-a").is_err());
    assert!(!absent.exists());
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", json!({"enabled":false}), json!({}));
    {
        let guard = store.guard("demo", "run-a").unwrap();
        store
            .append(&guard, &scope, &[event("m1", metric(1.0, 1))])
            .unwrap();
    }
    let before = fs::read(store.path()).unwrap();
    let readonly = Store::read_only(temp.path());
    let guard = readonly.guard("demo", "run-a").unwrap();
    assert_eq!(readonly.events(&guard, &scope, 0, 128).unwrap().len(), 1);
    assert!(matches!(
        readonly.scope(&guard, "attempt-002"),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(
        readonly.bind(&guard, &enabled(), &json!({})),
        Err(Error::ReadOnly)
    ));
    assert_eq!(before, fs::read(store.path()).unwrap());
    drop(guard);
    fs::remove_file(temp.path().join(".run-deletion.lock")).unwrap();
    assert!(readonly.guard("demo", "run-a").is_err());
    assert!(store.guard("demo", "run-a").is_err());
    assert!(!temp.path().join(".run-deletion.lock").exists());
}

#[test]
fn list_reads_only_the_recent_metric_batches_in_journal_order() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", enabled(), json!({}));
    let guard = store.guard("demo", "run-a").unwrap();
    let events = (1..=20)
        .map(|step| event(&format!("m{step}"), metric(1.0, step)))
        .collect::<Vec<_>>();
    store.append(&guard, &scope, &events).unwrap();
    let tail = store.recent_metric_observations(&guard, &scope).unwrap();
    assert_eq!(tail.len(), 16);
    assert_eq!(tail[0]["step"], 5);
    assert_eq!(tail[15]["step"], 20);
}

#[test]
fn checkpoint_results_keep_the_cached_training_point_across_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", enabled(), json!({}));
    {
        let guard = store.guard("demo", "run-a").unwrap();
        let point = |name: &str, step: u64| {
            normalized_metric(
                &json!({"name":name,"step":step,"value":1.0,"unit":"1"}),
                &json!({}),
            )
            .unwrap()
        };
        store
            .append(&guard, &scope, &[event("train", point("train/loss", 100))])
            .unwrap();
        let rows = (0..25)
            .map(|i| event(&format!("e{i}"), point(&format!("eval/v{i}"), 50)))
            .collect::<Vec<_>>();
        store.append(&guard, &scope, &rows).unwrap();
    }
    let reader = Store::read_only(temp.path());
    let guard = reader.guard("demo", "run-a").unwrap();
    assert_eq!(
        reader.cached_training(&guard, &scope).unwrap().unwrap()["step"],
        100
    );
    assert_eq!(
        reader.tracking_scopes(&guard).unwrap()[0]["metrics"]["latest_step"],
        100
    );
    assert_eq!(
        reader
            .latest_metric_observation(&guard, &scope)
            .unwrap()
            .unwrap()["observation"]["step"],
        50
    );
}

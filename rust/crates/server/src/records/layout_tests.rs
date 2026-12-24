//! The keyed, compact journal layout and the offline migration to it.
use std::{
    fs,
    io::Write as _,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

use ml_exp_core::records::{self, Event, Scope, normalized_metric};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{DerivedBatch, Error, EventRow, Store, WandbRebuild, layout, migrate};
use crate::deletion::RunFence;

mod migration;

const SEED: &str = "0123456789abcdef0123456789abcdef";
const PROJECT: &str = "slowrun-language-models";
const AT: &str = "2026-11-14T00:00:00Z";
/// The journal schema before the keyed layout, as the old server created it.
const LEGACY_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (project TEXT, run TEXT, route TEXT NOT NULL, config TEXT NOT NULL, PRIMARY KEY(project,run));
CREATE TABLE IF NOT EXISTS scopes (
 id TEXT PRIMARY KEY, project TEXT, run TEXT, attempt TEXT, wandb_id TEXT NOT NULL,
 confirmed INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'PENDING', error TEXT,
 last_attempt_at TEXT,last_confirmed_at TEXT,failures INTEGER NOT NULL DEFAULT 0,
 display_version INTEGER NOT NULL DEFAULT 0,display_confirmed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS events (scope TEXT,seq INTEGER,event_id TEXT,payload TEXT NOT NULL,dedup TEXT,
 PRIMARY KEY(scope,seq),UNIQUE(scope,event_id),UNIQUE(scope,dedup));
CREATE TABLE IF NOT EXISTS event_ids (scope TEXT,event_id TEXT,digest TEXT NOT NULL,PRIMARY KEY(scope,event_id));
CREATE TABLE IF NOT EXISTS native_publications (scope TEXT PRIMARY KEY,state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS derived_events (scope TEXT,seq INTEGER,event_id TEXT,payload TEXT NOT NULL,batch TEXT NOT NULL,
 PRIMARY KEY(scope,seq),UNIQUE(scope,event_id));
CREATE TABLE IF NOT EXISTS derived_batches (scope TEXT,sha256 TEXT,submitted_at TEXT NOT NULL,
 first INTEGER NOT NULL,last INTEGER NOT NULL,records INTEGER NOT NULL,PRIMARY KEY(scope,sha256));
CREATE TABLE IF NOT EXISTS wandb_rebuilds (scope TEXT,ordinal INTEGER,sha256 TEXT NOT NULL,names TEXT NOT NULL,
 audit TEXT NOT NULL,old_wandb_id TEXT NOT NULL,new_wandb_id TEXT NOT NULL UNIQUE,requested_at TEXT NOT NULL,
 finished_at TEXT,previous_state TEXT,PRIMARY KEY(scope,ordinal),UNIQUE(scope,old_wandb_id,sha256));
CREATE TABLE IF NOT EXISTS mlflow_publications (scope TEXT PRIMARY KEY,state TEXT NOT NULL);
"#;
/// Every table that keeps its layout, copied verbatim into an old-layout file.
const PLAIN: [&str; 7] = [
    "meta",
    "runs",
    "scopes",
    "native_publications",
    "derived_batches",
    "wandb_rebuilds",
    "mlflow_publications",
];
const KEYED_ROWS: &str = "SELECT k.scope,e.seq,e.event_id,e.form,e.payload,CASE WHEN e.dedup IS NULL THEN NULL ELSE lower(hex(e.dedup)) END FROM events e JOIN scope_keys k USING(scope_key) ORDER BY k.scope,e.seq";
const KEYED_IDS: &str = "INSERT INTO event_ids SELECT k.scope,i.event_id,lower(hex(i.digest)) FROM keyed.event_ids i JOIN keyed.scope_keys k USING(scope_key)";
const KEYED_DERIVED: &str = "INSERT INTO derived_events SELECT k.scope,d.seq,d.event_id,d.payload,d.batch FROM keyed.derived_events d JOIN keyed.scope_keys k USING(scope_key)";

/// What production configs freeze: a protocol identity, beside the worker source.
fn config() -> Value {
    let protocol = format!("sha256:{}", "ab".repeat(32));
    json!({"ml_expd":{"evaluation":{"protocol_id":protocol}}})
}
/// One worker metric row, its observation normalized as the worker does.
fn metric(step: u64, loss: f64) -> Value {
    let record = json!({"name":"train/loss","unit":"nats/token","value":loss,"step":step,
        "timestamp":AT});
    normalized_metric(&record, &config()).unwrap()
}
/// A row with one observation per metric field.
fn metrics(step: u64, loss: f64, accuracy: f64) -> Value {
    let record = json!({"train/loss":loss,"eval/accuracy":accuracy,"step":step,"timestamp":AT});
    normalized_metric(&record, &config()).unwrap()
}
fn lifecycle(phase: &str, state: &str) -> Value {
    json!({"kind":"lifecycle","data":{"phase":phase,"state":state,"timestamp":AT}})
}
fn event(id: &str, payload: Value) -> Event {
    Event {
        event_id: id.into(),
        payload,
    }
}
fn route() -> Value {
    json!({"enabled":true,"entity":"fixture-team","project":"fixture-science",
        "mlflow":{"enabled":true,"experiment":"fixture-experiment"}})
}
fn bound(store: &Store, run: &str, route: &Value, attempt: &str) -> String {
    let guard = store.guard(PROJECT, run).unwrap();
    store.bind(&guard, route, &config()).unwrap();
    store.scope(&guard, attempt).unwrap()
}
/// What a reader got from a full row before: its canonical text, parsed.
fn as_read(payload: &Value) -> String {
    let text = records::encoded(payload).unwrap();
    serde_json::to_string(&serde_json::from_str::<Value>(&text).unwrap()).unwrap()
}
fn text(value: &Value) -> String {
    serde_json::to_string(value).unwrap()
}
fn forms(path: &Path) -> Vec<(i64, Option<i64>)> {
    let connection = Connection::open(path).unwrap();
    let mut statement = connection
        .prepare("SELECT seq,form FROM events ORDER BY scope_key,seq")
        .unwrap();
    statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn compact_and_full_rows_read_back_exactly_and_keep_their_identities() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", &route(), "attempt-001");
    let guard = store.guard(PROJECT, "run-a").unwrap();
    let mut written = vec![
        event("worker.metrics.1", metric(1, 2.5)),
        event("worker.metrics.2", metrics(2, 2.25, 0.5)),
        event("worker.lifecycle.1", lifecycle("TRAINING", "RUNNING")),
    ];
    // An observation without a template field is stored as full text.
    let mut partial = metric(3, 2.0);
    partial["observations"][0]
        .as_object_mut()
        .unwrap()
        .remove("unit");
    written.push(event("worker.metrics.3", partial));
    // A field that differs from the template is kept in the compact row.
    let mut other = metric(4, 1.75);
    other["observations"][0]["protocol_id"] = json!("protocol.other");
    written.push(event("worker.metrics.4", other));
    assert_eq!(store.append(&guard, &scope, &written).unwrap(), 5);

    // A full row written before compaction existed, as a migration copies one.
    let old = event("worker.metrics.5", metric(5, 1.5));
    let prepared = records::prepare_event(&old).unwrap();
    let digest = layout::digest_bytes(&prepared.checksum).unwrap();
    let connection = Connection::open(store.path()).unwrap();
    let key: i64 = connection
        .query_row(
            "SELECT scope_key FROM scope_keys WHERE scope=?",
            [&scope],
            |row| row.get(0),
        )
        .unwrap();
    connection
        .execute(
            "INSERT INTO event_ids VALUES (?,?,?)",
            params![key, old.event_id, digest],
        )
        .unwrap();
    connection
        .execute(
            "INSERT INTO events VALUES (?,6,?,NULL,?,?)",
            params![key, old.event_id, prepared.body, digest],
        )
        .unwrap();
    drop(connection);
    written.push(old.clone());
    // A compact row after the full one.
    written.push(event("worker.metrics.6", metrics(6, 1.25, 0.75)));
    assert_eq!(store.append(&guard, &scope, &written[6..]).unwrap(), 7);

    let compact = Some(layout::COMPACT);
    assert_eq!(
        forms(store.path()),
        vec![
            (1, compact),
            (2, compact),
            (3, None),
            (4, None),
            (5, compact),
            (6, None),
            (7, compact),
        ]
    );
    // Every reader gets exactly what it got from the full text.
    let rows = store.events(&guard, &scope, 0, 100).unwrap();
    assert_eq!(rows.len(), written.len());
    for (row, event) in rows.iter().zip(&written) {
        assert_eq!(row.event_id, event.event_id);
        assert_eq!(text(&row.payload), as_read(&event.payload));
    }
    let bounded = store.events_bounded(&guard, &scope, 0, 100, 1).unwrap();
    assert_eq!(bounded.len(), 1);
    let full = records::encoded(&written[0].payload).unwrap().len();
    let two = full + records::encoded(&written[1].payload).unwrap().len();
    let bounded = store.events_bounded(&guard, &scope, 0, 100, two).unwrap();
    assert_eq!(bounded.len(), 2);
    assert_eq!(
        store.event_id(&guard, &scope, 6).unwrap().unwrap(),
        old.event_id
    );
    let observations: Vec<Value> = written
        .iter()
        .filter(|event| event.payload["kind"] == "metrics")
        .flat_map(|event| {
            let read: Value = serde_json::from_str(&as_read(&event.payload)).unwrap();
            read["observations"].as_array().unwrap().clone()
        })
        .collect();
    let history = store
        .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
        .unwrap();
    assert_eq!(text(&json!(history)), text(&json!(observations)));
    let budget: usize = written
        .iter()
        .filter(|event| event.payload["kind"] == "metrics")
        .map(|event| records::encoded(&event.payload).unwrap().len())
        .sum();
    let count = observations.len();
    let bounded = store
        .metric_records_bounded(&guard, "attempt-001", budget, count)
        .unwrap();
    assert_eq!(text(&json!(bounded)), text(&json!(observations)));
    // Restored bytes count, as the full text counted before.
    let over = store.metric_records_bounded(&guard, "attempt-001", budget - 1, count);
    assert!(over.is_err());
    let latest = store
        .latest_metric_observation(&guard, &scope)
        .unwrap()
        .unwrap();
    assert_eq!(
        text(&latest["observation"]),
        text(observations.last().unwrap())
    );
    assert_eq!(latest["sequence"], 7);
    assert_eq!(
        store.latest_lifecycle(&guard, &scope).unwrap()["phase"],
        "TRAINING"
    );

    // Idempotent re-append and content dedup, on both sides of compaction.
    assert_eq!(store.append(&guard, &scope, &written).unwrap(), 7);
    let copies: Vec<Event> = [0, 1, 5, 6]
        .iter()
        .map(|index| event(&format!("copy.{index}"), written[*index].payload.clone()))
        .collect();
    assert_eq!(store.append(&guard, &scope, &copies).unwrap(), 7);
    for index in [0, 5] {
        let changed = event(&written[index].event_id, metric(99, 9.0));
        assert!(matches!(
            store.append(&guard, &scope, &[changed]),
            Err(Error::EventConflict)
        ));
    }
    assert_eq!(store.total(&guard, &scope).unwrap(), 7);
    let connection = Connection::open(store.path()).unwrap();
    let ids: i64 = connection
        .query_row("SELECT COUNT(*) FROM event_ids", [], |row| row.get(0))
        .unwrap();
    assert_eq!(ids, 11, "skipped content duplicates still own their IDs");
}

/// Write `events` as the old server's `append` did, in the old layout.
fn legacy_append(connection: &Connection, scope: &str, events: &[Event]) {
    let mut seq: i64 = connection
        .query_row(
            "SELECT COALESCE(MAX(seq),0) FROM events WHERE scope=?",
            [scope],
            |row| row.get(0),
        )
        .unwrap();
    for event in events {
        let prepared = records::prepare_event(event).unwrap();
        let known: bool = connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM event_ids WHERE scope=? AND event_id=?)",
                params![scope, prepared.event_id],
                |row| row.get(0),
            )
            .unwrap();
        if known {
            continue;
        }
        connection
            .execute(
                "INSERT INTO event_ids VALUES (?,?,?)",
                params![scope, prepared.event_id, prepared.checksum],
            )
            .unwrap();
        let duplicate: bool = connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM events WHERE scope=? AND dedup=?)",
                params![scope, prepared.dedup],
                |row| row.get(0),
            )
            .unwrap();
        if duplicate {
            continue;
        }
        seq += 1;
        connection
            .execute(
                "INSERT INTO events VALUES (?,?,?,?,?)",
                params![scope, seq, prepared.event_id, prepared.body, prepared.dedup],
            )
            .unwrap();
    }
}

/// The same journal in the old layout: every row with its scope text and full
/// payload text, hex digests, and the other tables as they are.
fn downgrade(keyed: &Path, legacy: &Path) {
    let source = Connection::open(keyed).unwrap();
    let target = Connection::open(legacy).unwrap();
    target.execute_batch(LEGACY_SCHEMA).unwrap();
    let mut statement = source.prepare(KEYED_ROWS).unwrap();
    let mut rows = statement.query([]).unwrap();
    while let Some(row) = rows.next().unwrap() {
        let scope: String = row.get(0).unwrap();
        let seq: i64 = row.get(1).unwrap();
        let event_id: String = row.get(2).unwrap();
        let form: Option<i64> = row.get(3).unwrap();
        let stored: String = row.get(4).unwrap();
        let dedup: Option<String> = row.get(5).unwrap();
        let keyed = layout::ScopeRow::find(&source, &scope).unwrap();
        let payload = keyed.text(stored, form).unwrap();
        target
            .execute(
                "INSERT INTO events VALUES (?,?,?,?,?)",
                params![scope, seq, event_id, payload, dedup],
            )
            .unwrap();
    }
    let path = keyed.to_str().unwrap();
    target
        .execute("ATTACH DATABASE ? AS keyed", [path])
        .unwrap();
    for table in PLAIN {
        let filter = match table {
            "meta" => " WHERE key<>'journal_layout'",
            _ => "",
        };
        let sql = format!("INSERT INTO {table} SELECT * FROM keyed.{table}{filter}");
        target.execute(&sql, []).unwrap();
    }
    target.execute(KEYED_IDS, []).unwrap();
    target.execute(KEYED_DERIVED, []).unwrap();
    target.execute("DETACH DATABASE keyed", []).unwrap();
    fs::set_permissions(legacy, fs::Permissions::from_mode(0o600)).unwrap();
}

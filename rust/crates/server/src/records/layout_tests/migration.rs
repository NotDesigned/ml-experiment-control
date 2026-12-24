//! Migration of an existing journal.
use super::*;

/// Training records, lifecycle, a derived batch, a finished W&B publication
/// with a rebuild, MLflow state, a failed publication and a local-only Run.
pub(super) fn realistic(store: &Store) -> Vec<(String, Vec<Event>)> {
    let first = bound(store, "gpt2-small-lr3e-4-seed17", &route(), "attempt-001");
    let second = bound(store, "gpt2-small-lr3e-4-seed17", &route(), "attempt-002");
    let local = json!({"enabled":false,"reason":"NATIVE_LOCAL_ONLY"});
    let third = bound(store, "gpt2-small-lr1e-3-seed17", &local, "attempt-001");
    let mut journal = Vec::new();
    for (scope, steps) in [(&first, 60u32), (&second, 25), (&third, 30)] {
        let training = lifecycle("TRAINING", "RUNNING");
        let mut events = vec![event("worker.lifecycle.training", training)];
        for step in 1..=steps {
            let loss = 3.0 - f64::from(step) / 100.0;
            let payload = match step % 3 {
                0 => metrics(u64::from(step), loss, f64::from(step) / 100.0),
                _ => metric(u64::from(step), loss),
            };
            events.push(event(&format!("worker.metrics.{step:08}"), payload));
        }
        // An archive import of a record the worker already sent.
        let copy = events[1].payload.clone();
        events.push(event("archive.metrics.00000001", copy));
        let drained = lifecycle("METRICS_DRAINED", "SUCCEEDED");
        events.push(event("worker.lifecycle.drained", drained));
        journal.push((scope.clone(), events));
    }
    for (scope, events) in &journal {
        let run = Scope::parse(scope).unwrap().run;
        let guard = store.guard(PROJECT, &run).unwrap();
        for batch in events.chunks(16) {
            store.append(&guard, scope, batch).unwrap();
        }
    }
    let guard = store.guard(PROJECT, "gpt2-small-lr3e-4-seed17").unwrap();
    let derived = "{\"name\":\"eval/fid\",\"value\":3.0,\"unit\":\"fid\",\"step\":1}\n";
    let observations = records::derived_observations(derived.as_bytes(), &json!({})).unwrap();
    let sha256 = format!("{:x}", Sha256::digest(derived.as_bytes()));
    store
        .append_derived(&guard, &first, &sha256, AT, &observations)
        .unwrap();
    let state = json!({"state":{"cursor":3},"remote_finished":true,"ever_opened":true});
    store
        .save_publication_state(&guard, &first, &state, "FINISHED", None, AT)
        .unwrap();
    let status = store.scope_status(&guard, &first).unwrap().unwrap();
    let wandb_id = status["wandb_id"].as_str().unwrap().to_owned();
    let total = store.total(&guard, &first).unwrap();
    store
        .advance_publication(&guard, &first, &wandb_id, total, true, AT)
        .unwrap();
    let names = "eval/accuracy\n";
    let sha256 = format!("{:x}", Sha256::digest(names.as_bytes()));
    store
        .rebuild_wandb(&guard, &first, &sha256, names, AT, false)
        .unwrap();
    let mlflow = json!({"confirmed":12,"status":"MLFLOW_PENDING","run_id":"mlflow-run"});
    store.save_mlflow_state(&guard, &first, &mlflow).unwrap();
    store
        .publication_failure(&guard, &second, "W&B timed out", AT)
        .unwrap();
    journal
}

pub(super) fn sorted(mut rows: Vec<Value>) -> Value {
    rows.sort_by_key(|row| row["id"].as_str().unwrap_or_default().to_owned());
    json!(rows)
}

/// Every public read of every scope, as text.
pub(super) fn snapshot(store: &Store, scopes: &[String]) -> Vec<(String, String)> {
    let runs =
        json!({"wandb":store.publication_runs().unwrap(),"mlflow":store.mlflow_runs().unwrap()});
    let mut reads = vec![("runs".to_owned(), text(&runs))];
    for scope in scopes {
        let parsed = Scope::parse(scope).unwrap();
        let attempt = parsed.attempt.as_str().unwrap();
        let guard = store.guard(PROJECT, &parsed.run).unwrap();
        let total = store.total(&guard, scope).unwrap();
        let events = store.events(&guard, scope, 0, 10_000).unwrap();
        let events: Vec<Value> = events.iter().map(EventRow::document).collect();
        let bounded = store
            .events_bounded(&guard, scope, 3, 10_000, 4096)
            .unwrap();
        let bounded: Vec<Value> = bounded.iter().map(EventRow::document).collect();
        let derived = store.derived_batches(&guard, scope).unwrap();
        let derived: Vec<Value> = derived.iter().map(DerivedBatch::document).collect();
        let rebuilds = store.wandb_rebuilds(&guard, scope).unwrap();
        let rebuilds: Vec<Value> = rebuilds.iter().map(WandbRebuild::document).collect();
        let view = json!({
            "workspace": store.workspace_id(&guard).unwrap(),
            "binding": store.binding(&guard).unwrap(),
            "run_scopes": sorted(store.run_scopes(&guard).unwrap()),
            "pending": sorted(store.pending(&guard).unwrap()),
            "total": total,
            "events": events,
            "bounded": bounded,
            "first_id": store.event_id(&guard, scope, 1).unwrap(),
            "last_id": store.event_id(&guard, scope, total).unwrap(),
            "metrics": store.metric_records_bounded(&guard, attempt, usize::MAX, usize::MAX).unwrap(),
            "metrics_bounded": store.metric_records_bounded(&guard, attempt, 1 << 24, 1 << 20).unwrap(),
            "lifecycle": store.latest_lifecycle(&guard, scope).unwrap(),
            "worker": store.latest_worker_lifecycle(&guard, scope).unwrap(),
            "latest": store.latest_metric_observation(&guard, scope).unwrap(),
            "status": store.scope_status(&guard, scope).unwrap(),
            "publication": store.publication_state(&guard, scope).unwrap(),
            "mlflow": store.mlflow_state(&guard, scope).unwrap(),
            "derived": derived,
            "derived_after": store.derived_after(&guard, scope, 0).unwrap(),
            "rebuilds": rebuilds,
            "display": store.display(&guard, scope, total).unwrap(),
        });
        reads.push((scope.clone(), text(&view)));
    }
    reads
}

pub(super) fn names(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

pub(super) fn options(root: &Path, dry_run: bool) -> migrate::Options {
    migrate::Options {
        registry_root: root.to_path_buf(),
        dry_run,
    }
}

#[test]
fn migration_keeps_every_read_resumes_after_a_crash_and_dry_runs_change_nothing() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let store = Store::open(root, SEED).unwrap();
    let journal = realistic(&store);
    let scopes: Vec<String> = journal.iter().map(|(scope, _)| scope.clone()).collect();
    let before = snapshot(&store, &scopes);
    // Every event but the archive copy, which content dedup skipped.
    let events: usize = journal.iter().map(|(_, rows)| rows.len() - 1).sum();
    let tracking = root.join("tracking");
    let path = tracking.join("outbox.sqlite");
    let legacy = root.join("legacy.sqlite");
    downgrade(&path, &legacy);
    drop(store);
    fs::rename(&legacy, &path).unwrap();
    // The old file holds the full canonical text of every appended payload.
    let connection = Connection::open(&path).unwrap();
    for (scope, rows) in &journal {
        for event in rows {
            if !event.event_id.starts_with("worker.") {
                continue;
            }
            let stored: String = connection
                .query_row(
                    "SELECT payload FROM events WHERE scope=? AND event_id=?",
                    params![scope, event.event_id],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(stored, records::encoded(&event.payload).unwrap());
        }
    }
    drop(connection);
    let original = fs::read(&path).unwrap();

    // An old-layout journal is refused, never opened or changed in place.
    assert!(super::super::predates_compact_layout(root));
    assert!(matches!(Store::open(root, SEED), Err(Error::LegacyLayout)));
    // A running service holds the fence, and the migration refuses.
    let fence = RunFence::new(root);
    let held = fence.shared().unwrap();
    assert!(matches!(
        migrate::run(&options(root, false), &mut |_| {}),
        Err(Error::Refused(_))
    ));
    drop(held);
    assert_eq!(fs::read(&path).unwrap(), original);

    // A dry run discards an unfinished build, builds, verifies and swaps nothing.
    let listing = names(&tracking);
    fs::write(tracking.join("outbox.sqlite.compact-building"), b"crashed").unwrap();
    let mut lines = Vec::new();
    let mut record = |line: &str| lines.push(line.to_owned());
    let report = migrate::run(&options(root, true), &mut record).unwrap();
    assert!(lines.iter().any(|line| line.starts_with("events: ")));
    assert!(report.new_bytes < report.old_bytes, "{report:?}");
    assert_eq!(report.events, events as u64);
    assert!(report.backup.is_none());
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(names(&tracking), listing);

    // A crash after verification, then another after the backup name.
    let verified = migrate::run_until(&options(root, false), &mut |_| {}, true).unwrap();
    assert!(verified.backup.is_none());
    assert!(tracking.join("outbox.sqlite.compact-verified").exists());
    assert_eq!(fs::read(&path).unwrap(), original);
    let backup = tracking.join("outbox.sqlite.pre-compact-19700101T000000Z");
    fs::hard_link(&path, &backup).unwrap();
    let report = migrate::run(&options(root, false), &mut |_| {}).unwrap();
    assert_eq!(report.backup.as_deref(), Some(backup.as_path()));
    assert_eq!(fs::read(&backup).unwrap(), original);
    let backups = names(&tracking)
        .into_iter()
        .filter(|name| name.contains("pre-compact"))
        .count();
    assert_eq!(backups, 1);
    assert!(!tracking.join("outbox.sqlite.compact-verified").exists());
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let connection = Connection::open(&path).unwrap();
    let free: i64 = connection
        .query_row("PRAGMA freelist_count", [], |row| row.get(0))
        .unwrap();
    assert_eq!(free, 0, "the migrated file needs no VACUUM");
    drop(connection);
    assert!(!super::super::predates_compact_layout(root));
    let again = migrate::run(&options(root, false), &mut |_| {}).unwrap();
    assert!(again.already_migrated);

    // Every public read is unchanged, and so are idempotency and dedup.
    let store = Store::open(root, SEED).unwrap();
    assert_eq!(snapshot(&store, &scopes), before);
    for (scope, rows) in &journal {
        let run = Scope::parse(scope).unwrap().run;
        let guard = store.guard(PROJECT, &run).unwrap();
        let total = store.total(&guard, scope).unwrap();
        assert_eq!(store.append(&guard, scope, rows).unwrap(), total);
        let copy = event("copy.metrics.1", rows[1].payload.clone());
        assert_eq!(store.append(&guard, scope, &[copy]).unwrap(), total);
        let changed = event(&rows[1].event_id, metric(999, 0.1));
        assert!(matches!(
            store.append(&guard, scope, &[changed]),
            Err(Error::EventConflict)
        ));
    }
}

/// A registry whose journal is written in the old layout, as the old server
/// wrote it, one live batch at a time.
pub(super) fn legacy_registry(root: &Path, journal: &[(String, Vec<Event>)]) -> PathBuf {
    let tracking = root.join("tracking");
    fs::create_dir_all(&tracking).unwrap();
    fs::set_permissions(&tracking, fs::Permissions::from_mode(0o700)).unwrap();
    let path = tracking.join("outbox.sqlite");
    let connection = Connection::open(&path).unwrap();
    connection.execute_batch(LEGACY_SCHEMA).unwrap();
    connection
        .execute("INSERT INTO meta VALUES ('workspace',?)", [SEED])
        .unwrap();
    interleaved(journal, |scope, batch| {
        connection.execute_batch("BEGIN").unwrap();
        legacy_append(&connection, scope, batch);
        connection.execute_batch("COMMIT").unwrap();
    });
    drop(connection);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    path
}

/// Batches of every scope in turn, as concurrent Attempts stream them.
pub(super) fn interleaved(journal: &[(String, Vec<Event>)], mut write: impl FnMut(&str, &[Event])) {
    let longest = journal.iter().map(|(_, rows)| rows.len()).max().unwrap();
    for start in (0..longest).step_by(20) {
        for (scope, events) in journal {
            if start < events.len() {
                let end = (start + 20).min(events.len());
                write(scope, &events[start..end]);
            }
        }
    }
}

/// Worker metric rows with production-sized IDs, and a lifecycle row now and then.
pub(super) fn production_like(scopes: &[String], per_scope: u64) -> Vec<(String, Vec<Event>)> {
    let mut journal = Vec::new();
    for scope in scopes {
        let mut events = Vec::new();
        for step in 1..=per_scope {
            let id = format!("worker.metrics.{step:016}.{}", "c".repeat(40));
            let loss = 3.0 / (1.0 + step as f64);
            let payload = match step % 4 {
                0 => metrics(step, loss, 1.0 - loss / 3.0),
                _ => metric(step, loss),
            };
            events.push(event(&id, payload));
            if step % 50 == 0 {
                let id = format!("worker.lifecycle.{step:016}.{}", "d".repeat(40));
                events.push(event(&id, lifecycle("TRAINING", "RUNNING")));
            }
        }
        journal.push((scope.clone(), events));
    }
    journal
}

#[test]
fn keyed_compact_layout_stores_fewer_bytes_per_event() {
    let runs = [
        "gpt2-small-lr3e-4-warmup2000-seed17",
        "gpt2-small-lr1e-3-warmup2000-s7",
    ];
    let temp = tempfile::tempdir().unwrap();
    let keyed_root = temp.path().join("keyed");
    fs::create_dir(&keyed_root).unwrap();
    let store = Store::open(&keyed_root, SEED).unwrap();
    let mut scopes = Vec::new();
    for run in runs {
        for attempt in ["attempt-001", "attempt-002"] {
            scopes.push(bound(&store, run, &route(), attempt));
        }
    }
    let journal = production_like(&scopes, 1500);
    let events: usize = journal.iter().map(|(_, rows)| rows.len()).sum();
    interleaved(&journal, |scope, batch| {
        let run = Scope::parse(scope).unwrap().run;
        let guard = store.guard(PROJECT, &run).unwrap();
        store.append(&guard, scope, batch).unwrap();
    });
    let keyed = fs::metadata(store.path()).unwrap().len();
    drop(store);

    let legacy_root = temp.path().join("legacy");
    let legacy = legacy_registry(&legacy_root, &journal);
    let old = fs::metadata(&legacy).unwrap().len();
    let report = migrate::run(&options(&legacy_root, false), &mut |_| {}).unwrap();
    assert_eq!(report.events, events as u64);
    let migrated = fs::metadata(&legacy).unwrap().len();

    let each = |bytes: u64| bytes as f64 / events as f64;
    let (old_each, keyed_each, migrated_each) = (each(old), each(keyed), each(migrated));
    let line = format!(
        "journal bytes per event over {events} events: old layout {old_each:.0}, \
         keyed compact {keyed_each:.0}, migrated {migrated_each:.0}\n"
    );
    // Written past the test harness capture, so CI logs carry the measurement.
    std::io::stderr().write_all(line.as_bytes()).unwrap();
    assert!(keyed * 10 < old * 7, "{line}");
    assert!(migrated <= keyed, "{line}");
}

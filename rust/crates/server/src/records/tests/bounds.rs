//! Import framing, privacy and bounded reads.
use super::*;

pub(super) fn import_files(
    store: &Store,
    scope: &str,
    files: &[(&str, Vec<u8>)],
) -> super::super::ImportSummary {
    let mut counts = super::super::ImportSummary::default();
    for (name, bytes) in files {
        let mut importer = JsonlImporter::new(name, json!({})).unwrap();
        for chunk in bytes.chunks(JsonlImporter::INPUT_BOUND) {
            let (next, emission) = importer.feed(chunk).unwrap();
            let guard = store.guard("demo", "run-a").unwrap();
            store.append_import(&guard, scope, &emission).unwrap();
            importer = next;
        }
        let emission = importer.finish().unwrap();
        let guard = store.guard("demo", "run-a").unwrap();
        let summary = store.append_import(&guard, scope, &emission).unwrap();
        counts.records += summary.records;
        counts.invalid_lines += summary.invalid_lines;
    }
    counts
}

#[test]
fn archive_import_frames_jsonl_diagnoses_nonfinite_values_and_replays_idempotently() {
    let cases = import_cases();
    assert_eq!(cases.len(), 45);
    for case in &cases {
        let label = case.label;
        let temp = tempfile::tempdir().unwrap();
        let store = Store::open(temp.path(), SEED).unwrap();
        let scope = bound(&store, "run-a", json!({"enabled":false}), json!({}));
        assert_eq!(scope, r#"["demo","run-a","attempt-001"]"#);
        let counts = import_files(&store, &scope, &case.files);
        assert_eq!(
            counts.document(),
            json!({"status":"COMPLETE","records":case.records,"invalid_lines":case.invalid_lines}),
            "{label}"
        );
        let guard = store.guard("demo", "run-a").unwrap();
        let events = store.events(&guard, &scope, 0, 10000).unwrap();
        assert_eq!(events.len(), case.rows.len(), "{label}");
        for (index, (actual, row)) in events.iter().zip(&case.rows).enumerate() {
            assert_eq!(actual.seq, index as i64 + 1, "{label}");
            match row.digest {
                Some(digest) => {
                    assert_eq!(
                        actual.event_id,
                        format!("{}.{digest}", row.prefix),
                        "{label}"
                    );
                }
                None => assert!(
                    actual.event_id.starts_with(&format!("{}.", row.prefix)),
                    "{label}"
                ),
            }
            assert_eq!(actual.payload, row.payload, "{label}");
        }
        let observations: Vec<Value> = events
            .iter()
            .flat_map(|actual| {
                actual.payload["observations"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
            })
            .collect();
        assert_eq!(
            store
                .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
                .unwrap(),
            observations,
            "{label}"
        );
        drop(guard);
        // A replayed window deduplicates, whatever the framing decided.
        assert_eq!(
            import_files(&store, &scope, &case.files).document(),
            counts.document(),
            "{label}"
        );
        let guard = store.guard("demo", "run-a").unwrap();
        assert_eq!(
            store.events(&guard, &scope, 0, 10000).unwrap(),
            events,
            "{label}"
        );
        // The same identity with a different payload is refused.
        if let Some(first) = events.first() {
            let changed = event(
                &first.event_id,
                json!({"kind":"lifecycle","data":{"changed":true}}),
            );
            assert!(
                matches!(
                    store.append(&guard, &scope, &[changed]),
                    Err(Error::EventConflict)
                ),
                "{label}"
            );
            assert_eq!(
                store.events(&guard, &scope, 0, 10000).unwrap(),
                events,
                "{label}"
            );
        }
    }
}

#[test]
fn another_text_encoding_is_a_diagnostic_and_a_changed_record_has_another_event_id() {
    let event_id = |bytes: Vec<u8>| {
        let temp = tempfile::tempdir().unwrap();
        let store = Store::open(temp.path(), SEED).unwrap();
        let scope = bound(&store, "run-a", json!({"enabled":false}), json!({}));
        import_files(&store, &scope, &[("metrics.jsonl", bytes)]);
        let guard = store.guard("demo", "run-a").unwrap();
        let events = store.events(&guard, &scope, 0, 1).unwrap();
        events[0].event_id.clone()
    };
    let encodings = [
        Encoding::Utf8Bom,
        Encoding::Utf16LeBom,
        Encoding::Utf16Be,
        Encoding::Utf32LeBom,
        Encoding::Utf32Be,
    ];
    let plain = event_id(plain_line());
    assert!(plain.starts_with("archive."));
    assert_eq!(event_id(PLAIN.as_bytes().to_vec()), plain);
    assert_ne!(event_id(PLAIN.replace("2.5", "2.75").into_bytes()), plain);
    let unicode = PLAIN.replace("loss", "训练/loss");
    let first = event_id(unicode.clone().into_bytes());
    assert!(first.starts_with("archive."));
    assert_ne!(first, plain);
    for encoding in encodings {
        assert!(event_id(encoded(encoding)).starts_with("invalid."));
        assert!(event_id(encoded_as(&unicode, encoding)).starts_with("invalid."));
    }
}

#[test]
fn new_journal_starts_with_unacknowledged_display_columns() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", enabled(), json!({}));
    let guard = store.guard("demo", "run-a").unwrap();
    let state = store.scope_status(&guard, &scope).unwrap().unwrap();
    assert_eq!(state["display_version"], 0);
    assert_eq!(state["display_confirmed"], 0);
    let connection = Connection::open(store.path()).unwrap();
    assert_eq!(
        connection
            .query_row("SELECT value FROM meta WHERE key='workspace'", [], |r| {
                r.get::<_, String>(0)
            })
            .unwrap(),
        SEED
    );
    assert_eq!(
        connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='display_metrics'",
                [],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
        0
    );
}

#[test]
fn import_needs_a_bound_run_and_never_changes_its_binding() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let guard = store.guard("demo", "train").unwrap();
    assert!(matches!(
        store.import_scope(&guard, "attempt-001"),
        Err(Error::Unbound)
    ));
    assert!(store.binding(&guard).unwrap().is_none());
    let frozen = json!({"ml_expd":{"evaluation":{"protocol_id":"protocol-frozen","metrics_schema":{"definitions":{"loss":{"unit":"u"}}}}}});
    store
        .bind(
            &guard,
            &json!({"enabled":false,"reason":"NATIVE_LOCAL_ONLY"}),
            &frozen,
        )
        .unwrap();
    let original = store.binding(&guard).unwrap();
    let (scope, config) = store.import_scope(&guard, "attempt-001").unwrap();
    assert_eq!(config, frozen);
    assert_eq!(
        store.scope_status(&guard, &scope).unwrap().unwrap()["status"],
        "LOCAL_ONLY"
    );
    let metric = normalized_metric(&json!({"loss":1}), &config).unwrap();
    assert_eq!(metric["observations"][0]["protocol_id"], "protocol-frozen");
    assert_eq!(metric["observations"][0]["unit"], "u");
    assert_eq!(store.import_scope(&guard, "attempt-001").unwrap().1, frozen);
    assert_eq!(store.binding(&guard).unwrap(), original);
}

#[cfg(unix)]
#[test]
fn new_journal_is_private_and_retains_original_delete_journal_mode() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    assert_eq!(
        fs::metadata(store.path()).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        fs::metadata(store.path().parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    let connection = Connection::open(store.path()).unwrap();
    assert_eq!(
        connection
            .query_row("PRAGMA journal_mode", [], |row| row.get::<_, String>(0))
            .unwrap(),
        "delete"
    );
}

#[test]
fn missing_fence_lock_after_open_is_never_repaired_by_normal_reads_writes_or_deletion() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", enabled(), json!({}));
    {
        let guard = store.guard("demo", "run-a").unwrap();
        store
            .append(&guard, &scope, &[event("m1", metric(1.0, 1))])
            .unwrap();
    }
    RunFence::new(temp.path())
        .mark("demo", "run-a", &serde_json::Map::new(), "deleted")
        .unwrap();
    let path = temp.path().join(".run-deletion.lock");
    fs::rename(&path, temp.path().join("removed-fence-evidence")).unwrap();
    assert!(store.guard("demo", "run-a").is_err());
    assert!(!path.exists(), "the lock was silently rebuilt");
    let connection = Connection::open(store.path()).unwrap();
    assert_eq!(
        connection
            .query_row("SELECT COUNT(*) FROM events", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
}

#[test]
fn list_columns_stop_after_the_recent_window_even_without_throughput() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "columns", enabled(), json!({}));
    let guard = store.guard("demo", "columns").unwrap();
    let mut events: Vec<_> = (1..=20)
        .map(|step| event(&format!("m{step}"), metric(step as f64, step)))
        .collect();
    events.last_mut().unwrap().payload["observations"]
        .as_array_mut()
        .unwrap()
        .push(metric(21.0, 21)["observations"][0].clone());
    store.append(&guard, &scope, &events).unwrap();
    // A broken old event in this isolated journal must still fail a
    // historical query, while a latest-value lookup need not read it.
    let db = Connection::open(store.path()).unwrap();
    db.execute("UPDATE events SET form=99 WHERE seq=1", [])
        .unwrap();
    let names = ["custom/loss".to_owned()];
    let columns = store
        .selected_metrics(
            &guard,
            "attempt-001",
            super::super::Selection::Columns {
                names: &names,
                throughput: Some(|name| name == "tps"),
            },
        )
        .unwrap();
    assert_eq!(columns.len(), 1);
    assert_eq!(columns[0]["value"], 21.0);
    assert!(
        store
            .selected_metrics(
                &guard,
                "attempt-001",
                super::super::Selection::History(&names)
            )
            .is_err()
    );
}

#[test]
fn a_column_no_row_holds_keeps_the_found_ones_when_the_scan_ends() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "long", enabled(), json!({}));
    let guard = store.guard("demo", "long").unwrap();
    let events: Vec<_> = (1..=20)
        .map(|step| event(&format!("m{step}"), metric(step as f64, step)))
        .collect();
    store.append(&guard, &scope, &events).unwrap();
    let names = ["custom/loss".to_owned(), "eval/never".to_owned()];
    let read = |selection| store.selected_within(&guard, "attempt-001", selection, 5);
    let columns = read(super::super::Selection::Columns {
        names: &names,
        throughput: None,
    })
    .unwrap();
    assert_eq!(columns.len(), 1);
    assert_eq!(columns[0]["value"], 20.0);
    // A history must be complete or refused.
    assert!(read(super::super::Selection::History(&names)).is_err());
}

#[test]
fn bounded_metric_reads_are_complete_or_fail_without_truncating_science() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "bounded", enabled(), json!({}));
    let guard = store.guard("demo", "bounded").unwrap();
    let payload = normalized_metric(
        &json!({"name":"训练/loss","unit":"nats/token","value":2.5,"step":1}),
        &json!({}),
    )
    .unwrap();
    store
        .append(&guard, &scope, &[event("metric.1", payload.clone())])
        .unwrap();
    let bytes = ml_exp_core::records::encoded(&payload).unwrap().len();
    assert!(
        store
            .metric_records_bounded(&guard, "attempt-001", bytes - 1, 1)
            .is_err()
    );
    assert!(
        store
            .metric_records_bounded(&guard, "attempt-001", bytes, 0)
            .is_err()
    );
    assert_eq!(
        store
            .metric_records_bounded(&guard, "attempt-001", bytes, 1)
            .unwrap(),
        store
            .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
            .unwrap()
    );
    assert!(
        store
            .metric_records_bounded(&guard, "attempt-002", 0, 0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(store.workspace_id(&guard).unwrap(), SEED);
}

pub(super) fn derived_file(name: &str) -> Vec<Value> {
    let text = format!(
        "{{\"name\":\"{name}\",\"value\":0.75,\"unit\":\"accuracy\",\"step\":1}}\n\
         {{\"name\":\"{name}\",\"value\":0.5,\"unit\":\"accuracy\",\"step\":2}}\n"
    );
    ml_exp_core::records::derived_observations(text.as_bytes(), &json!({})).unwrap()
}

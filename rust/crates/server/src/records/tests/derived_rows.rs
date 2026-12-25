//! Derived batches and periodic delivery.
use super::*;

#[test]
fn derived_batches_stay_apart_from_training_records_and_repeat_as_the_same_batch() {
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
                event("m2", metric(2.0, 2)),
                event(
                    "running",
                    json!({"kind":"lifecycle","data":{"phase":"TRAINING","state":"RUNNING"}}),
                ),
            ],
        )
        .unwrap();
    let observations = derived_file("eval/accuracy");
    let first = "a".repeat(64);
    let at = "2026-11-07T00:00:00Z";
    // A running Attempt takes no derived batch.
    assert!(matches!(
        store.append_derived(&guard, &scope, &first, at, &observations),
        Err(Error::NotEnded)
    ));
    store
        .append(
            &guard,
            &scope,
            &[event(
                "terminal",
                json!({"kind":"lifecycle","data":{"phase":"METRICS_DRAINED","state":"SUCCEEDED"}}),
            )],
        )
        .unwrap();
    let training = store
        .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
        .unwrap();
    let latest = store.latest_metric_observation(&guard, &scope).unwrap();
    let lifecycle = store.latest_lifecycle(&guard, &scope).unwrap();

    let batch = store
        .append_derived(&guard, &scope, &first, at, &observations)
        .unwrap();
    assert_eq!((batch.first, batch.last, batch.records), (5, 6, 2));
    assert_eq!(batch.document()["source"], "derived");
    // The same file again is the same batch, with its original submission time.
    let again = store
        .append_derived(
            &guard,
            &scope,
            &first,
            "2026-11-08T00:00:00Z",
            &observations,
        )
        .unwrap();
    assert_eq!(again, batch);
    assert_eq!(store.total(&guard, &scope).unwrap(), 6);

    // Training-time records, results and the latest observation are unchanged.
    assert_eq!(
        store
            .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
            .unwrap(),
        training
    );
    assert_eq!(
        store
            .metric_records_bounded(&guard, "attempt-001", 1 << 20, 1000)
            .unwrap(),
        training
    );
    assert_eq!(
        store.latest_metric_observation(&guard, &scope).unwrap(),
        latest
    );
    assert_eq!(store.latest_lifecycle(&guard, &scope).unwrap(), lifecycle);
    let connection = Connection::open(store.path()).unwrap();
    let count = |table: &str| {
        let key = "(SELECT scope_key FROM scope_keys WHERE scope=?)";
        connection
            .query_row(
                &format!("SELECT COUNT(*) FROM {table} WHERE scope_key={key}"),
                [&scope],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
    };
    assert_eq!(count("events"), 4, "the training journal is unchanged");
    assert_eq!(count("derived_events"), 2);

    // Publication reads both, in one sequence; each derived row names its batch.
    let rows = store.events(&guard, &scope, 0, 128).unwrap();
    assert_eq!(rows.len(), 6);
    assert_eq!(rows[4].event_id, format!("derived.{first}.1"));
    assert_eq!(rows[5].payload["kind"], "derived_metrics");
    assert_eq!(rows[5].payload["batch_sha256"], first.as_str());
    assert_eq!(rows[5].payload["submitted_at"], at);
    assert_eq!(rows[5].payload["observations"][0]["step"], 2);
    assert_eq!(
        rows[5].payload["observations"][0]["source"],
        "derived-post-hoc"
    );
    assert_eq!(
        store.scope_status(&guard, &scope).unwrap().unwrap()["total"],
        6
    );
    assert!(store.derived_after(&guard, &scope, 4).unwrap());
    assert!(!store.derived_after(&guard, &scope, 6).unwrap());
    drop(guard);
    // A read-only Store, as an older server, sees only the training journal.
    let readonly = Store::read_only(temp.path());
    let guard = readonly.guard("demo", "run-a").unwrap();
    assert_eq!(readonly.events(&guard, &scope, 0, 128).unwrap().len(), 4);
    assert_eq!(readonly.total(&guard, &scope).unwrap(), 4);
    drop(guard);

    let guard = store.guard("demo", "run-a").unwrap();
    // Another file is another batch.
    let second = "b".repeat(64);
    let next = store
        .append_derived(&guard, &scope, &second, at, &derived_file("eval/f1"))
        .unwrap();
    assert_eq!((next.first, next.last), (7, 8));
    assert_eq!(
        store.derived_batches(&guard, &scope).unwrap(),
        vec![batch, next]
    );
    // A derived record cannot take the name of a training-time metric.
    assert!(matches!(
        store.append_derived(
            &guard,
            &scope,
            &"c".repeat(64),
            at,
            &derived_file("custom/loss")
        ),
        Err(Error::DerivedNameConflict)
    ));
    // More records than one batch holds are refused.
    let oversize = vec![observations[0].clone(); ml_exp_core::records::DERIVED_MAX_RECORDS + 1];
    assert!(matches!(
        store.append_derived(&guard, &scope, &"d".repeat(64), at, &oversize),
        Err(Error::Invalid(_))
    ));
    assert_eq!(store.total(&guard, &scope).unwrap(), 8);
}

#[test]
fn normalized_fractional_steps_survive_health_cache_for_status_and_list() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "fractional", enabled(), json!({}));
    let guard = store.guard("demo", "fractional").unwrap();
    let db = Connection::open(store.path()).unwrap();
    for (id, step, minutes) in [
        ("first", 1.0, 0),
        ("repeat", 1.0, 60),
        ("advance", 1.5, 0),
        ("repeat-half", 1.5, 2),
        ("resume", 1.75, 0),
    ] {
        if minutes > 0 {
            let sql = "UPDATE metric_health SET body=json_set(body,'$.last_advance_at','1970-01-01T00:00:00Z') WHERE json_extract(body,'$.last_advance_at') IS NOT NULL";
            assert_eq!(db.execute(sql, []).unwrap(), 1);
        }
        let record =
            json!({"name":"custom/loss","unit":"nats/token","value":minutes+1,"step":step});
        let payload = normalized_metric(&record, &json!({})).unwrap();
        assert_eq!(payload["observations"][0]["step"], step);
        store.append(&guard, &scope, &[event(id, payload)]).unwrap();
        let mut now = minutes * 60;
        let expected = if minutes > 0 {
            json!({"no_progress_minutes":minutes})
        } else {
            let scopes = store.tracking_scopes(&guard).unwrap();
            let metrics = &scopes[0]["metrics"];
            assert_eq!(metrics["highest_step"], step);
            assert_eq!(metrics["last_advance_at"], metrics["last_received_at"]);
            let at = metrics["last_received_at"].as_str().unwrap();
            let format = time::format_description::well_known::Rfc3339;
            now = time::OffsetDateTime::parse(at, &format)
                .unwrap()
                .unix_timestamp();
            json!({})
        };
        let scopes = store.tracking_scopes_at(&guard, now).unwrap();
        assert_eq!(scopes[0]["metrics"]["progress"], expected);
        let cached = store.cached_progress(&guard, "attempt-001", now).unwrap();
        assert_eq!(cached, expected);
    }
}

#[test]
fn an_append_during_a_tracking_read_keeps_the_receipt_times() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "live", enabled(), json!({}));
    let guard = store.guard("demo", "live").unwrap();
    let events = [event("m1", metric(2.0, 1)), event("m2", metric(1.0, 2))];
    store.append(&guard, &scope, &events).unwrap();
    // The total was read before another append saved its newer row.
    let db = Connection::open(store.path()).unwrap();
    db.execute("UPDATE metric_health SET through_seq=3", [])
        .unwrap();
    let metrics = &store.tracking_scopes(&guard).unwrap()[0]["metrics"];
    assert_eq!(metrics["records"], 2);
    assert!(metrics["last_received_at"].is_string());
    assert!(metrics["last_advance_at"].is_string());
}

#[test]
fn sdk_rollup_counts_only_new_observations_and_explains_rejections() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let config = json!({"ml_expd":{"metrics_protocol":"ml-exp-sdk-v1"}});
    let scope = bound(&store, "sdk", enabled(), config.clone());
    let guard = store.guard("demo", "sdk").unwrap();
    let input = concat!(
        "{\"ml_exp\":1,\"config\":{\"lr\":0.1}}\n",
        "{\"ml_exp\":1,\"name\":\"loss\",\"value\":1.0,\"unit\":\"1\",\"step\":123}\n",
        "{\"ml_exp\":1,\"name\":\"loss\",\"value\":null,\"unit\":\"1\",\"step\":124}\n",
        "{\"name\":\"old\",\"value\":1,\"unit\":\"1\"}\n",
        "{\"step\":1,\"loss\":0.1}\n",
        "oops\n"
    );
    let (_, emission) = JsonlImporter::new("metrics.jsonl", config)
        .unwrap()
        .feed(input.as_bytes())
        .unwrap();
    assert_eq!(emission.events[0].payload["kind"], "sdk_config");
    for _ in 0..2 {
        store.append_import(&guard, &scope, &emission).unwrap();
    }
    let view = &store.tracking_scopes(&guard).unwrap()[0]["metrics"];
    assert_eq!(view["records"], 2);
    assert_eq!(view["invalid"], 4);
    assert_eq!(view["latest_step"], 124);
    assert!(view["last_received_at"].is_string());
    assert_eq!(view["issues"][1]["reason"], "ML_EXP_SDK_REQUIRED");
    assert_eq!(view["issues"][1]["count"], 2);
}

#[test]
fn live_periodic_delivery_interleaves_without_replaying_or_displacing_training() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "train", enabled(), json!({}));
    let guard = store.guard("demo", "train").unwrap();
    store
        .append(&guard, &scope, &[event("m1", metric(2.0, 3500))])
        .unwrap();
    let values = vec![
        json!({"source":"periodic-evaluation","status":"VALID","name":"eval/short/f1","checkpoint_id":"checkpoint.abc","value":0.4,"unit":"1","step":2000}),
        json!({"source":"periodic-evaluation","name":"eval/short/table","checkpoint_id":"checkpoint.abc","table":{"name":"eval/short/table","checkpoint_id":"checkpoint.abc","step":2000,"columns":["length"],"rows":[[512]]}}),
    ];
    let hash = "a".repeat(64);
    let now = "2026-12-19T00:00:00Z";
    assert!(matches!(
        store.append_derived(&guard, &scope, &hash, now, &values),
        Err(Error::NotEnded)
    ));
    let first = store
        .append_periodic(&guard, &scope, &hash, now, &values)
        .unwrap();
    assert_eq!(first.first, 2);
    assert_eq!(
        store.derived_window(&guard, "attempt-001", 10, 2).unwrap(),
        (vec![], false)
    );
    store
        .append(&guard, &scope, &[event("m2", metric(1.9, 3600))])
        .unwrap();
    let replay = store
        .append_periodic(&guard, &scope, &hash, now, &values)
        .unwrap();
    assert_eq!(first, replay);
    assert_eq!(
        store
            .events(&guard, &scope, 0, 10)
            .unwrap()
            .iter()
            .map(|r| r.seq)
            .collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        store.events(&guard, &scope, 0, 10).unwrap()[2].payload["kind"],
        "metric_table"
    );
    assert_eq!(
        store
            .derived_metric_records_bounded(&guard, "attempt-001", 2048, 2)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        store
            .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
            .unwrap()
            .len(),
        2
    );
    let names = [
        "custom/loss".to_owned(),
        "eval/short/f1".into(),
        "missing".into(),
    ];
    let columns = store
        .selected_metrics(
            &guard,
            "attempt-001",
            super::super::Selection::Columns {
                names: &names,
                throughput: None,
            },
        )
        .unwrap();
    assert_eq!(columns.len(), 2);
    assert_eq!(columns[0]["step"], 3600);
    assert_eq!(columns[0]["unit"], "nats/token");
    assert_eq!(columns[1]["name"], "eval/short/f1");
    assert_eq!(columns[1]["value"], 0.4);
    let history = store
        .selected_metrics(
            &guard,
            "attempt-001",
            super::super::Selection::History(&names),
        )
        .unwrap();
    assert_eq!(history.len(), 3);
    assert_eq!(history[0]["step"], 3500);
    assert_eq!(&history[1..], columns.as_slice());
    assert!(
        store
            .selected_metrics(
                &guard,
                "attempt-002",
                super::super::Selection::History(&names)
            )
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        store.tracking_scopes(&guard).unwrap()[0]["metrics"]["latest_step"],
        3600
    );
}

//! Journal observations and bounded history.
use super::*;

#[test]
fn journal_claimed_valid_observations_are_checked_before_all_read_projections() {
    let base = live(&[metric("loss", json!(0), 0)])[0].clone();
    let bad_fields = [
        ("name", json!("")),
        ("unit", json!("")),
        ("value", Value::Null),
        ("value", json!(true)),
        ("protocol_id", json!(17)),
        ("variant_id", json!({"foreign":"identity"})),
        ("step", json!("1")),
        ("epoch", json!(false)),
        ("dataset_id", json!([])),
        ("checkpoint_id", json!({})),
        ("summary", json!(1)),
        ("numerator", json!("5")),
        ("denominator", json!("0")),
        ("status", json!("unknown")),
        ("environment", json!({"API_KEY":"hidden"})),
    ];
    for (key, value) in bad_fields {
        let mut malformed = base.clone();
        malformed[key] = value;
        let rows = [malformed];
        assert!(
            read_model::validate_journal_observations(&rows, &json!({})).is_err(),
            "{key}"
        );
        assert!(
            read_model::merge_metrics(&[], &rows, &json!({}), None).is_err(),
            "{key}"
        );
        assert!(
            read_model::metric_payload(
                &rows,
                &MetricQuery::default(),
                &json!({}),
                None,
                None,
                true
            )
            .is_err(),
            "{key}"
        );
        let snapshot = snapshot();
        assert!(
            read_model::run_detail(
                &snapshot,
                0.0,
                Some(LiveMetrics {
                    attempt_id: "attempt-001",
                    records: &rows,
                    complete: true
                })
            )
            .is_err(),
            "{key}"
        );
    }
    let mut zero = base;
    zero["source"] = Value::Null;
    read_model::validate_journal_observations(&[zero], &json!({})).unwrap();
    let ratio = json!({"metrics_schema":{"definitions":{"loss":{"unit":"nats/token","aggregation":"ratio_of_sums"}}}});
    let mut missing_counts = live(&[metric("loss", json!(2), 1)])[0].clone();
    assert!(read_model::validate_journal_observations(&[missing_counts.clone()], &ratio).is_err());
    missing_counts["numerator"] = json!(2);
    missing_counts["denominator"] = json!(0);
    assert!(read_model::validate_journal_observations(&[missing_counts.clone()], &ratio).is_err());
    missing_counts["denominator"] = json!(1);
    read_model::validate_journal_observations(&[missing_counts], &ratio).unwrap();
}

#[test]
fn canonical_failure_undeclared_and_conflict_records_remain_diagnostics_without_becoming_valid() {
    let raw = [
        json!({"name":"loss","unit":"nats/token","value":"nan"}),
        json!({"step":1,"loss":2}),
        json!({"name":null,"unit":"u","value":3}),
        json!({"name":"loss","unit":"nats/token","value":null,"status":"MISSING"}),
        json!({"name":"loss","unit":"nats/token","value":2,"status":"PARTIAL"}),
    ];
    for record in raw {
        let canonical =
            ml_exp_core::metrics::observations(&record, &json!({}), None, Some("journal")).unwrap();
        let before = canonical.clone();
        read_model::validate_journal_observations(&canonical, &json!({})).unwrap();
        assert_eq!(canonical, before);
        let projected = read_model::metric_payload(
            &canonical,
            &MetricQuery::default(),
            &json!({}),
            None,
            None,
            true,
        )
        .unwrap();
        assert_ne!(projected["validation"]["state"], "COMPLETE");
        assert_eq!(projected["records"][0]["status"], canonical[0]["status"]);
    }
    let conflict = ml_exp_core::metrics::metric_result(
        &[metric("loss", json!(2), 1), metric("loss", json!(3), 1)],
        None,
        None,
        None,
        false,
    )
    .unwrap();
    let records = conflict["records"].as_array().unwrap();
    read_model::validate_journal_observations(records, &json!({})).unwrap();
    let projected = read_model::metric_payload(
        records,
        &MetricQuery::default(),
        &json!({}),
        None,
        None,
        true,
    )
    .unwrap();
    assert_eq!(projected["records"][0]["status"], "CONFLICTING");
    assert_eq!(projected["records"][0]["error"], "CONFLICTING_OBSERVATIONS");
    assert_eq!(projected["validation"]["state"], "FAILED");
    let protocol_rows = live(&[
        json!({"name":"loss","unit":"nats/token","value":2,"protocol_id":"protocol-a"}),
        json!({"name":"loss","unit":"nats/token","value":2,"protocol_id":"protocol-b"}),
    ]);
    read_model::validate_journal_observations(&protocol_rows, &json!({})).unwrap();
    assert!(
        read_model::validate_journal_observations(
            &protocol_rows,
            &json!({"protocol_id":"protocol-a"})
        )
        .is_err()
    );
    let failed_protocol = ml_exp_core::metrics::observations(
        &json!({"name":"loss","unit":"nats/token","value":2,"protocol_id":17}),
        &json!({}),
        Some("protocol-a"),
        Some("journal"),
    )
    .unwrap();
    read_model::validate_journal_observations(
        &failed_protocol,
        &json!({"protocol_id":"protocol-a"}),
    )
    .unwrap();
    assert_eq!(failed_protocol[0]["status"], "FAILED");
}

#[test]
fn bounded_tails_never_claim_complete_history_even_with_a_complete_live_journal() {
    let mut snapshot = snapshot();
    snapshot.attempts[0].metrics.source = Some("attempts/attempt-001/train_metrics.jsonl".into());
    snapshot.attempts[0].metrics.records = vec![metric("loss", json!(3), 1)];
    snapshot.attempts[0].metrics.truncated = true;
    let records = live(&[metric("loss", json!(2), 2)]);
    let result = read_model::attempt_metrics(
        &snapshot,
        "attempt-001",
        &MetricQuery::default(),
        Some(LiveMetrics {
            attempt_id: "attempt-001",
            records: &records,
            complete: true,
        }),
    )
    .unwrap();
    assert_eq!(result["validation"]["coverage"], "bounded_partial_history");
    assert_eq!(result["validation"]["complete_history"], false);
    assert_eq!(result["validation"]["state"], "PARTIAL");
    snapshot.attempts[0].metrics.diagnostics = vec![Diagnostic {
        source: "metrics.jsonl".into(),
        code: EvidenceProblem::NotLoaded,
        count: 1,
    }];
    assert!(matches!(
        read_model::attempt_metrics(&snapshot, "attempt-001", &MetricQuery::default(), None),
        Err(read_model::Error::Evidence)
    ));
}

#[test]
fn logs_are_exact_bounded_redacted_and_never_contact_a_provider() {
    let mut snapshot = snapshot();
    snapshot.attempts[0].stdout = LogTail {
        source: Some("attempts/attempt-001/stdout.log".into()),
        lines: vec![
            "first".into(),
            "训练 ☃".into(),
            "Authorization: Bearer hidden-log-token".into(),
        ],
        available_lines: 3,
        truncated: false,
        sampled_bytes: 64,
        ..empty_log()
    };
    snapshot.attempts[0].collection = evidence(
        "attempt-001",
        "collection",
        json!({"process_evidence":{"stderr_tail":[0,false,null,{"x":1},"last"],"sources":{"stderr":"remote/stderr.log"}}}),
    );
    let result = read_model::attempt_logs(
        &snapshot,
        "attempt-001",
        &LogQuery {
            stream: LogStream::Both,
            lines: 2,
            head: false,
        },
    )
    .unwrap();
    assert_eq!(
        result["streams"]["stdout"]["lines"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(result["streams"]["stdout"]["lines"][0], "训练 ☃");
    assert!(
        !serde_json::to_string(&result)
            .unwrap()
            .contains("hidden-log-token")
    );
    assert_eq!(
        result["streams"]["stderr"]["lines"],
        json!([r#"{"x":1}"#, "last"])
    );
    assert_eq!(result["streams"]["stderr"]["mode"], "collected_tail");
    assert_eq!(result["follow_supported"], false);
    assert!(matches!(
        read_model::attempt_logs(&snapshot, "attempt-999", &LogQuery::default()),
        Err(read_model::Error::UnknownAttempt)
    ));
    assert!(matches!(
        read_model::attempt_logs(
            &snapshot,
            "attempt-001",
            &LogQuery {
                lines: 0,
                ..LogQuery::default()
            }
        ),
        Err(read_model::Error::Query(_))
    ));
}

#[test]
fn oversize_outward_metadata_fails_explicitly_instead_of_silently_truncating_science() {
    let mut snapshot = snapshot();
    snapshot.run.metadata.insert(
        "notes".into(),
        json!("x".repeat(read_model::MAX_RESPONSE_BYTES)),
    );
    assert!(matches!(
        read_model::run_detail(&snapshot, 0.0, None),
        Err(read_model::Error::OutputLimit)
    ));
    assert!(matches!(
        read_model::run_detail(&snapshot, f64::NAN, None),
        Err(read_model::Error::Query(_))
    ));
    let wide = Value::Object(
        (0..=read_model::MAX_METRIC_OBSERVATIONS)
            .map(|i| (format!("metric-{i}"), json!(1)))
            .collect(),
    );
    assert!(matches!(
        read_model::metric_payload(
            &[wide],
            &MetricQuery::default(),
            &json!({}),
            None,
            None,
            false
        ),
        Err(read_model::Error::OutputLimit)
    ));
}

#[test]
fn preempted_scheduler_evidence_is_terminal_without_claiming_process_success() {
    let mut snapshot = snapshot();
    snapshot.current_status = evidence("attempt-001", "status", json!({"state":"PREEMPTED"}));
    snapshot.attempts[0].collection = EvidenceDocument::Missing;
    let result = read_model::run_detail(&snapshot, 0.0, None).unwrap();
    assert_eq!(result["scheduler_state"], "PREEMPTED");
    assert_eq!(result["is_terminal"], true);
    assert_eq!(
        read_model::attempt_collection(&snapshot, "attempt-001", 0.0).unwrap()["training"]["status"],
        "UNKNOWN"
    );
}

#[test]
fn a_history_beyond_the_read_budget_still_shows_status_from_the_latest_point() {
    // The API passes only the latest observation when the complete history
    // exceeds its read budget, instead of failing status with 413.
    let snapshot = snapshot();
    let latest = live(&[metric("loss", json!(0.25), 1_809_000)]);
    let limited = read_model::run_detail(
        &snapshot,
        2_000_000.0,
        Some(LiveMetrics {
            attempt_id: "attempt-001",
            records: &latest,
            complete: false,
        }),
    )
    .unwrap();
    assert_eq!(limited["evidence"]["model"]["detail"]["value"], 0.25);
    assert_eq!(limited["evidence"]["model"]["detail"]["step"], 1_809_000);
    assert_eq!(limited["evidence"]["scheduler"]["state"], "QUEUED");
    assert_eq!(limited["metric_history"]["validated"], false);
    assert_eq!(limited["metric_history"]["reason"], "METRIC_HISTORY_LIMIT");
    let complete = read_model::run_detail(
        &snapshot,
        2_000_000.0,
        Some(LiveMetrics {
            attempt_id: "attempt-001",
            records: &latest,
            complete: true,
        }),
    )
    .unwrap();
    assert!(complete.get("metric_history").is_none());
}

#[test]
fn a_file_window_after_the_journal_keeps_the_newest_point_last() {
    let rows: Vec<Value> = (1..=100)
        .map(|step| metric("loss", json!(step), step))
        .collect();
    // The worker's window holds the last twenty records, one more than the journal.
    let mut snapshot = snapshot();
    snapshot.attempts[0].metrics.source = Some("attempts/attempt-001/metrics.jsonl".into());
    snapshot.attempts[0].metrics.records = rows[80..].to_vec();
    snapshot.attempts[0].metrics.truncated = true;
    let journal = live(&rows[..99]);
    let steps = |max_points: usize| -> Vec<u64> {
        let query = MetricQuery {
            max_points,
            names: None,
        };
        let live = LiveMetrics {
            attempt_id: "attempt-001",
            records: &journal,
            complete: true,
        };
        let result =
            read_model::attempt_metrics(&snapshot, "attempt-001", &query, Some(live)).unwrap();
        let records = result["records"].as_array().unwrap();
        records
            .iter()
            .map(|row| row["step"].as_u64().unwrap())
            .collect()
    };
    assert_eq!(steps(1000), (1..=100).collect::<Vec<_>>());
    assert_eq!(steps(1), [100]);
    assert_eq!(steps(10).last(), Some(&100));
}

#[test]
fn a_blank_or_multi_line_context_string_leaves_the_history_readable() {
    let rows = live(&[
        json!({"name":"loss","unit":"nats/token","value":2,"step":1,"dataset_id":"","timestamp":" "}),
        json!({"name":"loss","unit":"nats/token","value":1,"step":2,"checkpoint_id":"a\nb","protocol_id":""}),
    ]);
    assert!(rows.iter().all(|row| row["status"] == "VALID"));
    let detail = read_model::run_detail(
        &snapshot(),
        0.0,
        Some(LiveMetrics {
            attempt_id: "attempt-001",
            records: &rows,
            complete: true,
        }),
    )
    .unwrap();
    assert_eq!(detail["evidence"]["model"]["detail"]["step"], 2);
    let payload =
        read_model::metric_payload(&rows, &MetricQuery::default(), &json!({}), None, None, true)
            .unwrap();
    assert_eq!(payload["records"].as_array().unwrap().len(), 2);
    assert_eq!(payload["records"][0]["dataset_id"], "");
    // The length limit still holds.
    let mut long = rows[0].clone();
    long["dataset_id"] = json!("\n".repeat(2001));
    assert!(read_model::validate_journal_observations(&[long], &json!({})).is_err());
}

#[test]
fn a_log_head_reads_past_the_pinned_lines_while_the_whole_file_is_there() {
    let lines: Vec<String> = (1..=5).map(|n| format!("line {n}")).collect();
    let head = |offset_bytes: u64, count: usize| {
        let mut snapshot = snapshot();
        snapshot.attempts[0].stdout = LogTail {
            source: Some("attempts/attempt-001/stdout.log".into()),
            lines: lines.clone(),
            head_lines: lines[..2].to_vec(),
            available_lines: 5,
            offset_bytes,
            ..empty_log()
        };
        let query = LogQuery {
            stream: LogStream::Stdout,
            lines: count,
            head: true,
        };
        let result = read_model::attempt_logs(&snapshot, "attempt-001", &query).unwrap();
        result["streams"]["stdout"]["lines"].clone()
    };
    assert_eq!(head(0, 4), json!(lines[..4]));
    // A window that has moved on no longer starts at the first line.
    assert_eq!(head(4096, 4), json!(lines[..2]));
}

use super::*;

thread_local! {
    pub(super) static VALIDATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn compare_validates_journal_once_before_filtering_and_sampling() {
    let contract = json!({});
    let raw = |step| json!({"name":"loss","unit":"nats/token","value":2,"step":step});
    let mut live: Vec<_> = (0..512)
        .flat_map(|step| observations(&raw(step), &contract, None, Some("journal")).unwrap())
        .collect();
    live.push(live[0].clone());
    let file = [
        raw(0),
        raw(512),
        json!({"name":"rate","unit":"Hz","value":3,"step":1}),
    ];
    let query = MetricQuery {
        max_points: 8,
        names: Some(vec!["loss".into()]),
    };
    let attempt = "attempt-001";
    VALIDATED.set(0);
    let merged = merge_metrics(&file, &live, &contract, Some("file")).unwrap();
    let expected = metric_payload(
        &merged,
        &query,
        &contract,
        Some("canonical_record_journal"),
        Some(attempt),
        true,
    )
    .unwrap();
    assert_eq!(VALIDATED.get(), live.len() + merged.len());
    VALIDATED.set(0);
    let actual =
        attempt_metric_payload(&file, &live, &query, &contract, Some("file"), attempt).unwrap();
    assert_eq!(VALIDATED.get(), live.len() + 2);
    assert_eq!(actual, expected);
    assert_eq!(actual["total_records"], 513);
    assert_eq!(actual["records"].as_array().unwrap().len(), 8);
    assert_eq!(actual["validation"]["total_records"], 514);

    // Even a duplicate that would disappear when provenance is stripped
    // must be rejected before merging.
    live.last_mut().unwrap()["source"] = json!([]);
    assert!(
        attempt_metric_payload(&file, &live, &query, &contract, Some("file"), attempt,).is_err()
    );
}

#[test]
fn multi_metric_downsampling_never_aliases_interleaved_sibling_metrics() {
    let mut records = Vec::new();
    for step in (5..=10_000).step_by(5) {
        records.push(json!({
            "step": step,
            "val/loss": 3.0 - (step as f64) * 1e-4,
            "val/bpb": 1.1 - (step as f64) * 3e-5,
        }));
    }
    let query = MetricQuery {
        max_points: 2000,
        names: Some(vec!["val/loss".into(), "val/bpb".into()]),
    };
    let payload = metric_payload(&records, &query, &json!({}), None, None, false).unwrap();
    let out = payload["records"].as_array().unwrap();
    assert_eq!(out.len(), 2000);
    let loss_steps: Vec<i64> = out
        .iter()
        .filter(|r| r["name"] == "val/loss")
        .map(|r| r["step"].as_i64().unwrap())
        .collect();
    let bpb_steps: Vec<i64> = out
        .iter()
        .filter(|r| r["name"] == "val/bpb")
        .map(|r| r["step"].as_i64().unwrap())
        .collect();
    assert_eq!(loss_steps.len(), 1000);
    assert_eq!(loss_steps, bpb_steps);
    // Specifically verify the middle 2k..=7k window has full coverage for BOTH metrics!
    assert!(
        loss_steps
            .iter()
            .filter(|&&s| (2000..=7000).contains(&s))
            .count()
            >= 490
    );
}

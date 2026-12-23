use super::*;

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

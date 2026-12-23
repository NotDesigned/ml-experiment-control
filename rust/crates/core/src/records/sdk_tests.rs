//! Tables written by the Python SDK.
use super::*;

#[test]
fn sdk_tables_are_events_without_implicit_observations() {
    let importer = JsonlImporter::new(
        "metrics.jsonl",
        json!({"ml_expd":{"metrics_protocol":SDK_PROTOCOL}}),
    )
    .unwrap();
    let table =
        json!({"name":"eval/lengths","columns":["length","acc"],"rows":[[128,0.6]],"step":2000});
    let input = format!("{}\n", json!({"ml_exp":1,"table":table}));
    let (importer, out) = importer.feed(input.as_bytes()).unwrap();
    assert_eq!(
        out.events[0].payload,
        json!({"kind":"metric_table","table":table})
    );
    assert_eq!(out.counts.records, 0);
    let (_, bad) = importer
        .feed(input.replace("eval/lengths", "../bad").as_bytes())
        .unwrap();
    assert_eq!(bad.counts.invalid_lines, 1);
}

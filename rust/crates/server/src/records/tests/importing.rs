//! Encodings and rows of an imported file.
use super::*;

#[test]
fn last_received_metrics_and_worker_stage_do_not_invent_freshness_or_highest_step() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", enabled(), json!({}));
    let guard = store.guard("demo", "run-a").unwrap();
    store
        .append(
            &guard,
            &scope,
            &[
                event(
                    "worker.start",
                    json!({"kind":"lifecycle","data":{"phase":"TRAINING"}}),
                ),
                event("m100", metric(1.0, 100)),
                event("m2", metric(2.0, 2)),
                event(
                    "scheduler.ready",
                    json!({"kind":"lifecycle","data":{"phase":"PREPARING_DATA","state":"RUNNING"}}),
                ),
            ],
        )
        .unwrap();
    let worker = store
        .latest_worker_lifecycle(&guard, &scope)
        .unwrap()
        .unwrap();
    assert_eq!(
        worker,
        json!({"phase":"TRAINING","timestamp":null,"event_id":"worker.start","sequence":1})
    );
    let tail = store.recent_metric_observations(&guard, &scope).unwrap();
    assert_eq!(tail.len(), 2);
    assert_eq!(tail[0]["step"], 100);
    assert_eq!(tail[1]["step"], 2);
    let metric = store
        .latest_metric_observation(&guard, &scope)
        .unwrap()
        .unwrap();
    assert_eq!(metric["observation"]["step"], 2);
    assert_eq!(metric["observation"]["timestamp"], Value::Null);
    assert_eq!(metric["sequence"], 3);
    assert_eq!(
        store.latest_lifecycle(&guard, &scope).unwrap()["state"],
        "RUNNING"
    );
}

pub(super) fn ingest(store: &Store, root_run: &str, scope: &str, bytes: &[u8]) -> Value {
    let mut importer = JsonlImporter::new("metrics.jsonl", json!({})).unwrap();
    for chunk in bytes.chunks(JsonlImporter::INPUT_BOUND) {
        let (next, emission) = importer.feed(chunk).unwrap();
        let guard = store.guard("demo", root_run).unwrap();
        store.append_import(&guard, scope, &emission).unwrap();
        importer = next;
    }
    let emission = importer.finish().unwrap();
    let guard = store.guard("demo", root_run).unwrap();
    store
        .append_import(&guard, scope, &emission)
        .unwrap()
        .document()
}

#[test]
fn archive_import_batches_long_histories_and_replay_never_duplicates_records() {
    let temp = tempfile::tempdir().unwrap();
    let store = Store::open(temp.path(), SEED).unwrap();
    let scope = bound(&store, "run-a", json!({"enabled":false}), json!({}));
    let mut body = String::new();
    for step in 0..65 {
        body.push_str(
            &json!({"name":"loss","unit":"nats/token","step":step,"value":1}).to_string(),
        );
        body.push('\n');
    }

    assert_eq!(
        ingest(&store, "run-a", &scope, body.as_bytes()),
        json!({"status":"COMPLETE","records":65,"invalid_lines":0})
    );
    let guard = store.guard("demo", "run-a").unwrap();
    assert_eq!(store.total(&guard, &scope).unwrap(), 65);
    drop(guard);
    assert_eq!(
        ingest(&store, "run-a", &scope, body.as_bytes())["records"],
        65
    );
    let guard = store.guard("demo", "run-a").unwrap();
    assert_eq!(
        store
            .metric_records_bounded(&guard, "attempt-001", usize::MAX, usize::MAX)
            .unwrap()
            .len(),
        65
    );
}

pub(super) const PLAIN: &str =
    r#"{"name": "loss", "value": 2.5, "unit": "nats/token", "step": 1, "variant_id": "a"}"#;

pub(super) fn plain_line() -> Vec<u8> {
    format!("{PLAIN}\n").into_bytes()
}

pub(super) fn long_history() -> Vec<u8> {
    (0..65)
        .flat_map(|step| {
            format!(
                "{{\"name\": \"loss\", \"value\": 2.5, \"unit\": \"nats/token\", \"step\": {step}, \"variant_id\": \"a\"}}\n"
            )
            .into_bytes()
        })
        .collect()
}

pub(super) fn padded_line(total: usize) -> Vec<u8> {
    let mut line = br#"{"name":"loss","value":1,"unit":"u","padding":""#.to_vec();
    line.resize(total - 3, b'x');
    line.extend(b"\"}\n");
    line
}

pub(super) fn oversized_then_empty() -> Vec<u8> {
    let mut bytes = vec![b'x'; 140000];
    bytes.extend(b"\n{}\n");
    bytes
}

#[derive(Clone, Copy)]
pub(super) enum Encoding {
    Utf8Bom,
    Utf16LeBom,
    Utf16Be,
    Utf32LeBom,
    Utf32Be,
}

pub(super) fn encoded_as(text: &str, encoding: Encoding) -> Vec<u8> {
    match encoding {
        Encoding::Utf8Bom => [&[0xefu8, 0xbb, 0xbf][..], text.as_bytes()].concat(),
        Encoding::Utf16LeBom => [0xff, 0xfe]
            .into_iter()
            .chain(text.encode_utf16().flat_map(u16::to_le_bytes))
            .collect(),
        Encoding::Utf16Be => text.encode_utf16().flat_map(u16::to_be_bytes).collect(),
        Encoding::Utf32LeBom => [0xff, 0xfe, 0, 0]
            .into_iter()
            .chain(text.chars().map(u32::from).flat_map(u32::to_le_bytes))
            .collect(),
        Encoding::Utf32Be => text
            .chars()
            .map(u32::from)
            .flat_map(u32::to_be_bytes)
            .collect(),
    }
}

pub(super) fn encoded(encoding: Encoding) -> Vec<u8> {
    encoded_as(PLAIN, encoding)
}

/// One expected journal row. `None` leaves the digest to the payload comparison.
pub(super) struct Row {
    pub(super) prefix: &'static str,
    pub(super) digest: Option<&'static str>,
    pub(super) payload: Value,
}

pub(super) fn diagnostic_row(digest: &'static str) -> Row {
    Row {
        prefix: "invalid",
        digest: Some(digest),
        payload: json!({"kind":"diagnostic","data":{"diagnostic":"INVALID_METRIC_JSONL"}}),
    }
}

pub(super) fn metric_row(digest: Option<&'static str>, observations: Vec<Value>) -> Row {
    Row {
        prefix: "archive",
        digest,
        payload: json!({"kind":"metrics","observations":observations}),
    }
}

pub(super) fn plain_observation(step: i64) -> Value {
    json!({"error":null,"errors":[],"invalid_value":null,"name":"loss","protocol_id":null,
        "source":"exact-attempt-worker","status":"VALID","step":step,"unit":"nats/token",
        "value":2.5,"variant_id":"a"})
}

pub(super) fn small_observation(
    value: Value,
    status: &str,
    errors: &[&str],
    invalid: Value,
) -> Value {
    json!({"error":errors.first(),"errors":errors,"invalid_value":invalid,"name":"loss",
        "protocol_id":null,"source":"exact-attempt-worker","status":status,"unit":"u",
        "value":value,"variant_id":null})
}

pub(super) fn failed_observation(text: &str) -> Value {
    small_observation(
        json!(null),
        "FAILED",
        &["NONFINITE_OR_MISSING_VALUE"],
        json!(text),
    )
}

/// One line holding `value`, and the one failed row its `invalid_value` text makes.
pub(super) fn invalid_value_case(
    label: &'static str,
    value: &str,
    digest: &'static str,
    text: &str,
) -> ImportCase {
    ImportCase {
        label,
        files: vec![(
            "metrics.jsonl",
            format!("{{\"name\":\"loss\",\"value\":{value},\"unit\":\"u\"}}\n").into_bytes(),
        )],
        records: 1,
        invalid_lines: 0,
        rows: vec![metric_row(Some(digest), vec![failed_observation(text)])],
    }
}

pub(super) struct ImportCase {
    pub(super) label: &'static str,
    pub(super) files: Vec<(&'static str, Vec<u8>)>,
    pub(super) records: u64,
    pub(super) invalid_lines: u64,
    pub(super) rows: Vec<Row>,
}

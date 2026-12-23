use ml_exp_server::{
    experiments::{Diagnostic, EvidenceDocument, EvidenceProblem, LogTail},
    read_model::{self, LiveMetrics, LogQuery, LogStream, MetricQuery},
};
use serde_json::{Value, json};
#[path = "../common/read_model.rs"]
mod support;
use support::*;

mod journal;

fn metric(name: &str, value: Value, step: u64) -> Value {
    json!({"name":name,"unit":"nats/token","value":value,"step":step})
}
fn live(records: &[Value]) -> Vec<Value> {
    records
        .iter()
        .flat_map(|record| {
            ml_exp_core::metrics::observations(record, &json!({}), None, Some("journal")).unwrap()
        })
        .collect()
}

#[test]
fn exact_current_and_live_receive_order_never_choose_the_largest_scientific_step() {
    let mut snapshot = snapshot();
    let mut other = attempt("attempt-002");
    other.status = evidence("attempt-002", "status", json!({"state":"SUCCEEDED"}));
    other.metrics.records = vec![metric("loss", json!(999), 99999)];
    snapshot.attempts.push(other);
    let records = live(&[metric("loss", json!(4), 1000), metric("loss", json!(0), 0)]);
    let result = read_model::run_detail(
        &snapshot,
        2_000_000.0,
        Some(LiveMetrics {
            attempt_id: "attempt-001",
            records: &records,
            complete: true,
        }),
    )
    .unwrap();
    assert_eq!(result["evidence"]["model"]["detail"]["value"], 0);
    assert_eq!(result["evidence"]["model"]["detail"]["step"], 0);
    assert_eq!(result["evidence"]["scheduler"]["state"], "QUEUED");
    assert_eq!(
        result["evidence"]["scheduler"]["detail"]["queue"]["reason"],
        "Resources"
    );
    assert_eq!(
        result["evidence"]["model"]["source"],
        "canonical_record_journal"
    );
    assert_eq!(result["evidence"]["model"]["not_a_heartbeat"], true);
    let listing = read_model::run_attempts(&snapshot).unwrap();
    assert_eq!(listing["attempts"][0]["current"], true);
    assert!(matches!(
        read_model::run_detail(
            &snapshot,
            0.0,
            Some(LiveMetrics {
                attempt_id: "attempt-002",
                records: &records,
                complete: true
            })
        ),
        Err(read_model::Error::Identity)
    ));
    assert!(matches!(
        read_model::attempt_metrics(
            &snapshot,
            "attempt-001",
            &MetricQuery::default(),
            Some(LiveMetrics {
                attempt_id: "attempt-002",
                records: &records,
                complete: true
            })
        ),
        Err(read_model::Error::Identity)
    ));
    snapshot.current_attempt_id = None;
    let no_current = read_model::run_detail(&snapshot, 0.0, None).unwrap();
    assert!(no_current["evidence"]["scheduler"]["state"].is_null());
    assert!(
        no_current["evidence"]["model"]["detail"]
            .as_object()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn unknown_producer_timestamps_never_borrow_snapshot_time_or_file_mtime() {
    let mut snapshot = snapshot();
    snapshot.current_status = evidence("attempt-001", "status", json!({"state":"RUNNING"}));
    snapshot.attempts[0].collection = evidence(
        "attempt-001",
        "collection",
        json!({"process_state":"RUNNING","worker_state":"RUNNING"}),
    );
    snapshot.attempts[0].metrics.records = vec![metric("loss", json!(3), 0)];
    let result = read_model::run_detail(&snapshot, 1_000_000.0, None).unwrap();
    for name in ["scheduler", "worker", "process", "model"] {
        assert!(result["evidence"][name]["as_of"].is_null(), "{name}");
        assert!(result["evidence"][name]["stale"].is_null(), "{name}");
        assert_eq!(result["evidence"][name]["freshness"], "UNKNOWN");
    }
    snapshot.attempts[0].collection = evidence(
        "attempt-001",
        "collection",
        json!({"process_state":"RUNNING","process_observed_at":0,"observed_at":99999}),
    );
    let result = read_model::run_detail(&snapshot, 100_000.0, None).unwrap();
    assert_eq!(result["evidence"]["process"]["as_of"], 0.0);
    assert_eq!(result["evidence"]["process"]["stale"], true);
}

#[test]
fn training_process_scheduler_and_unmigrated_publication_remain_independent() {
    let mut snapshot = snapshot();
    snapshot.current_status = evidence("attempt-001", "status", json!({"state":"FAILED"}));
    snapshot.attempts[0].collection = evidence(
        "attempt-001",
        "collection",
        json!({"process_state":"SUCCEEDED","worker_state":"LOST","process_evidence":{"exit_code":0},
        "status":"AVAILABLE","verification":"SHA256_VERIFIED","download_available":true}),
    );
    let result = read_model::attempt_collection(&snapshot, "attempt-001", 0.0).unwrap();
    assert_eq!(result["training"]["status"], "COMPLETED");
    assert_eq!(result["training"]["exit_code"], 0);
    assert_eq!(result["evidence"]["scheduler"]["state"], "FAILED");
    assert_eq!(result["evidence"]["worker"]["state"], "LOST");
    assert_eq!(result["status"], "NOT_OBSERVED");
    assert_eq!(result["verification"], "PENDING");
    assert_eq!(result["download_available"], false);
    for (state, code) in [("FAILED", 0), ("SUCCEEDED", 1), ("RUNNING", 0)] {
        snapshot.attempts[0].collection = evidence(
            "attempt-001",
            "collection",
            json!({"process_state":state,"process_evidence":{"exit_code":code}}),
        );
        let conflicting = read_model::attempt_collection(&snapshot, "attempt-001", 0.0).unwrap();
        assert_eq!(conflicting["training"]["status"], "UNKNOWN");
        assert_eq!(
            conflicting["training"]["diagnostic"],
            "PROCESS_STATE_EXIT_CODE_CONFLICT"
        );
        assert_eq!(conflicting["training"]["exit_code"], code);
        assert_eq!(conflicting["training"]["process_state"], state);
    }
    snapshot.current_status = evidence("attempt-001", "status", json!({"state":"SUCCEEDED"}));
    snapshot.attempts[0].collection = EvidenceDocument::Missing;
    assert_eq!(
        read_model::attempt_collection(&snapshot, "attempt-001", 0.0).unwrap()["training"]["status"],
        "UNKNOWN"
    );
    snapshot.attempts[0]
        .manifest
        .metadata
        .insert("state".into(), json!("SUCCEEDED"));
    snapshot.attempts[0]
        .manifest
        .metadata
        .insert("return_code".into(), json!(0));
    assert_eq!(
        read_model::attempt_collection(&snapshot, "attempt-001", 0.0).unwrap()["training"]["status"],
        "UNKNOWN"
    );
}

#[test]
fn raw_metadata_uses_shared_redaction_and_only_daemon_assessments_may_publish_classes() {
    let mut snapshot = snapshot();
    snapshot.run.metadata.insert("environment".into(),json!({"API_KEY":"private-value","proxy":"https://user:pass@host","normal":"Bearer abcdef"}));
    snapshot
        .run
        .metadata
        .insert("failure_class".into(), json!("producer-claim"));
    snapshot.run.metadata.insert(
        "resume_checkpoint".into(),
        json!({"failure_class":"nested-producer-claim","password":"hidden"}),
    );
    let mut detail = read_model::run_detail(&snapshot, 0.0, None).unwrap();
    assert!(detail["failure_assessment"]["failure_summary"].is_null());
    detail
        .as_object_mut()
        .unwrap()
        .shift_remove("failure_assessment");
    let text = serde_json::to_string(&detail).unwrap();
    for secret in [
        "private-value",
        "user:pass",
        "abcdef",
        "producer-claim",
        "nested-producer-claim",
        "hidden",
    ] {
        assert!(!text.contains(secret), "{secret}");
    }
    snapshot.attempts[0].status = evidence(
        "attempt-001",
        "status",
        json!({"state":"FAILED","started_at":100,"updated_at":200}),
    );
    snapshot.attempts[0].collection = evidence(
        "attempt-001",
        "collection",
        json!({"process_state":"FAILED","observed_at":200,"failure_class":"model"}),
    );
    let show = read_model::attempt_show(&snapshot, "attempt-001", 300.0).unwrap();
    assert!(show["collection"]["failure_class"].is_null());
    assert_eq!(
        show["failure_assessment"]["failure_summary"]["failure_class"],
        "model"
    );
}

#[test]
fn unavailable_and_foreign_evidence_cannot_turn_into_a_successful_snapshot() {
    let mut snapshot = snapshot();
    snapshot.current_status = evidence("attempt-001", "status", json!({"state":"SUCCEEDED"}));
    snapshot.attempts[0].status = EvidenceDocument::Unavailable {
        source: "attempts/attempt-001/status.json".into(),
        code: EvidenceProblem::InvalidJson,
    };
    let result = read_model::run_detail(&snapshot, 0.0, None).unwrap();
    assert!(result["scheduler_state"].is_null());
    assert_eq!(
        result["evidence"]["scheduler"]["evidence_availability"]["availability"],
        "UNAVAILABLE"
    );
    snapshot.attempts[0].collection = evidence(
        "attempt-002",
        "collection",
        json!({"process_state":"SUCCEEDED"}),
    );
    assert!(matches!(
        read_model::run_detail(&snapshot, 0.0, None),
        Err(read_model::Error::Identity)
    ));
    assert!(matches!(
        read_model::attempt_show(&snapshot, "attempt-001", 0.0),
        Err(read_model::Error::Identity)
    ));
}

#[test]
fn scientific_metric_names_units_and_contexts_survive_metadata_redaction() {
    let mut snapshot = snapshot();
    let schema = json!({"definitions":{"token":{"unit":"nats/token"},"password":{"unit":"bits/raw byte"},"api_key":{"unit":"fraction"}}});
    let contract = json!({"metrics_schema":schema,"protocol_id":"sha256:protocol","context":{"token":"literal scientific protocol parameter"}});
    snapshot
        .run
        .metadata
        .insert("evaluation".into(), contract.clone());
    snapshot
        .run
        .metadata
        .insert("environment".into(), json!({"TOKEN":"secret-env"}));
    snapshot.attempts[0].metrics.records = vec![
        json!({"step":0,"token":0,"password":1,"api_key":2}),
        json!({"name":"password","unit":"bits/raw byte","value":3,"variant_id":"α","dataset_id":"d","checkpoint_id":"c","protocol_id":"p","summary":true}),
    ];
    let result =
        read_model::attempt_metrics(&snapshot, "attempt-001", &MetricQuery::default(), None)
            .unwrap();
    assert_eq!(result["records"][0]["name"], "token");
    assert_eq!(result["records"][0]["value"], 0);
    assert_eq!(result["records"][1]["name"], "password");
    assert_eq!(result["records"][1]["value"], 1);
    assert_eq!(result["records"][3]["variant_id"], "α");
    assert_eq!(result["records"][3]["summary"], true);
    assert!(
        !serde_json::to_string(&result)
            .unwrap()
            .contains("secret-env")
    );
    let detail = read_model::run_detail(&snapshot, 0.0, None).unwrap();
    assert!(
        !serde_json::to_string(&detail)
            .unwrap()
            .contains("secret-env")
    );
}

#[test]
fn scientific_assignment_spellings_are_preserved_in_all_four_read_views() {
    let mut snapshot = snapshot();
    snapshot.attempts[0].metrics.records = vec![
        json!({"name":"token=entropy","unit":"secret=joule","value":2,
        "step":7,"variant_id":"token=variant","protocol_id":"secret=protocol","checkpoint_id":"token=checkpoint","summary":false}),
    ];
    for output in [
        read_model::run_detail(&snapshot, 0.0, None).unwrap(),
        read_model::attempt_show(&snapshot, "attempt-001", 0.0).unwrap(),
        read_model::attempt_collection(&snapshot, "attempt-001", 0.0).unwrap(),
    ] {
        let detail = &output["evidence"]["model"]["detail"];
        assert_eq!(detail["name"], "token=entropy");
        assert_eq!(detail["unit"], "secret=joule");
        assert_eq!(detail["variant_id"], "token=variant");
        assert_eq!(detail["protocol_id"], "secret=protocol");
        assert_eq!(detail["checkpoint_id"], "token=checkpoint");
        assert_eq!(detail["summary"], false);
    }
    let metrics =
        read_model::attempt_metrics(&snapshot, "attempt-001", &MetricQuery::default(), None)
            .unwrap();
    assert_eq!(metrics["records"][0]["name"], "token=entropy");
    assert_eq!(metrics["records"][0]["unit"], "secret=joule");
    snapshot.attempts[0].metrics.records =
        vec![json!({"step":7,"token":0,"password":1,"api_key":2})];
    for output in [
        read_model::run_detail(&snapshot, 0.0, None).unwrap(),
        read_model::attempt_show(&snapshot, "attempt-001", 0.0).unwrap(),
        read_model::attempt_collection(&snapshot, "attempt-001", 0.0).unwrap(),
    ] {
        let detail = &output["evidence"]["model"]["detail"];
        assert_eq!(detail["token"], 0);
        assert_eq!(detail["password"], 1);
        assert_eq!(detail["api_key"], 2);
    }
    snapshot.attempts[0].metrics.records = vec![
        json!({"name":"loss","unit":{"API_KEY":"hidden-unit"},"value":{"password":"hidden-value"}}),
    ];
    let output = read_model::run_detail(&snapshot, 0.0, None).unwrap();
    let encoded = serde_json::to_string(&output).unwrap();
    assert!(!encoded.contains("hidden-unit") && !encoded.contains("hidden-value"));
    assert_eq!(output["evidence"]["model"]["detail"]["value"], Value::Null);
    assert_eq!(output["evidence"]["model"]["detail"]["status"], "FAILED");
}

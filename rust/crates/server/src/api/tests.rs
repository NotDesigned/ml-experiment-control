use super::*;
use serde_json::json;
#[test]
fn slurm_running_time_excludes_submission_and_delivery() {
    let run = json!({"created_at":"1970-01-01T00:00:00Z","backend":{"time":"00:15:00"}});
    let timing = |meta: Option<&Value>| {
        Api::timing_from_meta(
            run.as_object().unwrap(),
            RunKind::Slurm,
            Some("attempt-002"),
            "RUNNING".into(),
            meta,
            810,
        )
        .unwrap()
    };
    let mut meta = json!({
        "attempt_id":"attempt-002","state":"RUNNING",
        "started_at":"1970-01-01T00:00:10Z","elapsed_seconds":47
    });
    let active = timing(Some(&meta));
    assert_eq!(active["running_seconds"], 47);
    assert_eq!(active["remaining_seconds"], 853);
    assert_eq!(active["submission_started_at"], meta["started_at"]);
    assert!(active["started_at"].is_null());
    assert!(active["queued_seconds"].is_null());

    meta["elapsed_seconds"] = json!(0);
    assert_eq!(timing(Some(&meta))["remaining_seconds"], 900);
    meta["elapsed_seconds"] = json!(901);
    assert_eq!(timing(Some(&meta))["remaining_seconds"], 0);
    meta["state"] = json!("SUCCEEDED");
    let finished = timing(Some(&meta));
    assert_eq!(finished["running_seconds"], 901);
    assert!(finished["remaining_seconds"].is_null());

    meta["state"] = json!("RUNNING");
    meta["attempt_id"] = json!("attempt-001");
    let foreign = timing(Some(&meta));
    assert!(foreign["submission_started_at"].is_null());
    meta["attempt_id"] = json!("attempt-002");
    meta["elapsed_seconds"] = Value::Null;
    for unknown in [foreign, timing(Some(&meta)), timing(None)] {
        assert!(unknown["running_seconds"].is_null());
        assert!(unknown["remaining_seconds"].is_null());
    }
}

#[test]
fn query_decoding_preserves_unicode_and_rejects_ambiguous_or_lossy_inputs() {
    let q = metric_query(Some(
        "name=%E8%AE%AD%E7%BB%83%2Floss&name=token&max_points=2",
    ))
    .unwrap();
    assert_eq!(q.names.unwrap(), vec!["训练/loss", "token"]);
    for q in [
        "name=%FF",
        "name=%GG",
        "name=%",
        "max_points=1&max_points=2",
        "format=records",
        "keys=loss",
        "unknown=x",
        "max_points=0",
    ] {
        assert!(metric_query(Some(q)).is_err(), "{q}");
    }
    for q in [
        "lines=0",
        "lines=-1",
        "lines=10001",
        "stream=foreign",
        "stream=both&stream=stderr",
        "secret=value",
    ] {
        assert!(log_query(Some(q)).is_err(), "{q}");
    }
    assert!(no_parameters(None).is_ok());
    assert!(no_parameters(Some("x=1")).is_err());
    assert_eq!(
        exact_identity("r::attempt-001").unwrap(),
        ("r".into(), "attempt-001".into())
    );
    for s in ["r", "r::latest", "r::attempt-001::x", "../r::attempt-001"] {
        assert!(exact_identity(s).is_err());
    }
}
#[test]
fn known_secret_echo_detection_never_changes_scientific_content() {
    let secret = "1234567890123456789012345678901234567890";
    let numeric: Value = serde_json::from_str(secret).unwrap();
    for value in [
        json!({"note":format!("prefix-{secret}-suffix")}),
        json!({secret:2.5}),
        json!({"value":numeric}),
    ] {
        let original = value.clone();
        assert!(contains_secret(&value, secret));
        assert_eq!(value, original);
    }
    assert!(!contains_secret(
        &json!({"token":2.5,"password":3.5,"unit":"nats/token"}),
        secret
    ));
}

use super::*;
use ml_exp_core::cloud::pai;

#[test]
fn exec_output_round_trips_long_json_and_redacts_beyond_4096() {
    let record = json!({"data": "x".repeat(8192), "end": "λ"});
    let line = record.to_string();
    let prefix = "z".repeat(4096);
    let payload = json!({
        "lines": [line, format!("{prefix} password=synthetic")],
        "exit_code": 0,
        "finished": true
    });
    let output = SavedExecOutput::from_payload(&payload).unwrap();
    let saved: SavedExecOutput = serde_json::from_slice(&encode(&output).unwrap()).unwrap();
    assert_eq!(saved.lines[0], line);
    assert_eq!(
        serde_json::from_str::<Value>(&saved.lines[0]).unwrap(),
        record
    );
    assert_eq!(saved.lines[1], format!("{prefix} password=<redacted>"));
    assert_eq!(saved.exit_code, Some(0));
    assert!(saved.finished);
}

/// A mount that the provider refuses fails the job before its command can write a line.
#[test]
fn a_job_that_never_ran_is_explained_by_the_provider() {
    let diag = json!({"reason_code":"DatasetMountFailed","reason_message":"mount failed",
        "sub_status":null,"events":["pod created",""],"pods":[]});
    assert_eq!(
        provider_reason(&diag),
        [
            "[provider] DatasetMountFailed",
            "[provider] mount failed",
            "[provider] pod created"
        ]
    );
    assert!(provider_reason(&json!({"pods":[]})).is_empty());
}

#[test]
fn a_failed_sync_job_says_its_last_line_without_a_signed_address() {
    let logs = json!({"pods":[{"logs":["Traceback","cannot download part_000: HTTP Error 403",
        "GET https://bucket.example/part_000?Signature=synthetic", ""]}]});
    let said = super::jobs::last_words(&logs);
    assert_eq!(said, ": cannot download part_000: HTTP Error 403");
    let silent = json!({"reason_code":"DatasetMountFailed","events":[],"pods":[]});
    assert_eq!(
        super::jobs::last_words(&silent),
        ": [provider] DatasetMountFailed"
    );
    assert_eq!(super::jobs::last_words(&json!({"pods":[]})), "");
}

#[test]
fn exec_provider_fallback_keeps_complete_rows_within_tail_budget() {
    let line = json!({"data": "y".repeat(8192)}).to_string();
    let marker = format!("{EXIT_MARKER}0");
    let rows = json!(["older", line, marker]);
    let logs = pai::exec_log_tail(&rows, 2);
    assert_eq!(
        logs,
        pai::exec_log_tail(&json!(format!("{line}\n{marker}\n")), 2)
    );
    let diag = experiment_redact::redact_json(json!({"pods": [{"logs": logs}]}));
    assert_eq!(extract_exec_logs_and_exit(&diag), (vec![line], Some(0)));
    let oversized = json!(["x".repeat(256 * 1024), "last"]);
    assert_eq!(pai::exec_log_tail(&oversized, 2), vec!["last"]);
}

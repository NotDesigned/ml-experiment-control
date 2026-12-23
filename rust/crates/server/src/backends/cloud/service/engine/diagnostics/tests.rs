use super::*;
fn parent() -> Job {
    serde_json::from_value(
            json!({"project":"demo","run_id":"train","attempt_id":"attempt-001",
            "submission_token":"a".repeat(32),"source_id":format!("source.{}","b".repeat(64)),
            "image":format!("registry.example/team/image@sha256:{}","c".repeat(64)),
            "command":["/worker","cloud-launch","--package-url","https://api.example/package","--sync"],
            "gpus":1,"cpus":8,"memory_gb":64,"max_time_seconds":900,"priority":5}),
        )
        .unwrap()
}
#[test]
fn deterministic_readonly_cpu_job_preserves_image_and_never_runs_worker_or_training() {
    let parent = parent();
    let lineage = json!({"action":"action-0123456789abcdef","request_id":"d".repeat(32)});
    let config = json!({"contract":"sync-diagnostic.v1"});
    let job = compiled(&parent, &lineage, &config, SCRIPT).unwrap();
    assert!(job == compiled(&parent, &lineage, &config, SCRIPT).unwrap());
    assert_eq!(
        (job.gpus, job.cpus, job.memory_gb, job.max_time_seconds),
        (0, 2, 4, 300)
    );
    assert!(job.read_only_storage);
    assert_eq!(job.image, parent.image);
    assert_eq!(job.source_id, parent.source_id);
    assert_eq!(&job.command[..2], &["python3", "-c"]);
    assert!(
        !job.command
            .iter()
            .any(|s| s == "--sync" || s == "cloud-launch")
    );
    assert_ne!(job.submission_token, parent.submission_token);
    let changed = compiled(&parent, &lineage, &config, "future launcher").unwrap();
    assert!(changed != job);
    assert!(
        compiled(&parent, &lineage, &config, &job.command[2]).unwrap() == job,
        "saved intent uses its original launcher after an API upgrade"
    );
}
#[test]
fn persisted_intent_survives_restart_before_outbox_creation_and_keeps_original_launcher() {
    let temp = tempfile::tempdir().unwrap();
    let parent = parent();
    let lineage = json!({"action":"action-0123456789abcdef","request_id":"d".repeat(32)});
    let config = json!({"contract":"sync-diagnostic.v1"});
    let saved = Saved {
        lineage: lineage.clone(),
        parent: parent.clone(),
        parent_job_id: "dlc-original".into(),
        job: compiled(&parent, &lineage, &config, "original launcher").unwrap(),
        created_at: "2026-11-05T00:00:00Z".into(),
        report: None,
        logs_error: None,
    };
    let filename = name(&lineage).unwrap();
    {
        let directory = Directory::open(temp.path(), false).unwrap();
        write(&directory, &filename, &saved).unwrap();
    }
    // Reopen only the retained intent: no outbox or provider was created.
    let directory = Directory::open(temp.path(), false).unwrap();
    let recovered: Saved = serde_json::from_value(read(&directory, &filename).unwrap()).unwrap();
    recovered.validate(&lineage, &parent, &config).unwrap();
    assert!(recovered.job == saved.job);
    assert_eq!(recovered.job.command[2], "original launcher");
    assert_eq!(
        Outbox::slot(&recovered.job).unwrap(),
        Outbox::slot(&saved.job).unwrap()
    );
    assert!(recovered.job != compiled(&parent, &lineage, &config, SCRIPT).unwrap());
    assert!(
        recovered
            .validate(&json!({"request_id":"e".repeat(32)}), &parent, &config)
            .is_err()
    );
    let mut changed = parent.clone();
    changed.image = format!("registry.example/team/image@sha256:{}", "f".repeat(64));
    assert!(recovered.validate(&lineage, &changed, &config).is_err());
    assert!(
        recovered
            .validate(&lineage, &parent, &json!({"contract":"changed"}))
            .is_err()
    );
    assert!(
        write(&directory, &filename, &saved).is_err(),
        "intent cannot be replaced"
    );
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 1);
}
/// The lines `sync_diagnostic.py` prints for a report of this text.
fn lines_of(text: &str) -> Vec<String> {
    let digest = helper::sha256_bytes(text.as_bytes());
    let chunks: Vec<_> = text.as_bytes().chunks(1800).collect();
    chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| {
            format!(
                "{PART_PREFIX}{}:{index}:{}:{}",
                &digest[7..],
                chunks.len(),
                std::str::from_utf8(chunk).unwrap()
            )
        })
        .collect()
}
fn config() -> Value {
    json!({"contract":"sync-diagnostic.v1","action":"action-0123456789abcdef","request_id":"a".repeat(32)})
}
fn large(config: &Value) -> Value {
    let mut value = config.clone();
    value["filler"] = json!("x".repeat(30000));
    value
}
#[test]
fn the_line_the_launcher_prints_is_the_line_this_reads() {
    // The same line is pinned in tests/test_sync_diagnostic.py.
    let line = "ML_EXPD_DIAGNOSTIC_PART=265ee923a61584279face2967b07f430b70f20d8d36ab06bc1ccf8d66cde6446:0:1:{\"contract\":\"sync-diagnostic.v1\"}";
    let config = json!({"contract":"sync-diagnostic.v1"});
    assert_eq!(report(&json!(line), &config), Some(config));
}
#[test]
fn a_report_is_read_from_parts_in_any_order_repeated_and_across_pods() {
    let config = config();
    let whole = large(&config);
    let lines = lines_of(&whole.to_string());
    assert!(lines.len() > 10);
    assert!(report(&json!({"Logs":["no report yet"]}), &config).is_none());
    let mut first_pod: Vec<String> = lines
        .iter()
        .rev()
        .map(|line| format!("2026-11-06T00:00:00Z {line}"))
        .collect();
    let second_pod = first_pod.split_off(5);
    let logs = json!([{"Logs":first_pod},{"Logs":second_pod.join("\n")},{"Logs":[lines[0]]}]);
    assert_eq!(report(&logs, &config), Some(whole));
}
#[test]
fn an_incomplete_set_is_no_report_until_its_last_part_arrives() {
    let config = config();
    let whole = large(&config);
    let mut lines = lines_of(&whole.to_string());
    let last = lines.pop().unwrap();
    assert!(report(&json!({"Logs":lines}), &config).is_none());
    lines.push(last);
    assert_eq!(report(&json!({"Logs":lines}), &config), Some(whole));
}
#[test]
fn corrupt_foreign_oversized_or_malformed_parts_are_no_report() {
    let config = config();
    let whole = large(&config);
    let text = whole.to_string();
    let good = lines_of(&text);
    // A changed chunk under the original digest.
    let mut corrupt = good.clone();
    corrupt[1] = corrupt[1].replacen("xxxx", "xxxy", 1);
    assert!(report(&json!(corrupt), &config).is_none());
    // Another diagnostic's complete report, with a valid digest.
    for key in ["request_id", "action", "contract"] {
        let mut foreign = whole.clone();
        foreign[key] = json!("foreign");
        assert!(report(&json!(lines_of(&foreign.to_string())), &config).is_none());
    }
    // Valid parts and digest for a report over the cap.
    let mut over = config.clone();
    over["filler"] = json!("x".repeat(MAX_REPORT_BYTES));
    assert!(report(&json!(lines_of(&over.to_string())), &config).is_none());
    // A foreign set beside the right one does not hide it, and order does not matter.
    let mut foreign = whole.clone();
    foreign["request_id"] = json!("b".repeat(32));
    let mut both = lines_of(&foreign.to_string());
    both.extend(good.clone());
    assert_eq!(report(&json!(both), &config), Some(whole));
    // Lines that are not a part.
    let digest = helper::sha256_bytes(text.as_bytes());
    let digest = &digest[7..];
    for line in [
        format!("{PART_PREFIX}{digest}"),
        format!("{PART_PREFIX}{digest}:0"),
        format!("{PART_PREFIX}{digest}:0:0:{text}"),
        format!("{PART_PREFIX}{digest}:1:1:{text}"),
        format!("{PART_PREFIX}{digest}:x:1:{text}"),
        format!("ML_EXPD_DIAGNOSTIC={text}"),
    ] {
        assert!(report(&json!(line), &config).is_none(), "{line}");
    }
    // A count that disagrees is another set, so it cannot complete this one.
    let mut mixed = good;
    mixed[0] = mixed[0].replacen(&format!(":0:{}:", mixed.len()), ":0:1:", 1);
    assert!(report(&json!(mixed), &config).is_none());
}

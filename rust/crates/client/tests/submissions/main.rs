//! Typed native submissions on a real loopback HTTP socket; no scheduler used.
use ml_exp_client::{
    Client, Error,
    submissions::{self, Command},
};
use ml_exp_core::first_submission::native::creation::Request;
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::TcpListener,
    time::{Duration, Instant},
};

mod checkpoints;
mod effects;
use effects::{creation_receipt, creation_request};

const ID: &str = "action-0123456789abcdef";
#[test]
fn diagnostic_observation_and_creation_share_exact_lineage_without_replaying_sync() {
    let request = "d".repeat(32);
    let value = json!({"contract":"readonly-diagnostic.v1","lineage":{"action":ID,"request_id":request},
        "resources":{"gpus":0,"cpus":2,"memory_gb":4},"max_time_seconds":300,"storage_read_only":true,"training_replayed":false});
    for status in [false, true] {
        let plan = submissions::plan(Command::SyncDiagnostic {
            submission: ID,
            request_id: &request,
            status,
        })
        .unwrap();
        assert_eq!(plan.is_mutation(), !status);
        assert!(submissions::response(&plan, value.clone()).is_ok());
        let mut wrong = value.clone();
        wrong["lineage"]["request_id"] = json!("a".repeat(32));
        assert!(submissions::response(&plan, wrong).is_err());
        let mut writable = value.clone();
        writable["storage_read_only"] = json!(false);
        assert!(submissions::response(&plan, writable).is_err());
    }
}
#[test]
fn synchronization_read_and_retry_have_separate_effects_and_exact_failed_identity() {
    let id = "a".repeat(32);
    let read = submissions::plan(Command::SyncStatus {
        submission: ID,
        request_id: &id,
    })
    .unwrap();
    assert!(!read.is_mutation());
    let value = json!({"submission_id":ID,"synchronization":{"request_id":id,"resources":{"gpus":0,"cpus":2,"memory_gb":4},"max_time_seconds":600,"training_replayed":false,"retry_limit":1,"retry":{"expected_failed_job_id":"dlc-old"}}});
    assert!(submissions::response(&read, value.clone()).is_ok());
    let retry = submissions::plan(Command::SyncRetry {
        submission: ID,
        request_id: &id,
        request: ml_exp_core::cloud::exchange::SyncRetry {
            expected_failed_job_id: "dlc-old".into(),
            confirmation: format!("RETRY SYNC {ID} {id} dlc-old"),
        },
    })
    .unwrap();
    assert!(retry.is_mutation());
    assert!(submissions::response(&retry, value.clone()).is_ok());
    let mut configured = value.clone();
    configured["synchronization"]["resources"] = json!({"gpus":0,"cpus":16,"memory_gb":64});
    configured["synchronization"]["max_time_seconds"] = json!(86400);
    assert!(submissions::response(&read, configured.clone()).is_ok());
    let mut gpu = configured.clone();
    gpu["synchronization"]["resources"]["gpus"] = json!(1);
    assert!(submissions::response(&read, gpu).is_err());
    let mut no_limit = configured;
    no_limit["synchronization"]["max_time_seconds"] = json!(0);
    assert!(submissions::response(&read, no_limit).is_err());
    let mut wrong = value;
    wrong["synchronization"]["retry"]["expected_failed_job_id"] = json!("dlc-other");
    assert!(submissions::response(&retry, wrong).is_err());
}
#[test]
fn discovery_accepts_retained_preparation_before_any_submission_exists() {
    let plan = submissions::plan(Command::Discovery {
        project: "demo",
        run: "train",
    })
    .unwrap();
    assert!(!plan.is_mutation());
    let id = format!("preparation-{}", "a".repeat(32));
    let value = json!({"project":"demo","run_id":"train","preparation_id":id,"status":"PREPARED","confirmation":format!("PREPARE {id}"),"training_authorized":false,"scheduler_submitted":false});
    assert!(submissions::response(&plan, value.clone()).is_ok());
    let mut wrong = value;
    wrong["run_id"] = json!("other");
    assert!(submissions::response(&plan, wrong).is_err());
}
#[test]
fn checkpoint_free_retry_requires_exact_parent() {
    let request: ml_exp_core::first_submission::native::retry::Request = serde_json::from_value(json!({
        "confirmation":format!("RETRY {ID}"),"restart_from":{"run_id":"train","attempt_id":"attempt-001"},"max_gpu_hours":2.0,"reason":"cache repair"
    })).unwrap();
    let plan = submissions::plan(Command::Retry {
        submission: ID,
        request: &request,
    })
    .unwrap();
    let response = json!({"parent_submission_id":ID,"project":"demo","run_id":"train","attempt_id":"attempt-002",
        "request_sha256":request.identity(ID).unwrap(),"restart_from":request.restart_from,"max_gpu_hours":2.0,
        "retry_state":"CREATED","scheduler_mutation_performed":false,"next_action":"PREPARE_NEW_ACTION","reused":false,
        "reserved_gpu_seconds":7200,"run_sha256":format!("sha256:{}","b".repeat(64)),"attempt_sha256":format!("sha256:{}","c".repeat(64))});
    assert!(submissions::response(&plan, response.clone()).is_ok());
    let mut wrong = response.clone();
    wrong["restart_from"]["attempt_id"] = json!("attempt-002");
    assert!(submissions::response(&plan, wrong).is_err());
    let mut wrong = response;
    wrong["resume_from"] = json!({"run_id":"train","attempt_id":"attempt-001","checkpoint_id":format!("checkpoint.{}","d".repeat(64))});
    assert!(submissions::response(&plan, wrong).is_err());
}
fn health() -> Value {
    json!({"capabilities":["native-submissions.v1"],"scheduler_mutations":true})
}
fn response() -> Value {
    json!({"submission_id":ID,"project":"demo","run_id":"train","attempt_id":"attempt-001","operation":"SUBMIT_RUN","status":"PREPARED","confirmation":format!("EXECUTE {ID}"),"execution":{"status":"PREPARED","revision":0}})
}
#[test]
fn cpu_checkpoint_continuation_accepts_zero_gpu_reservation_and_still_checks_authority() {
    let request = ml_exp_core::first_submission::native::retry::Request {
        confirmation: format!("RETRY {ID}"),
        resume_from: Some(ml_exp_core::checkpoints::Reference {
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            checkpoint_id: format!("checkpoint.{}", "a".repeat(64)),
        }),
        restart_from: None,
        max_gpu_hours: 1.,
        reason: "CPU-only checkpoint restore".into(),
    };
    let plan = submissions::plan(Command::Retry {
        submission: ID,
        request: &request,
    })
    .unwrap();
    let value = json!({"parent_submission_id":ID,"project":"demo","run_id":"train",
        "attempt_id":"attempt-002","request_sha256":request.identity(ID).unwrap(),
        "resume_from":request.resume_from,"max_gpu_hours":1.,"retry_state":"CREATED",
        "scheduler_mutation_performed":false,"next_action":"PREPARE_NEW_ACTION","reused":true,
        "reserved_gpu_seconds":0,"run_sha256":format!("sha256:{}","b".repeat(64)),
        "attempt_sha256":format!("sha256:{}","c".repeat(64))});
    assert!(submissions::response(&plan, value.clone()).is_ok());
    for (field, bad) in [
        ("reserved_gpu_seconds", json!(-1)),
        ("reserved_gpu_seconds", Value::Null),
        ("attempt_id", json!("attempt-003")),
        (
            "request_sha256",
            json!(format!("sha256:{}", "f".repeat(64))),
        ),
        ("scheduler_mutation_performed", json!(true)),
    ] {
        let mut changed = value.clone();
        changed[field] = bad;
        assert!(submissions::response(&plan, changed).is_err(), "{field}");
    }
}
#[test]
fn cpu_input_preparation_is_scoped_progress_and_cannot_impersonate_a_training_action() {
    let plan = submissions::plan(Command::Prepare {
        project: "demo",
        run: "train",
        max_gpu_hours: 1.,
        reason: "test",
    })
    .unwrap();
    let progress = json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","operation":"PREPARE_INPUT",
        "phase":"DATA_PREPARATION","status":"PREPARING","scheduler_submitted":false,"training_authorized":false});
    for status in ["PREPARED", "PREPARING", "FAILED", "RECONCILE_REQUIRED"] {
        let mut value = progress.clone();
        value["status"] = json!(status);
        assert!(submissions::response(&plan, value).is_ok());
    }
    for (field, invalid) in [
        ("project", json!("other")),
        ("run_id", json!("other")),
        ("attempt_id", json!("attempt-002")),
        ("status", json!("READY")),
        ("scheduler_submitted", json!(true)),
        ("training_authorized", json!(true)),
        ("submission_id", json!(ID)),
    ] {
        let mut value = progress.clone();
        value[field] = invalid;
        assert!(submissions::response(&plan, value).is_err(), "{field}");
    }
    for command in [
        Command::Existing {
            project: "demo",
            run: "train",
        },
        Command::Execute {
            submission: ID,
            confirmation: "EXECUTE action-0123456789abcdef",
            reason: "test",
        },
    ] {
        let plan = submissions::plan(command).unwrap();
        assert!(submissions::response(&plan, progress.clone()).is_err());
    }
}
#[test]
fn plans_reject_invalid_identity_budget_reason_and_confirmation_without_io() {
    assert!(
        submissions::plan(Command::Prepare {
            project: "demo",
            run: "train",
            max_gpu_hours: 0.,
            reason: ""
        })
        .is_ok()
    );
    for cap in [f64::NAN, f64::INFINITY] {
        assert!(
            submissions::plan(Command::Prepare {
                project: "demo",
                run: "train",
                max_gpu_hours: cap,
                reason: ""
            })
            .is_err()
        );
    }
    assert!(
        submissions::plan(Command::Prepare {
            project: "../foreign",
            run: "train",
            max_gpu_hours: 1.,
            reason: ""
        })
        .is_err()
    );
    assert!(
        submissions::plan(Command::Execute {
            submission: ID,
            confirmation: "EXECUTE action-0123456789abcdef",
            reason: "bad\nreason"
        })
        .is_err()
    );
    assert!(
        submissions::plan(Command::Execute {
            submission: ID,
            confirmation: "EXECUTE action-0123456789abcdef",
            reason: &"r".repeat(4001)
        })
        .is_err()
    );
    assert!(
        submissions::plan(Command::Execute {
            submission: ID,
            confirmation: "wrong",
            reason: ""
        })
        .is_err()
    );
    assert!(
        submissions::plan(Command::Show {
            submission: "action-foreign"
        })
        .is_err()
    );
    let plan = submissions::plan(Command::Existing {
        project: "demo",
        run: "train",
    })
    .unwrap();
    assert!(!plan.is_mutation());
    assert!(submissions::response(&plan, response()).is_ok());
    for field in [
        "project",
        "run_id",
        "attempt_id",
        "submission_id",
        "operation",
        "confirmation",
        "status",
    ] {
        let mut bad = response();
        bad[field] = json!("foreign");
        assert!(submissions::response(&plan, bad).is_err(), "{field}");
    }
    let plan = submissions::plan(Command::Show { submission: ID }).unwrap();
    let mut bad = response();
    bad["submission_id"] = json!("action-1111111111111111");
    bad["confirmation"] = json!("EXECUTE action-1111111111111111");
    assert!(submissions::response(&plan, bad).is_err());
}

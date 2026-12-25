//! A host without a queue, when its devices are taken.
use super::*;

const NOW: &str = "2026-12-02T08:02:00Z";
const EXPIRES: &str = "2026-12-02T09:00:00Z";

/// Create and prepare a Run that needs two devices. Returns its Submission.
pub(super) fn prepare_pair(service: &Service, runtime_id: &str, code_source_id: &str) -> String {
    let request: creation::Request = serde_json::from_value(json!({
        "run_id": "ascend-pair",
        "runtime_id": runtime_id,
        "executor": "ascend-950dt",
        "command": ["python3", "train.py"],
        "resources": {"gpus": 2, "cpus": 8, "memory_gb": 32},
        "walltime_seconds": 600,
        "seed": 42,
        "code_source_id": code_source_id
    }))
    .unwrap();
    service.create_run("demo", request, NOW).unwrap();
    let prepared = service
        .prepare(
            "demo",
            "ascend-pair",
            Approval {
                max_gpu_hours: 1.0,
                reason: String::new(),
            },
            Context {
                now: NOW,
                expires: EXPIRES,
                transition_id: "00000000000000000000000000000003",
            },
        )
        .unwrap();
    prepared["submission_id"].as_str().unwrap().to_owned()
}

pub(super) fn send(service: &Service, id: &str, transition_id: &str) -> Result<Value, Error> {
    service.execute(
        id,
        &format!("EXECUTE {id}"),
        "",
        Context {
            now: NOW,
            expires: EXPIRES,
            transition_id,
        },
        &AtomicBool::new(false),
    )
}

pub(super) fn assert_refused(service: &Service, id: &str) {
    assert!(matches!(
        send(service, id, "00000000000000000000000000000004"),
        Err(Error::CapacityFull)
    ));
    assert_eq!(service.get(id, NOW).unwrap()["status"], "PREPARED");
}

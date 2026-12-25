use super::*;

#[test]
fn model_completion_decisions() {
    use ml_exp_core::managed::evidence::{self, ProcessEvidence};
    for case in crate::model::graph("Completion") {
        let succeeded = case.state["schedulerOK"].as_bool().unwrap();
        let scheduler = if succeeded { "SUCCEEDED" } else { "RUNNING" };
        let misses = serde_json::from_value(case.state["misses"].clone()).unwrap();
        let exhausted = background::model_receipt_exhausted(misses);
        let worker = case.state["worker"].as_str().unwrap();
        if worker == "Missing" {
            assert_eq!(case.allows("WorkerMiss"), !exhausted, "{case:?}");
        }
        let mut receipt = Receipt {
            contract: evidence::CONTRACT.into(),
            identity: ml_exp_core::launch::Identity {
                project: "demo".into(),
                run_id: "train".into(),
                attempt_id: "attempt-001".into(),
            },
            manifest_sha256: "a".repeat(64),
            process: ProcessEvidence {
                exit_code: Some(0),
                termination_signal: None,
                timed_out: false,
                cancelled: false,
                error: None,
                stdout_sha256: Some("b".repeat(64)),
                stderr_sha256: Some("c".repeat(64)),
                stdout_dropped_bytes: 0,
                stderr_dropped_bytes: 0,
            },
            training: Training::Completed,
            download_available: false,
            runtime_environment_sha256: None,
        };
        match worker {
            "Missing" | "Clean" => (),
            "Failed" => receipt.process.exit_code = Some(7),
            "TimedOut" => receipt.process.timed_out = true,
            "Cancelled" => receipt.process.cancelled = true,
            "Invalid" => receipt.process.stdout_sha256 = None,
            _ => panic!("unknown worker evidence {worker}"),
        }
        receipt.training = evidence::training(&receipt.process);
        let check = |r: Option<&Receipt>| {
            let actual = listed_state(Some(scheduler), || {
                Ok(receipt_completion(r.is_some(), r, exhausted))
            });
            assert_eq!(actual, case.state["display"].as_str(), "{case:?}");
        };
        check((worker != "Missing").then_some(&receipt));
        if worker == "Invalid" {
            // A nominally completed receipt with both logs still needs exit 0.
            receipt.process.stdout_sha256 = Some("b".repeat(64));
            receipt.process.exit_code = Some(7);
            check(Some(&receipt));
        }
    }
}

#[test]
fn terminal_scheduler_failure_is_public_even_without_worker_receipt() {
    use ml_exp_core::state::RunState;
    assert_eq!(scheduler_terminal_state(RunState::Failed), Some("FAILED"));
    assert_eq!(
        scheduler_terminal_state(RunState::Preempted),
        Some("PREEMPTED")
    );
    assert_eq!(
        scheduler_terminal_state(RunState::Cancelled),
        Some("CANCELLED")
    );
    assert_eq!(scheduler_terminal_state(RunState::Running), None);
}

#[test]
fn scheduler_success_requires_verified_training_and_preserves_failures() {
    assert_eq!(completion(false, None, false, false), "FINALIZING");
    assert_eq!(completion(false, None, false, true), "UNVERIFIED");
    assert_eq!(completion(true, None, false, false), "UNVERIFIED");
    assert_eq!(
        completion(true, Some(Training::Completed), false, false),
        "UNVERIFIED"
    );
    assert_eq!(
        completion(true, Some(Training::Failed), false, false),
        "FAILED"
    );
    assert_eq!(
        completion(true, Some(Training::TimedOut), false, false),
        "TIMEOUT"
    );
    assert_eq!(
        completion(true, Some(Training::Cancelled), false, false),
        "CANCELLED"
    );
    assert_eq!(
        completion(true, Some(Training::Completed), true, true),
        "SUCCEEDED"
    );
}

#[test]
fn slurm_elapsed_excludes_observer_lag() {
    assert_eq!(elapsed_seconds("00:00:54"), Some(54));
    assert_eq!(elapsed_seconds("00:00:47"), Some(47));
    assert_eq!(elapsed_seconds("0:47"), Some(47));
    assert_eq!(elapsed_seconds("00:00"), Some(0));
    assert_eq!(elapsed_seconds("14:13"), Some(853));
    assert_eq!(elapsed_seconds("00:60"), None);
    assert_eq!(elapsed_seconds("0:7"), None);
    assert_eq!(elapsed_seconds("1-01:02:03"), Some(90123));
    assert_eq!(elapsed_seconds("00:00:00"), Some(0));
    assert_eq!(elapsed_seconds("Unknown"), None);
}

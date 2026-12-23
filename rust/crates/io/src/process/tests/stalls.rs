//! The stall watchdog.
use super::*;

#[test]
fn stall_watchdog_terminates_hung_process_with_stalled_diagnostic() {
    let root = tempfile::tempdir().unwrap();
    let started = Instant::now();
    let result = execute_with_hooks(
        Request {
            argv: &shell("sleep 30"),
            cwd: root.path(),
            environment: Environment::Inherit(&BTreeMap::new()),
            stdin: Input::Null,
            stdout: Capture::Memory { limit: 1024 },
            stderr: Capture::Memory { limit: 1024 },
            deadline: Instant::now() + Duration::from_secs(10),
            termination_grace: Duration::from_millis(200),
            drain_grace: Duration::from_millis(100),
            cancelled: &AtomicBool::new(false),
        },
        ExecutionHooks {
            stall_timeout: Some(Duration::from_millis(200)),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(started.elapsed() < Duration::from_secs(4));
    assert_eq!(
        result.failure,
        Some(Failure {
            stage: "WATCHDOG",
            code: "STALLED",
        })
    );
}

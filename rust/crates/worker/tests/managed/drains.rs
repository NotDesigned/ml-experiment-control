//! When the drain signal reaches the program.
use super::*;
use ml_exp_worker::managed::Supervision;
use std::{
    sync::{Arc, atomic::Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

/// Exits 99 on SIGUSR1, and with an ordinary failure if that does not come.
fn drained(limit: u64) -> Fixture {
    let mut f = Fixture::new("success");
    f.document["argv"] = json!([
        "/bin/sh",
        "-c",
        "trap 'exit 99' USR1; echo ready > \"$OUTPUT_DIR/ready\"; i=0; \
         while [ $i -lt 1000 ]; do sleep 0.02; i=$((i+1)); done; exit 1"
    ]);
    f.document["timeout_seconds"] = json!(limit);
    f.config.maximum_timeout_seconds = limit;
    f
}

#[test]
fn a_drain_asked_of_the_worker_reaches_the_program() {
    let mut f = drained(60);
    f.seal();
    f.initialize();
    let drain = Arc::new(AtomicBool::new(false));
    let supervision = Supervision {
        drain: Some(Arc::clone(&drain)),
        job_started: None,
    };
    let ready = f.config.output_path().join("ready");
    let finished = thread::scope(|scope| {
        scope.spawn(|| {
            let until = Instant::now() + Duration::from_secs(20);
            while !ready.exists() && Instant::now() < until {
                thread::sleep(Duration::from_millis(2));
            }
            drain.store(true, Ordering::Relaxed);
        });
        managed::run_supervised(&f.config, &AtomicBool::new(false), &supervision).unwrap()
    });
    let process = finished.receipt.unwrap().process;
    assert_eq!(process.exit_code, Some(99));
    assert!(!process.cancelled && !process.timed_out);
}

/// Slurm would stop this job a few seconds after its program starts. The worker's own
/// limit, counted from the program, is almost an hour later.
#[test]
fn a_slow_start_does_not_use_up_the_drain_grace() {
    let mut f = drained(3600);
    f.document["environment"]["ML_EXP_DRAIN_GRACE_SECONDS"] = json!("60");
    f.seal();
    let started = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        - 3590;
    let result = Command::new(env!("CARGO_BIN_EXE_ml-exp-worker-rs"))
        .env_clear()
        .env("SLURM_JOB_START_TIME", started.to_string())
        .args(["managed-launch", "--config"])
        .arg(&f.config_file)
        .arg("--initialize-and-run")
        .output()
        .unwrap();
    let observation: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(
        observation["receipt"]["process"]["exit_code"],
        99,
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

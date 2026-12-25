use crate::{Execution, managed::Supervision};
use ml_exp_io::{directory::Directory, process};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File, Metadata, OpenOptions},
    io::{self, Read, Seek, SeekFrom},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::{Duration, Instant, SystemTime},
};

struct Log {
    path: PathBuf,
    file: File,
}

impl Log {
    fn create(path: PathBuf) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?;
        Ok(Self { path, file })
    }

    fn verify_path(&self, expected: &Metadata) -> io::Result<()> {
        // lstat never opens a substituted FIFO or follows a substituted symlink.
        let current = fs::symlink_metadata(&self.path)?;
        // Not the device: a shared filesystem's client need not report a stable one.
        if !current.is_file() || current.ino() != expected.ino() {
            return Err(io::Error::other(
                "log path no longer names its original file",
            ));
        }
        Ok(())
    }

    fn hash(&mut self, captured_bytes: u64, captured_sha256: &str) -> io::Result<String> {
        // Settle what a shared filesystem may still report late, then read the size.
        self.file.sync_all()?;
        let expected = self.file.metadata()?;
        self.verify_path(&expected)?;
        // User code can open this path independently of the stdout/stderr pipe.
        // Its filesystem writes are not a process-capture quota. Fail closed if
        // the log no longer has the exact bounded size recorded by our pump.
        if captured_bytes > LOG_LIMIT as u64 || expected.len() != captured_bytes {
            return Err(io::Error::other("log differs from bounded capture length"));
        }
        self.file.seek(SeekFrom::Start(0))?;
        let mut remaining = captured_bytes;
        let mut digest = Sha256::new();
        let mut buffer = [0; 64 * 1024];
        // Bound the read to the supervisor's capture count, never a length that
        // user code supplied by changing the file. Later changes are also failed.
        while remaining > 0 {
            let count = remaining.min(buffer.len() as u64) as usize;
            let n = self.file.read(&mut buffer[..count])?;
            if n == 0 {
                return Err(io::Error::other("log changed while being hashed"));
            }
            digest.update(&buffer[..n]);
            remaining -= n as u64;
        }
        let current = self.file.metadata()?;
        self.verify_path(&expected)?;
        // The digest below compares content with the pipe's bytes. Times add nothing to
        // that, and CPFS moved them on an unchanged file, failing a successful 8-GPU job.
        if current.len() != expected.len() {
            return Err(io::Error::other("log changed while being hashed"));
        }
        let actual = format!("{:x}", digest.finalize());
        if actual != captured_sha256 {
            return Err(io::Error::other("log differs from captured pipe bytes"));
        }
        Ok(actual)
    }
}

// This bounds pipe capture and hashing, not user code's filesystem allocation.
// Past the limit a log keeps its start and its end, and the receipt counts what
// went between them. That is a marker, not a failure: killed work needs the end
// of its log, and finished work should not fail for being talkative. A log that
// changed independently of the pipe still cannot be a complete success.
const LOG_LIMIT: usize = 8 * 1024 * 1024;

/// The receipt records these logs' hashes, so what it describes must reach
/// storage first: the logs, their new directory and that directory's name.
fn sync_logs(stdout: &Log, stderr: &Log, output: &Path) -> io::Result<()> {
    stdout.file.sync_all()?;
    stderr.file.sync_all()?;
    Directory::open(output, false)?.sync()?;
    let parent = output
        .parent()
        .ok_or_else(|| io::Error::other("output directory has no parent"))?;
    Directory::open(parent, false)?.sync()
}

pub(super) fn execute(
    workdir: &Path,
    output: &Path,
    argv: &[String],
    timeout: Duration,
    cancelled: &AtomicBool,
) -> io::Result<Execution> {
    let supervision = Supervision::default();
    execute_environment(
        workdir,
        output,
        argv,
        timeout,
        cancelled,
        &supervision,
        None,
    )
}

/// Managed launches supply the complete environment explicitly. The local CLI
/// keeps its established inherited-environment behavior through `execute`.
pub(crate) fn execute_explicit(
    workdir: &Path,
    output: &Path,
    argv: &[String],
    timeout: Duration,
    cancelled: &AtomicBool,
    supervision: &Supervision,
    environment: &BTreeMap<String, String>,
) -> io::Result<Execution> {
    execute_environment(
        workdir,
        output,
        argv,
        timeout,
        cancelled,
        supervision,
        Some(environment),
    )
}

/// How long before this worker's own deadline the drain signal goes out. The scheduler
/// stops the job at its own limit, which comes earlier by `elapsed`, the time the start
/// took. If the grace would then cover most of what is left, training keeps half of it.
fn drain_lead(limit: Duration, grace: Duration, elapsed: Duration) -> Duration {
    let left = limit.saturating_sub(elapsed);
    let kept = grace.min(left / 2).max(grace.saturating_sub(elapsed));
    if kept + Duration::from_secs(5) < grace {
        eprintln!(
            "[ml-expd] the start took {}s of the time limit, so SIGUSR1 comes {}s before the limit instead of {}s",
            elapsed.as_secs(),
            kept.as_secs(),
            grace.as_secs()
        );
    }
    elapsed + kept
}

fn execute_environment(
    workdir: &Path,
    output: &Path,
    argv: &[String],
    timeout: Duration,
    cancelled: &AtomicBool,
    supervision: &Supervision,
    explicit: Option<&BTreeMap<String, String>>,
) -> io::Result<Execution> {
    fs::DirBuilder::new().mode(0o700).create(output)?;
    let mut stdout = Log::create(output.join("stdout.log"))?;
    let mut stderr = Log::create(output.join("stderr.log"))?;
    let canonical = output.canonicalize()?;
    let canonical_output = canonical.display().to_string();
    let mut environment = explicit.cloned().unwrap_or_default();
    if explicit.is_some() && environment.get("OUTPUT_DIR") != Some(&canonical_output) {
        return Err(io::Error::other(
            "managed output directory identity differs",
        ));
    }
    environment.insert("OUTPUT_DIR".into(), canonical_output);
    let mut hooks = process::ExecutionHooks {
        drain_requested: supervision.drain.clone(),
        ..Default::default()
    };
    if let Some(lead) = environment
        .get("ML_EXP_DRAIN_GRACE_SECONDS")
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
    {
        let elapsed = supervision
            .job_started
            .and_then(|started| SystemTime::now().duration_since(started).ok())
            .filter(|elapsed| *elapsed < timeout)
            .unwrap_or_default();
        hooks.pre_expiry_signal_lead =
            Some(drain_lead(timeout, Duration::from_secs(lead), elapsed));
    }
    if let Some(stall) = environment
        .get("ML_EXP_STALL_TIMEOUT_SECONDS")
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
    {
        hooks.stall_timeout = Some(Duration::from_secs(stall));
        for key in ["ML_EXP_METRICS_FILE", "ML_EXP_HEARTBEAT_PATH"] {
            if let Some(p) = environment.get(key).filter(|s| !s.is_empty()) {
                hooks.stall_watch_paths.push(PathBuf::from(p));
            }
        }
    }
    let outcome = process::execute_with_hooks(
        process::Request {
            argv,
            cwd: workdir,
            environment: if explicit.is_some() {
                process::Environment::Replace(&environment)
            } else {
                process::Environment::Inherit(&environment)
            },
            stdin: process::Input::Null,
            stdout: process::Capture::File {
                file: &mut stdout.file,
                limit: LOG_LIMIT,
            },
            stderr: process::Capture::File {
                file: &mut stderr.file,
                limit: LOG_LIMIT,
            },
            deadline: Instant::now()
                .checked_add(timeout)
                .ok_or_else(|| io::Error::other("invalid native execution deadline"))?,
            termination_grace: Duration::from_secs(2),
            drain_grace: Duration::from_millis(250),
            cancelled,
        },
        hooks,
    )?;
    let mut result = Execution {
        contract: "native-local-execution.v1",
        exit_code: outcome.exit_code,
        termination_signal: outcome.termination_signal,
        timed_out: outcome.timed_out,
        cancelled: outcome.cancelled,
        error: outcome.failure.map(|failure| crate::Failure {
            stage: failure.stage,
            code: failure.code,
        }),
        stdout_sha256: None,
        stderr_sha256: None,
        stdout_dropped_bytes: outcome.stdout.dropped_bytes,
        stderr_dropped_bytes: outcome.stderr.dropped_bytes,
    };
    for (log, field, captured_bytes, captured_sha256) in [
        (
            &mut stdout,
            &mut result.stdout_sha256,
            outcome.stdout.retained_bytes,
            outcome.stdout.retained_sha256.as_str(),
        ),
        (
            &mut stderr,
            &mut result.stderr_sha256,
            outcome.stderr.retained_bytes,
            outcome.stderr.retained_sha256.as_str(),
        ),
    ] {
        match log.hash(captured_bytes, captured_sha256) {
            Ok(hash) => *field = Some(hash),
            Err(error) => {
                eprintln!("ML_EXPD_LOG_CAPTURE {}: {error}", log.path.display());
                if result.error.is_none() {
                    result.error = Some(crate::Failure {
                        stage: "LOG_CAPTURE",
                        code: "LOG_IDENTITY_OR_CONTENT_CHANGED",
                    });
                }
            }
        }
    }
    if sync_logs(&stdout, &stderr, &canonical).is_err() {
        result.fail("LOG_CAPTURE", "LOG_SYNC_FAILED");
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_drain_signal_counts_from_the_start_of_the_job_and_leaves_time_to_train() {
        let hour = 3600;
        for (limit, grace, elapsed, lead) in [
            (hour, 240, 0, 240),
            // Half of a limit is not kept for training when the start took nothing.
            (600, 480, 0, 480),
            (hour, 240, 180, 420),
            // 200 s are left: the grace of 240 s becomes 100 s.
            (600, 240, 400, 500),
        ] {
            let seconds = Duration::from_secs;
            assert_eq!(
                drain_lead(seconds(limit), seconds(grace), seconds(elapsed)),
                seconds(lead)
            );
        }
    }
}

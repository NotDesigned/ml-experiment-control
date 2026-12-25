//! Bounded, execute-once Unix child I/O. No shell, retry, signal handler or
//! environment policy is chosen implicitly. Killing this local process group
//! does not prove that a remote command has stopped or never started.
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        unix::{
            fs::FileExt,
            process::{CommandExt, ExitStatusExt},
        },
    },
    path::Path,
    process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

mod pipes;
mod supervise;
mod tree;
pub use pipes::execute;
use pipes::{InputState, drain_outputs};
pub use supervise::execute_with_hooks;
pub use tree::age;

/// A caller must explicitly preserve or replace the inherited environment.
pub enum Environment<'a> {
    Inherit(&'a BTreeMap<String, String>),
    Replace(&'a BTreeMap<String, String>),
}

/// Files are read from offset zero without changing the caller's file offset.
/// A regular, fixed-size file is required; arbitrary blocking readers are not
/// accepted because their read operation cannot be bounded by this deadline.
pub enum Input<'a> {
    Null,
    Bytes(&'a [u8]),
    File { file: &'a File, length: u64 },
}

/// Memory capture keeps a prefix. File capture writes to an already-open empty
/// regular file from offset zero, without changing its caller's cursor, and keeps
/// both ends: the first half of the limit, then `SEAM`, then between a quarter and
/// a half of the limit from the end, less the seam. The end is written as it
/// arrives, so it is there if this process is killed. Excess bytes are counted and
/// drained, never used to grow memory or the capture file past its limit.
pub enum Capture<'a> {
    Memory { limit: usize },
    File { file: &'a mut File, limit: usize },
}

/// Marks the gap in a log, for a reader who has only the file: a killed worker
/// leaves no receipt to count the dropped bytes.
pub const SEAM: &[u8] = b"\n[ml-expd: output dropped here; this log keeps its start and its end]\n";
/// A flood or a node loss should not take the end of the log with it. This bounds
/// how long retained output waits in the page cache; a caller who publishes the
/// log's hash still syncs it afterwards.
const SYNC_INTERVAL: Duration = Duration::from_secs(5);

pub struct Request<'a> {
    pub argv: &'a [String],
    pub cwd: &'a Path,
    pub environment: Environment<'a>,
    pub stdin: Input<'a>,
    pub stdout: Capture<'a>,
    pub stderr: Capture<'a>,
    /// Absolute execution deadline, including stdin pipe writes and output
    /// draining. Cleanup may use the two separately declared finite budgets.
    pub deadline: Instant,
    /// Separate, finite budgets for termination and final pipe draining.
    pub termination_grace: Duration,
    pub drain_grace: Duration,
    pub cancelled: &'a AtomicBool,
}

/// Optional cooperative training-lifecycle hooks for managed workers (kept separate
/// from `Request` so every existing bounded-command caller stays untouched).
#[derive(Clone, Debug, Default)]
pub struct ExecutionHooks {
    /// Drain the child this long before `deadline`: `SIGUSR1` lets training code flush an
    /// atomic checkpoint and exit cleanly (e.g. exit 99). A command that does not catch the
    /// signal dies of it.
    pub pre_expiry_signal_lead: Option<Duration>,
    /// Drain the child when this becomes true. Without a `pre_expiry_signal_lead` nobody
    /// said that the command knows the signal, so it is sent only if something catches it.
    pub drain_requested: Option<Arc<AtomicBool>>,
    /// Terminate the child process group with `WATCHDOG:STALLED` if neither
    /// stdout/stderr nor any watched file shows activity for this duration.
    pub stall_timeout: Option<Duration>,
    /// Files whose `(len, modified)` changes count as liveness for `stall_timeout`.
    pub stall_watch_paths: Vec<std::path::PathBuf>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Captured {
    /// Empty for file captures, whose caller retains the file descriptor.
    pub bytes: Vec<u8>,
    pub received_bytes: u64,
    pub retained_bytes: u64,
    /// Received output that is no longer retained. `SEAM` is not output, so it is
    /// not counted here, though it is part of `retained_bytes`.
    pub dropped_bytes: u64,
    /// SHA256 of the exact retained bytes, including file short writes and `SEAM`.
    /// This remains the empty SHA256 when no child was spawned or no bytes
    /// were retained; it never describes an independently modified log file.
    pub retained_sha256: String,
    pub truncated: bool,
    /// False when EOF could not be observed within the final drain budget.
    pub complete: bool,
}
impl Default for Captured {
    fn default() -> Self {
        Self {
            bytes: Vec::new(),
            received_bytes: 0,
            retained_bytes: 0,
            dropped_bytes: 0,
            retained_sha256: format!("{:x}", Sha256::digest([])),
            truncated: false,
            complete: false,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Failure {
    pub stage: &'static str,
    pub code: &'static str,
}

#[derive(Debug, Default)]
pub struct Outcome {
    pub spawned: bool,
    pub exit_code: Option<i32>,
    pub termination_signal: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub stdin_bytes_sent: u64,
    pub stdin_complete: bool,
    pub stdout: Captured,
    pub stderr: Captured,
    pub failure: Option<Failure>,
}
impl Outcome {
    /// Bounded, sanitized evidence only; it does not establish a remote outcome
    /// or authorize a retry. The original exit and capture flags stay separate.
    pub fn diagnostic(&self) -> serde_json::Value {
        let captured = |value: &Captured| {
            serde_json::json!({
                "text": ml_exp_core::diagnostic::text(&String::from_utf8_lossy(&value.bytes), ""),
                "received_bytes": value.received_bytes,
                "retained_bytes": value.retained_bytes,
                "truncated": value.truncated,
                "complete": value.complete,
            })
        };
        serde_json::json!({
            "spawned": self.spawned,
            "exit_code": self.exit_code,
            "termination_signal": self.termination_signal,
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
            "stdin_complete": self.stdin_complete,
            "failure": self.failure.as_ref().map(|f| serde_json::json!({"stage": f.stage, "code": f.code})),
            "stdout": captured(&self.stdout),
            "stderr": captured(&self.stderr),
        })
    }

    fn fail(&mut self, stage: &'static str, error: &io::Error) {
        if self.failure.is_none() {
            self.failure = Some(Failure {
                stage,
                code: error_code(error),
            });
        }
    }
}

pub fn error_code(error: &io::Error) -> &'static str {
    if error.raw_os_error() == Some(libc::ECHILD) {
        return "CHILD_OWNERSHIP_LOST";
    }
    match error.kind() {
        io::ErrorKind::NotFound => "NOT_FOUND",
        io::ErrorKind::PermissionDenied => "PERMISSION_DENIED",
        io::ErrorKind::InvalidInput => "INVALID_INPUT",
        io::ErrorKind::BrokenPipe => "BROKEN_PIPE",
        io::ErrorKind::UnexpectedEof => "UNEXPECTED_EOF",
        _ => "IO_ERROR",
    }
}

/// Retain the unreaped leader until every group signal is finished. Reaping it
/// with try_wait before cleanup would permit PID/PGID reuse by an unrelated job.
/// Embedders must not reap children owned here from another thread or handler.
struct Group {
    child: Child,
    reaped: bool,
}
impl Group {
    fn leader(&self) -> i32 {
        self.child.id() as i32
    }
    fn signal(&self, signal: i32) -> io::Result<()> {
        if self.reaped {
            return Err(io::Error::from_raw_os_error(libc::ECHILD));
        }
        let pid = i32::try_from(self.child.id())
            .map_err(|_| io::Error::other("child PID exceeds native range"))?;
        // SAFETY: process_group(0) makes this unreaped child's PID its group ID.
        // No wait/reap occurs until the final group signal has been sent.
        if unsafe { libc::kill(-pid, signal) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() == Some(libc::ESRCH) {
            Ok(())
        } else {
            Err(error)
        }
    }
    fn exited(&mut self) -> io::Result<bool> {
        // SAFETY: zeroed siginfo_t is valid writable C storage. waitid writes the
        // exact child's status; WNOWAIT intentionally leaves its identity owned.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        let result = unsafe {
            libc::waitid(
                libc::P_PID,
                self.child.id() as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if result == -1 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::ECHILD) {
                self.reaped = true;
            }
            if error.kind() == io::ErrorKind::Interrupted {
                return Ok(false);
            }
            return Err(error);
        }
        // SAFETY: successful waitid defines si_pid, including zero for no exit.
        Ok(unsafe { info.si_pid() } != 0)
    }
    fn reap(&mut self) -> io::Result<ExitStatus> {
        let result = self.child.wait();
        if result.is_ok()
            || result.as_ref().err().and_then(io::Error::raw_os_error) == Some(libc::ECHILD)
        {
            self.reaped = true;
        }
        result
    }
}
impl Drop for Group {
    fn drop(&mut self) {
        if !self.reaped {
            let _ = self.signal(libc::SIGKILL);
            let _ = self.child.wait();
        }
    }
}

fn nonblocking(fd: &impl AsRawFd) -> io::Result<()> {
    // SAFETY: this borrowed descriptor remains owned by its pipe object. These
    // fcntl operations change only that pipe's file status flags.
    let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) };
    if flags == -1
        || unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) } == -1
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

// A pipe write may generate SIGPIPE. Block it only in this calling thread,
// preserving the previous mask/pending state, rather than installing a global
// handler. The child is spawned before this guard, so it inherits no new mask.
pub(crate) struct PipeSignals {
    previous: libc::sigset_t,
    set: libc::sigset_t,
    pending_before: bool,
    broken_pipe: bool,
}
impl PipeSignals {
    pub(crate) fn block() -> io::Result<Self> {
        // SAFETY: these are valid writable C signal sets, initialized before use.
        let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
        let mut previous: libc::sigset_t = unsafe { std::mem::zeroed() };
        let mut pending: libc::sigset_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGPIPE);
        }
        let code = unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut previous) };
        if code != 0 {
            return Err(io::Error::from_raw_os_error(code));
        }
        if unsafe { libc::sigpending(&mut pending) } == -1 {
            let error = io::Error::last_os_error();
            unsafe {
                libc::pthread_sigmask(libc::SIG_SETMASK, &previous, std::ptr::null_mut());
            }
            return Err(error);
        }
        Ok(Self {
            previous,
            set,
            pending_before: unsafe { libc::sigismember(&pending, libc::SIGPIPE) } == 1,
            broken_pipe: false,
        })
    }
    pub(crate) fn mark_broken_pipe(&mut self) {
        self.broken_pipe = true;
    }
}
impl Drop for PipeSignals {
    fn drop(&mut self) {
        if self.broken_pipe && !self.pending_before {
            // SAFETY: initialized writable signal set. EPIPE from this thread's
            // pipe write generated a thread-directed SIGPIPE unless ignored.
            // If it is pending, no other thread can consume it. sigwait is then
            // immediately ready; unlike sigtimedwait it is also available on
            // Darwin. A preexisting pending SIGPIPE is deliberately preserved.
            let mut pending: libc::sigset_t = unsafe { std::mem::zeroed() };
            if unsafe { libc::sigpending(&mut pending) } == 0
                && unsafe { libc::sigismember(&pending, libc::SIGPIPE) } == 1
            {
                let mut signal = 0;
                while unsafe { libc::sigwait(&self.set, &mut signal) } == libc::EINTR {}
            }
        }
        unsafe {
            libc::pthread_sigmask(libc::SIG_SETMASK, &self.previous, std::ptr::null_mut());
        }
    }
}

struct CaptureState<'a> {
    target: Capture<'a>,
    value: Captured,
    digest: Sha256,
    failed: bool,
    /// File capture: digest of the first half and `SEAM`, where each drop restarts.
    head_digest: Sha256,
    /// File capture: the newest bytes, which each drop moves back. They are also on
    /// disk; this copy keeps a change made to the file out of the digest.
    newest: Vec<u8>,
    dropped: bool,
    unsynced: bool,
    synced: Instant,
}

#[cfg(test)]
mod tests;

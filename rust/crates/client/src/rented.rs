//! What every rented machine needs, whoever rents it out: it is given back although the
//! command is interrupted, and one rule decides when another one is rented.
use serde_json::Value;
use std::{
    fmt::Display,
    io::{self, Write},
    process::{Child, Command, ExitStatus},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

mod contact;
mod fleet;
pub(crate) use contact::Contact;
pub(crate) use fleet::Fleet;

/// How long the command of a provider may take to end by itself after an interrupt.
const GRACE: Duration = Duration::from_secs(5);
const RELEASE_PAUSE: Duration = Duration::from_secs(2);

static STOP: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// Whether a signal ended a command that rents machines.
pub fn interrupted() -> bool {
    STOP.get().is_some_and(|stop| stop.load(Ordering::Relaxed))
}

#[cfg(unix)]
fn signals() -> Vec<i32> {
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
    // `nohup` and the background jobs of a script ignore a signal on purpose.
    let ignored = |signal: &i32| {
        // SAFETY: without a new action the call only writes the current one to `current`.
        unsafe {
            let mut current: libc::sigaction = std::mem::zeroed();
            libc::sigaction(*signal, std::ptr::null(), &mut current) == 0
                && current.sa_sigaction == libc::SIG_IGN
        }
    };
    let mut signals = vec![SIGINT, SIGTERM, SIGHUP];
    signals.retain(|signal| !ignored(signal));
    signals
}

#[cfg(not(unix))]
fn signals() -> Vec<i32> {
    vec![signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM]
}

/// From here on an interrupt only sets the returned flag, so that the command can give back
/// what it rented. Another interrupt ends it at once. `provider` is the `ml-exp agent` command.
pub(crate) fn stop_on_signals(provider: &'static str) -> Result<Arc<AtomicBool>, String> {
    let stop = Arc::clone(STOP.get_or_init(Arc::default));
    let leave = Arc::new(AtomicBool::new(false));
    for signal in signals() {
        signal_hook::flag::register_conditional_shutdown(signal, 130, Arc::clone(&leave))
            .and_then(|_| signal_hook::flag::register(signal, Arc::clone(&stop)))
            .map_err(|e| format!("cannot handle interrupts: {e}"))?;
    }
    let seen = Arc::clone(&stop);
    thread::spawn(move || {
        while pause(&seen, Duration::from_secs(60)) {}
        note(format_args!(
            "[ml-exp {provider}] stopping, and giving back what was rented. Interrupt again to leave at once, then look at `ml-exp agent {provider} ls`."
        ));
        // One Ctrl-C or one closed terminal can deliver its signal twice.
        thread::sleep(Duration::from_secs(1));
        leave.store(true, Ordering::SeqCst);
    });
    Ok(stop)
}

/// Wait, but not beyond an interrupt. Returns whether the command goes on.
pub(crate) fn pause(stop: &AtomicBool, time: Duration) -> bool {
    let end = Instant::now() + time;
    while !stop.load(Ordering::Relaxed) {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return true;
        }
        thread::sleep(left.min(Duration::from_millis(200)));
    }
    false
}

/// Wait for the command of a provider, and end it after an interrupt.
pub(crate) fn wait(mut child: Child, stop: &AtomicBool) -> io::Result<ExitStatus> {
    let mut end = None;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        if stop.load(Ordering::Relaxed)
            && Instant::now() >= *end.get_or_insert_with(|| Instant::now() + GRACE)
        {
            child.kill()?;
            return child.wait();
        }
        thread::sleep(Duration::from_millis(200));
    }
}

/// Keep the Ctrl-C of the terminal away from a command that has to finish.
pub(crate) fn shield(command: &mut Command) {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    #[cfg(not(unix))]
    let _ = command;
}

/// Give back something that costs money or grants access. If it stays, the user must know.
pub(crate) fn release(what: &str, by_hand: &str, attempt: impl Fn() -> Result<(), String>) {
    for last in [false, false, true] {
        match attempt() {
            Ok(()) => return,
            Err(error) if last => note(format_args!(
                "[ml-exp] WARNING: could not release {what}: {error}. Run `{by_hand}`."
            )),
            Err(_) => thread::sleep(RELEASE_PAUSE),
        }
    }
}

/// Print to stderr. Cleaning up goes on after the terminal is gone, where `eprintln!` panics.
pub(crate) fn note(line: impl Display) {
    let _ = writeln!(io::stderr(), "{line}");
}

/// A Python script for the command of a provider. Only this user can read it, and it is
/// deleted on drop.
pub(crate) fn script(name: &str, text: &str) -> Result<tempfile::TempPath, String> {
    tempfile::Builder::new()
        .prefix(name)
        .suffix(".py")
        .tempfile()
        .and_then(|mut file| {
            file.write_all(text.as_bytes())?;
            Ok(file.into_temp_path())
        })
        .map_err(|e| format!("failed to write a temporary script: {e}"))
}

/// Whether the agent of this machine is in a reply of `/api/agents`. Every bootstrap gives
/// its agent the label `machine`.
pub(crate) fn listed(agents: &Value, machine: &str) -> bool {
    agents["agents"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| row["sessions"].as_array())
        .flatten()
        .any(|session| session["labels"]["machine"] == machine)
}

#[cfg(test)]
mod tests;

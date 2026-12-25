//! The processes of one command, as /proc shows them. A PID goes with its start time,
//! so that a reused number never stands for the process that had it.
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    fs,
    time::Duration,
};

struct Stat {
    ended: bool,
    parent: i32,
    group: i32,
    start: u64,
}

fn stat(pid: impl std::fmt::Display) -> Option<Stat> {
    let bytes = fs::read(format!("/proc/{pid}/stat")).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    // The name before the last parenthesis can hold spaces and parentheses.
    let fields: Vec<&str> = text.rsplit_once(')')?.1.split_ascii_whitespace().collect();
    Some(Stat {
        ended: matches!(*fields.first()?, "Z" | "X" | "x"),
        parent: fields.get(1)?.parse().ok()?,
        group: fields.get(2)?.parse().ok()?,
        start: fields.get(19)?.parse().ok()?,
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Process {
    pub(super) pid: i32,
    start: u64,
}
impl Process {
    pub(super) fn running(&self) -> bool {
        stat(self.pid).is_some_and(|now| now.start == self.start && !now.ended)
    }
    pub(super) fn signal(&self, signal: i32) {
        if self.running() {
            // SAFETY: kill takes no pointers, and this PID was the known process just now.
            unsafe {
                libc::kill(self.pid, signal);
            }
        }
    }
}

fn snapshot() -> BTreeMap<i32, Stat> {
    // A container can show the /proc of another PID namespace. Its numbers are not ours.
    let own = std::process::id().to_string();
    if !fs::read_link("/proc/self").is_ok_and(|link| link.to_str() == Some(own.as_str())) {
        return BTreeMap::new();
    }
    let Ok(entries) = fs::read_dir("/proc") else {
        return BTreeMap::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let pid = entry.file_name().to_str()?.parse().ok()?;
            Some((pid, stat(pid)?))
        })
        .collect()
}

/// A process and what is above it. The bound is for a snapshot that names a loop, since
/// its entries were not read at one moment.
fn upwards(all: &BTreeMap<i32, Stat>, pid: i32) -> impl Iterator<Item = (i32, &Stat)> {
    let mut next = pid;
    std::iter::from_fn(move || {
        let stat = all.get(&next)?;
        let pid = std::mem::replace(&mut next, stat.parent);
        Some((pid, stat))
    })
    .take(1000)
}

/// What the leader's command still runs, the leader included: its group, and everything
/// below that, also in a session of its own.
fn members(all: &BTreeMap<i32, Stat>, leader: i32) -> impl Iterator<Item = Process> {
    all.iter()
        .filter(move |(pid, stat)| {
            !stat.ended && upwards(all, **pid).any(|(_, above)| above.group == leader)
        })
        .map(|(pid, stat)| Process {
            pid: *pid,
            start: stat.start,
        })
}

pub(super) fn below(leader: i32) -> Vec<Process> {
    members(&snapshot(), leader)
        .filter(|process| process.pid != leader)
        .collect()
}

/// The outermost processes of the command that catch `signal`. A process that a trainer
/// forked inherits the trainer's handler, but only the trainer saves.
pub(super) fn catching(leader: i32, signal: i32) -> Vec<Process> {
    let all = snapshot();
    let mut found: Vec<Process> = members(&all, leader)
        .filter(|process| catches(process.pid, signal))
        .collect();
    let every: BTreeSet<i32> = found.iter().map(|process| process.pid).collect();
    found.retain(|process| {
        !upwards(&all, process.pid)
            .skip(1)
            .any(|(above, _)| every.contains(&above))
    });
    found
}

fn catches(pid: i32, signal: i32) -> bool {
    let Ok(bytes) = fs::read(format!("/proc/{pid}/status")) else {
        return false;
    };
    let text = String::from_utf8_lossy(&bytes);
    let mask = text
        .lines()
        .find_map(|line| line.strip_prefix("SigCgt:"))
        .and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok())
        .unwrap_or(0);
    let has = |signal: i32| ((mask >> (signal - 1)) & 1) == 1;
    // The runtime of a Go program catches every signal, which says nothing about saving.
    has(signal) && !has(libc::SIGXFSZ)
}

pub(super) fn is_shell(pid: i32) -> bool {
    fs::read_link(format!("/proc/{pid}/exe")).is_ok_and(|program| {
        program
            .file_name()
            .and_then(OsStr::to_str)
            .is_some_and(|name| {
                matches!(
                    name,
                    "sh" | "bash" | "dash" | "ash" | "busybox" | "ksh" | "mksh" | "zsh" | "fish"
                )
            })
    })
}

/// How long ago this process started. `exec` keeps the start, so a worker that replaced
/// its bootstrap still counts from the bootstrap's start.
pub fn age() -> Option<Duration> {
    let started = stat("self")?.start;
    // SAFETY: an all-zero timespec is valid, clock_gettime writes only that timespec, and
    // sysconf only reads a constant.
    let (clock, now, ticks) = unsafe {
        let mut now: libc::timespec = std::mem::zeroed();
        let clock = libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut now);
        (clock, now, libc::sysconf(libc::_SC_CLK_TCK))
    };
    let ticks = u64::try_from(ticks).ok().filter(|ticks| *ticks > 0)?;
    if clock != 0 {
        return None;
    }
    let started = Duration::from_millis(started.checked_mul(1000)? / ticks);
    let now = Duration::from_secs(u64::try_from(now.tv_sec).ok()?)
        + Duration::from_nanos(u64::try_from(now.tv_nsec).ok()?);
    now.checked_sub(started)
}

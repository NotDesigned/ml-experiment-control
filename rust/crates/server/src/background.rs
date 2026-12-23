//! One cancellable observer loop, run by one thread per backend so a blocked
//! SSH call cannot delay cloud polling. No scheduler mutation, checkpoint
//! selection, automatic retry or result release path: a `Polled` only samples.
use ml_exp_core::polling::{Phase, Policy, Schedule};
use ml_exp_io::directory::FileLock;
use std::{
    collections::BTreeSet,
    io,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const REDISCOVER_SECONDS: u64 = 30;

/// How a sample should move the schedule.
pub enum Sample {
    Done,
    /// A terminal scheduler sample needs the matching worker on the next tick.
    WorkerNext,
    Failed,
    /// Retry the same phase soon.
    Busy,
    /// This backend has no work in this phase. It says nothing about the job, so the
    /// failure count stays as the last real sample left it.
    Skipped,
}

/// What one backend's observer does. Errors stop at the adapter, which decides
/// what to report; the loop only needs to know how to schedule the next sample.
pub trait Polled: Send + 'static {
    fn schedule(&self) -> Schedule {
        Schedule::default()
    }
    /// `None` means discovery failed and the known candidates stay.
    fn discover(&self) -> Option<BTreeSet<String>>;
    fn sample(&self, action: &str, phase: Phase, stop: &AtomicBool) -> Sample;
    fn started(&self) {}
    fn stopped(&self) {}
}

/// What a thread body sees of its `Worker`.
#[derive(Clone, Default)]
pub struct Stop {
    flag: Arc<AtomicBool>,
    wake: Arc<(Mutex<()>, Condvar)>,
}
impl Stop {
    pub fn flag(&self) -> &AtomicBool {
        &self.flag
    }
    pub fn requested(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
    /// Sleep for a second unless woken. `false` means stop now.
    pub fn pause(&self) -> bool {
        let Ok(guard) = self.wake.0.lock() else {
            return false;
        };
        if self.requested() {
            return false;
        }
        let _ = self.wake.1.wait_timeout(guard, Duration::from_secs(1));
        true
    }
}

/// A named thread that is told to stop, woken and joined when this is dropped.
pub struct Worker {
    stop: Stop,
    thread: Option<JoinHandle<()>>,
}
impl Worker {
    pub fn spawn(name: &str, body: impl FnOnce(&Stop) + Send + 'static) -> io::Result<Self> {
        let stop = Stop::default();
        let inner = stop.clone();
        let thread = thread::Builder::new()
            .name(name.into())
            .spawn(move || body(&inner))?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.stop.flag.store(true, Ordering::Relaxed);
        if let Ok(_guard) = self.stop.wake.0.lock() {
            self.stop.wake.1.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Run `polled` on its own thread. Holding `leader` for the thread's lifetime is
/// what stops a second leader from starting.
pub fn observe(
    name: &str,
    polled: impl Polled,
    policy: Policy,
    leader: FileLock,
) -> io::Result<Worker> {
    Worker::spawn(name, move |stop| {
        // Moved in by name: the flock must live as long as this thread.
        let _leader = leader;
        let start = Instant::now();
        let clock = || start.elapsed().as_secs();
        let mut cycle = Cycle::with_schedule(policy, polled.schedule());
        polled.started();
        while !stop.requested() {
            cycle.step(&polled, &clock, stop.flag());
            if !stop.pause() {
                break;
            }
        }
        polled.stopped();
    })
}

/// One pass of the loop at a time, with the clock passed in, so a test can walk
/// through minutes of schedule without waiting for them.
#[doc(hidden)]
pub struct Cycle {
    policy: Policy,
    schedule: Schedule,
    candidates: BTreeSet<String>,
    discover_at: u64,
    next_worker: Option<String>,
}
impl Cycle {
    pub fn new(policy: Policy) -> Self {
        Self::with_schedule(policy, Schedule::default())
    }
    fn with_schedule(policy: Policy, schedule: Schedule) -> Self {
        Self {
            policy,
            schedule,
            candidates: BTreeSet::new(),
            discover_at: 0,
            next_worker: None,
        }
    }
    pub fn step(&mut self, polled: &impl Polled, clock: &dyn Fn() -> u64, stop: &AtomicBool) {
        if clock() >= self.discover_at {
            if let Some(found) = polled.discover() {
                self.candidates = found;
            }
            // Schedule the next discovery relative to when this discovery
            // *finished*, so a slow discovery never triggers back-to-back on
            // every single step and starves sampling.
            self.discover_at = clock().saturating_add(REDISCOVER_SECONDS);
        }
        let elapsed = clock();
        // One extra turn only. Keep the round-robin cursor, and never resurrect a
        // candidate removed by discovery. Busy/failed workers rejoin normal rotation.
        let selected = if let Some(action) = self
            .next_worker
            .take()
            .filter(|a| self.candidates.contains(a))
        {
            Some((action, Phase::Worker))
        } else {
            let (next, selected) =
                std::mem::take(&mut self.schedule).select(&self.candidates, elapsed, &self.policy);
            self.schedule = next;
            selected
        };
        if let Some((action, phase)) = selected {
            let sample = polled.sample(&action, phase, stop);
            let (now, policy) = (clock(), &self.policy);
            let schedule = std::mem::take(&mut self.schedule);
            self.schedule = match sample {
                Sample::WorkerNext => {
                    self.next_worker = Some(action.clone());
                    schedule.outcome(&action, now, policy, true, false)
                }
                Sample::Done => schedule.outcome(&action, now, policy, true, false),
                Sample::Failed => schedule.outcome(&action, now, policy, false, false),
                Sample::Busy => schedule.outcome(&action, now, policy, false, true),
                Sample::Skipped => schedule.skipped(&action, now, policy),
            };
        }
    }
}

#[cfg(test)]
mod tests;

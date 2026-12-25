//! The machines of one autoscaler, and the rule for renting another.
use super::note;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// The pause after a machine that never connected. It doubles up to 16 times this value.
const RETRY: Duration = Duration::from_secs(45);

struct Machine {
    name: String,
    executor: String,
    connected: bool,
    /// Since when its agent has had no job, and the jobs that were queued then.
    idle: Option<(Instant, BTreeSet<String>)>,
    thread: JoinHandle<Instant>,
}

struct Job {
    id: String,
    gpus: u64,
    text: String,
}

/// An autoscaler rents machines with one GPU each. Dropping it gives all of them back.
pub(crate) struct Fleet {
    provider: &'static str,
    executors: Vec<String>,
    most: u32,
    idle_limit: Duration,
    stop: Arc<AtomicBool>,
    machines: Vec<Machine>,
    /// Queued jobs that these machines cannot take, by executor.
    refused: BTreeMap<String, BTreeSet<String>>,
    /// How many machines in a row never connected, and when to try again.
    failed: BTreeMap<String, (u32, Instant)>,
}

impl Fleet {
    pub(crate) fn new(
        provider: &'static str,
        executors: &[String],
        most: u32,
        idle_minutes: u64,
        stop: &Arc<AtomicBool>,
    ) -> Self {
        Self {
            provider,
            executors: executors.to_vec(),
            most,
            idle_limit: Duration::from_secs(idle_minutes.saturating_mul(60)),
            stop: Arc::clone(stop),
            machines: Vec::new(),
            refused: BTreeMap::new(),
            failed: BTreeMap::new(),
        }
    }

    pub(crate) fn active(&self) -> u32 {
        self.machines.len() as u32
    }

    pub(crate) fn full(&self) -> bool {
        self.active() >= self.most
    }

    /// Rent one machine. `rent` returns after the machine was given back.
    pub(crate) fn start(
        &mut self,
        name: String,
        executor: String,
        rent: impl FnOnce(&str, &str) -> Result<(), String> + Send + 'static,
    ) {
        let provider = self.provider;
        let (label, target) = (name.clone(), executor.clone());
        let thread = thread::spawn(move || {
            if let Err(error) = rent(&label, &target) {
                note(format_args!(
                    "[ml-exp {provider} autoscale] {target}: machine '{label}' failed: {error}"
                ));
            }
            Instant::now()
        });
        self.machines.push(Machine {
            name,
            executor,
            connected: false,
            idle: None,
            thread,
        });
    }

    /// Take in one reply of `/api/agents` and return the executors that need one more
    /// machine: those with a queued job that no starting or idle machine is there for. A job
    /// that these machines cannot take does not count.
    pub(crate) fn wanted(&mut self, agents: &Value) -> Vec<String> {
        let mut wanted = Vec::new();
        let Some(rows) = agents["agents"].as_array() else {
            return wanted;
        };
        let now = Instant::now();
        let ended = self.collect_ended(now);
        for row in rows {
            let Some(executor) = self
                .executors
                .iter()
                .find(|executor| row["executor_id"] == executor.as_str())
            else {
                continue;
            };
            let log = format!("[ml-exp {} autoscale] {executor}:", self.provider);
            let jobs = queued(row);
            let draining = row["draining"] == true;
            let sessions: Vec<&Value> = row["sessions"].as_array().into_iter().flatten().collect();
            let refused = self.refused.entry(executor.clone()).or_default();
            refused.retain(|id| jobs.iter().any(|job| job.id == *id));
            for job in jobs.iter().filter(|job| job.gpus > 1) {
                if refused.insert(job.id.clone()) {
                    note(format_args!(
                        "{log} {} does not fit a machine with 1 GPU, so none is rented for it. Start a larger one by hand.",
                        job.text
                    ));
                }
            }

            let mut starting = 0;
            for machine in self
                .machines
                .iter_mut()
                .filter(|machine| machine.executor == *executor)
            {
                let session = sessions
                    .iter()
                    .find(|session| session["labels"]["machine"] == machine.name.as_str());
                let Some(session) = session else {
                    // It has not connected yet, or it is about to end.
                    starting += 1;
                    continue;
                };
                machine.connected = true;
                self.failed.remove(executor);
                if draining || !free(session) {
                    machine.idle = None;
                } else {
                    machine
                        .idle
                        .get_or_insert_with(|| (now, jobs.iter().map(|j| j.id.clone()).collect()));
                }
            }

            for (_, connected, waited) in ended.iter().filter(|(of, ..)| of == executor) {
                for job in jobs.iter().filter(|job| waited.contains(&job.id)) {
                    if refused.insert(job.id.clone()) {
                        note(format_args!(
                            "{log} {} was not taken by a machine that had no other work, so no more are rented for it. Check its CPUs, memory and runtime, or start a machine that fits by hand.",
                            job.text
                        ));
                    }
                }
                if !connected {
                    let (times, until) = self.failed.entry(executor.clone()).or_insert((0, now));
                    let wait = RETRY * (1u32 << (*times).min(4));
                    *times += 1;
                    *until = now + wait;
                    note(format_args!(
                        "{log} a machine ended before its agent connected; the next one is rented in {} s at the earliest.",
                        wait.as_secs()
                    ));
                }
            }

            let idle = sessions
                .iter()
                .filter(|session| free(session) && session["sdk_ready"] != false)
                .count();
            let waiting = jobs.iter().filter(|j| !refused.contains(&j.id)).count();
            let room = row["max_sessions"].as_u64().unwrap_or(4) as usize;
            let paused = self
                .failed
                .get(executor)
                .is_some_and(|(_, until)| now < *until);
            if !draining && !paused && starting + idle < waiting && sessions.len() + starting < room
            {
                wanted.push(executor.clone());
            }
        }
        wanted
    }

    /// The machines that were given back: the executor, whether the agent ever connected, and
    /// the jobs that it left in the queue although it had nothing else to do until it ended.
    fn collect_ended(&mut self, now: Instant) -> Vec<(String, bool, BTreeSet<String>)> {
        let (ended, running): (Vec<_>, Vec<_>) = std::mem::take(&mut self.machines)
            .into_iter()
            .partition(|machine| machine.thread.is_finished());
        self.machines = running;
        let idle_limit = self.idle_limit;
        ended
            .into_iter()
            .map(|machine| {
                let end = machine.thread.join().unwrap_or(now);
                // It was seen idle up to one poll late. A machine for a single job that ran
                // between two polls ends much sooner than an idle one.
                let waited = machine
                    .idle
                    .filter(|(since, _)| end.saturating_duration_since(*since) >= idle_limit / 2)
                    .map(|(_, jobs)| jobs)
                    .unwrap_or_default();
                (machine.executor, machine.connected, waited)
            })
            .collect()
    }
}

impl Drop for Fleet {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for machine in self.machines.drain(..) {
            let _ = machine.thread.join();
        }
    }
}

fn free(session: &Value) -> bool {
    session["active_jobs"].as_array().is_none_or(Vec::is_empty)
}

/// The queued jobs of one executor. An older server sends only their number.
fn queued(row: &Value) -> Vec<Job> {
    let Some(jobs) = row["queue"].as_array() else {
        return (1..=row["queued_jobs"].as_u64().unwrap_or(0))
            .map(|n| Job {
                id: n.to_string(),
                gpus: 0,
                text: format!("queued job {n}"),
            })
            .collect();
    };
    jobs.iter()
        .map(|job| Job {
            id: job["job_id"].as_str().unwrap_or_default().to_owned(),
            gpus: job["gpus"].as_u64().unwrap_or(0),
            text: format!(
                "{} ({} GPU, {} CPU, {} GB)",
                job["run"].as_str().unwrap_or("-"),
                job["gpus"],
                job["cpus"],
                job["memory_gb"]
            ),
        })
        .collect()
}

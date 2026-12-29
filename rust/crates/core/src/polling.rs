//! Fair bounded background observation scheduling. Time is supplied by the
//! caller; these decisions never authorize a provider mutation or a retry.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub enum JobProbe<E> {
    Pending,
    ActiveOrFinished,
    Unavailable(E),
}

/// An explicit Slurm refresh needs both sources until the scheduler is terminal.
/// A cached worker sample says nothing about later job transitions. The scheduler
/// can answer alone for a pending job that has no worker yet.
pub fn refresh_slurm<T, E>(
    scheduler: Option<crate::state::RunState>,
    has_worker: bool,
    sample_job: impl FnOnce() -> Result<JobProbe<E>, E>,
    queued_view: impl FnOnce() -> Result<T, E>,
    sample_worker: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    if !scheduler.is_some_and(crate::state::RunState::is_terminal) {
        match sample_job()? {
            JobProbe::Pending if !has_worker => return queued_view(),
            JobProbe::Unavailable(error) => {
                // Keep progress and receipts fresh without claiming scheduler recovery.
                if has_worker {
                    sample_worker()?;
                }
                return Err(error);
            }
            JobProbe::Pending | JobProbe::ActiveOrFinished => {}
        }
    }
    sample_worker()
}

/// A refresh cannot change job ownership or erase an accepted terminal result.
pub fn scheduler_follows(
    previous: &crate::slurm::JobStatus,
    next: &crate::slurm::StatusObservation,
) -> bool {
    let status = &next.status;
    previous.validate().is_ok()
        && status.validate().is_ok()
        && !next.retained_previous
        && status.ssh_alias == previous.ssh_alias
        && status.job_id == previous.job_id
        && status.scheduler_name == previous.scheduler_name
        && status.partition == previous.partition
        && status.state != crate::state::RunState::Unknown
        && (!previous.state.is_terminal() || status.state == previous.state)
        && !(previous.state == crate::state::RunState::Running
            && status.state == crate::state::RunState::Queued)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Policy {
    pub enabled: bool,
    pub interval_seconds: u64,
    pub rpc_timeout_seconds: u64,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_seconds: 10,
            rpc_timeout_seconds: 5,
        }
    }
}
impl Policy {
    pub fn validate(&self) -> bool {
        (2..=300).contains(&self.interval_seconds) && (1..=30).contains(&self.rpc_timeout_seconds)
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Scheduler,
    Worker,
    History,
}
impl Phase {
    fn next(self) -> Self {
        match self {
            Self::Scheduler => Self::Worker,
            Self::Worker => Self::History,
            Self::History => Self::Scheduler,
        }
    }
}
#[derive(Clone, Debug, Default)]
struct Entry {
    due: u64,
    failures: u32,
    phase: Phase,
    scheduler_retry_at: Option<u64>,
}
impl Entry {
    // Slurm interleaves three real reads. Only the scheduler result controls
    // its retry deadline. Evidence probes use the time until that deadline.
    fn finish_slurm_phase(&mut self, now: u64, policy: &Policy, success: bool) {
        if self.phase == Phase::Scheduler {
            if success {
                self.failures = 0;
                self.scheduler_retry_at = None;
            } else {
                self.failures = (self.failures + 1).min(5);
                let interval = policy.interval_seconds;
                let delay = interval
                    .saturating_mul(1 << self.failures)
                    .min(interval.max(60));
                self.scheduler_retry_at = Some(now.saturating_add(delay));
            }
        }
        self.advance_slurm(now, policy);
    }

    fn advance_slurm(&mut self, now: u64, policy: &Policy) {
        self.phase = self.phase.next();
        self.due = if self.phase == Phase::Scheduler {
            self.scheduler_retry_at
                .unwrap_or_else(|| now.saturating_add(policy.interval_seconds))
                .max(now.saturating_add(1))
        } else {
            now.saturating_add(1)
        };
    }
}
#[derive(Clone, Debug, Default)]
pub struct Schedule {
    entries: BTreeMap<String, Entry>,
    after: String,
    slurm: bool,
}
impl Schedule {
    /// Pace Slurm by scheduler reads. Cloud and tracking keep per-call backoff.
    pub fn slurm() -> Self {
        Self {
            slurm: true,
            ..Self::default()
        }
    }

    pub fn select(
        mut self,
        candidates: &BTreeSet<String>,
        now: u64,
        policy: &Policy,
    ) -> (Self, Option<(String, Phase)>) {
        if !policy.enabled || !policy.validate() {
            return (self, None);
        }
        self.entries.retain(|key, _| candidates.contains(key));
        for key in candidates {
            self.entries.entry(key.clone()).or_default();
        }
        let ready = |key: &&String| self.entries[*key].due <= now;
        let selected = candidates
            .iter()
            .filter(ready)
            .find(|key| *key > &self.after)
            .or_else(|| candidates.iter().find(ready))
            .cloned();
        let Some(key) = selected else {
            return (self, None);
        };
        self.after = key.clone();
        let phase = self.entries[&key].phase;
        (self, Some((key, phase)))
    }
    pub fn outcome(
        mut self,
        key: &str,
        now: u64,
        policy: &Policy,
        success: bool,
        busy: bool,
    ) -> Self {
        if let Some(entry) = self.entries.get_mut(key) {
            if busy {
                entry.due = now.saturating_add(1);
                return self;
            }
            if self.slurm {
                entry.finish_slurm_phase(now, policy, success);
                return self;
            }
            entry.failures = if success {
                0
            } else {
                entry.failures.saturating_add(1).min(5)
            };
            entry.phase = entry.phase.next();
            let delay = policy
                .interval_seconds
                .saturating_mul(1 << entry.failures)
                .min(300);
            entry.due = now.saturating_add(if success && entry.phase != Phase::Scheduler {
                1
            } else {
                delay
            });
        }
        self
    }
    /// The caller paces this entry itself, and it is healthy.
    pub fn due_at(mut self, key: &str, due: u64) -> Self {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.failures = 0;
            entry.scheduler_retry_at = None;
            entry.due = due;
        }
        self
    }
    /// A phase this backend has no work for. The failure count stays, so a failure in
    /// another phase keeps backing off, and the backoff that failure already waited is
    /// not waited again. A healthy entry returns to its usual interval.
    pub fn skipped(mut self, key: &str, now: u64, policy: &Policy) -> Self {
        if let Some(entry) = self.entries.get_mut(key) {
            if self.slurm {
                entry.advance_slurm(now, policy);
                return self;
            }
            entry.phase = entry.phase.next();
            let wait = entry.phase == Phase::Scheduler && entry.failures == 0;
            entry.due = now.saturating_add(if wait { policy.interval_seconds } else { 1 });
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slurm_scheduler_waits_once_per_round_and_recovers_on_its_own_success() {
        let policy = Policy {
            enabled: true,
            ..Policy::default()
        };
        let actions = BTreeSet::from(["a".to_owned()]);
        let mut state = Schedule::slurm();
        // Two missing pre-start files used to prime the failure count before
        // a transient scheduler error. Probe outcomes must not move its deadline.
        let rounds = [
            (0, true, false, false),
            (12, false, false, false),
            (32, false, true, true),
            (72, false, true, false),
            (132, false, false, true),
            (192, true, false, false),
            (204, false, false, false),
            (224, true, true, true),
        ];
        let mut now = 0;
        for (start, scheduler, worker, history) in rounds {
            while now < start {
                let (next, selected) = state.select(&actions, now, &policy);
                assert_eq!(selected, None, "early poll at {now}");
                state = next;
                now += 1;
            }
            for (phase, ok) in [
                (Phase::Scheduler, scheduler),
                (Phase::Worker, worker),
                (Phase::History, history),
            ] {
                let (next, selected) = state.select(&actions, now, &policy);
                assert_eq!(selected, Some(("a".to_owned(), phase)), "tick {now}");
                state = next.outcome("a", now, &policy, ok, false);
                now += 1;
            }
        }
    }

    #[test]
    fn slurm_busy_and_slow_evidence_do_not_restart_the_retry_clock() {
        let policy = Policy {
            enabled: true,
            ..Policy::default()
        };
        let actions = BTreeSet::from(["a".to_owned()]);
        let (state, _) = Schedule::slurm().select(&actions, 0, &policy);
        let state = state.outcome("a", 5, &policy, false, false);
        let state = state.outcome("a", 6, &policy, false, true);
        let (state, selected) = state.select(&actions, 7, &policy);
        assert_eq!(selected, Some(("a".into(), Phase::Worker)));
        let state = state.outcome("a", 17, &policy, false, false);
        let (state, selected) = state.select(&actions, 18, &policy);
        assert_eq!(selected, Some(("a".into(), Phase::History)));
        let state = state.outcome("a", 28, &policy, false, false);
        assert_eq!(
            state.select(&actions, 29, &policy).1,
            Some(("a".into(), Phase::Scheduler))
        );
    }

    #[test]
    fn slurm_respects_long_intervals_and_independent_job_deadlines() {
        let policy = Policy {
            enabled: true,
            interval_seconds: 90,
            rpc_timeout_seconds: 10,
        };
        let actions = BTreeSet::from(["a".to_owned(), "b".to_owned()]);
        let (state, _) = Schedule::slurm().select(&actions, 0, &policy);
        let state = state.outcome("a", 0, &policy, false, false);
        let (state, selected) = state.select(&actions, 1, &policy);
        assert_eq!(selected, Some(("b".into(), Phase::Scheduler)));
        let state = state.outcome("b", 1, &policy, true, false);
        let state = state.outcome("a", 2, &policy, false, false);
        let state = state.skipped("b", 3, &policy);
        let state = state.outcome("a", 4, &policy, false, false);
        let state = state.skipped("b", 5, &policy);
        let (state, selected) = state.select(&actions, 89, &policy);
        assert_eq!(selected, None);
        let (state, selected) = state.select(&actions, 90, &policy);
        assert_eq!(selected, Some(("a".into(), Phase::Scheduler)));
        let state = state.outcome("a", 90, &policy, true, false);
        let (state, _) = state.select(&actions, 91, &policy);
        let state = state.skipped("a", 91, &policy).skipped("a", 92, &policy);
        let (state, selected) = state.select(&actions, 94, &policy);
        assert_eq!(selected, None);
        assert_eq!(
            state.select(&actions, 95, &policy).1,
            Some(("b".into(), Phase::Scheduler))
        );
    }
    /// Walks an entry whose scheduler phase has the given results and whose other
    /// phases have nothing to do, and returns the time of each scheduler read.
    fn scheduler_reads(results: &[bool]) -> Vec<u64> {
        let policy = Policy {
            enabled: true,
            ..Policy::default()
        };
        let candidates = BTreeSet::from(["a".to_owned()]);
        let mut state = Schedule::default();
        let mut reads = Vec::new();
        let mut now = 0;
        while reads.len() < results.len() {
            let (next, selected) = state.select(&candidates, now, &policy);
            state = next;
            state = match selected {
                Some((key, Phase::Scheduler)) => {
                    reads.push(now);
                    state.outcome(&key, now, &policy, results[reads.len() - 1], false)
                }
                Some((key, _)) => state.skipped(&key, now, &policy),
                None => state,
            };
            now += 1;
        }
        reads
    }
    #[test]
    fn skipped_phases_keep_the_healthy_interval_and_let_a_failure_back_off_to_the_cap() {
        assert_eq!(scheduler_reads(&[true; 4]), [0, 12, 24, 36]);
        let reads = scheduler_reads(&[false; 8]);
        let gaps: Vec<u64> = reads.windows(2).map(|pair| pair[1] - pair[0]).collect();
        assert_eq!(gaps, [22, 42, 82, 162, 302, 302, 302]);
    }
    #[test]
    fn a_success_after_skipped_phases_clears_the_backoff() {
        let reads = scheduler_reads(&[false, false, true, true]);
        assert_eq!(reads, [0, 22, 64, 76]);
    }
    #[test]
    fn fair_rotation_backoff_and_busy_do_not_discard_pending_phases() {
        let policy = Policy {
            enabled: true,
            ..Policy::default()
        };
        let candidates = BTreeSet::from(["a".into(), "b".into()]);
        let (state, selected) = Schedule::default().select(&candidates, 0, &policy);
        assert_eq!(selected, Some(("a".into(), Phase::Scheduler)));
        let state = state.outcome("a", 0, &policy, false, true);
        let (state, selected) = state.select(&candidates, 0, &policy);
        assert_eq!(selected, Some(("b".into(), Phase::Scheduler)));
        let state = state.outcome("b", 0, &policy, true, false);
        let (state, selected) = state.select(&candidates, 1, &policy);
        assert_eq!(selected, Some(("a".into(), Phase::Scheduler)));
        let state = state.outcome("a", 1, &policy, false, false);
        let (state, selected) = state.select(&BTreeSet::from(["a".into()]), 20, &policy);
        assert_eq!(selected, None);
        assert_eq!(
            state.select(&BTreeSet::from(["a".into()]), 21, &policy).1,
            Some(("a".into(), Phase::Worker))
        );
    }
}

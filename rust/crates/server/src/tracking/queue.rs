//! Each destination owns a fair queue. Only a successful, idle visit may
//! sleep longer. Errors keep their retry deadline even if more data arrives.
use crate::records::Store;
use ml_exp_core::polling::{Policy, Schedule};
use ml_exp_core::records::Scope;
use std::collections::{BTreeMap, BTreeSet};

const DISCOVER_SECONDS: u64 = 30;
const CHECK_SECONDS: u64 = 2;

#[derive(Default)]
struct Idle {
    delay: u64,
    head: Option<(String, i64)>,
}

#[derive(Default)]
pub(super) struct Queue {
    candidates: BTreeSet<String>,
    idle: BTreeMap<String, Idle>,
    schedule: Schedule,
    discover_at: u64,
    check_at: u64,
}

fn policy() -> Policy {
    Policy {
        enabled: true,
        ..Policy::default()
    }
}

impl Queue {
    pub(super) fn next(
        &mut self,
        store: &Store,
        clock: &impl Fn() -> u64,
        discover: impl FnOnce() -> Option<BTreeSet<String>>,
    ) -> Option<String> {
        if clock() >= self.discover_at {
            if let Some(scopes) = discover() {
                self.idle.retain(|id, _| scopes.contains(id));
                self.candidates = scopes;
            }
            // Never restart an expensive discovery immediately after it finishes.
            self.discover_at = clock().saturating_add(DISCOVER_SECONDS);
        }
        if !self.idle.is_empty() && clock() >= self.check_at {
            if let Ok(heads) = store.publication_heads(self.idle.keys()) {
                for (scope, head) in heads {
                    if self.idle[&scope].head.as_ref() != Some(&head) {
                        self.schedule = std::mem::take(&mut self.schedule).due_at(&scope, clock());
                    }
                }
            }
            self.check_at = clock().saturating_add(CHECK_SECONDS);
        }
        let (schedule, selected) =
            std::mem::take(&mut self.schedule).select(&self.candidates, clock(), &policy());
        self.schedule = schedule;
        let (id, _) = selected?;
        // Remember what was visible BEFORE this turn. An append during a visit
        // must wake the next turn, even before the first periodic probe.
        let head = store
            .publication_heads(std::iter::once(&id))
            .ok()
            .and_then(|mut heads| heads.remove(&id));
        let idle = self.idle.entry(id.clone()).or_default();
        if head.is_none() || idle.head != head {
            idle.delay = 0;
            idle.head = head;
        }
        Some(id)
    }

    /// A successful idle visit covered this exact journal and W&B destination.
    /// Check the one change that can happen without a journal append. A failure
    /// to read any hint falls back to a full visit with all authority checks.
    pub(super) fn can_defer(&self, scope: &str, source: &dyn super::Source) -> bool {
        if !self
            .idle
            .get(scope)
            .is_some_and(|idle| idle.delay > 0 && idle.head.is_some())
        {
            return false;
        }
        let Ok(parsed) = Scope::parse(scope) else {
            return false;
        };
        parsed.attempt.as_str().is_none_or(|attempt| {
            matches!(
                source.provider_terminal(&parsed.project, &parsed.run, attempt),
                Ok(None)
            )
        })
    }

    pub(super) fn idle(&mut self, scope: &str, now: u64) {
        let idle = self.idle.entry(scope.into()).or_default();
        // Even with a still journal, check for a provider-only terminal state.
        idle.delay = (idle.delay * 2).clamp(CHECK_SECONDS, DISCOVER_SECONDS);
        self.schedule =
            std::mem::take(&mut self.schedule).due_at(scope, now.saturating_add(idle.delay));
    }

    // Verification still needs a turn with an unchanged journal. Reusing
    // idle() would let can_defer skip that turn indefinitely.
    pub(super) fn verify(&mut self, scope: &str, now: u64) {
        self.idle.remove(scope);
        self.schedule = std::mem::take(&mut self.schedule).due_at(scope, now.saturating_add(10));
    }

    pub(super) fn backlog(&mut self, scope: &str, now: u64) {
        self.idle.remove(scope);
        self.schedule = std::mem::take(&mut self.schedule).due_at(scope, now);
    }

    pub(super) fn failed(&mut self, scope: &str, now: u64) {
        self.idle.remove(scope);
        self.schedule =
            std::mem::take(&mut self.schedule).outcome(scope, now, &policy(), false, false);
    }
}

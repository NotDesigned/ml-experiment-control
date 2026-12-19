//! Each destination owns a fair queue. Only a successful, idle visit may
//! sleep longer. Errors keep their retry deadline even if more data arrives.
use crate::records::Store;
use ml_exp_core::polling::{Policy, Schedule};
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
                    let Some(idle) = self.idle.get_mut(&scope) else {
                        continue;
                    };
                    if idle.head.as_ref() != Some(&head) {
                        if idle.head.is_some() || idle.delay > CHECK_SECONDS {
                            idle.delay = 0;
                            self.schedule =
                                std::mem::take(&mut self.schedule).due_at(&scope, clock());
                        }
                        idle.head = Some(head);
                    }
                }
            }
            self.check_at = clock().saturating_add(CHECK_SECONDS);
        }
        let (schedule, selected) =
            std::mem::take(&mut self.schedule).select(&self.candidates, clock(), &policy());
        self.schedule = schedule;
        selected.map(|(id, _)| id)
    }

    pub(super) fn idle(&mut self, scope: &str, now: u64) {
        let idle = self.idle.entry(scope.into()).or_default();
        // Even with a still journal, check for a provider-only terminal state.
        idle.delay = (idle.delay * 2).clamp(CHECK_SECONDS, DISCOVER_SECONDS);
        self.schedule =
            std::mem::take(&mut self.schedule).due_at(scope, now.saturating_add(idle.delay));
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

//! Notice from the server's list that the agent of a machine is gone.
use std::time::{Duration, Instant};

/// Longer than an agent needs to register again after a server restart.
const GONE: Duration = Duration::from_secs(180);

pub(crate) struct Contact {
    /// How long the agent may take to appear. Without it the wait has no end.
    connect: Option<Duration>,
    seen: bool,
    missing: Option<Instant>,
}

impl Contact {
    pub(crate) fn new(connect: Option<Duration>) -> Self {
        Self {
            connect,
            seen: false,
            missing: None,
        }
    }

    /// Whether the machine is of no more use. `listed` is `None` when the server did not
    /// answer, which says nothing about the agent.
    pub(crate) fn lost(&mut self, listed: Option<bool>, now: Instant) -> bool {
        self.seen |= listed == Some(true);
        if listed != Some(false) {
            self.missing = None;
            return false;
        }
        let since = *self.missing.get_or_insert(now);
        let limit = if self.seen { Some(GONE) } else { self.connect };
        limit.is_some_and(|limit| now.duration_since(since) >= limit)
    }
}

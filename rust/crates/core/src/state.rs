use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RunState {
    NotSubmitted,
    Created,
    Submitting,
    Queued,
    Starting,
    Running,
    Evaluating,
    Succeeded,
    Failed,
    Preempted,
    Cancelled,
    Unknown,
}

impl RunState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Preempted | Self::Cancelled
        )
    }

    /// Match the original Attempt state machine, including sampled skips and requeue.
    /// A retry is a *new* Attempt, never a transition away from a terminal state.
    pub fn allows(self, next: Self) -> bool {
        if self.is_terminal() {
            return self == next;
        }
        match self {
            Self::NotSubmitted => next == Self::Created,
            Self::Created | Self::Unknown => next != Self::NotSubmitted,
            Self::Submitting => !matches!(next, Self::NotSubmitted | Self::Created),
            Self::Queued | Self::Starting => {
                !matches!(next, Self::NotSubmitted | Self::Created | Self::Submitting)
            }
            Self::Running => !matches!(
                next,
                Self::NotSubmitted | Self::Created | Self::Submitting | Self::Starting
            ),
            Self::Evaluating => {
                next.is_terminal() || matches!(next, Self::Evaluating | Self::Unknown)
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attempt_transitions_match_the_reviewed_matrix() {
        let mut lines = include_str!("../tests/fixtures/attempts.csv").lines();
        let header = lines.next().unwrap().strip_prefix("from,").unwrap();
        let states: Vec<RunState> = header
            .split(',')
            .map(|name| serde_json::from_value(name.into()).unwrap())
            .collect();
        assert_eq!(states.len(), 12);
        for (index, &from) in states.iter().enumerate() {
            assert!(!states[..index].contains(&from));
            let mut row = lines.next().unwrap().split(',');
            assert_eq!(serde_json::to_value(from).unwrap(), row.next().unwrap());
            for &to in &states {
                let expected = match row.next() {
                    Some("1") => true,
                    Some("0") => false,
                    _ => panic!("missing or invalid cell for {from:?} -> {to:?}"),
                };
                assert_eq!(from.allows(to), expected, "{from:?} -> {to:?}");
            }
            assert_eq!(row.next(), None);
        }
        assert_eq!(lines.next(), None);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    None,
    Transport,
    Scheduler,
    Preemption,
    Resource,
    Configuration,
    Model,
    Evaluation,
    Unknown,
}

//! Request and response planning with bounded ledger reads after uncertain operations.
//! Never replay an execute. Only reconcile a matching pending submission.
use crate::{Client, Error, session};
use ml_exp_core::{identity, operations::validate_action_id};
use serde_json::{Value, json};

mod planning;
mod recovery;
mod replies;
use planning::{cpu_only_job, resolved_creation, resolved_retry};
pub use planning::{diagnostic_response, plan};
use recovery::observe_ledger;
pub use recovery::{execute, reconcile_run};
pub use replies::response;
use replies::{Recovery, leaves_attempt};
pub(crate) use replies::{dispatch_phase, observe_operation};
#[cfg(test)]
use replies::{observe_polling, observe_with};

pub(crate) fn ledger_conflict(
    previous: u64,
    prior_status: &str,
    observed: u64,
    status: &str,
) -> bool {
    observed < previous
        || (observed == previous && status != prior_status)
        || (prior_status == "EXECUTING" && status == "PREPARED")
        || (prior_status == "RECONCILE_REQUIRED" && matches!(status, "PREPARED" | "EXECUTING"))
}

/// The server fills in an Attempt a request leaves out; the same name as the server's.
pub const RUN_CENTRIC: &str = "run-centric-attempts.v1";

pub enum Command<'a> {
    Renew {
        submission: &'a str,
        request_id: &'a str,
        confirmation: &'a str,
    },
    Sync {
        submission: &'a str,
        request_id: &'a str,
        confirmation: &'a str,
    },
    SyncStatus {
        submission: &'a str,
        request_id: &'a str,
    },
    SyncDiagnostic {
        submission: &'a str,
        request_id: &'a str,
        status: bool,
    },
    SyncRetry {
        submission: &'a str,
        request_id: &'a str,
        request: ml_exp_core::cloud::exchange::SyncRetry,
    },
    Discovery {
        project: &'a str,
        run: &'a str,
    },
    Tracking {
        project: &'a str,
        run: &'a str,
    },
    Retry {
        submission: &'a str,
        request: &'a ml_exp_core::first_submission::native::retry::Request,
    },
    Create {
        project: &'a str,
        request: &'a ml_exp_core::first_submission::native::creation::Request,
    },
    Prepare {
        project: &'a str,
        run: &'a str,
        max_gpu_hours: f64,
        reason: &'a str,
    },
    Existing {
        project: &'a str,
        run: &'a str,
    },
    Show {
        submission: &'a str,
    },
    Execute {
        submission: &'a str,
        confirmation: &'a str,
        reason: &'a str,
    },
    Cancel {
        submission: &'a str,
        confirmation: &'a str,
    },
    History {
        submission: &'a str,
    },
    Refresh {
        submission: &'a str,
    },
    Checkpoint {
        submission: &'a str,
    },
    /// Without an Attempt: the Run's current one, or the one holding `checkpoint`.
    Checkpoints {
        project: &'a str,
        run: &'a str,
        attempt: Option<&'a str>,
        checkpoint: Option<&'a str>,
    },
    Reconcile {
        submission: &'a str,
    },
}
enum Expected {
    Diagnostic(Value),
    Discovery {
        project: String,
        run: String,
    },
    Synchronization {
        submission: String,
        request_id: String,
        failed_job: Option<String>,
    },
    Renewal {
        original: String,
        request_id: String,
    },
    Tracking {
        project: String,
        run: String,
    },
    /// A request that left its Attempt out is checked once the answer names it.
    Retry {
        parent: String,
        request: ml_exp_core::first_submission::native::retry::Request,
    },
    Checkpoints {
        project: String,
        run: String,
        attempt: Option<String>,
        checkpoint: Option<String>,
    },
    Creation {
        project: String,
        run: String,
        runtime: String,
        request: Box<ml_exp_core::first_submission::native::creation::Request>,
    },
    Run {
        project: String,
        run: String,
    },
    Submission(String),
}
pub struct Plan {
    path: String,
    body: Option<Vec<u8>>,
    expected: Expected,
    executes: bool,
    refreshes: bool,
    checkpoint: bool,
}
impl Plan {
    /// Turn an exact attempt inventory query into an explicit archival request.
    pub fn archive_final(mut self) -> Result<Self, Error> {
        let Expected::Checkpoints {
            project,
            run,
            attempt: Some(attempt),
            checkpoint: None,
        } = &self.expected
        else {
            return Err(invalid());
        };
        self.path = format!("/api/runs/{project}/{run}/attempts/{attempt}/archive-final");
        self.body = Some(
            serde_json::to_vec(
                &json!({"confirmation":format!("ARCHIVE FINAL {project}/{run}/{attempt}")}),
            )
            .map_err(|_| invalid())?,
        );
        Ok(self)
    }
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn body(&self) -> Option<&[u8]> {
        self.body.as_deref()
    }
    pub fn is_mutation(&self) -> bool {
        self.body.is_some()
    }
}
fn invalid() -> Error {
    Error::Observation(
        "invalid submission identity, numeric metadata, reason or execution confirmation; no request sent",
    )
}
fn reason(value: &str) -> Result<(), Error> {
    if value.chars().count() > 4000 || value.chars().any(char::is_control) {
        Err(invalid())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod recovery_tests;

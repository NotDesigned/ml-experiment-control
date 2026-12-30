//! Recover an uncertain result with exact reads only.
use super::*;

pub(super) fn observe_ledger(
    submission: &str,
    executing: bool,
    current: &Value,
    response: Result<Value, Error>,
    mut read: impl FnMut() -> Result<Value, Error>,
    mut wait: impl FnMut(std::time::Duration),
) -> Result<Value, Error> {
    let with_source = |detail, source| Error::SubmissionUnconfirmed {
        submission: submission.to_owned(),
        detail,
        source,
    };
    let failed = |context: &str, error: Error| {
        with_source(format!("{context} ({error})"), Some(Box::new(error)))
    };
    let (mut initial, recovery_error, recovery) = match response {
        Ok(value) => (Some(value), None, Recovery::Once),
        // A lost execute reply can race the claim just like a server timeout.
        Err(error @ Error::SubmissionOutcomeUnknown(_)) if executing => {
            (None, Some(error), Recovery::Execution)
        }
        Err(Error::Http(failure))
            if executing
                && current["status"] == "PREPARED"
                && failure.status == 503
                && failure.error_code == "SLURM_DELIVERY_UNCONFIRMED" =>
        {
            (None, Some(Error::Http(failure)), Recovery::Delivery)
        }
        Err(Error::Http(failure))
            if failure.status == 500 && failure.error_code == "SUBMISSION_OPERATION_UNCERTAIN" =>
        {
            let recovery = if executing {
                Recovery::Execution
            } else if current["status"] == "EXECUTING" {
                Recovery::Claim
            } else {
                Recovery::Once
            };
            (None, Some(Error::Http(failure)), recovery)
        }
        Err(error)
            if !executing
                && matches!(
                    current["status"].as_str(),
                    Some("EXECUTING" | "RECONCILE_REQUIRED")
                ) =>
        {
            return Err(failed(
                &format!("ledger status {}, reconciliation failed", current["status"]),
                error,
            ));
        }
        Err(error) => return Err(error),
    };
    let unconfirmed = |detail| with_source(detail, None);
    let revision = |value: &Value| {
        value["execution"]["revision"]
            .as_u64()
            .ok_or_else(|| unconfirmed("invalid ledger revision".into()))
    };
    let schedule: &[u64] = match recovery {
        // Allow four ten-second auto-submit cycles for overlapping Slurm file delivery.
        Recovery::Delivery => &[3, 7, 10, 10, 10],
        Recovery::Execution | Recovery::Claim => &[3, 6, 9],
        Recovery::Once => &[],
    };
    let mut delays = schedule.iter().copied();
    let mut previous = revision(current)?;
    let mut prior_status = current["status"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    loop {
        let snapshot = match initial.take() {
            Some(value) => value,
            None => match read() {
                Ok(value) => value,
                Err(error) => {
                    if let Some(original @ Error::SubmissionOutcomeUnknown(_)) = &recovery_error {
                        return Err(failed(&format!("{original}. Ledger read failed"), error));
                    }
                    if error.http().is_some() {
                        return Err(failed("ledger read failed", error));
                    }
                    return Err(failed(
                        "ledger read failed",
                        recovery_error.unwrap_or(error),
                    ));
                }
            },
        };
        if ["submission_id", "project", "run_id", "attempt_id"]
            .iter()
            .any(|key| snapshot[*key] != current[*key])
        {
            return Err(with_source(
                "ledger identity mismatch".into(),
                recovery_error.map(Box::new),
            ));
        }
        let observed = revision(&snapshot)?;
        let status = snapshot["status"].as_str().ok_or(Error::Response)?;
        if observed < previous
            || (observed == previous && status != prior_status)
            || (prior_status == "EXECUTING" && status == "PREPARED")
            || (prior_status == "RECONCILE_REQUIRED" && matches!(status, "PREPARED" | "EXECUTING"))
        {
            return Err(with_source(
                "ledger revision conflict".into(),
                recovery_error.map(Box::new),
            ));
        }
        if executing && dispatch_phase(&snapshot).is_some() {
            return Ok(snapshot);
        }
        let pending = matches!(status, "EXECUTING" | "RECONCILE_REQUIRED");
        let awaiting_commit = match recovery {
            Recovery::Delivery => {
                matches!(status, "PREPARED" | "EXECUTING") && snapshot["next_action"] != "REPREPARE"
            }
            Recovery::Execution => matches!(status, "PREPARED" | "EXECUTING"),
            Recovery::Claim => pending,
            Recovery::Once => false,
        };
        if awaiting_commit {
            if let Some(seconds) = delays.next() {
                previous = observed;
                prior_status = status.to_owned();
                wait(std::time::Duration::from_secs(seconds));
                continue;
            }
        }
        if (recovery_error.is_some()
            && status != "VERIFIED"
            && (!pending || recovery == Recovery::Delivery))
            || (!executing && pending)
        {
            let detail = if status == "PREPARED"
                && matches!(recovery_error, Some(Error::SubmissionOutcomeUnknown(_)))
            {
                "The server record shows no job has been sent yet. Delivery may still be in progress".to_owned()
            } else {
                format!("ledger status {status}, scheduler outcome unavailable")
            };
            return Err(with_source(detail, recovery_error.map(Box::new)));
        }
        return Ok(snapshot);
    }
}

#[test]
fn lost_reply_with_only_prepared_reads_stops_before_the_next_run() {
    let id = "action-0123456789abcdef";
    let prepared = serde_json::json!({
        "project":"demo", "run_id":"train", "attempt_id":"attempt-001",
        "submission_id":id, "status":"PREPARED",
        "execution":{"status":"PREPARED","revision":1}
    });
    let mut reads = 0;
    let mut delays = Vec::new();
    let outcomes: Vec<_> = crate::submit::batch_outcomes(&[1, 2], |item| {
        assert_eq!(*item, 1);
        observe_ledger(
            id,
            true,
            &prepared,
            Err(Error::SubmissionOutcomeUnknown(Box::new(Error::Transport))),
            || {
                reads += 1;
                Ok(prepared.clone())
            },
            |delay| delays.push(delay.as_secs()),
        )
    })
    .collect();
    assert_eq!(reads, 4);
    assert_eq!(delays, [3, 6, 9]);
    assert_eq!(outcomes.len(), 1);
    let error = outcomes[0].1.as_ref().unwrap_err();
    let Error::SubmissionUnconfirmed {
        submission, source, ..
    } = error
    else {
        panic!("expected an unconfirmed submission")
    };
    assert_eq!(submission, id);
    assert!(matches!(
        source.as_deref(),
        Some(Error::SubmissionOutcomeUnknown(_))
    ));
    assert!(error.to_string().contains("Do not resubmit"));
}

pub fn reconcile_run(
    client: &Client,
    submission: &str,
    project: &str,
    run: &str,
    health: &Value,
) -> Result<Value, Error> {
    let current = execute(client, &plan(Command::Show { submission })?, health)?;
    if current["project"] != project || current["run_id"] != run {
        return Err(Error::Response);
    }
    observe_operation(client, Command::Reconcile { submission }, &current, health)
}

pub fn execute(client: &Client, plan: &Plan, health: &Value) -> Result<Value, Error> {
    session::validate_health(health)?;
    let creates = matches!(plan.expected, Expected::Creation { .. });
    let capability = if matches!(plan.expected, Expected::Tracking { .. }) {
        "native-tracking-status.v1"
    } else if plan.path.ends_with("/sync")
        || matches!(plan.expected, Expected::Synchronization { .. })
        || matches!(plan.expected, Expected::Diagnostic(_))
    {
        "native-cloud-sync.v1"
    } else if plan.path.ends_with("/history") {
        "native-metric-history.v1"
    } else if matches!(plan.expected, Expected::Retry { .. }) {
        "native-attempt-retry.v1"
    } else if plan.path.ends_with("/cancel") {
        "native-cancellation.v1"
    } else if creates {
        "native-run-creation.v1"
    } else if plan.checkpoint || matches!(plan.expected, Expected::Checkpoints { .. }) {
        "native-checkpoints.v1"
    } else if plan.refreshes {
        "native-worker-observation.v1"
    } else {
        "native-submissions.v1"
    };
    let scheduler_refresh = plan.path.ends_with("/refresh")
        && session::offers(health, "native-scheduler-observation.v1");
    let checkpoint_read = matches!(plan.expected, Expected::Checkpoints { .. })
        && session::offers(health, "checkpoint-record-read.v1");
    if !(session::offers(health, capability) || scheduler_refresh || checkpoint_read)
        || plan.executes && health["scheduler_mutations"] != true
    {
        return Err(Error::Observation(
            "daemon has not enabled this native submission operation; no request sent",
        ));
    }
    if leaves_attempt(plan) && !session::offers(health, RUN_CENTRIC) {
        return Err(Error::Observation(
            "this server cannot choose the Attempt; name it with --attempt or its attempt_id; no request sent",
        ));
    }
    client
        .send(
            plan.path(),
            plan.body(),
            Some(std::time::Duration::from_secs(150)),
        )
        .and_then(|value| response(plan, value))
        .map_err(|error| {
            if plan.is_mutation()
                && !plan.refreshes
                && matches!(error, Error::Transport | Error::Response)
            {
                if creates {
                    Error::RunCreationOutcomeUnknown(Box::new(error))
                } else {
                    Error::SubmissionOutcomeUnknown(Box::new(error))
                }
            } else {
                error
            }
        })
}

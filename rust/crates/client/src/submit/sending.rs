//! Send once, follow the job and describe its outcome.
use super::*;

/// The one request that can start a job. Repeating it is safe: the server claims an
/// Action once, and refuses or answers from the record after that.
pub(super) fn dispatch(client: &Client, id: &str, health: &Value) -> Result<Value, Error> {
    for attempt in 0..4u64 {
        let current = show(client, id, health)?;
        if current["next_action"] == "REPREPARE" {
            return Err(Error::Submit(format!(
                "the prepared Submission {id} expired or was blocked, and nothing was submitted; \
                 see `ml-exp run renew --help`"
            )));
        }
        if !unsent(&current["status"]) || submissions::dispatch_phase(&current).is_some() {
            return Ok(current);
        }
        let confirmation = current["confirmation"]
            .as_str()
            .ok_or(Error::Response)?
            .to_owned();
        match submissions::observe_operation(
            client,
            submissions::Command::Execute {
                submission: id,
                confirmation: &confirmation,
                reason: REASON,
            },
            &current,
            health,
        ) {
            Ok(done) => return Ok(done),
            Err(Error::Http(ref failure))
                if failure.status == 503
                    && failure.error_code == "SUBMISSION_BUSY"
                    && attempt < 3 =>
            {
                std::thread::sleep(std::time::Duration::from_secs((attempt + 1) * 3));
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    show(client, id, health)
}

/// A reply was lost after the claim: find out what happened to the original job.
pub(super) fn observe(
    client: &Client,
    id: &str,
    current: Value,
    health: &Value,
) -> Result<Value, Error> {
    if submissions::dispatch_phase(&current).is_some() {
        return Ok(current);
    }
    if matches!(
        current["status"].as_str(),
        Some("EXECUTING" | "RECONCILE_REQUIRED")
    ) {
        submissions::observe_operation(
            client,
            submissions::Command::Reconcile { submission: id },
            &current,
            health,
        )
    } else {
        Ok(current)
    }
}

pub(super) fn ledger_consistent(action: &Value, current: &Value) -> bool {
    let (Some(previous), Some(prior_status), Some(observed), Some(status)) = (
        action["execution"]["revision"].as_u64(),
        action["status"].as_str(),
        current["execution"]["revision"].as_u64(),
        current["status"].as_str(),
    ) else {
        return false;
    };
    action["execution"]["status"] == prior_status
        && !submissions::ledger_conflict(previous, prior_status, observed, status)
}

pub(super) fn original_action<'a>(spec: &Spec, plan: &Plan, view: &'a Value) -> Option<&'a str> {
    let belongs = |row: &Value| {
        row["project"] == spec.project
            && row["run_id"] == plan.run_id
            && row["attempt_id"] == "attempt-001"
    };
    let action = &view["submission"];
    action["submission_id"].as_str().filter(|id| {
        ml_exp_core::operations::validate_action_id(id).is_ok()
            && view["preparation_id"] == plan.preparation_id
            && view["status"] == "READY"
            && view["abandoned"] != true
            && view["cancelled"] != true
            && belongs(view)
            && belongs(action)
    })
}

/// Use the original preparation's action for a read-only ledger check.
pub(super) fn recover_action(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    health: &Value,
    view: &Value,
    latest: Option<&Value>,
    cause: Error,
) -> Result<delivery::PreparationResult, Error> {
    let action = &view["submission"];
    let Some(id) = original_action(spec, plan, view) else {
        return Err(Error::SubmissionOutcomeUnknown(Box::new(cause)));
    };
    let (detail, source) = match show(client, id, health) {
        Ok(current)
            if !ledger_consistent(action, &current)
                || latest.is_some_and(|poll| !ledger_consistent(poll, &current)) =>
        {
            (
                format!("{cause}. Invalid ledger revision or ledger revision conflict"),
                cause,
            )
        }
        Ok(current)
            if current["project"] == spec.project
                && current["run_id"] == plan.run_id
                && current["attempt_id"] == "attempt-001"
                && current["status"] == "VERIFIED"
                && submissions::dispatch_phase(&current).is_none() =>
        {
            return Ok(delivery::PreparationResult::Confirmed(current));
        }
        Ok(_) => (
            format!("{cause}. No matching verified ledger record"),
            cause,
        ),
        Err(error) => (
            format!("{cause}. Ledger lookup failed ({error})"),
            if cause.http().is_some() { cause } else { error },
        ),
    };
    Err(Error::SubmissionUnconfirmed {
        submission: id.to_owned(),
        detail,
        source: Some(Box::new(source)),
    })
}

/// Stop before dispatching another Run when the previous submission cannot be confirmed.
pub fn batch_outcomes<T>(
    items: &[T],
    mut dispatch: impl FnMut(&T) -> Result<Value, Error>,
) -> impl Iterator<Item = (&T, Result<Value, Error>)> {
    items.iter().scan(false, move |stopped, item| {
        if *stopped {
            return None;
        }
        let outcome = dispatch(item);
        *stopped = matches!(
            outcome,
            Err(Error::SubmissionUnconfirmed { .. } | Error::SubmissionOutcomeUnknown(_))
        );
        Some((item, outcome))
    })
}

/// Send once and say truthfully what is known afterwards. A lost reply says nothing about
/// whether the claim happened, so the server's record decides: EXECUTING or later goes on
/// to reconcile. PREPARED may still be delivering files before the claim.
pub(super) fn send(client: &Client, id: &str, health: &Value) -> Result<Value, Error> {
    let current = match dispatch(client, id, health) {
        Ok(current) => current,
        Err(Error::SubmissionOutcomeUnknown(_)) => show(client, id, health)?,
        Err(error) => return Err(error),
    };
    if unsent(&current["status"]) && submissions::dispatch_phase(&current).is_none() {
        return Err(Error::Submit(format!(
            "The server record shows no job has been sent yet. {id} is still {}. \
             Delivery may still be in progress. Recheck this run before resubmitting.",
            current["status"].as_str().unwrap_or("unsent")
        )));
    }
    observe(client, id, current, health)
}

/// Whether the outcome of a send is still open. The server finishes a dispatch that it
/// accepted by itself, so there is nothing to find out about that one.
pub(super) fn unlearned(current: &Value) -> bool {
    current["status"] != "VERIFIED" && submissions::dispatch_phase(current).is_none()
}

/// The scheduler's state, normalized, from either kind of backend.
pub fn job_state(submission: &Value) -> Option<&str> {
    submission
        .pointer("/cloud_observation/observation/state")
        .or_else(|| submission.pointer("/execution/result/observation/status/state"))
        .and_then(Value::as_str)
}

pub(super) fn finished(state: &str) -> bool {
    matches!(
        state,
        "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
    )
}

pub(super) fn over(submission: &Value) -> bool {
    job_state(submission).is_some_and(finished)
}

/// The backend's own words when it gives them, such as PAI's `EnvPreparing`.
pub(super) fn describe(submission: &Value) -> Option<String> {
    let state = job_state(submission)?;
    let cloud_obs = &submission["cloud_observation"]["observation"];
    let slurm_obs = submission
        .pointer("/execution/result/observation/status")
        .unwrap_or(&Value::Null);
    let own = cloud_obs["provider_state"]
        .as_str()
        .or_else(|| slurm_obs["raw_state"].as_str())
        .filter(|own| !own.eq_ignore_ascii_case(state));
    let pos_tag = cloud_obs
        .pointer("/queue/position")
        .and_then(Value::as_u64)
        .map(|p| format!("pos {p}"))
        .or_else(|| {
            let p = slurm_obs
                .pointer("/queue/position")
                .and_then(Value::as_u64)?;
            match slurm_obs
                .pointer("/queue/pending_total")
                .and_then(Value::as_u64)
            {
                Some(t) => Some(format!("pos {p}/{t}")),
                None => Some(format!("pos {p}")),
            }
        });
    let mut line = match (own, pos_tag) {
        (Some(own), Some(pt)) => format!("[job] {state} ({own}, {pt})"),
        (Some(own), None) => format!("[job] {state} ({own})"),
        (None, Some(pt)) => format!("[job] {state} ({pt})"),
        (None, None) => format!("[job] {state}"),
    };
    let reason = cloud_obs["queue"]["reason"]
        .as_str()
        .or_else(|| slurm_obs.pointer("/queue/reason").and_then(Value::as_str))
        .or_else(|| slurm_obs["reason"].as_str());
    if let Some(reason) = reason {
        line.push_str(&format!(": {reason}"));
    }
    Some(line)
}

/// A provider read for a cloud job, which is what brings its view up to date. Slurm's
/// view comes from background polling, and only `GET` overlays it.
pub(super) fn refreshed(
    client: &Client,
    id: &str,
    current: Value,
    health: &Value,
) -> Result<Value, Error> {
    if current.get("cloud_observation").is_none() {
        return show(client, id, health);
    }
    submissions::plan(submissions::Command::Refresh { submission: id })
        .and_then(|plan| submissions::execute(client, &plan, health))?;
    show(client, id, health)
}

/// Whether the view carries state newer than the moment of submission.
pub(super) fn reporting(submission: &Value) -> bool {
    submission.get("cloud_observation").is_some()
        || submission.get("native_scheduler_observation").is_some()
}

/// Read-only. Stopping here, for any reason, leaves the job running. A long job is only
/// ever watched longer: time alone is not a reason to stop, only having nothing to read.
pub(super) fn follow(
    client: &Client,
    id: &str,
    current: Value,
    health: &Value,
    hooks: &mut Hooks<'_>,
) -> Value {
    (hooks.progress)("Ctrl-C stops watching; the job keeps running");
    let mut latest = current;
    let mut last = String::new();
    let mut failures = 0;
    let started = Instant::now();
    let mut changed = Instant::now();
    loop {
        // A cloud read that failed keeps the old state beside a diagnostic.
        let read = refreshed(client, id, latest.clone(), health).and_then(|value| {
            if value["cloud_observation"]["diagnostic"].is_null() {
                Ok(value)
            } else {
                Err(Error::Observation("the provider read failed"))
            }
        });
        match read {
            Ok(value) => {
                failures = 0;
                latest = value;
                if let Some(line) = describe(&latest).filter(|line| *line != last) {
                    (hooks.progress)(&line);
                    last = line;
                    changed = Instant::now();
                }
                if over(&latest) {
                    return latest;
                }
                if changed.elapsed() >= hooks.silence {
                    let why = if !reporting(&latest) {
                        Some(
                            "this server is not reporting the job's state, so it may have \
                             ended. Its background polling may be off",
                        )
                    } else {
                        None
                    };
                    if let Some(why) = why {
                        (hooks.progress)(&format!("stopped watching: {why}"));
                        latest["watching_stopped"] = json!(true);
                        return latest;
                    }
                }
            }
            Err(_) if failures < READ_FAILURES => failures += 1,
            Err(_) => {
                (hooks.progress)(
                    "stopped watching: the status cannot be read. The job keeps running",
                );
                latest["watching_stopped"] = json!(true);
                return latest;
            }
        }
        let is_agent = latest
            .pointer("/cloud_observation/observation/job_id")
            .or_else(|| latest.pointer("/cloud_observation/handle/job_id"))
            .and_then(Value::as_str)
            .is_some_and(|j| j.starts_with(ml_exp_core::cloud::agent::AGENT_JOB_ID_PREFIX));
        let elapsed = started.elapsed();
        let step = if is_agent {
            if elapsed < Duration::from_secs(60) {
                Duration::from_secs(2)
            } else {
                Duration::from_secs(5)
            }
        } else if elapsed < Duration::from_secs(30) {
            Duration::from_secs(3)
        } else if elapsed < Duration::from_secs(180) {
            Duration::from_secs(5)
        } else {
            hooks.follow_poll
        };
        std::thread::sleep(step.min(hooks.follow_poll));
    }
}

/// PAI names no preempted state: a reclaimed job reads as FAILED or CANCELLED. So say
/// so only where it can be true: not a job stopped by request, nor one the provider says
/// had no idle resources. `UseOversoldResource` decides when the provider reports it.
pub(super) fn idle_note(allocation: Option<&str>, provider: &Value) -> Option<&'static str> {
    if provider["provider_state"] == "Stopped" {
        return None;
    }
    match provider["used_idle"].as_bool() {
        Some(false) => None,
        Some(true) => Some(
            "This job ran on idle resources. PAI does not report a preemption as such, so it \
             may have been reclaimed rather than have failed: see the reason below",
        ),
        None => allocation.filter(|name| *name != "guaranteed").map(|_| {
            "This job could use idle resources. PAI does not report a preemption as such, so \
             it may have been reclaimed rather than have failed: see the reason below"
        }),
    }
}

/// What the backend says went wrong, when a job ended without success.
pub(super) fn explain_failure(
    client: &Client,
    project: &str,
    run: &str,
    allocation: Option<&str>,
    hooks: &mut Hooks<'_>,
) {
    let selection = observation::Selection {
        project: Some(project),
        run: Some(run),
        attempt: None,
    };
    if let Ok(value) = read::provider_diagnostics(client, None, selection, 40) {
        if let Some(note) = idle_note(allocation, &value["provider"]) {
            (hooks.progress)(note);
        }
        (hooks.progress)(&presentation::provider_diagnostics(&value));
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn watch(
    client: &Client,
    project: &str,
    run: &str,
    id: &str,
    allocation: Option<&str>,
    current: Value,
    health: &Value,
    hooks: &mut Hooks<'_>,
) -> Value {
    let mut current = current;
    let mut previous = None;
    let start = Instant::now();
    let mut failures = 0;
    while let Some(phase) = submissions::dispatch_phase(&current) {
        if previous != Some(phase) {
            (hooks.progress)(phase.label());
            previous = Some(phase);
        }
        if !hooks.follow {
            return current;
        }
        if start.elapsed() >= hooks.deadline || failures >= READ_FAILURES {
            current["watching_stopped"] = json!(true);
            return current;
        }
        std::thread::sleep(hooks.poll);
        match show(client, id, health) {
            Ok(next)
                if next["project"] == project
                    && next["run_id"] == run
                    && next["attempt_id"] == current["attempt_id"] =>
            {
                current = next;
                failures = 0;
            }
            _ => failures += 1,
        }
    }
    if !hooks.follow || current["status"] != "VERIFIED" {
        return current;
    }
    let latest = follow(client, id, current, health, hooks);
    if over(&latest) && job_state(&latest) != Some("SUCCEEDED") {
        explain_failure(client, project, run, allocation, hooks);
    }
    latest
}

pub(super) fn outcome(
    spec: &Spec,
    identity: (&str, &str),
    state: &Path,
    submission: &Value,
    existing: bool,
) -> Value {
    let (run_id, preparation_id) = identity;
    let id = submission["submission_id"].as_str().unwrap_or_default();
    let state = state.display();
    let mut result = json!({
        "project": spec.project,
        "run_id": run_id,
        "preparation_id": preparation_id,
        "submission_id": id,
        "status": submission["status"],
        "job_state": job_state(submission),
        "job_over": over(submission),
        "watching_stopped": submission["watching_stopped"] == true,
        "already_submitted": existing,
        "state_file": state.to_string(),
        "next": ["ml-exp status", "ml-exp logs", "ml-exp results"],
    });
    describe_dispatch(submission, &mut result);
    result
}

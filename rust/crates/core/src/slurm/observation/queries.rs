//! Bind scheduler rows to one owned job.
use super::*;

/// Same reducer with a submission-marker check in every accepted row. Query
/// failures preserve previous evidence; no missing row proves scheduler absence.
pub fn observe_owned_status(
    scope: &JobScope,
    token: &str,
    previous: Option<&JobStatus>,
    accounting: Query<'_>,
    queue: Query<'_>,
    observed_at: Option<&str>,
) -> Result<StatusObservation, Error> {
    submission_marker(token).map_err(|_| Error::Ownership)?;
    // Some clusters disable accounting Comment retention. A structurally exact
    // row with an empty Comment is not ownership proof. In that one case the
    // queue must independently prove BOTH ownership and state in its own row;
    // no accounting field is spliced into that observation.
    let accounting = match accounting {
        Query::Success(text) if accounting_omits_ownership(text, scope) => {
            let mut value = observe_with(
                scope,
                previous,
                Query::NotRequested,
                queue,
                observed_at,
                &|text, scope, source, at| parse_owned_job_status(text, scope, token, source, at),
            )?;
            if value.diagnostic == Some(Diagnostic::NoEvidence) {
                value.diagnostic = Some(Diagnostic::OwnershipNotRecorded);
            }
            return Ok(value);
        }
        other => other,
    };
    observe_with(
        scope,
        previous,
        accounting,
        queue,
        observed_at,
        &|text, scope, source, at| parse_owned_job_status(text, scope, token, source, at),
    )
}

pub(super) fn accounting_omits_ownership(text: &str, scope: &JobScope) -> bool {
    if text.len() > MAX_OUTPUT {
        return false;
    }
    let rows: Vec<_> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let [line] = rows.as_slice() else {
        return false;
    };
    let Ok(row) = fields(line, 7) else {
        return false;
    };
    row[2].is_empty()
        && parse_job_status(
            &row[..2]
                .iter()
                .chain(row[3..].iter())
                .copied()
                .collect::<Vec<_>>()
                .join("|"),
            scope,
            StatusSource::Sacct,
            None,
        )
        .is_ok_and(|value| value.is_some())
}

/// Some Slurm installations discard Comment but retain the full sbatch
/// invocation. Accept only the exact command emitted by our helper, together
/// with a terminal status in that same accounting row. Never expose SubmitLine.
pub fn parse_owned_terminal_accounting(
    output: &str,
    scope: &JobScope,
    token: &str,
    sbatch: &str,
    observed_at: &str,
) -> Result<JobStatus, Error> {
    if output.len() > MAX_OUTPUT || output.lines().count() != 1 {
        return Err(Error::Ambiguous);
    }
    let row = fields(output.lines().next().ok_or(Error::Ambiguous)?, 8)?;
    let marker = submission_marker(token).map_err(|_| Error::Ownership)?;
    let expected = format!(
        "{sbatch} --parsable --job-name={} --comment={marker}",
        scope.scheduler_name
    );
    if !row[2].is_empty() || row[7] != expected {
        return Err(Error::Ownership);
    }
    let projected = [row[0], row[1], row[3], row[4], row[5], row[6]].join("|");
    parse_job_status(&projected, scope, StatusSource::Sacct, Some(observed_at))?
        .filter(|status| status.state.is_terminal())
        .ok_or(Error::Evidence("terminal accounting status"))
}

/// Controller observations are useful when accounting does not retain Comment,
/// including just-ended jobs no longer visible in squeue. Every required field
/// comes from one exact controller row; a separate identity lookup is forbidden.
pub fn parse_owned_control_status(
    output: &str,
    scope: &JobScope,
    token: &str,
    observed_at: Option<&str>,
) -> Result<Option<JobStatus>, Error> {
    if output.len() > MAX_OUTPUT {
        return Err(Error::Evidence("controller size"));
    }
    let rows: Vec<_> = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let [line] = rows.as_slice() else {
        return if rows.is_empty() {
            Ok(None)
        } else {
            Err(Error::Ambiguous)
        };
    };
    let required = [
        "JobId",
        "JobName",
        "Comment",
        "Partition",
        "JobState",
        "RunTime",
        "ExitCode",
        "Reason",
    ];
    let mut values = BTreeMap::new();
    for item in line.split_whitespace() {
        if let Some((key, value)) = item.split_once('=') {
            if required.contains(&key) && values.insert(key, value).is_some() {
                return Err(Error::Ambiguous);
            }
        }
    }
    let row = required
        .iter()
        .map(|key| {
            values
                .get(key)
                .copied()
                .ok_or(Error::Evidence("controller field"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if row.iter().any(|value| value.contains('|')) {
        return Err(Error::Evidence("controller field"));
    }
    parse_owned_job_status(
        &row.join("|"),
        scope,
        token,
        StatusSource::Scontrol,
        observed_at,
    )
}

pub(super) type StatusParser<'a> =
    dyn Fn(&str, &JobScope, StatusSource, Option<&str>) -> Result<Option<JobStatus>, Error> + 'a;

pub(super) fn observe_with(
    scope: &JobScope,
    previous: Option<&JobStatus>,
    accounting: Query<'_>,
    queue: Query<'_>,
    observed_at: Option<&str>,
    parse: &StatusParser<'_>,
) -> Result<StatusObservation, Error> {
    scope.validate()?;
    if observed_at.is_some_and(|v| !printable(v, 64)) {
        return Err(Error::Evidence("observation timestamp"));
    }
    if previous.is_some_and(|status| !status.matches_scope(scope)) {
        return Err(Error::Identity("previous status scope"));
    }
    let retain = |diagnostic| StatusObservation {
        status: previous
            .cloned()
            .unwrap_or_else(|| JobStatus::unknown(scope)),
        checked_at: observed_at.map(str::to_owned),
        diagnostic: Some(diagnostic),
        retained_previous: previous.is_some(),
    };
    let mut status = match accounting {
        Query::Failed => return Ok(retain(Diagnostic::QueryUnavailable)),
        Query::Success(text) => match parse(text, scope, StatusSource::Sacct, observed_at) {
            Ok(Some(status)) => status,
            Err(_) => return Ok(retain(Diagnostic::MalformedOrForeignEvidence)),
            Ok(None) => return observe_queue(scope, previous, queue, observed_at, parse),
        },
        Query::NotRequested => return observe_queue(scope, previous, queue, observed_at, parse),
    };
    if previous.is_some_and(|prior| !prior.state.allows(status.state)) {
        return Ok(retain(Diagnostic::RegressiveState));
    }
    let mut diagnostic = None;
    if status.state == RunState::Queued {
        let mut detail = QueueDetail {
            source: "slurm-squeue".into(),
            availability: Availability::NotObserved,
            reason: None,
            position: None,
            pending_total: None,
        };
        match queue {
            Query::Failed => {
                detail.availability = Availability::Unavailable;
                diagnostic = Some(Diagnostic::QueueUnavailable);
            }
            Query::NotRequested => diagnostic = Some(Diagnostic::QueueNotObserved),
            Query::Success(text) => match parse(text, scope, StatusSource::Squeue, observed_at) {
                Ok(Some(other)) if other.state == RunState::Queued => {
                    status.reason = other.reason;
                    detail.reason = status.reason.clone();
                    detail.availability = Availability::Observed;
                }
                Ok(_) => diagnostic = Some(Diagnostic::QueueNotObserved),
                Err(_) => diagnostic = Some(Diagnostic::MalformedOrForeignEvidence),
            },
        }
        status.queue = Some(detail);
    }
    Ok(StatusObservation {
        status,
        checked_at: observed_at.map(str::to_owned),
        diagnostic,
        retained_previous: false,
    })
}

pub(super) fn observe_queue(
    scope: &JobScope,
    previous: Option<&JobStatus>,
    queue: Query<'_>,
    observed_at: Option<&str>,
    parse: &StatusParser<'_>,
) -> Result<StatusObservation, Error> {
    let result = match queue {
        Query::Success(text) => parse(text, scope, StatusSource::Squeue, observed_at),
        Query::Failed => Err(Error::Unavailable),
        Query::NotRequested => Ok(None),
    };
    let (status, diagnostic, retained_previous) = match result {
        Ok(Some(status)) if previous.is_some_and(|prior| !prior.state.allows(status.state)) => (
            previous.unwrap().clone(),
            Some(Diagnostic::RegressiveState),
            true,
        ),
        Ok(Some(status)) => (status, None, false),
        other => (
            previous
                .cloned()
                .unwrap_or_else(|| JobStatus::unknown(scope)),
            Some(match other {
                Err(Error::Unavailable) => Diagnostic::QueryUnavailable,
                Err(_) => Diagnostic::MalformedOrForeignEvidence,
                _ => Diagnostic::NoEvidence,
            }),
            previous.is_some(),
        ),
    };
    Ok(StatusObservation {
        status,
        checked_at: observed_at.map(str::to_owned),
        diagnostic,
        retained_previous,
    })
}

/// Compute 1-based queue position and total visible pending entries from
/// `squeue -p <partition> -t PENDING -h -S '-p,i' -o '%i'`.
pub fn parse_partition_queue_position(output: &str, job_id: &JobId) -> Option<(u64, u64)> {
    if output.len() > MAX_OUTPUT {
        return None;
    }
    let target = job_id.as_str();
    let mut total = 0u64;
    let mut found_pos = None;
    for raw in output.lines() {
        let id = raw.trim();
        if id.is_empty() {
            continue;
        }
        if !id.as_bytes().first().is_some_and(u8::is_ascii_digit)
            || id.len() > 256
            || !id
                .bytes()
                .all(|c| c.is_ascii_digit() || b"_[],-%:".contains(&c))
        {
            return None;
        }
        total = total.saturating_add(1);
        if found_pos.is_none() && id == target {
            found_pos = Some(total);
        }
    }
    found_pos.map(|pos| (pos, total))
}

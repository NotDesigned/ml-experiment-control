//! What Docker says about a job's container, and its removal.
use super::*;

/// Only Docker's own answer proves that a container is gone. A daemon that restarts, or a
/// client that could not start, says nothing about it.
fn says_absent(outcome: &process::Outcome) -> bool {
    let answer = String::from_utf8_lossy(&outcome.stderr.bytes).to_lowercase();
    outcome.spawned && (answer.contains("no such container") || answer.contains("no such object"))
}

pub(super) fn inspect_container(
    cfg: &DriverConfig,
    container_name: &str,
    cancelled: &AtomicBool,
) -> io::Result<Option<ContainerInspect>> {
    let format = format!(
        "{{{{.State.Status}}}}|{{{{.State.ExitCode}}}}|{{{{.State.OOMKilled}}}}|{{{{.State.StartedAt}}}}|{{{{.State.FinishedAt}}}}|{{{{index .Config.Labels \"{LABEL_JOB_ID}\"}}}}|{{{{index .Config.Labels \"{LABEL_JOB_NAME}\"}}}}|{{{{index .Config.Labels \"{LABEL_COMMENT}\"}}}}|{{{{index .Config.Labels \"{LABEL_PARTITION}\"}}}}"
    );
    let args = vec![
        "inspect".into(),
        "--type".into(),
        "container".into(),
        "--format".into(),
        format,
        container_name.into(),
    ];
    let outcome = run_tool(
        &cfg.docker_program,
        &args,
        &cfg.state_root,
        Duration::from_secs(10),
        cancelled,
    )?;
    if outcome.timed_out || outcome.cancelled {
        return Err(io::Error::other("docker inspect timed out"));
    }
    if outcome.exit_code != Some(0) {
        return if says_absent(&outcome) {
            Ok(None)
        } else {
            Err(io::Error::other("docker inspect failed"))
        };
    }
    let text = String::from_utf8(outcome.stdout.bytes)
        .map_err(|_| io::Error::other("invalid docker inspect output"))?;
    let parts: Vec<&str> = text.trim_end_matches(['\r', '\n']).split('|').collect();
    if parts.len() != 9 {
        return Err(io::Error::other("malformed docker inspect fields"));
    }
    let exit_code = parts[1]
        .parse::<i32>()
        .map_err(|_| io::Error::other("invalid container exit code"))?;
    let oom_killed = parts[2] == "true";
    Ok(Some(ContainerInspect {
        status: parts[0].to_owned(),
        exit_code,
        oom_killed,
        started_at: parts[3].to_owned(),
        finished_at: parts[4].to_owned(),
        label_job_id: parts[5].to_owned(),
        label_job_name: parts[6].to_owned(),
        label_comment: parts[7].to_owned(),
        label_partition: parts[8].to_owned(),
    }))
}

pub(super) fn owns(record: &JobRecord, inspected: &ContainerInspect) -> bool {
    inspected.label_job_id == record.job_id
        && inspected.label_job_name == record.job_name
        && inspected.label_comment == record.comment
        && inspected.label_partition == record.partition
}

/// Whether the container is gone afterwards. Without `force` Docker refuses a running one.
fn remove(cfg: &DriverConfig, name: &str, force: bool, cancelled: &AtomicBool) -> bool {
    let mut args = vec!["rm".to_owned()];
    if force {
        args.push("--force".into());
    }
    args.push(name.into());
    run_tool(
        &cfg.docker_program,
        &args,
        &cfg.state_root,
        Duration::from_secs(5),
        cancelled,
    )
    .is_ok_and(|outcome| {
        !outcome.timed_out
            && !outcome.cancelled
            && (outcome.exit_code == Some(0) || says_absent(&outcome))
    })
}

/// What a `docker run` that reported no success left behind.
pub(super) enum Left {
    /// The job runs, or has run, so it is watched like any other.
    Started,
    Nothing,
    Unknown,
}

pub(super) fn after_failed_run(
    cfg: &DriverConfig,
    record: &JobRecord,
    outcome: &process::Outcome,
) -> Left {
    // Asked even when this helper is being stopped: the job depends on the answer.
    let asked = AtomicBool::new(false);
    let answered = !outcome.timed_out && !outcome.cancelled;
    match inspect_container(cfg, &record.container_name, &asked) {
        Ok(Some(found)) if owns(record, &found) => {
            if found.status != "created" {
                Left::Started
            } else if remove(cfg, &record.container_name, true, &asked) {
                Left::Nothing
            } else {
                Left::Unknown
            }
        }
        // One that appears after this can never start, because the client that would have
        // started it is gone.
        Ok(None) => Left::Nothing,
        Ok(Some(_)) if answered => Left::Nothing,
        _ => Left::Unknown,
    }
}

const DAY: i64 = 86_400;

/// A finished container keeps its writable layer on the host's disk. Its log can be the only
/// evidence of a failed start, so it stays three days. Containers older than two weeks, such
/// as those from before this cleanup, are left to the operator.
pub(super) fn remove_old_containers(cfg: &DriverConfig, state: &mut State, cancelled: &AtomicBool) {
    let now = OffsetDateTime::now_utc().unix_timestamp();
    // Two for each new job keep up, and do not hold up its start.
    let old = state
        .jobs
        .values_mut()
        .filter(|job| {
            job.terminal.is_some()
                && job.container_id.is_some()
                && parse_rfc3339_secs(&job.created_at)
                    .is_some_and(|created| (3 * DAY..14 * DAY).contains(&(now - created)))
        })
        .take(2);
    for job in old {
        if remove(cfg, &job.container_name, false, cancelled) {
            job.container_id = None;
        }
    }
}

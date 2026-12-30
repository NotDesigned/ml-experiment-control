//! Find a Run by name and cancel by name.
use super::*;

pub(super) fn describe_dispatch(submission: &Value, result: &mut Value) {
    if let Some(phase) = submissions::dispatch_phase(submission) {
        result["status"] = json!("SUBMITTING");
        result["dispatch_phase"] = json!(phase);
        result["next"] = json!([format!(
            "ml-exp status {}/{}",
            result["project"].as_str().unwrap_or_default(),
            result["run_id"].as_str().unwrap_or_default()
        )]);
    }
    if let Some(failure) = submission.get("delivery_failure") {
        result["delivery_failure"] = failure.clone();
    }
}

/// Why this command should not read as a success, even though its output is complete.
pub fn failure(value: &Value) -> Option<String> {
    if let Some(runs) = value["runs"].as_array() {
        return runs.iter().find_map(failure);
    }
    if let Ok(reason) = serde_json::from_value::<ml_exp_core::slurm::delivery::DeliveryFailure>(
        value["delivery_failure"].clone(),
    ) {
        // Only a new submit is armed, and only its outcome names a preparation.
        if reason.may_pass() && value["preparation_id"].is_string() {
            return Some(format!(
                "{}. The server may deliver it again and start the job later; \
                 `ml-exp cancel {}` stops that",
                reason.detail(),
                value["run_id"].as_str().unwrap_or("RUN")
            ));
        }
        return Some(reason.detail().into());
    }
    if value["status"] == "SUBMITTING"
        && value["watching_stopped"] != true
        && value["dispatch_phase"].is_string()
    {
        return None;
    }
    if value["job_over"] == true {
        return value["job_state"]
            .as_str()
            .filter(|state| *state != "SUCCEEDED")
            .map(|state| format!("the job ended {state}"));
    }
    if value["status"] != "VERIFIED" {
        return Some("the job is not confirmed yet; `ml-exp status` shows it".into());
    }
    (value["watching_stopped"] == true)
        .then(|| "stopped watching before the job ended; `ml-exp status` shows it".into())
}

/// Parse `[project/]run` and validate against any explicit `--project` flag.
pub fn split_project_run<'a>(
    explicit_project: Option<&'a str>,
    raw_run: &'a str,
) -> Result<(Option<&'a str>, &'a str), Error> {
    if let Some((proj, run)) = raw_run.split_once('/') {
        if proj.is_empty() || run.is_empty() || run.contains('/') {
            return Err(Error::Submit(format!(
                "invalid Run reference `{raw_run}`; use RUN or PROJECT/RUN"
            )));
        }
        if let Some(exp) = explicit_project {
            if exp != proj {
                return Err(Error::Submit(format!(
                    "--project `{exp}` conflicts with `{proj}/{run}`"
                )));
            }
        }
        Ok((Some(proj), run))
    } else {
        Ok((explicit_project, raw_run))
    }
}

/// Historical results must never overwrite the current submission pointer.
pub fn result_submission(
    client: &Client,
    directory: &Path,
    project: Option<&str>,
    default_project: Option<&str>,
    raw: &str,
    attempt: Option<&str>,
) -> Result<Latest, Error> {
    let Some(id) = attempt else {
        return latest(&sync_run_directory(
            client,
            directory,
            project,
            default_project,
            raw,
        )?);
    };
    identity::validate_attempt(id).map_err(|_| {
        Error::Submit("use --attempt attempt-001 (or another exact Attempt ID)".into())
    })?;
    let (inline, run) = split_project_run(project, raw)?;
    let project = inline
        .or(default_project)
        .map(str::to_owned)
        .or_else(|| {
            run_directory(directory, None, run)
                .ok()
                .and_then(|p| latest(&p).ok())
                .map(|l| l.project)
        })
        .ok_or_else(|| Error::Submit("specify PROJECT/RUN with --attempt".into()))?;
    let doc = client.get(&format!(
        "/api/experiments/{}/{}/submissions?attempt={id}",
        observation::segment(&project)?,
        observation::segment(run)?
    ))?;
    let action = doc["submissions"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|r| r["attempt_id"] == id && r["project"] == project && r["run_id"] == run)
        })
        .and_then(|r| r["submission_id"].as_str())
        .ok_or_else(|| Error::Submit(format!("no submission for {project}/{run}/{id}")))?;
    Ok(Latest {
        project,
        run_id: run.into(),
        submission_id: Some(action.into()),
        unsettled: false,
    })
}

/// Resolve a named Run (`RUN` or `PROJECT/RUN`) to its local record directory,
/// refreshing or populating from the server (`/api/experiments/{project}/{run}/submissions`)
/// so Runs created in another session or via auto-retry/continuation always work.
pub fn sync_run_directory(
    client: &Client,
    directory: &Path,
    explicit_project: Option<&str>,
    default_project: Option<&str>,
    raw_run: &str,
) -> Result<PathBuf, Error> {
    match lookup_named(
        client,
        directory,
        explicit_project,
        default_project,
        raw_run,
    )? {
        NamedRun::Record(dir, _, _) => Ok(dir),
        NamedRun::Unsubmitted {
            project,
            run,
            local_dir,
        } => local_dir.ok_or_else(|| {
            Error::Submit(format!(
                "Run `{project}/{run}` has no submission yet and no local record"
            ))
        }),
    }
}

pub(super) enum NamedRun {
    Record(PathBuf, Latest, Option<String>),
    Unsubmitted {
        project: String,
        run: String,
        local_dir: Option<PathBuf>,
    },
}

struct ListedSubmission<'a> {
    id: &'a str,
    attempt: Option<&'a str>,
}

fn listed_submission<'a>(
    response: &'a Value,
    project: &str,
    run: &str,
) -> Result<Option<ListedSubmission<'a>>, Error> {
    let rows = response["submissions"].as_array().ok_or(Error::Response)?;
    let Some(row) = rows.last() else {
        // Only an explicitly identified empty list can lead to preparation cancellation.
        if response["project"] != project || response["run_id"] != run {
            return Err(Error::Response);
        }
        return Ok(None);
    };
    // A compact list can carry just the action ID. Reject conflicting identities.
    for source in [response, row] {
        match (source.get("project"), source.get("run_id")) {
            (None, None) => {}
            (Some(p), Some(r)) if p == project && r == run => {}
            _ => return Err(Error::Response),
        }
    }
    let id = row["submission_id"].as_str().ok_or(Error::Response)?;
    ml_exp_core::operations::validate_action_id(id).map_err(|_| Error::Response)?;
    let attempt = match row.get("attempt_id") {
        Some(value) => {
            let name = value.as_str().ok_or(Error::Response)?;
            identity::validate_attempt(name).map_err(|_| Error::Response)?;
            Some(name)
        }
        None => None,
    };
    Ok(Some(ListedSubmission { id, attempt }))
}

#[test]
fn compact_submission_lists_resolve_actions_but_cannot_authorize_empty_runs() {
    let id = "action-aaaaaaaaaaaaaaaa";
    let mut list = json!({"submissions":[{"submission_id":id}]});
    let found = listed_submission(&list, "demo", "train").unwrap().unwrap();
    assert_eq!(found.id, id);
    assert_eq!(found.attempt, None);
    list["project"] = json!("demo");
    list["run_id"] = json!("train");
    list["submissions"][0]["attempt_id"] = json!("attempt-002");
    let found = listed_submission(&list, "demo", "train").unwrap().unwrap();
    assert_eq!(found.attempt, Some("attempt-002"));
    assert!(listed_submission(&list, "other", "train").is_err());
    list["submissions"][0]["project"] = json!("demo");
    list["submissions"][0]["run_id"] = json!("other");
    assert!(listed_submission(&list, "demo", "train").is_err());
    list["submissions"] = json!([]);
    assert!(listed_submission(&list, "demo", "train").unwrap().is_none());
    assert!(listed_submission(&json!({"submissions":[]}), "demo", "train").is_err());
}

pub(super) fn lookup_named(
    client: &Client,
    directory: &Path,
    explicit_project: Option<&str>,
    default_project: Option<&str>,
    raw_run: &str,
) -> Result<NamedRun, Error> {
    let (inline_proj, run) = split_project_run(explicit_project, raw_run)?;
    identity::validate_id(run)
        .map_err(|_| Error::Submit(format!("{run} is not a valid Run name")))?;
    let local_dir = run_directory(directory, inline_proj.or(default_project), run).ok();
    let project = inline_proj
        .map(str::to_owned)
        .or_else(|| {
            local_dir
                .as_deref()
                .and_then(|d| latest(d).ok().map(|l| l.project))
        })
        .or_else(|| default_project.map(str::to_owned))
        .or_else(|| latest(directory).ok().map(|l| l.project))
        .ok_or_else(|| {
            Error::Submit(format!(
                "which Project holds `{run}`? Pass `{raw_run}` as PROJECT/RUN, set `project` in ml-exp.toml, or run `ml-exp config set --project P`"
            ))
        })?;
    identity::validate_id(&project)
        .map_err(|_| Error::Submit(format!("{project} is not a valid Project name")))?;

    let response = client.get(&format!(
        "/api/experiments/{}/{}/submissions",
        observation::segment(&project)?,
        observation::segment(run)?
    ));
    let resp = match response {
        Ok(doc) => doc,
        Err(err) => match local_dir {
            Some(dir) => {
                eprintln!("warning: submission lookup failed ({err}), using cached record");
                let record = latest(&dir)?;
                if record.project != project || record.run_id != run {
                    return Err(Error::Response);
                }
                return Ok(NamedRun::Record(dir, record, None));
            }
            None => return Err(err),
        },
    };
    if let Some(listed) = listed_submission(&resp, &project, run)? {
        let sub_id = listed.id;
        let own = run_records(records_root(directory), &project, run);
        // Finding a Submission does not tell this machine what became of its own send.
        let unsettled = latest(&own)
            .is_ok_and(|known| known.unsettled && known.submission_id.as_deref() == Some(sub_id));
        let rec = Latest {
            project: project.clone(),
            run_id: run.to_owned(),
            submission_id: Some(sub_id.to_owned()),
            unsettled,
        };
        let _ = ml_exp_io::create_private_dir(directory);
        if let Ok(bytes) = serde_json::to_vec(&rec) {
            if std::fs::create_dir_all(&own).is_ok() {
                let _ = ml_exp_io::write_atomic(&own.join(LATEST), &bytes, false);
            }
        }
        return Ok(NamedRun::Record(
            own,
            rec,
            listed.attempt.map(str::to_owned),
        ));
    }
    Ok(NamedRun::Unsubmitted {
        project,
        run: run.to_owned(),
        local_dir,
    })
}

pub fn cancel_named(
    client: &Client,
    directory: &Path,
    explicit_project: Option<&str>,
    default_project: Option<&str>,
    raw_run: &str,
    hooks: Hooks<'_>,
) -> Result<(String, Value), Error> {
    let (project, run) = match lookup_named(
        client,
        directory,
        explicit_project,
        default_project,
        raw_run,
    )? {
        NamedRun::Record(_, record, attempt) => {
            let value = retrying::cancel_record(client, &record, attempt.as_deref(), hooks)?;
            return Ok((record.run_id, value));
        }
        NamedRun::Unsubmitted { project, run, .. } => (project, run),
    };
    let health = client.health()?;
    if !crate::session::offers(&health, "native-preparation-cancel.v1") {
        return Err(Error::Submit(
            "server does not support cancelling a preparation before submission".into(),
        ));
    }
    let view = client.get(&format!(
        "/api/runs/{}/{}/preparation",
        observation::segment(&project)?,
        observation::segment(&run)?
    ))?;
    let id = cancellable_preparation(&view, &project, &run)?;
    if !(hooks.confirm)(&format!(
        "Cancel preparation for {project}/{run} before submission"
    ))? {
        return Err(Error::Observation("not cancelled; nothing was sent"));
    }
    let value = crate::preparations::post_with_busy_retry(
        client,
        &format!(
            "/api/projects/{}/experiment-preparations/{id}/cancel",
            observation::segment(&project)?
        ),
        &json!({"confirmation":format!("CANCEL {id}"), "run_id":run}),
    )?;
    if value["project"] != project
        || value["run_id"] != run
        || value["preparation_id"] != id
        || value["status"] != "CANCELLED"
        || value["scheduler_submitted"] != false
    {
        return Err(Error::Response);
    }
    Ok((run, value))
}

pub(super) fn cancellable_preparation<'a>(
    view: &'a Value,
    project: &str,
    run: &str,
) -> Result<&'a str, Error> {
    if view["project"] != project
        || view["run_id"] != run
        || view.get("submission") != Some(&Value::Null)
        || !view["attempt_id"].is_null()
        || view["scheduler_submitted"] != false
        || !(matches!(view["status"].as_str(), Some("PREPARED" | "PREPARING"))
            || view["status"] == "ABANDONED" && view["cancelled"] == true)
    {
        return Err(Error::Submit(
            "no pending preparation for this Run, check ml-exp status".into(),
        ));
    }
    view["preparation_id"]
        .as_str()
        .filter(|id| observation::named_hex(id, "preparation-", 32))
        .ok_or(Error::Response)
}

/// The default output for multi-seed batch submissions too.
pub fn report_any(value: &Value) -> String {
    if let Some(runs) = value.get("runs").and_then(Value::as_array) {
        let mut lines = vec![format!(
            "{} {} Runs in project {}:",
            if value["status"] == "SUBMITTING" {
                "Accepted"
            } else {
                "Submitted"
            },
            runs.len(),
            value["project"].as_str().unwrap_or("unknown")
        )];
        for r in runs {
            lines.push(format!(
                "  {} -> {} ({})",
                r["run_id"].as_str().unwrap_or("?"),
                r["job_state"]
                    .as_str()
                    .or_else(|| r["status"].as_str())
                    .unwrap_or("VERIFIED"),
                r["submission_id"].as_str().unwrap_or("-")
            ));
        }
        return lines.join("\n");
    }
    report(value)
}

/// Normalize short numeric attempt shorthands (`1` -> `attempt-001`, `02` -> `attempt-002`).
pub fn normalize_attempt_id(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(n) = trimmed.parse::<u32>() {
            if n > 0 {
                return format!("attempt-{n:03}");
            }
        }
    }
    trimmed.to_owned()
}

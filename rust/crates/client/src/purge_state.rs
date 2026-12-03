//! `ml-exp run purge-state`: remove one ended Attempt's `state/` on backend storage
//! now, under the conditions of the automatic purge. One POST and no automatic retry;
//! repeating it observes the same purge job, so a lost response is safe to repeat.
//! A blocked purge changes nothing and the answer says what blocks it.
use crate::{Client, Error, observation};
use serde_json::{Value, json};

pub fn purge(
    client: &Client,
    project: &str,
    run: &str,
    attempt: Option<&str>,
    confirmation: &str,
) -> Result<Value, Error> {
    let project_segment = observation::segment(project)?;
    let run_segment = observation::segment(run)?;
    let attempt = match attempt {
        Some(attempt) => attempt.to_owned(),
        None => {
            client.get(&format!("/api/runs/{project_segment}/{run_segment}"))?["current_attempt_id"]
                .as_str()
                .ok_or(Error::Observation("this Run has no current Attempt"))?
                .to_owned()
        }
    };
    let expected = format!("PURGE {project}/{run}/{attempt}");
    let unfinished = format!("PURGE UNFINISHED {project}/{run}/{attempt}");
    let discard = format!("PURGE DISCARD {project}/{run}/{attempt}");
    if confirmation != expected && confirmation != unfinished && confirmation != discard {
        return Err(Error::Submit(format!(
            "confirm with --confirmation '{expected}'; nothing was sent. For an Attempt whose \
             worker never reported its end, '{unfinished}' accepts a synced unfinished Attempt, \
             and '{discard}' force-discards unsynced state/ of an ended Attempt"
        )));
    }
    client.post(
        &format!(
            "/api/runs/{project_segment}/{run_segment}/attempts/{}/purge-state",
            observation::segment(&attempt)?
        ),
        &json!({"confirmation": confirmation}),
    )
}

pub fn purge_auto(
    client: &Client,
    project: &str,
    run: &str,
    attempt: Option<&str>,
    unfinished: bool,
    force: bool,
) -> Result<Value, Error> {
    let project_segment = observation::segment(project)?;
    let run_segment = observation::segment(run)?;
    let attempt = match attempt {
        Some(attempt) => attempt.to_owned(),
        None => {
            client.get(&format!("/api/runs/{project_segment}/{run_segment}"))?["current_attempt_id"]
                .as_str()
                .ok_or(Error::Observation("this Run has no current Attempt"))?
                .to_owned()
        }
    };
    let confirmation = if force {
        format!("PURGE DISCARD {project}/{run}/{attempt}")
    } else if unfinished {
        format!("PURGE UNFINISHED {project}/{run}/{attempt}")
    } else {
        format!("PURGE {project}/{run}/{attempt}")
    };
    purge(client, project, run, Some(&attempt), &confirmation)
}

pub fn set_keep_state_for_submission(
    client: &Client,
    submission: &str,
    keep_state: bool,
) -> Result<Value, Error> {
    let sub = client.get(&format!(
        "/api/submissions/{}",
        observation::segment(submission)?
    ))?;
    let project = sub["project"]
        .as_str()
        .ok_or(Error::Observation("submission has no project"))?;
    let run = sub["run_id"]
        .as_str()
        .ok_or(Error::Observation("submission has no run_id"))?;
    let attempt = sub["attempt_id"]
        .as_str()
        .ok_or(Error::Observation("submission has no attempt_id"))?;
    client.post(
        &format!(
            "/api/runs/{}/{}/attempts/{}/keep-state",
            observation::segment(project)?,
            observation::segment(run)?,
            observation::segment(attempt)?
        ),
        &json!({"keep_state": keep_state}),
    )
}

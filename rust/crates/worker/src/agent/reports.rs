//! Tell the server how jobs and diagnostic commands go.
use super::*;

/// Repeat a report until the server has answered. An end keeps a slot of this agent until
/// the server knows it, so it is repeated for about 20 minutes: a restart of the server
/// takes up to a minute. A start or some output is given up after some seconds.
fn report<Body: serde::Serialize>(
    (client, token): (&reqwest::blocking::Client, &str),
    url: &str,
    what: &str,
    end: bool,
    body: &Body,
) {
    let attempts: u32 = if end { 45 } else { 4 };
    for attempt in 0..attempts {
        match post_json::<_, serde_json::Value>(client, url, token, body) {
            Ok(_) => return,
            Err(
                err @ (ApiError::Unauthorized(_)
                | ApiError::NotFound(_)
                | ApiError::Conflict(_)
                | ApiError::Rejected(413, _)),
            ) => {
                if end {
                    eprintln!("ml-exp-agent: the end of {what} was refused ({err})");
                }
                return;
            }
            Err(err) => {
                eprintln!(
                    "ml-exp-agent: report {} of {what} failed: {err}",
                    attempt + 1
                );
                if attempt + 1 < attempts {
                    thread::sleep(Duration::from_secs((1u64 << attempt.min(5)).min(30)));
                }
            }
        }
    }
}

pub(super) fn post_job_state(
    client: &reqwest::blocking::Client,
    server: &str,
    token: &str,
    job_id: &str,
    body: &JobStateReport,
) {
    let url = format!("{server}/api/agent/v1/jobs/{job_id}/state");
    let end = body.state.is_terminal() || body.state == AgentJobState::Requeued;
    report((client, token), &url, &format!("job {job_id}"), end, body);
}

/// The end of a job that never started here. The claim loop does not wait for the answer.
pub(super) fn post_job_end(
    client: &reqwest::blocking::Client,
    server: &str,
    token: &str,
    job_id: String,
    body: JobStateReport,
) {
    let (client, server, token) = (client.clone(), server.to_owned(), token.to_owned());
    thread::spawn(move || post_job_state(&client, &server, &token, &job_id, &body));
}

pub(super) fn post_exec_state(
    client: &reqwest::blocking::Client,
    server: &str,
    token: &str,
    exec_id: &str,
    body: &ExecStateReport,
) {
    let url = format!("{server}/api/agent/v1/exec/{exec_id}/state");
    let end = body.state.is_terminal();
    report((client, token), &url, &format!("exec {exec_id}"), end, body);
}

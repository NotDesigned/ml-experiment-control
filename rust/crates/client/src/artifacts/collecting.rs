//! Wait for the zero-GPU job that publishes the results of an ended Run.
use super::*;
use ml_exp_core::state::RunState;
use std::time::{Duration, Instant};

fn collector_state(sync: &Value) -> RunState {
    let job = if sync["retry"].is_object() {
        &sync["retry"]["job"]
    } else {
        &sync["job"]
    };
    let observation = &job["observation"];
    if !job["diagnostic"].is_null()
        || observation["job_id"].as_str().is_none_or(str::is_empty)
        || job["handle"]["job_id"] != observation["job_id"]
    {
        return RunState::Unknown;
    }
    serde_json::from_value(observation["state"].clone()).unwrap_or(RunState::Unknown)
}

fn collector_summary(sync: &Value) -> Value {
    json!({"request_id":sync["request_id"], "state":collector_state(sync), "source":"retained-sync-evidence"})
}

/// The collector of this Submission as its last reply shows it.
pub(super) fn collector(action: &str, reply: &Value) -> Value {
    let mut summary = collector_summary(&reply["synchronization"]);
    if let Some(outcome) = collector_outcome(action, reply) {
        summary["outcome"] = json!(outcome);
    }
    summary
}

/// Whether neither job can publish any more. A Run that still trains publishes its results
/// itself at its end. An older server does not say whether the Run has ended.
fn both_ended(reply: &Value) -> bool {
    reply["run_ended"] == true && collector_state(&reply["synchronization"]).is_terminal()
}

/// What a collector that ended without publishing leaves behind. The request is the same for
/// every `--collect` of a Submission, so repeating it only reads this job again.
fn collector_outcome(action: &str, reply: &Value) -> Option<String> {
    let sync = &reply["synchronization"];
    let request = sync["request_id"].as_str().filter(|_| both_ended(reply))?;
    let summary = collector_summary(sync);
    let mut told = format!(
        "the collector job ended {} and published no results (request {request}).",
        summary["state"].as_str().unwrap_or("UNKNOWN")
    );
    if reply["exit_receipt"] == false {
        told.push_str(" The server has no exit receipt of this Run.");
    }
    if let (Some(path), Some(executor)) =
        (reply["output_path"].as_str(), reply["executor"].as_str())
    {
        told.push_str(&format!(
            " Its files are still in {path}: `ml-exp exec --executor {executor} -- ls -l {path}`."
        ));
    }
    told.push_str(" Repeating --collect reads the same job.");
    let job = sync["job"]["handle"]["job_id"].as_str();
    if let Some(job) = job.filter(|_| summary["state"] == "FAILED" && !sync["retry"].is_object()) {
        told.push_str(&format!(
            " One more job is possible: `ml-exp run sync {action} --request-id {request} --retry-failed-job {job} --confirmation 'RETRY SYNC {action} {request} {job}'`."
        ));
    }
    Some(told)
}

pub fn collector_message(summary: &Value) -> String {
    if let Some(outcome) = summary["outcome"].as_str() {
        return outcome.to_owned();
    }
    format!(
        "{}collector state={} request={}",
        if summary["status_read_failed"] == true {
            "status read failed, "
        } else {
            "last recorded "
        },
        summary["state"].as_str().unwrap_or("UNKNOWN"),
        summary["request_id"].as_str().unwrap_or("unknown")
    )
}

fn published_files(client: &Client, action: &str, health: &Value) -> Result<Option<Value>, Error> {
    match files(client, action, health) {
        Ok(list) => Ok(Some(list)),
        Err(e)
            if matches!(
                e.code().as_str(),
                "ARTIFACT_NOT_PUBLISHED" | "ARTIFACTS_NOT_READY"
            ) =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

pub enum Collection {
    Published(Value),
    Pending(Value),
}

impl Collection {
    pub fn require_archive(self) -> Result<Value, Error> {
        match self {
            Self::Published(list) => Ok(list),
            Self::Pending(summary) if summary["outcome"].is_string() => {
                Err(Error::Submit(collector_message(&summary)))
            }
            Self::Pending(summary) => Err(Error::Submit(format!(
                "timed out waiting for verified result publication ({})",
                collector_message(&summary)
            ))),
        }
    }
}

pub fn collect_files(
    client: &Client,
    action: &str,
    health: &Value,
    force: bool,
    wait: Option<u64>,
    quiet: bool,
) -> Result<Collection, Error> {
    if !force {
        if let Some(list) = published_files(client, action, health)? {
            return Ok(Collection::Published(list));
        }
    }
    let response = match observe(client, action, true, health) {
        Ok(response) => response,
        Err(error) => {
            return recover_busy_collection(
                error,
                wait,
                || published_files(client, action, health),
                std::thread::sleep,
            );
        }
    };
    if response["status"] != "COLLECTING" {
        return files(client, action, health).map(Collection::Published);
    }
    let summary = collector(action, &response);
    let Some(seconds) = wait else {
        return Ok(Collection::Pending(summary));
    };
    if !quiet && summary["outcome"].is_null() {
        eprintln!(
            "waiting for 0-GPU result/state collector (up to {seconds}s, {})",
            collector_message(&summary)
        );
    }
    wait_for_publication(
        action,
        response,
        seconds,
        Duration::from_secs(5),
        || published_files(client, action, health),
        || observe(client, action, true, health),
    )
}

// A background collector can publish while the collect POST waits for the lock.
// Busy does not prove a job exists. Probe only the same archive, never repeat the POST.
fn recover_busy_collection(
    error: Error,
    wait: Option<u64>,
    mut read_archive: impl FnMut() -> Result<Option<Value>, Error>,
    mut sleep: impl FnMut(Duration),
) -> Result<Collection, Error> {
    if !matches!(&error, Error::Http(failure)
        if failure.status == 503 && failure.error_code == "SUBMISSION_BUSY")
    {
        return Err(error);
    }
    let Some(seconds) = wait else {
        return Err(error);
    };
    let start = Instant::now();
    let budget = Duration::from_secs(seconds);
    // Limit speculative polling to two extra publication intervals.
    for probe in 0..=2 {
        if probe > 0 {
            let remaining = budget.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                break;
            }
            sleep(remaining.min(Duration::from_secs(5)));
        }
        match read_archive() {
            Ok(Some(list)) => return Ok(Collection::Published(list)),
            Ok(None) => {}
            Err(_) => break,
        }
    }
    Err(error)
}

/// The job behind `reply` is asked again now and then. The server never starts a second one.
fn wait_for_publication(
    action: &str,
    mut reply: Value,
    seconds: u64,
    pause: Duration,
    mut read_archive: impl FnMut() -> Result<Option<Value>, Error>,
    mut ask: impl FnMut() -> Result<Value, Error>,
) -> Result<Collection, Error> {
    const READS_PER_QUESTION: usize = 6;
    let start = Instant::now();
    let request_id = reply["synchronization"]["request_id"].clone();
    for read in 1.. {
        // Each job publishes before it ends, so an archive missing after both ends stays so.
        let ended = both_ended(&reply);
        if let Some(list) = read_archive()? {
            return Ok(Collection::Published(list));
        }
        if ended {
            return Ok(Collection::Pending(collector(action, &reply)));
        }
        let remaining = Duration::from_secs(seconds).saturating_sub(start.elapsed());
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(remaining.min(pause));
        if read % READS_PER_QUESTION == 0 {
            // A question without an answer says nothing about the job.
            reply = ask().unwrap_or(reply);
        }
    }
    let status = ask();
    // Publication can race the status read, even when that read fails.
    if let Some(list) = read_archive()? {
        return Ok(Collection::Published(list));
    }
    Ok(Collection::Pending(match status {
        Ok(reply) => collector(action, &reply),
        Err(_) => json!({"request_id":request_id,"state":"UNKNOWN","status_read_failed":true}),
    }))
}

#[test]
fn busy_collection_recovers_only_a_published_archive() {
    let failure = |status, code| {
        Error::Http(Box::new(
            ml_exp_core::diagnostic::HttpFailure::from_response(
                status,
                Some(code),
                None,
                b"",
                "",
                0,
            ),
        ))
    };
    let busy = || failure(503, "SUBMISSION_BUSY");
    let archive = json!({"source":"verified_result_archive","files":[{"path":"sample.json"}]});
    let mut reads = [None, Some(archive.clone())].into_iter();
    let mut delays = Vec::new();
    let recovered = recover_busy_collection(
        busy(),
        Some(u64::MAX),
        || Ok(reads.next().unwrap()),
        |delay| delays.push(delay),
    );
    assert_eq!(recovered.unwrap().require_archive().unwrap(), archive);
    assert_eq!(delays, [Duration::from_secs(5)]);

    for (wait, expected) in [(Some(u64::MAX), 3), (Some(0), 1), (None, 0)] {
        let mut probes = 0;
        let result = recover_busy_collection(
            busy(),
            wait,
            || {
                probes += 1;
                Ok(None)
            },
            |_| {},
        );
        assert_eq!(probes, expected);
        assert!(matches!(result, Err(Error::Http(f))
            if f.status == 503 && f.error_code == "SUBMISSION_BUSY"));
    }

    let failed_read = recover_busy_collection(
        busy(),
        Some(60),
        || Err(Error::Response),
        |_| panic!("unexpected wait after invalid evidence"),
    );
    assert!(matches!(failed_read, Err(Error::Http(f)) if f.error_code == "SUBMISSION_BUSY"));
    for error in [
        failure(409, "SUBMISSION_BUSY"),
        failure(503, "OPERATION_UNCERTAIN"),
    ] {
        let result = recover_busy_collection(
            error,
            Some(60),
            || panic!("unexpected archive read"),
            |_| panic!("unexpected wait"),
        );
        assert!(result.is_err());
    }
}

#[test]
fn timeout_rechecks_publication_even_when_status_is_unreadable() {
    let sync = json!({"request_id":"b".repeat(32),"job":{
        "handle":{"job_id":"sample"},"observation":{"job_id":"sample","state":"RUNNING"}}});
    assert_eq!(collector_summary(&sync)["state"], "RUNNING");
    let archive = json!({"source":"verified_result_archive","files":[{"path":"diagnostics.json"}]});
    for available in [false, true] {
        let reads = std::cell::Cell::new(0);
        let result = wait_for_publication(
            "action-0123456789abcdef",
            json!({"synchronization":sync}),
            0,
            Duration::ZERO,
            || {
                reads.set(reads.get() + 1);
                Ok((available && reads.get() == 3).then(|| archive.clone()))
            },
            || {
                assert_eq!(reads.replace(2), 1);
                Err(Error::Observation("sensitive diagnostic"))
            },
        )
        .unwrap();
        assert_eq!(reads.get(), 3);
        if available {
            assert_eq!(result.require_archive().unwrap(), archive);
        } else {
            let message = result.require_archive().unwrap_err().to_string();
            assert!(message.contains("status read failed"));
            assert!(message.contains(&"b".repeat(32)));
            assert!(message.contains("UNKNOWN"));
            assert!(!message.contains("RUNNING"));
            assert!(!message.contains("sensitive"));
        }
    }
}

#[test]
fn collector_success_without_publication_is_not_a_verified_download() {
    let mut sync = json!({"request_id":"a".repeat(32),"job":{
        "handle":{"job_id":"synthetic"}, "observation":{"job_id":"synthetic","state":"SUCCEEDED"}}});
    let summary = collector_summary(&sync);
    let rendered = crate::presentation::results(
        "demo",
        "sample",
        &json!({
            "status":"COLLECTING", "collector":summary, "synchronization":sync
        }),
    );
    assert!(rendered.contains("collector state=SUCCEEDED"));
    assert!(!rendered.contains("synthetic"));
    let err = Collection::Pending(summary)
        .require_archive()
        .unwrap_err()
        .to_string();
    assert!(err.contains("SUCCEEDED"));
    assert!(!err.contains("synthetic"));
    sync["job"]["observation"]["state"] = json!("FAILED");
    assert_eq!(collector_summary(&sync)["state"], "FAILED");
    sync["job"]["diagnostic"] = json!("private detail");
    assert_eq!(collector_summary(&sync)["state"], "UNKNOWN");
    sync["job"]["diagnostic"] = Value::Null;
    sync["job"]["handle"]["job_id"] = json!("different");
    assert_eq!(collector_summary(&sync)["state"], "UNKNOWN");
    sync["retry"] = json!({"job":null});
    assert_eq!(collector_summary(&sync)["state"], "UNKNOWN");
}

#[cfg(test)]
fn collecting(state: &str, run_ended: Value) -> Value {
    json!({"run_ended":run_ended,"exit_receipt":false,"executor":"pai-h200","output_path":"/mnt/runs/r/outputs",
        "synchronization":{"request_id":"c".repeat(32),"job":{
            "handle":{"job_id":"dlc-1"},"observation":{"job_id":"dlc-1","state":state}}}})
}

#[test]
fn a_collector_that_failed_ends_the_wait_and_says_where_the_files_are() {
    let action = "action-0123456789abcdef";
    let request = "c".repeat(32);
    // It had failed already, or it fails while somebody waits.
    for first in ["FAILED", "RUNNING"] {
        let started = Instant::now();
        let ended = wait_for_publication(
            action,
            collecting(first, json!(true)),
            600,
            Duration::from_millis(1),
            || Ok(None),
            || Ok(collecting("FAILED", json!(true))),
        );
        assert!(started.elapsed() < Duration::from_secs(60));
        let told = ended.unwrap().require_archive().unwrap_err().to_string();
        assert!(told.starts_with("the collector job ended FAILED"), "{told}");
        assert!(told.contains("no exit receipt of this Run"));
        assert!(told.contains("ls -l /mnt/runs/r/outputs"));
        assert!(told.contains("Repeating --collect reads the same job"));
        // Without a receipt a second collector can publish what the first could not.
        assert!(told.contains(&format!("'RETRY SYNC {action} {request} dlc-1'")));
    }
    let mut retried = collecting("FAILED", json!(true));
    retried["synchronization"]["retry"] = json!({"job":retried["synchronization"]["job"]});
    let told = collector_message(&collector(action, &retried));
    assert!(told.starts_with("the collector job ended FAILED"), "{told}");
    assert!(!told.contains("--retry-failed-job"), "{told}");
}

#[test]
fn a_run_that_still_trains_is_awaited_after_its_collector_ended() {
    let action = "action-0123456789abcdef";
    let archive = json!({"source":"verified_result_archive","files":[]});
    // An older server does not say whether the Run has ended.
    for run_ended in [json!(false), Value::Null] {
        let reply = collecting("FAILED", run_ended);
        let mut reads = 0;
        let published = wait_for_publication(
            action,
            reply.clone(),
            600,
            Duration::from_millis(1),
            || {
                reads += 1;
                Ok((reads == 20).then(|| archive.clone()))
            },
            || Ok(reply.clone()),
        );
        assert_eq!(published.unwrap().require_archive().unwrap(), archive);
        let told = collector_message(&collector(action, &reply));
        assert!(
            told.contains("last recorded collector state=FAILED"),
            "{told}"
        );
    }
}

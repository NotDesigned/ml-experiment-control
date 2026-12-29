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
        "{}collector state={} request={}{}",
        if summary["status_read_failed"] == true {
            "status read failed, "
        } else {
            "last recorded "
        },
        summary["state"].as_str().unwrap_or("UNKNOWN"),
        summary["request_id"].as_str().unwrap_or("unknown"),
        summary["archive_error"]
            .as_str()
            .map(|code| format!(", HTTP 503 {code}"))
            .unwrap_or_default()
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
    let response = observe(client, action, true, health)?;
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

/// The job behind `reply` is asked again now and then. The server never starts a second one.
fn wait_for_publication(
    action: &str,
    reply: Value,
    seconds: u64,
    pause: Duration,
    read_archive: impl FnMut() -> Result<Option<Value>, Error>,
    ask: impl FnMut() -> Result<Value, Error>,
) -> Result<Collection, Error> {
    let start = Instant::now();
    poll_publication(
        action,
        reply,
        (seconds, pause),
        read_archive,
        ask,
        || start.elapsed(),
        std::thread::sleep,
    )
}

fn poll_publication(
    action: &str,
    mut reply: Value,
    (seconds, pause): (u64, Duration),
    mut read_archive: impl FnMut() -> Result<Option<Value>, Error>,
    mut ask: impl FnMut() -> Result<Value, Error>,
    elapsed: impl Fn() -> Duration,
    sleep: impl Fn(Duration),
) -> Result<Collection, Error> {
    const READS_PER_QUESTION: usize = 6;
    let left = || Duration::from_secs(seconds).saturating_sub(elapsed());
    let mut check = |latest: &Value| {
        match poll_read(&mut read_archive, left, &sleep, true) {
            Ok(list) => Ok(list.map(Collection::Published)),
            Err(e) if unavailable(&e) => {
                // An unreadable archive is not proof that a terminal collector published nothing.
                let mut summary = collector_summary(&latest["synchronization"]);
                summary["archive_error"] = json!(e.code());
                Ok(Some(Collection::Pending(summary)))
            }
            Err(e) => Err(e),
        }
    };
    let request_id = reply["synchronization"]["request_id"].clone();
    for read in 1.. {
        // Zero selects the existing immediate status/publication race check.
        if seconds != 0 && left().is_zero() {
            return Ok(Collection::Pending(collector_summary(
                &reply["synchronization"],
            )));
        }
        // Each job publishes before it ends, so an archive missing after both ends stays so.
        let ended = both_ended(&reply);
        if let Some(result) = check(&reply)? {
            return Ok(result);
        }
        if ended {
            return Ok(Collection::Pending(collector(action, &reply)));
        }
        let remaining = left();
        if seconds != 0 && remaining.is_zero() {
            return Ok(Collection::Pending(collector_summary(
                &reply["synchronization"],
            )));
        }
        if remaining.is_zero() {
            break;
        }
        sleep(remaining.min(pause));
        if left().is_zero() {
            return Ok(Collection::Pending(collector_summary(
                &reply["synchronization"],
            )));
        }
        if read % READS_PER_QUESTION == 0 {
            // A question without an answer says nothing about the job.
            if let Ok(next) = ask() {
                if next["synchronization"]["request_id"] == request_id {
                    reply = next;
                }
            }
        }
    }
    let status = ask();
    // Publication can race the status read, even when that read fails.
    let latest = status
        .as_ref()
        .ok()
        .filter(|next| next["synchronization"]["request_id"] == request_id)
        .unwrap_or(&reply);
    if let Some(result) = check(latest)? {
        return Ok(result);
    }
    Ok(Collection::Pending(match status {
        Ok(reply) => collector(action, &reply),
        Err(_) => json!({"request_id":request_id,"state":"UNKNOWN","status_read_failed":true}),
    }))
}

#[test]
fn a_positive_deadline_stops_reads_and_status_questions() {
    for expired in ["start", "read", "sleep", "status"] {
        let elapsed = std::cell::Cell::new(Duration::ZERO);
        let deadline = Duration::from_secs(60);
        let advance = |phase| {
            assert!(elapsed.get() < deadline);
            if phase == expired {
                elapsed.set(deadline);
            }
        };
        advance("start");
        let result = poll_publication(
            "action-0123456789abcdef",
            collecting("RUNNING", json!(true)),
            (60, Duration::from_secs(5)),
            || {
                advance("read");
                Ok(None)
            },
            || {
                advance("status");
                Ok(collecting("SUCCEEDED", json!(true)))
            },
            || elapsed.get(),
            |_| advance("sleep"),
        )
        .unwrap();
        let message = result.require_archive().unwrap_err().to_string();
        assert!(message.contains(if expired == "status" {
            "SUCCEEDED"
        } else {
            "RUNNING"
        }));
        assert!(message.contains(&"c".repeat(32)));
    }
}

#[test]
fn persistent_archive_503_keeps_the_verified_collector_when_backoff_will_not_fit() {
    let elapsed = std::cell::Cell::new(Duration::ZERO);
    let mut reads = 0;
    let result = poll_publication(
        "action-0123456789abcdef",
        collecting("RUNNING", json!(true)),
        (12, Duration::from_secs(5)),
        || {
            reads += 1;
            Err(archive_failure(503, "ARTIFACTS_UNAVAILABLE"))
        },
        || panic!("archive failure must not issue another collection request"),
        || elapsed.get(),
        |delay| elapsed.set(elapsed.get() + delay),
    )
    .unwrap();
    assert_eq!(reads, 2);
    assert_eq!(elapsed.get(), Duration::from_secs(5));
    let message = result.require_archive().unwrap_err().to_string();
    assert!(message.starts_with("timed out waiting for verified result publication"));
    assert!(message.contains("HTTP 503 ARTIFACTS_UNAVAILABLE"));
    assert!(message.contains("RUNNING"));
    assert!(message.contains(&"c".repeat(32)));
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

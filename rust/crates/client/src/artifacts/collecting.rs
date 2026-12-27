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
            // Background collection may still publish after a failed helper reply.
            // Only inspect the same submission. Never send a second collect here.
            let start = Instant::now();
            let budget = Duration::from_secs(wait.unwrap_or_default()).min(client.result_wait);
            return crate::transport::poll_archive(
                Err(error),
                budget,
                || start.elapsed(),
                std::thread::sleep,
                || {
                    published_files(client, action, health)?.map_or(Ok(None), |list| {
                        if list["download_available"] == true {
                            Ok(Some(Collection::Published(list)))
                        } else {
                            Err(Error::Observation(
                                "published archive is unavailable for download",
                            ))
                        }
                    })
                },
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
    let start = Instant::now();
    wait_for_publication(
        action,
        response,
        PublicationWait::new(seconds, client.result_wait),
        || start.elapsed(),
        std::thread::sleep,
        || published_files(client, action, health),
        || observe(client, action, true, health),
    )
}

struct PublicationWait {
    total: Duration,
    refresh_limit: Option<Duration>,
}

impl PublicationWait {
    fn new(seconds: u64, result_wait: Duration) -> Self {
        Self {
            total: Duration::from_secs(seconds),
            // State commands keep their own timeout.
            refresh_limit: (!result_wait.is_zero()).then_some(Duration::from_secs(180)),
        }
    }

    fn can_refresh(&self, elapsed: Duration) -> bool {
        self.refresh_limit.is_none_or(|limit| elapsed < limit)
    }
}

fn wait_for_publication(
    action: &str,
    mut reply: Value,
    wait: PublicationWait,
    elapsed: impl Fn() -> Duration,
    mut sleep: impl FnMut(Duration),
    mut read_archive: impl FnMut() -> Result<Option<Value>, Error>,
    mut ask: impl FnMut() -> Result<Value, Error>,
) -> Result<Collection, Error> {
    const READS_PER_QUESTION: usize = 6;
    let request_id = reply["synchronization"]["request_id"].clone();
    let mut failed = false;
    for read in 1.. {
        if let Some(list) = read_archive()? {
            return Ok(Collection::Published(list));
        }
        if both_ended(&reply) {
            return Ok(Collection::Pending(collector(action, &reply)));
        }
        let remaining = wait.total.saturating_sub(elapsed());
        if remaining.is_zero() {
            break;
        }
        sleep(remaining.min(Duration::from_secs(5)));
        if !failed && read % READS_PER_QUESTION == 0 && wait.can_refresh(elapsed()) {
            match ask() {
                Ok(status) => reply = status,
                // Only results switches to GET alone after a failed refresh.
                // State keeps polling the same collector until its deadline.
                Err(_) => failed = wait.refresh_limit.is_some(),
            }
        }
    }
    // State also checks once at timeout, even after a transient failure.
    if !failed && wait.can_refresh(elapsed()) {
        match ask() {
            Ok(status) => reply = status,
            Err(_) => failed = true,
        }
        // Publication can race the status read, even when that read fails.
        if let Some(list) = read_archive()? {
            return Ok(Collection::Published(list));
        }
    }
    Ok(Collection::Pending(if failed {
        json!({"request_id":request_id,"state":"UNKNOWN","status_read_failed":true})
    } else {
        collector(action, &reply)
    }))
}

#[test]
fn collecting_results_extend_only_gets_and_never_repeat_a_failed_post() {
    use std::cell::{Cell, RefCell};

    for (seconds, fail, published) in [
        (720, false, true),
        (720, true, true),
        (720, false, false),
        (90, true, false),
    ] {
        let now = Cell::new(Duration::ZERO);
        let requests = RefCell::new(Vec::new());
        let archive = json!({"download_available":true, "files":[]});
        let reply = json!({"status":"COLLECTING","synchronization":{"request_id":"a".repeat(32)}});
        let result = wait_for_publication(
            "action-0123456789abcdef",
            reply.clone(),
            PublicationWait::new(seconds, Duration::from_secs(seconds)),
            || now.get(),
            |delay| now.set(now.get() + delay),
            || {
                let time = now.get().as_secs();
                requests.borrow_mut().push((time, "GET"));
                Ok((published && time >= 600).then(|| archive.clone()))
            },
            || {
                let time = now.get().as_secs();
                requests.borrow_mut().push((time, "POST"));
                if fail && time == 60 {
                    return Err(Error::Http(Box::new(
                        ml_exp_core::diagnostic::HttpFailure::from_response(
                            503,
                            Some("ARTIFACTS_UNAVAILABLE"),
                            None,
                            b"{}",
                            "",
                            0,
                        ),
                    )));
                }
                Ok(reply.clone())
            },
        )
        .unwrap();

        let mut expected = Vec::new();
        let end = if published { 600 } else { seconds };
        for time in (0..=end).step_by(5) {
            if [30, 60, 90, 120, 150].contains(&time) && (!fail || time <= 60) {
                expected.push((time, "POST"));
            }
            expected.push((time, "GET"));
        }
        assert_eq!(requests.into_inner(), expected);
        if published {
            assert_eq!(result.require_archive().unwrap(), archive);
        } else {
            let error = result.require_archive().unwrap_err().to_string();
            assert!(error.contains("timed out"));
            assert_eq!(error.contains("status read failed"), fail);
        }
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
            PublicationWait::new(0, Duration::ZERO),
            || Duration::ZERO,
            |_| panic!("unexpected sleep"),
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
fn state_recovers_at_the_next_refresh_or_final_check_and_reports_the_terminal_job() {
    use std::cell::Cell;

    for (timeout, recovered_at) in [(600, 60), (45, 45)] {
        let now = Cell::new(Duration::ZERO);
        let mut refreshes = Vec::new();
        let result = wait_for_publication(
            "action-0123456789abcdef",
            collecting("RUNNING", json!(true)),
            PublicationWait::new(timeout, Duration::ZERO),
            || now.get(),
            |delay| now.set(now.get() + delay),
            || Ok(None),
            || {
                refreshes.push(now.get().as_secs());
                if refreshes.len() == 1 {
                    Err(Error::Transport)
                } else {
                    Ok(collecting("FAILED", json!(true)))
                }
            },
        )
        .unwrap();
        assert_eq!(refreshes, [30, recovered_at]);
        assert_eq!(now.get().as_secs(), recovered_at);
        let Collection::Pending(summary) = result else {
            panic!("no archive was published");
        };
        assert_eq!(summary["state"], "FAILED");
        assert!(summary["outcome"].is_string());
        let error = Collection::Pending(summary).require_archive().unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("the collector job ended FAILED")
        );
    }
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
            PublicationWait::new(600, Duration::ZERO),
            || started.elapsed(),
            |_| std::thread::sleep(Duration::from_millis(1)),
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
            PublicationWait::new(600, Duration::ZERO),
            || Duration::ZERO,
            |_| {},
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

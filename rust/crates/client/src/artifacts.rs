//! Exact result requests plus a streaming local verification shell. Complete
//! files are durable before ACK; GET/download never authorizes deletion alone.
use crate::{Client, Error, session};
use ml_exp_core::{
    artifacts::{self, publication::State},
    multipart,
    operations::validate_action_id,
};
use ml_exp_io::directory::Directory;
use serde_json::{Value, json};
use std::{
    fs::File,
    path::{Path, PathBuf},
};
mod collecting;
use collecting::collector;
pub use collecting::{Collection, collect_files, collector_message};
use std::time::{Duration, Instant};

fn unavailable(error: &Error) -> bool {
    matches!(error, Error::Http(f) if f.status == 503 && matches!(f.error_code.as_str(),
        "ARTIFACTS_UNAVAILABLE" | "ARTIFACT_CONTROL_TIMEOUT" | "ARTIFACT_CONTROL_INCOMPLETE"))
}

// Only callers reading a pinned submission before delivering any bytes may poll.
// Return the actual failure if another read cannot fit in the retry window.
fn poll_read<T>(
    mut read: impl FnMut() -> Result<T, Error>,
    remaining: impl Fn() -> Duration,
    mut sleep: impl FnMut(Duration),
    quiet: bool,
) -> Result<T, Error> {
    let mut delay = Duration::from_secs(5);
    loop {
        let error = match read() {
            Err(e)
                if unavailable(&e)
                    || matches!(&e, Error::Http(f)
                if f.status == 409 && f.error_code == "ARTIFACTS_NOT_READY") =>
            {
                e
            }
            other => return other,
        };
        let left = remaining();
        if left <= delay {
            return Err(error);
        }
        if !quiet {
            eprintln!(
                "archive not yet readable ({}), checking again in {}s ({}s retry budget left)",
                error.code(),
                delay.as_secs(),
                left.as_secs()
            );
        }
        sleep(delay);
        if remaining().is_zero() {
            return Err(error);
        }
        delay = (delay * 2).min(Duration::from_secs(30));
    }
}

pub fn wait_for_result_read(
    seconds: u64,
    quiet: bool,
    read: impl FnMut() -> Result<Value, Error>,
) -> Result<Value, Error> {
    let start = Instant::now();
    poll_read(
        read,
        || Duration::from_secs(seconds).saturating_sub(start.elapsed()),
        std::thread::sleep,
        quiet,
    )
}

#[cfg(test)]
fn archive_failure(status: u16, code: &str) -> Error {
    Error::Http(Box::new(
        ml_exp_core::diagnostic::HttpFailure::from_response(status, Some(code), None, b"{}", "", 0),
    ))
}

#[test]
fn archive_reads_survive_ten_minutes_without_retrying_other_errors() {
    for (status, code) in [(503, "ARTIFACTS_UNAVAILABLE"), (409, "ARTIFACTS_NOT_READY")] {
        let elapsed = std::cell::Cell::new(Duration::ZERO);
        let result = poll_read(
            || {
                if elapsed.get().as_secs() < 600 {
                    Err(archive_failure(status, code))
                } else {
                    Ok(json!({"files":["sample.txt"]}))
                }
            },
            || Duration::from_secs(720).saturating_sub(elapsed.get()),
            |delay| elapsed.set(elapsed.get() + delay),
            true,
        )
        .unwrap();
        assert_eq!(result["files"][0], "sample.txt");
        assert!((600..720).contains(&elapsed.get().as_secs()));
    }
    for (status, code) in [
        (409, "ARTIFACTS_UNAVAILABLE"),
        (503, "ARTIFACT_STREAM_UNAVAILABLE"),
        (403, "DENIED"),
    ] {
        let err = poll_read(
            || Err::<(), _>(archive_failure(status, code)),
            || Duration::from_secs(720),
            |_| panic!("unexpected retry"),
            true,
        )
        .unwrap_err();
        assert_eq!(err.code(), code);
    }
}
mod files;
use files::download_replacing;
pub const BOUNDED_LOG_BYTES: u64 = 4 * 1024 * 1024;

pub use files::{
    bounded_logs, cat as cat_file, download as download_file, list as files, logs as verified_logs,
};

mod download;
mod unpack;
#[cfg(test)]
use download::{ArchiveTransport, extraction_error, unpack_download, verify_existing_archive};
pub use download::{download_and_extract, download_and_extract_filtered};
use download::{download_verified, local_output, matches_any_result_glob};
use unpack::unpack_tar_into_filtered;

#[derive(Clone)]
pub struct Plan {
    path: String,
    body: Option<Vec<u8>>,
    action: String,
}
impl Plan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn body(&self) -> Option<&[u8]> {
        self.body.as_deref()
    }
}
fn invalid() -> Error {
    Error::Observation("invalid exact artifact identity or archive proof; no acknowledgement sent")
}
fn enabled(health: &Value) -> Result<(), Error> {
    session::validate_health(health)?;
    session::require(
        health,
        "native-artifacts.v1",
        "server has not enabled native-artifacts.v1",
    )?;
    Ok(())
}
pub fn plan(action: &str, operation: &str, body: Option<Value>) -> Result<Plan, Error> {
    validate_action_id(action).map_err(|_| invalid())?;
    if !matches!(
        (operation, body.is_some()),
        ("artifacts", false)
            | ("collect", true)
            | ("acknowledge", true)
            | ("download-ticket", true)
    ) {
        return Err(invalid());
    }
    let body = body
        .map(|v| serde_json::to_vec(&v).map_err(|_| invalid()))
        .transpose()?;
    if body.as_ref().is_some_and(|b| b.len() > 8 * 1024 * 1024) {
        return Err(invalid());
    }
    Ok(Plan {
        path: format!("/api/submissions/{action}/{operation}"),
        body,
        action: action.into(),
    })
}
pub fn validate(plan: &Plan, value: Value) -> Result<(Value, State), Error> {
    if value["submission_id"] != plan.action || value["scheduler_mutation_performed"] != false {
        return Err(Error::Response);
    }
    let state: State =
        serde_json::from_value(value["state"].clone()).map_err(|_| Error::Response)?;
    state.validate().map_err(|_| Error::Response)?;
    if value["download_available"] != state.available().map_err(|_| Error::Response)? {
        return Err(Error::Response);
    }
    Ok((value, state))
}
pub fn observe(
    client: &Client,
    action: &str,
    collect: bool,
    health: &Value,
) -> Result<Value, Error> {
    enabled(health)?;
    let plan = plan(
        action,
        if collect { "collect" } else { "artifacts" },
        if collect { Some(json!({})) } else { None },
    )?;
    let result = client.send_artifact(&plan)?;
    if collect
        && result["submission_id"] == action
        && result["status"] == "COLLECTING"
        && result["download_available"] == false
        && result["training_replayed"] == false
        && result["synchronization"]["resources"]["gpus"] == 0
    {
        let digest = ml_exp_core::canonical::digest(&json!(["native-cloud-collect.v1", action]))
            .map_err(|_| Error::Response)?;
        if result["synchronization"]["request_id"] != digest[..32]
            || result["synchronization"]["training_replayed"] != false
        {
            return Err(Error::Response);
        }
        let mut result = result;
        result["collector"] = collector(action, &result);
        return Ok(result);
    }
    Ok(validate(&plan, result)?.0)
}
pub struct DownloadPlan {
    path: String,
    bytes: u64,
}
impl DownloadPlan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}
fn destination(path: &Path) -> Result<PathBuf, Error> {
    let path = if path.is_absolute() {
        path.to_owned()
    } else {
        std::env::current_dir().map_err(|_| invalid())?.join(path)
    };
    if path.file_name().is_none()
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(invalid());
    }
    let parent = resolved(path.parent().ok_or_else(invalid)?).map_err(|_| invalid())?;
    Directory::open(&parent, false).map_err(|_| invalid())?;
    Ok(parent.join(path.file_name().ok_or_else(invalid)?))
}
/// The user chose this directory, so links leading to it are theirs. Resolve them once;
/// everything below the result is still opened without following links. Windows keeps the
/// given path, where canonical paths take the verbatim form.
fn resolved(dir: &Path) -> std::io::Result<PathBuf> {
    if cfg!(unix) {
        dir.canonicalize()
    } else {
        Ok(dir.to_owned())
    }
}
fn output_directory(dir: &Path) -> Result<(PathBuf, Directory), Error> {
    if cfg!(unix) {
        std::fs::create_dir_all(dir).map_err(local_output)?;
    }
    let dir = resolved(dir).map_err(local_output)?;
    let root = Directory::open(&dir, true).map_err(local_output)?;
    Ok((dir, root))
}
/// A repeated command verifies the existing complete local tar and sends only
/// the same proof. It never overwrites a file or redownloads after release.
pub fn download(
    client: &Client,
    action: &str,
    output: &Path,
    release: bool,
    health: &Value,
) -> Result<Value, Error> {
    download_verified(client, action, output, release, health, None)
}

#[cfg(test)]
mod extraction_tests;

#[cfg(test)]
mod glob_filter_tests;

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
mod files;
use files::download_replacing;
pub use files::{cat as cat_file, download as download_file, list as files, logs as verified_logs};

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
    observe_with(action, collect, |request| client.send_artifact(request))
}

fn observe_with(
    action: &str,
    collect: bool,
    send: impl FnOnce(&Plan) -> Result<Value, Error>,
) -> Result<Value, Error> {
    let plan = plan(
        action,
        if collect { "collect" } else { "artifacts" },
        if collect { Some(json!({})) } else { None },
    )?;
    let result = send(&plan)?;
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

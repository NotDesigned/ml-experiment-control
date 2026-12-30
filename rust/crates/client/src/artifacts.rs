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
    io::{self, Read},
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
/// Holds one complete part at a time, so that a connection that breaks costs one part.
struct Parts<'a> {
    fetch: Box<dyn FnMut(u64) -> Result<Vec<u8>, Error> + 'a>,
    failure: Option<Error>,
    count: u64,
    number: u64,
    current: io::Cursor<Vec<u8>>,
}
fn fetch_result_part(
    client: &Client,
    action: &str,
    bytes: u64,
    number: u64,
) -> Result<Vec<u8>, Error> {
    let request = plan(action, "download-ticket", Some(json!({"part":number})))?;
    let expected = (bytes - number * multipart::PART_BYTES).min(multipart::PART_BYTES);
    crate::transport::fetch_part(number, &mut std::thread::sleep, || {
        let ticket = client.send_artifact(&request)?;
        if ticket["part"] != number || ticket["bytes"] != expected || ticket["headers"] != json!({})
        {
            return Err(Error::Response);
        }
        let mut part = Vec::with_capacity(expected as usize);
        let crc64 = client.download_object(
            ticket["url"].as_str().ok_or(Error::Response)?,
            expected,
            &mut part,
        )?;
        checked_part(&ticket, crc64, part)
    })
}
fn checked_part(ticket: &Value, crc64: u64, part: Vec<u8>) -> Result<Vec<u8>, Error> {
    if !crate::transport::crc64_matches(ticket, crc64) {
        return Err(Error::Observation(
            "downloaded result part differs from the worker checksum (CRC-64); no acknowledgement sent",
        ));
    }
    Ok(part)
}

// Recover tagged output errors and reject unrecognized verification failures.
fn archive_error(error: io::Error) -> Error {
    error
        .into_inner()
        .and_then(|cause| cause.downcast::<Error>().ok())
        .map_or_else(invalid, |cause| *cause)
}

impl Read for Parts<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        loop {
            let n = self.current.read(buffer)?;
            if n > 0 || self.number >= self.count {
                return Ok(n);
            }
            self.current = Default::default();
            let part = (self.fetch)(self.number).map_err(|error| {
                // tar may wrap a header read error before returning it to the verifier.
                self.failure = Some(error);
                io::Error::other("result archive part unavailable")
            })?;
            self.current = io::Cursor::new(part);
            self.number += 1;
        }
    }
}

// The HTTP headers have already promised the receipt length. Keep body failures
// outside the tar error chain, including EOF before the promised byte count.
struct Direct<'a> {
    body: Box<dyn Read + 'a>,
    remaining: u64,
    failure: Option<Error>,
}

impl Read for Direct<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        // Selected members use io::copy, but the hash loop for other members
        // propagates Interrupted. Resume the same body without another GET.
        let result = loop {
            match self.body.read(buffer) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => break result,
            }
        };
        match result {
            Ok(0) if !buffer.is_empty() && self.remaining != 0 => {
                self.failure = Some(Error::Transport);
                Err(io::ErrorKind::UnexpectedEof.into())
            }
            Ok(n) => {
                self.remaining = self.remaining.saturating_sub(n as u64);
                Ok(n)
            }
            Err(error) => {
                self.failure = Some(Error::Transport);
                Err(error)
            }
        }
    }
}

enum ArchiveReader<'a> {
    Direct(Direct<'a>),
    Multipart(Parts<'a>),
}

impl<'a> ArchiveReader<'a> {
    fn direct(body: impl Read + 'a, bytes: u64) -> Self {
        Self::Direct(Direct {
            body: Box::new(body),
            remaining: bytes,
            failure: None,
        })
    }

    fn verify<T>(self, check: impl FnOnce(&mut dyn Read) -> io::Result<T>) -> Result<T, Error> {
        match self {
            Self::Direct(mut reader) => check(&mut reader)
                .map_err(|error| reader.failure.unwrap_or_else(|| archive_error(error))),
            Self::Multipart(mut parts) => check(&mut parts)
                .map_err(|error| parts.failure.unwrap_or_else(|| archive_error(error))),
        }
    }
}

fn archive_reader<'a>(
    client: &'a Client,
    action: &'a str,
    value: &Value,
    receipt: &artifacts::ArchiveReceipt,
) -> Result<ArchiveReader<'a>, Error> {
    if value["download"]["kind"] == "oss-parts" {
        let count = receipt.bytes.div_ceil(multipart::PART_BYTES);
        if count == 0
            || count > multipart::MAX_PARTS
            || value["download"]["part_bytes"] != multipart::PART_BYTES
            || value["download"]["part_count"] != count
        {
            return Err(Error::Response);
        }
        let bytes = receipt.bytes;
        let parts = Parts {
            fetch: Box::new(move |number| fetch_result_part(client, action, bytes, number)),
            failure: None,
            count,
            number: 0,
            current: Default::default(),
        };

        Ok(ArchiveReader::Multipart(parts))
    } else {
        let response = client.artifact_reader(&DownloadPlan {
            path: format!("/api/submissions/{action}/artifacts/{}", receipt.sha256),
            bytes: receipt.bytes,
        })?;
        Ok(ArchiveReader::direct(response, receipt.bytes))
    }
}

fn local_file_error() -> Error {
    Error::Observation(
        "cannot save result file locally; check the output file path, permissions and free space; no acknowledgement sent",
    )
}
// Tag only destination errors. The verifier also reads and hashes unselected members.
struct LocalOutput<'a, W>(&'a mut W);

impl<W: io::Write> io::Write for LocalOutput<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self.0.write(buf) {
            Ok(0) if !buf.is_empty() => Err(io::Error::other(local_file_error())),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => Err(e),
            Err(_) => Err(io::Error::other(local_file_error())),
            written => written,
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0
            .flush()
            .map_err(|_| io::Error::other(local_file_error()))
    }
}

fn copy_selected(
    reader: ArchiveReader<'_>,
    receipt: &artifacts::ArchiveReceipt,
    path: &str,
    output: &mut impl io::Write,
) -> Result<(), Error> {
    reader.verify(|mut source| {
        ml_exp_io::artifacts::copy_result_file(&mut source, receipt, path, &mut LocalOutput(output))
    })?;
    Ok(())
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
fn checked_output(path: &Path) -> Result<PathBuf, Error> {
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
    Ok(path)
}
fn destination(path: &Path) -> Result<PathBuf, Error> {
    let path = checked_output(path)?;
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

//! Object-store copies of this Attempt's registered checkpoints, and the delivery of
//! the generation a restoring Attempt resumes from.
//!
//! Bytes go straight between backend storage and the object store with short-lived
//! tickets on the Attempt's own capability; this worker holds no other credential. An
//! upload runs beside training on its own thread, one part at a time under the rate the
//! server names. The worker reports each part's CRC-64/XZ and each file's SHA256 of the
//! bytes it sent; the server checks the object store's own CRC-64 of every part and the
//! registered SHA256 values before it records a copy, without reading the bytes. A
//! failed upload is tried again on the next pass and never touches training. A restore
//! gives the Attempt its own copy before training starts: a hard link to the original
//! Attempt's sealed file when that file still has its registered bytes, otherwise the
//! verified object-store copy. Any other outcome stops the start; nothing is guessed.
use crate::{
    cloud,
    managed::{Error, Result},
};
use ml_exp_core::{
    checkpoints::{
        self, FileRecord,
        archive::{self, Operation, Request},
    },
    cloud::launch::Package,
    multipart::{ObjectTicketKind, PART_BYTES, classify_presigned_object_url},
    retry,
};
use ml_exp_io::directory::Directory;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    ffi::OsStr,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

mod download;
mod register;
mod restore;
mod upload;
use download::{ReadTickets, copy_local, download, seal_tree};
pub use download::{beside_training, receive_slurm};
pub use register::register_rest;
#[cfg(test)]
pub(crate) use register::register_rest_over;
pub(crate) use restore::copy_in_place;
pub use restore::restore;
use upload::pass;
pub use upload::{archive, archive_serialized, has_pending, report_synced};

const RESPONSE_LIMIT: u64 = 4 * 1024 * 1024;
/// Between two looks for newly registered checkpoints while training runs.
const PASS_SECONDS: u64 = 60;
/// Between two sidecar scans of `$STATE_DIR` for `checkpoint_glob` / async queue.
const SCAN_SECONDS: u64 = 5;
const PARTIAL_SUFFIX: &str = ".ml-exp-partial";
const PARALLEL_UPLOAD_PARTS: usize = 4;

fn client() -> Result<reqwest::blocking::Client> {
    // Completion reads a whole copy back on the server.
    client_with_timeout(Duration::from_secs(4 * 3600))
}

fn client_with_timeout(timeout: Duration) -> Result<reqwest::blocking::Client> {
    let mut builder = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(5))
        .timeout(timeout);
    if std::env::var_os("ML_EXP_USE_PROXY").is_none() {
        builder = builder.no_proxy();
    }
    builder.build().map_err(|_| Error::Configuration)
}
fn restore_failed(code: &'static str) -> Error {
    Error::CheckpointRestore { code }
}

/// One request on the Attempt's capability. Anything that may pass is tried again;
/// a refusal is final for this call.
fn send(
    http: &reqwest::blocking::Client,
    package: &Package,
    operation: Operation,
) -> Result<Value> {
    let body = serde_json::to_vec(&Request {
        package_sha256: cloud::package_sha(package)?,
        operation,
    })
    .map_err(|_| Error::Configuration)?;
    let mut count = 0;
    loop {
        count += 1;
        let result = (|| -> std::result::Result<Vec<u8>, Option<String>> {
            let response = http
                .post(format!("{}/checkpoints", package.channel.url))
                .bearer_auth(&package.channel.token)
                .header("content-type", "application/json")
                .body(body.clone())
                .send()
                .map_err(|error| Some(error.without_url().to_string()))?;
            let status = response.status().as_u16();
            if status != 200 {
                if retry::may_pass(status) {
                    return Err(Some(format!("HTTP {status}")));
                }
                eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=REFUSED HTTP {status}");
                return Err(None);
            }
            let mut bytes = Vec::new();
            response
                .take(RESPONSE_LIMIT + 1)
                .read_to_end(&mut bytes)
                .map_err(|error| Some(error.to_string()))?;
            Ok(bytes)
        })();
        match result {
            Ok(bytes) if bytes.len() as u64 > RESPONSE_LIMIT => return Err(Error::Binding),
            Ok(bytes) => {
                return Ok(Value::Object(
                    ml_exp_core::json::mapping(&bytes).map_err(|_| Error::Binding)?,
                ));
            }
            Err(None) => return Err(Error::Uncertain),
            Err(Some(failure)) => {
                let failure = experiment_redact::redact_line(&failure);
                if count >= retry::ATTEMPTS {
                    eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=GAVE_UP {failure}");
                    return Err(Error::Uncertain);
                }
                std::thread::sleep(retry::delay(count));
            }
        }
    }
}

/// A verified presigned object-store URL (`AlibabaOss` or `S3SigV4`), never another origin.
fn object_url(ticket: &Value, upload: bool) -> Result<(reqwest::Url, ObjectTicketKind)> {
    let uri = reqwest::Url::parse(ticket["url"].as_str().ok_or(Error::Binding)?)
        .map_err(|_| Error::Binding)?;
    let kind = classify_presigned_object_url(
        uri.scheme(),
        uri.port_or_known_default(),
        !uri.username().is_empty() || uri.password().is_some(),
        uri.fragment().is_some(),
        uri.host_str(),
        uri.query(),
        upload.then_some(&ticket["headers"]),
    )
    .ok_or(Error::Binding)?;
    Ok((uri, kind))
}

/// The directory that holds `path` below `root`, and the file's name.
fn parent(root: &Directory, path: &str, create: bool) -> Result<(Directory, String)> {
    let mut parts: Vec<_> = path.split('/').collect();
    let name = parts.pop().ok_or(Error::Binding)?.to_owned();
    let mut directory = root.clone();
    for part in parts {
        directory = directory
            .child(OsStr::new(part), create)
            .map_err(crate::managed::storage_failure!())?;
        if create {
            // A tree this restore sealed before it was interrupted is its own to finish.
            directory
                .source_mode(false)
                .map_err(crate::managed::storage_failure!())?;
        }
    }
    Ok((directory, name))
}

fn open_optional_file(root: &Directory, path: &str) -> Result<Option<File>> {
    let mut parts: Vec<_> = path.split('/').collect();
    let name = parts.pop().ok_or(Error::Binding)?;
    let mut directory = root.clone();
    for part in parts {
        match directory.child(OsStr::new(part), false) {
            Ok(child) => directory = child,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(Error::storage(concat!(file!(), ":", line!()), &err)),
        }
    }
    match directory.open_regular_read(OsStr::new(name)) {
        Ok(file) => Ok(Some(file)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(Error::storage(concat!(file!(), ":", line!()), &err)),
    }
}

/// Open one file of a checkpoint for OSS upload. Legacy `checkpoints/<gen>/...` files
/// must remain sealed; flexible `$STATE_DIR` files check `.checkpoint-staging/<gen>/`
/// first (for frozen companion metadata) and otherwise read `$STATE_DIR/<path>` directly.
fn open_for_upload(
    state_root: &Directory,
    manifest: &checkpoints::Manifest,
    path: &str,
) -> Result<Option<File>> {
    if manifest.is_legacy() {
        let Some(file) = open_optional_file(state_root, path)? else {
            return Ok(None);
        };
        ml_exp_io::directory::require_sealed(&file).map_err(crate::managed::storage_failure!())?;
        return Ok(Some(file));
    }
    if let Ok(staging) = state_root
        .child(OsStr::new(checkpoints::STAGING_DIRECTORY), false)
        .and_then(|d| d.child(OsStr::new(&manifest.generation), false))
    {
        if let Ok(Some(file)) = open_optional_file(&staging, path) {
            return Ok(Some(file));
        }
    }
    open_optional_file(state_root, path)
}

enum UploadOutcome {
    Archived(String),
    Cancelled,
    Vanished(String),
}

/// Exactly the registered size and SHA256.
fn holds(file: &mut File, record: &FileRecord) -> Result<bool> {
    if file
        .metadata()
        .map_err(crate::managed::storage_failure!())?
        .len()
        != record.bytes
    {
        return Ok(false);
    }
    file.seek(SeekFrom::Start(0))
        .map_err(crate::managed::storage_failure!())?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buffer)
            .map_err(crate::managed::storage_failure!())?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        total += n as u64;
    }
    Ok(total == record.bytes && format!("{:x}", hash.finalize()) == record.sha256)
}

/// Waits so that `sent` bytes take at least `sent / rate` seconds since `started`.
fn pace(started: Instant, sent: u64, rate: u64) {
    if rate == 0 {
        return;
    }
    let due = Duration::from_secs_f64(sent as f64 / rate as f64);
    if let Some(wait) = due.checked_sub(started.elapsed()) {
        std::thread::sleep(wait);
    }
}

/// The object store's CRC-64 of what it stored, when it says.
fn stored_crc64(response: &reqwest::blocking::Response) -> Option<u64> {
    response
        .headers()
        .get("x-oss-hash-crc64ecma")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse().ok())
}

fn put(
    http: &reqwest::blocking::Client,
    uri: &reqwest::Url,
    kind: ObjectTicketKind,
    bytes: &[u8],
    crc64: u64,
) -> Result<bool> {
    let mut count = 0;
    loop {
        count += 1;
        let mut req = http.put(uri.clone());
        match kind {
            ObjectTicketKind::AlibabaOss => {
                req = req.header("x-oss-forbid-overwrite", "true");
            }
            ObjectTicketKind::S3SigV4 => {
                req = req.header("x-amz-meta-crc64ecma", crc64.to_string());
            }
        }
        let status = req
            .body(bytes.to_vec())
            .send()
            .map(|response| (response.status().as_u16(), stored_crc64(&response)));
        match status {
            // A store that says it kept other bytes than were sent.
            Ok((200, Some(stored))) if stored != crc64 => {
                eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=PART_CRC64_DIFFERS");
                return Err(Error::Uncertain);
            }
            // An object that is already there is checked by the server like any other.
            Ok((200 | 409 | 412, _)) => return Ok(true),
            // A ticket that expired while earlier parts were sent: ask for new ones.
            Ok((403, _)) => return Ok(false),
            Ok((status, _)) if !retry::may_pass(status) => {
                eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=PART_REFUSED HTTP {status}");
                return Err(Error::Uncertain);
            }
            _ if count >= retry::ATTEMPTS => return Err(Error::Uncertain),
            _ => std::thread::sleep(retry::delay(count)),
        }
    }
}

mod slurm_sync;
pub use slurm_sync::{sync_slurm, sync_slurm_guarded};

#[cfg(test)]
mod tests;

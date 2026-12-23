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
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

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

/// Send every part of one registered checkpoint, computing each part's CRC-64 and each
/// file's SHA256 from the bytes sent, then have the server check them against the
/// object store and the registered document.
fn upload(
    http: &reqwest::blocking::Client,
    package: &Package,
    state_root: &Directory,
    checkpoint_id: &str,
    rate: u64,
    cancelled: &AtomicBool,
) -> Result<UploadOutcome> {
    let context = package
        .checkpoint_context
        .as_ref()
        .ok_or(Error::Configuration)?;
    let document = send(
        http,
        package,
        Operation::Document {
            checkpoint_id: checkpoint_id.into(),
        },
    )?;
    let (_, manifest) =
        checkpoints::validate_document(&document, Some(context), Some(checkpoint_id))
            .map_err(|_| Error::Binding)?;
    let generation = manifest.generation.clone();
    let parts = archive::parts(&manifest.files).map_err(|_| Error::Binding)?;
    let mut open: Option<(usize, File)> = None;
    let started = Instant::now();
    let mut sent = 0u64;
    let mut start = 0u64;
    let mut expired = 0;
    let mut part_crc64 = Vec::with_capacity(parts.len());
    let mut hashes: Vec<Sha256> = manifest.files.iter().map(|_| Sha256::new()).collect();
    while start < parts.len() as u64 {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(UploadOutcome::Cancelled);
        }
        let reply = send(
            http,
            package,
            Operation::Upload {
                checkpoint_id: checkpoint_id.into(),
                start,
            },
        )?;
        if reply["archived"] == true {
            return Ok(UploadOutcome::Archived(generation));
        }
        let tickets = reply["tickets"].as_array().ok_or(Error::Binding)?;
        if reply["parts"] != parts.len() as u64 || tickets.is_empty() {
            return Err(Error::Binding);
        }
        for batch in tickets.chunks(PARALLEL_UPLOAD_PARTS) {
            if cancelled.load(Ordering::Relaxed) {
                return Ok(UploadOutcome::Cancelled);
            }
            let mut prepared_batch = Vec::with_capacity(batch.len());
            for (offset_in_batch, ticket) in batch.iter().enumerate() {
                let part_idx = (start as usize)
                    .checked_add(offset_in_batch)
                    .ok_or(Error::Binding)?;
                let part = parts.get(part_idx).ok_or(Error::Binding)?;
                let record = &manifest.files[part.file];
                if part.bytes == 0
                    || part.bytes > PART_BYTES
                    || ticket["index"] != part.index
                    || ticket["file"] != record.path.as_str()
                    || ticket["part"] != part.part
                    || ticket["offset"] != part.offset
                    || ticket["bytes"] != part.bytes
                {
                    return Err(Error::Binding);
                }
                let (uri, kind) = object_url(ticket, true)?;
                if open.as_ref().is_none_or(|(file, _)| *file != part.file) {
                    let Some(file) = open_for_upload(state_root, &manifest, &record.path)? else {
                        return Ok(UploadOutcome::Vanished(generation));
                    };
                    if file
                        .metadata()
                        .map_err(crate::managed::storage_failure!())?
                        .len()
                        != record.bytes
                    {
                        return Err(Error::Binding);
                    }
                    open = Some((part.file, file));
                }
                let (_, file) = open.as_mut().ok_or(Error::Binding)?;
                let mut chunk = vec![0u8; part.bytes as usize];
                file.seek(SeekFrom::Start(part.offset))
                    .map_err(crate::managed::storage_failure!())?;
                file.read_exact(&mut chunk)
                    .map_err(crate::managed::storage_failure!())?;
                let crc = archive::crc64(&chunk);
                prepared_batch.push((part, uri, kind, chunk, crc));
            }
            let outcomes: Vec<Result<bool>> = if prepared_batch.len() <= 1 {
                prepared_batch
                    .iter()
                    .map(|(_, uri, kind, chunk, crc)| put(http, uri, *kind, chunk, *crc))
                    .collect()
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = prepared_batch
                        .iter()
                        .map(|(_, uri, kind, chunk, crc)| {
                            let kind = *kind;
                            let crc = *crc;
                            scope.spawn(move || put(http, uri, kind, chunk, crc))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or(Err(Error::Uncertain)))
                        .collect()
                })
            };
            let mut batch_expired = false;
            for ((part, _, _, chunk, crc), outcome) in prepared_batch.into_iter().zip(outcomes) {
                if !outcome? {
                    expired += 1;
                    if expired > 3 {
                        return Err(Error::Uncertain);
                    }
                    batch_expired = true;
                    break;
                }
                // Counted once each, in part order, only after the store accepted the part.
                part_crc64.push(crc);
                hashes[part.file].update(&chunk);
                expired = 0;
                sent += part.bytes;
                start += 1;
                pace(started, sent, rate);
                if start == parts.len() as u64 || start % 16 == 0 {
                    eprintln!(
                        "ML_EXPD_CHECKPOINT_ARCHIVE=PROGRESS {checkpoint_id} parts={start}/{} bytes={sent}",
                        parts.len()
                    );
                }
            }
            if batch_expired {
                break;
            }
        }
    }
    let file_sha256: Vec<String> = hashes
        .into_iter()
        .map(|hash| format!("{:x}", hash.finalize()))
        .collect();
    // Bytes that changed on backend storage since registration are not offered.
    if manifest
        .files
        .iter()
        .zip(&file_sha256)
        .any(|(record, sha)| record.sha256 != *sha)
    {
        eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=LOCAL_SHA256_DIFFERS {checkpoint_id}");
        return Err(Error::Binding);
    }
    let done = send(
        http,
        package,
        Operation::Complete {
            checkpoint_id: checkpoint_id.into(),
            part_crc64,
            file_sha256,
        },
    )?;
    if done["archived"] == true {
        Ok(UploadOutcome::Archived(generation))
    } else {
        Ok(UploadOutcome::Cancelled)
    }
}

/// One pass over this Attempt's registered checkpoints, newest first. True when every
/// remaining one has a verified copy. `given_up` keeps the ones whose files are not all
/// here, so a later pass in the same process does not read them again.
fn pass(
    package: &Package,
    cancelled: &AtomicBool,
    given_up: &mut BTreeSet<String>,
) -> Result<bool> {
    let Some(context) = &package.checkpoint_context else {
        return Ok(true);
    };
    if !package.checkpoint_archive {
        return Ok(true);
    }
    let http = client()?;
    let listed = send(&http, package, Operation::List)?;
    let rate = listed["max_bytes_per_second"].as_u64().unwrap_or(0);
    let rows = listed["checkpoints"].as_array().ok_or(Error::Binding)?;
    let highest_step = rows
        .iter()
        .filter_map(|row| row["step"].as_u64())
        .max()
        .unwrap_or(0);
    let mut pending = rows
        .iter()
        .filter(|row| row["archived"] != true)
        .map(|row| {
            Ok((
                row["step"].as_u64().ok_or(Error::Binding)?,
                row["checkpoint_id"]
                    .as_str()
                    .ok_or(Error::Binding)?
                    .to_owned(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    if pending.is_empty() {
        return Ok(true);
    }
    pending.sort();
    let state_path = Path::new(&context.state_root);
    let state_root =
        Directory::open(state_path, false).map_err(crate::managed::storage_failure!())?;
    let mut complete = true;
    for (step, id) in pending.into_iter().rev() {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(false);
        }
        if given_up.contains(&id) {
            complete = false;
            continue;
        }
        if package.checkpoint_archive_final_only && step < highest_step {
            match send(
                &http,
                package,
                Operation::WithdrawVanished {
                    checkpoint_id: id.clone(),
                },
            ) {
                Ok(_) => {
                    eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=SKIPPED_FINAL_ONLY step={step} {id}");
                }
                Err(error) => {
                    complete = false;
                    given_up.insert(id.clone());
                    eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED step={step} {id}: {error}");
                }
            }
            continue;
        }
        match upload(&http, package, &state_root, &id, rate, cancelled) {
            Ok(UploadOutcome::Archived(generation)) => {
                crate::checkpoint_scanner::cleanup_staging(state_path, &generation);
                eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=VERIFIED step={step} {id}");
            }
            Ok(UploadOutcome::Cancelled) => complete = false,
            Ok(UploadOutcome::Vanished(generation)) => {
                crate::checkpoint_scanner::cleanup_staging(state_path, &generation);
                if step < highest_step {
                    match send(
                        &http,
                        package,
                        Operation::WithdrawVanished {
                            checkpoint_id: id.clone(),
                        },
                    ) {
                        Ok(_) => {
                            eprintln!(
                                "ML_EXPD_CHECKPOINT_ARCHIVE=SKIPPED_VANISHED step={step} {id}"
                            );
                        }
                        Err(error) => {
                            complete = false;
                            given_up.insert(id.clone());
                            eprintln!(
                                "ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED step={step} {id}: {error}"
                            );
                        }
                    }
                } else {
                    complete = false;
                    given_up.insert(id.clone());
                    eprintln!(
                        "ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED step={step} {id}: latest checkpoint files missing"
                    );
                }
            }
            Err(error) => {
                complete = false;
                if matches!(error, Error::Storage { .. } | Error::Binding) {
                    given_up.insert(id.clone());
                }
                eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED step={step} {id}: {error}");
            }
        }
    }
    Ok(complete)
}

/// Tell the server this sync delivered the state as it is now and every copy exists.
pub fn report_synced(package: &Package) -> Result<bool> {
    let reply = send(&client()?, package, Operation::Synced)?;
    Ok(reply["recorded"] == true)
}

/// Whether this Attempt still has at least one registered checkpoint without a
/// verified object-store copy.
pub fn has_pending(package: &Package) -> Result<bool> {
    if !package.checkpoint_archive || package.checkpoint_context.is_none() {
        return Ok(false);
    }
    let http = client()?;
    let listed = send(&http, package, Operation::List)?;
    let rows = listed["checkpoints"].as_array().ok_or(Error::Binding)?;
    Ok(rows.iter().any(|row| row["archived"] != true))
}

/// Copy every registered checkpoint that has no verified copy yet. True when all have one.
pub fn archive(package: &Package, cancelled: &AtomicBool) -> Result<bool> {
    pass(package, cancelled, &mut BTreeSet::new())
}

/// Serialize detached background checkpoint uploads across consecutive Agent runs sharing
/// `package.root` so multiple background archivers do not contend for uplink bandwidth.
pub fn archive_serialized(package: &Package, cancelled: &AtomicBool) -> Result<bool> {
    let _guard = Directory::open(&package.root, false).ok().and_then(|root| {
        root.lock(
            OsStr::new(".checkpoint-archive.lock"),
            ml_exp_io::directory::LockOptions {
                create: true,
                shared: false,
                write: false,
                wait: ml_exp_io::directory::Wait::Until {
                    deadline: Instant::now() + Duration::from_secs(12 * 3600),
                    cancelled: Some(cancelled),
                },
            },
        )
        .ok()
    });
    archive(package, cancelled)
}

/// The copy beside training: watches `checkpoint_glob` and `.checkpoint-register-queue/`
/// off the training thread every few seconds, wakes the metadata sender when a new
/// checkpoint is ready, and uploads pending checkpoints to OSS.
pub fn beside_training(
    package: &Package,
    stop: &AtomicBool,
    cancelled: &AtomicBool,
    wake: &(std::sync::Mutex<()>, std::sync::Condvar),
) {
    let mut given_up = BTreeSet::new();
    let mut scanner = crate::checkpoint_scanner::Scanner::default();
    let state_dir = package
        .checkpoint_context
        .as_ref()
        .map(|ctx| Path::new(&ctx.state_root));
    let mut seconds_since_pass = PASS_SECONDS;
    while !stop.load(Ordering::Relaxed) && !cancelled.load(Ordering::Relaxed) {
        if let Some(dir) = state_dir {
            if scanner.poll(dir, package.checkpoint_glob.as_deref(), false) {
                if let Ok(_guard) = wake.0.lock() {
                    wake.1.notify_all();
                }
                // Give the exchange sender a short window to register the new checkpoint
                // before kicking off the OSS upload pass immediately.
                for _ in 0..12 {
                    if stop.load(Ordering::Relaxed) || cancelled.load(Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
                seconds_since_pass = PASS_SECONDS;
            }
        }
        if package.checkpoint_archive
            && !package.checkpoint_archive_final_only
            && seconds_since_pass >= PASS_SECONDS
        {
            if let Err(error) = pass(package, cancelled, &mut given_up) {
                eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED {error}");
            }
            seconds_since_pass = 0;
        }
        for _ in 0..SCAN_SECONDS {
            if stop.load(Ordering::Relaxed) || cancelled.load(Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(Duration::from_secs(1));
            seconds_since_pass = seconds_since_pass.saturating_add(1);
        }
    }
}

enum ReadTickets<'a> {
    Cloud(&'a Package),
    Slurm(&'a ml_exp_core::slurm::staging::Transfer),
}

/// Write one file of the restored generation from its verified object-store copy.
fn download(
    http: &reqwest::blocking::Client,
    source: ReadTickets<'_>,
    directory: &Directory,
    name: &str,
    record: &FileRecord,
    parts: &[archive::Part],
    cancelled: &AtomicBool,
) -> Result<()> {
    let partial = format!("{name}{PARTIAL_SUFFIX}");
    let mut file = directory
        .create_new_regular(OsStr::new(&partial))
        .map_err(crate::managed::storage_failure!())?;
    let mut hash = Sha256::new();
    let mut written = 0u64;
    let mut index = 0;
    while index < parts.len() {
        if cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        // No verified copy, or none that can be read now: the start stops here.
        let reply = match source {
            ReadTickets::Cloud(package) => send(
                http,
                package,
                Operation::Download {
                    start: parts[index].index,
                },
            )
            .map_err(|_| restore_failed("ARCHIVE_UNAVAILABLE"))?,
            ReadTickets::Slurm(transfer) => {
                let part = parts[index];
                let i = part.index as usize;
                serde_json::json!({"tickets":[{
                    "index": part.index, "file":record.path, "offset":part.offset, "bytes":part.bytes,
                    "url":transfer.urls.get(i).ok_or(Error::Binding)?,
                    "crc64":transfer.receipt.part_crc64.get(i).ok_or(Error::Binding)?,
                }]})
            }
        };
        let tickets = reply["tickets"].as_array().ok_or(Error::Binding)?;
        let before = index;
        for ticket in tickets {
            let Some(part) = parts.get(index) else {
                break;
            };
            if ticket["index"] != part.index
                || ticket["file"] != record.path.as_str()
                || ticket["offset"] != part.offset
                || ticket["bytes"] != part.bytes
            {
                break;
            }
            let (uri, _) = object_url(ticket, false)?;
            let mut count = 0;
            let bytes = loop {
                count += 1;
                let result = http
                    .get(uri.clone())
                    .send()
                    .map_err(|_| ())
                    .and_then(|response| {
                        let status = response.status().as_u16();
                        let length = response.content_length();
                        let mut bytes = Vec::new();
                        response
                            .take(part.bytes + 1)
                            .read_to_end(&mut bytes)
                            .map_err(|_| ())?;
                        Ok((status, length, bytes))
                    });
                match result {
                    Ok((200, Some(length), bytes))
                        if length == part.bytes && bytes.len() as u64 == part.bytes =>
                    {
                        break bytes;
                    }
                    Ok((status, ..)) if status != 200 && !retry::may_pass(status) => {
                        return Err(restore_failed("OBJECT_UNAVAILABLE"));
                    }
                    _ if count >= retry::ATTEMPTS => {
                        return Err(restore_failed("OBJECT_READ_FAILED"));
                    }
                    _ => std::thread::sleep(retry::delay(count)),
                }
            };
            // The part's recorded CRC-64 first: a wrong part is named before the file.
            if ticket["crc64"] != archive::crc64(&bytes) {
                drop(file);
                let _ = directory.remove_staged_regular(OsStr::new(&partial));
                return Err(restore_failed("PART_CRC64_MISMATCH"));
            }
            hash.update(&bytes);
            file.write_all(&bytes)
                .map_err(crate::managed::storage_failure!())?;
            written += part.bytes;
            index += 1;
        }
        if index == before {
            return Err(restore_failed("TICKETS_INVALID"));
        }
    }
    if written != record.bytes || format!("{:x}", hash.finalize()) != record.sha256 {
        drop(file);
        let _ = directory.remove_staged_regular(OsStr::new(&partial));
        return Err(restore_failed("OBJECT_MISMATCH"));
    }
    ml_exp_io::directory::seal_regular(&file, false).map_err(crate::managed::storage_failure!())?;
    drop(file);
    directory
        .publish_regular_as(OsStr::new(&partial), OsStr::new(name))
        .map_err(crate::managed::storage_failure!())
}

/// Copy the original's file within backend storage, hashing what is written. False
/// when it does not hold its registered size and SHA256; nothing is then left behind.
fn copy_local(
    from: &Directory,
    leaf: &str,
    directory: &Directory,
    name: &str,
    record: &FileRecord,
    require_original_sealed: bool,
) -> Result<bool> {
    let Ok(mut source) = from.open_regular_read(OsStr::new(leaf)) else {
        return Ok(false);
    };
    if require_original_sealed && ml_exp_io::directory::require_sealed(&source).is_err() {
        return Ok(false);
    }
    let partial = format!("{name}{PARTIAL_SUFFIX}");
    let mut file = directory
        .create_new_regular(OsStr::new(&partial))
        .map_err(crate::managed::storage_failure!())?;
    let mut hash = Sha256::new();
    let mut total = 0u64;
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = source
            .read(&mut buffer)
            .map_err(crate::managed::storage_failure!())?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        file.write_all(&buffer[..n])
            .map_err(crate::managed::storage_failure!())?;
        total += n as u64;
    }
    if total != record.bytes || format!("{:x}", hash.finalize()) != record.sha256 {
        drop(file);
        directory
            .remove_staged_regular(OsStr::new(&partial))
            .map_err(crate::managed::storage_failure!())?;
        return Ok(false);
    }
    ml_exp_io::directory::seal_regular(&file, false).map_err(crate::managed::storage_failure!())?;
    drop(file);
    directory
        .publish_regular_as(OsStr::new(&partial), OsStr::new(name))
        .map_err(crate::managed::storage_failure!())?;
    Ok(true)
}

fn seal_tree(directory: &Directory, depth: usize) -> Result<()> {
    if depth > 256 {
        return Err(Error::Binding);
    }
    for name in directory
        .entry_names_limited(checkpoints::MAX_FILES)
        .map_err(crate::managed::storage_failure!())?
    {
        if let Ok(child) = directory.child(&name, false) {
            seal_tree(&child, depth + 1)?;
        }
    }
    directory
        .source_mode(true)
        .map_err(crate::managed::storage_failure!())
}

mod slurm_sync;
pub use slurm_sync::{sync_slurm, sync_slurm_guarded};

/// Runs on the Slurm gateway before any scheduler action. Never read the
/// foreign state_root, even if the same pathname happens to exist here.
pub fn receive_slurm(reader: impl Read) -> Result<()> {
    use ml_exp_core::slurm::staging;
    let mut bytes = Vec::new();
    reader
        .take(staging::TRANSFER_LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| Error::Binding)?;
    if bytes.len() as u64 > staging::TRANSFER_LIMIT {
        return Err(Error::Binding);
    }
    let transfer: staging::Transfer = serde_json::from_slice(&bytes).map_err(|_| Error::Binding)?;
    let scope = &transfer.scope;
    scope.validate().map_err(|_| Error::Binding)?;
    staging::validate_runs_root(&transfer.runs_root).map_err(|_| Error::Binding)?;
    transfer
        .receipt
        .validate(&transfer.document)
        .map_err(|_| Error::Binding)?;
    let (source, manifest) = checkpoints::validate_document(&transfer.document, None, None)
        .map_err(|_| Error::Binding)?;
    if source.project != scope.project
        || source.run_id == scope.run_id
        || transfer.document["status"] != "REGISTERED"
        || transfer.urls.len() as u64 != transfer.receipt.parts
    {
        return Err(Error::Binding);
    }
    let incoming = staging::incoming_name(&scope.attempt_id, &transfer.receipt.checkpoint_id)
        .map_err(|_| Error::Binding)?;
    let attempts = Directory::open(Path::new(&transfer.runs_root), false)
        .and_then(|root| root.child(OsStr::new(&scope.project), true))
        .and_then(|project| project.child(OsStr::new(&scope.run_id), true))
        .and_then(|run| run.child(OsStr::new("attempts"), true))
        .map_err(crate::managed::storage_failure!())?;
    let _guard = attempts
        .lock(
            OsStr::new(&format!("{incoming}.lock")),
            ml_exp_io::directory::LockOptions {
                create: true,
                ..Default::default()
            },
        )
        .map_err(crate::managed::storage_failure!())?;
    if attempts
        .entry_exists(OsStr::new(&scope.attempt_id))
        .map_err(crate::managed::storage_failure!())?
    {
        return Err(Error::Binding);
    }
    // Rename the writable wrapper across parents. The kernel must update
    // its ".." entry, while the checkpoint tree inside stays sealed.
    let hash = transfer
        .receipt
        .checkpoint_id
        .strip_prefix("checkpoint.")
        .ok_or(Error::Binding)?;
    let target = attempts
        .child(OsStr::new(&incoming), true)
        .and_then(|wrapper| wrapper.child(OsStr::new(hash), true))
        .map_err(crate::managed::storage_failure!())?;
    target
        .source_mode(false)
        .map_err(crate::managed::storage_failure!())?;
    let parts = archive::parts(&manifest.files).map_err(|_| Error::Binding)?;
    let http = client()?;
    let cancelled = AtomicBool::new(false);
    let mut start = 0;
    for (i, record) in manifest.files.iter().enumerate() {
        let (directory, name) = parent(&target, &record.path, true)?;
        let end = start + parts[start..].partition_point(|p| p.file == i);
        let own = &parts[start..end];
        start = end;
        if directory
            .entry_exists(OsStr::new(&name))
            .map_err(crate::managed::storage_failure!())?
        {
            let mut file = directory
                .open_regular_read(OsStr::new(&name))
                .map_err(crate::managed::storage_failure!())?;
            ml_exp_io::directory::require_sealed(&file).map_err(|_| Error::Binding)?;
            if !holds(&mut file, record)? {
                return Err(Error::Binding);
            }
            continue;
        }
        let partial = format!("{name}{PARTIAL_SUFFIX}");
        if directory
            .entry_exists(OsStr::new(&partial))
            .map_err(crate::managed::storage_failure!())?
        {
            directory
                .remove_staged_regular(OsStr::new(&partial))
                .map_err(crate::managed::storage_failure!())?;
        }
        download(
            &http,
            ReadTickets::Slurm(&transfer),
            &directory,
            &name,
            record,
            own,
            &cancelled,
        )?;
    }
    seal_tree(&target, 0)?;
    ml_exp_io::checkpoints::verify_sealed(&target, &manifest).map_err(|_| Error::Binding)?;
    Ok(())
}

/// Give a restoring Attempt its own copy of the generation it resumes from, before
/// training. Nothing here starts training; a copy that cannot be proven stops the start.
pub fn restore(package: &Package, cancelled: &AtomicBool) -> Result<()> {
    let config = &package.config;
    let Some(document) = &config.checkpoint_restore else {
        return Ok(());
    };
    let (source, manifest) =
        checkpoints::validate_document(document, None, None).map_err(|_| Error::Binding)?;
    let plan = checkpoints::restore_plan(document, None).map_err(|_| Error::Binding)?;
    let root = archive::restore_root(&config.attempt_root, &plan.checkpoint_id)
        .map_err(|_| Error::Binding)?;
    let resume = package
        .manifest
        .environment
        .get("RESUME_DIR")
        .ok_or(Error::Binding)?;
    // An Attempt frozen to read the original generation in place has nothing to deliver.
    if archive::resume_state_root(&plan, &config.attempt_root, resume)
        .map_err(|_| Error::Binding)?
        != root.to_str().ok_or(Error::Binding)?
    {
        return Ok(());
    }
    let state = Directory::open(&config.attempt_root.join("state"), false)
        .map_err(crate::managed::storage_failure!())?;
    let restores = state
        .child(OsStr::new(archive::RESTORE_DIRECTORY), true)
        .map_err(crate::managed::storage_failure!())?;
    let target = restores
        .child(root.file_name().ok_or(Error::Binding)?, true)
        .map_err(crate::managed::storage_failure!())?;
    if ml_exp_io::checkpoints::verify_sealed(&target, &manifest).is_ok() {
        eprintln!("ML_EXPD_CHECKPOINT_RESTORE=READY {}", plan.checkpoint_id);
        return Ok(());
    }
    target
        .source_mode(false)
        .map_err(crate::managed::storage_failure!())?;
    let original = Directory::open(Path::new(&source.state_root), false).ok();
    let legacy = manifest.is_legacy();
    let parts = archive::parts(&manifest.files).map_err(|_| Error::Binding)?;
    let mut http = None;
    let (mut linked, mut copied, mut downloaded) = (0, 0, 0);
    for (index, record) in manifest.files.iter().enumerate() {
        if cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let (directory, name) = parent(&target, &record.path, true)?;
        let partial = format!("{name}{PARTIAL_SUFFIX}");
        if directory
            .entry_exists(OsStr::new(&partial))
            .map_err(crate::managed::storage_failure!())?
        {
            directory
                .remove_staged_regular(OsStr::new(&partial))
                .map_err(crate::managed::storage_failure!())?;
        }
        if directory
            .entry_exists(OsStr::new(&name))
            .map_err(crate::managed::storage_failure!())?
        {
            let mut file = directory
                .open_regular_read(OsStr::new(&name))
                .map_err(crate::managed::storage_failure!())?;
            if ml_exp_io::directory::require_sealed(&file).is_ok() && holds(&mut file, record)? {
                continue;
            }
            directory
                .remove_staged_regular(OsStr::new(&name))
                .map_err(crate::managed::storage_failure!())?;
        }
        // The original's file, if it is still there with its registered bytes:
        // for legacy sealed checkpoints a hard link where allowed, else a verified local copy.
        if let Some(original) = &original {
            if let Ok((from, leaf)) = parent(original, &record.path, false) {
                if legacy {
                    match directory.link_regular_from(&from, OsStr::new(&leaf), OsStr::new(&name)) {
                        Ok(()) => {
                            let mut file = directory
                                .open_regular_read(OsStr::new(&name))
                                .map_err(crate::managed::storage_failure!())?;
                            if ml_exp_io::directory::require_sealed(&file).is_ok()
                                && holds(&mut file, record)?
                            {
                                linked += 1;
                                continue;
                            }
                            directory
                                .remove_staged_regular(OsStr::new(&name))
                                .map_err(crate::managed::storage_failure!())?;
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => {
                            eprintln!(
                                "ML_EXPD_CHECKPOINT_RESTORE=LINK_FAILED errno={:?}; copying on backend storage",
                                error.raw_os_error()
                            );
                            if copy_local(&from, &leaf, &directory, &name, record, true)? {
                                copied += 1;
                                continue;
                            }
                        }
                    }
                } else if copy_local(&from, &leaf, &directory, &name, record, false)? {
                    copied += 1;
                    continue;
                }
            }
        }
        if !package.checkpoint_archive {
            return Err(restore_failed("ORIGINAL_UNAVAILABLE"));
        }
        if http.is_none() {
            http = Some(client()?);
        }
        let http = http.as_ref().ok_or(Error::Configuration)?;
        let own: Vec<_> = parts.iter().copied().filter(|p| p.file == index).collect();
        download(
            http,
            ReadTickets::Cloud(package),
            &directory,
            &name,
            record,
            &own,
            cancelled,
        )?;
        downloaded += 1;
    }
    if legacy {
        let generation = target
            .child(OsStr::new("checkpoints"), false)
            .and_then(|d| d.child(OsStr::new(&plan.generation), false))
            .map_err(crate::managed::storage_failure!())?;
        seal_tree(&generation, 0)?;
    } else {
        seal_tree(&target, 0)?;
    }
    eprintln!(
        "ML_EXPD_CHECKPOINT_RESTORE=DELIVERED {} linked={linked} copied={copied} downloaded={downloaded}",
        plan.checkpoint_id
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    fn context(root: &Path, attempt: &str) -> checkpoints::Context {
        checkpoints::Context {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: attempt.into(),
            source_id: format!("source.{}", "a".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            storage_scope: format!("sha256:{}", "c".repeat(64)),
            state_root: root
                .join(format!("demo/train/{attempt}/state"))
                .to_str()
                .unwrap()
                .into(),
        }
    }

    #[test]
    fn a_restore_links_the_originals_sealed_file_and_then_finds_its_copy_ready() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let root = temp.path().join("runs");
        let original = root.join("demo/train/attempt-001/state/checkpoints/s1");
        std::fs::create_dir_all(&original).unwrap();
        std::fs::create_dir_all(root.join("demo/train/attempt-002/state")).unwrap();
        let bytes = b"weights".to_vec();
        std::fs::write(original.join("model.bin"), &bytes).unwrap();
        std::fs::set_permissions(
            original.join("model.bin"),
            std::fs::Permissions::from_mode(0o400),
        )
        .unwrap();
        let ready = json!({"step":1,"files":[{"path":"checkpoints/s1/model.bin","bytes":bytes.len(),
            "sha256":format!("{:x}", Sha256::digest(&bytes))}]});
        let document = checkpoints::register(
            &checkpoints::document(&context(&root, "attempt-001"), &ready).unwrap(),
            "2026-11-08T00:00:00Z",
        )
        .unwrap();
        let mut package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
            root: root.to_str().unwrap(),
            project: "demo",
            run: "train",
            attempt: "attempt-002",
            workdir: temp.path().to_str().unwrap(),
            argv: &["/bin/true".into()],
            timeout_seconds: 60,
            worker_sha256: &format!("sha256:{}", "a".repeat(64)),
            storage: ml_exp_core::cloud::launch::StorageLayout {
                mount: temp.path().into(),
                runs: root.clone(),
                datasets: temp.path().join("datasets"),
            },
            channel: ml_exp_core::cloud::exchange::Channel {
                url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-002".into(),
                token: "b".repeat(64),
            },
        })
        .unwrap();
        package.checkpoint_context = Some(context(&root, "attempt-002"));
        package.checkpoint_archive = true;
        package
            .attach(
                temp.path().join("datasets").to_str().unwrap(),
                Vec::new(),
                Some(document.clone()),
            )
            .unwrap();
        let hex = &document["checkpoint_id"].as_str().unwrap()["checkpoint.".len()..];
        let own = root.join(format!("demo/train/attempt-002/state/.restore/{hex}"));
        assert_eq!(
            package.manifest.environment["RESUME_DIR"],
            own.join("checkpoints/s1").to_str().unwrap()
        );
        restore(&package, &AtomicBool::new(false)).unwrap();
        let copy = own.join("checkpoints/s1/model.bin");
        assert_eq!(
            std::fs::metadata(&copy).unwrap().ino(),
            std::fs::metadata(original.join("model.bin")).unwrap().ino()
        );
        let (_, manifest) = checkpoints::validate_document(&document, None, None).unwrap();
        ml_exp_io::checkpoints::verify_sealed(&Directory::open(&own, false).unwrap(), &manifest)
            .unwrap();
        // Again, as after a restart: the sealed copy is found and nothing is fetched.
        restore(&package, &AtomicBool::new(false)).unwrap();
        // An Attempt frozen to read the original in place has nothing delivered.
        let mut in_place = package.clone();
        in_place.checkpoint_archive = false;
        in_place
            .attach(
                temp.path().join("datasets").to_str().unwrap(),
                Vec::new(),
                Some(document),
            )
            .unwrap();
        assert_eq!(
            in_place.manifest.environment["RESUME_DIR"],
            original.to_str().unwrap()
        );
        restore(&in_place, &AtomicBool::new(false)).unwrap();
    }

    #[test]
    fn flexible_checkpoint_restore_copies_and_seals_relative_tree() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let root = temp.path().join("runs");
        let original_state = root.join("demo/train/attempt-001/state");
        std::fs::create_dir_all(original_state.join("work/train/checkpoints")).unwrap();
        std::fs::create_dir_all(root.join("demo/train/attempt-002/state")).unwrap();
        let pt_bytes = b"model-weights-1000".to_vec();
        let cfg_bytes = b"lr: 3e-4\n".to_vec();
        std::fs::write(
            original_state.join("work/train/checkpoints/step_0001000.pt"),
            &pt_bytes,
        )
        .unwrap();
        std::fs::write(original_state.join("work/train/config.yaml"), &cfg_bytes).unwrap();
        let ready = json!({
            "step": 1000,
            "files": [
                {"path": "work/train/checkpoints/step_0001000.pt", "bytes": pt_bytes.len(), "sha256": format!("{:x}", Sha256::digest(&pt_bytes))},
                {"path": "work/train/config.yaml", "bytes": cfg_bytes.len(), "sha256": format!("{:x}", Sha256::digest(&cfg_bytes))}
            ]
        });
        let document = checkpoints::register(
            &checkpoints::document(&context(&root, "attempt-001"), &ready).unwrap(),
            "2026-11-08T00:00:00Z",
        )
        .unwrap();
        let mut package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
            root: root.to_str().unwrap(),
            project: "demo",
            run: "train",
            attempt: "attempt-002",
            workdir: temp.path().to_str().unwrap(),
            argv: &["/bin/true".into()],
            timeout_seconds: 60,
            worker_sha256: &format!("sha256:{}", "a".repeat(64)),
            storage: ml_exp_core::cloud::launch::StorageLayout {
                mount: temp.path().into(),
                runs: root.clone(),
                datasets: temp.path().join("datasets"),
            },
            channel: ml_exp_core::cloud::exchange::Channel {
                url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-002".into(),
                token: "b".repeat(64),
            },
        })
        .unwrap();
        package.checkpoint_context = Some(context(&root, "attempt-002"));
        package.checkpoint_archive = true;
        package
            .attach(
                temp.path().join("datasets").to_str().unwrap(),
                Vec::new(),
                Some(document.clone()),
            )
            .unwrap();
        let hex = &document["checkpoint_id"].as_str().unwrap()["checkpoint.".len()..];
        let own = root.join(format!("demo/train/attempt-002/state/.restore/{hex}"));
        assert_eq!(
            package.manifest.environment["RESUME_DIR"],
            own.to_str().unwrap()
        );
        restore(&package, &AtomicBool::new(false)).unwrap();
        assert_eq!(
            std::fs::read(own.join("work/train/checkpoints/step_0001000.pt")).unwrap(),
            pt_bytes
        );
        assert_eq!(
            std::fs::read(own.join("work/train/config.yaml")).unwrap(),
            cfg_bytes
        );
        let (_, manifest) = checkpoints::validate_document(&document, None, None).unwrap();
        ml_exp_io::checkpoints::verify_sealed(&Directory::open(&own, false).unwrap(), &manifest)
            .unwrap();
    }
}

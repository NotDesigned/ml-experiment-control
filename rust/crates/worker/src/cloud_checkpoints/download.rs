//! Fetch and prove a checkpoint.
use super::*;

/// The copy beside training: watches `checkpoint_glob` and `.checkpoint-register-queue/`
/// off the training thread every few seconds, wakes the metadata sender when a new
/// checkpoint is ready, and uploads pending checkpoints to OSS. Returns the scanner, which
/// knows what the scans after training may skip.
pub fn beside_training(
    package: &Package,
    stop: &AtomicBool,
    cancelled: &AtomicBool,
    wake: &(std::sync::Mutex<()>, std::sync::Condvar),
) -> crate::checkpoint_scanner::Scanner {
    let mut given_up = BTreeSet::new();
    let mut scanner = crate::checkpoint_scanner::Scanner::default();
    let state_dir = package
        .checkpoint_context
        .as_ref()
        .map(|ctx| Path::new(&ctx.state_root));
    let mut seconds_since_pass = PASS_SECONDS;
    while !stop.load(Ordering::Relaxed) && !cancelled.load(Ordering::Relaxed) {
        if let Some(dir) = state_dir {
            if scanner.free(|| crate::cloud_exchange::marker(package))
                && scanner.poll(dir, package.checkpoint_glob.as_deref(), false)
            {
                if let Ok(_guard) = wake.0.lock() {
                    wake.1.notify_all();
                }
                // Give the exchange sender a short window to register the new checkpoint
                // before kicking off the OSS upload pass immediately.
                for _ in 0..12 {
                    if stop.load(Ordering::Relaxed) || cancelled.load(Ordering::Relaxed) {
                        return scanner;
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
                return scanner;
            }
            std::thread::sleep(Duration::from_secs(1));
            seconds_since_pass = seconds_since_pass.saturating_add(1);
        }
    }
    scanner
}

pub(super) enum ReadTickets<'a> {
    Cloud(&'a Package),
    Slurm(&'a ml_exp_core::slurm::staging::Transfer),
}

/// Write one file of the restored generation from its verified object-store copy.
pub(super) fn download(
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
pub(super) fn copy_local(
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

pub(super) fn seal_tree(directory: &Directory, depth: usize) -> Result<()> {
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

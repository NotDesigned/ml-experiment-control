//! Copy registered checkpoints to the object store.
use super::*;

/// Send every part of one registered checkpoint, computing each part's CRC-64 and each
/// file's SHA256 from the bytes sent, then have the server check them against the
/// object store and the registered document.
pub(super) fn upload(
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
pub(super) fn pass(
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

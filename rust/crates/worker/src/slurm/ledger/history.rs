//! Read a fixed metrics filename through a retained shared-storage capability.
//! This operation cannot invoke a scheduler, launch a worker or select a path.
use super::*;
use ml_exp_core::managed::{
    evidence::{Observation, Phase},
    history::{self, Cursor, Page},
};
use sha2::{Digest, Sha256};
use std::fs::Metadata;
use std::io::{Read, Seek};
use std::os::unix::fs::MetadataExt;

fn prefix_hash(
    file: &mut File,
    mut remaining: u64,
    mut after_chunk: impl FnMut(&File),
) -> Result<Sha256> {
    file.rewind()?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 16384];
    while remaining > 0 {
        let n = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..n])?;
        hash.update(&buffer[..n]);
        remaining -= n as u64;
        after_chunk(file);
    }
    Ok(hash)
}

fn unchanged(before: &Metadata, after: &Metadata) -> bool {
    before.len() == after.len()
        && before.mtime() == after.mtime()
        && before.mtime_nsec() == after.mtime_nsec()
        && before.ctime() == after.ctime()
        && before.ctime_nsec() == after.ctime_nsec()
}

fn checked_growth(file: &File, previous: &Metadata) -> Result<Metadata> {
    let current = file.metadata()?;
    if current.dev() != previous.dev()
        || current.ino() != previous.ino()
        || (current.len() <= previous.len() && !unchanged(previous, &current))
    {
        return Err(Error::Metadata);
    }
    Ok(current)
}

// The SDK keeps a lifetime flock for single-writer ownership. Use a
// separate attempt lock for the short validation window. Older writers
// may ignore it, so even growth invalidates this last comparison.
fn verify_stable_prefix(
    file: &mut File,
    previous: &Metadata,
    end: u64,
    digest: &[u8],
    after_chunk: impl FnMut(&File),
) -> Result<()> {
    let frozen = checked_growth(file, previous)?;
    if &prefix_hash(file, end, after_chunk)?.finalize()[..] != digest
        || !unchanged(&frozen, &file.metadata()?)
    {
        return Err(Error::Metadata);
    }
    Ok(())
}

fn validation_lock(attempt: &Directory) -> Result<Option<FileLock>> {
    let name = OsStr::new("python-sdk");
    if !attempt.entry_exists(name)? {
        return Ok(None);
    }
    let sdk = attempt.child(name, false)?;
    let lock = OsStr::new("metrics.lock");
    if !sdk.entry_exists(lock)? {
        return Ok(None);
    }
    Ok(Some(sdk.lock(
        lock,
        LockOptions {
            shared: true,
            ..Default::default()
        },
    )?))
}

#[cfg(test)]
fn read_history_page(
    file: &mut File,
    before: &Metadata,
    start: Option<&Cursor>,
    phase: Phase,
    config_sha256: String,
) -> Result<Page> {
    read_history_page_with_recheck(file, before, start, phase, config_sha256, None, |_| {})
}

fn read_history_page_with_recheck(
    file: &mut File,
    before: &Metadata,
    start: Option<&Cursor>,
    phase: Phase,
    config_sha256: String,
    attempt: Option<&Directory>,
    mut after_recheck_chunk: impl FnMut(&File),
) -> Result<Page> {
    let offset = start.map_or(0, |v| v.offset_bytes);
    if offset > before.len() || start.is_some_and(|c| c.inode != before.ino()) {
        return Err(Error::Metadata);
    }
    let mut hash = prefix_hash(file, offset, |_| {})?;
    if start.is_some_and(|c| format!("sha256:{:x}", hash.clone().finalize()) != c.prefix_sha256) {
        return Err(Error::Metadata);
    }
    let count = (before.len() - offset).min(history::PAGE_BYTES as u64) as usize;
    let mut bytes = vec![0; count];
    file.read_exact(&mut bytes)?;
    hash.update(&bytes);
    let end = offset + count as u64;
    let digest = hash.finalize();
    let after = checked_growth(file, before)?;
    if after.len() > before.len() {
        // Recheck exactly the cursor prefix plus this page. A live writer
        // can keep extending the tail without moving this snapshot boundary.
        if phase != Phase::Started
            || prefix_hash(file, end, &mut after_recheck_chunk)?.finalize() != digest
        {
            return Err(Error::Metadata);
        }
        let checked = checked_growth(file, &after)?;
        if checked.len() > after.len() {
            if prefix_hash(file, end, &mut after_recheck_chunk)?.finalize() != digest {
                return Err(Error::Metadata);
            }
            let last = checked_growth(file, &checked)?;
            if last.len() > checked.len() {
                let _guard = attempt.map(validation_lock).transpose()?.flatten();
                verify_stable_prefix(file, &last, end, &digest, after_recheck_chunk)?;
            }
        }
    }
    let page = Page {
        contract: history::CONTRACT.into(),
        config_sha256,
        start: start.cloned(),
        next: Cursor {
            inode: before.ino(),
            offset_bytes: end,
            prefix_sha256: format!("sha256:{digest:x}"),
        },
        bytes,
        total_bytes: before.len(),
        process_finished: phase == Phase::Finished,
        missing_after_finish: false,
    };
    page.validate(start)?;
    Ok(page)
}
// A bounded walk of state/ can cover a different number of entries on
// each sample, even for a finished job. Only the launch and process evidence
// must match. Metrics still have independent cursor, hash and file checks.
fn stable_worker(before: &Observation, after: &Observation) -> Result<()> {
    if !before.same_terminal_evidence(after) {
        return Err(Error::Metadata);
    }
    Ok(())
}

impl Helper {
    pub(super) fn metric_history(
        &self,
        request: &Request,
        snapshot: &Snapshot,
        _lock: &Lock,
    ) -> Result<ReplyOutcome> {
        let Some(receipt) = &snapshot.receipt else {
            return Ok(ReplyOutcome::Unknown {
                reason: UnknownReason::SubmitStarted,
            });
        };
        if request.requested_job_id() != Some(receipt.job_id.as_str()) {
            return Ok(ReplyOutcome::Rejected {
                code: Rejection::IdentityConflict,
            });
        }
        self.verify_issued(request.intent())?;
        let read = || -> Result<Page> {
            let (plan, directories) =
                self.observe_shared(request.intent(), &snapshot.directory, false)?;
            let package = &plan.managed;
            let worker = crate::managed::sample(&package.config).map_err(|_| Error::Metadata)?;
            let outputs = directories[3].child(OsStr::new("outputs"), false)?;
            if !outputs.entry_exists(OsStr::new("metrics.jsonl"))?
                && worker.phase == Phase::Finished
                && request.history_cursor().is_none()
            {
                self.observe_shared(request.intent(), &snapshot.directory, false)?;
                let after = crate::managed::sample(&package.config).map_err(|_| Error::Metadata)?;
                stable_worker(&worker, &after)?;
                if outputs.entry_exists(OsStr::new("metrics.jsonl"))? {
                    return Err(Error::Metadata);
                }
                let page = Page {
                    contract: history::CONTRACT.into(),
                    config_sha256: helper::sha256_bytes(&package.config_bytes()?),
                    start: None,
                    next: Cursor {
                        inode: 0,
                        offset_bytes: 0,
                        prefix_sha256: helper::sha256_bytes(&[]),
                    },
                    bytes: Vec::new(),
                    total_bytes: 0,
                    process_finished: true,
                    missing_after_finish: true,
                };
                page.validate(None)?;
                return Ok(page);
            }
            let mut file = outputs.open_regular_read(OsStr::new("metrics.jsonl"))?;
            let before = file.metadata()?;
            let page = read_history_page_with_recheck(
                &mut file,
                &before,
                request.history_cursor(),
                worker.phase,
                helper::sha256_bytes(&package.config_bytes()?),
                Some(&directories[3]),
                |_| {},
            )?;
            self.observe_shared(request.intent(), &snapshot.directory, false)?;
            let after_worker =
                crate::managed::sample(&package.config).map_err(|_| Error::Metadata)?;
            stable_worker(&worker, &after_worker)?;
            Ok(page)
        };
        let result = match read() {
            Ok(page) => ReplyOutcome::MetricHistory {
                page: Box::new(page),
            },
            Err(_) => ReplyOutcome::Unknown {
                reason: UnknownReason::StorageUnavailable,
            },
        };
        self.verify_issued(request.intent())?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_only_locks_an_existing_attempt_sdk_lock() {
        let root = tempfile::tempdir().unwrap();
        let attempt = Directory::open(root.path(), false).unwrap();
        let sdk = attempt.create_new_child(OsStr::new("python-sdk")).unwrap();
        let name = OsStr::new("metrics.lock");
        assert!(validation_lock(&attempt).unwrap().is_none());
        assert!(!sdk.entry_exists(name).unwrap());
        sdk.create_lock_file(name).unwrap();
        let writer = || {
            sdk.lock(
                name,
                LockOptions {
                    write: true,
                    ..Default::default()
                },
            )
        };
        let reader = validation_lock(&attempt).unwrap().unwrap();
        assert_eq!(writer().unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
        drop(reader);
        let _writer = writer().unwrap();
        assert!(validation_lock(&attempt).is_err());
    }

    #[test]
    fn live_history_advances_while_each_prefix_recheck_sees_more_appends() {
        use std::os::unix::fs::FileExt;

        let mut file = tempfile::tempfile().unwrap();
        let config = helper::sha256_bytes(b"config");
        let root = tempfile::tempdir().unwrap();
        let attempt = Directory::open(root.path(), false).unwrap();
        let sdk = attempt.create_new_child(OsStr::new("python-sdk")).unwrap();
        let name = OsStr::new("metrics.lock");
        sdk.create_lock_file(name).unwrap();
        let writer_lock = || {
            sdk.lock(
                name,
                LockOptions {
                    write: true,
                    ..Default::default()
                },
            )
        };
        let mut expected = Vec::new();
        let mut step = 1;
        let append = |file: &File, bytes: &mut Vec<u8>, step: usize| {
            let line = format!("{{\"global_step\":{step}}}\n");
            file.write_all_at(line.as_bytes(), bytes.len() as u64)
                .unwrap();
            bytes.extend_from_slice(line.as_bytes());
        };
        append(&file, &mut expected, step);
        let initial = file.metadata().unwrap();
        let first =
            read_history_page(&mut file, &initial, None, Phase::Started, config.clone()).unwrap();
        let mut cursor = first.next;
        let mut received = first.bytes;
        let mut backlog = Vec::new();
        while backlog.len() < 2 * history::PAGE_BYTES {
            step += 1;
            backlog.extend_from_slice(format!("{{\"global_step\":{step}}}\n").as_bytes());
        }
        file.write_all_at(&backlog, cursor.offset_bytes).unwrap();
        expected.extend_from_slice(&backlog);

        for _ in 0..2 {
            let snapshot = file.metadata().unwrap();
            step += 1;
            append(&file, &mut expected, step);
            let mut writes = 0;
            let mut blocked = 0;
            let page = read_history_page_with_recheck(
                &mut file,
                &snapshot,
                Some(&cursor),
                Phase::Started,
                config.clone(),
                Some(&attempt),
                |writer| {
                    let _lock = match writer_lock() {
                        Ok(lock) => lock,
                        Err(error) => {
                            assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
                            blocked += 1;
                            return;
                        }
                    };
                    step += 1;
                    append(writer, &mut expected, step);
                    writes += 1;
                },
            )
            .unwrap();
            assert!(writes > 1);
            assert_eq!(blocked, (page.next.offset_bytes as usize).div_ceil(16384));
            // The pending append resumes as soon as final validation ends.
            let _lock = writer_lock().unwrap();
            step += 1;
            append(&file, &mut expected, step);
            assert_eq!(page.total_bytes, snapshot.len());
            assert_eq!(
                page.next.offset_bytes,
                cursor.offset_bytes + history::PAGE_BYTES as u64
            );
            assert!(!page.complete());
            received.extend(page.bytes);
            cursor = page.next;
            assert_eq!(cursor.prefix_sha256, helper::sha256_bytes(&received));
        }
        let final_snapshot = file.metadata().unwrap();
        let last = read_history_page(
            &mut file,
            &final_snapshot,
            Some(&cursor),
            Phase::Finished,
            config,
        )
        .unwrap();
        assert!(last.complete());
        received.extend(last.bytes);
        assert_eq!(received, expected);
    }

    #[test]
    fn live_recheck_rejects_rewrite_of_already_hashed_cursor_bytes_during_growth() {
        reject_rewrite_during_pass(0);
    }

    #[test]
    fn live_recheck_rejects_rewrite_after_first_chunk_of_second_pass() {
        reject_rewrite_during_pass(1);
    }

    fn reject_rewrite_during_pass(pass: usize) {
        use std::os::unix::fs::FileExt;

        let mut file = tempfile::tempfile().unwrap();
        let config = helper::sha256_bytes(b"config");
        file.write_all_at(b"{\"global_step\":1}\n", 0).unwrap();
        let initial = file.metadata().unwrap();
        let saved = read_history_page(&mut file, &initial, None, Phase::Started, config.clone())
            .unwrap()
            .next;
        file.write_all_at(&vec![b'a'; history::PAGE_BYTES], saved.offset_bytes)
            .unwrap();
        let snapshot = file.metadata().unwrap();
        file.write_all_at(b"tail", snapshot.len()).unwrap();

        let rewrite_at = pass * (snapshot.len() as usize).div_ceil(16384) + 1;
        let mut chunks = 0;
        let result = read_history_page_with_recheck(
            &mut file,
            &snapshot,
            Some(&saved),
            Phase::Started,
            config,
            None,
            |writer| {
                chunks += 1;
                if chunks == rewrite_at {
                    writer.write_all_at(b"x", 0).unwrap();
                }
                writer
                    .write_all_at(b"more", writer.metadata().unwrap().len())
                    .unwrap();
            },
        );
        assert!(chunks > 1);
        assert!(chunks >= rewrite_at);
        assert!(matches!(result, Err(Error::Metadata)));
    }

    #[test]
    fn stable_window_rejects_uncoordinated_growth_behind_read_position() {
        use std::os::unix::fs::FileExt;

        let mut file = tempfile::tempfile().unwrap();
        let bytes = vec![b'a'; history::PAGE_BYTES];
        file.write_all_at(&bytes, 0).unwrap();
        let snapshot = file.metadata().unwrap();
        let mut chunks = 0;
        let result = verify_stable_prefix(
            &mut file,
            &snapshot,
            snapshot.len(),
            &Sha256::digest(&bytes),
            |writer| {
                chunks += 1;
                if chunks == 1 {
                    writer.write_all_at(b"x", 0).unwrap();
                    writer.write_all_at(b"tail", snapshot.len()).unwrap();
                }
            },
        );
        assert!(chunks > 1);
        assert!(matches!(result, Err(Error::Metadata)));
    }

    #[test]
    fn live_recheck_rejects_prefix_rewrites_and_loss_of_an_observed_tail() {
        use std::os::unix::fs::FileExt;

        let mut file = tempfile::tempfile().unwrap();
        file.write_all_at(&vec![b'a'; history::PAGE_BYTES], 0)
            .unwrap();
        let snapshot = file.metadata().unwrap();
        file.write_all_at(b"tail", snapshot.len()).unwrap();
        let config = helper::sha256_bytes(b"config");
        // Even a truncation outside the returned page loses observed data.
        assert!(
            read_history_page_with_recheck(
                &mut file,
                &snapshot,
                None,
                Phase::Started,
                config.clone(),
                None,
                |writer| writer.set_len(snapshot.len() + 1).unwrap(),
            )
            .is_err()
        );

        // Grow the tail while overwriting a byte still to be rehashed.
        assert!(
            read_history_page_with_recheck(
                &mut file,
                &snapshot,
                None,
                Phase::Started,
                config,
                None,
                |writer| {
                    writer.write_all_at(b"x", snapshot.len() - 1).unwrap();
                    writer.write_all_at(b"more", snapshot.len() + 1).unwrap();
                },
            )
            .is_err()
        );
    }

    #[test]
    fn live_history_resumes_across_append_without_skipping_or_replaying_bytes() {
        use std::os::unix::fs::FileExt;

        let mut file = tempfile::tempfile().unwrap();
        let config = helper::sha256_bytes(b"config");
        let first = b"{\"step\":1}\n";
        let line = b"{\"step\":2}\n";
        let backlog = line.repeat(history::PAGE_BYTES / line.len() + 2);
        let tail = b"{\"step\":3}\n";
        file.write_all_at(first, 0).unwrap();
        let initial = file.metadata().unwrap();
        let saved = read_history_page(&mut file, &initial, None, Phase::Started, config.clone())
            .unwrap()
            .next;

        file.write_all_at(&backlog, saved.offset_bytes).unwrap();
        let before = file.metadata().unwrap();
        // Deterministically append between snapshot and validation.
        file.write_all_at(tail, before.len()).unwrap();
        let read = |file: &mut File, snapshot: &Metadata, cursor: &Cursor, phase| {
            read_history_page(file, snapshot, Some(cursor), phase, config.clone())
        };
        assert!(read(&mut file, &before, &saved, Phase::Finished).is_err());
        let page = read(&mut file, &before, &saved, Phase::Started).unwrap();
        assert_eq!(page.bytes.len(), history::PAGE_BYTES);
        assert!(!page.complete());
        let current = file.metadata().unwrap();
        let rest = read(&mut file, &current, &page.next, Phase::Finished).unwrap();
        assert!(rest.complete());
        assert_eq!(
            [page.bytes, rest.bytes].concat(),
            [backlog.as_slice(), tail.as_slice()].concat()
        );

        file.write_all_at(b"x", 0).unwrap();
        assert!(read(&mut file, &before, &saved, Phase::Started).is_err());
        file.set_len(saved.offset_bytes - 1).unwrap();
        let truncated = file.metadata().unwrap();
        assert!(read(&mut file, &truncated, &saved, Phase::Started).is_err());
    }

    #[test]
    fn history_tolerates_partial_state_counts_but_requires_same_worker_evidence() {
        let before = Observation {
            contract: ml_exp_core::managed::evidence::CONTRACT.into(),
            identity: ml_exp_core::launch::Identity {
                project: "demo".into(),
                run_id: "eval".into(),
                attempt_id: "attempt-001".into(),
            },
            manifest_sha256: helper::sha256_bytes(b"manifest"),
            phase: Phase::Started,
            safe_to_retry: false,
            receipt: None,
            runtime_environment_sha256: None,
            state_bytes: Some(1739884954),
            state_files: Some(11916),
            fs_avail_bytes: None,
            fs_total_bytes: None,
        };
        let mut after = before.clone();
        after.state_bytes = Some(1746880558);
        after.state_files = Some(12145);
        assert!(stable_worker(&before, &after).is_ok());
        after.phase = Phase::Finished;
        assert!(stable_worker(&before, &after).is_err());
        let finished = after.clone();
        after.state_files = None;
        assert!(stable_worker(&finished, &after).is_ok());
        after.identity.attempt_id = "attempt-002".into();
        assert!(stable_worker(&finished, &after).is_err());
    }
}

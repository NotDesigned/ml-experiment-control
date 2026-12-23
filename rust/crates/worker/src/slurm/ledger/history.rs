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
mod tests;

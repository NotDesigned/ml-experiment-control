//! Read a fixed metrics filename through a retained shared-storage capability.
//! This operation cannot invoke a scheduler, launch a worker or select a path.
use super::*;
use ml_exp_core::managed::{
    evidence::{Observation, Phase},
    history::{self, Cursor, Page},
};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::os::unix::fs::MetadataExt;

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
            let start = request.history_cursor();
            let offset = start.map(|v| v.offset_bytes).unwrap_or(0);
            if offset > before.len() || start.is_some_and(|c| c.inode != before.ino()) {
                return Err(Error::Metadata);
            }
            let mut hash = Sha256::new();
            let mut remaining = offset;
            let mut buffer = [0u8; 16384];
            while remaining > 0 {
                let n = remaining.min(buffer.len() as u64) as usize;
                file.read_exact(&mut buffer[..n])?;
                hash.update(&buffer[..n]);
                remaining -= n as u64;
            }
            if start
                .is_some_and(|c| format!("sha256:{:x}", hash.clone().finalize()) != c.prefix_sha256)
            {
                return Err(Error::Metadata);
            }
            let count = (before.len() - offset).min(history::PAGE_BYTES as u64) as usize;
            let mut bytes = vec![0; count];
            file.read_exact(&mut bytes)?;
            hash.update(&bytes);
            let after = file.metadata()?;
            if before.len() != after.len()
                || before.mtime() != after.mtime()
                || before.mtime_nsec() != after.mtime_nsec()
                || before.ctime() != after.ctime()
                || before.ctime_nsec() != after.ctime_nsec()
            {
                return Err(Error::Metadata);
            }
            self.observe_shared(request.intent(), &snapshot.directory, false)?;
            let after_worker =
                crate::managed::sample(&package.config).map_err(|_| Error::Metadata)?;
            stable_worker(&worker, &after_worker)?;
            let page = Page {
                contract: history::CONTRACT.into(),
                config_sha256: helper::sha256_bytes(&package.config_bytes()?),
                start: start.cloned(),
                next: Cursor {
                    inode: before.ino(),
                    offset_bytes: offset + count as u64,
                    prefix_sha256: format!("sha256:{:x}", hash.finalize()),
                },
                bytes,
                total_bytes: before.len(),
                process_finished: worker.phase == Phase::Finished,
                missing_after_finish: false,
            };
            page.validate(start)?;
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

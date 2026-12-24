//! Fixed-name bounded shared-storage observations. This operation cannot invoke
//! a scheduler tool, initialize a worker, select a checkpoint or start a process.
use super::*;
use ml_exp_core::managed::remote::{Evidence, OBSERVATION_CONTRACT, Problem, Window};
use ml_exp_io::observations::window;

impl Helper {
    /// One read of the Attempt that this receipt names. It must belong to the job asked for,
    /// and its issue record is checked before and after. A failed read proves nothing.
    pub(super) fn read_attempt(
        &self,
        request: &Request,
        snapshot: &Snapshot,
        read: impl FnOnce(&Receipt) -> Result<ReplyOutcome>,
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
        let outcome = read(receipt).unwrap_or(ReplyOutcome::Unknown {
            reason: UnknownReason::StorageUnavailable,
        });
        self.verify_issued(request.intent())?;
        Ok(outcome)
    }

    pub(super) fn worker_observation(
        &self,
        request: &Request,
        snapshot: &Snapshot,
        _lock: &Lock,
    ) -> Result<ReplyOutcome> {
        self.read_attempt(request, snapshot, |receipt| {
            let (plan, directories) =
                self.observe_shared(request.intent(), &snapshot.directory, false)?;
            let package = &plan.managed;
            let (worker, inodes) = crate::managed::sample_with_storage(&package.config)
                .map_err(|_| Error::Metadata)?;
            let outputs = directories[3].child(OsStr::new("outputs"), false);
            let (mut stdout, mut stderr, metrics) = match outputs {
                Ok(outputs) => (
                    window(&outputs, "stdout.log"),
                    window(&outputs, "stderr.log"),
                    window(&outputs, "metrics.jsonl"),
                ),
                Err(_) => (
                    Window::unavailable(Problem::Missing),
                    Window::unavailable(Problem::Missing),
                    Window::unavailable(Problem::Missing),
                ),
            };
            // A second sealed-directory and worker-ledger read fences replacement
            // during sampling. A natural phase transition is retried by refresh.
            self.observe_shared(request.intent(), &snapshot.directory, false)?;
            let after = crate::managed::sample(&package.config).map_err(|_| Error::Metadata)?;
            if !worker.same_terminal_evidence(&after) {
                return Err(Error::Metadata);
            }
            if let Some(receipt) = &worker.receipt {
                for (window, expected) in [
                    (&mut stdout, &receipt.process.stdout_sha256),
                    (&mut stderr, &receipt.process.stderr_sha256),
                ] {
                    if window.problem.is_none()
                        && expected.as_ref().is_some_and(|digest| {
                            helper::sha256_bytes(window.text.as_bytes())[7..] != *digest
                        })
                    {
                        window.problem = Some(Problem::HashMismatch);
                    }
                }
            }
            let value = Evidence {
                contract: OBSERVATION_CONTRACT.into(),
                config_sha256: helper::sha256_bytes(&package.config_bytes()?),
                job_id: receipt.job_id.clone(),
                worker,
                stdout,
                stderr,
                metrics,
            };
            value.validate_config(&package.config)?;
            value.validate_scope(&request.intent().scope, &receipt.job_id)?;
            let evidence = Box::new(value);
            if let Some((fs_avail_inodes, fs_total_inodes)) =
                inodes.filter(|_| request.wants_inodes())
            {
                return Ok(ReplyOutcome::WorkerObservedWithStorage {
                    evidence,
                    fs_avail_inodes,
                    fs_total_inodes,
                });
            }
            Ok(ReplyOutcome::WorkerObserved { evidence })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_core::managed::remote::WINDOW_BYTES;
    #[test]
    fn bounded_unicode_tail_keeps_valid_text_and_diagnoses_interior_corruption() {
        let root = tempfile::tempdir().unwrap();
        let directory = Directory::open(root.path(), false).unwrap();
        let text = "训练进度\n".repeat(WINDOW_BYTES / 4);
        std::fs::write(root.path().join("stdout.log"), text.as_bytes()).unwrap();
        let tail = window(&directory, "stdout.log");
        assert_eq!(tail.problem, Some(Problem::Truncated));
        assert!(tail.offset_bytes > 0);
        assert!(!tail.text.is_empty() && tail.text.len() <= WINDOW_BYTES);
        tail.validate().unwrap();
        std::fs::write(root.path().join("stdout.log"), b"bad\xffutf8").unwrap();
        assert_eq!(
            window(&directory, "stdout.log").problem,
            Some(Problem::InvalidUtf8)
        );
    }
}

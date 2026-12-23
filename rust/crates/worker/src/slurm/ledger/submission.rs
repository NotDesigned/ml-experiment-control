//! Cross the sbatch boundary once.
use super::*;

impl Helper {
    pub(super) fn submit(
        &self,
        request: &Request,
        mut snapshot: Snapshot,
        _lock: &Lock,
        cancelled: &AtomicBool,
    ) -> Result<ReplyOutcome> {
        if let Some(receipt) = &snapshot.receipt {
            return Ok(helper::ledger_outcome(
                &snapshot.record,
                snapshot.start_exists,
                Some(&receipt.job_id),
            )?);
        }
        match helper::submission_gate(request.intent(), &snapshot.record, snapshot.start_exists)? {
            SubmitDecision::StartOnce => {}
            SubmitDecision::ReturnExisting { job_id } => {
                return Ok(ReplyOutcome::Submitted { job_id });
            }
            SubmitDecision::ReconcileRequired => {
                return Ok(ReplyOutcome::Unknown {
                    reason: UnknownReason::SubmitStarted,
                });
            }
        }
        let script = snapshot
            .directory
            .read_regular(OsStr::new(SCRIPT), helper::MAX_METADATA_BYTES as u64)?;
        if helper::sha256_bytes(&script) != request.intent().script_sha256 {
            return Ok(ReplyOutcome::Unknown {
                reason: UnknownReason::MalformedLedger,
            });
        }
        // The last check before anything durable. A failure here leaves the
        // Attempt Prepared, so Submit can run again; after START it could not.
        if self
            .verify_shared(request.intent(), &snapshot.directory)
            .is_err()
        {
            return Ok(ReplyOutcome::Unknown {
                reason: UnknownReason::StorageUnavailable,
            });
        }
        snapshot.directory.publish_new(
            OsStr::new(START),
            &json(&Started {
                version: helper::PROTOCOL_VERSION,
                intent_sha256: request.intent().digest()?,
            })?,
        )?;
        snapshot.record.phase = LedgerPhase::SubmitStarted;
        snapshot
            .directory
            .replace_regular(OsStr::new(STATE), &json(&snapshot.record)?)?;
        self.verify_issued(request.intent())?;
        let argv = vec![
            self.config.sbatch_program.display().to_string(),
            "--parsable".into(),
            // Slurm CLI flags outrank both script directives and input env.
            // Header inspection alone cannot catch every short-option alias.
            format!("--job-name={}", request.intent().scheduler_name),
            format!(
                "--comment={}",
                submission_marker(&request.intent().submission_token)
                    .map_err(|_| Error::Configuration)?
            ),
        ];
        // sbatch accepts the frozen script on stdin. Never ask it to reopen an
        // attacker-replaceable script path after our byte/digest validation.
        let local = process::execute(process::Request {
            argv: &argv,
            cwd: &self.config.root,
            environment: process::Environment::Replace(&self.config.environment),
            stdin: process::Input::Bytes(&script),
            stdout: process::Capture::Memory { limit: 4096 },
            stderr: process::Capture::Memory { limit: 16384 },
            deadline: Instant::now() + self.config.execution_timeout,
            termination_grace: Duration::from_millis(250),
            drain_grace: Duration::from_millis(100),
            cancelled,
        })?;
        self.verify_issued(request.intent())?;
        if local.exit_code != Some(0)
            || local.timed_out
            || local.cancelled
            || local.failure.is_some()
            || !local.stdin_complete
            || !local.stdout.complete
            || local.stdout.truncated
        {
            return Ok(ReplyOutcome::Unknown {
                reason: UnknownReason::UncertainProcessResult,
            });
        }
        let job = match std::str::from_utf8(&local.stdout.bytes)
            .ok()
            .and_then(|text| parse_submit_response(text).ok())
        {
            Some(job) => job,
            None => {
                return Ok(ReplyOutcome::Unknown {
                    reason: UnknownReason::UncertainProcessResult,
                });
            }
        };
        snapshot.directory.publish_new(
            OsStr::new(RECEIPT),
            &json(&Receipt {
                version: helper::PROTOCOL_VERSION,
                intent_sha256: request.intent().digest()?,
                job_id: job.as_str().into(),
            })?,
        )?;
        snapshot.record.phase = LedgerPhase::Submitted {
            job_id: job.as_str().into(),
        };
        snapshot
            .directory
            .replace_regular(OsStr::new(STATE), &json(&snapshot.record)?)?;
        Ok(ReplyOutcome::Submitted {
            job_id: job.as_str().into(),
        })
    }

    /// Submit with `change` applied after the ledger read has passed.
    #[cfg(test)]
    pub(in super::super) fn submit_after(
        &self,
        request: &Request,
        change: impl FnOnce(),
    ) -> Result<ReplyOutcome> {
        let cancelled = AtomicBool::new(false);
        let lock = self.lock(&cancelled)?;
        let ReadLedger::Found(snapshot) = self.read_ledger(request.intent())? else {
            return Err(Error::Bootstrap);
        };
        change();
        self.submit(request, snapshot, &lock, &cancelled)
    }
}

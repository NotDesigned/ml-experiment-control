//! Idempotent preparation before a submission: the worker an Attempt froze, and its
//! code, placed on the cluster's shared storage over the backend's own SSH channel.
//! Each is named by its content, proven where it lands and never replaced, so any
//! number of Runs and Attempts reuse one copy. Nothing here asks the scheduler for
//! anything; the one submission stays in `action.rs`.
use super::*;
use ml_exp_core::slurm::delivery::DeliveryFailure;

fn gateway_failure(stderr: &[u8]) -> Error {
    use crate::backends::slurm::SshDiagnostic;
    Error::DeliveryGateway(
        match crate::backends::slurm::transport::ssh_diagnostic(stderr) {
            SshDiagnostic::ConnectionFailed => DeliveryFailure::ConnectionFailed,
            SshDiagnostic::AuthenticationFailed => DeliveryFailure::AuthenticationFailed,
            SshDiagnostic::HostKeyRejected => DeliveryFailure::HostKeyRejected,
            SshDiagnostic::Unclassified => return Error::DeliveryUnavailable,
        },
    )
}

fn incomplete_delivery(outcome: &process::Outcome) -> Error {
    if outcome.cancelled {
        Error::DeliveryUnavailable
    } else if outcome.timed_out {
        Error::DeliveryGateway(DeliveryFailure::GatewayTimedOut)
    } else if outcome.spawned && !outcome.stdin_complete {
        Error::DeliveryGateway(DeliveryFailure::InputIncomplete)
    } else {
        Error::DeliveryUnavailable
    }
}

// A login notice may precede the receiver's reply. Require the final line
// to be the only protocol record, even when two records would agree.
fn code_answer(stdout: &str) -> Option<&str> {
    let output = stdout.trim_end();
    let (notice, reply) = output.rsplit_once('\n').unwrap_or(("", output));
    if notice.contains("ML_EXPD_") || !reply.starts_with("ML_EXPD_CODE=") {
        return None;
    }
    Some(reply)
}

fn failure_of(error: &Error) -> Option<DeliveryFailure> {
    match error {
        Error::DeliveryGateway(reason) => Some(*reason),
        Error::DeliveryUnavailable => Some(DeliveryFailure::Unconfirmed),
        Error::DeliveryRefused => Some(DeliveryFailure::Refused),
        Error::WorkerUnavailable => Some(DeliveryFailure::WorkerUnavailable),
        _ => None,
    }
}

// One bounded diagnostic per Attempt. A renewed Action never inherits it.
fn decode_failure(bytes: &[u8], slot: &str, action: &str) -> Option<DeliveryFailure> {
    let (saved_slot, saved_action, reason): (String, String, Option<DeliveryFailure>) =
        serde_json::from_slice(bytes).ok()?;
    if saved_slot == slot && saved_action == action {
        reason
    } else {
        None
    }
}
use ml_exp_core::slurm::delivery::{self, Frozen, Settings};
use ml_exp_io::process::{self, Capture, Environment, Input};
use std::{
    io::{Seek, Write},
    time::{Duration, Instant},
};

/// Hashing a worker or a code source on shared storage takes longer than a metadata call.
const CHECK: Duration = Duration::from_secs(600);
/// Up to 64 MiB of code, or a worker, through the gateway.
const TRANSFER: Duration = Duration::from_secs(1200);

/// What one gateway command did. A transport failure is never an answer.
struct Answer {
    succeeded: bool,
    stdout: String,
}
impl Service {
    pub(super) fn supports_scanning(&self, backend: &Backend) -> bool {
        self.checkpoint_polling
            .load(std::sync::atomic::Ordering::Relaxed)
            && backend.profile.kind.is_slurm()
            && backend.worker_binary.is_none()
            && self.delivery_offer(backend).is_some()
    }

    pub(super) fn sync_gateway(
        &self,
        backend: &Backend,
        worker: &str,
        request: ml_exp_core::slurm::staging::CheckpointSync,
        stop: &AtomicBool,
    ) -> Result<ml_exp_core::slurm::staging::SyncResult> {
        use ml_exp_core::slurm::staging;
        let bytes = serde_json::to_vec(&request).map_err(|_| Error::CheckpointConflict)?;
        if bytes.len() as u64 > staging::TRANSFER_LIMIT {
            return Err(Error::DeliveryRefused);
        }
        let answer = self.gateway(
            backend,
            vec![worker.to_owned(), staging::CHECKPOINT_SYNC.into()],
            Input::Bytes(&bytes),
            TRANSFER,
            stop,
        )?;
        if !answer.succeeded {
            return Err(Error::CheckpointUnavailable);
        }
        serde_json::from_str(&answer.stdout).map_err(|_| Error::CheckpointConflict)
    }

    pub(super) fn supports_archive_restore(&self, backend: &Backend) -> bool {
        backend.profile.kind.is_slurm()
            && self.delivery_offer(backend).is_some()
            && self
                .runtime_builder
                .as_ref()
                .is_some_and(|b| b.supports_archive_restore())
    }

    /// Recheck archive custody just before granting access. Nothing in the
    /// submission or the scheduler command contains credentials or URLs.
    pub(super) fn deliver_restore(
        &self,
        backend: &Backend,
        prepared: &Prepared,
        attempt: &Value,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        use ml_exp_core::slurm::staging;
        let Some(frozen_receipt) = attempt.get(staging::ARCHIVE) else {
            return Ok(());
        };
        let builder = self.runtime_builder.as_ref().ok_or(Error::Configuration)?;
        let intent = prepared.request.intent();
        let reference: ml_exp_core::checkpoints::Reference =
            serde_json::from_value(attempt["resume_from"].clone())
                .map_err(|_| Error::CheckpointConflict)?;
        let project = &intent.scope.project;
        let src = self.resolve(project, &reference.run_id)?;
        let snapshot = self
            .evidence
            .snapshot_metadata(&src)
            .map_err(|_| Error::Authority)?;
        let (document, receipt) = if ml_exp_core::records::RunKind::of(&snapshot.run.metadata)
            == ml_exp_core::records::RunKind::Cloud
        {
            builder.archived_checkpoint(project, &intent.target.backend_id, &reference)?
        } else {
            let doc = self.checkpoints(
                project,
                &reference.run_id,
                &reference.attempt_id,
                Some(&reference.checkpoint_id),
            )?;
            let r = self
                .slurm_archive(&doc)?
                .ok_or(Error::CheckpointUnavailable)?;
            (doc, r)
        };
        if document != attempt["native_checkpoint"]
            || json!(receipt) != *frozen_receipt
            || intent.staging.runs_root != backend.profile.run_root
        {
            return Err(Error::CheckpointConflict);
        }
        let frozen = Frozen::from_document(attempt)
            .map_err(|_| Error::Authority)?
            .ok_or(Error::Configuration)?;
        let urls = builder.checkpoint_urls(&document, &receipt)?;
        let transfer = staging::Transfer {
            runs_root: backend.profile.run_root.clone(),
            scope: intent.scope.clone(),
            document,
            receipt,
            urls,
        };
        let bytes = serde_json::to_vec(&transfer).map_err(|_| Error::CheckpointConflict)?;
        if bytes.len() as u64 > staging::TRANSFER_LIMIT {
            return Err(Error::DeliveryRefused);
        }
        let answer = self.gateway(
            backend,
            vec![frozen.worker_path(), staging::RECEIVE.into()],
            Input::Bytes(&bytes),
            TRANSFER,
            cancelled,
        )?;
        if !answer.succeeded || answer.stdout.trim() != staging::RESTORED {
            return Err(Error::DeliveryGateway(DeliveryFailure::CheckpointRestore));
        }
        Ok(())
    }

    /// What a new Run on this backend freezes: its delivery root and this server's
    /// worker. None when either is missing, and then the Run works from its image.
    pub(super) fn delivery_offer(&self, backend: &Backend) -> Option<(Settings, String)> {
        let settings = backend.delivery.clone()?;
        let worker = if let (Some(_), Some(sha)) = (&backend.worker_binary, &backend.worker_sha256)
        {
            sha.clone()
        } else {
            self.runtime_builder.as_ref()?.current_worker()?
        };
        Some((settings, worker))
    }
    /// Whether a Run on this executor may name a code source to deliver.
    pub fn delivers_code(&self, executor: &str) -> bool {
        self.backends
            .get(executor)
            .is_some_and(|backend| self.delivery_offer(backend).is_some())
    }
    /// One fixed command on the gateway: the backend's pinned SSH invocation, with the
    /// helper and its arguments replaced by `tail`.
    fn gateway(
        &self,
        backend: &Backend,
        tail: Vec<String>,
        stdin: Input<'_>,
        timeout: Duration,
        cancelled: &AtomicBool,
    ) -> Result<Answer> {
        let ssh = &backend.ssh;
        ssh.validate().map_err(why!(Error::Configuration))?;
        let mut argv = ssh.argv();
        let at = argv
            .iter()
            .position(|arg| arg == &ssh.helper_path)
            .ok_or(Error::Configuration)?;
        argv.truncate(at);
        argv.extend(tail);
        let environment = ssh.environment();
        let outcome = process::execute(process::Request {
            argv: &argv,
            cwd: &ssh.local_cwd,
            environment: Environment::Replace(&environment),
            stdin,
            stdout: Capture::Memory {
                limit: if argv
                    .last()
                    .is_some_and(|arg| arg == ml_exp_core::slurm::staging::CHECKPOINT_SYNC)
                {
                    ml_exp_core::slurm::staging::TRANSFER_LIMIT as usize
                } else {
                    4096
                },
            },
            stderr: Capture::Memory { limit: 8192 },
            deadline: Instant::now() + timeout,
            termination_grace: ssh.budget.termination_grace,
            drain_grace: ssh.budget.drain_grace,
            cancelled,
        })
        .map_err(why!(Error::DeliveryUnavailable))?;
        if outcome.exit_code == Some(255)
            && outcome.termination_signal.is_none()
            && !outcome.timed_out
            && !outcome.cancelled
        {
            return Err(gateway_failure(&outcome.stderr.bytes));
        }
        if outcome.timed_out
            || outcome.cancelled
            || outcome.failure.is_some()
            || !outcome.stdin_complete
            || !outcome.stdout.complete
            || outcome.stdout.truncated
        {
            crate::why::record(file!(), line!(), &outcome.diagnostic().to_string());
            return Err(incomplete_delivery(&outcome));
        }
        let succeeded = outcome.exit_code == Some(0) && outcome.termination_signal.is_none();
        if !succeeded {
            // The worker names a file that differs, which is what an operator needs.
            crate::why::record(file!(), line!(), &outcome.diagnostic().to_string());
        }
        Ok(Answer {
            succeeded,
            stdout: String::from_utf8(outcome.stdout.bytes)
                .map_err(why!(Error::DeliveryUnavailable))?,
        })
    }
    fn worker_state(
        &self,
        backend: &Backend,
        frozen: &Frozen,
        helper: bool,
        cancelled: &AtomicBool,
    ) -> Result<&'static str> {
        let tail =
            delivery::check_worker(frozen, helper.then_some(backend.ssh.helper_path.as_str()))
                .map_err(why!(Error::Configuration))?;
        let answer = self.gateway(backend, tail, Input::Null, CHECK, cancelled)?;
        match delivery::answer(&answer.stdout).filter(|_| answer.succeeded) {
            Some(delivery::PRESENT) => Ok(delivery::PRESENT),
            Some(delivery::ABSENT) => Ok(delivery::ABSENT),
            Some(delivery::CORRUPT) => Err(Error::DeliveryRefused),
            _ => Err(Error::DeliveryUnavailable),
        }
    }
    /// The exact worker on shared storage, sent from this server's store only when it is
    /// absent. With `helper`, the gateway's fixed helper path is also made this worker.
    pub(super) fn ensure_worker(
        &self,
        backend: &Backend,
        frozen: &Frozen,
        helper: bool,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        if self.worker_state(backend, frozen, helper, cancelled)? == delivery::PRESENT {
            return Ok(());
        }
        let (length, file) = if let Some(pair) = backend.worker_file(&frozen.worker_sha256)? {
            pair
        } else {
            let builder = self
                .runtime_builder
                .as_ref()
                .ok_or(Error::WorkerUnavailable)?;
            builder.worker_file(&frozen.worker_sha256)?
        };
        let tail = delivery::place_worker(frozen).map_err(why!(Error::Configuration))?;
        let answer = self.gateway(
            backend,
            tail,
            Input::File {
                file: &file,
                length,
            },
            TRANSFER,
            cancelled,
        )?;
        if !answer.succeeded || delivery::answer(&answer.stdout) != Some(delivery::PLACED) {
            return Err(Error::DeliveryUnavailable);
        }
        // Placed is what the gateway said; present is what it proves now.
        match self.worker_state(backend, frozen, helper, cancelled)? {
            delivery::PRESENT => Ok(()),
            _ => Err(Error::DeliveryUnavailable),
        }
    }
    /// This server's worker, and the gateway's helper with it, so that a release needs
    /// nothing uploaded by hand. Only where a delivery root is configured.
    pub(super) fn refresh_helper(&self, backend: &Backend, cancelled: &AtomicBool) -> Result<()> {
        let Some((settings, worker)) = self.delivery_offer(backend) else {
            return Ok(());
        };
        let current = settings
            .freeze(&worker, None)
            .map_err(why!(Error::Configuration))?;
        self.ensure_worker(backend, &current, true, cancelled)
    }
    pub(super) fn exec_source(
        &self,
        backend: &Backend,
        project: &str,
        code: &str,
        cancelled: &AtomicBool,
    ) -> Result<String> {
        let (settings, worker) = self.delivery_offer(backend).ok_or(Error::Configuration)?;
        let frozen = settings
            .freeze(&worker, Some(code))
            .map_err(why!(Error::Authority))?;
        // A hit on shared storage does not prove this project owns the source.
        self.sources
            .code_manifest(project, code)
            .map_err(why!(Error::Authority))?;
        let lock = self.delivery_lock(&backend.profile.target.backend_id);
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.ensure_worker(backend, &frozen, false, cancelled)?;
        self.ensure_code(backend, project, &frozen, cancelled)?;
        frozen.workdir().ok_or(Error::Authority)
    }
    fn code_state(
        &self,
        backend: &Backend,
        frozen: &Frozen,
        cancelled: &AtomicBool,
    ) -> Result<bool> {
        let tail = delivery::receive_code(frozen, true).map_err(why!(Error::Configuration))?;
        let answer = self.gateway(backend, tail, Input::Null, CHECK, cancelled)?;
        match (answer.succeeded, code_answer(&answer.stdout)) {
            (true, Some(delivery::CODE_READY)) => Ok(true),
            (true, Some(delivery::CODE_ABSENT)) => Ok(false),
            // The Run's worker ran and refused the copy that is there.
            (false, Some(delivery::CODE_REFUSED)) => Err(Error::DeliveryRefused),
            _ => Err(Error::DeliveryUnavailable),
        }
    }
    /// The Run's code on shared storage: checked first, and sent only when absent. The
    /// gateway proves every file and the whole tree before it publishes the listing.
    fn ensure_code(
        &self,
        backend: &Backend,
        project: &str,
        frozen: &Frozen,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let code = frozen.code_source_id.as_deref().ok_or(Error::Authority)?;
        if self.code_state(backend, frozen, cancelled)? {
            return Ok(());
        }
        let manifest = self
            .sources
            .code_manifest(project, code)
            .map_err(why!(Error::Authority))?;
        let listing = serde_json::to_vec(&manifest).map_err(why!(Error::Configuration))?;
        let size = u32::try_from(listing.len()).map_err(why!(Error::Configuration))?;
        // Spooled to an unnamed file, so that 64 MiB of code is never held in memory.
        let mut file = tempfile::tempfile().map_err(why!(Error::DeliveryUnavailable))?;
        file.write_all(&size.to_be_bytes())
            .map_err(why!(Error::DeliveryUnavailable))?;
        file.write_all(&listing)
            .map_err(why!(Error::DeliveryUnavailable))?;
        self.sources
            .code_content(project, code)
            .map_err(why!(Error::Authority))?
            .each_chunk(|chunk| file.write_all(&chunk))
            .map_err(why!(Error::DeliveryUnavailable))?;
        file.flush().map_err(why!(Error::DeliveryUnavailable))?;
        let length = file
            .stream_position()
            .map_err(why!(Error::DeliveryUnavailable))?;
        let tail = delivery::receive_code(frozen, false).map_err(why!(Error::Configuration))?;
        let answer = self.gateway(
            backend,
            tail,
            Input::File {
                file: &file,
                length,
            },
            TRANSFER,
            cancelled,
        )?;
        match (answer.succeeded, code_answer(&answer.stdout)) {
            (true, Some(delivery::CODE_READY | delivery::CODE_REUSED)) => Ok(()),
            (false, Some(delivery::CODE_REFUSED)) => Err(Error::DeliveryRefused),
            _ => Err(Error::DeliveryUnavailable),
        }
    }
    fn delivery_slot(prepared: &Prepared) -> Result<String> {
        let binding = &prepared.binding;
        Ok(format!(
            "{}.delivery.json",
            native::attempt_slot(&binding.project, &binding.run_id, &binding.attempt_id)?
        ))
    }

    pub(super) fn delivery_failure(&self, prepared: &Prepared) -> Option<DeliveryFailure> {
        let slot = Self::delivery_slot(prepared).ok()?;
        let name = OsStr::new(&slot);
        let identity = self.slots.regular_identity(name).ok()??;
        if !identity.is_private_for(effective_uid()) || identity.mode & 0o077 != 0 {
            return None;
        }
        let bytes = self.slots.read_regular(name, 512).ok()?;
        decode_failure(&bytes, &slot, prepared.plan["action_id"].as_str()?)
    }

    // Called under the backend delivery lock. Diagnostic I/O cannot authorize,
    // prevent or replay a submission, or replace the original delivery error.
    pub(super) fn note_delivery(&self, prepared: &Prepared, result: &Result<()>) -> Result<()> {
        let reason = result.as_ref().err().and_then(failure_of);
        if self.delivery_failure(prepared) == reason {
            return Ok(());
        }
        let binding = &prepared.binding;
        let _guard = self
            .fence
            .existing_observation_guard(&binding.project, &binding.run_id)
            .map_err(why!(Error::Authority))?;
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        let current = self
            .saved_attempt(&binding.project, &binding.run_id, &binding.attempt_id)?
            .ok_or(Error::Authority)?;
        if current.plan["action_id"] != action
            || self.actions.observe(action)?["execution"]["status"] != "PREPARED"
        {
            return Ok(());
        }
        let slot = Self::delivery_slot(prepared)?;
        let bytes =
            serde_json::to_vec(&(&slot, action, reason)).map_err(why!(Error::Configuration))?;
        self.slots
            .replace_regular(OsStr::new(&slot), &bytes)
            .map_err(why!(Error::Uncertain))
    }

    /// Before the one submission of a prepared Attempt. A Run that froze no delivery
    /// works from its image; only the gateway's helper is kept current for it.
    pub(super) fn deliver(
        &self,
        backend: &Backend,
        prepared: &Prepared,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.refresh_helper(backend, cancelled)?;
        let (manifest, _) = prepared
            .request
            .prepared_content()
            .ok_or(Error::Authority)?;
        let document = Value::Object(
            ml_exp_core::json::mapping(manifest.as_bytes()).map_err(why!(Error::Authority))?,
        );
        let Some(frozen) = Frozen::from_document(&document).map_err(why!(Error::Authority))? else {
            return Ok(());
        };
        let current = self
            .delivery_offer(backend)
            .and_then(|(settings, worker)| settings.freeze(&worker, None).ok());
        if current.as_ref().is_none_or(|current| {
            current.root != frozen.root || current.worker_sha256 != frozen.worker_sha256
        }) {
            self.ensure_worker(backend, &frozen, false, cancelled)?;
        }
        if frozen.code_source_id.is_some() {
            self.set_phase(
                prepared.plan["action_id"]
                    .as_str()
                    .ok_or(Error::Authority)?,
                delivery::DispatchPhase::DeliveringCode,
            );
            self.ensure_code(backend, &prepared.binding.project, &frozen, cancelled)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_receipt_must_be_unique_and_final() {
        use delivery::{CODE_ABSENT, CODE_READY, CODE_REFUSED, CODE_REUSED};
        for reply in [CODE_ABSENT, CODE_READY, CODE_REFUSED, CODE_REUSED] {
            assert_eq!(code_answer(reply), Some(reply));
            assert_eq!(code_answer(&format!("Notice\r\n{reply}\r\n")), Some(reply));
            assert_eq!(code_answer(&format!("{reply}\n{CODE_READY}")), None);
        }
        assert_eq!(code_answer("Notice only"), None);
        assert_eq!(code_answer(&format!("Notice {CODE_READY}")), None);
        assert_eq!(code_answer(&format!("{CODE_READY}\nextra")), None);
        assert_eq!(
            code_answer(&format!("ML_EXPD_CODE=UNKNOWN\n{CODE_READY}")),
            None
        );
    }

    #[test]
    fn incomplete_delivery_keeps_fixed_reasons_in_http_and_attempt_records() {
        let mut outcome = process::Outcome {
            spawned: true,
            ..Default::default()
        };
        outcome.stderr.bytes = b"synthetic-sensitive-text".to_vec();
        for (timed_out, expected, detail) in [
            (
                false,
                DeliveryFailure::InputIncomplete,
                "send all delivery input",
            ),
            (true, DeliveryFailure::GatewayTimedOut, "deadline expired"),
        ] {
            outcome.timed_out = timed_out;
            let error = incomplete_delivery(&outcome);
            let bytes = serde_json::to_vec(&("slot", "action", failure_of(&error))).unwrap();
            assert_eq!(decode_failure(&bytes, "slot", "action"), Some(expected));
            assert_eq!(decode_failure(&bytes, "slot", "other"), None);
            let response = crate::error::Error::from(error);
            assert_eq!(response.status, 503);
            assert_eq!(response.code, "SLURM_DELIVERY_UNCONFIRMED");
            assert!(response.detail.contains(detail));
            assert!(!response.detail.contains("synthetic-sensitive-text"));
        }
        outcome.cancelled = true;
        assert!(matches!(
            incomplete_delivery(&outcome),
            Error::DeliveryUnavailable
        ));
        assert!(matches!(
            incomplete_delivery(&process::Outcome::default()),
            Error::DeliveryUnavailable
        ));
    }

    #[test]
    fn gateway_failures_preserve_the_http_contract_and_only_fixed_reasons() {
        let error = gateway_failure(b"Connection refused: synthetic-sensitive-text");
        let reason = failure_of(&error);
        assert_eq!(reason, Some(DeliveryFailure::ConnectionFailed));
        let response = crate::error::Error::from(error);
        assert_eq!(response.status, 503);
        assert_eq!(response.code, "SLURM_DELIVERY_UNCONFIRMED");
        assert!(response.detail.contains("SSH connection"));
        assert!(!response.detail.contains("synthetic-sensitive-text"));
        let bytes = serde_json::to_vec(&("slot", "first", reason)).unwrap();
        assert_eq!(decode_failure(&bytes, "slot", "first"), reason);
        assert_eq!(decode_failure(&bytes, "other", "first"), None);
        assert_eq!(decode_failure(&bytes, "slot", "renewed"), None);
        assert_eq!(
            decode_failure(br#"["slot","first","unknown"]"#, "slot", "first"),
            None
        );
        assert_eq!(
            failure_of(&Error::DeliveryUnavailable),
            Some(DeliveryFailure::Unconfirmed)
        );
        assert_eq!(
            failure_of(&gateway_failure(b"unrecognized")),
            Some(DeliveryFailure::Unconfirmed)
        );
    }
}

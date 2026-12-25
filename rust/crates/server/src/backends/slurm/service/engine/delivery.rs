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
use ml_exp_io::process::{self, Input};
use std::{
    cell::Cell,
    io::{Seek, Write},
    time::{Duration, Instant},
};

mod code;

/// Hashing a worker or a code source on shared storage takes longer than a metadata call.
// Delivery must relinquish its lane within the configured SSH budget. A stuck
// gateway therefore cannot keep a queued Action in DELIVERING_WORKER indefinitely.
const CHECK: Duration = Duration::from_secs(90);
/// Up to 64 MiB of code, or a worker, through the gateway.
const TRANSFER: Duration = Duration::from_secs(90);
const DELIVERY_LIMIT: Duration = Duration::from_secs(90);

impl Service {
    #[cfg(test)]
    pub(crate) fn set_delivery_limit_for_test(&self, limit: Option<Duration>) {
        self.delivery_limit_ms.store(
            limit.map_or(0, |value| value.as_millis().try_into().unwrap_or(u64::MAX)),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn delivery_limit(&self) -> Duration {
        #[cfg(test)]
        {
            let millis = self
                .delivery_limit_ms
                .load(std::sync::atomic::Ordering::Relaxed);
            if millis != 0 {
                return Duration::from_millis(millis);
            }
        }
        DELIVERY_LIMIT
    }
}

thread_local! {
    static DELIVERY_DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
}

fn bounded_timeout(requested: Duration, now: Instant) -> Option<Duration> {
    DELIVERY_DEADLINE.with(|cell| match cell.get() {
        Some(deadline) => deadline
            .checked_duration_since(now)
            .map(|remaining| remaining.min(requested)),
        None => Some(requested),
    })
}

/// What one delivery to a cluster locks. Partitions, and gateways, may share one root, and
/// two transfers of the same code there would remove each other's files.
pub(super) fn delivery_root(backend: &Backend) -> &str {
    backend
        .delivery
        .as_ref()
        .map_or(&backend.profile.target.backend_id, |settings| {
            &settings.root
        })
}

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
        let mut ssh = backend.ssh.clone();
        ssh.validate().map_err(why!(Error::Configuration))?;
        ssh.budget.timeout =
            bounded_timeout(timeout, Instant::now()).ok_or(Error::DeliveryUnavailable)?;
        let stdout = if tail
            .last()
            .is_some_and(|arg| arg == ml_exp_core::slurm::staging::CHECKPOINT_SYNC)
        {
            ml_exp_core::slurm::staging::TRANSFER_LIMIT as usize
        } else {
            4096
        };
        let outcome = ssh
            .run(tail, stdin, (stdout, 8192), cancelled)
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
        let lock = self.delivery_lock(delivery_root(backend));
        let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.ensure_worker(backend, &frozen, false, cancelled)?;
        self.ensure_code(backend, project, &frozen, cancelled)?;
        frozen.workdir().ok_or(Error::Authority)
    }
}

#[cfg(test)]
mod tests;

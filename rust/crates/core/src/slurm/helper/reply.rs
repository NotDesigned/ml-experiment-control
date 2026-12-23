//! Helper replies, ledger decisions and framing.
use super::*;

impl Reply {
    pub fn for_request(request: &Request, outcome: ReplyOutcome) -> Result<Self> {
        let reply = Self {
            identity: request.identity()?,
            outcome,
        };
        reply.validate_for(request)?;
        Ok(reply)
    }
    pub(super) fn validate_for(&self, request: &Request) -> Result<()> {
        self.validate()?;
        if self.identity != request.identity()? {
            return Err(Error::Identity);
        }
        if let ReplyOutcome::MetricHistory { page } = &self.outcome {
            if self.identity.operation != OperationTag::ReadMetricHistory {
                return Err(Error::Identity);
            }
            page.validate(request.history_cursor())?;
        }
        if let ReplyOutcome::WorkerObservedWithStorage {
            fs_avail_inodes,
            fs_total_inodes,
            ..
        } = &self.outcome
        {
            if !request.wants_inodes() || *fs_total_inodes == 0 || fs_avail_inodes > fs_total_inodes
            {
                return Err(Error::Metadata);
            }
        }
        if let ReplyOutcome::WorkerObserved { evidence }
        | ReplyOutcome::WorkerObservedWithStorage { evidence, .. } = &self.outcome
        {
            evidence.validate_scope(
                &request.intent.scope,
                request.requested_job_id().ok_or(Error::Identity)?,
            )?;
        }
        if let ReplyOutcome::Artifacts { publication: state } = &self.outcome {
            state.validate().map_err(|_| Error::Metadata)?;
            state
                .bundle
                .bind(&request.intent, None)
                .map_err(|_| Error::Identity)?;
            let command = request.artifact_command().ok_or(Error::Identity)?;
            if let crate::artifacts::publication::Command::Download { sha256 } = command {
                if state.bundle.archive.sha256 != *sha256
                    || !state.available().map_err(|_| Error::Metadata)?
                {
                    return Err(Error::Identity);
                }
            }
            if let crate::artifacts::publication::Command::Acknowledge { proof, .. } = command {
                if state.acknowledgement.as_ref().map(|a| &a.proof) != Some(proof) {
                    return Err(Error::Identity);
                }
            }
        }
        if let ReplyOutcome::CheckpointObserved { document } = &self.outcome {
            let (context, _) = crate::checkpoints::validate_document(document, None, None)
                .map_err(|_| Error::Metadata)?;
            if self.identity.operation != OperationTag::ObserveCheckpoint
                || context.project != request.intent.scope.project
                || context.run_id != request.intent.scope.run_id
                || context.attempt_id != request.intent.scope.attempt_id
                || context.storage_scope != request.intent.target.storage_scope
            {
                return Err(Error::Identity);
            }
        }
        match &self.outcome {
            ReplyOutcome::WorkerObserved { .. }
            | ReplyOutcome::WorkerObservedWithStorage { .. }
                if self.identity.operation != OperationTag::ObserveWorker =>
            {
                return Err(Error::Metadata);
            }
            ReplyOutcome::JobObserved { observation }
                if request.requested_job_id() != Some(observation.status.job_id.as_str())
                    || observation.status.scheduler_name != request.intent.scheduler_name
                    || observation.status.ssh_alias != request.intent.target.backend_id =>
            {
                return Err(Error::Identity);
            }
            ReplyOutcome::CancelPending { job_id }
                if request.requested_job_id() != Some(job_id.as_str()) =>
            {
                return Err(Error::Identity);
            }
            _ => {}
        }
        // A scheduler reason is untrusted text. Refuse known-token echoes;
        // never rewrite frozen identity or scientific content to sanitize it.
        if serde_json::to_string(&self.outcome)
            .map_err(|_| Error::Metadata)?
            .contains(&request.intent.submission_token)
        {
            return Err(Error::Metadata);
        }
        Ok(())
    }
    pub(super) fn validate(&self) -> Result<()> {
        if !valid_digest(&self.identity.request_sha256)
            || !valid_digest(&self.identity.intent_sha256)
        {
            return Err(Error::Identity);
        }
        if let ReplyOutcome::Submitted { job_id } = &self.outcome {
            let job = JobId::parse(job_id).map_err(|_| Error::Identity)?;
            if job.as_str().contains('_') {
                return Err(Error::Identity);
            }
        }
        match &self.outcome {
            ReplyOutcome::JobObserved { observation } => {
                observation.status.validate().map_err(|_| Error::Metadata)?;
                if observation.retained_previous
                    || observation.checked_at != observation.status.observed_at
                    || !matches!(
                        self.identity.operation,
                        OperationTag::ObserveJob | OperationTag::CancelJob
                    )
                {
                    return Err(Error::Metadata);
                }
            }
            ReplyOutcome::CancelPending { job_id } => {
                let job = JobId::parse(job_id).map_err(|_| Error::Identity)?;
                if job.as_str().contains('_') || self.identity.operation != OperationTag::CancelJob
                {
                    return Err(Error::Metadata);
                }
            }
            ReplyOutcome::Prepared | ReplyOutcome::Submitted { .. }
                if matches!(
                    self.identity.operation,
                    OperationTag::ObserveJob
                        | OperationTag::ObserveWorker
                        | OperationTag::ObserveCheckpoint
                        | OperationTag::Artifacts
                        | OperationTag::CancelJob
                ) =>
            {
                return Err(Error::Metadata);
            }
            _ => {}
        }
        if self.identity.operation == OperationTag::Submit && self.outcome == ReplyOutcome::Prepared
        {
            return Err(Error::Metadata);
        }
        Ok(())
    }
    /// Point-in-time PREPARED and scheduler absence do not fence a delayed
    /// Submit request. This protocol has no CloseUnstarted operation.
    pub fn safe_to_retry(&self) -> bool {
        false
    }
}

/// The single durable head is mandatory after preparation. Immutable start and
/// receipt entries are additional consistency checks, never absence evidence.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedgerRecord {
    pub version: u16,
    pub intent: FrozenIntent,
    pub phase: LedgerPhase,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "state",
    rename_all = "SCREAMING_SNAKE_CASE",
    deny_unknown_fields
)]
pub enum LedgerPhase {
    Prepared,
    SubmitStarted,
    Submitted { job_id: String },
}

impl LedgerRecord {
    pub fn prepared(intent: FrozenIntent) -> Result<Self> {
        intent.validate()?;
        Ok(Self {
            version: PROTOCOL_VERSION,
            intent,
            phase: LedgerPhase::Prepared,
        })
    }
    pub fn validate(&self) -> Result<()> {
        if self.version != PROTOCOL_VERSION {
            return Err(Error::Version);
        }
        self.intent.validate()?;
        if let LedgerPhase::Submitted { job_id } = &self.phase {
            let job = JobId::parse(job_id).map_err(|_| Error::Identity)?;
            if job.as_str().contains('_') {
                return Err(Error::Identity);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitDecision {
    StartOnce,
    ReturnExisting { job_id: String },
    ReconcileRequired,
}

/// Interpret separately validated immutable receipt bytes without repairing the
/// durable head. A receipt can recover a response lost between receipt fsync
/// and head replacement, but never proves scheduler ownership.
pub fn ledger_outcome(
    record: &LedgerRecord,
    start_exists: bool,
    receipt_job: Option<&str>,
) -> Result<ReplyOutcome> {
    record.validate()?;
    if let Some(job_id) = receipt_job {
        let job = JobId::parse(job_id).map_err(|_| Error::Identity)?;
        if job.as_str().contains('_')
            || !start_exists
            || matches!(record.phase, LedgerPhase::Prepared)
            || matches!(&record.phase, LedgerPhase::Submitted { job_id: expected } if expected != job_id)
        {
            return Err(Error::Content);
        }
        return Ok(ReplyOutcome::Submitted {
            job_id: job_id.into(),
        });
    }
    Ok(match record.phase {
        LedgerPhase::Prepared if !start_exists => ReplyOutcome::Prepared,
        LedgerPhase::Submitted { .. } => ReplyOutcome::Unknown {
            reason: UnknownReason::MalformedLedger,
        },
        _ => ReplyOutcome::Unknown {
            reason: UnknownReason::SubmitStarted,
        },
    })
}

pub fn submission_gate(
    expected: &FrozenIntent,
    record: &LedgerRecord,
    start_exists: bool,
) -> Result<SubmitDecision> {
    expected.validate()?;
    record.validate()?;
    if &record.intent != expected {
        return Err(Error::Identity);
    }
    Ok(match &record.phase {
        LedgerPhase::Prepared if !start_exists => SubmitDecision::StartOnce,
        LedgerPhase::Submitted { job_id } if start_exists => SubmitDecision::ReturnExisting {
            job_id: job_id.clone(),
        },
        _ => SubmitDecision::ReconcileRequired,
    })
}

pub(super) fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let body = serde_json::to_vec(value).map_err(|_| Error::Metadata)?;
    if body.is_empty() || body.len() > MAX_METADATA_BYTES {
        return Err(Error::TooLarge);
    }
    let mut frame = Vec::with_capacity(body.len() + 4);
    frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}

pub(super) fn body(frame: &[u8]) -> Result<&[u8]> {
    let header: [u8; 4] = frame
        .get(..4)
        .ok_or(Error::Frame)?
        .try_into()
        .map_err(|_| Error::Frame)?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > MAX_METADATA_BYTES {
        return Err(Error::TooLarge);
    }
    if frame.len() != length + 4 {
        return Err(Error::Frame);
    }
    Ok(&frame[4..])
}

pub fn encode_request(request: &Request) -> Result<Vec<u8>> {
    request.validate()?;
    encode(request)
}

pub fn decode_request(frame: &[u8]) -> Result<Request> {
    let request: Request = serde_json::from_slice(body(frame)?).map_err(|_| Error::Metadata)?;
    request.validate()?;
    Ok(request)
}

pub fn encode_reply(reply: &Reply) -> Result<Vec<u8>> {
    reply.validate()?;
    encode(reply)
}

pub fn decode_reply(frame: &[u8], expected: &Request) -> Result<Reply> {
    let reply: Reply = serde_json::from_slice(body(frame)?).map_err(|_| Error::Metadata)?;
    reply.validate_for(expected)?;
    Ok(reply)
}

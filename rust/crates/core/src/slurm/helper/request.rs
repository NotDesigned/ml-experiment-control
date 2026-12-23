//! Validate a helper request.
use super::*;

impl Request {
    pub fn prepare(intent: FrozenIntent, manifest: String, script: String) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::PrepareSubmission { manifest, script },
        };
        request.validate()?;
        Ok(request)
    }
    pub fn submit(intent: FrozenIntent) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::Submit,
        };
        request.validate()?;
        Ok(request)
    }
    pub fn inspect(intent: FrozenIntent) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::InspectSubmission,
        };
        request.validate()?;
        Ok(request)
    }
    pub fn observe_job(intent: FrozenIntent, job_id: String) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::ObserveJob { job_id },
        };
        request.validate()?;
        Ok(request)
    }
    pub fn observe_worker(intent: FrozenIntent, job_id: String) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::ObserveWorker {
                job_id,
                include_inodes: false,
            },
        };
        request.validate()?;
        Ok(request)
    }
    pub fn with_inodes(mut self) -> Self {
        if let Operation::ObserveWorker { include_inodes, .. } = &mut self.operation {
            *include_inodes = true;
        }
        self
    }
    pub fn wants_inodes(&self) -> bool {
        matches!(
            &self.operation,
            Operation::ObserveWorker {
                include_inodes: true,
                ..
            }
        )
    }
    pub fn metric_history(
        intent: FrozenIntent,
        job_id: String,
        cursor: Option<crate::managed::history::Cursor>,
    ) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::ReadMetricHistory { job_id, cursor },
        };
        request.validate()?;
        Ok(request)
    }
    pub fn history_cursor(&self) -> Option<&crate::managed::history::Cursor> {
        match &self.operation {
            Operation::ReadMetricHistory { cursor, .. } => cursor.as_ref(),
            _ => None,
        }
    }
    pub fn observe_checkpoint(intent: FrozenIntent, job_id: String) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::ObserveCheckpoint { job_id },
        };
        request.validate()?;
        Ok(request)
    }
    pub fn artifacts(
        intent: FrozenIntent,
        job_id: String,
        command: crate::artifacts::publication::Command,
    ) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::Artifacts { job_id, command },
        };
        request.validate()?;
        Ok(request)
    }
    pub fn artifact_command(&self) -> Option<&crate::artifacts::publication::Command> {
        match &self.operation {
            Operation::Artifacts { command, .. } => Some(command),
            _ => None,
        }
    }
    pub fn cancel_job(intent: FrozenIntent, job_id: String) -> Result<Self> {
        let request = Self {
            version: PROTOCOL_VERSION,
            intent,
            operation: Operation::CancelJob { job_id },
        };
        request.validate()?;
        Ok(request)
    }
    pub fn requested_job_id(&self) -> Option<&str> {
        match &self.operation {
            Operation::ObserveJob { job_id }
            | Operation::ObserveWorker { job_id, .. }
            | Operation::ReadMetricHistory { job_id, .. }
            | Operation::ObserveCheckpoint { job_id }
            | Operation::Artifacts { job_id, .. }
            | Operation::CancelJob { job_id } => Some(job_id),
            _ => None,
        }
    }
    pub fn intent(&self) -> &FrozenIntent {
        &self.intent
    }
    pub fn operation(&self) -> OperationTag {
        match self.operation {
            Operation::PrepareSubmission { .. } => OperationTag::PrepareSubmission,
            Operation::Submit => OperationTag::Submit,
            Operation::InspectSubmission => OperationTag::InspectSubmission,
            Operation::ObserveJob { .. } => OperationTag::ObserveJob,
            Operation::ObserveWorker { .. } => OperationTag::ObserveWorker,
            Operation::ReadMetricHistory { .. } => OperationTag::ReadMetricHistory,
            Operation::ObserveCheckpoint { .. } => OperationTag::ObserveCheckpoint,
            Operation::Artifacts { .. } => OperationTag::Artifacts,
            Operation::CancelJob { .. } => OperationTag::CancelJob,
        }
    }
    pub fn prepared_content(&self) -> Option<(&str, &str)> {
        match &self.operation {
            Operation::PrepareSubmission { manifest, script } => Some((manifest, script)),
            _ => None,
        }
    }
    pub fn validate(&self) -> Result<()> {
        if self.version != PROTOCOL_VERSION {
            return Err(Error::Version);
        }
        self.intent.validate()?;
        if let Some(cursor) = self.history_cursor() {
            cursor.validate()?;
        }
        if let Some(command) = self.artifact_command() {
            command.validate().map_err(|_| Error::Metadata)?;
        }
        if let Some(job_id) = self.requested_job_id() {
            let job = JobId::parse(job_id).map_err(|_| Error::Identity)?;
            if job.as_str().contains('_') {
                return Err(Error::Identity);
            }
        }
        if let Some((manifest, script)) = self.prepared_content() {
            if manifest.is_empty()
                || script.is_empty()
                || manifest.contains('\0')
                || script.contains('\0')
                || manifest.len() > MAX_METADATA_BYTES
                || script.len() > MAX_METADATA_BYTES
                || sha256_bytes(manifest.as_bytes()) != self.intent.manifest_sha256
                || sha256_bytes(script.as_bytes()) != self.intent.script_sha256
            {
                return Err(Error::Content);
            }
            super::super::staging::admit(&self.intent, manifest.as_bytes())?;
            let expected_marker =
                submission_marker(&self.intent.submission_token).map_err(|_| Error::Identity)?;
            if script.trim_start().starts_with('{') {
                let plan = crate::baremetal::LaunchPlan::decode(script.as_bytes())
                    .map_err(|_| Error::Content)?;
                if plan.job_name != self.intent.scheduler_name
                    || plan.submission_marker != expected_marker
                    || plan.attempt_sha256 != self.intent.manifest_sha256
                {
                    return Err(Error::Content);
                }
            } else {
                // Require the generated long-form identity directives in pinned
                // bytes, but do not pretend this is a complete sbatch parser. The
                // executor must also force these fields on the sbatch CLI, whose
                // flags outrank environment values and short script aliases.
                let name = format!("#SBATCH --job-name={}", self.intent.scheduler_name);
                let marker = format!("#SBATCH --comment={expected_marker}");
                let directives: Vec<_> = script
                    .lines()
                    .take_while(|line| line.is_empty() || line.starts_with('#'))
                    .collect();
                if directives
                    .iter()
                    .filter(|line| line.starts_with("#SBATCH --job-name"))
                    .copied()
                    .collect::<Vec<_>>()
                    != [name.as_str()]
                    || directives
                        .iter()
                        .filter(|line| line.starts_with("#SBATCH --comment"))
                        .copied()
                        .collect::<Vec<_>>()
                        != [marker.as_str()]
                {
                    return Err(Error::Content);
                }
            }
        }
        if serde_json::to_vec(self).map_err(|_| Error::Metadata)?.len() > MAX_METADATA_BYTES {
            return Err(Error::TooLarge);
        }
        Ok(())
    }
    pub fn identity(&self) -> Result<RequestIdentity> {
        self.validate()?;
        Ok(RequestIdentity {
            request_sha256: digest(self)?,
            intent_sha256: self.intent.digest()?,
            operation: self.operation(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestIdentity {
    pub request_sha256: String,
    pub intent_sha256: String,
    pub operation: OperationTag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum UnknownReason {
    MissingLedger,
    IncompleteClaim,
    MalformedLedger,
    SubmitStarted,
    UncertainProcessResult,
    StorageUnavailable,
    LockUnavailable,
    Cancelled,
    SchedulerNotObserved,
    SchedulerUnavailable,
    SchedulerEvidenceInvalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Rejection {
    IdentityConflict,
    Unprepared,
    UnsupportedOperation,
    CapacityFull,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "state",
    rename_all = "SCREAMING_SNAKE_CASE",
    deny_unknown_fields
)]
pub enum ReplyOutcome {
    Prepared,
    /// A durable ledger receipt only. This does NOT prove scheduler ownership.
    Submitted {
        job_id: String,
    },
    /// Current scheduler evidence with exact ownership checked in the same row.
    JobObserved {
        observation: Box<super::super::StatusObservation>,
    },
    WorkerObservedWithStorage {
        evidence: Box<crate::managed::remote::Evidence>,
        fs_avail_inodes: u64,
        fs_total_inodes: u64,
    },
    WorkerObserved {
        evidence: Box<crate::managed::remote::Evidence>,
    },
    MetricHistory {
        page: Box<crate::managed::history::Page>,
    },
    CheckpointObserved {
        document: Box<serde_json::Value>,
    },
    Artifacts {
        publication: Box<crate::artifacts::publication::State>,
    },
    /// The durable cancel marker exists; no terminal provider read is proved.
    CancelPending {
        job_id: String,
    },
    Unknown {
        reason: UnknownReason,
    },
    Rejected {
        code: Rejection,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub identity: RequestIdentity,
    pub outcome: ReplyOutcome,
}

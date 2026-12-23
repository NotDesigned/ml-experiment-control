//! Read, answer and prepare a request.
use super::*;

impl Helper {
    pub(super) fn read_ledger(&self, intent: &FrozenIntent) -> Result<ReadLedger> {
        let registry = self.registry()?;
        let registered = registry.claims.get(&intent.scope.digest()?).cloned();
        let expected_digest = intent.digest()?;
        if registered
            .as_ref()
            .is_some_and(|digest| digest != &expected_digest)
        {
            return Ok(ReadLedger::Conflict);
        }
        let run = match self.run(intent, false) {
            Ok(run) => run,
            Err(Error::Storage(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(if registered.is_some() {
                    ReadLedger::Unknown(UnknownReason::MissingLedger)
                } else {
                    ReadLedger::Missing
                });
            }
            Err(error) => return Err(error),
        };
        let name = Self::claim_name(intent);
        if !run.entry_exists(OsStr::new(&name))? {
            return Ok(if registered.is_some() {
                ReadLedger::Unknown(UnknownReason::MissingLedger)
            } else {
                ReadLedger::Missing
            });
        }
        if registered.is_none() {
            return Ok(ReadLedger::Unknown(UnknownReason::IncompleteClaim));
        }
        let directory = run.child(OsStr::new(&name), false)?;
        if !directory.entry_exists(OsStr::new(STATE))? {
            return Ok(ReadLedger::Unknown(
                if directory.entry_exists(OsStr::new(INTENT))? {
                    UnknownReason::MalformedLedger
                } else {
                    UnknownReason::IncompleteClaim
                },
            ));
        }
        let record: LedgerRecord = match read_json(&directory, STATE) {
            Ok(record) => record,
            Err(_) => return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger)),
        };
        let stored: FrozenIntent = match read_json(&directory, INTENT) {
            Ok(record) => record,
            Err(_) => return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger)),
        };
        if record.validate().is_err() || stored.validate().is_err() || record.intent != stored {
            return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger));
        }
        if &record.intent != intent {
            return Ok(ReadLedger::Conflict);
        }
        let manifest =
            directory.read_regular(OsStr::new(MANIFEST), helper::MAX_METADATA_BYTES as u64)?;
        let script =
            directory.read_regular(OsStr::new(SCRIPT), helper::MAX_METADATA_BYTES as u64)?;
        if helper::sha256_bytes(&manifest) != intent.manifest_sha256
            || helper::sha256_bytes(&script) != intent.script_sha256
        {
            return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger));
        }
        let start_exists = directory.entry_exists(OsStr::new(START))?;
        // After dispatch, mutable training directories cannot erase the known
        // scheduler identity or prevent its observation/cancellation. A new
        // submission still requires the original complete staging receipt.
        if !start_exists && self.verify_shared(intent, &directory).is_err() {
            return Ok(ReadLedger::Unknown(UnknownReason::StorageUnavailable));
        }
        if start_exists {
            let start: Started = match read_json(&directory, START) {
                Ok(value) => value,
                Err(_) => return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger)),
            };
            if start.version != helper::PROTOCOL_VERSION
                || start.intent_sha256 != intent.digest()?
            {
                return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger));
            }
        }
        let receipt = if directory.entry_exists(OsStr::new(RECEIPT))? {
            let receipt: Receipt = match read_json(&directory, RECEIPT) {
                Ok(value) => value,
                Err(_) => return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger)),
            };
            let valid = receipt.version == helper::PROTOCOL_VERSION
                && receipt.intent_sha256 == intent.digest()?
                && parse_submit_response(&receipt.job_id)
                    .is_ok_and(|job| job.as_str() == receipt.job_id);
            if !valid || !start_exists || matches!(record.phase, LedgerPhase::Prepared) {
                return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger));
            }
            Some(receipt)
        } else {
            None
        };
        if let LedgerPhase::Submitted { job_id } = &record.phase {
            if receipt
                .as_ref()
                .is_none_or(|receipt| &receipt.job_id != job_id)
            {
                return Ok(ReadLedger::Unknown(UnknownReason::MalformedLedger));
            }
        }
        Ok(ReadLedger::Found(Snapshot {
            directory,
            record,
            start_exists,
            receipt,
        }))
    }

    pub(super) fn observed(ledger: &ReadLedger) -> ReplyOutcome {
        match ledger {
            ReadLedger::Missing => ReplyOutcome::Unknown {
                reason: UnknownReason::MissingLedger,
            },
            ReadLedger::Unknown(reason) => ReplyOutcome::Unknown { reason: *reason },
            ReadLedger::Conflict => ReplyOutcome::Rejected {
                code: Rejection::IdentityConflict,
            },
            ReadLedger::Found(snapshot) => helper::ledger_outcome(
                &snapshot.record,
                snapshot.start_exists,
                snapshot
                    .receipt
                    .as_ref()
                    .map(|receipt| receipt.job_id.as_str()),
            )
            .unwrap_or(ReplyOutcome::Unknown {
                reason: UnknownReason::MalformedLedger,
            }),
        }
    }

    /// Exactly one scoped operation. It never replays a started submission,
    /// clears a claim, guesses scheduler absence, or resets the original token.
    pub fn handle(&self, request: &Request, cancelled: &AtomicBool) -> Result<Reply> {
        request.validate()?;
        if request.intent().target != self.config.target {
            return Ok(Reply::for_request(
                request,
                ReplyOutcome::Rejected {
                    code: Rejection::IdentityConflict,
                },
            )?);
        }
        if self
            .config
            .shared_run_root
            .as_ref()
            .and_then(|p| p.to_str())
            != Some(request.intent().staging.runs_root.as_str())
        {
            return Ok(Reply::for_request(
                request,
                ReplyOutcome::Rejected {
                    code: Rejection::UnsupportedOperation,
                },
            )?);
        }
        if cancelled.load(Ordering::Relaxed) {
            return Ok(Reply::for_request(
                request,
                ReplyOutcome::Unknown {
                    reason: UnknownReason::Cancelled,
                },
            )?);
        }
        let lock = self.lock(cancelled)?;
        let ledger = self.read_ledger(request.intent())?;
        let outcome = match request.operation() {
            OperationTag::PrepareSubmission if matches!(ledger, ReadLedger::Missing) => {
                return self.prepare(request, lock, cancelled);
            }
            OperationTag::Submit => match ledger {
                ReadLedger::Found(snapshot) => self.submit(request, snapshot, &lock, cancelled)?,
                ReadLedger::Missing => ReplyOutcome::Rejected {
                    code: Rejection::Unprepared,
                },
                other => Self::observed(&other),
            },
            OperationTag::ReadMetricHistory => match ledger {
                ReadLedger::Found(snapshot) => self.metric_history(request, &snapshot, &lock)?,
                other => Self::observed(&other),
            },
            OperationTag::ObserveWorker => match ledger {
                ReadLedger::Found(snapshot) => {
                    self.worker_observation(request, &snapshot, &lock)?
                }
                other => Self::observed(&other),
            },
            OperationTag::ObserveCheckpoint => match ledger {
                ReadLedger::Found(snapshot) => {
                    self.checkpoint_observation(request, &snapshot, &lock)?
                }
                other => Self::observed(&other),
            },
            OperationTag::Artifacts => match ledger {
                ReadLedger::Found(snapshot) => {
                    self.artifact_operation(request, &snapshot, &lock, cancelled)?
                }
                other => Self::observed(&other),
            },
            OperationTag::ObserveJob | OperationTag::CancelJob => match ledger {
                ReadLedger::Found(snapshot) => {
                    self.job_operation(request, snapshot, &lock, cancelled)?
                }
                ReadLedger::Missing => ReplyOutcome::Rejected {
                    code: Rejection::Unprepared,
                },
                other => Self::observed(&other),
            },
            _ => Self::observed(&ledger),
        };
        self.verify_root()?;
        if matches!(
            outcome,
            ReplyOutcome::Prepared | ReplyOutcome::Submitted { .. }
        ) {
            self.verify_issued(request.intent())?;
            if Self::observed(&self.read_ledger(request.intent())?) != outcome {
                return Err(Error::Bootstrap);
            }
            self.verify_issued(request.intent())?;
        }
        Ok(Reply::for_request(request, outcome)?)
    }

    pub(super) fn prepare(
        &self,
        request: &Request,
        lock: Lock,
        cancelled: &AtomicBool,
    ) -> Result<Reply> {
        let (manifest, script) = request.prepared_content().ok_or(Error::Configuration)?;
        let mut registry = self.registry()?;
        let scope = request.intent().scope.digest()?;
        if registry.claims.contains_key(&scope) {
            return Ok(Reply::for_request(
                request,
                ReplyOutcome::Unknown {
                    reason: UnknownReason::MissingLedger,
                },
            )?);
        }
        registry.claims.insert(scope, request.intent().digest()?);
        let registry_bytes = json(&registry)?;
        if registry_bytes.len() > helper::MAX_METADATA_BYTES {
            return Ok(Reply::for_request(
                request,
                ReplyOutcome::Rejected {
                    code: Rejection::CapacityFull,
                },
            )?);
        }
        self.root
            .replace_regular(OsStr::new(REGISTRY), &registry_bytes)?;
        let run = self.run(request.intent(), true)?;
        let name = Self::claim_name(request.intent());
        // Never repair an incomplete claim or race another marker's creator.
        if run.entry_exists(OsStr::new(&name))? {
            return Ok(Reply::for_request(
                request,
                ReplyOutcome::Unknown {
                    reason: UnknownReason::IncompleteClaim,
                },
            )?);
        }
        let directory = run.child(OsStr::new(&name), true)?;
        directory.publish_new(OsStr::new(INTENT), &json(request.intent())?)?;
        directory.publish_new(OsStr::new(MANIFEST), manifest.as_bytes())?;
        directory.publish_new(OsStr::new(SCRIPT), script.as_bytes())?;
        // The durable claim prevents replay while a download is running. Do
        // not hold the global metadata lock across that potentially long job:
        // observations and cancellation of other Runs must remain available.
        drop(lock);
        self.prepare_shared(request.intent(), manifest.as_bytes(), &directory, cancelled)?;
        let _lock = self.lock(cancelled)?;
        self.verify_issued(request.intent())?;
        for (name, expected) in [
            (INTENT, json(request.intent())?),
            (MANIFEST, manifest.as_bytes().to_vec()),
            (SCRIPT, script.as_bytes().to_vec()),
        ] {
            if directory.read_regular(OsStr::new(name), helper::MAX_METADATA_BYTES as u64)?
                != expected
            {
                return Err(Error::Bootstrap);
            }
        }
        if cancelled.load(Ordering::Relaxed)
            || [STATE, START, RECEIPT]
                .into_iter()
                .any(|name| directory.entry_exists(OsStr::new(name)).unwrap_or(true))
        {
            return Err(Error::Bootstrap);
        }
        directory.publish_new(
            OsStr::new(STATE),
            &json(&LedgerRecord::prepared(request.intent().clone())?)?,
        )?;
        if Self::observed(&self.read_ledger(request.intent())?) != ReplyOutcome::Prepared {
            return Err(Error::Bootstrap);
        }
        self.verify_issued(request.intent())?;
        Ok(Reply::for_request(request, ReplyOutcome::Prepared)?)
    }
}

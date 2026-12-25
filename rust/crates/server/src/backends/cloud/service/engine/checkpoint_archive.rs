//! Object-store copies of registered checkpoints. The worker sends bytes straight to
//! the object store with short-lived tickets; this side issues them and reads every
//! object back before it records a receipt. Nothing here starts or replays a job.
use super::*;
use ml_exp_core::checkpoints::archive::{self, Operation, Request};

fn unavailable() -> cloud::Error {
    cloud::Error {
        code: "CHECKPOINT_ARCHIVE_UNAVAILABLE".into(),
        http_status: Some(409),
        uncertain: false,
    }
}
fn mismatch() -> cloud::Error {
    cloud::Error {
        code: "CHECKPOINT_ARCHIVE_MISMATCH".into(),
        http_status: Some(409),
        uncertain: false,
    }
}
fn unix(now: &str) -> cloud::Result<i64> {
    Ok(
        time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
            .map_err(why!(cloud::Error::configuration()))?
            .unix_timestamp(),
    )
}

/// A worker takes a refusal as final and drops the copy or the restore, but a registry that
/// is only busy answers a moment later.
pub(super) fn registry_refusal(error: crate::checkpoints::Error) -> cloud::Error {
    crate::why::record(file!(), line!(), &error);
    match error {
        crate::checkpoints::Error::Busy => cloud::Error {
            code: "CHECKPOINT_REGISTRY_BUSY".into(),
            http_status: Some(503),
            uncertain: false,
        },
        _ => cloud::Error::evidence(),
    }
}
impl Service {
    pub(super) fn checkpoint_registry(&self) -> cloud::Result<crate::checkpoints::Store> {
        crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))
    }
    /// Every registered checkpoint of this Attempt, each with its verified copy.
    pub(super) fn archive_rows(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<Vec<(Value, Option<archive::Receipt>)>> {
        let context = self.checkpoint_context(prepared)?;
        self.checkpoint_registry()?
            .list_archived(&context)
            .map_err(registry_refusal)
    }
    pub fn receive_checkpoint_archive(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
        request: Request,
        now: &str,
    ) -> cloud::Result<Value> {
        let objects = self.objects.as_ref().ok_or_else(unavailable)?;
        let timestamp = unix(now)?;
        // Restoring reads only this Attempt's own frozen restore choice, before training
        // starts and before its execution can be verified.
        if let Operation::Download { start } = request.operation {
            let package = self.worker_authorized(project, run, attempt, token)?;
            if request.package_sha256 != helper::sha256_bytes(&encode(&package)?) {
                return Err(cloud::Error::evidence());
            }
            if !package.checkpoint_archive {
                return Err(unavailable());
            }
            let frozen = package
                .config
                .checkpoint_restore
                .as_ref()
                .ok_or_else(missing)?;
            let (source, _) = ml_exp_core::checkpoints::validate_document(frozen, None, None)
                .map_err(why!(cloud::Error::evidence()))?;
            let id = frozen["checkpoint_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?;
            let (document, receipt) = self
                .checkpoint_registry()?
                .archived(&source, id)
                .map_err(registry_refusal)?
                .ok_or_else(missing)?;
            let receipt = receipt.ok_or_else(unavailable)?;
            return objects
                .checkpoint_tickets(
                    &document,
                    start,
                    archive::TICKETS_PER_REQUEST,
                    false,
                    Some(&receipt.part_crc64),
                    timestamp,
                )
                .map_err(io);
        }
        let prepared = self.worker_authority(project, run, attempt, token)?;
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        if request.package_sha256 != helper::sha256_bytes(&encode(&package)?) {
            return Err(cloud::Error::evidence());
        }
        if !package.checkpoint_archive {
            return Err(unavailable());
        }
        let context = self.checkpoint_context(&prepared)?;
        let registry = self.checkpoint_registry()?;
        let one = |id: &str| -> cloud::Result<(Value, Option<archive::Receipt>)> {
            ml_exp_core::checkpoints::validate_checkpoint_id(id)
                .map_err(why!(cloud::Error::evidence()))?;
            registry
                .archived(&context, id)
                .map_err(registry_refusal)?
                .ok_or_else(missing)
        };
        match &request.operation {
            Operation::List => {
                let rows = self.archive_rows(&prepared)?;
                Ok(json!({
                    "checkpoints": rows
                        .iter()
                        .map(|(document, receipt)| json!({
                            "checkpoint_id": document["checkpoint_id"],
                            "step": document["step"],
                            "archived": receipt.is_some(),
                        }))
                        .collect::<Vec<_>>(),
                    "max_bytes_per_second": self.archive.upload_bytes_per_second,
                }))
            }
            Operation::Document { checkpoint_id } => Ok(one(checkpoint_id)?.0),
            Operation::Upload {
                checkpoint_id,
                start,
            } => {
                let (document, receipt) = one(checkpoint_id)?;
                if receipt.is_some() {
                    return Ok(json!({"archived": true, "tickets": []}));
                }
                objects
                    .checkpoint_tickets(
                        &document,
                        *start,
                        archive::TICKETS_PER_REQUEST,
                        true,
                        None,
                        timestamp,
                    )
                    .map_err(io)
            }
            Operation::Complete {
                checkpoint_id,
                part_crc64,
                file_sha256,
            } => {
                let (document, receipt) = one(checkpoint_id)?;
                if let Some(receipt) = receipt {
                    return Ok(json!({"archived": true, "receipt": receipt}));
                }
                let (_, manifest) =
                    ml_exp_core::checkpoints::validate_document(&document, None, None)
                        .map_err(why!(cloud::Error::evidence()))?;
                // The worker's SHA256 of the bytes it sent must be the registered one.
                if file_sha256.len() != manifest.files.len()
                    || manifest
                        .files
                        .iter()
                        .zip(file_sha256)
                        .any(|(record, sha)| record.sha256 != *sha)
                {
                    return Err(mismatch());
                }
                // No byte moves through this host: the object store's own size and
                // CRC-64 of each part must be those of the bytes the worker hashed. An
                // unreadable store is an error that proves nothing; a missing or
                // different object is a fact. Neither records a receipt.
                if !objects
                    .verify_checkpoint_parts(&document, part_crc64)
                    .map_err(store_io)?
                {
                    return Err(mismatch());
                }
                let receipt = archive::Receipt::new(&document, now, part_crc64.clone())
                    .map_err(why!(cloud::Error::evidence()))?;
                // Only a frozen, authenticated request can reserve evaluation work.
                // Reserve before the receipt is visible, never dispatch on the exchange thread.
                let reserve = || -> cloud::Result<()> {
                    let dir = self
                        .authority(project, run)?
                        .child(OsStr::new(run), false)
                        .map_err(io)?;
                    let manifest = read(&dir, "manifest.json")?;
                    if manifest["native_cloud"]["periodic_eval"] != true {
                        return Ok(());
                    }
                    let parent: run::Create = serde_json::from_value(read(&dir, "request.json")?)
                        .map_err(why!(cloud::Error::evidence()))?;
                    if manifest["native_creation"]["request_sha256"]
                        != parent
                            .identity(project)
                            .map_err(why!(cloud::Error::evidence()))?
                        || helper::sha256_bytes(&encode(&manifest)?)
                            != prepared.execution.binding.run_sha256
                    {
                        return Err(cloud::Error::evidence());
                    }
                    crate::periodic::enqueue(
                        &self.settings.registry_root,
                        &parent,
                        &context,
                        &prepared.execution.binding.run_sha256,
                        &document,
                    )
                    .map_err(why!(cloud::Error::evidence()))
                };
                // Training and its verified receipt stay independent of queue availability.
                if reserve().is_err() {
                    eprintln!(
                        "periodic evaluation reservation failed for {project}/{run}/{attempt}"
                    );
                }
                let kept = registry
                    .record_archive(&context, &receipt)
                    .map_err(registry_refusal)?;
                Ok(json!({"archived": true, "receipt": kept}))
            }
            Operation::Synced => self.record_unfinished_sync(&prepared, now),
            Operation::WithdrawVanished { checkpoint_id } => {
                if registry
                    .withdraw_vanished(&context, checkpoint_id, now)
                    .map_err(registry_refusal)?
                {
                    Ok(json!({"withdrawn": true, "checkpoint_id": checkpoint_id}))
                } else {
                    Err(cloud::Error {
                        code: "CHECKPOINT_WITHDRAW_REFUSED".into(),
                        http_status: Some(409),
                        uncertain: false,
                    })
                }
            }
            Operation::Download { .. } => Err(cloud::Error::evidence()),
        }
    }
}

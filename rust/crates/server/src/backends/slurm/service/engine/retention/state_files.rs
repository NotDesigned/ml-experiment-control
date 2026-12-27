//! Files of an ended state/ that no checkpoint names, such as what an evaluation wrote there.
//! A few small ones would keep gigabytes of archived weights on the gateway. They get a
//! verified copy in the object store of their own, and the removal finds them covered.
use super::*;
use crate::backends::slurm::service::engine::checkpoint_sync::verified_receipt;
use ml_exp_core::{
    checkpoints::Context,
    slurm::staging::{StateFiles, state_files_document},
};

/// Beside the retention state, because the release before this one refuses unknown fields.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Copied {
    attempt_sha256: String,
    /// The last look found a file that cannot have a copy.
    pub(super) held: bool,
    /// The worker that looked. The next one may know a way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    held_by: Option<String>,
    /// The document of the files and the receipt of their copy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) copy: Option<(Value, Receipt)>,
}

/// The archives that a removal needs beside those of the checkpoints: none or one. `None`
/// when a file cannot have a copy, so that nothing may be removed.
pub(super) type Cover = Option<Vec<(Value, Receipt)>>;

impl Copied {
    /// Nothing but a person can change what `worker` found, so it need not look again soon.
    pub(super) fn held_for(&self, worker: Option<&str>) -> bool {
        self.held && self.held_by.as_deref() == worker
    }
}

fn name(p: &Prepared) -> Result<String> {
    let b = &p.binding;
    Ok(format!(
        "{}.state-files.json",
        native::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?
    ))
}

impl Service {
    pub(super) fn copied(&self, p: &Prepared) -> Result<Copied> {
        let bytes = match self
            .slots
            .read_regular(OsStr::new(&name(p)?), staging::TRANSFER_LIMIT)
        {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Copied {
                    attempt_sha256: p.binding.attempt_sha256.clone(),
                    ..Copied::default()
                });
            }
            Err(_) => return Err(Error::Authority),
        };
        let copied: Copied = serde_json::from_slice(&bytes).map_err(|_| Error::Authority)?;
        if copied.attempt_sha256 != p.binding.attempt_sha256 {
            return Err(Error::Authority);
        }
        Ok(copied)
    }

    fn save_copied(&self, p: &Prepared, copied: &Copied) -> Result<()> {
        let bytes = serde_json::to_vec(copied).map_err(|_| Error::Authority)?;
        self.slots
            .replace_regular(OsStr::new(&name(p)?), &bytes)
            .map_err(|_| Error::Authority)
    }

    /// The hash of the worker that looks for the other files of this Attempt.
    pub(super) fn looking_worker(&self, p: &Prepared) -> Option<String> {
        let backend = self.backends.get(&p.request.intent().target.backend_id)?;
        self.delivery_offer(backend).map(|(_, sha256)| sha256)
    }

    pub(super) fn hold_state(&self, p: &Prepared) -> Result<()> {
        let mut copied = self.copied(p)?;
        let worker = self.looking_worker(p);
        if !copied.held_for(worker.as_deref()) {
            copied.held = true;
            copied.held_by = worker;
            self.save_copied(p, &copied)?;
        }
        Ok(())
    }

    /// Copy every file that `archives` leave out. `send` asks the current worker on the
    /// gateway; the worker that the Run froze may not know the question.
    pub(super) fn cover_state(
        &self,
        p: &Prepared,
        context: &Context,
        pattern: &str,
        archives: &[(Value, Receipt)],
        send: &mut dyn FnMut(CheckpointSync) -> Result<SyncResult>,
    ) -> Result<Cover> {
        let question = CheckpointSync::StateFiles(Box::new(StateFiles {
            state_root: context.state_root.clone(),
            pattern: pattern.into(),
            archives: archives.to_vec(),
        }));
        let answer = send(question)?;
        if matches!(answer, SyncResult::Protected) {
            self.hold_state(p)?;
            return Ok(None);
        }
        let mut copied = self.copied(p)?;
        if copied.held {
            copied.held = false;
            copied.held_by = None;
            self.save_copied(p, &copied)?;
        }
        let ready = match answer {
            SyncResult::Idle => return Ok(Some(Vec::new())),
            SyncResult::Ready(ready) => ready,
            _ => return Err(Error::CheckpointConflict),
        };
        let document =
            state_files_document(context, &ready).map_err(|_| Error::CheckpointConflict)?;
        if let Some(copy) = copied.copy.filter(|(known, _)| *known == document) {
            return Ok(Some(vec![copy]));
        }
        let builder = self.runtime_builder.as_ref().ok_or(Error::Configuration)?;
        let SyncResult::Uploaded {
            part_crc64,
            file_sha256,
        } = send(builder.checkpoint_upload(&document)?)?
        else {
            return Err(Error::CheckpointConflict);
        };
        let id = document["checkpoint_id"]
            .as_str()
            .ok_or(Error::CheckpointConflict)?;
        let receipt = verified_receipt(
            &document,
            context,
            id,
            &file_sha256,
            part_crc64,
            |document, parts| builder.verify_upload(document, parts),
        )?;
        let copy = (document, receipt);
        self.save_copied(
            p,
            &Copied {
                attempt_sha256: p.binding.attempt_sha256.clone(),
                copy: Some(copy.clone()),
                ..Copied::default()
            },
        )?;
        Ok(Some(vec![copy]))
    }

    pub(super) fn state_files_view(&self, p: &Prepared) -> Result<Option<Value>> {
        let copied = self.copied(p)?;
        Ok(match copied.copy {
            Some((document, receipt)) => Some(json!({
                "held":copied.held, "checkpoint_id":receipt.checkpoint_id,
                "bytes":receipt.bytes, "verified_at":receipt.verified_at,
                "files":document["files"],
            })),
            None => copied.held.then(|| json!({"held":true})),
        })
    }

    /// The document `id` with links that download its files for twenty minutes. None unless
    /// it is the copy of this Attempt's other files.
    pub(in super::super) fn state_files_download(
        &self,
        p: &Prepared,
        id: &str,
    ) -> Result<Option<Value>> {
        let Some((mut document, receipt)) = self
            .copied(p)?
            .copy
            .filter(|(_, receipt)| receipt.checkpoint_id == id)
        else {
            return Ok(None);
        };
        let builder = self.runtime_builder.as_ref().ok_or(Error::Configuration)?;
        let urls = builder.checkpoint_urls(&document, &receipt)?;
        let (_, manifest) = ml_exp_core::checkpoints::validate_document(&document, None, Some(id))
            .map_err(|_| Error::CheckpointConflict)?;
        let parts = ml_exp_core::checkpoints::archive::parts(&manifest.files)
            .map_err(|_| Error::CheckpointConflict)?;
        if parts.len() != urls.len() {
            return Err(Error::CheckpointConflict);
        }
        let mut downloads: Vec<_> = manifest
            .files
            .iter()
            .map(|file| json!({"path":file.path,"bytes":file.bytes,"sha256":file.sha256,"urls":[]}))
            .collect();
        for (part, url) in parts.iter().zip(urls) {
            downloads[part.file]["urls"]
                .as_array_mut()
                .ok_or(Error::CheckpointConflict)?
                .push(json!(url));
        }
        document["downloads"] = json!(downloads);
        Ok(Some(document))
    }
}

#[cfg(test)]
mod tests;

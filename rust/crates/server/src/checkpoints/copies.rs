//! Verified copies of registered checkpoints, and their withdrawal.
use super::*;

/// Object-store copies. A receipt lives beside the document it describes, sealed,
/// and is written only after the server has read every object back.
impl Store {
    fn archive_name(checkpoint_id: &str) -> Result<OsString> {
        checkpoints::validate_checkpoint_id(checkpoint_id).map_err(why!(Error::Document))?;
        Ok(OsString::from(format!("archive.{checkpoint_id}.json")))
    }
    fn archived_locked(
        &self,
        context: &Context,
        document: &Value,
    ) -> Result<Option<checkpoints::archive::Receipt>> {
        let id = document["checkpoint_id"].as_str().ok_or(Error::Document)?;
        let Some(directory) = self.attempt_directory(context, false)? else {
            return Ok(None);
        };
        let name = Self::archive_name(id)?;
        if !directory.entry_exists(&name)? {
            return Ok(None);
        }
        let file = directory.open_regular_read(&name)?;
        let receipt: checkpoints::archive::Receipt =
            serde_json::from_slice(&directory.read_whole(&name)?).map_err(why!(Error::Document))?;
        receipt.validate(document).map_err(why!(Error::Document))?;
        // Publication is followed by sealing. A stop between the two leaves this exact,
        // valid receipt writable, and sealing it now finishes the same write.
        if ml_exp_io::directory::require_sealed(&file).is_err() {
            ml_exp_io::directory::seal_regular(&file, false)?;
        }
        Ok(Some(receipt))
    }
    /// The verified copy of one registered, not withdrawn checkpoint, if there is one.
    pub fn archived(
        &self,
        context: &Context,
        checkpoint_id: &str,
    ) -> Result<Option<(Value, Option<checkpoints::archive::Receipt>)>> {
        let _guard = self.lock()?;
        let Some(document) = self.read_locked(context, Some(checkpoint_id))?.pop() else {
            return Ok(None);
        };
        let receipt = self.archived_locked(context, &document)?;
        Ok(Some((document, receipt)))
    }
    /// Count sealed archive receipts without repairing publications on a GET.
    /// Withdrawal precedes deletion, so a withdrawn copy has unknown occupancy.
    pub(crate) fn verified_archive_bytes(&self, context: &Context) -> Result<Option<u64>> {
        let _guard = self.lock()?;
        let Some(directory) = self.attempt_directory(context, false)? else {
            return Ok(Some(0));
        };
        let mut total = 0u64;
        for name in directory.entry_names_limited(checkpoints::MAX_FILES)? {
            let filename = name.to_str().ok_or(Error::Document)?;
            let Some(suffix) = filename.strip_prefix("archive.") else {
                continue;
            };
            let id = suffix.strip_suffix(".json").ok_or(Error::Document)?;
            checkpoints::validate_checkpoint_id(id).map_err(why!(Error::Document))?;
            if directory.entry_exists(OsStr::new(&format!("withdrawn.{suffix}")))? {
                return Ok(None);
            }
            let document = Self::read_value(&directory, OsStr::new(suffix))?;
            checkpoints::validate_document(&document, Some(context), Some(id))
                .map_err(why!(Error::Document))?;
            let receipt: checkpoints::archive::Receipt =
                serde_json::from_value(Self::read_value(&directory, &name)?)
                    .map_err(why!(Error::Document))?;
            receipt.validate(&document).map_err(why!(Error::Document))?;
            total = total.checked_add(receipt.bytes).ok_or(Error::Document)?;
        }
        Ok(Some(total))
    }

    /// Every registered document of this Attempt with its verified copy, if any.
    pub fn list_archived(
        &self,
        context: &Context,
    ) -> Result<Vec<(Value, Option<checkpoints::archive::Receipt>)>> {
        let _guard = self.lock()?;
        let mut result = Vec::new();
        for document in self.read_locked(context, None)? {
            let receipt = self.archived_locked(context, &document)?;
            result.push((document, receipt));
        }
        Ok(result)
    }
    /// Keep the first receipt. A second one for the same document is the same
    /// statement made later, so the first is returned.
    pub fn record_archive(
        &self,
        context: &Context,
        receipt: &checkpoints::archive::Receipt,
    ) -> Result<checkpoints::archive::Receipt> {
        let _guard = self.lock()?;
        let document = self
            .read_locked(context, Some(&receipt.checkpoint_id))?
            .pop()
            .ok_or(Error::Document)?;
        receipt.validate(&document).map_err(why!(Error::Document))?;
        if let Some(existing) = self.archived_locked(context, &document)? {
            return Ok(existing);
        }
        let directory = self
            .attempt_directory(context, false)?
            .ok_or(Error::Document)?;
        let name = Self::archive_name(&receipt.checkpoint_id)?;
        let value = serde_json::to_value(receipt).map_err(why!(Error::Document))?;
        directory.publish_new(&name, &Self::encode(&value)?)?;
        let file = directory.open_regular_read(&name)?;
        ml_exp_io::directory::seal_regular(&file, false)?;
        Ok(receipt.clone())
    }
}

impl Store {
    pub fn withdraw(&self, context: &Context, id: &str, plan_id: &str) -> Result<()> {
        checkpoints::validate_checkpoint_id(id).map_err(why!(Error::Document))?;
        ml_exp_core::sources::validate_archive_digest(plan_id).map_err(why!(Error::Document))?;
        let _guard = self.lock()?;
        let directory = self
            .attempt_directory(context, false)?
            .ok_or(Error::Document)?;
        if crate::periodic::pinned(&self.registry_root, context, id).map_err(|_| Error::Document)? {
            return Err(Error::Busy);
        }
        let original = Self::read_value(&directory, OsStr::new(&format!("{id}.json")))?;
        checkpoints::validate_document(&original, Some(context), Some(id))
            .map_err(why!(Error::Document))?;
        let name = format!("withdrawn.{id}.json");
        let value =
            serde_json::json!({"checkpoint_id":id,"plan_id":plan_id,"status":"REMOVAL_REQUESTED"});
        if directory.entry_exists(OsStr::new(&name))? {
            if directory.read_whole(OsStr::new(&name))? != Self::encode(&value)? {
                return Err(Error::Document);
            }
        } else {
            directory.publish_new(OsStr::new(&name), &Self::encode(&value)?)?;
        }
        let file = directory.open_regular_read(OsStr::new(&name))?;
        ml_exp_io::directory::seal_regular(&file, false)?;
        Ok(())
    }

    /// Withdraw an unarchived intermediate checkpoint whose local files were removed by
    /// training's rolling retention (`keep_checkpoints`) before OSS upload completed.
    /// Refuses unless a strictly newer step is already registered for the same Attempt,
    /// ensuring the latest checkpoint can never be silently withdrawn.
    pub fn withdraw_vanished(&self, context: &Context, id: &str, now: &str) -> Result<bool> {
        checkpoints::validate_checkpoint_id(id).map_err(why!(Error::Document))?;
        let _guard = self.lock()?;
        let all = self.read_locked(context, None)?;
        let Some(target) = all
            .iter()
            .find(|doc| doc["checkpoint_id"].as_str() == Some(id))
        else {
            return Ok(false);
        };
        if self.archived_locked(context, target)?.is_some() {
            return Ok(false);
        }
        let target_step = target["step"].as_u64().ok_or(Error::Document)?;
        let has_newer = all
            .iter()
            .any(|doc| doc["step"].as_u64().is_some_and(|s| s > target_step));
        if !has_newer {
            return Ok(false);
        }
        let directory = self
            .attempt_directory(context, false)?
            .ok_or(Error::Document)?;
        let name = format!("withdrawn.{id}.json");
        let value = serde_json::json!({
            "checkpoint_id": id,
            "status": "VANISHED_BEFORE_ARCHIVE",
            "withdrawn_at": now,
        });
        if !directory.entry_exists(OsStr::new(&name))? {
            directory.publish_new(OsStr::new(&name), &Self::encode(&value)?)?;
        }
        let file = directory.open_regular_read(OsStr::new(&name))?;
        ml_exp_io::directory::seal_regular(&file, false)?;
        Ok(true)
    }
}

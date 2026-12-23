//! Native durable registry for backend-resident persistent checkpoints.
//!
//! Authentication, worker capability tokens and provider storage remain
//! outside this module. The registry owns only exact identity binding,
//! generation uniqueness, immutable JSON receipts and safe reads.
use ml_exp_core::checkpoints::{self, Context};
use ml_exp_io::directory::{Directory, FileLock, LockOptions};
use serde_json::Value;
use std::{ffi::OsStr, path::Path};

/// Read one registration through the service that owns the live source Attempt.
/// Callers must still verify its archive receipt in this workspace.
pub(crate) trait RegistrationSource: Send + Sync {
    fn registration(&self, project: &str, reference: &checkpoints::Reference) -> Option<Value>;
}

const NAMESPACE: &str = "persistent-checkpoints";
const LOCK: &str = ".checkpoints.lock";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("checkpoint registry filesystem operation failed")]
    Io(#[from] std::io::Error),
    #[error("checkpoint registry document is invalid")]
    Document,
    #[error("checkpoint registry operation is busy")]
    Busy,
    #[error("checkpoint generation is already bound to another manifest")]
    GenerationConflict,
}
pub type Result<T> = std::result::Result<T, Error>;

pub struct Store {
    registry_root: std::path::PathBuf,
    namespace: Directory,
}

impl Store {
    pub fn open(registry_root: &Path) -> Result<Self> {
        let root = Directory::open(registry_root, true)?;
        let namespace = root.child(OsStr::new(NAMESPACE), true)?;
        namespace.create_lock_file(OsStr::new(LOCK))?;
        Ok(Self {
            registry_root: registry_root.to_owned(),
            namespace,
        })
    }

    pub fn open_existing(registry_root: &Path) -> Result<Self> {
        let root = Directory::open(registry_root, false)?;
        let namespace = root.child(OsStr::new(NAMESPACE), false)?;
        namespace.open_regular_read(OsStr::new(LOCK))?;
        Ok(Self {
            registry_root: registry_root.to_owned(),
            namespace,
        })
    }

    fn lock(&self) -> Result<FileLock> {
        self.namespace
            .lock(OsStr::new(LOCK), LockOptions::default())
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::WouldBlock {
                    Error::Busy
                } else {
                    Error::Io(error)
                }
            })
    }

    fn attempt_directory(&self, context: &Context, create: bool) -> Result<Option<Directory>> {
        checkpoints::context(&serde_json::to_value(context).map_err(why!(Error::Document))?)
            .map_err(why!(Error::Document))?;
        let project = match self.namespace.child(OsStr::new(&context.project), create) {
            Ok(directory) => directory,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(Error::Io(error)),
        };
        let run = match project.child(OsStr::new(&context.run_id), create) {
            Ok(directory) => directory,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(Error::Io(error)),
        };
        match run.child(OsStr::new(&context.attempt_id), create) {
            Ok(directory) => Ok(Some(directory)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::Io(error)),
        }
    }

    fn encode(value: &Value) -> Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(value).map_err(why!(Error::Document))?;
        bytes.push(b'\n');
        Ok(bytes)
    }

    fn read_value(directory: &Directory, name: &OsStr) -> Result<Value> {
        let file = directory.open_regular_read(name)?;
        ml_exp_io::directory::require_sealed(&file).map_err(|_| Error::Document)?;
        let bytes = directory.read_whole(name)?;
        serde_json::from_slice(&bytes).map_err(why!(Error::Document))
    }

    fn names(directory: &Directory) -> Result<Vec<std::ffi::OsString>> {
        let mut names = directory
            .entry_names_limited(checkpoints::MAX_FILES)?
            .into_iter()
            .filter(|name| {
                name.to_str().is_some_and(|value| {
                    value.starts_with("checkpoint.") && value.ends_with(".json")
                })
            })
            .collect::<Vec<_>>();
        names.sort();
        Ok(names)
    }

    fn read_locked(&self, context: &Context, checkpoint_id: Option<&str>) -> Result<Vec<Value>> {
        let Some(directory) = self.attempt_directory(context, false)? else {
            return Ok(Vec::new());
        };
        if let Some(checkpoint_id) = checkpoint_id {
            checkpoints::validate_checkpoint_id(checkpoint_id).map_err(why!(Error::Document))?;
            let name = OsString::from(format!("{checkpoint_id}.json"));
            if !directory.entry_exists(&name)?
                || directory.entry_exists(OsStr::new(&format!("withdrawn.{checkpoint_id}.json")))?
            {
                return Ok(Vec::new());
            }
            let value = Self::read_value(&directory, &name)?;
            checkpoints::validate_document(&value, Some(context), Some(checkpoint_id))
                .map_err(why!(Error::Document))?;
            return Ok(vec![value]);
        }
        let mut values = Vec::new();
        for name in Self::names(&directory)? {
            if directory
                .entry_exists(OsStr::new(&format!("withdrawn.{}", name.to_string_lossy())))?
            {
                continue;
            }
            let value = Self::read_value(&directory, &name)?;
            checkpoints::validate_document(
                &value,
                Some(context),
                name.to_str().and_then(|name| name.strip_suffix(".json")),
            )
            .map_err(why!(Error::Document))?;
            values.push(value);
        }
        Ok(values)
    }

    pub fn list(&self, context: &Context) -> Result<Vec<Value>> {
        let _guard = self.lock()?;
        self.read_locked(context, None)
    }

    pub fn read(&self, context: &Context, checkpoint_id: &str) -> Result<Option<Value>> {
        let _guard = self.lock()?;
        Ok(self.read_locked(context, Some(checkpoint_id))?.pop())
    }

    pub fn register(&self, context: &Context, ready: &Value, registered_at: &str) -> Result<Value> {
        let _guard = self.lock()?;
        let candidate = checkpoints::document(context, ready).map_err(why!(Error::Document))?;
        let checkpoint_id = candidate["checkpoint_id"]
            .as_str()
            .ok_or(Error::Document)?
            .to_owned();
        if let Some(existing) = self.read_locked(context, Some(&checkpoint_id))?.pop() {
            return Ok(existing);
        }
        if self.attempt_directory(context, false)?.is_some_and(|d| {
            d.entry_exists(OsStr::new(&format!("withdrawn.{checkpoint_id}.json")))
                .unwrap_or(true)
        }) {
            return Err(Error::Document);
        }
        let existing = self.read_locked(context, None)?;
        checkpoints::ensure_generation_compatible(&existing, &candidate).map_err(|error| {
            match error {
                checkpoints::Error::GenerationConflict => Error::GenerationConflict,
                _ => Error::Document,
            }
        })?;
        let registered =
            checkpoints::register(&candidate, registered_at).map_err(why!(Error::Document))?;
        let directory = self
            .attempt_directory(context, true)?
            .ok_or(Error::Document)?;
        let name = OsString::from(format!("{checkpoint_id}.json"));
        directory.publish_new(&name, &Self::encode(&registered)?)?;
        let file = directory.open_regular_read(&name)?;
        ml_exp_io::directory::seal_regular(&file, false)?;
        Ok(registered)
    }
}

use std::ffi::OsString;

/// Which Attempt registered a checkpoint, for a request that names only the Run.
impl Store {
    /// The Attempt of this Run holding this registered, not withdrawn checkpoint.
    /// A checkpoint identity covers its Attempt, so a second holder is refused.
    pub fn attempt_of(
        &self,
        project: &str,
        run: &str,
        checkpoint_id: &str,
    ) -> Result<Option<String>> {
        ml_exp_core::identity::validate_id(project).map_err(why!(Error::Document))?;
        ml_exp_core::identity::validate_id(run).map_err(why!(Error::Document))?;
        checkpoints::validate_checkpoint_id(checkpoint_id).map_err(why!(Error::Document))?;
        let child =
            |directory: &Directory, name: &str| match directory.child(OsStr::new(name), false) {
                Ok(directory) => Ok(Some(directory)),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(error) => Err(Error::Io(error)),
            };
        let _guard = self.lock()?;
        let Some(project) = child(&self.namespace, project)? else {
            return Ok(None);
        };
        let Some(run) = child(&project, run)? else {
            return Ok(None);
        };
        let name = OsString::from(format!("{checkpoint_id}.json"));
        let withdrawn = OsString::from(format!("withdrawn.{checkpoint_id}.json"));
        let mut found = None;
        for attempt in run.entry_names_limited(checkpoints::MAX_FILES)? {
            let Some(attempt) = attempt
                .to_str()
                .filter(|a| ml_exp_core::identity::validate_attempt(a).is_ok())
            else {
                continue;
            };
            let Some(directory) = child(&run, attempt)? else {
                continue;
            };
            if directory.entry_exists(&name)? && !directory.entry_exists(&withdrawn)? {
                if found.is_some() {
                    return Err(Error::Document);
                }
                found = Some(attempt.to_owned());
            }
        }
        Ok(found)
    }
}

/// Fill the Attempt a reference left out from the registry. `Ok(false)` means no
/// Attempt of that Run registered the checkpoint. A named Attempt is kept as given,
/// and the exact read that follows refuses it when the checkpoint is not its own.
pub fn resolve(
    registry_root: &Path,
    project: &str,
    reference: &mut checkpoints::Reference,
) -> Result<bool> {
    if !reference.unresolved() {
        return Ok(true);
    }
    let store = match Store::open_existing(registry_root) {
        Ok(store) => store,
        Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(false);
        }
        Err(error) => return Err(error),
    };
    match store.attempt_of(project, &reference.run_id, &reference.checkpoint_id)? {
        Some(attempt) => {
            reference.attempt_id = attempt;
            Ok(true)
        }
        None => Ok(false),
    }
}

/// A retry may leave its Attempt out: a restart is from the retried Attempt, and a
/// checkpoint belongs to the Attempt that registered it. `Ok(false)` as [`resolve`].
pub fn resolve_retry(
    registry_root: &Path,
    project: &str,
    retried: &str,
    request: &mut ml_exp_core::first_submission::native::retry::Request,
) -> Result<bool> {
    if let Some(start) = request
        .restart_from
        .as_mut()
        .filter(|start| start.attempt_id.is_empty())
    {
        start.attempt_id = retried.into();
    }
    match request.resume_from.as_mut() {
        Some(reference) => resolve(registry_root, project, reference),
        None => Ok(true),
    }
}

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

#[cfg(test)]
mod tests;

//! Native durable registry for backend-resident persistent checkpoints.
//!
//! Authentication, worker capability tokens and provider storage remain
//! outside this module. The registry owns only exact identity binding,
//! generation uniqueness, immutable JSON receipts and safe reads.
use ml_exp_core::checkpoints::{self, Context};
use ml_exp_io::directory::{Directory, FileLock, LockOptions, Wait};
use serde_json::Value;
use std::{ffi::OsStr, path::Path};

/// Read one registration through the service that owns the live source Attempt.
/// Callers must still verify its archive receipt in this workspace.
pub(crate) trait RegistrationSource: Send + Sync {
    fn registration(&self, project: &str, reference: &checkpoints::Reference) -> Option<Value>;
}

const NAMESPACE: &str = "persistent-checkpoints";
const LOCK: &str = ".checkpoints.lock";
/// Each holder reads or writes a few small files.
const LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("checkpoint registry filesystem operation failed")]
    Io(#[from] std::io::Error),
    #[error("checkpoint registry document is invalid")]
    Document,
    #[error("checkpoint registry operation is busy")]
    Busy,
    #[error("checkpoint generation is already bound to another manifest")]
    GenerationConflict { same_weights: bool },
    #[error("checkpoint was withdrawn")]
    Withdrawn,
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
            .lock(
                OsStr::new(LOCK),
                LockOptions {
                    wait: Wait::Until {
                        deadline: std::time::Instant::now() + LOCK_WAIT,
                        cancelled: None,
                    },
                    ..Default::default()
                },
            )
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

    /// A document that is valid for its own name is complete. A stop between publishing and
    /// sealing leaves it writable, and sealing it now finishes the same write.
    fn read_document(directory: &Directory, name: &OsStr, context: &Context) -> Result<Value> {
        let file = directory.open_regular_read(name)?;
        let value: Value =
            serde_json::from_slice(&directory.read_whole(name)?).map_err(why!(Error::Document))?;
        checkpoints::validate_document(
            &value,
            Some(context),
            name.to_str().and_then(|name| name.strip_suffix(".json")),
        )
        .map_err(why!(Error::Document))?;
        if ml_exp_io::directory::require_sealed(&file).is_err() {
            ml_exp_io::directory::seal_regular(&file, false)?;
        }
        Ok(value)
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
            return Ok(vec![Self::read_document(&directory, &name, context)?]);
        }
        let mut values = Vec::new();
        for name in Self::names(&directory)? {
            if directory
                .entry_exists(OsStr::new(&format!("withdrawn.{}", name.to_string_lossy())))?
            {
                continue;
            }
            values.push(Self::read_document(&directory, &name, context)?);
        }
        // A file name is a hash, so its order says nothing. The last entry is the latest step.
        values.sort_by_cached_key(checkpoints::order);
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
            return Err(Error::Withdrawn);
        }
        let existing = self.read_locked(context, None)?;
        checkpoints::ensure_generation_compatible(&existing, &candidate).map_err(|error| {
            match error {
                checkpoints::Error::GenerationConflict => Error::GenerationConflict {
                    same_weights: existing
                        .iter()
                        .any(|value| checkpoints::same_weights(value, &candidate).unwrap_or(false)),
                },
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

mod copies;

#[cfg(test)]
mod tests;

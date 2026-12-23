//! Unix deletion fences over retained directory capabilities. No research asset
//! removal or provider effect occurs here. Other platforms are not accepted as
//! a server replacement by this branch.
#![cfg(unix)]
#![forbid(unsafe_code)]

use ml_exp_core::identity::{validate_id, validate_observation_id};
use ml_exp_io::directory::{Directory, FileLock, LockOptions, Wait};
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    io,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

type Result<T> = std::result::Result<T, Error>;
const LOCK: &str = ".run-deletion.lock";
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid Run deletion identity")]
    InvalidIdentity,
    #[error("Run is busy; retry deletion")]
    Busy,
    #[error("Run was deleted by an administrator")]
    Deleted,
    #[error("exclusive Run deletion guard required")]
    ExclusiveRequired,
    #[error("Run deletion storage I/O failed")]
    Io(#[from] io::Error),
}

#[derive(Debug, Default)]
struct Anchors {
    root: OnceLock<Directory>,
    deleted: OnceLock<Directory>,
    projects: Mutex<BTreeMap<String, Directory>>,
}
#[derive(Clone, Debug)]
pub struct RunFence {
    root: PathBuf,
    anchors: Arc<Anchors>,
}
pub struct Guard<'a> {
    fence: &'a RunFence,
    _file: FileLock,
    exclusive: bool,
}

fn fixed(cell: &OnceLock<Directory>, candidate: Directory) -> io::Result<Directory> {
    let _ = cell.set(candidate);
    cell.get()
        .cloned()
        .ok_or_else(|| io::Error::other("directory anchor unavailable"))
}

impl RunFence {
    /// Construction is side-effect free. Descriptors are pinned on first use;
    /// clones share the same root/deleted/project capabilities thereafter.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            anchors: Arc::new(Anchors::default()),
        }
    }

    /// Display/provenance only. Actual filesystem operations never use this path.
    pub fn path(&self, project: &str, run: &str) -> Result<PathBuf> {
        self.leaf(project, run)?;
        Ok(self
            .root
            .join("deleted-runs")
            .join(project)
            .join(format!("{run}.json")))
    }
    fn leaf(&self, project: &str, run: &str) -> Result<String> {
        validate_id(project).map_err(why!(Error::InvalidIdentity))?;
        validate_observation_id(run).map_err(why!(Error::InvalidIdentity))?;
        Ok(format!("{run}.json"))
    }
    fn directory(&self, create: bool) -> io::Result<Directory> {
        if let Some(directory) = self.anchors.root.get() {
            return Ok(directory.clone());
        }
        fixed(&self.anchors.root, Directory::open(&self.root, create)?)
    }
    fn deleted_directory(&self, create: bool) -> io::Result<Directory> {
        if let Some(directory) = self.anchors.deleted.get() {
            return Ok(directory.clone());
        }
        fixed(
            &self.anchors.deleted,
            self.directory(create)?
                .child(OsStr::new("deleted-runs"), create)?,
        )
    }
    fn project_directory(&self, project: &str, create: bool) -> Result<Option<Directory>> {
        let mut projects = self
            .anchors
            .projects
            .lock()
            .map_err(|_| io::Error::other("directory anchor lock poisoned"))?;
        if let Some(directory) = projects.get(project) {
            return Ok(Some(directory.clone()));
        }
        let result = self
            .deleted_directory(create)
            .and_then(|root| root.child(OsStr::new(project), create));
        match result {
            Ok(directory) => {
                projects.insert(project.into(), directory.clone());
                Ok(Some(directory))
            }
            Err(error) if !create && error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
    fn lock(&self, exclusive: bool, blocking: bool, initialize: bool) -> Result<Guard<'_>> {
        let directory = self.directory(initialize)?;
        let result = directory.lock(
            OsStr::new(LOCK),
            LockOptions {
                create: initialize,
                shared: !exclusive,
                write: false,
                wait: if blocking { Wait::Block } else { Wait::Try },
            },
        );
        match result {
            Ok(file) => {
                // Writable initialization pins/creates the metadata root. A
                // read-only observer must never repair missing filesystem state.
                if initialize {
                    self.deleted_directory(true)?;
                }
                Ok(Guard {
                    fence: self,
                    _file: file,
                    exclusive,
                })
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Err(Error::Busy),
            Err(error) => Err(error.into()),
        }
    }
    pub fn shared(&self) -> Result<Guard<'_>> {
        self.lock(false, true, true)
    }
    /// Shared observation over an existing root and regular lock. Never creates
    /// directories, lock files or metadata; absence/corruption fails closed.
    pub fn shared_existing(&self) -> Result<Guard<'_>> {
        self.lock(false, true, false)
    }
    pub fn exclusive(&self, blocking: bool) -> Result<Guard<'_>> {
        self.lock(true, blocking, true)
    }
    /// Acquire the existing regular lock exclusively without initializing or
    /// repairing the root, lock or metadata. Explicit `Guard::mark` may publish
    /// a tombstone afterwards; lock absence itself remains an error.
    pub fn exclusive_existing(&self, blocking: bool) -> Result<Guard<'_>> {
        self.lock(true, blocking, false)
    }
    pub fn guard(&self, project: &str, run: &str) -> Result<Guard<'_>> {
        self.leaf(project, run)?;
        self.observation_guard(project, run)
    }
    pub fn observation_guard(&self, project: &str, run: &str) -> Result<Guard<'_>> {
        let guard = self.shared()?;
        guard.require_observed_live(project, run)?;
        Ok(guard)
    }
    /// Observe an existing Run without initializing any filesystem object.
    /// A missing lock is unavailable evidence and is never silently rebuilt.
    pub fn existing_observation_guard(&self, project: &str, run: &str) -> Result<Guard<'_>> {
        let guard = self.shared_existing()?;
        guard.require_observed_live(project, run)?;
        Ok(guard)
    }
    pub fn is_deleted(&self, project: &str, run: &str) -> Result<bool> {
        let name = match self.leaf(project, run) {
            Ok(name) => name,
            Err(Error::InvalidIdentity) => return Ok(false),
            Err(error) => return Err(error),
        };
        match self.project_directory(project, false)? {
            Some(directory) => Ok(directory.entry_exists(OsStr::new(&name))?),
            None => Ok(false),
        }
    }
    pub fn mark(
        &self,
        project: &str,
        run: &str,
        metadata: &Map<String, Value>,
        at: &str,
    ) -> Result<Value> {
        self.leaf(project, run)?;
        self.exclusive(false)?.mark(project, run, metadata, at)
    }
}

impl Guard<'_> {
    pub fn require_observed_live(&self, project: &str, run: &str) -> Result<()> {
        if self.fence.is_deleted(project, run)? {
            Err(Error::Deleted)
        } else {
            Ok(())
        }
    }
    pub fn require_live(&self, project: &str, run: &str) -> Result<()> {
        self.fence.leaf(project, run)?;
        self.require_observed_live(project, run)
    }
    pub fn is_deleted(&self, project: &str, run: &str) -> Result<bool> {
        self.fence.is_deleted(project, run)
    }
    pub fn mark(
        &self,
        project: &str,
        run: &str,
        metadata: &Map<String, Value>,
        at: &str,
    ) -> Result<Value> {
        if !self.exclusive {
            return Err(Error::ExclusiveRequired);
        }
        let name = self.fence.leaf(project, run)?;
        let directory = self
            .fence
            .project_directory(project, true)?
            .ok_or_else(|| io::Error::other("project directory unavailable"))?;
        if directory.entry_exists(OsStr::new(&name))? {
            return Ok(read_existing(&directory, OsStr::new(&name)).unwrap_or(json!({})));
        }
        let mut record = metadata.clone();
        record.insert("project".into(), json!(project));
        record.insert("run_id".into(), json!(run));
        record.insert("status".into(), json!("DELETED"));
        record.insert("deleted_at".into(), json!(at));
        let value = Value::Object(record);
        let bytes = serde_json::to_vec(&value).map_err(io::Error::other)?;
        match directory.publish_new(OsStr::new(&name), &bytes) {
            Ok(()) => Ok(value),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                Ok(read_existing(&directory, OsStr::new(&name)).unwrap_or(json!({})))
            }
            Err(error) => Err(error.into()),
        }
    }
}
fn read_existing(directory: &Directory, name: &OsStr) -> io::Result<Value> {
    serde_json::from_slice(&directory.read_whole(name)?).map_err(io::Error::other)
}

#[cfg(test)]
mod tests;

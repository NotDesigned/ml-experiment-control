//! Durable immutable source trees and archive receipts.
//!
//! This store never imports a Project implicitly,
//! executes repository code, or retries a publication whose effect is unclear.
use super::archive;
use ml_exp_core::sources::{
    self, CodeFile, CodeManifest, Metadata, Policy, TreeDigest, TreeEntry, TreeKind, TreePlan,
};
use ml_exp_io::directory::{Directory, FileLock, LockOptions, Wait};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::MetadataExt,
    path::Path,
};

mod cas;
pub use cas::{Migration, MigrationReport};

mod content;
pub use content::CodeContent;
use content::{Files, cleanup_stage, listing_of, seal_check, seal_tree, topology};

const NAMESPACE: &str = "source-revisions";
const SOURCES: &str = "sources";
const IMPORTS: &str = "imports";
const STAGING: &str = "staging";
const LOCK: &str = ".sources.lock";
const POLICY: &str = "policy.json";
const METADATA: &str = "source.json";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("source storage I/O failed")]
    Io(#[from] std::io::Error),
    #[error("source archive or immutable metadata is invalid")]
    Archive,
    #[error("training outputs found in source archive")]
    TrainingOutputs,
    #[error("source archive exceeds an explicit bound")]
    Limit,
    #[error("source storage identity or policy is invalid")]
    Identity,
    #[error(
        "source storage operation may have published an effect: {0}; inspect the exact receipt"
    )]
    EffectUncertain(String),
    #[error("source storage is busy")]
    Busy,
}

impl From<sources::Error> for Error {
    fn from(_: sources::Error) -> Self {
        Self::Archive
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub struct Store {
    namespace: Directory,
    sources: Directory,
    imports: Directory,
    staging: Directory,
    policy: Policy,
}

fn encode(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(value).map_err(why!(Error::Identity))?;
    bytes.push(b'\n');
    if bytes.len() > sources::MAX_METADATA_BYTES {
        return Err(Error::Identity);
    }
    Ok(bytes)
}

fn policy_value(policy: &Policy) -> Result<Value> {
    serde_json::to_value(policy).map_err(why!(Error::Identity))
}

impl Store {
    pub fn initialize(workspace_root: &Path, policy: Policy) -> Result<()> {
        policy.validate().map_err(why!(Error::Identity))?;
        let root = Directory::open(workspace_root, false)?;
        let namespace = root.create_new_child(OsStr::new(NAMESPACE))?;
        namespace.publish_new(OsStr::new(POLICY), &encode(&policy_value(&policy)?)?)?;
        let policy_file = namespace.open_regular_read(OsStr::new(POLICY))?;
        ml_exp_io::directory::seal_regular(&policy_file, false)?;
        let lock = namespace.create_new_regular(OsStr::new(LOCK))?;
        lock.sync_all()?;
        namespace.create_new_child(OsStr::new(SOURCES))?;
        namespace.create_new_child(OsStr::new(IMPORTS))?;
        namespace.create_new_child(OsStr::new(STAGING))?;
        Ok(())
    }

    pub fn open(workspace_root: &Path, expected: Policy) -> Result<Self> {
        expected.validate().map_err(why!(Error::Identity))?;
        let root = Directory::open(workspace_root, false)?;
        let namespace = root.child(OsStr::new(NAMESPACE), false)?;
        let policy = serde_json::from_slice::<Policy>(
            &namespace.read_regular(OsStr::new(POLICY), sources::MAX_METADATA_BYTES as u64)?,
        )
        .map_err(why!(Error::Identity))?;
        if policy.validate().is_err()
            || policy.max_archive_bytes != expected.max_archive_bytes
            || policy.max_source_bytes != expected.max_source_bytes
            || policy.max_source_files != expected.max_source_files
        {
            return Err(Error::Identity);
        }
        namespace.open_regular_read(OsStr::new(LOCK))?;
        let sources_dir = namespace.child(OsStr::new(SOURCES), false)?;
        let imports = namespace.child(OsStr::new(IMPORTS), false)?;
        let staging = namespace.child(OsStr::new(STAGING), false)?;
        Ok(Self {
            namespace,
            sources: sources_dir,
            imports,
            staging,
            policy,
        })
    }

    fn lock(&self) -> Result<FileLock> {
        self.namespace
            .lock(
                OsStr::new(LOCK),
                LockOptions {
                    wait: Wait::Until {
                        deadline: std::time::Instant::now() + std::time::Duration::from_secs(5),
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

    fn read_metadata(
        directory: &Directory,
        project: &str,
        source_id: &str,
        policy: &Policy,
    ) -> Result<Metadata> {
        let file = directory.open_regular_read(OsStr::new(METADATA))?;
        ml_exp_io::directory::require_sealed(&file).map_err(|_| Error::Archive)?;
        let mut bytes = Vec::new();
        (&file)
            .take((sources::MAX_METADATA_BYTES + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() > sources::MAX_METADATA_BYTES {
            return Err(Error::Archive);
        }
        let value: Value = serde_json::from_slice(&bytes).map_err(why!(Error::Archive))?;
        Metadata::from_value(&value, project, source_id, policy).map_err(why!(Error::Archive))
    }

    fn verify_tree(
        &self,
        project: &str,
        source_id: &str,
        directory: &Directory,
    ) -> Result<Metadata> {
        let tree = directory.child(OsStr::new("tree"), false)?;
        seal_check(&tree)?;
        let (plan, files) = topology(&tree, "")?;
        let mut digest =
            TreeDigest::new(TreePlan::new(plan, &self.policy).map_err(why!(Error::Archive))?);
        while let Some(request) = digest.next_chunk() {
            let (parent, name) = files.get(request.path).ok_or(Error::Archive)?;
            let mut file = parent.open_regular_read(name)?;
            file.seek(SeekFrom::Start(request.offset))?;
            let mut bytes = vec![0u8; request.len];
            file.read_exact(&mut bytes)?;
            digest = digest.consume(&bytes).map_err(why!(Error::Archive))?;
        }
        let tree_digest = digest.finish().map_err(why!(Error::Archive))?;
        let metadata = Self::read_metadata(directory, project, source_id, &self.policy)?;
        if metadata.tree_digest() != tree_digest {
            return Err(Error::Archive);
        }
        Ok(metadata)
    }

    fn receipt(&self, project: &str, archive_sha: &str) -> Result<Option<(Directory, Metadata)>> {
        let project_dir = match self.imports.child(OsStr::new(project), false) {
            Ok(value) => value,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(Error::Io(error)),
        };
        let file = match project_dir.open_regular_read(OsStr::new(archive_sha)) {
            Ok(value) => value,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(Error::Io(error)),
        };
        ml_exp_io::directory::require_sealed(&file).map_err(|_| Error::Archive)?;
        let value: Value = serde_json::from_reader(file).map_err(why!(Error::Archive))?;
        if value.get("schema_version").and_then(Value::as_u64) != Some(1)
            || value.get("project").and_then(Value::as_str) != Some(project)
            || value.get("archive_sha256").and_then(Value::as_str) != Some(archive_sha)
        {
            return Err(Error::Archive);
        }
        let source_id = value
            .get("source_id")
            .and_then(Value::as_str)
            .ok_or(Error::Archive)?;
        sources::validate_source_id(source_id).map_err(why!(Error::Identity))?;
        let project_sources = self.sources.child(OsStr::new(project), false)?;
        let source = project_sources.child(OsStr::new(source_id), false)?;
        let metadata = self.verify_tree(project, source_id, &source)?;
        if value.get("tree_digest").and_then(Value::as_str) != Some(metadata.tree_digest()) {
            return Err(Error::Archive);
        }
        Ok(Some((source, metadata)))
    }

    pub fn find_archive(&self, project: &str, archive_sha: &str) -> Result<Option<Metadata>> {
        sources::validate_archive_digest(archive_sha).map_err(why!(Error::Identity))?;
        let _guard = self.lock()?;
        Ok(self
            .receipt(project, archive_sha)?
            .map(|(_, metadata)| metadata))
    }

    pub fn read(&self, project: &str, source_id: &str) -> Result<Metadata> {
        ml_exp_core::identity::validate_id(project).map_err(why!(Error::Identity))?;
        sources::validate_source_id(source_id).map_err(why!(Error::Identity))?;
        // No lock: a source appears by one atomic rename of a tree already sealed
        // and only exchanges with a verified identical sealed tree. Receipts do need the lock,
        // because publish_new and seal_regular are two steps.
        let project_sources = self.sources.child(OsStr::new(project), false)?;
        let source = project_sources.child(OsStr::new(source_id), false)?;
        self.verify_tree(project, source_id, &source)
    }

    /// A verified source small enough to deliver to a job. The configured store limit
    /// is about what may be built into an image, and is not this limit.
    fn code_tree(&self, project: &str, source_id: &str) -> Result<(Vec<TreeEntry>, Files)> {
        ml_exp_core::identity::validate_id(project).map_err(why!(Error::Identity))?;
        sources::validate_source_id(source_id).map_err(why!(Error::Identity))?;
        let project_sources = self.sources.child(OsStr::new(project), false)?;
        let source = project_sources.child(OsStr::new(source_id), false)?;
        // Sizes and names first: one that is too large is refused without being read.
        let (entries, files) = topology(&source.child(OsStr::new("tree"), false)?, "")?;
        let bytes = entries
            .iter()
            .map(|entry| match entry.kind {
                TreeKind::File { size, .. } => size,
                TreeKind::Directory => 0,
            })
            .fold(0u64, u64::saturating_add);
        if bytes > sources::MAX_CODE_BYTES
            || entries.len() > ml_exp_core::artifacts::MAX_FILES
            || !listing_of(source_id, &entries).listing_fits()
        {
            return Err(Error::Limit);
        }
        self.verify_tree(project, source_id, &source)?;
        Ok((entries, files))
    }
    pub fn check_code(&self, project: &str, source_id: &str) -> Result<()> {
        self.code_tree(project, source_id).map(|_| ())
    }
    pub fn code_manifest(&self, project: &str, source_id: &str) -> Result<CodeManifest> {
        let (entries, mut opened) = self.code_tree(project, source_id)?;
        let mut directories = Vec::new();
        let mut files = Vec::new();
        for entry in entries {
            let TreeKind::File { size, executable } = entry.kind else {
                directories.push(entry.path);
                continue;
            };
            let (parent, name) = opened.remove(&entry.path).ok_or(Error::Archive)?;
            let (sha256, bytes) =
                ml_exp_io::artifacts::hash(&mut parent.open_regular_read(&name)?)?;
            if bytes != size {
                return Err(Error::Archive);
            }
            files.push(CodeFile {
                path: entry.path,
                bytes,
                sha256,
                executable,
            });
        }
        directories.sort();
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(CodeManifest {
            source_id: source_id.to_owned(),
            directories,
            files,
        })
    }
    pub fn code_content(&self, project: &str, source_id: &str) -> Result<CodeContent> {
        let (entries, files) = self.code_tree(project, source_id)?;
        let sizes: BTreeMap<String, u64> = entries
            .into_iter()
            .filter_map(|entry| match entry.kind {
                TreeKind::File { size, .. } => Some((entry.path, size)),
                TreeKind::Directory => None,
            })
            .collect();
        // Both maps are ordered by path, which is the order the manifest lists.
        let files = files
            .into_iter()
            .map(|(path, (parent, name))| -> Result<_> {
                let size = *sizes.get(&path).ok_or(Error::Archive)?;
                Ok((parent, name, size))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(CodeContent {
            bytes: sizes.values().sum(),
            files,
        })
    }
}

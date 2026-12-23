//! Source archive validation and exact tree identities. Files, directory
//! observations, time and archive digests are explicit inputs. No source is run.
use crate::{canonical, identity};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

mod naming;
pub use naming::{
    CodeFile, CodeManifest, Metadata, response, source_id, tree_source_id, validate_archive_digest,
    validate_source_id,
};

/// Recognize downloaded run trees, without banning source files just because
/// the project uses a directory called scratch or artifacts.
pub fn result_directory(path: &str) -> bool {
    path.split('/')
        .any(|part| matches!(part, "scratch" | "artifacts" | "results" | "outputs"))
}

pub const CHUNK_BYTES: usize = 1024 * 1024;
pub const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_SOURCE_BYTES: u64 = 1024 * 1024 * 1024;
pub const MAX_SOURCE_FILES: usize = 100_000;
pub const MAX_PATH_BYTES: usize = 4096;
pub const MAX_DEPTH: usize = 128;
pub const MAX_TOPOLOGY_ENTRIES: usize = 100_000;
pub const MAX_TOPOLOGY_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_METADATA_BYTES: usize = 64 * 1024;
/// The file bytes one Run may carry outside its image. Every Attempt holds its own
/// copy on backend storage, so large files belong in `ml-exp data upload`.
pub const MAX_CODE_BYTES: u64 = 64 * 1024 * 1024;
/// The server's bound on a JSON response, which a code listing has to pass through.
pub const MAX_CODE_LISTING_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Policy {
    pub max_archive_bytes: u64,
    pub max_source_bytes: u64,
    pub max_source_files: usize,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            max_archive_bytes: 64 * 1024 * 1024,
            max_source_bytes: 256 * 1024 * 1024,
            max_source_files: 20_000,
        }
    }
}
impl Policy {
    pub fn validate(&self) -> Result<()> {
        if self.max_archive_bytes == 0
            || self.max_archive_bytes > MAX_ARCHIVE_BYTES
            || self.max_source_bytes == 0
            || self.max_source_bytes > MAX_SOURCE_BYTES
            || self.max_source_files == 0
            || self.max_source_files > MAX_SOURCE_FILES
        {
            return Err(Error::Policy);
        }
        Ok(())
    }
    /// Includes tar/PAX framing, not just regular-file payload. The I/O boundary
    /// must apply this bound to the complete decompressed stream.
    pub fn expanded_archive_limit(&self) -> Result<u64> {
        self.validate()?;
        Ok(self.max_source_bytes + self.max_source_files as u64 * 2048 + CHUNK_BYTES as u64)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid finite source archive policy")]
    Policy,
    #[error("invalid or escaping source archive path")]
    Path,
    #[error("source archive has duplicate paths")]
    Duplicate,
    #[error("source kind or Git proposal operation is not implemented")]
    Unsupported,
    #[error("source archive or metadata exceeds its explicit bound")]
    Limit,
    #[error("source topology is incomplete or contradictory")]
    Topology,
    #[error("source tree chunk differs from the exact requested frame")]
    Chunk,
    #[error("source archive or tree hash is incomplete")]
    Incomplete,
    #[error("invalid or mismatched source identity")]
    Identity,
    #[error("invalid source metadata or observation")]
    Metadata,
}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberKind {
    Directory,
    File,
    Symlink,
    Other,
}
fn parts(raw: &str) -> Vec<&str> {
    raw.split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect()
}
fn relative(raw: &str) -> Result<String> {
    if raw.is_empty()
        || raw.starts_with('/')
        || raw.contains(['\\', '\0'])
        || raw.len() > MAX_PATH_BYTES
    {
        return Err(Error::Path);
    }
    let components = parts(raw);
    if components.is_empty()
        || components.len() > MAX_DEPTH
        || components.iter().any(|part| *part == "..")
    {
        return Err(Error::Path);
    }
    Ok(components.join("/"))
}
/// None is only the ignored `.`/`./` root directory. Symlinks, hard links and
/// special entries are unsupported even when their textual path looks safe.
pub fn archive_path(raw: &str, kind: MemberKind, policy: &Policy) -> Result<Option<String>> {
    policy.validate()?;
    if kind == MemberKind::Directory && [".", "./"].contains(&raw) {
        return Ok(None);
    }
    let path = relative(raw)?;
    if !matches!(kind, MemberKind::Directory | MemberKind::File) {
        return Err(Error::Unsupported);
    }
    Ok(Some(path))
}
pub struct ArchiveState {
    policy: Policy,
    seen: BTreeSet<String>,
    path_bytes: usize,
    files: usize,
    bytes: u64,
}
pub struct ArchiveSummary {
    pub entries: usize,
    pub files: usize,
    pub expanded_bytes: u64,
}
impl ArchiveState {
    pub fn new(policy: Policy) -> Result<Self> {
        policy.validate()?;
        Ok(Self {
            policy,
            seen: BTreeSet::new(),
            path_bytes: 0,
            files: 0,
            bytes: 0,
        })
    }
    pub fn accept(
        mut self,
        raw: &str,
        kind: MemberKind,
        size: u64,
    ) -> Result<(Self, Option<String>)> {
        let Some(path) = archive_path(raw, kind, &self.policy)? else {
            return Ok((self, None));
        };
        if !self.seen.insert(path.clone()) {
            return Err(Error::Duplicate);
        }
        self.path_bytes = self
            .path_bytes
            .checked_add(path.len())
            .ok_or(Error::Limit)?;
        if self.seen.len() > self.policy.max_source_files || self.path_bytes > MAX_TOPOLOGY_BYTES {
            return Err(Error::Limit);
        }
        if kind == MemberKind::File {
            self.files += 1;
            self.bytes = self.bytes.checked_add(size).ok_or(Error::Limit)?;
            if self.bytes > self.policy.max_source_bytes {
                return Err(Error::Limit);
            }
        }
        Ok((self, Some(path)))
    }
    pub fn finish(self) -> Result<ArchiveSummary> {
        if self.files == 0 {
            return Err(Error::Incomplete);
        }
        Ok(ArchiveSummary {
            entries: self.seen.len(),
            files: self.files,
            expanded_bytes: self.bytes,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeKind {
    Directory,
    File { size: u64, executable: bool },
}
#[derive(Clone, PartialEq, Eq)]
pub struct TreeEntry {
    pub path: String,
    pub kind: TreeKind,
}
pub struct TreePlan {
    entries: Vec<TreeEntry>,
    bytes: u64,
    files: usize,
}
impl TreePlan {
    /// Entries are actual observed topology, not tar members: all parent
    /// directories must appear. This planner grants no archive/path authority.
    pub fn new(entries: Vec<TreeEntry>, policy: &Policy) -> Result<Self> {
        policy.validate()?;
        if entries.len() > MAX_TOPOLOGY_ENTRIES {
            return Err(Error::Limit);
        }
        let mut table = BTreeMap::new();
        let mut children: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut path_bytes = 0usize;
        let mut bytes = 0u64;
        let mut files = 0usize;
        for entry in entries {
            let normalized = relative(&entry.path)?;
            if normalized != entry.path {
                return Err(Error::Topology);
            }
            path_bytes = path_bytes
                .checked_add(entry.path.len())
                .ok_or(Error::Limit)?;
            if path_bytes > MAX_TOPOLOGY_BYTES {
                return Err(Error::Limit);
            }
            if let TreeKind::File { size, .. } = entry.kind {
                bytes = bytes.checked_add(size).ok_or(Error::Limit)?;
                files += 1;
                if bytes > policy.max_source_bytes || files > policy.max_source_files {
                    return Err(Error::Limit);
                }
            }
            if table.insert(entry.path, entry.kind).is_some() {
                return Err(Error::Duplicate);
            }
        }
        for path in table.keys() {
            let parent = path.rsplit_once('/').map_or("", |(parent, _)| parent);
            if !parent.is_empty() && !matches!(table.get(parent), Some(TreeKind::Directory)) {
                return Err(Error::Topology);
            }
            children
                .entry(parent.into())
                .or_default()
                .push(path.clone());
        }
        // BTreeMap iteration sorts UTF-8 names in Unicode code-point order.
        let mut ordered = Vec::with_capacity(table.len());
        let mut pending = vec![String::new()];
        while let Some(parent) = pending.pop() {
            let mut directories = Vec::new();
            if let Some(paths) = children.get(&parent) {
                for path in paths {
                    let kind = table[path];
                    ordered.push(TreeEntry {
                        path: path.clone(),
                        kind,
                    });
                    if kind == TreeKind::Directory {
                        directories.push(path.clone());
                    }
                }
            }
            pending.extend(directories.into_iter().rev());
        }
        if ordered.len() != table.len() {
            return Err(Error::Topology);
        }
        Ok(Self {
            entries: ordered,
            bytes,
            files,
        })
    }
    pub fn entries(&self) -> &[TreeEntry] {
        &self.entries
    }
    pub fn total_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn file_count(&self) -> usize {
        self.files
    }
}
pub struct ChunkRequest<'a> {
    pub path: &'a str,
    pub offset: u64,
    pub len: usize,
}
/// Consuming state holds only bounded topology and a SHA256 state. Payload bytes
/// are hashed immediately and never copied or retained. Every file read must
/// fill the exact requested 1MiB frame or final remainder before `consume`.
pub struct TreeDigest {
    plan: TreePlan,
    index: usize,
    offset: u64,
    digest: Sha256,
}
fn field(digest: &mut Sha256, value: &[u8]) {
    digest.update((value.len() as u64).to_be_bytes());
    digest.update(value);
}

#[cfg(test)]
mod tests;

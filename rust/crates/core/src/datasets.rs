//! Immutable dataset identities and resumable gateway delivery. All filesystem,
//! network and clock observations are supplied by the effect shells.
use crate::{
    artifacts::FileReceipt,
    canonical, identity,
    multipart::{self, MAX_PARTS, PART_BYTES},
    slurm::helper::Target,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
pub const CONTRACT: &str = "native-dataset.v1";
pub mod import;
pub mod oss;

mod messages;
#[cfg(test)]
pub(crate) use messages::oversized_receipt;
pub use messages::{
    Command, Reply, Request, decode_reply, decode_request, document_mounts, encode_reply,
    encode_request, inputs, manifest_budget, merged_paths_json, mounts, normalize_shared_path,
    paths_json, select,
};
#[cfg(test)]
use messages::{decode, encode};

pub const MAX_METADATA: usize = 8 * 1024 * 1024;

/// Input deadline for a single immutable part on a slow gateway. A 16 MiB
/// part at 64 KiB/s needs 256 s. Bound even an untrusted declared size.
pub fn part_input_seconds(bytes: u64) -> u64 {
    90.max(30 + bytes.min(PART_BYTES).div_ceil(64 * 1024))
}
/// Allow SSH connection setup and the final durable acknowledgment.
pub fn part_gateway_seconds(bytes: u64) -> u64 {
    part_input_seconds(bytes) + 45
}
/// The API receives the body (90 s) before opening SSH. A lost part reply
/// permits a single 15 s read-back, then the result must reach the client.
pub fn part_request_seconds(bytes: u64) -> u64 {
    90 + part_gateway_seconds(bytes) + 15 + 30
}
/// Begin can deploy the current worker before the first metadata exchange.
/// Complete verifies the whole archive. Both run under the same API ceiling.
pub const TRANSFER_SECONDS: u64 = 1230;
pub const CONTROL_REQUEST_SECONDS: u64 = TRANSFER_SECONDS + 120;
/// Operator-registered read-only shared dataset pre-staged on an executor's
/// shared filesystem (e.g. CPFS or `/datapool`), advertised in `/api/executors`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedDataset {
    pub name: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid dataset identity, delivery state or input binding")]
pub struct Error;
pub type Result<T> = std::result::Result<T, Error>;
/// Payload-free discovery. Cache readiness and archive delivery stay distinct.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    pub asset_id: String,
    pub archive_bytes: u64,
    pub file_count: usize,
    pub part_count: u64,
    pub received_parts: u64,
    pub status: String,
}
impl Summary {
    pub fn from_state(state: &State, archive_verified: bool) -> Result<Self> {
        state.validate()?;
        let result = Self {
            asset_id: state.asset_id.clone(),
            archive_bytes: state.definition.archive_bytes,
            file_count: state.definition.files.len(),
            part_count: state.definition.part_count()?,
            received_parts: state.parts.len() as u64,
            status: if state.ready.is_some() {
                "READY"
            } else if archive_verified {
                "ARCHIVED"
            } else {
                "UPLOADING"
            }
            .into(),
        };
        result.validate()?;
        Ok(result)
    }
    pub fn validate(&self) -> Result<()> {
        if !asset_id(&self.asset_id)
            || self.file_count == 0
            || self.file_count > crate::artifacts::MAX_FILES
            || self.part_count != multipart::part_count(self.archive_bytes).map_err(|_| Error)?
            || self.received_parts > self.part_count
            || !matches!(self.status.as_str(), "READY" | "ARCHIVED" | "UPLOADING")
            || self.status != "UPLOADING" && self.received_parts != self.part_count
        {
            return Err(Error);
        }
        Ok(())
    }
}
fn digest(value: &impl Serialize) -> Result<String> {
    canonical::protocol_identity(&serde_json::to_value(value).map_err(|_| Error)?)
        .map_err(|_| Error)
}
pub fn asset_id(value: &str) -> bool {
    value
        .strip_prefix("asset.")
        .is_some_and(|s| crate::sources::validate_archive_digest(s).is_ok())
}
pub fn path(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= crate::sources::MAX_PATH_BYTES
        && !value.contains(['\\', '\0'])
        && value
            .split('/')
            .all(|p| !p.is_empty() && p != "." && p != "..")
        && value.split('/').count() <= 128
        && !value.chars().any(char::is_control)
}
pub fn root_path(value: &str) -> bool {
    crate::slurm::absolute_path(value)
        && value != "/"
        && !value.ends_with('/')
        && !value.contains([':', ','])
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub sha256: String,
    pub archive_bytes: u64,
    pub files: Vec<FileReceipt>,
}
impl Definition {
    pub fn validate(&self) -> Result<()> {
        crate::sources::validate_archive_digest(&self.sha256).map_err(|_| Error)?;
        multipart::part_count(self.archive_bytes).map_err(|_| Error)?;
        if self.files.is_empty() || self.files.len() > crate::artifacts::MAX_FILES {
            return Err(Error);
        }
        let mut names = BTreeSet::new();
        let mut previous = None;
        let mut total = 0u64;
        for file in &self.files {
            if !path(&file.path)
                || previous.is_some_and(|p: &str| p >= file.path.as_str())
                || !names.insert(file.path.as_str())
            {
                return Err(Error);
            }
            crate::sources::validate_archive_digest(&file.sha256).map_err(|_| Error)?;
            total = total.checked_add(file.bytes).ok_or(Error)?;
            previous = Some(file.path.as_str());
        }
        for file in &self.files {
            let mut parent = file.path.as_str();
            while let Some((next, _)) = parent.rsplit_once('/') {
                if names.contains(next) {
                    return Err(Error);
                }
                parent = next;
            }
        }
        if total > self.archive_bytes
            || serde_json::to_vec(self).map_err(|_| Error)?.len() > MAX_METADATA / 2
        {
            return Err(Error);
        }
        Ok(())
    }
    /// Upload refuses what no Run could mount, before anyone spends the upload. The
    /// client and the server's Begin both ask this. A definition that passes fits a
    /// Run alone under any input name, Project and storage root. Several together can
    /// still exceed the budget, so planning checks the actual mounts as well.
    pub fn manifest_budget(&self) -> std::result::Result<(), ManifestsTooLarge> {
        if serde_json::to_vec(self).is_ok_and(|bytes| bytes.len() <= MAX_DEFINITION_BYTES) {
            Ok(())
        } else {
            Err(ManifestsTooLarge)
        }
    }
    pub fn asset_id(&self) -> String {
        format!("asset.{}", self.sha256)
    }
    pub fn part_count(&self) -> Result<u64> {
        self.validate()?;
        multipart::part_count(self.archive_bytes).map_err(|_| Error)
    }
    pub fn part_size(&self, number: u64) -> Result<u64> {
        multipart::part_size(self.archive_bytes, number).map_err(|_| Error)
    }
    pub fn expanded_bytes(&self) -> Result<u64> {
        self.files
            .iter()
            .try_fold(0u64, |sum, f| sum.checked_add(f.bytes).ok_or(Error))
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub contract: String,
    pub project: String,
    pub target: Target,
    pub asset_id: String,
    pub definition: Definition,
    pub root: String,
}
impl Receipt {
    pub fn validate(&self) -> Result<()> {
        identity::validate_id(&self.project).map_err(|_| Error)?;
        self.target.validate().map_err(|_| Error)?;
        self.definition.validate()?;
        if self.contract != CONTRACT
            || self.asset_id != self.definition.asset_id()
            || !root_path(&self.root)
            || !self
                .root
                .ends_with(&format!("/{}/{}/tree", self.project, self.asset_id))
        {
            return Err(Error);
        }
        Ok(())
    }
    pub fn bind(&self, project: &str, target: &Target, data_root: &str) -> Result<()> {
        self.validate()?;
        if !root_path(data_root)
            || self.project != project
            || &self.target != target
            || self.root != format!("{data_root}/{project}/{}/tree", self.asset_id)
        {
            return Err(Error);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub contract: String,
    pub project: String,
    pub target: Target,
    pub asset_id: String,
    pub definition: Definition,
    pub parts: BTreeMap<u64, multipart::PartRecord>,
    pub ready: Option<Receipt>,
}
impl State {
    pub fn new(project: String, target: Target, definition: Definition) -> Result<Self> {
        let value = Self {
            contract: CONTRACT.into(),
            project,
            target,
            asset_id: definition.asset_id(),
            definition,
            parts: BTreeMap::new(),
            ready: None,
        };
        value.validate()?;
        Ok(value)
    }
    pub fn validate(&self) -> Result<()> {
        self.definition.validate()?;
        self.target.validate().map_err(|_| Error)?;
        identity::validate_id(&self.project).map_err(|_| Error)?;
        if self.contract != CONTRACT || self.asset_id != self.definition.asset_id() {
            return Err(Error);
        }
        for (number, part) in &self.parts {
            if self.definition.part_size(*number)? != part.bytes
                || crate::sources::validate_archive_digest(&part.sha256).is_err()
            {
                return Err(Error);
            }
        }
        if let Some(ready) = &self.ready {
            ready.validate()?;
            if ready.project != self.project
                || ready.target != self.target
                || ready.definition != self.definition
                || ready.asset_id != self.asset_id
                || self.parts.len() as u64 != self.definition.part_count()?
            {
                return Err(Error);
            }
        }
        if serde_json::to_vec(self).map_err(|_| Error)?.len() > MAX_METADATA - 4096 {
            return Err(Error);
        }
        Ok(())
    }
    pub fn record_part(&self, number: u64, part: multipart::PartRecord) -> Result<Self> {
        self.record_parts(BTreeMap::from([(number, part)]))
    }
    /// All of them or none. The state is copied and checked once, however many there are.
    pub fn record_parts(&self, parts: BTreeMap<u64, multipart::PartRecord>) -> Result<Self> {
        self.validate()?;
        let mut next = self.clone();
        for (number, part) in parts {
            if self.parts.get(&number).is_some_and(|old| *old != part)
                || self.ready.is_some() && !self.parts.contains_key(&number)
            {
                return Err(Error);
            }
            next.parts.insert(number, part);
        }
        // Checks each number, size and hash.
        next.validate()?;
        Ok(next)
    }
    pub fn publish(&self, receipt: Receipt) -> Result<Self> {
        self.validate()?;
        let mut next = self.clone();
        if self.ready.as_ref().is_some_and(|old| old != &receipt) {
            return Err(Error);
        }
        next.ready = Some(receipt);
        next.validate()?;
        Ok(next)
    }
    pub fn validate_successor(&self, next: &Self) -> Result<()> {
        self.validate()?;
        next.validate()?;
        if self.project != next.project
            || self.target != next.target
            || self.definition != next.definition
            || self.parts.iter().any(|(n, p)| next.parts.get(n) != Some(p))
            || self
                .ready
                .as_ref()
                .is_some_and(|r| next.ready.as_ref() != Some(r))
        {
            return Err(Error);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub name: String,
    pub asset_id: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mount {
    pub name: String,
    pub receipt: Receipt,
}
/// What the dataset mounts of one Run may serialize to, together. Each mount carries
/// its full file inventory, and both backends freeze these bytes in launch metadata.
pub const MAX_MANIFEST_BYTES: usize = 256 * 1024;
/// What a mount takes around its definition, at most: the input name, Project, target,
/// asset ID and a storage root of up to 4096 bytes.
const MOUNT_ENVELOPE_BYTES: usize = 8 * 1024;
/// About 2,000 files with 30-byte paths. Stored records can be larger, up to the
/// 20,000 files [`Definition::validate`] accepts, but no upload starts one.
pub const MAX_DEFINITION_BYTES: usize = MAX_MANIFEST_BYTES - MOUNT_ENVELOPE_BYTES;
/// A Run's dataset mounts do not fit [`MAX_MANIFEST_BYTES`]. The unit [`Error`] cannot
/// say so, and this refusal needs a code that tells the caller what to reduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManifestsTooLarge;
impl ManifestsTooLarge {
    /// The cause both planners report, so each service can recognise this refusal.
    pub const CAUSE: &'static str = "dataset manifests exceed their budget";
}

#[cfg(test)]
mod tests;

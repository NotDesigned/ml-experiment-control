//! Pure persistent-checkpoint manifests, identities and restore plans.
//!
//! Checkpoint bytes remain on backend storage. This module only validates the
//! worker's ready manifest, derives its immutable identity, binds it to the
//! exact Run/Attempt and returns a restore plan. Filesystem verification,
//! sealing and HTTP registration belong to an outer effect shell.
use crate::{canonical, identity, sources};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

pub mod archive;

mod documents;
pub use documents::{
    document, ensure_generation_compatible, is_companion, latest, order, purged, register,
    restore_plan, same_weights, validate_checkpoint_id, validate_document,
};

pub const MANIFEST_LIMIT: usize = 256 * 1024;
pub const MAX_FILES: usize = 20_000;
pub const MAX_PATH_BYTES: usize = 4096;
pub const MAX_GENERATION_BYTES: usize = 128;
pub const MAX_GLOB_BYTES: usize = 256;
pub const STAGING_DIRECTORY: &str = ".checkpoint-staging";
pub const REGISTER_QUEUE_DIRECTORY: &str = ".checkpoint-register-queue";

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid persistent checkpoint manifest")]
    Manifest,
    #[error("invalid checkpoint identity or provenance")]
    Identity,
    #[error("checkpoint generation is already bound to another manifest")]
    GenerationConflict,
    #[error("registered checkpoint identity differs")]
    Document,
    #[error("invalid checkpoint registration timestamp")]
    Timestamp,
    #[error("checkpoint storage scope differs")]
    StorageScope,
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRecord {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub step: u64,
    pub files: Vec<FileRecord>,
    pub generation: String,
}
impl Manifest {
    /// Whether this manifest uses the legacy `checkpoints/<generation>/...` directory layout.
    pub fn is_legacy(&self) -> bool {
        is_legacy_layout(&self.files)
    }
}

/// True when every file uses the legacy `checkpoints/<generation>/...` directory layout.
pub fn is_legacy_layout(files: &[FileRecord]) -> bool {
    files
        .iter()
        .all(|file| file.path.starts_with("checkpoints/"))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub project: String,
    pub run_id: String,
    pub attempt_id: String,
    pub source_id: String,
    pub image_id: String,
    pub storage_scope: String,
    pub state_root: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestorePlan {
    pub checkpoint_id: String,
    pub step: u64,
    pub generation: String,
    pub state_root: String,
    pub files: Vec<FileRecord>,
}
impl RestorePlan {
    pub fn is_legacy(&self) -> bool {
        is_legacy_layout(&self.files)
    }
    /// The `RESUME_DIR` exposed to training for this checkpoint under `state_root`.
    /// Legacy `checkpoints/<gen>/...` manifests point directly at `<state_root>/checkpoints/<gen>`;
    /// flexible `$STATE_DIR`-relative manifests point at `<state_root>` so relative paths match `$STATE_DIR`.
    pub fn resume_dir(&self, state_root: &str) -> String {
        if self.is_legacy() {
            format!("{state_root}/checkpoints/{}", self.generation)
        } else {
            state_root.to_owned()
        }
    }
}

/// An explicit choice in the same Project; neither "latest" nor a free path.
///
/// A request may leave `attempt_id` out: the checkpoint identity already names its
/// Attempt, so the server fills it from the registry before anything is frozen.
/// Every stored reference is resolved, so it serializes exactly as before.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub run_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attempt_id: String,
    pub checkpoint_id: String,
}
impl Reference {
    pub fn validate(&self) -> Result<()> {
        identity::validate_id(&self.run_id).map_err(|_| Error::Identity)?;
        identity::validate_attempt(&self.attempt_id).map_err(|_| Error::Identity)?;
        validate_checkpoint_id(&self.checkpoint_id)?;
        Ok(())
    }
    /// Whether the server still has to fill the Attempt from the registry.
    pub fn unresolved(&self) -> bool {
        self.attempt_id.is_empty()
    }
    /// Validate a reference as received, whose Attempt may be left to the server.
    /// Every use of a reference validates it again with [`Reference::validate`].
    pub fn validate_received(&self) -> Result<()> {
        if self.unresolved() {
            identity::validate_id(&self.run_id).map_err(|_| Error::Identity)?;
            validate_checkpoint_id(&self.checkpoint_id)?;
            return Ok(());
        }
        self.validate()
    }
}

/// Bind a registered choice to operator-approved shared storage, never a path
/// supplied by a client. Source/image provenance stays in the frozen document.
pub fn selected(
    reference: &Reference,
    value: &Value,
    project: &str,
    storage_scope: &str,
    runs_root: &str,
) -> Result<RestorePlan> {
    selected_at(
        reference,
        value,
        project,
        storage_scope,
        &format!(
            "{runs_root}/{project}/{}/attempts/{}/state",
            reference.run_id, reference.attempt_id
        ),
    )
}
/// Same immutable checks for a backend with a different approved directory
/// convention. `state_root` is constructed by the operator-side compiler.
pub fn selected_at(
    reference: &Reference,
    value: &Value,
    project: &str,
    storage_scope: &str,
    state_root: &str,
) -> Result<RestorePlan> {
    reference.validate()?;
    let (context, _) = validate_document(value, None, Some(&reference.checkpoint_id))?;
    if context.project != project
        || context.run_id != reference.run_id
        || context.attempt_id != reference.attempt_id
        || context.state_root != state_root
        || value["status"] != "REGISTERED"
        || value["verification"] != "worker-sha256"
        || value["registered_at"]
            .as_str()
            .is_none_or(|s| OffsetDateTime::parse(s, &Rfc3339).is_err())
    {
        return Err(Error::Identity);
    }
    restore_plan(value, Some(storage_scope))
}

fn object(value: &Value) -> Result<&Map<String, Value>> {
    value.as_object().ok_or(Error::Manifest)
}

fn exact_keys<'a>(value: &'a Value, keys: &[&str]) -> Result<&'a Map<String, Value>> {
    let fields = object(value)?;
    if fields.len() != keys.len() || keys.iter().any(|key| !fields.contains_key(*key)) {
        return Err(Error::Manifest);
    }
    Ok(fields)
}

fn string<'a>(fields: &'a Map<String, Value>, key: &str, maximum: usize) -> Result<&'a str> {
    let value = fields
        .get(key)
        .and_then(Value::as_str)
        .ok_or(Error::Manifest)?;
    if value.is_empty() || value.len() > maximum || value.contains(['\\', '\0']) {
        return Err(Error::Manifest);
    }
    Ok(value)
}

fn sha256(value: &str) -> bool {
    crate::canonical::valid_hex_sha256(value)
}

fn generation(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_GENERATION_BYTES
        && value.bytes().enumerate().all(|(index, byte)| {
            byte.is_ascii_alphanumeric() || (index > 0 && b"_.-".contains(&byte))
        })
}

/// Validate a `$STATE_DIR`-relative glob pattern for automatic checkpoint discovery.
pub fn validate_glob(pattern: &str) -> Result<()> {
    if pattern.is_empty()
        || pattern.len() > MAX_GLOB_BYTES
        || pattern.contains(['\\', '\0'])
        || pattern.bytes().any(|b| b.is_ascii_control())
        || pattern.starts_with('/')
        || pattern.ends_with('/')
        || pattern == "checkpoint.ready.json"
    {
        return Err(Error::Manifest);
    }
    for part in pattern.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.starts_with('.') {
            return Err(Error::Manifest);
        }
    }
    Ok(())
}

/// Whether a glob names files that lie directly in `checkpoints/`. Everything in there
/// belongs to one `checkpoints/GENERATION/`, so such a file is never registered.
pub fn glob_names_loose_files(pattern: &str) -> bool {
    let Some(name) = pattern.strip_prefix("checkpoints/") else {
        return false;
    };
    let extension = name.rsplit_once('.').map_or("", |(_, extension)| extension);
    extension.starts_with(|c: char| c.is_ascii_alphabetic())
        && extension.bytes().all(|b| b.is_ascii_alphanumeric())
        && !name.contains('/')
}

/// Validate a safe `$STATE_DIR`-relative file path. Returns `Some(generation)` if it is
/// under the legacy `checkpoints/<generation>/...` directory convention, or `None` for
/// arbitrary safe `$STATE_DIR`-relative paths (such as `work/train/checkpoints/step_1000.pt`).
pub fn safe_relative_path(value: &str) -> Result<Option<&str>> {
    if value.is_empty()
        || value.len() > MAX_PATH_BYTES
        || value.contains(['\\', '\0'])
        || value == "checkpoint.ready.json"
    {
        return Err(Error::Manifest);
    }
    let parts: Vec<_> = value.split('/').collect();
    if parts
        .iter()
        .any(|part| part.is_empty() || *part == "." || *part == ".." || part.starts_with('.'))
    {
        return Err(Error::Manifest);
    }
    if parts[0] == "checkpoints" {
        if parts.len() < 3 || !generation(parts[1]) {
            return Err(Error::Manifest);
        }
        Ok(Some(parts[1]))
    } else {
        Ok(None)
    }
}

fn bounded_manifest(value: &Value) -> Result<()> {
    let encoded = serde_json::to_vec(value).map_err(|_| Error::Manifest)?;
    if encoded.len() > MANIFEST_LIMIT {
        return Err(Error::Manifest);
    }
    Ok(())
}

/// Validate the worker's `{step, files}` ready marker and canonicalize file order.
pub fn manifest(value: &Value) -> Result<Manifest> {
    let fields = exact_keys(value, &["step", "files"])?;
    bounded_manifest(value)?;
    let step = fields
        .get("step")
        .and_then(Value::as_u64)
        .ok_or(Error::Manifest)?;
    let rows = fields
        .get("files")
        .and_then(Value::as_array)
        .ok_or(Error::Manifest)?;
    if rows.is_empty() || rows.len() > MAX_FILES {
        return Err(Error::Manifest);
    }
    let mut files = Vec::with_capacity(rows.len());
    let mut seen = BTreeSet::new();
    let mut legacy_generations = BTreeSet::new();
    let mut saw_legacy = false;
    let mut saw_flexible = false;
    for row in rows {
        let fields = exact_keys(row, &["path", "bytes", "sha256"])?;
        let path = string(fields, "path", MAX_PATH_BYTES)?;
        match safe_relative_path(path)? {
            Some(gen_name) => {
                saw_legacy = true;
                legacy_generations.insert(gen_name.to_owned());
            }
            None => {
                saw_flexible = true;
            }
        }
        let bytes = fields
            .get("bytes")
            .and_then(Value::as_u64)
            .filter(|value| *value < (1u64 << 63))
            .ok_or(Error::Manifest)?;
        let sha = string(fields, "sha256", 64)?;
        if !sha256(sha) || !seen.insert(path.to_owned()) {
            return Err(Error::Manifest);
        }
        files.push(FileRecord {
            path: path.to_owned(),
            bytes,
            sha256: sha.to_owned(),
        });
    }
    let generation = if saw_legacy && !saw_flexible {
        if legacy_generations.len() != 1 {
            return Err(Error::Manifest);
        }
        legacy_generations
            .into_iter()
            .next()
            .ok_or(Error::Manifest)?
    } else if saw_flexible && !saw_legacy {
        format!("step-{step}")
    } else {
        return Err(Error::Manifest);
    };
    files.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(Manifest {
        step,
        files,
        generation,
    })
}

fn context_string(value: &Value, key: &str, maximum: usize) -> Result<String> {
    let fields = object(value)?;
    Ok(string(fields, key, maximum)?.to_owned())
}

pub fn context(value: &Value) -> Result<Context> {
    let fields = object(value)?;
    if fields.len() != 7 {
        return Err(Error::Identity);
    }
    let project = context_string(value, "project", 128)?;
    let run_id = context_string(value, "run_id", 128)?;
    let attempt_id = context_string(value, "attempt_id", 128)?;
    identity::validate_id(&project).map_err(|_| Error::Identity)?;
    identity::validate_id(&run_id).map_err(|_| Error::Identity)?;
    identity::validate_attempt(&attempt_id).map_err(|_| Error::Identity)?;
    let source_id = context_string(value, "source_id", 128)?;
    sources::validate_source_id(&source_id).map_err(|_| Error::Identity)?;
    let image_id = context_string(value, "image_id", 512)?;
    let storage_scope = context_string(value, "storage_scope", 256)?;
    let state_root = context_string(value, "state_root", 4096)?;
    if !state_root.starts_with('/') || state_root.split('/').any(|part| part == "..") {
        return Err(Error::Identity);
    }
    Ok(Context {
        project,
        run_id,
        attempt_id,
        source_id,
        image_id,
        storage_scope,
        state_root,
    })
}

fn file_values(files: &[FileRecord]) -> Vec<Value> {
    files
        .iter()
        .map(|file| json!({"path":file.path,"bytes":file.bytes,"sha256":file.sha256}))
        .collect()
}

#[cfg(test)]
mod tests;

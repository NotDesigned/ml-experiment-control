//! Immutable source requests have fixed routes and explicit archive identities.
//! Repository files are never executed. Packing and upload are bounded I/O shells;
//! all path policy, request planning, and response binding remain pure.
use crate::{Client, Error, session};
use ml_exp_core::{identity, sources as source_contract};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

mod packing;
mod selection;
pub use packing::{pack_directory, pack_directory_with_excludes};
use selection::{
    BoundedWriter, ExcludeMatcher, ExcludeRule, Hashing, git_selection, glob_match_bytes, member,
    path_policy, refused,
};
pub use selection::{listing_fits, local_source_id, pack_subset};

fn policy() -> source_contract::Policy {
    source_contract::Policy::default()
}

/// An anonymous temporary archive, rewound to byte zero. It contains no token.
pub struct PreparedArchive {
    pub file: File,
    pub sha256: String,
    pub bytes: u64,
    /// The members when this side packed it; an archive read back does not list them.
    pub paths: Vec<String>,
    /// Paths, executable bits and contents, so it does not change with the compression.
    pub content_sha256: String,
    /// The sum of the file sizes when this side packed it.
    pub expanded_bytes: u64,
    /// Top directories by unpacked byte size `(dir_label, bytes)` for bundle size hints.
    pub top_dirs: Vec<(String, u64)>,
    /// Paths below the top level that a plain `--exclude` name also left out.
    pub nested_excludes: Vec<String>,
}
pub const LARGE_BUNDLE_WARN_BYTES: u64 = 5 * 1024 * 1024;
impl PreparedArchive {
    pub fn try_clone(&self) -> Result<Self, Error> {
        let mut file = self.file.try_clone().map_err(|_| packing())?;
        file.seek(SeekFrom::Start(0)).map_err(|_| packing())?;
        Ok(Self {
            file,
            sha256: self.sha256.clone(),
            bytes: self.bytes,
            paths: self.paths.clone(),
            content_sha256: self.content_sha256.clone(),
            expanded_bytes: self.expanded_bytes,
            top_dirs: self.top_dirs.clone(),
            nested_excludes: self.nested_excludes.clone(),
        })
    }

    /// A name such as `data` matches at every depth, which may take source code with it.
    pub fn nested_exclude_warning(&self) -> Option<String> {
        let first = self.nested_excludes.first()?;
        let name = first.rsplit('/').next().unwrap_or(first);
        Some(format!(
            "exclude `{name}` also left out {}; write `/{name}` to exclude only the top-level one",
            self.nested_excludes.join(", ")
        ))
    }

    /// Human warning when the unpacked source bundle exceeds `threshold_bytes` (e.g. 5 MiB),
    /// listing the top-3 largest directories so accidental `scratch/` / figure bloat is obvious.
    pub fn large_bundle_warning(&self, threshold_bytes: u64) -> Option<String> {
        if self.expanded_bytes <= threshold_bytes {
            return None;
        }
        let fmt_mib = |b: u64| format!("{:.2} MiB", b as f64 / (1024.0 * 1024.0));
        let top: Vec<String> = self
            .top_dirs
            .iter()
            .take(3)
            .map(|(dir, sz)| format!("{dir} ({})", fmt_mib(*sz)))
            .collect();
        let top_part = if top.is_empty() {
            String::new()
        } else {
            format!("; largest dirs: {}", top.join(", "))
        };
        Some(format!(
            "large code bundle ({} across {} files{top_part}) — tip: exclude non-code dirs in `.mlexpignore` or `exclude = [...]` in `ml-exp.toml`",
            fmt_mib(self.expanded_bytes),
            self.paths.len()
        ))
    }
}
/// Callers cannot replace the route, length, or archive identity after planning.
#[derive(Clone, Debug)]
pub struct ArchivePlan {
    path: String,
    project: String,
    sha256: String,
    bytes: u64,
}
impl ArchivePlan {
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn archive_sha256(&self) -> &str {
        &self.sha256
    }
}
fn invalid() -> Error {
    Error::Observation("invalid source identity or archive limit; no source request was sent")
}
fn packing() -> Error {
    Error::Observation(
        "cannot pack source: use a stable regular directory without symlinks, special files or credential-looking paths, within the source limits",
    )
}
fn sha256(value: &str) -> bool {
    source_contract::validate_archive_digest(value).is_ok()
}
fn source_digest(source_id: &str) -> Result<&str, Error> {
    source_contract::validate_source_id(source_id).map_err(|_| invalid())?;
    Ok(&source_id["source.".len()..])
}
pub fn plan_archive(project: &str, digest: &str, bytes: u64) -> Result<ArchivePlan, Error> {
    identity::validate_id(project).map_err(|_| invalid())?;
    if !sha256(digest) || bytes == 0 || bytes > policy().max_archive_bytes {
        return Err(invalid());
    }
    Ok(ArchivePlan {
        path: format!("/api/source-imports/archive?project={project}&sha256={digest}"),
        project: project.into(),
        sha256: digest.into(),
        bytes,
    })
}
fn enabled(health: &Value) -> Result<(), Error> {
    session::validate_health(health)?;
    if !health
        .get("capabilities")
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().any(|item| item == "source-archive.v1"))
    {
        return Err(Error::Observation(
            "daemon has not enabled source-archive.v1; no source request was sent",
        ));
    }
    Ok(())
}
fn bound<'a>(project: &str, value: &'a Value) -> Result<&'a str, Error> {
    let source_id = value
        .get("source_id")
        .and_then(Value::as_str)
        .ok_or(Error::Response)?;
    let digest = source_digest(source_id).map_err(|_| Error::Response)?;
    if value.get("project").and_then(Value::as_str) != Some(project)
        || value.get("tree_digest").and_then(Value::as_str)
            != Some(format!("sha256:{digest}").as_str())
    {
        return Err(Error::Response);
    }
    Ok(source_id)
}
fn archive_observation(value: &Value, expected: Option<&str>) -> Result<(), Error> {
    let observation = value.get("observation").ok_or(Error::Response)?;
    let digest = observation
        .get("sha256")
        .and_then(Value::as_str)
        .filter(|digest| sha256(digest))
        .ok_or(Error::Response)?;
    if observation.get("kind").and_then(Value::as_str) != Some("archive")
        || expected.is_some_and(|expected| expected != digest)
    {
        return Err(Error::Response);
    }
    Ok(())
}
/// The archive SHA identifies transport bytes. It is deliberately not compared
/// with the source tree digest, which also includes paths and executable bits.
pub fn validate_result(plan: &ArchivePlan, value: Value) -> Result<Value, Error> {
    validate_publication(&plan.project, &plan.sha256, value)
}
fn validate_publication(project: &str, digest: &str, value: Value) -> Result<Value, Error> {
    bound(project, &value)?;
    archive_observation(&value, Some(digest))?;
    if value.pointer("/registration/existing") != Some(&Value::Bool(true)) {
        return Err(Error::Response);
    }
    Ok(value)
}
pub fn validate_metadata(project: &str, source_id: &str, value: Value) -> Result<Value, Error> {
    identity::validate_id(project).map_err(|_| invalid())?;
    source_digest(source_id)?;
    source_contract::Metadata::from_value(
        &value,
        project,
        source_id,
        &source_contract::Policy::default(),
    )
    .map_err(|_| Error::Response)?;
    Ok(value)
}
/// A lost or malformed POST response is not proof of absence. No upload is
/// retried here; the caller must inspect a confirmed exact source identity.
pub fn upload(
    client: &Client,
    plan: &ArchivePlan,
    file: File,
    health: &Value,
) -> Result<Value, Error> {
    enabled(health)?;
    let prepared = inspect_archive(file)?;
    if prepared.bytes != plan.bytes || prepared.sha256 != plan.sha256 {
        return Err(Error::Observation(
            "source archive changed after planning; no source request was sent",
        ));
    }
    client
        .upload_source(plan, prepared.file)
        .and_then(|value| validate_result(plan, value))
        .map_err(|error| {
            if matches!(error, Error::Transport | Error::Response)
                || matches!(&error, Error::Http(value) if value.status >= 500 || value.status == 408)
            {
                Error::SourceOutcomeUnknown(Box::new(error))
            } else {
                error
            }
        })
}

/// One explicit client workflow: validate the daemon capability, create a
/// bounded archive, bind its transport hash, then send exactly one POST.
pub fn import_directory(
    client: &Client,
    project: &str,
    directory: &Path,
    health: &Value,
) -> Result<Value, Error> {
    identity::validate_id(project).map_err(|_| invalid())?;
    enabled(health)?;
    let prepared = pack_directory(directory)?;
    let plan = plan_archive(project, &prepared.sha256, prepared.bytes)?;
    upload(client, &plan, prepared.file, health)
}
/// Ensure a local source directory (respecting `.gitignore`, `.mlexpignore`, and `extra_excludes`)
/// is published under `project`, reusing an already-uploaded `source.<hash>` with `0 B` transfer
/// when unchanged. Returns `(source_id, reused_existing, prepared_archive)`.
pub fn ensure_published_directory(
    client: &Client,
    project: &str,
    directory: &Path,
    extra_excludes: &[String],
    health: &Value,
) -> Result<(String, bool, PreparedArchive), Error> {
    identity::validate_id(project).map_err(|_| invalid())?;
    enabled(health)?;
    let prepared = pack_directory_with_excludes(directory, extra_excludes)?;
    if let Ok(existing) = lookup_archive(client, project, &prepared.sha256, health) {
        if let Some(sid) = existing["source_id"]
            .as_str()
            .or_else(|| existing["source"]["source_id"].as_str())
        {
            return Ok((sid.to_owned(), true, prepared));
        }
    }
    let predicted_id = format!("source.{}", prepared.content_sha256);
    if read(client, project, &predicted_id, health).is_ok() {
        return Ok((predicted_id, true, prepared));
    }
    let clone = prepared.try_clone()?;
    let plan = plan_archive(project, &prepared.sha256, prepared.bytes)?;
    let uploaded = upload(client, &plan, clone.file, health)?;
    let sid = uploaded["source_id"]
        .as_str()
        .or_else(|| uploaded["source"]["source_id"].as_str())
        .ok_or(Error::Response)?
        .to_owned();
    Ok((sid, false, prepared))
}

pub fn read(
    client: &Client,
    project: &str,
    source_id: &str,
    health: &Value,
) -> Result<Value, Error> {
    identity::validate_id(project).map_err(|_| invalid())?;
    source_digest(source_id)?;
    enabled(health)?;
    let value = client.get(&format!("/api/projects/{project}/sources/{source_id}"))?;
    validate_metadata(project, source_id, value)
}
/// Recover a publication receipt by its original archive identity. A missing
/// receipt does not establish that the source was never published; this read
/// never triggers a new upload or repairs the server state.
pub fn lookup_archive(
    client: &Client,
    project: &str,
    digest: &str,
    health: &Value,
) -> Result<Value, Error> {
    identity::validate_id(project).map_err(|_| invalid())?;
    if !sha256(digest) {
        return Err(invalid());
    }
    enabled(health)?;
    let value = client.get(&format!("/api/projects/{project}/source-imports/{digest}"))?;
    validate_publication(project, digest, value)
}

/// Hash a fixed initial extent and rewind it for a finite streaming upload.
/// Anonymous prepared files have link count zero, so no pathname is consulted.
pub fn inspect_archive(mut file: File) -> Result<PreparedArchive, Error> {
    let before = file.metadata().map_err(|_| packing())?;
    if !before.is_file() || before.len() == 0 || before.len() > policy().max_archive_bytes {
        return Err(packing());
    }
    file.seek(SeekFrom::Start(0)).map_err(|_| packing())?;
    let mut digest = Sha256::new();
    let mut reader = (&mut file).take(before.len());
    let mut buffer = [0; 64 * 1024];
    let mut bytes = 0;
    loop {
        let count = reader.read(&mut buffer).map_err(|_| packing())?;
        if count == 0 {
            break;
        }
        bytes += count as u64;
        digest.update(&buffer[..count]);
    }
    let after = file.metadata().map_err(|_| packing())?;
    if bytes != before.len() || !same_metadata(&before, &after) {
        return Err(packing());
    }
    file.seek(SeekFrom::Start(0)).map_err(|_| packing())?;
    let sha256 = format!("{:x}", digest.finalize());
    Ok(PreparedArchive {
        file,
        content_sha256: sha256.clone(),
        sha256,
        bytes,
        paths: Vec::new(),
        expanded_bytes: 0,
        top_dirs: Vec::new(),
        nested_excludes: Vec::new(),
    })
}
fn same_metadata(before: &std::fs::Metadata, after: &std::fs::Metadata) -> bool {
    let base = before.len() == after.len()
        && before.modified().ok() == after.modified().ok()
        && before.is_file() == after.is_file();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        base && before.dev() == after.dev()
            && before.ino() == after.ino()
            && before.mode() == after.mode()
            && before.uid() == after.uid()
            && before.ctime() == after.ctime()
            && before.ctime_nsec() == after.ctime_nsec()
    }
    #[cfg(not(unix))]
    {
        base
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PathPolicy {
    Include,
    Skip,
    Reject,
}
/// `ml-exp results` names its downloads this way, so a download in the source directory
/// does not become part of the source and a different job.
pub const RESULTS_SUFFIX: &str = ".ml-exp-results.tar";

#[cfg(test)]
mod exclude_tests;

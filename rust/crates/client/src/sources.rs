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
        })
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
fn path_policy(path: &str) -> PathPolicy {
    if path.is_empty()
        || path.len() > 4096
        || path.starts_with('/')
        || path.contains(['\\', '\0'])
        || path.split('/').any(|p| matches!(p, "" | "." | ".."))
    {
        return PathPolicy::Reject;
    }
    for part in path.split('/') {
        if matches!(part, ".git" | ".venv" | "__pycache__") || part.ends_with(RESULTS_SUFFIX) {
            return PathPolicy::Skip;
        }
    }
    match source_contract::archive_path(
        path,
        source_contract::MemberKind::File,
        &source_contract::Policy::default(),
    ) {
        Ok(Some(normalized)) if normalized == path => PathPolicy::Include,
        _ => PathPolicy::Reject,
    }
}

/// Hashes exactly the bytes that go into the archive, without reading them twice.
struct Hashing<'a, R> {
    inner: R,
    digest: &'a mut Sha256,
}
impl<R: Read> Read for Hashing<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.inner.read(buffer)?;
        self.digest.update(&buffer[..count]);
        Ok(count)
    }
}
struct BoundedWriter {
    file: File,
    bytes: u64,
}
impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self
            .bytes
            .checked_add(bytes.len() as u64)
            .is_none_or(|length| length > policy().max_archive_bytes)
        {
            return Err(std::io::Error::other("source archive exceeds limit"));
        }
        let count = self.file.write(bytes)?;
        self.bytes += count as u64;
        Ok(count)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// What git would keep in this directory: tracked files, and untracked ones it does
/// not ignore, by each nested repository's own rules. A listed directory with no
/// repository of its own is an uninitialized submodule, and holds nothing.
struct Selection {
    files: std::collections::BTreeSet<String>,
    directories: std::collections::BTreeSet<String>,
}
impl Selection {
    fn new(paths: Vec<String>) -> Self {
        let mut directories = std::collections::BTreeSet::new();
        for path in &paths {
            let mut child = path.as_str();
            while let Some((parent, _)) = child.rsplit_once('/') {
                directories.insert(parent.to_owned());
                child = parent;
            }
        }
        Self {
            files: paths.into_iter().collect(),
            directories,
        }
    }
    fn includes(&self, path: &str) -> bool {
        if self.files.contains(path) || self.directories.contains(path) {
            return true;
        }
        let mut child = path;
        while let Some((parent, _)) = child.rsplit_once('/') {
            if self.files.contains(parent) {
                return true;
            }
            child = parent;
        }
        false
    }
}
/// None outside a git work tree. Inside one, git must answer: quietly uploading every
/// file instead would send what .gitignore keeps out, including secrets and data.
/// fsmonitor is the one setting that would make this listing run repository code.
fn git_selection(directory: &Path) -> Result<Option<Selection>, Error> {
    // A worktree or submodule has a `.git` file; a repository's directory has a HEAD. An
    // empty directory named `.git` is not a repository, so it does not count.
    let git = |parent: &Path| parent.join(".git/HEAD").exists() || parent.join(".git").is_file();
    if !directory.ancestors().any(git) {
        return Ok(None);
    }
    let unreadable = || {
        Error::Submit(format!(
            "{} is in a git repository, but git could not list its files, so nothing was \
             uploaded. Check that git is installed and that this directory is a safe.directory",
            directory.display()
        ))
    };
    let list = |root: &Path| -> Option<Vec<String>> {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(root)
            .args(["-c", "core.fsmonitor=false", "ls-files", "-z"])
            .args(["--cached", "--others", "--exclude-standard"])
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        output
            .stdout
            .split(|byte| *byte == 0)
            .filter(|path| !path.is_empty())
            .map(|path| std::str::from_utf8(path).ok().map(str::to_owned))
            .collect()
    };
    let mut files = Vec::new();
    let mut pending = vec![(directory.to_path_buf(), String::new())];
    while let Some((root, prefix)) = pending.pop() {
        for path in list(&root).ok_or_else(unreadable)? {
            // A nested repository is listed as `nested/` and a submodule as `nested`.
            let path = path.trim_end_matches('/');
            let full = member(&prefix, path);
            let inner = root.join(path);
            // lstat: a symlink back into the repository must not be walked as one.
            let directory = std::fs::symlink_metadata(&inner).is_ok_and(|meta| meta.is_dir());
            if directory && inner.join(".git").exists() {
                pending.push((inner, full));
            } else {
                files.push(full);
            }
        }
    }
    Ok(Some(Selection::new(files)))
}
fn member(relative: &str, name: &str) -> String {
    if relative.is_empty() {
        name.into()
    } else {
        format!("{relative}/{name}")
    }
}
/// Says which file stopped the upload and how to leave it out.
fn refused(path: &str, why: &str) -> Error {
    Error::Submit(format!(
        "cannot pack {path}: {why}. Remove it, or ignore it in .gitignore; \
         upload data separately with `ml-exp data upload`"
    ))
}

/// These members of an archive already packed, so what the image is built from is the
/// same snapshot as the code, whatever has happened to the directory since. The Dockerfile
/// is the text its instructions were read from, or the choice of files means nothing.
pub fn pack_subset(
    whole: &PreparedArchive,
    files: &[String],
    dockerfile: (&str, &str),
) -> Result<PreparedArchive, Error> {
    let chosen: std::collections::BTreeSet<&str> = files.iter().map(String::as_str).collect();
    let mut source = &whole.file;
    source.seek(SeekFrom::Start(0)).map_err(|_| packing())?;
    let writer = BoundedWriter {
        file: tempfile::tempfile().map_err(|_| packing())?,
        bytes: 0,
    };
    let compressed = flate2::GzBuilder::new()
        .mtime(0)
        .write(writer, flate2::Compression::default());
    let mut output = tar::Builder::new(compressed);
    let mut content = Sha256::new();
    let mut paths = Vec::new();
    let mut expanded = 0_u64;
    let mut input = tar::Archive::new(flate2::read::GzDecoder::new(source));
    for entry in input.entries().map_err(|_| packing())? {
        let mut entry = entry.map_err(|_| packing())?;
        let path = entry
            .path()
            .ok()
            .and_then(|path| path.to_str().map(str::to_owned))
            .ok_or_else(packing)?;
        if !chosen.contains(path.as_str()) {
            continue;
        }
        let size = entry.size();
        let executable = entry.header().mode().map_err(|_| packing())? & 0o111 != 0;
        let mut body = Vec::new();
        if path == dockerfile.0 {
            entry.read_to_end(&mut body).map_err(|_| packing())?;
            if body != dockerfile.1.as_bytes() {
                return Err(Error::Submit(
                    "the source changed while preparing, and nothing was sent. \
                     Run this command again"
                        .into(),
                ));
            }
        }
        let mut header = member_header(executable, size);
        content.update(path.as_bytes());
        content.update([0, u8::from(executable)]);
        content.update(size.to_le_bytes());
        let mut buffered = &body[..];
        let reader: &mut dyn Read = if path == dockerfile.0 {
            &mut buffered
        } else {
            &mut entry
        };
        let mut hashing = Hashing {
            inner: reader,
            digest: &mut content,
        };
        output
            .append_data(&mut header, &path, &mut hashing)
            .map_err(|_| packing())?;
        expanded += size;
        paths.push(path);
    }
    if paths.len() != chosen.len() {
        return Err(packing());
    }
    let writer = output
        .into_inner()
        .and_then(flate2::write::GzEncoder::finish)
        .map_err(|_| packing())?;
    writer.file.sync_all().map_err(|_| packing())?;
    source.seek(SeekFrom::Start(0)).map_err(|_| packing())?;
    let mut prepared = inspect_archive(writer.file)?;
    prepared.paths = paths;
    prepared.content_sha256 = format!("{:x}", content.finalize());
    prepared.expanded_bytes = expanded;
    Ok(prepared)
}
fn member_header(executable: bool, size: u64) -> tar::Header {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(0);
    header.set_mode(if executable { 0o500 } else { 0o400 });
    header.set_size(size);
    header.set_cksum();
    header
}
/// Whether a listing of these files fits what a job can read, as a safe overestimate:
/// a file's fields and its escaped path, or the server would refuse it after the upload.
pub fn listing_fits(paths: &[String]) -> bool {
    let bytes: usize = paths
        .iter()
        .map(|path| 2 * path.len() + 256)
        .fold(0, usize::saturating_add);
    bytes <= source_contract::MAX_CODE_LISTING_BYTES
}
/// The source ID the server will compute for these files, without sending anything.
pub fn local_source_id(directory: &Path, files: &[String]) -> std::io::Result<String> {
    use source_contract::{TreeEntry, TreeKind, TreePlan};
    let mut parents = std::collections::BTreeSet::new();
    let mut entries = Vec::new();
    for path in files {
        let mut child = path.as_str();
        while let Some((parent, _)) = child.rsplit_once('/') {
            parents.insert(parent.to_owned());
            child = parent;
        }
        let metadata = std::fs::symlink_metadata(directory.join(path))?;
        #[cfg(unix)]
        let executable = {
            use std::os::unix::fs::MetadataExt;
            metadata.mode() & 0o111 != 0
        };
        #[cfg(not(unix))]
        let executable = false;
        entries.push(TreeEntry {
            path: path.clone(),
            kind: TreeKind::File {
                size: metadata.len(),
                executable,
            },
        });
    }
    entries.extend(parents.into_iter().map(|path| TreeEntry {
        path,
        kind: TreeKind::Directory,
    }));
    let plan = TreePlan::new(entries, &policy()).map_err(std::io::Error::other)?;
    source_contract::tree_source_id(plan, |path, offset, len| {
        let mut file = File::open(directory.join(path))?;
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; len];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    })
}
struct ExcludeRule {
    negated: bool,
    dir_only: bool,
    anchored: bool,
    pattern: String,
}

struct ExcludeMatcher {
    rules: Vec<ExcludeRule>,
}

fn glob_match_bytes(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None::<usize>, 0usize);
    let (mut dstar_pi, mut dstar_ti) = (None::<usize>, 0usize);
    while ti < text.len() {
        if pi + 1 < pat.len() && pat[pi] == b'*' && pat[pi + 1] == b'*' {
            while pi < pat.len() && pat[pi] == b'*' {
                pi += 1;
            }
            if pi < pat.len() && pat[pi] == b'/' {
                pi += 1;
            }
            dstar_pi = Some(pi);
            dstar_ti = ti;
            star_pi = None;
        } else if pi < pat.len() && (pat[pi] == b'?' && text[ti] != b'/' || pat[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi + 1);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            if text[star_ti] != b'/' {
                star_ti += 1;
                ti = star_ti;
                pi = sp;
            } else if let Some(dp) = dstar_pi {
                star_pi = None;
                dstar_ti += 1;
                ti = dstar_ti;
                pi = dp;
            } else {
                return false;
            }
        } else if let Some(dp) = dstar_pi {
            dstar_ti += 1;
            ti = dstar_ti;
            pi = dp;
        } else {
            return false;
        }
    }
    while pi < pat.len() {
        if pat[pi] == b'*' || (pi + 1 == pat.len() && pat[pi] == b'/') {
            pi += 1;
        } else {
            break;
        }
    }
    pi == pat.len()
}

impl ExcludeMatcher {
    fn from_root_and_extra(root_dir: &Path, extra: &[String]) -> Self {
        let mut lines: Vec<String> = [
            "metrics.jsonl",
            "train_metrics.jsonl",
            "stdout.log",
            "stderr.log",
            "wandb/",
            "mlruns/",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let ignore_path = root_dir.join(".mlexpignore");
        if let Ok(meta) = std::fs::symlink_metadata(&ignore_path) {
            if meta.is_file() && meta.len() <= 256 * 1024 {
                if let Ok(content) = std::fs::read_to_string(&ignore_path) {
                    for line in content.lines() {
                        lines.push(line.to_owned());
                    }
                }
            }
        }
        for pat in extra {
            lines.push(pat.clone());
        }
        Self::from_lines(&lines)
    }

    fn from_lines(lines: &[String]) -> Self {
        let mut rules = Vec::new();
        for raw in lines {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (negated, rest) = match trimmed.strip_prefix('!') {
                Some(r) => (true, r.trim()),
                None => (false, trimmed),
            };
            if rest.is_empty() {
                continue;
            }
            let dir_only = rest.ends_with('/');
            let stripped_end = rest.trim_end_matches('/');
            let (anchored, clean) = match stripped_end.strip_prefix('/') {
                Some(c) => (true, c),
                None => {
                    let clean = stripped_end.strip_prefix("./").unwrap_or(stripped_end);
                    (clean.contains('/'), clean)
                }
            };
            if clean.is_empty() {
                continue;
            }
            rules.push(ExcludeRule {
                negated,
                dir_only,
                anchored,
                pattern: clean.to_owned(),
            });
        }
        Self { rules }
    }

    fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    fn is_excluded(&self, rel_path: &str, is_dir: bool) -> bool {
        if self.rules.is_empty() {
            return false;
        }
        let mut excluded = false;
        let basename = rel_path.rsplit_once('/').map_or(rel_path, |(_, b)| b);
        for rule in &self.rules {
            let matched = if rule.dir_only && !is_dir {
                // Also match files inside an excluded directory prefix if tested directly.
                rel_path
                    .strip_prefix(&rule.pattern)
                    .is_some_and(|rest| rest.starts_with('/'))
            } else if rule.anchored {
                glob_match_bytes(rule.pattern.as_bytes(), rel_path.as_bytes())
                    || rel_path
                        .strip_prefix(&rule.pattern)
                        .is_some_and(|rest| rest.starts_with('/'))
            } else {
                glob_match_bytes(rule.pattern.as_bytes(), basename.as_bytes())
                    || glob_match_bytes(rule.pattern.as_bytes(), rel_path.as_bytes())
            };
            if matched {
                excluded = !rule.negated;
            }
        }
        excluded
    }
}

/// Pack regular files only, with stable order, gzip mtime zero and normalized
/// tar ownership/timestamps. Executable intent is retained; repository code is
/// never run. The initial names and file metadata are rechecked before success,
/// so an edit during packing fails rather than producing a torn archive.
pub fn pack_directory(path: &Path) -> Result<PreparedArchive, Error> {
    pack_directory_with_excludes(path, &[])
}

pub fn pack_directory_with_excludes(
    path: &Path,
    extra_excludes: &[String],
) -> Result<PreparedArchive, Error> {
    use ml_exp_io::directory::Directory;
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    use std::{ffi::OsString, path::Component};
    struct Entry {
        parent: Directory,
        name: OsString,
        path: String,
        metadata: std::fs::Metadata,
    }
    struct Names {
        parent: Directory,
        relative: String,
        names: Vec<OsString>,
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_err(|_| packing())?.join(path)
    };
    let mut normalized = std::path::PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::RootDir | Component::Normal(_) => normalized.push(component.as_os_str()),
            #[cfg(windows)]
            Component::Prefix(_) => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            _ => return Err(packing()),
        }
    }
    let root = Directory::open(&normalized, false).map_err(|_| packing())?;
    let limits = policy();
    let exclude_matcher = ExcludeMatcher::from_root_and_extra(&normalized, extra_excludes);
    let selection = git_selection(&normalized)?;
    if selection.as_ref().is_some_and(|s| s.files.is_empty()) {
        return Err(Error::Submit(format!(
            "git lists no files in {}: it is empty or .gitignore covers all of it. Stop \
             ignoring it, or move it outside the repository",
            normalized.display()
        )));
    }
    // Ignored names are not part of the source, so they neither count nor must stay still.
    let visible = |dir: &Directory, relative: &str, names: Vec<OsString>| -> Vec<OsString> {
        // A complete result bundle also contains generated JSON, images and
        // nested work/training trees. Prune it before hashing or walking children.
        if source_contract::result_directory(relative)
            && ["metrics.jsonl", "stdout.log", "stderr.log"]
                .iter()
                .all(|marker| names.iter().any(|n| n == *marker))
        {
            return Vec::new();
        }
        let git_filtered: Vec<OsString> = match &selection {
            None => names,
            Some(selection) => names
                .into_iter()
                .filter(|name| {
                    name.to_str()
                        .is_some_and(|name| selection.includes(&member(relative, name)))
                })
                .collect(),
        };
        if exclude_matcher.is_empty() {
            return git_filtered;
        }
        git_filtered
            .into_iter()
            .filter(|name| {
                let Some(name_str) = name.to_str() else {
                    return true;
                };
                let rel = member(relative, name_str);
                let is_dir = dir.child(name, false).is_ok();
                !exclude_matcher.is_excluded(&rel, is_dir)
            })
            .collect()
    };
    let read_limit = |remaining: usize| {
        if selection.is_some() || !exclude_matcher.is_empty() {
            usize::MAX
        } else {
            remaining
        }
    };
    let too_many = || {
        Error::Submit(format!(
            "cannot pack the source: it holds more than {} files. Ignore data and outputs in \
             .gitignore, and upload data separately with `ml-exp data upload`",
            limits.max_source_files
        ))
    };
    let mut stack = vec![(root, String::new())];
    let mut entries = Vec::new();
    let mut observed = Vec::new();
    let mut expanded = 0_u64;
    let mut nodes = 0_usize;
    let mut path_bytes = 0_usize;
    while let Some((directory, relative)) = stack.pop() {
        let names = directory
            .entry_names_limited(read_limit(limits.max_source_files.saturating_sub(nodes)))
            .map_err(|_| too_many())?;
        let names = visible(&directory, &relative, names);
        nodes += names.len();
        if nodes > limits.max_source_files {
            return Err(too_many());
        }
        for name in &names {
            let name_str = name.to_str().ok_or_else(packing)?;
            let path = member(&relative, name_str);
            match path_policy(&path) {
                PathPolicy::Skip => continue,
                PathPolicy::Reject => {
                    return Err(refused(&path, "its name is not allowed in an upload"));
                }
                PathPolicy::Include => {}
            }
            path_bytes = path_bytes.checked_add(path.len()).ok_or_else(packing)?;
            if path_bytes > source_contract::MAX_TOPOLOGY_BYTES {
                return Err(packing());
            }
            if let Ok(child) = directory.child(name, false) {
                stack.push((child, path));
            } else {
                let file = directory.open_regular_read(name).map_err(|_| {
                    refused(
                        &path,
                        "only regular files upload, and this is a symlink or special file",
                    )
                })?;
                let metadata = file.metadata().map_err(|_| packing())?;
                expanded = expanded.checked_add(metadata.len()).ok_or_else(packing)?;
                if expanded > limits.max_source_bytes {
                    return Err(refused(
                        &path,
                        &format!(
                            "with it the source exceeds {} MiB",
                            limits.max_source_bytes / (1024 * 1024)
                        ),
                    ));
                }
                entries.push(Entry {
                    parent: directory.clone(),
                    name: name.clone(),
                    path,
                    metadata,
                });
            }
        }
        observed.push(Names {
            parent: directory,
            relative,
            names,
        });
    }
    if entries.is_empty() {
        return Err(packing());
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let writer = BoundedWriter {
        file: tempfile::tempfile().map_err(|_| packing())?,
        bytes: 0,
    };
    let compressed = flate2::GzBuilder::new()
        .mtime(0)
        .write(writer, flate2::Compression::default());
    let mut archive = tar::Builder::new(compressed);
    let mut content = Sha256::new();
    for entry in &entries {
        let mut file = entry
            .parent
            .open_regular_read(&entry.name)
            .map_err(|_| packing())?;
        if !same_metadata(&entry.metadata, &file.metadata().map_err(|_| packing())?) {
            return Err(packing());
        }
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Regular);
        header.set_uid(0);
        header.set_gid(0);
        header.set_mtime(0);
        #[cfg(unix)]
        let executable = entry.metadata.mode() & 0o111 != 0;
        #[cfg(not(unix))]
        let executable = false;
        header.set_mode(if executable { 0o500 } else { 0o400 });
        header.set_size(entry.metadata.len());
        header.set_cksum();
        content.update(entry.path.as_bytes());
        content.update([0, u8::from(executable)]);
        content.update(entry.metadata.len().to_le_bytes());
        let mut body = Hashing {
            inner: (&mut file).take(entry.metadata.len()),
            digest: &mut content,
        };
        archive
            .append_data(&mut header, &entry.path, &mut body)
            .map_err(|_| {
                refused(
                    &entry.path,
                    &format!(
                        "with it the compressed source exceeds {} MiB, or it changed while packing",
                        limits.max_archive_bytes / (1024 * 1024)
                    ),
                )
            })?;
        if body.inner.limit() != 0
            || !same_metadata(&entry.metadata, &file.metadata().map_err(|_| packing())?)
        {
            return Err(packing());
        }
    }
    let writer = archive
        .into_inner()
        .and_then(flate2::write::GzEncoder::finish)
        .map_err(|_| packing())?;
    writer.file.sync_all().map_err(|_| packing())?;
    for entry in &entries {
        let file = entry
            .parent
            .open_regular_read(&entry.name)
            .map_err(|_| packing())?;
        if !same_metadata(&entry.metadata, &file.metadata().map_err(|_| packing())?) {
            return Err(packing());
        }
    }
    for proof in observed {
        let names = proof
            .parent
            .entry_names_limited(read_limit(limits.max_source_files))
            .map_err(|_| packing())?;
        if visible(&proof.parent, &proof.relative, names) != proof.names {
            return Err(packing());
        }
    }
    let mut dir_totals: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for entry in &entries {
        let key = match entry.path.split_once('/') {
            Some((top, _)) => format!("{top}/"),
            None => "(root)".to_owned(),
        };
        *dir_totals.entry(key).or_insert(0) += entry.metadata.len();
    }
    let mut top_dirs: Vec<(String, u64)> = dir_totals.into_iter().collect();
    top_dirs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_dirs.truncate(5);
    let mut prepared = inspect_archive(writer.file)?;
    prepared.paths = entries.into_iter().map(|entry| entry.path).collect();
    prepared.content_sha256 = format!("{:x}", content.finalize());
    prepared.expanded_bytes = expanded;
    prepared.top_dirs = top_dirs;
    Ok(prepared)
}

#[cfg(test)]
mod exclude_tests {
    use super::*;

    #[test]
    fn mlexpignore_and_extra_excludes_filter_dirs_globs_and_report_top_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("scratch/big")).unwrap();
        std::fs::create_dir_all(root.join("paper/figs")).unwrap();
        std::fs::write(root.join("src/train.py"), vec![b'a'; 2048]).unwrap();
        std::fs::write(root.join("scratch/big/dump.bin"), vec![b'x'; 8192]).unwrap();
        std::fs::write(root.join("paper/figs/plot.png"), vec![b'p'; 4096]).unwrap();
        std::fs::write(root.join("paper/keep.png"), vec![b'k'; 512]).unwrap();
        std::fs::write(root.join("paper/notes.md"), b"# notes\n").unwrap();
        std::fs::write(
            root.join(".mlexpignore"),
            "# comment\nscratch/\n*.png\n!paper/keep.png\n",
        )
        .unwrap();

        let packed = pack_directory(root).unwrap();
        assert!(packed.paths.contains(&"src/train.py".to_owned()));
        assert!(packed.paths.contains(&"paper/keep.png".to_owned()));
        assert!(packed.paths.contains(&"paper/notes.md".to_owned()));
        assert!(!packed.paths.iter().any(|p| p.starts_with("scratch/")));
        assert!(!packed.paths.contains(&"paper/figs/plot.png".to_owned()));
        assert_eq!(packed.top_dirs[0].0, "src/");

        let warn = packed.large_bundle_warning(1024).unwrap();
        assert!(warn.contains("src/"));
        assert!(warn.contains(".mlexpignore"));

        let packed2 = pack_directory_with_excludes(root, &["paper/".to_owned()]).unwrap();
        assert!(!packed2.paths.iter().any(|p| p.starts_with("paper/")));
    }

    #[test]
    fn ensure_published_directory_parses_top_level_source_id_on_upload_and_reuse() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("train.py"), b"print('v2')\n").unwrap();
        let expected_archive = pack_directory_with_excludes(tmp.path(), &[]).unwrap();
        let archive_sha = expected_archive.sha256.clone();
        let tree_hex = "a".repeat(64);
        let expected_sid = format!("source.{tree_hex}");
        let receipt_body = serde_json::json!({
            "project": "demo",
            "source_id": expected_sid,
            "tree_digest": format!("sha256:{tree_hex}"),
            "observation": {
                "kind": "archive",
                "sha256": archive_sha,
            },
            "registration": {
                "existing": true,
            }
        })
        .to_string();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let receipt_clone = receipt_body.clone();
        let server = std::thread::spawn(move || {
            let drain_req = |sock: &mut std::net::TcpStream| -> String {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = sock.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) =
                                    line.to_ascii_lowercase().strip_prefix("content-length:")
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(hend) = header_end {
                        if buf.len() >= hend + content_len {
                            break;
                        }
                    }
                }
                String::from_utf8_lossy(&buf[..header_end.unwrap_or(buf.len())]).into_owned()
            };
            let reply = |sock: &mut std::net::TcpStream, status: &str, body: &str| {
                write!(
                    sock,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                let _ = sock.flush();
            };

            // 1. Fresh upload path: lookup_archive -> 404, read(predicted) -> 404, upload -> 200
            let (mut s1, _) = listener.accept().unwrap();
            let h1 = drain_req(&mut s1);
            assert!(
                h1.starts_with("GET /api/projects/demo/source-imports/"),
                "{h1}"
            );
            reply(&mut s1, "404 Not Found", r#"{"error_code":"NOT_FOUND"}"#);

            let (mut s2, _) = listener.accept().unwrap();
            let h2 = drain_req(&mut s2);
            assert!(
                h2.starts_with("GET /api/projects/demo/sources/source."),
                "{h2}"
            );
            reply(&mut s2, "404 Not Found", r#"{"error_code":"NOT_FOUND"}"#);

            let (mut s3, _) = listener.accept().unwrap();
            let h3 = drain_req(&mut s3);
            assert!(
                h3.starts_with("POST /api/source-imports/archive?project=demo&sha256="),
                "{h3}"
            );
            reply(&mut s3, "200 OK", &receipt_clone);

            // 2. Reused path: lookup_archive -> 200 immediately (zero upload!)
            let (mut s4, _) = listener.accept().unwrap();
            let h4 = drain_req(&mut s4);
            assert!(
                h4.starts_with("GET /api/projects/demo/source-imports/"),
                "{h4}"
            );
            reply(&mut s4, "200 OK", &receipt_clone);
        });

        let client = Client::new(&base, "test-token".into()).unwrap();
        let health = serde_json::json!({
            "status": "ok",
            "capabilities": ["bearer-auth.v1", "source-archive.v1"],
        });

        let (sid1, reused1, _) =
            ensure_published_directory(&client, "demo", tmp.path(), &[], &health).unwrap();
        assert_eq!(sid1, expected_sid);
        assert!(!reused1);

        let (sid2, reused2, _) =
            ensure_published_directory(&client, "demo", tmp.path(), &[], &health).unwrap();
        assert_eq!(sid2, expected_sid);
        assert!(reused2);

        server.join().unwrap();
    }
}

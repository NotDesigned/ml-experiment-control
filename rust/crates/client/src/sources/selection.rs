//! Choose, order and hash the files of a source archive.
use super::*;

pub(super) fn path_policy(path: &str) -> PathPolicy {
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
pub(super) struct Hashing<'a, R> {
    pub(super) inner: R,
    pub(super) digest: &'a mut Sha256,
}

impl<R: Read> Read for Hashing<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.inner.read(buffer)?;
        self.digest.update(&buffer[..count]);
        Ok(count)
    }
}

pub(super) struct BoundedWriter {
    pub(super) file: File,
    pub(super) bytes: u64,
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
pub(super) struct Selection {
    pub(super) files: std::collections::BTreeSet<String>,
    pub(super) directories: std::collections::BTreeSet<String>,
}

impl Selection {
    pub(super) fn new(paths: Vec<String>) -> Self {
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
    pub(super) fn includes(&self, path: &str) -> bool {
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
pub(super) fn git_selection(directory: &Path) -> Result<Option<Selection>, Error> {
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

pub(super) fn member(relative: &str, name: &str) -> String {
    if relative.is_empty() {
        name.into()
    } else {
        format!("{relative}/{name}")
    }
}

/// Says which file stopped the upload and how to leave it out.
pub(super) fn refused(path: &str, why: &str) -> Error {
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

pub(super) fn member_header(executable: bool, size: u64) -> tar::Header {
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

pub(super) struct ExcludeRule {
    pub(super) negated: bool,
    pub(super) dir_only: bool,
    pub(super) anchored: bool,
    pub(super) pattern: String,
}

pub(super) struct ExcludeMatcher {
    pub(super) rules: Vec<ExcludeRule>,
}

pub(super) fn glob_match_bytes(pat: &[u8], text: &[u8]) -> bool {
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

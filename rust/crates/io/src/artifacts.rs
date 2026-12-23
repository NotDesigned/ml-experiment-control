//! Result archive effects on backend storage. Constant-size payload buffers;
//! everything in OUTPUT_DIR is a result. What cannot be archived is recorded and
//! skipped, so one odd path cannot strand the rest. A failed read or a file that
//! changes while being packed still fails the archive.
use crate::directory::{Directory, EntryType};
use ml_exp_core::artifacts::{
    self, FileReceipt,
    publication::{Policy, SkipReason, Skipped, export_path},
};
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::{
    collections::BTreeSet,
    ffi::OsStr,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
};

mod verify;
pub use verify::{
    copy_result_file, estimate, inspect_data_stream, verified_logs, verify, verify_data_stream,
    verify_stream,
};

const MAX_DEPTH: usize = 128;
fn invalid() -> io::Error {
    io::Error::other("result archive files are invalid or changed")
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Results,
    Data,
}
fn allowed(kind: Kind, path: &str) -> bool {
    match kind {
        Kind::Results => export_path(path),
        Kind::Data => ml_exp_core::datasets::path(path),
    }
}
/// One pass over a result tree. Nothing it meets can fail the walk except an I/O error.
struct ResultWalk<'a> {
    policy: &'a Policy,
    found: BTreeSet<String>,
    skipped: Skipped,
    entries: usize,
    limit: usize,
    listed: usize,
}
impl ResultWalk<'_> {
    fn visit(&mut self, directory: &Directory, prefix: &str, depth: usize) -> io::Result<()> {
        let (names, more) = directory.first_entry_names(artifacts::MAX_FILES)?;
        if more > 0 {
            let shown = if prefix.is_empty() { "." } else { prefix };
            self.skipped.add(shown, SkipReason::FileLimit);
            self.skipped.unlisted = self.skipped.unlisted.saturating_add(more);
        }
        for name in names {
            let shown = name.to_string_lossy();
            let path = if prefix.is_empty() {
                shown.into_owned()
            } else {
                format!("{prefix}/{shown}")
            };
            let required = self.policy.required_files.contains(&path);
            let cost = artifacts::listed_cost(&path);
            self.entries += 1;
            if self.entries > self.limit || self.listed + cost > artifacts::MAX_LISTED_BYTES {
                // A required file has its room reserved and is added after the walk.
                if !required {
                    self.skipped.add(&path, SkipReason::FileLimit);
                }
                continue;
            }
            if name.to_str().is_none() || !export_path(&path) {
                self.skipped.add(&path, SkipReason::UnsupportedPath);
                continue;
            }
            match directory.entry_type(&name)?.ok_or_else(invalid)? {
                EntryType::SymbolicLink => self.skipped.add(&path, SkipReason::SymbolicLink),
                EntryType::Special => self.skipped.add(&path, SkipReason::SpecialFile),
                EntryType::Directory if depth >= MAX_DEPTH => {
                    self.skipped.add(&path, SkipReason::UnsupportedPath);
                }
                EntryType::Directory => {
                    self.visit(&directory.child(&name, false)?, &path, depth + 1)?;
                }
                EntryType::Regular => {
                    if !required {
                        self.listed += cost;
                    }
                    self.found.insert(path);
                }
            }
        }
        Ok(())
    }
}
fn selected_results(root: &Directory, policy: &Policy) -> io::Result<(Vec<String>, Skipped)> {
    let required = &policy.required_files;
    let mut walk = ResultWalk {
        policy,
        found: BTreeSet::new(),
        skipped: Skipped::default(),
        entries: 0,
        limit: artifacts::MAX_FILES.saturating_sub(required.len()),
        listed: required.iter().map(|p| artifacts::listed_cost(p)).sum(),
    };
    walk.visit(root, "", 0)?;
    // A required file past the limit still leaves. One that cannot be opened stays
    // absent here, and `Policy::check` then fails the archive.
    for path in required {
        if !walk.found.contains(path) && open(root, path, Kind::Results).is_ok() {
            walk.found.insert(path.clone());
        }
    }
    Ok((walk.found.into_iter().collect(), walk.skipped))
}
fn selected_paths(
    root: &Directory,
    kind: Kind,
    policy: &Policy,
) -> io::Result<(Vec<String>, Skipped)> {
    if kind == Kind::Results {
        return selected_results(root, policy);
    }
    let mut paths = Vec::new();
    walk(root, "", &mut paths, &mut 0)?;
    if paths.is_empty() {
        return Err(invalid());
    }
    paths.sort();
    Ok((paths, Skipped::default()))
}
/// A dataset tree is all or nothing: its identity is every file it holds.
pub(crate) fn walk(
    directory: &Directory,
    prefix: &str,
    found: &mut Vec<String>,
    budget: &mut usize,
) -> io::Result<()> {
    if prefix.len() > artifacts::MAX_PATH || prefix.split('/').count() > MAX_DEPTH {
        return Err(invalid());
    }
    let mut names = directory.entry_names_limited(artifacts::MAX_FILES)?;
    names.sort();
    for name in names {
        *budget += 1;
        if *budget > artifacts::MAX_FILES {
            return Err(invalid());
        }
        let name = name.to_str().ok_or_else(invalid)?;
        let path = if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}/{name}")
        };
        if !allowed(Kind::Data, &path) {
            return Err(invalid());
        }
        if let Ok(child) = directory.child(OsStr::new(name), false) {
            walk(&child, &path, found, budget)?;
        } else {
            directory.open_regular_read(OsStr::new(name))?;
            found.push(path);
        }
    }
    Ok(())
}
pub(crate) fn open(root: &Directory, path: &str, kind: Kind) -> io::Result<File> {
    if !allowed(kind, path) {
        return Err(invalid());
    }
    let mut names = path.split('/').collect::<Vec<_>>();
    let name = names.pop().ok_or_else(invalid)?;
    let mut parent = root.clone();
    for n in names {
        parent = parent.child(OsStr::new(n), false)?;
    }
    parent.open_regular_read(OsStr::new(name))
}
struct HashWriter<W> {
    inner: W,
    hash: Sha256,
    bytes: u64,
}
impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(b)?;
        self.hash.update(&b[..n]);
        self.bytes = self.bytes.checked_add(n as u64).ok_or_else(invalid)?;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
struct HashReader<R> {
    inner: R,
    hash: Sha256,
    bytes: u64,
}
impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(b)?;
        self.hash.update(&b[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
}
/// Stream a deterministic regular-file tar. The caller owns an unpublished
/// destination and removes it on failure; no API-host archive is necessary. Only a
/// missing required file refuses the selection. The returned skip list says what the
/// archive leaves out, and may leave it with no members at all.
pub fn pack(
    root: &Directory,
    output: &mut File,
    policy: &Policy,
) -> io::Result<(String, u64, Vec<FileReceipt>, Skipped)> {
    pack_kind(root, output, policy, Kind::Results)
}
pub fn pack_data(
    root: &Directory,
    output: &mut File,
) -> io::Result<(String, u64, Vec<FileReceipt>)> {
    let (sha256, bytes, files, _) = pack_kind(root, output, &Policy::default(), Kind::Data)?;
    Ok((sha256, bytes, files))
}
fn pack_kind(
    root: &Directory,
    output: &mut File,
    policy: &Policy,
    kind: Kind,
) -> io::Result<(String, u64, Vec<FileReceipt>, Skipped)> {
    policy.validate().map_err(|_| invalid())?;
    let selected = selected_paths(root, kind, policy)?;
    let paths = &selected.0;
    policy
        .check(
            &paths
                .iter()
                .map(|p| FileReceipt {
                    path: p.clone(),
                    bytes: 0,
                    sha256: "0".repeat(64),
                })
                .collect::<Vec<_>>(),
        )
        .map_err(|_| invalid())?;
    let writer = HashWriter {
        inner: output,
        hash: Sha256::new(),
        bytes: 0,
    };
    let mut archive = tar::Builder::new(writer);
    let mut files = Vec::new();
    for path in paths {
        let mut file = open(root, path, kind)?;
        let before = file.metadata()?;
        let mut header = member_header(before.len());
        let mut reader = HashReader {
            inner: &mut file,
            hash: Sha256::new(),
            bytes: 0,
        };
        archive.append_data(
            &mut header,
            if kind == Kind::Results {
                format!("outputs/{path}")
            } else {
                path.clone()
            },
            &mut reader,
        )?;
        let bytes = reader.bytes;
        let sha256 = format!("{:x}", reader.hash.finalize());
        let after = file.metadata()?;
        let stable = before.len() == after.len() && before.modified()? == after.modified()?;
        #[cfg(unix)]
        let stable = stable
            && before.mtime() == after.mtime()
            && before.mtime_nsec() == after.mtime_nsec()
            && before.ctime() == after.ctime()
            && before.ctime_nsec() == after.ctime_nsec();
        if !stable || bytes != before.len() {
            return Err(invalid());
        }
        files.push(FileReceipt {
            path: path.clone(),
            bytes,
            sha256,
        });
    }
    archive.finish()?;
    let writer = archive.into_inner()?;
    writer.inner.sync_all()?;
    if selected != selected_paths(root, kind, policy)? {
        return Err(invalid());
    }
    // A second hash pass also catches a file changed after its own first read.
    for record in &files {
        let mut file = open(root, &record.path, kind)?;
        let (h, n) = hash(&mut file)?;
        if h != record.sha256 || n != record.bytes {
            return Err(invalid());
        }
    }
    Ok((
        format!("{:x}", writer.hash.finalize()),
        writer.bytes,
        files,
        selected.1,
    ))
}
/// The header `pack` gives every member before its path is set.
fn member_header(bytes: u64) -> tar::Header {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_mode(0o600);
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(0);
    header.set_size(bytes);
    header.set_cksum();
    header
}
/// The tar name of a result member, as `pack` writes it.
fn result_name(path: &str) -> String {
    format!("outputs/{path}")
}
fn padded(bytes: u64) -> Option<u64> {
    bytes.div_ceil(512).checked_mul(512)
}
/// Where `pack` wrote the header of the result member `path`, from its receipt alone:
/// members are written in receipt order, each as one 512-byte header and its bytes
/// padded to 512, after a GNU long-name entry when the tar name is over 100 bytes.
/// `None` when the receipt does not list `path`. A caller reads the header there and
/// compares it with `result_member_header` before it trusts any byte after it.
pub fn result_member_offset(files: &[FileReceipt], path: &str) -> Option<u64> {
    let mut offset = 0u64;
    for file in files {
        if file.path == path {
            return Some(offset);
        }
        let name = result_name(&file.path).len() as u64;
        if name > 100 {
            // The long-name entry: its own header, then the name and a NUL, padded.
            offset = offset.checked_add(512)?.checked_add(padded(name + 1)?)?;
        }
        offset = offset.checked_add(512)?.checked_add(padded(file.bytes)?)?;
    }
    None
}
/// The exact header `pack` writes for a result member whose tar name fits its header.
pub fn result_member_header(path: &str, bytes: u64) -> io::Result<[u8; 512]> {
    let name = result_name(path);
    if name.len() > 100 {
        return Err(invalid());
    }
    let mut header = member_header(bytes);
    header.set_path(&name)?;
    header.set_cksum();
    Ok(*header.as_bytes())
}
pub fn hash(reader: &mut impl Read) -> io::Result<(String, u64)> {
    let mut h = Sha256::new();
    let mut size = 0u64;
    let mut buffer = [0u8; 65536];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        h.update(&buffer[..n]);
        size = size.checked_add(n as u64).ok_or_else(invalid)?;
    }
    Ok((format!("{:x}", h.finalize()), size))
}

#[cfg(all(test, unix))]
mod tests;

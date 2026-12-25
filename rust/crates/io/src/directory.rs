//! Unix directory capabilities. All leaf I/O is relative to retained directory
//! descriptors; path-based checks are never followed by path-based writes.
//!
//! Newly created directory entries and files are fsynced before success. Regular
//! files can use atomic hard-link publication on filesystems without no-replace
//! rename. Public directory moves require native no-replace rename.
//! An unpublished private tree with a single writer can reserve a fresh slot.
#![forbid(unsafe_code)]

use rustix::fs::{self as rfs, AtFlags, FileType, Mode, OFlags};
use std::{
    collections::BTreeSet,
    ffi::{OsStr, OsString},
    fmt::Write as FmtWrite,
    fs::File,
    io::{self, Read, Write},
    os::unix::{
        ffi::{OsStrExt, OsStringExt},
        fs::PermissionsExt,
    },
    path::{Component, Path},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use crate::file_lock::acquire;
pub use crate::file_lock::{FileLock, LockOptions, Wait};

mod publish;
mod rename;
#[cfg(test)]
use rename::link_regular_new;
use rename::{rename_between_new, rename_regular_new};

/// How the name of a file starts until its content is complete. A kill leaves it behind.
pub const TEMPORARY: &str = ".ml-expd-tmp-";

#[derive(Clone, Debug)]
pub struct Directory {
    inner: Arc<Inner>,
}

/// A pathname observation, never a claim about an independently opened handle.
/// SQLite owners use stat rather than extra database FDs: closing any such FD
/// can release POSIX locks belonging to another SQLite connection in-process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegularIdentity {
    pub device: u64,
    pub inode: u64,
    pub mode: u32,
    pub owner: u32,
}

/// A regular file as it was at one moment, seen without opening it. While it stays equal,
/// what was read from the file earlier still holds. Keep only one that `is_settled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegularVersion {
    pub identity: RegularIdentity,
    bytes: i64,
    modified: (i64, i64),
    changed: (i64, i64),
}

/// What a directory entry is, read without following a link or opening it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryType {
    Directory,
    Regular,
    SymbolicLink,
    /// A FIFO, socket or device.
    Special,
}

/// Advisory capacity of the filesystem containing this retained directory.
/// Other processes can consume it; a successful check is never a reservation.
#[derive(Clone, Copy, Debug)]
pub struct Capacity {
    pub available_bytes: u64,
    /// None when the filesystem does not report an inode pool (e.g. CephFS).
    /// This is unknown capacity, never an invented zero or reservation.
    pub available_inodes: Option<u64>,
}
impl Capacity {
    fn reported(available_bytes: u64, total_inodes: u64, available_inodes: u64) -> Self {
        Self {
            available_bytes,
            available_inodes: (total_inodes != 0).then_some(available_inodes),
        }
    }
    /// Reject a known shortage. Unsupported inode counts cannot establish a
    /// shortage or guarantee a write; ordinary filesystem errors still apply.
    pub fn insufficient(self, bytes: u64, inodes: u64) -> bool {
        self.available_bytes < bytes || self.available_inodes.is_some_and(|n| n < inodes)
    }
}

pub fn effective_uid() -> u32 {
    rustix::process::geteuid().as_raw()
}

/// Root is the trusted administrator; arbitrary other file owners are not.
pub fn trusted_storage_owner(owner: u32, effective: u32) -> bool {
    owner == 0 || owner == effective
}

impl RegularIdentity {
    /// Not writable by another group or user. Link counts are not compared: a
    /// CPFS client can briefly report a stale value.
    pub fn is_private_for(self, effective: u32) -> bool {
        self.mode & 0o022 == 0 && trusted_storage_owner(self.owner, effective)
    }
}
impl RegularVersion {
    /// File times move in steps of a few milliseconds, so a second write within one step
    /// can leave them as they are. False while such a write could still come.
    pub fn is_settled(&self) -> bool {
        let (seconds, nanoseconds) = self.changed;
        let changed = i128::from(seconds) * 1_000_000_000 + i128::from(nanoseconds);
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .is_ok_and(|now| now.as_nanos() as i128 - changed > 100_000_000)
    }
}
#[derive(Debug)]
struct Inner {
    file: File,
    parent: Option<Directory>,
    name: OsString,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn leaf(name: &OsStr) -> io::Result<()> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || bytes.contains(&b'/')
        || bytes.contains(&0)
        || matches!(bytes, b"." | b"..")
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "one relative directory entry is required",
        ));
    }
    let mut parts = Path::new(name).components();
    if !matches!(parts.next(), Some(Component::Normal(_))) || parts.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "one relative directory entry is required",
        ));
    }
    Ok(())
}
/// Inode only. A shared filesystem does not promise a stable st_dev, and
/// content integrity comes from the hashes verified at publication.
fn same_file(file: &File, stat: &rfs::Stat) -> io::Result<bool> {
    let metadata = rfs::fstat(file)?;
    Ok(metadata.st_ino == stat.st_ino)
}
/// O_RDONLY|O_NONBLOCK opens a FIFO, which would then read as empty, and opens
/// a directory too. Every opener of an existing leaf therefore checks the type.
fn regular_file(file: File) -> io::Result<File> {
    if FileType::from_raw_mode(rfs::fstat(&file)?.st_mode) != FileType::RegularFile {
        return Err(invalid("regular file required"));
    }
    Ok(file)
}
fn directory_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK
}

/// Seal a retained regular file. Only the two source-file modes are supported.
pub fn seal_regular(file: &File, executable: bool) -> io::Result<()> {
    file.sync_all()?;
    file.set_permissions(std::fs::Permissions::from_mode(if executable {
        0o500
    } else {
        0o400
    }))?;
    file.sync_all()
}

/// Sealed content must still be read-only. This catches an accidental chmod or
/// an unsealed copy; the hashes verify the content itself.
pub fn require_sealed(file: &File) -> io::Result<()> {
    if file.metadata()?.permissions().mode() & 0o222 != 0 {
        return Err(invalid("sealed file is writable"));
    }
    Ok(())
}

impl Directory {
    /// Original spelling assembled from retained components, for provenance or
    /// a library that only accepts pathnames. This is NOT a dirfd I/O primitive.
    pub fn path(&self) -> std::path::PathBuf {
        self.inner.parent.as_ref().map_or_else(
            || std::path::PathBuf::from("/"),
            |parent| parent.path().join(&self.inner.name),
        )
    }

    /// Walk an explicit absolute path one component at a time, never following
    /// any symlink.
    pub fn open(path: &Path, create: bool) -> io::Result<Self> {
        if !path.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "directory capability needs an absolute path",
            ));
        }
        let file = File::from(rfs::open("/", directory_flags(), Mode::empty())?);
        let mut directory = Self {
            inner: Arc::new(Inner {
                file,
                parent: None,
                name: OsString::from("/"),
            }),
        };
        for part in path.components() {
            match part {
                Component::RootDir => {}
                Component::Normal(name) => directory = directory.child(name, create)?,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "dot/parent directory traversal is not allowed",
                    ));
                }
            }
        }
        Ok(directory)
    }

    /// Whether this directory still sits at the name it was created under. A
    /// rename is what publishes a staged tree, so `false` means it may already
    /// be published and cleanup must leave it alone. This separates a refused
    /// rename from an fsync failure after a rename that happened, which an
    /// error alone cannot. One level only; it says nothing about ancestors.
    pub fn still_at_staged_name(&self) -> io::Result<bool> {
        let Some(parent) = &self.inner.parent else {
            return Ok(false);
        };
        match rfs::statat(
            &parent.inner.file,
            &self.inner.name,
            AtFlags::SYMLINK_NOFOLLOW,
        ) {
            Ok(entry) => Ok(
                FileType::from_raw_mode(entry.st_mode) == FileType::Directory
                    && same_file(&self.inner.file, &entry)?,
            ),
            Err(rustix::io::Errno::NOENT) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    /// A directory holding credentials or bootstrap state must not be writable
    /// by another group or user. Mode and owner of this one directory, with no
    /// walk of its ancestors. It cannot restrain root or the same account.
    pub fn require_private(&self) -> io::Result<()> {
        let stat = rfs::fstat(&self.inner.file)?;
        if stat.st_mode & 0o022 != 0 || !trusted_storage_owner(stat.st_uid, effective_uid()) {
            return Err(invalid(
                "storage directory is writable by another group or user",
            ));
        }
        Ok(())
    }

    /// Stable identity of this retained directory, for binding a trusted root
    /// across process restarts. This is not an independently reopened pathname.
    #[allow(clippy::unnecessary_cast)]
    pub fn identity(&self) -> io::Result<(u64, u64)> {
        let stat = rfs::fstat(&self.inner.file)?;
        Ok((stat.st_dev as u64, stat.st_ino as u64))
    }

    /// Inspect a leaf through the directory FD without opening/closing it.
    /// Absence is distinct from a symlink, FIFO, device or directory.
    pub fn regular_identity(&self, name: &OsStr) -> io::Result<Option<RegularIdentity>> {
        Ok(self.regular_version(name)?.map(|version| version.identity))
    }

    /// The same look at a leaf, for a caller that keeps what it reads from the file.
    #[allow(clippy::unnecessary_cast)] // Stat field widths differ across Unix.
    pub fn regular_version(&self, name: &OsStr) -> io::Result<Option<RegularVersion>> {
        leaf(name)?;
        match rfs::statat(&self.inner.file, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) if FileType::from_raw_mode(stat.st_mode) == FileType::RegularFile => {
                Ok(Some(RegularVersion {
                    identity: RegularIdentity {
                        device: stat.st_dev as u64,
                        inode: stat.st_ino as u64,
                        mode: stat.st_mode as u32,
                        owner: stat.st_uid,
                    },
                    bytes: stat.st_size as i64,
                    modified: (stat.st_mtime as i64, stat.st_mtime_nsec as i64),
                    changed: (stat.st_ctime as i64, stat.st_ctime_nsec as i64),
                }))
            }
            Ok(_) => Err(invalid("regular storage entry required")),
            Err(rustix::io::Errno::NOENT) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Enumerate names from a fresh directory stream tied to this descriptor.
    /// Callers still validate/open each required child using directory methods.
    pub fn entry_names(&self) -> io::Result<Vec<OsString>> {
        let mut names = Vec::new();
        for entry in rfs::Dir::read_from(&self.inner.file)? {
            let entry = entry?;
            let name = entry.file_name().to_bytes();
            if !matches!(name, b"." | b"..") {
                names.push(OsString::from_vec(name.to_vec()));
            }
        }
        names.sort();
        Ok(names)
    }

    /// Read at most `maximum` directory entries, failing before collecting an
    /// unbounded name list. This neither creates nor skips invalid entries.
    pub fn entry_names_limited(&self, maximum: usize) -> io::Result<Vec<OsString>> {
        let mut names = Vec::new();
        for entry in rfs::Dir::read_from(&self.inner.file)? {
            let entry = entry?;
            let name = entry.file_name().to_bytes();
            if !matches!(name, b"." | b"..") {
                if names.len() >= maximum {
                    return Err(invalid("directory entry limit exceeded"));
                }
                names.push(OsString::from_vec(name.to_vec()));
            }
        }
        names.sort();
        Ok(names)
    }

    /// The first `maximum` names in sort order and how many more there are. Memory
    /// stays bounded however large the directory is, and the same names come back
    /// whatever order the filesystem lists them in.
    pub fn first_entry_names(&self, maximum: usize) -> io::Result<(Vec<OsString>, u64)> {
        let mut names = BTreeSet::new();
        let mut more = 0u64;
        for entry in rfs::Dir::read_from(&self.inner.file)? {
            let entry = entry?;
            let name = entry.file_name().to_bytes();
            if !matches!(name, b"." | b"..") {
                names.insert(OsString::from_vec(name.to_vec()));
                if names.len() > maximum {
                    names.pop_last();
                    more += 1;
                }
            }
        }
        Ok((names.into_iter().collect(), more))
    }

    /// None when the entry is absent. Every other failure stays an error, so a read
    /// that fails cannot be mistaken for a type or for a missing file.
    pub fn entry_type(&self, name: &OsStr) -> io::Result<Option<EntryType>> {
        leaf(name)?;
        match rfs::statat(&self.inner.file, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => Ok(Some(match FileType::from_raw_mode(stat.st_mode) {
                FileType::Directory => EntryType::Directory,
                FileType::RegularFile => EntryType::Regular,
                FileType::Symlink => EntryType::SymbolicLink,
                _ => EntryType::Special,
            })),
            Err(rustix::io::Errno::NOENT) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// A created directory is private from its first instant, and its parent
    /// directory entry is synced before returning its fixed child descriptor.
    pub fn child(&self, name: &OsStr, create: bool) -> io::Result<Self> {
        leaf(name)?;
        let created = if create {
            match rfs::mkdirat(&self.inner.file, name, Mode::RWXU) {
                Ok(()) => {
                    rfs::fsync(&self.inner.file)?;
                    true
                }
                Err(rustix::io::Errno::EXIST) => false,
                Err(error) => return Err(error.into()),
            }
        } else {
            false
        };
        let file = File::from(rfs::openat(
            &self.inner.file,
            name,
            directory_flags(),
            Mode::empty(),
        )?);
        if created {
            rfs::fsync(&file)?;
        }
        Ok(Self {
            inner: Arc::new(Inner {
                file,
                parent: Some(self.clone()),
                name: name.to_owned(),
            }),
        })
    }

    /// Explicit fresh namespace allocation. Unlike `child(..., true)`, an
    /// existing entry always fails, including an empty directory that appeared
    /// concurrently. Intended for reviewed operator bootstrap, not observation.
    pub fn create_new_child(&self, name: &OsStr) -> io::Result<Self> {
        leaf(name)?;
        rfs::mkdirat(&self.inner.file, name, Mode::RWXU)?;
        rfs::fsync(&self.inner.file)?;
        let directory = self.child(name, false)?;
        rfs::fsync(&directory.inner.file)?;
        Ok(directory)
    }
}

#[cfg(test)]
mod tests;

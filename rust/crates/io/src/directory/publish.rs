//! Publish, lock, read and replace entries of a directory.
use super::*;

impl Directory {
    /// Stream only into a newly allocated private regular file. This does not
    /// publish immutable content; the caller owns the containing staging tree,
    /// bounds writes, fsyncs and seals before any directory publication.
    pub fn create_new_regular(&self, name: &OsStr) -> io::Result<File> {
        leaf(name)?;
        let file = File::from(rfs::openat(
            &self.inner.file,
            name,
            OFlags::RDWR
                | OFlags::CREATE
                | OFlags::EXCL
                | OFlags::CLOEXEC
                | OFlags::NOFOLLOW
                | OFlags::NONBLOCK,
            Mode::RUSR | Mode::WUSR,
        )?);
        rfs::fsync(&self.inner.file)?;
        Ok(file)
    }

    /// Make this directory's entries durable.
    pub fn sync(&self) -> io::Result<()> {
        self.inner.file.sync_all()
    }

    /// Change only this fixed directory's owner mode. Unsealing is for an
    /// operation's own unpublished staging tree, never an existing source.
    pub fn source_mode(&self, sealed: bool) -> io::Result<()> {
        self.inner
            .file
            .set_permissions(std::fs::Permissions::from_mode(if sealed {
                0o500
            } else {
                0o700
            }))?;
        self.inner.file.sync_all()
    }

    pub fn mode(&self) -> io::Result<u32> {
        Ok(self.inner.file.metadata()?.permissions().mode())
    }

    /// Atomically swap two existing directory entries under a domain lock.
    /// The caller keeps the old directory available for readers of retained FDs.
    /// On a sync failure either name may already have changed. Never emulate this
    /// with two renames, which would briefly remove a published revision.
    #[cfg(target_os = "linux")]
    pub fn exchange_children(&self, name: &OsStr, other: &OsStr) -> io::Result<()> {
        self.child(name, false)?;
        self.child(other, false)?;
        rfs::renameat_with(
            &self.inner.file,
            name,
            &self.inner.file,
            other,
            rfs::RenameFlags::EXCHANGE,
        )?;
        self.sync()
    }

    #[cfg(not(target_os = "linux"))]
    pub fn exchange_children(&self, _name: &OsStr, _other: &OsStr) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "atomic directory exchange requires Linux",
        ))
    }

    /// Move a staged directory into an exclusively owned, unpublished tree.
    /// For filesystems such as GPFS without RENAME_NOREPLACE, reserve the
    /// destination with mkdirat and replace only that empty reservation.
    /// The caller must exclude other writers until its final commit marker.
    /// Never use this for shared publication or to adopt pre-existing paths.
    pub fn move_into_fresh_tree(&self, target: &Directory, name: &OsStr) -> io::Result<()> {
        let parent = self
            .inner
            .parent
            .as_ref()
            .ok_or_else(|| invalid("cannot move filesystem root"))?;
        target.require_private()?;
        let slot = target.create_new_child(name)?;
        if !self.still_at_staged_name()? || !slot.still_at_staged_name()? {
            return Err(invalid("staging directory changed before move"));
        }
        rfs::renameat(
            &parent.inner.file,
            &self.inner.name,
            &target.inner.file,
            name,
        )?;
        parent.sync()?;
        target.sync()?;
        if target.child(name, false)?.identity()? != self.identity()? {
            return Err(invalid("staging directory changed during move"));
        }
        Ok(())
    }

    /// Atomically publish this retained child under another retained parent.
    /// Existing destinations are never replaced. Any error after rename can
    /// mean publication happened; callers must not delete either destination.
    pub fn publish_directory(&self, target: &Directory, name: &OsStr) -> io::Result<Directory> {
        leaf(name)?;
        let parent = self
            .inner
            .parent
            .as_ref()
            .ok_or_else(|| invalid("cannot publish filesystem root"))?;
        rename_between_new(
            &parent.inner.file,
            &self.inner.name,
            &target.inner.file,
            name,
        )?;
        rfs::fsync(&parent.inner.file)?;
        rfs::fsync(&target.inner.file)?;
        target.child(name, false)
    }

    /// Remove a known regular leaf only inside an operation-owned unpublished
    /// staging tree, under the caller's domain lock. No symlink is followed and
    /// an unexpected type stops the cleanup. This is not an arbitrary-tree
    /// deletion primitive.
    pub fn remove_staged_regular(&self, name: &OsStr) -> io::Result<()> {
        self.unlink_staged_regular(name)?;
        self.sync()
    }

    /// As remove_staged_regular, but for a whole unpublished directory
    /// that the caller removes and syncs via remove_staged_empty_child.
    pub fn unlink_staged_regular(&self, name: &OsStr) -> io::Result<()> {
        self.regular_identity(name)?;
        rfs::unlinkat(&self.inner.file, name, AtFlags::empty())?;
        Ok(())
    }

    /// Remove any entry but a directory: a link goes and its target stays. Only for
    /// a reviewed removal of a whole tree, under the caller's domain lock.
    pub fn remove_non_directory(&self, name: &OsStr) -> io::Result<()> {
        leaf(name)?;
        rfs::unlinkat(&self.inner.file, name, AtFlags::empty())?;
        rfs::fsync(&self.inner.file)?;
        Ok(())
    }

    /// Give an existing regular file of `source` a second name here, on the same
    /// filesystem, without copying it. No link is followed and nothing is replaced;
    /// the content is the caller's to verify through the new name.
    pub fn link_regular_from(
        &self,
        source: &Directory,
        name: &OsStr,
        target: &OsStr,
    ) -> io::Result<()> {
        self.link_staged_regular(source, name, target)?;
        self.sync()
    }

    /// Batch links only into an unpublished staging directory. The caller
    /// must sync the whole directory before publishing (source_mode does).
    pub fn link_staged_regular(
        &self,
        source: &Directory,
        name: &OsStr,
        target: &OsStr,
    ) -> io::Result<()> {
        leaf(target)?;
        source
            .regular_identity(name)?
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        rfs::linkat(
            &source.inner.file,
            name,
            &self.inner.file,
            target,
            AtFlags::empty(),
        )?;
        Ok(())
    }

    /// No-replace publication of an operation-owned completed regular file.
    pub fn publish_regular_as(&self, source: &OsStr, target: &OsStr) -> io::Result<()> {
        leaf(source)?;
        leaf(target)?;
        rename_regular_new(&self.inner.file, source, target)?;
        rfs::fsync(&self.inner.file)?;
        Ok(())
    }

    /// Remove one retained empty child of this exact parent. The caller owns
    /// the unpublished staging namespace; populated/published trees are refused.
    pub fn remove_staged_empty_child(&self, child: &Directory) -> io::Result<()> {
        let parent = child
            .inner
            .parent
            .as_ref()
            .ok_or_else(|| invalid("child parent is unavailable"))?;
        if !same_file(&parent.inner.file, &rfs::fstat(&self.inner.file)?)? {
            return Err(invalid("staging parent binding differs"));
        }
        if !child.entry_names_limited(1)?.is_empty() {
            return Err(invalid("staging directory is not empty"));
        }
        rfs::unlinkat(&self.inner.file, &child.inner.name, AtFlags::REMOVEDIR)?;
        rfs::fsync(&self.inner.file)?;
        Ok(())
    }

    pub fn capacity(&self) -> io::Result<Capacity> {
        let stat = rfs::fstatvfs(&self.inner.file)?;
        let available_bytes = stat
            .f_bavail
            .checked_mul(stat.f_frsize)
            .ok_or_else(|| invalid("filesystem capacity overflow"))?;
        Ok(Capacity::reported(
            available_bytes,
            stat.f_files,
            stat.f_favail,
        ))
    }

    /// Any entry counts, including a directory, dangling symlink or FIFO. This
    /// is deliberately different from opening/validating a regular payload.
    pub fn entry_exists(&self, name: &OsStr) -> io::Result<bool> {
        leaf(name)?;
        match rfs::statat(&self.inner.file, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => Ok(true),
            Err(rustix::io::Errno::NOENT) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    /// Take an advisory lock on `name` through a fresh description. Contention
    /// is returned as `WouldBlock`, which the caller maps to its own busy error.
    pub fn lock(&self, name: &OsStr, options: LockOptions<'_>) -> io::Result<FileLock> {
        let file = self.lock_leaf(name, options.create, options.write)?;
        acquire(file, options.shared, options.wait)
    }

    /// Bootstrap a lock leaf without taking the lock, so that it cannot lose to
    /// whoever holds the lock at that moment.
    pub fn create_lock_file(&self, name: &OsStr) -> io::Result<()> {
        self.lock_leaf(name, true, true)?;
        Ok(())
    }

    pub(super) fn lock_leaf(&self, name: &OsStr, create: bool, write: bool) -> io::Result<File> {
        leaf(name)?;
        let access = if create || write {
            OFlags::RDWR
        } else {
            OFlags::RDONLY
        };
        let (creation, mode) = if create {
            (OFlags::CREATE, Mode::RUSR | Mode::WUSR)
        } else {
            (OFlags::empty(), Mode::empty())
        };
        // NONBLOCK keeps a FIFO left at this name from hanging the open.
        let file = File::from(rfs::openat(
            &self.inner.file,
            name,
            access | creation | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
            mode,
        )?);
        if FileType::from_raw_mode(rfs::fstat(&file)?.st_mode) != FileType::RegularFile {
            return Err(invalid("regular lock file required"));
        }
        if create {
            rfs::fsync(&self.inner.file)?;
        }
        Ok(file)
    }

    /// Append bounded metadata to an existing private file. The caller must
    /// hold its domain lock; this is not a compare-and-set operation. An error
    /// after write starts can mean a partial/durable effect and needs recovery.
    pub fn append_regular(&self, name: &OsStr, bytes: &[u8]) -> io::Result<()> {
        leaf(name)?;
        if !self
            .regular_identity(name)?
            .is_some_and(|id| id.is_private_for(effective_uid()))
        {
            return Err(invalid("private existing append file required"));
        }
        let mut file = regular_file(File::from(rfs::openat(
            &self.inner.file,
            name,
            OFlags::WRONLY | OFlags::APPEND | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
            Mode::empty(),
        )?))?;
        file.write_all(bytes)?;
        file.sync_all()
    }

    /// Read a whole regular file of the service's own state. Anything a job,
    /// a peer or a credential owner can write keeps a `read_regular` limit.
    pub fn read_whole(&self, name: &OsStr) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.open_regular_read(name)?.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    pub fn read_regular(&self, name: &OsStr, maximum: u64) -> io::Result<Vec<u8>> {
        let bound = maximum
            .checked_add(1)
            .ok_or_else(|| invalid("invalid read bound"))?;
        leaf(name)?;
        let file = regular_file(File::from(rfs::openat(
            &self.inner.file,
            name,
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
            Mode::empty(),
        )?))?;
        if file.metadata()?.len() > maximum {
            return Err(invalid("regular file exceeds limit"));
        }
        let mut bytes = Vec::new();
        (&file).take(bound).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > maximum {
            return Err(invalid("regular file exceeds limit"));
        }
        Ok(bytes)
    }

    /// Open a regular metadata/log file through this directory capability.
    /// Callers performing bounded tail reads retain a fixed initial length.
    /// Never use an extra SQLite database/sidecar descriptor to verify
    /// SQLite's own POSIX locks.
    pub fn open_regular_read(&self, name: &OsStr) -> io::Result<File> {
        leaf(name)?;
        let file = regular_file(File::from(rfs::openat(
            &self.inner.file,
            name,
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
            Mode::empty(),
        )?))?;
        Ok(file)
    }

    /// Publish immutable bytes with a same-directory unpredictable temporary,
    /// fsync, atomic no-replace publication and directory fsync.
    /// There is no check-then-replace fallback and no path traversal during I/O.
    pub fn publish_new(&self, name: &OsStr, bytes: &[u8]) -> io::Result<()> {
        leaf(name)?;
        let (temporary, mut file) = self.temporary()?;
        let result = (|| {
            file.write_all(bytes)?;
            file.sync_all()?;
            rename_regular_new(&self.inner.file, &temporary, name)?;
            rfs::fsync(&self.inner.file)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = rfs::unlinkat(&self.inner.file, &temporary, AtFlags::empty());
            let _ = rfs::fsync(&self.inner.file);
        }
        result
    }

    /// Replace mutable metadata through this directory FD. Never follows an
    /// existing leaf; unsupported leaf types fail instead of being repaired.
    /// The caller holds its metadata lock and treats a post-publication error
    /// as an uncertain effect, rather than assuming the replacement rolled back.
    pub fn replace_regular(&self, name: &OsStr, bytes: &[u8]) -> io::Result<()> {
        leaf(name)?;
        self.regular_identity(name)?;
        let (temporary, mut file) = self.temporary()?;
        let result = (|| {
            file.write_all(bytes)?;
            file.sync_all()?;
            rfs::renameat(&self.inner.file, &temporary, &self.inner.file, name)?;
            rfs::fsync(&self.inner.file)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = rfs::unlinkat(&self.inner.file, &temporary, AtFlags::empty());
            let _ = rfs::fsync(&self.inner.file);
        }
        result
    }
}

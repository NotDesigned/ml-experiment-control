//! Temporary files and no-replace renames.
use super::*;

impl Directory {
    pub(super) fn temporary(&self) -> io::Result<(OsString, File)> {
        for _ in 0..16 {
            let mut random = [0u8; 16];
            getrandom::fill(&mut random)
                .map_err(|_| invalid("cannot obtain temporary-file randomness"))?;
            let mut suffix = String::with_capacity(32);
            for byte in random {
                write!(&mut suffix, "{byte:02x}")
                    .map_err(|_| invalid("temporary-name formatting failed"))?;
            }
            let name = OsString::from(format!(".ml-expd-tmp-{suffix}"));
            match rfs::openat(
                &self.inner.file,
                &name,
                OFlags::WRONLY
                    | OFlags::CREATE
                    | OFlags::EXCL
                    | OFlags::CLOEXEC
                    | OFlags::NOFOLLOW
                    | OFlags::NONBLOCK,
                Mode::RUSR | Mode::WUSR,
            ) {
                Ok(file) => return Ok((name, File::from(file))),
                Err(rustix::io::Errno::EXIST) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "cannot allocate a unique temporary entry",
        ))
    }
}

/// linkat is an atomic no-clobber operation, including on CPFS. A failed
/// unlink leaves ambiguous publication, never permission to overwrite a target.
pub(super) fn link_regular_new(directory: &File, from: &OsStr, to: &OsStr) -> io::Result<()> {
    let stat = rfs::statat(directory, from, AtFlags::SYMLINK_NOFOLLOW)?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(invalid("regular publication source required"));
    }
    rfs::linkat(directory, from, directory, to, AtFlags::empty())?;
    rfs::fsync(directory)?;
    rfs::unlinkat(directory, from, AtFlags::empty())?;
    Ok(())
}

pub(super) fn rename_regular_new(directory: &File, from: &OsStr, to: &OsStr) -> io::Result<()> {
    match rename_new(directory, from, to) {
        Err(error)
            if matches!(error.raw_os_error(), Some(22 | 38 | 95))
                || error.kind() == io::ErrorKind::Unsupported =>
        {
            link_regular_new(directory, from, to)
        }
        result => result,
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios"
))]
pub(super) fn rename_new(directory: &File, from: &OsStr, to: &OsStr) -> io::Result<()> {
    rename_between_new(directory, from, directory, to)
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios"
)))]
pub(super) fn rename_new(_directory: &File, _from: &OsStr, _to: &OsStr) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "atomic no-replace publication is unavailable on this platform",
    ))
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios"
))]
pub(super) fn rename_between_new(
    from_directory: &File,
    from: &OsStr,
    to_directory: &File,
    to: &OsStr,
) -> io::Result<()> {
    rfs::renameat_with(
        from_directory,
        from,
        to_directory,
        to,
        rfs::RenameFlags::NOREPLACE,
    )
    .map_err(Into::into)
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios"
)))]
pub(super) fn rename_between_new(
    _from_directory: &File,
    _from: &OsStr,
    _to_directory: &File,
    _to: &OsStr,
) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "atomic no-replace directory publication is unavailable",
    ))
}

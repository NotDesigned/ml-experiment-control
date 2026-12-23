//! Safe writes of selected archive members.
use super::*;

pub(super) fn unpack_tar_into_filtered(
    file: &mut File,
    root: &Directory,
    globs: &[String],
    reserved: &str,
) -> Result<usize, Error> {
    use std::io::Seek;
    file.rewind().map_err(local_output)?;
    let mut archive = tar::Archive::new(file);
    let mut count = 0;
    for entry in archive.entries().map_err(|_| Error::Response)? {
        let mut entry = entry.map_err(|_| Error::Response)?;
        let path = entry.path_bytes().into_owned();
        let rel = std::str::from_utf8(&path)
            .ok()
            .and_then(|p| p.strip_prefix("outputs/"))
            .filter(|p| artifacts::publication::export_path(p))
            .ok_or_else(invalid)?;
        if !entry.header().entry_type().is_file()
            || rel
                .split('/')
                .next()
                .is_some_and(|n| n.eq_ignore_ascii_case(reserved))
        {
            return Err(invalid());
        }
        if !matches_any_result_glob(rel, globs) {
            continue;
        }
        let mut parts = rel.split('/');
        let name = parts.next_back().ok_or_else(invalid)?;
        let mut parent = root.clone();
        for part in parts {
            parent = parent.child(part.as_ref(), true).map_err(local_output)?;
        }
        write_member(&parent, name.as_ref(), &mut entry).map_err(local_output)?;
        count += 1;
    }
    Ok(count)
}

#[cfg(unix)]
pub(super) fn write_member(
    parent: &Directory,
    name: &std::ffi::OsStr,
    entry: &mut impl std::io::Read,
) -> std::io::Result<()> {
    use ml_exp_io::directory::LockOptions;
    use std::os::unix::fs::MetadataExt;
    let mut output = parent.lock(
        name,
        LockOptions {
            create: true,
            write: true,
            ..Default::default()
        },
    )?;
    if output.metadata()?.nlink() != 1 {
        return Err(std::io::Error::other("shared output file"));
    }
    output.set_len(0)?;
    std::io::copy(entry, &mut *output)?;
    output.sync_all()
}

#[cfg(windows)]
pub(super) fn write_member(
    parent: &Directory,
    name: &std::ffi::OsStr,
    entry: &mut impl std::io::Read,
) -> std::io::Result<()> {
    use ml_exp_io::directory::EntryType;
    let existing = match parent.entry_type(name)? {
        Some(EntryType::Regular) => true,
        None => false,
        _ => return Err(std::io::Error::other("invalid result file")),
    };
    // Replace the directory entry without truncating any other hard link.
    let mut temporary = tempfile::NamedTempFile::new_in(parent.path())?;
    std::io::copy(entry, temporary.as_file_mut())?;
    temporary.as_file().sync_all()?;
    let path = parent.path().join(name);
    if existing {
        temporary.persist(path).map_err(|e| e.error)?;
    } else {
        temporary.persist_noclobber(path).map_err(|e| e.error)?;
    }
    Ok(())
}

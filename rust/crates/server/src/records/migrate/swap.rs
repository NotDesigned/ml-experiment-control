//! Replace the journal and keep a backup.
use super::*;

/// Keep the old file under a backup name and move the verified one into place.
pub(super) fn swap(
    paths: &Paths,
    old: &fs::Metadata,
    counts: Counts,
    progress: &mut dyn FnMut(&str),
) -> Result<Report> {
    paths.require_quiet(JOURNAL)?;
    paths.require_quiet(VERIFIED)?;
    let new = fs::symlink_metadata(&paths.verified)?;
    if new.mode() & 0o777 != 0o600 || new.uid() != old.uid() || new.gid() != old.gid() {
        return Err(refused("the new file's owner or mode differs"));
    }
    let backup = match existing_backup(paths, old)? {
        Some(name) => name,
        None => {
            let name = format!("{BACKUP}{}", utc_stamp());
            let directory = &paths.directory;
            directory.link_regular_from(directory, OsStr::new(JOURNAL), OsStr::new(&name))?;
            name
        }
    };
    fs::rename(&paths.verified, &paths.journal)?;
    paths.directory.sync()?;
    let backup = paths.journal.with_file_name(backup);
    let new_bytes = fs::metadata(&paths.journal)?.len();
    progress(&format!("the old journal is kept as {}", backup.display()));
    Ok(Report {
        already_migrated: false,
        scopes: counts.scopes,
        events: counts.events,
        old_bytes: old.len(),
        new_bytes,
        backup: Some(backup),
    })
}

/// A backup name an interrupted swap already gave the old file.
pub(super) fn existing_backup(paths: &Paths, old: &fs::Metadata) -> Result<Option<String>> {
    for name in paths.directory.entry_names()? {
        let name = name.to_string_lossy().into_owned();
        if !name.starts_with(BACKUP) {
            continue;
        }
        let identity = paths.directory.regular_identity(OsStr::new(&name))?;
        if identity.is_some_and(|id| id.device == old.dev() && id.inode == old.ino()) {
            return Ok(Some(name));
        }
    }
    Ok(None)
}

pub(super) fn utc_stamp() -> String {
    let now = time::OffsetDateTime::now_utc();
    let (year, month, day) = (now.year(), u8::from(now.month()), now.day());
    let (hour, minute, second) = (now.hour(), now.minute(), now.second());
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

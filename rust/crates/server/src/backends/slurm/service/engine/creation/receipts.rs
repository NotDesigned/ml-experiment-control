//! The creation receipt and cleanup of a failed publication.
use super::*;

pub(super) fn creation_receipt(
    project: &str,
    request: &Request,
    directory: &Directory,
    expected: &creation::Documents,
    reused: bool,
) -> Result<Value> {
    let run = read_json(directory, "manifest.json")?;
    let attempts = directory
        .child(OsStr::new("attempts"), false)
        .map_err(why!(Error::Authority))?;
    let attempt_dir = attempts
        .child(OsStr::new("attempt-001"), false)
        .map_err(why!(Error::Authority))?;
    let attempt = read_json(&attempt_dir, "attempt.json")?;
    let original = read_json(directory, "request.json")?;
    if !creation::same_creation(expected, &run, &attempt, &original) {
        return Err(Error::Conflict);
    }
    creation::receipt(project, request, &run, &attempt, reused).map_err(Error::from)
}

pub(super) fn cleanup_stage(parent: &Directory, stage: &Directory) -> Result<()> {
    if stage
        .entry_exists(OsStr::new("attempts"))
        .map_err(why!(Error::Authority))?
    {
        let attempts = stage
            .child(OsStr::new("attempts"), false)
            .map_err(why!(Error::Authority))?;
        if attempts
            .entry_exists(OsStr::new("attempt-001"))
            .map_err(why!(Error::Authority))?
        {
            let child = attempts
                .child(OsStr::new("attempt-001"), false)
                .map_err(why!(Error::Authority))?;
            clean_files(&child, &["attempt.json", "status.json"])?;
            attempts
                .remove_staged_empty_child(&child)
                .map_err(why!(Error::Authority))?;
        }
        stage
            .remove_staged_empty_child(&attempts)
            .map_err(why!(Error::Authority))?;
    }
    clean_files(stage, &["manifest.json", "request.json", "status.json"])?;
    parent
        .remove_staged_empty_child(stage)
        .map_err(why!(Error::Authority))
}

pub(in super::super) fn clean_files(directory: &Directory, names: &[&str]) -> Result<()> {
    for name in names {
        if directory
            .entry_exists(OsStr::new(name))
            .map_err(why!(Error::Authority))?
        {
            directory
                .remove_staged_regular(OsStr::new(name))
                .map_err(why!(Error::Authority))?;
        }
    }
    Ok(())
}

//! Restore the checkpoint an Attempt starts from.
use super::*;

/// Give a restoring Attempt its own copy of the generation it resumes from, before
/// training. Nothing here starts training; a copy that cannot be proven stops the start.
pub fn restore(package: &Package, cancelled: &AtomicBool) -> Result<()> {
    let config = &package.config;
    let Some(document) = &config.checkpoint_restore else {
        return Ok(());
    };
    let (source, manifest) =
        checkpoints::validate_document(document, None, None).map_err(|_| Error::Binding)?;
    let plan = checkpoints::restore_plan(document, None).map_err(|_| Error::Binding)?;
    let root = archive::restore_root(&config.attempt_root, &plan.checkpoint_id)
        .map_err(|_| Error::Binding)?;
    let resume = package
        .manifest
        .environment
        .get("RESUME_DIR")
        .ok_or(Error::Binding)?;
    // An Attempt frozen to read the original generation in place has nothing to deliver.
    if archive::resume_state_root(&plan, &config.attempt_root, resume)
        .map_err(|_| Error::Binding)?
        != root.to_str().ok_or(Error::Binding)?
    {
        return Ok(());
    }
    let state = Directory::open(&config.attempt_root.join("state"), false)
        .map_err(crate::managed::storage_failure!())?;
    let restores = state
        .child(OsStr::new(archive::RESTORE_DIRECTORY), true)
        .map_err(crate::managed::storage_failure!())?;
    let target = restores
        .child(root.file_name().ok_or(Error::Binding)?, true)
        .map_err(crate::managed::storage_failure!())?;
    if ml_exp_io::checkpoints::verify_sealed(&target, &manifest).is_ok() {
        eprintln!("ML_EXPD_CHECKPOINT_RESTORE=READY {}", plan.checkpoint_id);
        return Ok(());
    }
    target
        .source_mode(false)
        .map_err(crate::managed::storage_failure!())?;
    let original = Directory::open(Path::new(&source.state_root), false).ok();
    let legacy = manifest.is_legacy();
    let parts = archive::parts(&manifest.files).map_err(|_| Error::Binding)?;
    let mut http = None;
    let (mut linked, mut copied, mut downloaded) = (0, 0, 0);
    for (index, record) in manifest.files.iter().enumerate() {
        if cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let (directory, name) = parent(&target, &record.path, true)?;
        let partial = format!("{name}{PARTIAL_SUFFIX}");
        if directory
            .entry_exists(OsStr::new(&partial))
            .map_err(crate::managed::storage_failure!())?
        {
            directory
                .remove_staged_regular(OsStr::new(&partial))
                .map_err(crate::managed::storage_failure!())?;
        }
        if directory
            .entry_exists(OsStr::new(&name))
            .map_err(crate::managed::storage_failure!())?
        {
            let mut file = directory
                .open_regular_read(OsStr::new(&name))
                .map_err(crate::managed::storage_failure!())?;
            if ml_exp_io::directory::require_sealed(&file).is_ok() && holds(&mut file, record)? {
                continue;
            }
            directory
                .remove_staged_regular(OsStr::new(&name))
                .map_err(crate::managed::storage_failure!())?;
        }
        // The original's file, if it is still there with its registered bytes:
        // for legacy sealed checkpoints a hard link where allowed, else a verified local copy.
        if let Some(original) = &original {
            if let Ok((from, leaf)) = parent(original, &record.path, false) {
                if legacy {
                    match directory.link_regular_from(&from, OsStr::new(&leaf), OsStr::new(&name)) {
                        Ok(()) => {
                            let mut file = directory
                                .open_regular_read(OsStr::new(&name))
                                .map_err(crate::managed::storage_failure!())?;
                            if ml_exp_io::directory::require_sealed(&file).is_ok()
                                && holds(&mut file, record)?
                            {
                                linked += 1;
                                continue;
                            }
                            directory
                                .remove_staged_regular(OsStr::new(&name))
                                .map_err(crate::managed::storage_failure!())?;
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => {
                            eprintln!(
                                "ML_EXPD_CHECKPOINT_RESTORE=LINK_FAILED errno={:?}; copying on backend storage",
                                error.raw_os_error()
                            );
                            if copy_local(&from, &leaf, &directory, &name, record, true)? {
                                copied += 1;
                                continue;
                            }
                        }
                    }
                } else if copy_local(&from, &leaf, &directory, &name, record, false)? {
                    copied += 1;
                    continue;
                }
            }
        }
        if !package.checkpoint_archive {
            return Err(restore_failed("ORIGINAL_UNAVAILABLE"));
        }
        if http.is_none() {
            http = Some(client()?);
        }
        let http = http.as_ref().ok_or(Error::Configuration)?;
        let own: Vec<_> = parts.iter().copied().filter(|p| p.file == index).collect();
        download(
            http,
            ReadTickets::Cloud(package),
            &directory,
            &name,
            record,
            &own,
            cancelled,
        )?;
        downloaded += 1;
    }
    if legacy {
        let generation = target
            .child(OsStr::new("checkpoints"), false)
            .and_then(|d| d.child(OsStr::new(&plan.generation), false))
            .map_err(crate::managed::storage_failure!())?;
        seal_tree(&generation, 0)?;
    } else {
        seal_tree(&target, 0)?;
    }
    eprintln!(
        "ML_EXPD_CHECKPOINT_RESTORE=DELIVERED {} linked={linked} copied={copied} downloaded={downloaded}",
        plan.checkpoint_id
    );
    Ok(())
}

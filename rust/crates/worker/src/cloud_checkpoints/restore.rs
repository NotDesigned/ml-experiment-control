//! Restore the checkpoint an Attempt starts from.
use super::*;

/// Give a restoring Attempt its own copy of the generation it resumes from, before
/// training. Nothing here starts training; a copy that cannot be proven stops the start.
pub fn restore(package: &Package, cancelled: &AtomicBool) -> Result<()> {
    let config = &package.config;
    let Some(document) = &config.checkpoint_restore else {
        return Ok(());
    };
    let plan = checkpoints::restore_plan(document, None).map_err(|_| Error::Binding)?;
    let root = archive::restore_root(&config.attempt_root, &plan.checkpoint_id)
        .map_err(|_| Error::Binding)?;
    let resume = package
        .manifest
        .environment
        .get("RESUME_DIR")
        .ok_or(Error::Binding)?;
    // An Attempt frozen to read the original generation in place has nothing to deliver
    // here. `managed::run` looks after it.
    if archive::resume_state_root(&plan, &config.attempt_root, resume)
        .map_err(|_| Error::Binding)?
        != root.to_str().ok_or(Error::Binding)?
    {
        return Ok(());
    }
    let package = package.checkpoint_archive.then_some(package);
    deliver(&config.attempt_root, document, package, cancelled).map(|_| ())
}

/// A flexible checkpoint lies where its trainer goes on writing: nothing there is sealed,
/// and the text files beside the weights change. A start that was frozen to read it in
/// place therefore gets a verified copy below its own `state/`. Returns the copy's root.
pub(crate) fn copy_in_place(
    attempt_root: &Path,
    document: &Value,
    cancelled: &AtomicBool,
) -> Result<PathBuf> {
    deliver(attempt_root, document, None, cancelled)
}

/// Every file from the original's storage while it holds the registered bytes there, else
/// from the verified copy in the object store when `package` may ask for one.
fn deliver(
    attempt_root: &Path,
    document: &Value,
    package: Option<&Package>,
    cancelled: &AtomicBool,
) -> Result<PathBuf> {
    let (source, manifest) =
        checkpoints::validate_document(document, None, None).map_err(|_| Error::Binding)?;
    let checkpoint_id = document["checkpoint_id"].as_str().ok_or(Error::Binding)?;
    let root = archive::restore_root(attempt_root, checkpoint_id).map_err(|_| Error::Binding)?;
    let state = Directory::open(&attempt_root.join("state"), false)
        .map_err(crate::managed::storage_failure!())?;
    let restores = state
        .child(OsStr::new(archive::RESTORE_DIRECTORY), true)
        .map_err(crate::managed::storage_failure!())?;
    let target = restores
        .child(root.file_name().ok_or(Error::Binding)?, true)
        .map_err(crate::managed::storage_failure!())?;
    if ml_exp_io::checkpoints::verify_sealed(&target, &manifest).is_ok() {
        eprintln!("ML_EXPD_CHECKPOINT_RESTORE=READY {checkpoint_id}");
        return Ok(root);
    }
    target
        .source_mode(false)
        .map_err(crate::managed::storage_failure!())?;
    let original = Directory::open(Path::new(&source.state_root), false).ok();
    let legacy = manifest.is_legacy();
    // The registered bytes of a text file are those of its snapshot. The live one may have
    // changed since.
    let snapshots = original
        .as_ref()
        .filter(|_| !legacy)
        .and_then(|root| ml_exp_io::checkpoints::staging_root(root, &manifest.generation));
    let parts = archive::parts(&manifest.files).map_err(|_| Error::Binding)?;
    let mut http = None;
    let (mut linked, mut copied, mut downloaded) = (0, 0, 0);
    'files: for (index, record) in manifest.files.iter().enumerate() {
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
        for original in [&snapshots, &original].into_iter().flatten() {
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
                                continue 'files;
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
                                continue 'files;
                            }
                        }
                    }
                } else if copy_local(&from, &leaf, &directory, &name, record, false)? {
                    copied += 1;
                    continue 'files;
                }
            }
        }
        let Some(package) = package else {
            return Err(restore_failed("ORIGINAL_UNAVAILABLE"));
        };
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
            .and_then(|d| d.child(OsStr::new(&manifest.generation), false))
            .map_err(crate::managed::storage_failure!())?;
        seal_tree(&generation, 0)?;
    } else {
        seal_tree(&target, 0)?;
    }
    eprintln!(
        "ML_EXPD_CHECKPOINT_RESTORE=DELIVERED {checkpoint_id} linked={linked} copied={copied} downloaded={downloaded}"
    );
    Ok(root)
}

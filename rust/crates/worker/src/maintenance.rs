//! Descriptor-confined, resumable removal after explicit administration. The
//! active managed-worker lock is held and each target is deleted through its
//! retained inode. Receipts survive alongside process metadata. A link or special
//! file in a target is removed itself and never followed or opened.
use ml_exp_core::maintenance::Plan;
use ml_exp_io::directory::{Directory, EntryType, LockOptions};
use serde::{Deserialize, Serialize};
use std::{ffi::OsStr, io};
fn invalid() -> io::Error {
    io::Error::other("maintenance scope, worker lock or retained deletion evidence is invalid")
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    path: String,
    inode: Option<u64>,
    done: bool,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    plan: Plan,
    targets: Vec<Target>,
    complete: bool,
}
pub(crate) fn parent(root: &Directory, path: &str) -> io::Result<(Directory, String)> {
    let mut components = path.split('/').collect::<Vec<_>>();
    let name = components.pop().ok_or_else(invalid)?.to_owned();
    let mut parent = root.clone();
    for p in components {
        parent = parent.child(OsStr::new(p), false)?;
    }
    Ok((parent, name))
}
fn inspect(root: &Directory, depth: usize, budget: &mut usize) -> io::Result<()> {
    if depth > 128 || *budget > 1000000 {
        return Err(invalid());
    }
    for name in root.entry_names_limited(1000000)? {
        *budget += 1;
        if root.entry_type(&name)? == Some(EntryType::Directory) {
            inspect(&root.child(&name, false)?, depth + 1, budget)?;
        }
    }
    Ok(())
}
fn remove(root: &Directory, depth: usize, budget: &mut usize) -> io::Result<()> {
    if depth > 128 || *budget > 1000000 {
        return Err(invalid());
    }
    root.source_mode(false)?;
    for name in root.entry_names_limited(1000000)? {
        *budget += 1;
        if root.entry_type(&name)? == Some(EntryType::Directory) {
            let directory = root.child(&name, false)?;
            remove(&directory, depth + 1, budget)?;
            root.remove_staged_empty_child(&directory)?;
        } else {
            root.remove_non_directory(&name)?;
        }
    }
    Ok(())
}
fn is_quota_or_space_full(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(28 | 122))
}

pub fn run(plan: &Plan) -> io::Result<serde_json::Value> {
    run_checked(plan, None)
}

type CheckState<'a> = &'a dyn Fn(&Directory) -> io::Result<()>;

/// Automatic cleanup requires an initialized, bound worker and an inventory
/// check under its phase lock. Explicit operator maintenance can also recover
/// attempts which never reached initialization.
pub(crate) fn run_checked(
    plan: &Plan,
    check: Option<CheckState<'_>>,
) -> io::Result<serde_json::Value> {
    plan.validate().map_err(|_| invalid())?;
    let worker = match Directory::open(&plan.config.attempt_root, false) {
        Ok(dir) => dir,
        // Never-booted Attempts (cancelled in QUEUED or failed before startup
        // directory creation due to QuotaExceeded) have no directory on CPFS at all.
        Err(error) if check.is_none() && error.kind() == io::ErrorKind::NotFound => {
            return plan.receipt().map_err(|_| invalid());
        }
        Err(error) => return Err(error),
    };
    let root = Directory::open(&plan.storage_root(), false)?;
    // The phase ledger: it is never created here, because a recreated ledger
    // reads as unstarted and could re-run training. If an Attempt died during
    // startup (e.g. QuotaExceeded or cancellation before `managed::initialize`),
    // neither `.managed-launch.lock` nor `launch-manifest.json` exists yet; allow
    // cleanup of any partial targets so quota recovery cannot deadlock.
    let _lock = match worker.lock(
        OsStr::new(".managed-launch.lock"),
        LockOptions {
            write: true,
            ..Default::default()
        },
    ) {
        Ok(lock) => Some(lock),
        Err(error) if check.is_none() && error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    match worker.read_regular(
        OsStr::new("launch-manifest.json"),
        ml_exp_core::launch::MAX_BYTES as u64,
    ) {
        Ok(manifest) => {
            // The file is created by managed::initialize, not client-authored metadata.
            let binding = plan.config.binding().map_err(|_| invalid())?;
            ml_exp_core::launch::verify_binding(&manifest, &binding).map_err(|_| invalid())?;
        }
        Err(error) if check.is_none() && error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    if check.is_some() && plan.selection != ml_exp_core::maintenance::Selection::State {
        return Err(invalid());
    }
    let id = plan.id().map_err(|_| invalid())?;
    let name = format!("{id}.json");
    let store = if worker.entry_exists(OsStr::new(".storage-maintenance"))? {
        Some(worker.child(OsStr::new(".storage-maintenance"), false)?)
    } else {
        None
    };
    if let Some(store) = &store {
        if store.entry_exists(OsStr::new(&name))? {
            let mut saved: Saved =
                serde_json::from_slice(&store.read_regular(OsStr::new(&name), 256 * 1024)?)?;
            if saved.plan != *plan
                || saved
                    .targets
                    .iter()
                    .map(|t| &t.path)
                    .ne(plan.paths().map_err(|_| invalid())?.iter())
            {
                return Err(invalid());
            }
            if saved.complete {
                return plan.receipt().map_err(|_| invalid());
            }
            for index in 0..saved.targets.len() {
                if saved.targets[index].done {
                    continue;
                }
                let target = &saved.targets[index];
                if let Some(inode) = target.inode {
                    match parent(&root, &target.path) {
                        Ok((parent, leaf)) if parent.entry_exists(OsStr::new(&leaf))? => {
                            let directory = parent.child(OsStr::new(&leaf), false)?;
                            if directory.identity()?.1 != inode {
                                return Err(invalid());
                            }
                            if let Some(verify) = check {
                                verify(&directory)?;
                            }
                            remove(&directory, 0, &mut 0)?;
                            parent.remove_staged_empty_child(&directory)?;
                        }
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e),
                    }
                }
                saved.targets[index].done = true;
            }
            saved.complete = true;
            if let Err(error) =
                store.replace_regular(OsStr::new(&name), &serde_json::to_vec(&saved)?)
            {
                if is_quota_or_space_full(&error) {
                    eprintln!(
                        "ML_EXPD_MAINTENANCE=LOCAL_RECEIPT_DEFERRED_QUOTA errno={:?}; all targets unlinked",
                        error.raw_os_error()
                    );
                } else {
                    return Err(error);
                }
            }
            return plan.receipt().map_err(|_| invalid());
        }
    }
    // Inspect all targets first so any permission or traversal error refuses cleanly
    // before mutating, then unlink payloads BEFORE allocating `.storage-maintenance`
    // blocks so a 0-byte full quota never deadlocks cleanup.
    enum FoundTarget {
        Dir(Directory, Directory, u64),
        NonDir(Directory, String, u64),
    }
    let mut pending = Vec::new();
    for path in plan.paths().map_err(|_| invalid())? {
        let entry = match parent(&root, &path) {
            Ok((parent, leaf)) if parent.entry_exists(OsStr::new(&leaf))? => {
                if parent.entry_type(OsStr::new(&leaf))? == Some(EntryType::Directory) {
                    let directory = parent.child(OsStr::new(&leaf), false)?;
                    inspect(&directory, 0, &mut 0)?;
                    let inode = directory.identity()?.1;
                    Some(FoundTarget::Dir(parent, directory, inode))
                } else {
                    if check.is_some() {
                        return Err(invalid());
                    }
                    let file = parent.open_regular_read(OsStr::new(&leaf))?;
                    use std::os::unix::fs::MetadataExt;
                    let inode = file.metadata()?.ino();
                    Some(FoundTarget::NonDir(parent, leaf, inode))
                }
            }
            Ok(_) => None,
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        pending.push((path, entry));
    }
    let mut targets = Vec::with_capacity(pending.len());
    for (path, entry) in pending {
        let inode = match entry {
            Some(FoundTarget::Dir(parent, directory, inode)) => {
                // Verify and remove through the same retained descriptor.
                if let Some(verify) = check {
                    verify(&directory)?;
                }
                remove(&directory, 0, &mut 0)?;
                parent.remove_staged_empty_child(&directory)?;
                Some(inode)
            }
            Some(FoundTarget::NonDir(parent, leaf, inode)) => {
                parent.remove_non_directory(OsStr::new(&leaf))?;
                Some(inode)
            }
            None => None,
        };
        targets.push(Target {
            path,
            inode,
            done: true,
        });
    }
    let saved = Saved {
        plan: plan.clone(),
        targets,
        complete: true,
    };
    let receipt_write = (|| -> io::Result<()> {
        let store = match store {
            Some(store) => store,
            None => worker.create_new_child(OsStr::new(".storage-maintenance"))?,
        };
        store.publish_new(OsStr::new(&name), &serde_json::to_vec(&saved)?)
    })();
    if let Err(error) = receipt_write {
        if is_quota_or_space_full(&error) {
            eprintln!(
                "ML_EXPD_MAINTENANCE=LOCAL_RECEIPT_DEFERRED_QUOTA errno={:?}; all targets unlinked",
                error.raw_os_error()
            );
        } else {
            return Err(error);
        }
    }
    plan.receipt().map_err(|_| invalid())
}

#[cfg(test)]
mod tests;

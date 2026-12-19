//! Scoped Slurm reclamation. No path supplied by a client is an unlink target.
//! A generation must have its own validated archive receipt and an exact hash.
use crate::{
    checkpoint_scanner::{glob_matches, matches_record},
    maintenance,
};
use ml_exp_core::{
    checkpoints::{self, FileRecord},
    maintenance::Selection,
    slurm::staging::{Reclaim, ReclaimOperation, SyncResult},
};
use ml_exp_io::directory::{Directory, EntryType};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    io,
    path::Path,
};

fn invalid() -> io::Error {
    io::Error::other("Slurm state inventory or archive binding changed")
}

fn primary(pattern: &str, path: &str) -> bool {
    Path::new(path)
        .ancestors()
        .filter_map(Path::to_str)
        .any(|prefix| !prefix.is_empty() && glob_matches(pattern, prefix))
}

// The private name survives interrupted SSH calls. Never unlink a replacement
// written by the trainer, or overwrite it when restoring a changed inode.
fn prune(root: &Directory, record: &FileRecord) -> io::Result<u64> {
    let (dir, leaf) = match maintenance::parent(root, &record.path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        other => other?,
    };
    let name = OsStr::new(&leaf);
    let private = format!(
        ".ml-exp-prune-{}",
        ml_exp_core::slurm::helper::sha256_bytes(record.path.as_bytes())
            .trim_start_matches("sha256:")
    );
    let tmp = OsStr::new(&private);
    let inode = match (dir.regular_identity(name)?, dir.regular_identity(tmp)?) {
        (None, None) => return Ok(0),
        (Some(_), Some(_)) => return Err(invalid()),
        (None, Some(inode)) => inode,
        (Some(inode), None) => {
            if !matches_record(&dir, &leaf, record)? {
                return Err(invalid());
            }
            dir.publish_regular_as(name, tmp)?;
            inode
        }
    };
    if dir.regular_identity(tmp)? != Some(inode)
        || !matches_record(&dir, &private, record)?
        || dir.regular_identity(tmp)? != Some(inode)
    {
        dir.publish_regular_as(tmp, name)?;
        return Err(invalid());
    }
    dir.remove_staged_regular(tmp)?;
    Ok(record.bytes)
}

type Inventory = BTreeMap<String, Vec<FileRecord>>;

// At terminal cleanup, require an archived copy of every non-cache file,
// including mutable companions and staged snapshots. Refuse unknown files,
// symlinks, partial writes, unreadable paths and changing generations.
fn covered(
    dir: &Directory,
    prefix: &str,
    pattern: &str,
    files: &Inventory,
    budget: &mut usize,
) -> io::Result<bool> {
    if prefix.matches('/').count() > 96 {
        return Err(invalid());
    }
    for name in dir.entry_names_limited(*budget)? {
        *budget = budget.checked_sub(1).ok_or_else(invalid)?;
        let leaf = name.to_str().ok_or_else(invalid)?;
        let path = format!("{prefix}{leaf}");
        match dir.entry_type(&name)? {
            Some(EntryType::Directory) => {
                if !covered(
                    &dir.child(&name, false)?,
                    &format!("{path}/"),
                    pattern,
                    files,
                    budget,
                )? {
                    return Ok(false);
                }
            }
            Some(EntryType::Regular) => {
                if path.starts_with("cache/")
                    && !primary(pattern, &path)
                    && !files.contains_key(&path)
                {
                    continue;
                }
                let Some(versions) = files.get(&path) else {
                    return Ok(false);
                };
                let mut found = false;
                for record in versions {
                    if matches_record(dir, leaf, record)? {
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Ok(false);
                }
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

pub(super) fn execute(request: &Reclaim) -> io::Result<SyncResult> {
    let plan = &request.plan;
    plan.validate().map_err(|_| invalid())?;
    checkpoints::validate_glob(&request.pattern).map_err(|_| invalid())?;
    if plan.selection != Selection::State || request.archives.is_empty() {
        return Err(invalid());
    }
    let binding = plan.config.binding().map_err(|_| invalid())?;
    let worker = Directory::open(&plan.config.attempt_root, false)?;
    let launch = worker.read_regular(
        OsStr::new("launch-manifest.json"),
        ml_exp_core::launch::MAX_BYTES as u64,
    )?;
    ml_exp_core::launch::verify_binding(&launch, &binding).map_err(|_| invalid())?;
    let mut files = Inventory::new();
    let mut generations = BTreeMap::new();
    for (doc, receipt) in &request.archives {
        receipt.validate(doc).map_err(|_| invalid())?;
        let (context, manifest) =
            checkpoints::validate_document(doc, None, Some(&receipt.checkpoint_id))
                .map_err(|_| invalid())?;
        if context.project != binding.identity.project
            || context.run_id != binding.identity.run_id
            || context.attempt_id != binding.identity.attempt_id
            || Path::new(&context.state_root) != plan.state_root()
            || doc["status"] != "REGISTERED"
        {
            return Err(invalid());
        }
        for file in &manifest.files {
            files
                .entry(file.path.clone())
                .or_default()
                .push(file.clone());
            files
                .entry(format!(
                    "{}/{}/{}",
                    checkpoints::STAGING_DIRECTORY,
                    manifest.generation,
                    file.path
                ))
                .or_default()
                .push(file.clone());
        }
        if generations
            .insert(manifest.step, (&receipt.checkpoint_id, manifest.files))
            .is_some()
        {
            return Err(invalid());
        }
    }
    let mut removed_bytes = 0u64;
    match &request.operation {
        ReclaimOperation::Prune(ids) => {
            let root = Directory::open(&plan.state_root(), false)?;
            let mut selected = BTreeSet::new();
            for (id, records) in generations.values().rev().skip(2) {
                if ids.contains(*id) {
                    let mut any = false;
                    for file in records
                        .iter()
                        .filter(|f| primary(&request.pattern, &f.path))
                    {
                        if files[&file.path].len() != 1 {
                            return Err(invalid());
                        }
                        selected.insert(file.path.as_str());
                        any = true;
                    }
                    if !any {
                        return Err(invalid());
                    }
                }
            }
            if ids.is_empty()
                || ids.iter().any(|id| {
                    !generations
                        .values()
                        .rev()
                        .skip(2)
                        .any(|(key, _)| *key == id)
                })
            {
                return Err(invalid());
            }
            for path in selected {
                removed_bytes = removed_bytes.saturating_add(prune(&root, &files[path][0])?);
            }
        }
        ReclaimOperation::PurgeState => {
            let protected = std::cell::Cell::new(false);
            let check = |root: &Directory| {
                if !covered(root, "", &request.pattern, &files, &mut 100_000)? {
                    protected.set(true);
                    return Err(invalid());
                }
                Ok(())
            };
            let result = maintenance::run_checked(plan, Some(&check));
            if protected.get() {
                return Ok(SyncResult::Protected);
            }
            result?;
        }
    }
    Ok(SyncResult::Reclaimed {
        request_id: plan.request_id.clone(),
        removed_bytes,
    })
}

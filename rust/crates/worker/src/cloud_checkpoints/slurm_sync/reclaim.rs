//! Scoped Slurm reclamation. No path supplied by a client is an unlink target.
//! A generation must have its own validated archive receipt and an exact hash.
use crate::{
    checkpoint_scanner::{glob_matches, matches_record},
    maintenance,
};
use ml_exp_core::{
    checkpoints::{self, Context, FileRecord, archive::Receipt},
    maintenance::Selection,
    slurm::staging::{Reclaim, ReclaimOperation, SyncResult},
};
use ml_exp_io::directory::{Directory, EntryType};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    io,
    path::Path,
};

pub(super) fn invalid() -> io::Error {
    io::Error::other("Slurm state inventory or archive binding changed")
}

pub(super) fn primary(pattern: &str, path: &str) -> bool {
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

pub(super) type Inventory = BTreeMap<String, Vec<FileRecord>>;
/// The checkpoint id and the files of each generation, by step.
type Generations = BTreeMap<u64, (String, Vec<FileRecord>)>;

/// Every path that the archives cover, staged copies included.
pub(super) fn inventory(
    archives: &[(Value, Receipt)],
    admitted: impl Fn(&Context) -> bool,
) -> io::Result<(Inventory, Generations)> {
    let mut files = Inventory::new();
    let mut generations = Generations::new();
    for (doc, receipt) in archives {
        receipt.validate(doc).map_err(|_| invalid())?;
        let (context, manifest) =
            checkpoints::validate_document(doc, None, Some(&receipt.checkpoint_id))
                .map_err(|_| invalid())?;
        if !admitted(&context) || doc["status"] != "REGISTERED" {
            return Err(invalid());
        }
        for file in &manifest.files {
            let staged = format!(
                "{}/{}/{}",
                checkpoints::STAGING_DIRECTORY,
                manifest.generation,
                file.path
            );
            for path in [file.path.clone(), staged] {
                files.entry(path).or_default().push(file.clone());
            }
        }
        if generations
            .insert(
                manifest.step,
                (receipt.checkpoint_id.clone(), manifest.files),
            )
            .is_some()
        {
            return Err(invalid());
        }
    }
    Ok((files, generations))
}

/// Shows `visit` the directory, the name and the path of every regular file that a removal
/// may not take without a copy. False as soon as it refuses one, or for any other entry.
/// A link in the cache goes like a file there, and what it points to stays.
pub(super) fn walk(
    dir: &Directory,
    prefix: &str,
    (pattern, files): (&str, &Inventory),
    budget: &mut usize,
    visit: &mut dyn FnMut(&Directory, &str, &str) -> io::Result<bool>,
) -> io::Result<bool> {
    if prefix.matches('/').count() > 96 {
        return Err(invalid());
    }
    for name in dir.entry_names_limited(*budget)? {
        *budget = budget.checked_sub(1).ok_or_else(invalid)?;
        let leaf = name.to_str().ok_or_else(invalid)?;
        let path = format!("{prefix}{leaf}");
        let go_on = match dir.entry_type(&name)? {
            Some(EntryType::Directory) => walk(
                &dir.child(&name, false)?,
                &format!("{path}/"),
                (pattern, files),
                budget,
                visit,
            )?,
            Some(EntryType::Regular | EntryType::SymbolicLink)
                if disposable(pattern, &path, files) =>
            {
                true
            }
            Some(EntryType::Regular) => visit(dir, leaf, &path)?,
            _ => false,
        };
        if !go_on {
            return Ok(false);
        }
    }
    Ok(true)
}

/// What a removal may take without a copy: the cache, and the snapshots that the scanner
/// made for a generation whose weights the trainer deleted before their copy.
fn disposable(pattern: &str, path: &str, files: &Inventory) -> bool {
    let original = match path.split_once('/') {
        Some(("cache", _)) => path,
        Some((checkpoints::STAGING_DIRECTORY, staged)) => match staged.split_once('/') {
            Some((_, original)) => original,
            None => return false,
        },
        _ => return false,
    };
    !primary(pattern, original) && !files.contains_key(path)
}

// At terminal cleanup, require an archived copy of every non-cache file,
// including mutable companions and staged snapshots. Refuse unknown files,
// symlinks, partial writes, unreadable paths and changing generations.
fn covered(root: &Directory, pattern: &str, files: &Inventory) -> io::Result<bool> {
    walk(
        root,
        "",
        (pattern, files),
        &mut 100_000,
        &mut |dir, leaf, path| {
            for record in files.get(path).into_iter().flatten() {
                if matches_record(dir, leaf, record)? {
                    return Ok(true);
                }
            }
            Ok(false)
        },
    )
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
    let (files, generations) = inventory(&request.archives, |context| {
        context.project == binding.identity.project
            && context.run_id == binding.identity.run_id
            && context.attempt_id == binding.identity.attempt_id
            && Path::new(&context.state_root) == plan.state_root()
    })?;
    let mut removed_bytes = 0u64;
    match &request.operation {
        ReclaimOperation::Prune(ids) => {
            let root = Directory::open(&plan.state_root(), false)?;
            let mut selected = BTreeSet::new();
            for (id, records) in generations.values().rev().skip(2) {
                if ids.contains(id) {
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
                || ids
                    .iter()
                    .any(|id| !generations.values().rev().skip(2).any(|(key, _)| key == id))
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
                if !covered(root, &request.pattern, &files)? {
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

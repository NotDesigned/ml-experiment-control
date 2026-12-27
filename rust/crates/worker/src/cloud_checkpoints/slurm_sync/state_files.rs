//! Names what a removal of state/ would find outside every archive.
use super::reclaim::{disposable, invalid, inventory, primary, walk};
use crate::checkpoint_scanner::{HashOutcome, hash_stable_file, matches_record};
use ml_exp_core::{
    checkpoints,
    slurm::staging::{STATE_FILES_BYTES, STATE_FILES_LIMIT, StateFiles, SyncResult},
};
use ml_exp_io::directory::Directory;
use serde_json::json;
use std::{io, path::Path};

pub(super) fn list(request: &StateFiles) -> io::Result<SyncResult> {
    checkpoints::validate_glob(&request.pattern).map_err(|_| invalid())?;
    let (files, generations) = inventory(&request.archives, |context| {
        context.state_root == request.state_root
    })?;
    let root = match Directory::open(Path::new(&request.state_root), false) {
        // An earlier removal finished and its answer was lost.
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(SyncResult::Idle),
        other => other?,
    };
    let mut found = Vec::new();
    let mut total = 0u64;
    let complete = walk(&root, "", &mut 100_000, &mut |dir, leaf, path| {
        if disposable(&request.pattern, path, &files) {
            return Ok(true);
        }
        let known = files.get(path).map_or(&[][..], Vec::as_slice);
        if primary(&request.pattern, path) {
            // Weights take minutes to hash, and the removal hashes them before it takes
            // them. Weights that nobody registered are not a leftover.
            let bytes = dir.open_regular_read(leaf.as_ref())?.metadata()?.len();
            return Ok(known.iter().any(|record| record.bytes == bytes));
        }
        for record in known {
            if matches_record(dir, leaf, record)? {
                return Ok(true);
            }
        }
        // A program still writes to it.
        let HashOutcome::Stable { bytes, sha256 } = hash_stable_file(dir, leaf)? else {
            return Ok(false);
        };
        total = total.saturating_add(bytes);
        found.push(json!({"path":path,"bytes":bytes,"sha256":sha256}));
        Ok(found.len() <= STATE_FILES_LIMIT && total <= STATE_FILES_BYTES)
    })?;
    if !complete {
        return Ok(SyncResult::Protected);
    }
    if found.is_empty() {
        return Ok(SyncResult::Idle);
    }
    let step = generations.keys().next_back().map_or(1, |step| step + 1);
    let ready = json!({"step":step,"files":found});
    // A hidden name, for example, has no place in a manifest.
    Ok(match checkpoints::manifest(&ready) {
        Ok(_) => SyncResult::Ready(ready),
        Err(_) => SyncResult::Protected,
    })
}

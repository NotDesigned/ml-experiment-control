//! Register what the scan beside training did not reach.
use super::*;
use crate::{
    checkpoint_scanner::Scanner,
    cloud_exchange::{self, Transport},
};

/// After the end of the Run was delivered, name every other checkpoint that waits, one per
/// ready marker. An upload beside training can take longer than the time between two saves,
/// so more than one can be left. What stays unregistered keeps `state/` from the purge.
pub fn register_rest(package: &Package, scanner: &mut Scanner, cancelled: &AtomicBool) {
    let outcome = cloud_exchange::Https::new().and_then(|transport| {
        register_rest_over(
            package,
            scanner,
            &transport,
            || registered(package),
            cancelled,
        )
    });
    match outcome {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("ML_EXPD_CHECKPOINT_SCAN=INCOMPLETE; retained on backend storage")
        }
        Err(error) => {
            eprintln!("ML_EXPD_CHECKPOINT_SCAN=DEFERRED; retained on backend storage: {error}")
        }
    }
}

pub(crate) fn register_rest_over(
    package: &Package,
    scanner: &mut Scanner,
    transport: &impl Transport,
    registered: impl FnOnce() -> Result<(Vec<FileRecord>, u64)>,
    cancelled: &AtomicBool,
) -> Result<bool> {
    let Some(context) = &package.checkpoint_context else {
        return Ok(true);
    };
    if scanner.needs_registered() {
        let (files, highest_step) = registered()?;
        scanner.know_registered(files, highest_step);
    }
    while scanner.may_find_more() {
        if !cloud_exchange::report_checkpoints(package, transport, cancelled)? {
            return Ok(false);
        }
        scanner.free(|| cloud_exchange::marker(package));
        let glob = package.checkpoint_glob.as_deref();
        if !scanner.poll(Path::new(&context.state_root), glob, true) {
            break;
        }
    }
    // The last scan can have changed what storage says without a new marker.
    let reported = cloud_exchange::report_checkpoints(package, transport, cancelled)?;
    Ok(reported && scanner.is_complete())
}

/// The files of this Attempt's registered checkpoints, and the highest step.
fn registered(package: &Package) -> Result<(Vec<FileRecord>, u64)> {
    let http = client()?;
    let listed = send(&http, package, Operation::List)?;
    let mut files = Vec::new();
    let mut highest_step = 0;
    for row in listed["checkpoints"].as_array().ok_or(Error::Binding)? {
        let id = row["checkpoint_id"].as_str().ok_or(Error::Binding)?;
        let document = send(
            &http,
            package,
            Operation::Document {
                checkpoint_id: id.to_owned(),
            },
        )?;
        let (_, manifest) = checkpoints::validate_document(
            &document,
            package.checkpoint_context.as_ref(),
            Some(id),
        )
        .map_err(|_| Error::Binding)?;
        highest_step = highest_step.max(manifest.step);
        files.extend(manifest.files);
    }
    Ok((files, highest_step))
}

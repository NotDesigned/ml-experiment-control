//! Syncs that an earlier process of this server left running.
use super::*;
use crate::backends::cloud::service::Service;
use time::format_description::well_known::Rfc3339;

/// The job of an older sync ended long ago, as did its signed addresses. Only its record is
/// corrected.
const ACTED_ON: time::Duration = time::Duration::hours(24);

/// One thread drives a sync, and it ends with its process. Call this before the server
/// answers requests: a sync that runs then is an earlier process's. The returned thread ends
/// when each upload is stopped, its staging copy is deleted and its record says FAILED.
pub fn settle_interrupted_syncs(cloud: Arc<Service>) -> Option<std::thread::JoinHandle<()>> {
    let slots = cloud.slots_dir();
    let running: Vec<SyncStatus> = slots
        .entry_names()
        .ok()?
        .into_iter()
        .filter(|name| {
            name.to_str()
                .is_some_and(|name| name.starts_with("data-sync-") && name.ends_with(".json"))
        })
        .filter_map(|name| slots.read_regular(&name, 256 * 1024).ok())
        .filter_map(|raw| serde_json::from_slice(&raw).ok())
        .filter(|status: &SyncStatus| status.state == "RUNNING")
        .collect();
    if running.is_empty() {
        return None;
    }
    std::thread::Builder::new()
        .name("interrupted-syncs".into())
        .spawn(move || {
            for status in running {
                settle(&cloud, status);
            }
        })
        .ok()
}

fn settle(cloud: &Service, mut status: SyncStatus) {
    let age = time::OffsetDateTime::parse(&status.updated_at, &Rfc3339)
        .map(|at| time::OffsetDateTime::now_utc() - at);
    if age.is_ok_and(|age| age < ACTED_ON) {
        // An upload from Slurm ended with the SSH connection of that process.
        if status.phase == "STAGING_TO_OSS" && cloud.accepts(&status.from_executor) {
            let stopped = cloud.stop_data_sync_upload(&status.from_executor, &status.sync_id);
            if let Err(error) = stopped {
                eprintln!(
                    "data sync {}: its upload was not stopped: {}",
                    status.sync_id, error.code
                );
            }
        }
        delete_staging(cloud.objects_store(), &status.sync_id);
    }
    // Last, so that another restart before this point finds the sync again.
    status.state = "FAILED".into();
    status.phase = "INTERRUPTED".into();
    status.detail =
        Some("the server restarted during this sync; run the same command again".into());
    status.updated_at = now_rfc3339();
    save_sync_status(cloud.slots_dir(), &status);
}

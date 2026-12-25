//! What must hold before an Action is claimed, and what one long execution locks.
//! After the claim a missing answer can only be recorded as uncertain, for ever.
use super::*;
use crate::backends::slurm::{CallOutcome, Uncertainty, call};

/// Whether the submission runs the Run's own script on the gateway before `sbatch`.
pub(super) fn prepares_data(prepared: &Prepared) -> bool {
    prepared
        .request
        .prepared_content()
        .and_then(|(manifest, _)| serde_json::from_str::<Value>(manifest).ok())
        .is_some_and(|document| document.get("data_preparation").is_some())
}

impl Service {
    /// Ask before the claim what would otherwise fail after it: whether a host without a
    /// queue has the devices, and whether the gateway helper answers and is not busy.
    pub(super) fn check_ready(
        &self,
        backend: &Backend,
        prepared: &Prepared,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        if backend.profile.kind.is_baremetal() {
            let seen = self.capacity(&backend.profile.target.backend_id, true, now)?;
            if seen["status"] != "OBSERVED" {
                return Err(Error::Busy);
            }
            let free = seen["data"]["resources"]["gpus"]["unallocated"].as_u64();
            let wanted = prepared.plan["preflight_summary"]["resources"]["gpus"].as_u64();
            if free.zip(wanted).is_some_and(|(free, wanted)| free < wanted) {
                return Err(Error::CapacityFull);
            }
        }
        let inspect = helper::Request::inspect(prepared.request.intent().clone())
            .map_err(why!(Error::Authority))?;
        match call(&backend.ssh, &inspect, cancelled).map_err(why!(Error::Authority))? {
            CallOutcome::Receipt { .. }
            | CallOutcome::Uncertain {
                reason: Uncertainty::Remote { .. },
                ..
            } => Ok(()),
            CallOutcome::Uncertain { .. } => Err(Error::Busy),
        }
    }

    fn script_name(action: &str) -> String {
        format!(".script-{action}.lock")
    }

    pub(super) fn script_lock(&self, action: &str) -> Result<FileLock> {
        self.directory
            .lock(
                OsStr::new(&Self::script_name(action)),
                LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .map_err(why_lock!(Error::Busy, Error::Authority))
    }

    /// Busy while the script of this Action runs. The caller holds the service lock, so no
    /// script can start before it is done.
    pub(super) fn idle_script(&self, action: &str) -> Result<Option<FileLock>> {
        let name = Self::script_name(action);
        if !self
            .directory
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            return Ok(None);
        }
        self.script_lock(action).map(Some)
    }
}

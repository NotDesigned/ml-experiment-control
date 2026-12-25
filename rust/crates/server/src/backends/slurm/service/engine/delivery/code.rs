//! Deliver the frozen code of an Attempt.
use super::*;

impl Service {
    pub(super) fn code_state(
        &self,
        backend: &Backend,
        frozen: &Frozen,
        cancelled: &AtomicBool,
    ) -> Result<bool> {
        let tail = delivery::receive_code(frozen, true).map_err(why!(Error::Configuration))?;
        let answer = self.gateway(backend, tail, Input::Null, CHECK, cancelled)?;
        match (answer.succeeded, code_answer(&answer.stdout)) {
            (true, Some(delivery::CODE_READY)) => Ok(true),
            (true, Some(delivery::CODE_ABSENT)) => Ok(false),
            // The Run's worker ran and refused the copy that is there.
            (false, Some(delivery::CODE_REFUSED)) => Err(Error::DeliveryRefused),
            _ => Err(Error::DeliveryUnavailable),
        }
    }

    /// The Run's code on shared storage: checked first, and sent only when absent. The
    /// gateway proves every file and the whole tree before it publishes the listing.
    pub(super) fn ensure_code(
        &self,
        backend: &Backend,
        project: &str,
        frozen: &Frozen,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let code = frozen.code_source_id.as_deref().ok_or(Error::Authority)?;
        if self.code_state(backend, frozen, cancelled)? {
            return Ok(());
        }
        let manifest = self
            .sources
            .code_manifest(project, code)
            .map_err(why!(Error::Authority))?;
        let listing = serde_json::to_vec(&manifest).map_err(why!(Error::Configuration))?;
        let size = u32::try_from(listing.len()).map_err(why!(Error::Configuration))?;
        // Spooled to an unnamed file, so that 64 MiB of code is never held in memory.
        let mut file = tempfile::tempfile().map_err(why!(Error::DeliveryUnavailable))?;
        file.write_all(&size.to_be_bytes())
            .map_err(why!(Error::DeliveryUnavailable))?;
        file.write_all(&listing)
            .map_err(why!(Error::DeliveryUnavailable))?;
        self.sources
            .code_content(project, code)
            .map_err(why!(Error::Authority))?
            .each_chunk(|chunk| file.write_all(&chunk))
            .map_err(why!(Error::DeliveryUnavailable))?;
        file.flush().map_err(why!(Error::DeliveryUnavailable))?;
        let length = file
            .stream_position()
            .map_err(why!(Error::DeliveryUnavailable))?;
        let tail = delivery::receive_code(frozen, false).map_err(why!(Error::Configuration))?;
        let answer = self.gateway(
            backend,
            tail,
            Input::File {
                file: &file,
                length,
            },
            TRANSFER,
            cancelled,
        )?;
        match (answer.succeeded, code_answer(&answer.stdout)) {
            (true, Some(delivery::CODE_READY | delivery::CODE_REUSED)) => Ok(()),
            (false, Some(delivery::CODE_REFUSED)) => Err(Error::DeliveryRefused),
            _ => Err(Error::DeliveryUnavailable),
        }
    }

    pub(super) fn delivery_slot(prepared: &Prepared) -> Result<String> {
        let binding = &prepared.binding;
        Ok(format!(
            "{}.delivery.json",
            native::attempt_slot(&binding.project, &binding.run_id, &binding.attempt_id)?
        ))
    }

    pub(in super::super) fn delivery_failure(
        &self,
        prepared: &Prepared,
    ) -> Option<DeliveryFailure> {
        let slot = Self::delivery_slot(prepared).ok()?;
        let name = OsStr::new(&slot);
        let identity = self.slots.regular_identity(name).ok()??;
        if !identity.is_private_for(effective_uid()) || identity.mode & 0o077 != 0 {
            return None;
        }
        let bytes = self.slots.read_regular(name, 512).ok()?;
        decode_failure(&bytes, &slot, prepared.plan["action_id"].as_str()?)
    }

    // Called under the backend delivery lock. Diagnostic I/O cannot authorize,
    // prevent or replay a submission, or replace the original delivery error.
    pub(in super::super) fn note_delivery(
        &self,
        prepared: &Prepared,
        result: &Result<()>,
    ) -> Result<()> {
        let reason = result.as_ref().err().and_then(failure_of);
        if self.delivery_failure(prepared) == reason {
            return Ok(());
        }
        let binding = &prepared.binding;
        let _guard = self
            .fence
            .existing_observation_guard(&binding.project, &binding.run_id)
            .map_err(why!(Error::Authority))?;
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        let current = self
            .saved_attempt(&binding.project, &binding.run_id, &binding.attempt_id)?
            .ok_or(Error::Authority)?;
        if current.plan["action_id"] != action
            || self.actions.observe(action)?["execution"]["status"] != "PREPARED"
        {
            return Ok(());
        }
        let slot = Self::delivery_slot(prepared)?;
        let bytes =
            serde_json::to_vec(&(&slot, action, reason)).map_err(why!(Error::Configuration))?;
        self.slots
            .replace_regular(OsStr::new(&slot), &bytes)
            .map_err(why!(Error::Uncertain))
    }

    /// Before the one submission of a prepared Attempt. A Run that froze no delivery
    /// works from its image; only the gateway's helper is kept current for it.
    pub(in super::super) fn deliver(
        &self,
        backend: &Backend,
        prepared: &Prepared,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let previous = DELIVERY_DEADLINE
            .with(|cell| cell.replace(Some(Instant::now() + super::delivery_limit(self))));
        let result = (|| {
            self.refresh_helper(backend, cancelled)?;
            let (manifest, _) = prepared
                .request
                .prepared_content()
                .ok_or(Error::Authority)?;
            let document = Value::Object(
                ml_exp_core::json::mapping(manifest.as_bytes()).map_err(why!(Error::Authority))?,
            );
            let Some(frozen) = Frozen::from_document(&document).map_err(why!(Error::Authority))?
            else {
                return Ok(());
            };
            let current = self
                .delivery_offer(backend)
                .and_then(|(settings, worker)| settings.freeze(&worker, None).ok());
            if current.as_ref().is_none_or(|current| {
                current.root != frozen.root || current.worker_sha256 != frozen.worker_sha256
            }) {
                self.ensure_worker(backend, &frozen, false, cancelled)?;
            }
            if frozen.code_source_id.is_some() {
                self.set_phase(
                    prepared.plan["action_id"]
                        .as_str()
                        .ok_or(Error::Authority)?,
                    delivery::DispatchPhase::DeliveringCode,
                );
                self.ensure_code(backend, &prepared.binding.project, &frozen, cancelled)?;
            }
            Ok(())
        })();
        DELIVERY_DEADLINE.with(|cell| cell.set(previous));
        result
    }
}

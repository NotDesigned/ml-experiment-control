//! Accept worker packets and list checkpoints.
use super::*;
use crate::{
    backends::cloud::service::engine::checkpoint_archive::registry_refusal,
    checkpoints::Error as Registry,
};

/// The trainer wrote other weights under a step that is registered. They are only on the
/// backend, so the state must stay there.
const REPLACED: &str = "CHECKPOINT_STEP_REPLACED";

impl Service {
    pub fn receive(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        token: &str,
        packet: &Packet,
        now: &str,
    ) -> cloud::Result<Ack> {
        // Authentication precedes journal creation, packet processing and any write.
        let _lock = self.lock("exchange.receive")?;
        let prepared = self.worker_authority(project, run, attempt, token)?;
        let guard = self
            .fence
            .existing_observation_guard(project, run)
            .map_err(why!(cloud::Error::evidence()))?;
        let package = prepared
            .execution
            .package()
            .map_err(why!(cloud::Error::evidence()))?;
        let package_sha256 = helper::sha256_bytes(&encode(&package)?);
        packet
            .validate(&package.config, &package_sha256)
            .map_err(why!(cloud::Error::evidence()))?;
        // The sealed launch hash labels worker evidence, while the provider
        // handle is independently retained in the scheduler outbox.
        if packet.evidence.job_id
            != package
                .config
                .binding()
                .map_err(why!(cloud::Error::evidence()))?
                .sha256
        {
            return Err(cloud::Error::evidence());
        }
        let previous = self.exchange_saved(&prepared)?;
        let ack = Ack::for_packet(packet).map_err(why!(cloud::Error::evidence()))?;
        if let Some(saved) = &previous {
            if saved.sequence == packet.sequence && saved.packet_sha256 == ack.packet_sha256 {
                return Ok(ack);
            }
            packet
                .evidence
                .follows(&saved.evidence)
                .map_err(why!(cloud::Error::evidence()))?;
        }
        packet
            .follows(
                previous.as_ref().map_or(0, |s| s.sequence),
                previous.as_ref().map(|s| s.packet_sha256.as_str()),
                previous.as_ref().and_then(|s| s.cursor.as_ref()),
                previous.as_ref().is_some_and(|s| s.complete),
            )
            .map_err(why!(cloud::Error::evidence()))?;
        // follows checked the immutable terminal receipt. A failed or partial
        // sample cannot clear a conflict for that stream. Complete samples
        // are checked against the receipt again on read. Keep the wire ACK.
        let mut evidence = packet.evidence.clone();
        if let Some(old) = previous.as_ref().map(|saved| &saved.evidence) {
            if let Some(receipt) = &old.worker.receipt {
                use ml_exp_core::managed::remote::Problem;
                let process = &receipt.process;
                for (next, prior, hash) in [
                    (&mut evidence.stdout, &old.stdout, &process.stdout_sha256),
                    (&mut evidence.stderr, &old.stderr, &process.stderr_sha256),
                ] {
                    if next.problem.is_some()
                        && hash.as_deref().is_some_and(|expected| {
                            super::super::observation::log_mismatch(prior, expected)
                        })
                    {
                        next.problem = Some(Problem::HashMismatch);
                    }
                }
            }
        }
        // Kept once set: a later packet without a problem of its own must not let the purge
        // delete weights that nobody registered.
        let mut checkpoint_error = previous
            .as_ref()
            .and_then(|saved| saved.checkpoint_error.clone())
            .filter(|error| error == REPLACED)
            .or_else(|| packet.checkpoint_error.clone());
        if let Some(document) = &packet.checkpoint {
            let context = self.checkpoint_context(&prepared)?;
            let (_, manifest) =
                ml_exp_core::checkpoints::validate_document(document, Some(&context), None)
                    .map_err(why!(cloud::Error::evidence()))?;
            let registered = self.checkpoint_registry()?.register(
                &context,
                &json!({"step":manifest.step,"files":document["files"]}),
                now,
            );
            // The worker repeats a refused packet for ever, and it carries the end of the
            // Run too. So a checkpoint that cannot be registered never refuses the packet.
            match registered {
                Ok(_) | Err(Registry::Withdrawn) => {}
                Err(Registry::GenerationConflict { same_weights }) => {
                    eprintln!(
                        "worker-exchange: {project}/{run}/{attempt} named step {} again, same weights: {same_weights}",
                        manifest.step
                    );
                    if !same_weights {
                        checkpoint_error = Some(REPLACED.into());
                    }
                }
                Err(error) => return Err(registry_refusal(error)),
            }
        }
        let records = self.exchange_records(&prepared)?;
        let record_guard = records
            .guard(project, run)
            .map_err(why!(cloud::Error::evidence()))?;
        let scope = records
            .scope(&record_guard, attempt)
            .map_err(why!(cloud::Error::evidence()))?;
        let config = records
            .binding(&record_guard)
            .map_err(why!(cloud::Error::evidence()))?
            .ok_or_else(cloud::Error::evidence)?["config"]
            .clone();
        let (mut cursor, mut importer, mut counts, mut complete, prev_out_head, prev_err_head) =
            match previous {
                Some(saved) => (
                    saved.cursor,
                    saved.importer,
                    saved.counts,
                    saved.complete,
                    saved.stdout_head,
                    saved.stderr_head,
                ),
                None => (
                    None,
                    Some(
                        JsonlImporter::new("metrics.jsonl", config)
                            .map_err(why!(cloud::Error::evidence()))?,
                    ),
                    ImportCounts::default(),
                    false,
                    Vec::new(),
                    Vec::new(),
                ),
            };
        if let Some(page) = &packet.history {
            let mut value = importer.take().ok_or_else(cloud::Error::evidence)?;
            // One transaction for the whole page. Each journal transaction costs
            // several fsyncs in rollback-journal mode, and this runs under the cloud
            // lock: a transaction per 4 KiB chunk held it for seconds per packet.
            // Event IDs derive from content, so a crash before the cursor is saved
            // only repeats rows the journal skips.
            let mut events = Vec::new();
            for chunk in page.bytes.chunks(JsonlImporter::INPUT_BOUND) {
                let (next, emission) = value.feed(chunk).map_err(why!(cloud::Error::evidence()))?;
                counts = emission.counts;
                events.extend(emission.events);
                value = next;
            }
            complete = page.complete();
            cursor = Some(page.next.clone());
            importer = if complete {
                let emission = value.finish().map_err(why!(cloud::Error::evidence()))?;
                counts = emission.counts;
                events.extend(emission.events);
                None
            } else {
                Some(value)
            };
            if !events.is_empty() {
                records
                    .append(&record_guard, &scope, &events)
                    .map_err(why!(cloud::Error::evidence()))?;
            }
        }
        let worker = &packet.evidence.worker;
        let phase = if worker.phase == ml_exp_core::managed::evidence::Phase::Finished {
            if complete {
                "METRICS_DRAINED"
            } else {
                "TRAINING_COMPLETED"
            }
        } else if worker.phase == ml_exp_core::managed::evidence::Phase::Prepared {
            if packet
                .inputs
                .iter()
                .any(|p| p.phase == ml_exp_core::input_progress::Phase::Failed)
            {
                "DATA_FAILED"
            } else {
                "PREPARING_DATA"
            }
        } else {
            "TRAINING"
        };
        let status = training_state(worker);
        // No mutable receipt time inside an idempotent event. The accepted
        // server receive time lives separately in the observation envelope.
        let event = ml_exp_core::records::Event {
            event_id: format!("worker.cloud.{}", ack.packet_sha256),
            payload: json!({"kind":"lifecycle","data":{"phase":phase,"state":status,"timestamp":null,"exit_code":worker.receipt.as_ref().and_then(|r|r.process.exit_code)}}),
        };
        records
            .append(&record_guard, &scope, &[event])
            .map_err(why!(cloud::Error::evidence()))?;
        let stdout_head =
            crate::read_model::update_pinned_head(&prev_out_head, &packet.evidence.stdout);
        let stderr_head =
            crate::read_model::update_pinned_head(&prev_err_head, &packet.evidence.stderr);
        let saved = Saved {
            sequence: packet.sequence,
            packet_sha256: ack.packet_sha256.clone(),
            package_sha256,
            observed_at: now.into(),
            evidence,
            cursor,
            importer,
            counts,
            complete,
            inputs: packet.inputs.clone(),
            checkpoint_error,
            stdout_head,
            stderr_head,
        };
        guard
            .require_observed_live(project, run)
            .map_err(why!(cloud::Error::evidence()))?;
        let bytes = encode(&saved)?;
        self.slots
            .replace_regular(OsStr::new(&Self::exchange_name(&prepared)?), &bytes)
            .map_err(why!(cloud::Error {
                code: "WORKER_RECEIPT_UNCERTAIN".into(),
                http_status: None,
                uncertain: true,
            }))?;
        Ok(ack)
    }

    pub fn checkpoints(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        id: Option<&str>,
    ) -> cloud::Result<Value> {
        let prepared = self
            .saved_attempt(project, run, attempt)?
            .ok_or_else(missing)?;
        self.require_live(project, run)?;
        let context = self.checkpoint_context(&prepared)?;
        let store = crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?;
        match id {
            Some(id) => store
                .read(&context, id)
                .map_err(registry_refusal)?
                .ok_or_else(missing),
            None => {
                let rows = store.list_archived(&context).map_err(registry_refusal)?;
                // Each verified object-store copy, by checkpoint. A checkpoint without
                // one is still only on backend storage.
                let archives = rows
                    .iter()
                    .filter_map(|(document, receipt)| {
                        Some((
                            document["checkpoint_id"].as_str()?.to_owned(),
                            json!(receipt.as_ref()?),
                        ))
                    })
                    .collect::<serde_json::Map<_, _>>();
                Ok(json!({
                    "project": project,
                    "run_id": run,
                    "attempt_id": attempt,
                    "checkpoints": rows.into_iter().map(|(document, _)| document).collect::<Vec<_>>(),
                    "archives": archives,
                    "state_purge": self.purge_summary(&prepared)?,
                }))
            }
        }
    }

    /// The Run's checkpoints: those of its current Attempt, or the one checkpoint `id`
    /// of whichever Attempt registered it. The answer names that Attempt.
    pub fn run_checkpoints(
        &self,
        project: &str,
        run: &str,
        id: Option<&str>,
    ) -> cloud::Result<Value> {
        let attempt = match id {
            None => self.current_attempt(project, run)?,
            Some(id) => {
                let mut reference = ml_exp_core::checkpoints::Reference {
                    run_id: run.into(),
                    attempt_id: String::new(),
                    checkpoint_id: id.into(),
                };
                if !crate::checkpoints::resolve(
                    &self.settings.registry_root,
                    project,
                    &mut reference,
                )
                .map_err(why!(cloud::Error::evidence()))?
                {
                    return Err(missing());
                }
                reference.attempt_id
            }
        };
        self.checkpoints(project, run, &attempt, id)
    }
}

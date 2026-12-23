//! Publication state and metric history.
use super::*;

impl Service {
    pub fn tracking_status(&self, project: &str, run: &str) -> cloud::Result<Value> {
        let prepared = self.saved(project, run)?.ok_or_else(missing)?;
        // Status is a read. Only authenticated ingress may create a journal
        // binding, even when status races the very first worker packet.
        let root = self
            .authority(project, run)?
            .child(OsStr::new(run), false)
            .map_err(io)?;
        let manifest = read(&root, "manifest.json")?;
        let expected =
            ml_exp_core::records::native_binding(&manifest, &prepared.execution.binding.run_sha256)
                .map_err(why!(cloud::Error::evidence()))?;
        let route = &expected["route"];
        let empty = || json!({"project":project,"run_id":run,"wandb":route,"scopes":[],"status":"NOT_STARTED","cloud_query_performed":false});
        if !self
            .settings
            .registry_root
            .join("tracking/outbox.sqlite")
            .try_exists()
            .map_err(io)?
        {
            return Ok(empty());
        }
        let records = crate::records::Store::read_only(&self.settings.registry_root);
        let guard = records
            .guard(project, run)
            .map_err(why!(cloud::Error::evidence()))?;
        let Some(binding) = records
            .binding(&guard)
            .map_err(why!(cloud::Error::evidence()))?
        else {
            return Ok(empty());
        };
        if binding != expected {
            return Err(cloud::Error::evidence());
        }
        let mut scopes = records
            .tracking_scopes(&guard)
            .map_err(why!(cloud::Error::evidence()))?;
        for scope in &mut scopes {
            scope["pending"] = json!(
                scope["total"].as_i64().ok_or_else(cloud::Error::evidence)?
                    - scope["confirmed"]
                        .as_i64()
                        .ok_or_else(cloud::Error::evidence)?
            );
            // Post-hoc batches are listed apart from the training journal.
            let id = scope["id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?
                .to_owned();
            let batches = records
                .derived_batches(&guard, &id)
                .map_err(why!(cloud::Error::evidence()))?;
            if !batches.is_empty() {
                scope["derived_batches"] = json!(
                    batches
                        .iter()
                        .map(crate::records::DerivedBatch::document)
                        .collect::<Vec<_>>()
                );
            }
            // Each W&B rebuild keeps the id it replaced, which is never deleted.
            let rebuilds = records
                .wandb_rebuilds(&guard, &id)
                .map_err(why!(cloud::Error::evidence()))?;
            if !rebuilds.is_empty() {
                scope["wandb_rebuilds"] = json!(
                    rebuilds
                        .iter()
                        .map(crate::records::WandbRebuild::document)
                        .collect::<Vec<_>>()
                );
            }
            if route["enabled"] == true {
                scope["url"] = json!(format!(
                    "https://wandb.ai/{}/{}/runs/{}",
                    route["entity"]
                        .as_str()
                        .ok_or_else(cloud::Error::evidence)?,
                    route["project"]
                        .as_str()
                        .ok_or_else(cloud::Error::evidence)?,
                    scope["wandb_id"]
                        .as_str()
                        .ok_or_else(cloud::Error::evidence)?
                ));
            }
        }
        Ok(
            json!({"project":project,"run_id":run,"wandb":route,"scopes":scopes,"source":"local-canonical-journal","cloud_query_performed":false,
            "metric_gap_fill":self.gap_document(&prepared)?}),
        )
    }

    pub fn history(&self, action: &str) -> cloud::Result<Value> {
        let prepared = self.load(action)?;
        let saved = self.exchange_saved(&prepared)?;
        let gap = self.gap_saved(&prepared)?;
        let mut view = json!({"submission_id":action,"status":if saved.as_ref().is_some_and(|s|s.complete){"COMPLETE"}else{"PARTIAL"},
            "received_bytes":saved.as_ref().and_then(|s|s.cursor.as_ref()).map_or(0,|c|c.offset_bytes),"records":saved.as_ref().map_or(0,|s|s.counts.records),
            "invalid_lines":saved.as_ref().map_or(0,|s|s.counts.invalid_lines),"scheduler_mutation_performed":false,"source":"native-shared-metric-history",
            "transport":"native-cloud-exchange","received_at":saved.as_ref().map(|s|&s.observed_at),"diagnostic":if saved.is_none(){json!("AWAITING_WORKER_EXCHANGE")}else{Value::Null}});
        // The rest of the file came from the result archive: the history is whole.
        if let Some(gap) = &gap {
            if gap.status == "FILLED" {
                let (records, invalid) = (view["records"].as_u64(), view["invalid_lines"].as_u64());
                view["status"] = json!("COMPLETE");
                view["received_bytes"] = json!(gap.to_bytes);
                view["records"] = json!(records.unwrap_or(0) + gap.records);
                view["invalid_lines"] = json!(invalid.unwrap_or(0) + gap.invalid_lines);
            }
            view["metric_gap_fill"] = json!(gap);
        }
        Ok(view)
    }

    pub fn latest_registered_checkpoint(&self, action: &str) -> cloud::Result<Value> {
        let prepared = self.load(action)?;
        let context = self.checkpoint_context(&prepared)?;
        let mut values = crate::checkpoints::Store::open_existing(&self.settings.registry_root)
            .map_err(why!(cloud::Error::evidence()))?
            .list(&context)
            .map_err(why!(cloud::Error::evidence()))?;
        values.sort_by_key(|v| v["step"].as_u64());
        let checkpoint = values.pop().ok_or_else(missing)?;
        if values
            .last()
            .is_some_and(|v| v["step"] == checkpoint["step"])
        {
            return Err(cloud::Error::evidence());
        }
        Ok(
            json!({"submission_id":action,"checkpoint":checkpoint,"scheduler_mutation_performed":false,"source":"accepted-cloud-worker-checkpoint","remote_refresh_performed":false}),
        )
    }
}

impl crate::tracking::Source for Service {
    fn publisher_leader(&self) -> Result<FileLock, crate::tracking::Error> {
        self.directory
            .lock(
                OsStr::new(".publisher.lock"),
                LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .map_err(why_lock!(crate::tracking::Error::Storage))
    }
    fn publisher_store(&self) -> Result<crate::records::Store, crate::tracking::Error> {
        crate::records::Store::open(&self.settings.registry_root, &self.workspace)
            .map_err(why!(crate::tracking::Error::Storage))
    }
    fn tracking_journal(
        &self,
        project: &str,
        run: &str,
    ) -> Result<crate::records::Store, crate::tracking::Error> {
        let prepared = self
            .saved(project, run)
            .map_err(why!(crate::tracking::Error::Identity))?
            .ok_or(crate::tracking::Error::Identity)?;
        self.exchange_records(&prepared)
            .map_err(why!(crate::tracking::Error::Identity))
    }
    /// The scheduler outbox's last provider observation, only where it proves the job
    /// is over.
    /// Nothing is fetched: the observer and client refreshes keep it current.
    fn provider_terminal(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
    ) -> Result<Option<String>, crate::tracking::Error> {
        let Some(prepared) = self
            .saved_attempt(project, run, attempt)
            .map_err(why!(crate::tracking::Error::Identity))?
        else {
            return Ok(None);
        };
        let Some(state) = self
            .outbox
            .optional_status(&prepared.execution.job)
            .map_err(why!(crate::tracking::Error::Storage))?
        else {
            return Ok(None);
        };
        Ok(super::super::sync_jobs::proven_terminal(&state)
            .map_err(why!(crate::tracking::Error::Storage))?
            .and_then(|_| state["observation"]["state"].as_str().map(Into::into)))
    }
}

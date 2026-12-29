//! Publication state and metric history.
use super::super::metric_gap::Filled;
use super::*;

/// Read-only totals. Keep the live importer and its cursor unchanged.
pub(in super::super) struct MetricHistory {
    pub complete: bool,
    pub counts: ImportCounts,
    received_bytes: u64,
    gap: Option<Filled>,
}

impl MetricHistory {
    fn merge(
        mut complete: bool,
        mut counts: ImportCounts,
        mut received_bytes: u64,
        gap: Option<Filled>,
    ) -> cloud::Result<Self> {
        // A later live page must never be counted again as archived output.
        if let Some(fill) = gap.as_ref().filter(|fill| {
            !complete
                && fill.status == "FILLED"
                && fill.from_bytes == received_bytes
                && fill.to_bytes > received_bytes
        }) {
            counts.records = counts
                .records
                .checked_add(fill.records)
                .ok_or_else(cloud::Error::evidence)?;
            counts.invalid_lines = counts
                .invalid_lines
                .checked_add(fill.invalid_lines)
                .ok_or_else(cloud::Error::evidence)?;
            complete = true;
            received_bytes = fill.to_bytes;
        }
        Ok(Self {
            complete,
            counts,
            received_bytes,
            gap,
        })
    }
}

#[test]
fn archive_suffix_counts_include_bad_lines_and_only_extend_the_matching_prefix() {
    let prefix = ImportCounts {
        records: 2,
        invalid_lines: 1,
    };
    let before = MetricHistory::merge(false, prefix.clone(), 80, None).unwrap();
    assert!(!before.complete);
    let fill = |status: &str, invalid: u64| -> Filled {
        serde_json::from_value(json!({
            "contract":"native-metric-gap-fill.v1","status":status,
            "archive_sha256":"a".repeat(64),"from_bytes":80,"to_bytes":200,
            "records":3,"invalid_lines":invalid,"at":"2025-01-01T00:00:00Z",
            "diagnostic":(status == "REFUSED").then_some("METRICS_PREFIX_MISMATCH")
        }))
        .unwrap()
    };
    let merged = MetricHistory::merge(false, prefix.clone(), 80, Some(fill("FILLED", 2))).unwrap();
    assert!(merged.complete);
    assert_eq!(merged.received_bytes, 200);
    assert_eq!(merged.counts.records, 5);
    assert_eq!(merged.counts.invalid_lines, 3);
    // A silent live stream may have no records at all before the archive.
    for corrupt in [false, true] {
        let importer = JsonlImporter::new("metrics.jsonl", json!({})).unwrap();
        let mut suffix = br#"{"name":"loss","unit":"u","step":1,"value":1}
"#
        .to_vec();
        if corrupt {
            suffix.extend_from_slice(b"{\n");
        }
        let (importer, _) = importer.feed(&suffix).unwrap();
        let counts = importer.finish().unwrap().counts;
        let mut archive = fill("FILLED", counts.invalid_lines);
        archive.records = counts.records;
        archive.to_bytes = 80 + suffix.len() as u64;
        let history =
            MetricHistory::merge(false, ImportCounts::default(), 80, Some(archive)).unwrap();
        assert!(history.complete);
        assert_eq!(history.counts.records, 1);
        assert_eq!(history.counts.invalid_lines, u64::from(corrupt));
    }
    for (status, offset) in [("REFUSED", 80), ("FILLED", 120)] {
        let partial =
            MetricHistory::merge(false, prefix.clone(), offset, Some(fill(status, 0))).unwrap();
        assert!(!partial.complete);
        assert_eq!(partial.counts, prefix);
    }
}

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

    pub(in super::super) fn observed_history(
        &self,
        prepared: &Prepared,
    ) -> cloud::Result<(Option<Saved>, MetricHistory)> {
        let saved = self.exchange_saved(prepared)?;
        let stream = saved.as_ref();
        let history = MetricHistory::merge(
            stream.is_some_and(|s| s.complete),
            stream.map(|s| s.counts.clone()).unwrap_or_default(),
            stream
                .and_then(|s| s.cursor.as_ref())
                .map_or(0, |c| c.offset_bytes),
            if stream.is_some() {
                self.gap_saved(prepared)?
            } else {
                None
            },
        )?;
        Ok((saved, history))
    }

    pub fn history(&self, action: &str) -> cloud::Result<Value> {
        let prepared = self.load(action)?;
        let (saved, history) = self.observed_history(&prepared)?;
        let mut view = json!({"submission_id":action,"status":if history.complete {"COMPLETE"}else{"PARTIAL"},
            "received_bytes":history.received_bytes,"records":history.counts.records,
            "invalid_lines":history.counts.invalid_lines,"scheduler_mutation_performed":false,"source":"native-shared-metric-history",
            "transport":"native-cloud-exchange","received_at":saved.as_ref().map(|s|&s.observed_at),"diagnostic":if saved.is_none(){json!("AWAITING_WORKER_EXCHANGE")}else{Value::Null}});
        if let Some(gap) = history.gap {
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

impl Service {
    pub(crate) fn publisher_leader(&self) -> Result<FileLock, crate::tracking::Error> {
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
    pub(crate) fn tracking_journal(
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
    pub(crate) fn provider_terminal(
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

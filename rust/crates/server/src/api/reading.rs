//! Answer bounded read queries.
use super::*;

impl Api {
    pub fn query(&self, query: Query, now_unix: f64) -> Result<Value, Error> {
        validate_id(&query.project).map_err(|_| invalid_query())?;
        validate_observation_id(&query.run).map_err(|_| invalid_query())?;
        if !now_unix.is_finite() {
            return Err(error(
                503,
                "CLOCK_UNAVAILABLE",
                "observation clock is unavailable",
            ));
        }
        self.ensure_active(&query.project)?;
        // Acquire the existing deletion guard before looking for physical
        // manifests, so a removed-but-tombstoned Run cannot appear unsubmitted.
        let guard = self
            .fence
            .existing_observation_guard(&query.project, &query.run)
            .map_err(why!({
                error(
                    409,
                    "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                    "Run is unavailable or deleted",
                )
            }))?;
        let reference = self.locate_run(&query.project, &query.run)?;
        let mut snapshot: Snapshot = match &query.view {
            View::Run | View::Attempts => self.store.snapshot(&reference)?,
            View::Show { attempt }
            | View::Logs { attempt, .. }
            | View::Metrics { attempt, .. }
            | View::Collection { attempt } => self.store.snapshot_attempt(&reference, attempt)?,
        };
        if let Some(service) = &self.submissions {
            service.apply_observation(&mut snapshot)?;
            service.apply_artifacts(&mut snapshot)?;
        }
        if let Some(cloud) = &self.cloud {
            cloud.apply_observation(&mut snapshot)?;
        }
        let kind = RunKind::of(&snapshot.run.metadata);
        let status_attempt = match &query.view {
            View::Run => snapshot.current_attempt_id.clone(),
            View::Show { attempt } | View::Collection { attempt } => Some(attempt.clone()),
            _ => None,
        };
        let mut value = match query.view {
            View::Run => {
                let attempt = snapshot.current_attempt_id.as_deref();
                // Status needs only the latest point. A history beyond the read
                // budget degrades to that point instead of failing the whole view.
                let (records, complete) = match self.live_metrics(&snapshot, attempt) {
                    Ok(records) => (records, true),
                    Err(error) if error.code == "METRIC_HISTORY_LIMIT" => {
                        let records = match attempt {
                            Some(id)
                                if ["native_cloud", "native_creation"].iter().any(|key| {
                                    snapshot
                                        .run
                                        .metadata
                                        .get(*key)
                                        .is_some_and(|v| v["periodic_eval"] == true)
                                }) =>
                            {
                                self.periodic_window(&snapshot, id)?
                            }
                            _ => self.latest_live_metric(&snapshot, attempt)?,
                        };
                        (records, false)
                    }
                    Err(error) => return Err(error),
                };
                let value = read_model::run_detail(
                    &snapshot,
                    now_unix,
                    attempt.map(|attempt_id| LiveMetrics {
                        attempt_id,
                        records: &records,
                        complete,
                    }),
                )?;
                let mut view =
                    self.native_view(value, kind, &query.project, &query.run, None, now_unix)?;
                if let Some(rules) = snapshot.run.metadata.get("display") {
                    view["display"] = rules.clone();
                }
                if let Some(shape) = run_shape_summary(&snapshot) {
                    if let Some(obj) = view.as_object_mut() {
                        obj.insert("shape".into(), shape);
                    }
                }
                if let Some(timing) =
                    self.run_timing_summary(&snapshot, kind, &query.project, &query.run, now_unix)
                {
                    if let Some(obj) = view.as_object_mut() {
                        obj.insert("timing".into(), timing);
                    }
                }
                view
            }
            View::Attempts => read_model::run_attempts(&snapshot)?,
            View::Show { attempt } => self.native_view(
                read_model::attempt_show(&snapshot, &attempt, now_unix)?,
                kind,
                &query.project,
                &query.run,
                Some(&attempt),
                now_unix,
            )?,
            View::Logs { attempt, query } => read_model::attempt_logs(&snapshot, &attempt, &query)?,
            View::Metrics {
                attempt,
                query: metric_query,
            } => {
                let mut selected_only = false;
                let full = self.live_metrics(&snapshot, Some(&attempt));
                let result = match (full, metric_query.names.as_deref()) {
                    (Err(e), Some(names))
                        if e.code == "METRIC_HISTORY_LIMIT" && !names.is_empty() =>
                    {
                        selected_only = true;
                        self.journal_metrics(
                            &snapshot,
                            Some(&attempt),
                            MetricRead::Selected(crate::records::Selection::History(names)),
                        )
                    }
                    (result, _) => result,
                };
                let (records, complete) = match result {
                    Ok(rows) => (rows, true),
                    Err(e)
                        if e.code == "METRIC_HISTORY_LIMIT"
                            && ["native_cloud", "native_creation"].iter().any(|key| {
                                snapshot
                                    .run
                                    .metadata
                                    .get(*key)
                                    .is_some_and(|v| v["periodic_eval"] == true)
                            }) =>
                    {
                        (self.periodic_window(&snapshot, &attempt)?, false)
                    }
                    Err(e) => return Err(e),
                };
                let mut response = read_model::attempt_metrics(
                    &snapshot,
                    &attempt,
                    &metric_query,
                    Some(LiveMetrics {
                        attempt_id: &attempt,
                        records: &records,
                        complete,
                    }),
                )?;
                if selected_only || !complete {
                    // A name filter cannot certify omitted sibling metrics or
                    // the completeness of their evaluation contexts.
                    if !complete {
                        response["truncated"] = serde_json::json!(true);
                        response["validation"]["coverage"] =
                            serde_json::json!("bounded_partial_history");
                    } else if response["truncated"] != true {
                        response["validation"]["coverage"] =
                            serde_json::json!("selected_metric_history");
                    }
                    response["validation"]["complete_history"] = serde_json::json!(false);
                    if response["validation"]["state"] != "FAILED" {
                        response["validation"]["state"] = serde_json::json!("PARTIAL");
                    }
                }
                if let Some(rules) = snapshot.run.metadata.get("display") {
                    response["display"] = rules.clone();
                }
                response
            }
            View::Collection { attempt } => self.native_view(
                read_model::attempt_collection(&snapshot, &attempt, now_unix)?,
                kind,
                &query.project,
                &query.run,
                Some(&attempt),
                now_unix,
            )?,
        };
        if let (RunKind::Cloud, Some(id), Some(contract)) = (
            kind,
            status_attempt.as_deref(),
            snapshot.run.metadata.get("evaluation"),
        ) {
            // The final exchange can arrive after the initial Run history read.
            // Read the bound journal after observing the terminal receipt.
            verify_cloud_outputs(&mut value, id, contract, || {
                self.training_metrics(&snapshot, id)
            })?;
        }
        if let Some(id) = value["current_attempt_id"]
            .as_str()
            .or_else(|| value["attempt_id"].as_str())
        {
            if let Ok(jobs) =
                crate::periodic::report(&self.registry_root, &query.project, &query.run, id)
            {
                if !jobs.is_empty() {
                    value["periodic_eval"] = serde_json::json!(jobs);
                }
            }
        }
        guard
            .require_observed_live(&query.project, &query.run)
            .map_err(why!({
                error(
                    409,
                    "EXPERIMENT_EVIDENCE_UNAVAILABLE",
                    "Run was deleted or changed during observation",
                )
            }))?;
        Ok(value)
    }

    pub fn dataset_aliases(&self, project: &str) -> Result<Value, Error> {
        validate_id(project).map_err(|_| invalid_query())?;
        self.ensure_active(project)?;
        let dir = match self.registry.child(OsStr::new("dataset-aliases"), false) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(serde_json::json!({"project": project, "aliases": {}}));
            }
            Err(_) => {
                return Err(error(
                    409,
                    "DATASET_ALIAS_UNAVAILABLE",
                    "dataset alias directory is unavailable",
                ));
            }
        };
        let file = format!("{project}.json");
        let aliases: BTreeMap<String, String> = match dir.read_whole(OsStr::new(&file)) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|_| {
                error(
                    409,
                    "DATASET_ALIAS_UNAVAILABLE",
                    "dataset alias ledger is invalid",
                )
            })?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(_) => {
                return Err(error(
                    409,
                    "DATASET_ALIAS_UNAVAILABLE",
                    "dataset alias ledger is unavailable",
                ));
            }
        };
        Ok(serde_json::json!({"project": project, "aliases": aliases}))
    }

    pub fn set_dataset_alias(
        &self,
        project: &str,
        alias: &str,
        asset_id: Option<&str>,
    ) -> Result<Value, Error> {
        validate_id(project).map_err(|_| invalid_query())?;
        validate_id(alias).map_err(|_| invalid_query())?;
        if let Some(asset) = asset_id {
            if !ml_exp_core::datasets::asset_id(asset) {
                return Err(invalid_query());
            }
        }
        self.ensure_active(project)?;
        let unavailable = || {
            error(
                409,
                "DATASET_ALIAS_UNAVAILABLE",
                "dataset alias ledger cannot be updated",
            )
        };
        let dir = match self
            .registry
            .create_new_child(OsStr::new("dataset-aliases"))
        {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => self
                .registry
                .child(OsStr::new("dataset-aliases"), false)
                .map_err(|_| unavailable())?,
            Err(_) => return Err(unavailable()),
        };
        let _lock = dir
            .lock(
                OsStr::new(".lock"),
                ml_exp_io::directory::LockOptions {
                    create: true,
                    ..Default::default()
                },
            )
            .map_err(|_| unavailable())?;
        let file = format!("{project}.json");
        let mut aliases: BTreeMap<String, String> = match dir.read_whole(OsStr::new(&file)) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|_| unavailable())?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(_) => return Err(unavailable()),
        };
        match asset_id {
            Some(asset) => {
                aliases.insert(alias.to_owned(), asset.to_owned());
            }
            None => {
                aliases.remove(alias);
            }
        }
        let encoded = serde_json::to_vec(&aliases).map_err(|_| unavailable())?;
        dir.replace_regular(OsStr::new(&file), &encoded)
            .map_err(|_| unavailable())?;
        Ok(serde_json::json!({
            "project": project,
            "alias": alias,
            "asset_id": asset_id,
            "aliases": aliases,
        }))
    }
}

pub(super) fn cloud_outputs_confirmed(
    contract: &Value,
    observation: &Value,
    history: impl FnOnce() -> Result<Vec<Value>, Error>,
) -> Result<bool, Error> {
    let schema = &contract["metrics_schema"];
    let mut required = schema["definitions"]
        .as_object()
        .into_iter()
        .flat_map(|defs| defs.values())
        .filter(|d| d["required"] == true)
        .peekable();
    if required.peek().is_none() {
        return Ok(true);
    }
    // Invalid lines produce diagnostics only, so the journal can look complete.
    if observation["metrics_complete"] != true || observation["metrics_invalid_lines"] != 0 {
        return Ok(false);
    }
    let mut rows = match history() {
        Ok(rows) => rows,
        Err(error) if error.code == "METRIC_HISTORY_LIMIT" => return Ok(false),
        Err(error) => return Err(error),
    };
    // Keep failed training contexts, including protocol mismatches.
    rows.retain(|row| !ml_exp_core::metric_view::assessed(row));
    read_model::validate_journal_observations(&rows, contract)?;
    if rows.is_empty() {
        return Ok(required.all(|d| !d["required_when"].is_null()));
    }
    Ok(ml_exp_core::metrics::metric_result(
        &rows,
        Some(schema),
        contract["protocol_id"].as_str(),
        None,
        true,
    )
    .is_ok_and(|result| {
        result["contexts"].as_array().is_some_and(|contexts| {
            contexts.iter().all(|context| {
                context["missing_metrics"]
                    .as_array()
                    .is_some_and(Vec::is_empty)
            })
        })
    }))
}

pub(super) fn verify_cloud_outputs(
    view: &mut Value,
    attempt: &str,
    contract: &Value,
    history: impl FnOnce() -> Result<Vec<Value>, Error>,
) -> Result<(), Error> {
    let scheduler = &view["evidence"]["scheduler"];
    if view["run_state"] != "SUCCEEDED"
        || scheduler["attempt_id"] != attempt
        || scheduler["source"] != "native-cloud-outbox"
        || scheduler["detail"]["run_state"] != "SUCCEEDED"
    {
        return Ok(());
    }
    if !cloud_outputs_confirmed(contract, &view["worker_observation"], history)? {
        view["run_state"] = Value::from("UNVERIFIED");
        let detail = &mut view["evidence"]["scheduler"]["detail"];
        detail["run_state"] = Value::from("UNVERIFIED");
        detail["training_diagnostic"] = Value::from("REQUIRED_METRICS_UNVERIFIED");
    }
    Ok(())
}

/// Refuse a known authentication-secret echo instead of changing scientific
/// numbers, metric names or units. Called after ordinary outward redaction.
pub fn contains_secret(value: &Value, secret: &str) -> bool {
    if secret.is_empty() {
        return false;
    }
    match value {
        Value::String(v) => v.contains(secret),
        Value::Number(v) => v.to_string().contains(secret),
        Value::Array(v) => v.iter().any(|v| contains_secret(v, secret)),
        Value::Object(v) => v
            .iter()
            .any(|(k, v)| k.contains(secret) || contains_secret(v, secret)),
        _ => false,
    }
}

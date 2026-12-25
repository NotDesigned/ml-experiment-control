//! Build one page of a Project's Runs.
use super::*;

impl Api {
    /// `usage` also counts the matches that the page leaves out.
    pub(super) fn project_page(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
        usage: &mut Usage,
        mut read: impl FnMut(&Snapshot, Option<&str>, MetricRead) -> Option<Vec<Value>>,
    ) -> Result<Value, Error> {
        let limit = query.limit;
        let states = query.states.as_ref();
        let metric_columns = &query.metrics;
        let prefix = query.prefix.as_deref();
        let group_filter = query.group.as_deref();
        let executor_filter = query.executor.as_deref();
        let active_first = query.active_first;
        let has_post_filter =
            states.is_some() || group_filter.is_some() || executor_filter.is_some() || active_first;
        validate_id(project).map_err(|_| invalid_query())?;
        if !now_unix.is_finite() {
            return Err(error(
                503,
                "CLOCK_UNAVAILABLE",
                "observation clock is unavailable",
            ));
        }
        self.ensure_active(project)?;
        let discovery = if self.discovers_project(project) {
            Some(self.store.discover(project)?)
        } else {
            None
        };
        let references: Vec<(&RunRef, Option<&str>, bool)> = match &discovery {
            Some(found) => found
                .runs
                .iter()
                .filter(|r| prefix.is_none_or(|p| r.reference.run_id.starts_with(p)))
                .map(|r| {
                    (
                        &r.reference,
                        r.created_at.as_deref(),
                        r.kind != RunKind::Cloud,
                    )
                })
                .collect(),
            None => self
                .runs
                .values()
                .filter(|r| r.project == project && prefix.is_none_or(|p| r.run_id.starts_with(p)))
                .map(|r| (r, None, true))
                .collect(),
        };
        let _ = time::OffsetDateTime::from_unix_timestamp_nanos((now_unix * 1e9) as i128)
            .map_err(|_| invalid_query())?;

        let materialized_run_ids: std::collections::HashSet<&str> = references
            .iter()
            .map(|(r, _, _)| r.run_id.as_str())
            .collect();
        let mut candidates: Vec<Candidate<'_>> = Vec::with_capacity(references.len());
        self.pending_candidates(
            project,
            query,
            now_unix,
            &materialized_run_ids,
            &mut candidates,
        );
        let expired = |row: &CachedRunListRow| {
            expired_unconfirmed(
                &row.state,
                parse_ts(row.started_at.as_deref()),
                now_unix as i64,
            )
        };
        let matches_filters = |row: &CachedRunListRow| -> bool {
            if !query.include_expired && expired(row) {
                return false;
            }
            if states.is_some_and(|wanted| !wanted.contains(&row.state.to_ascii_lowercase())) {
                return false;
            }
            if group_filter.is_some_and(|g| row.group.as_deref() != Some(g)) {
                return false;
            }
            if executor_filter.is_some_and(|e| row.executor.as_deref() != Some(e)) {
                return false;
            }
            true
        };
        for (reference, discovered_at, may_have_claim) in references {
            let (fp, fallback_ts) = self.store.run_list_fingerprint(reference).unwrap_or((0, 0));
            let cached = self
                .run_list_cache
                .read()
                .ok()
                .and_then(|g| {
                    g.get(&(project.to_owned(), reference.run_id.clone()))
                        .cloned()
                })
                .filter(|c| c.is_terminal && c.fingerprint == fp && fp != 0);
            if let Some(row) = cached {
                if !matches_filters(&row) {
                    continue;
                }
                candidates.push(Candidate::Cached(Box::new((row, None)), reference));
                continue;
            }
            // Filter unconfirmed attempts before counting or truncating the page.
            // Cloud manifests can still defer expensive hydration to the selected page.
            let check_expiry =
                !query.include_expired && may_have_claim && self.submissions.is_some();
            if !has_post_filter && !check_expiry {
                // Discovery already read the authoritative manifest. Reopen only
                // explicitly bound runs and hydrate only the selected page.
                let created_unix = if discovery.is_some() {
                    parse_ts(discovered_at)
                } else {
                    parse_ts(self.store.run_created_at(reference).as_deref())
                }
                .unwrap_or(fallback_ts);
                candidates.push(Candidate::Deferred(created_unix, fp, reference));
            } else if let Some((row, snapshot)) =
                self.hydrate_run(project, query, now_unix, reference, fp, false)
            {
                if !matches_filters(&row) {
                    continue;
                }
                candidates.push(Candidate::Cached(Box::new((row, snapshot)), reference));
            }
        }

        let total_matched = candidates.len();
        usage.count(&candidates);
        let selected_candidates = select_candidates(candidates, active_first, limit);
        let mut rows = Vec::new();
        let mut row_bytes = 2;
        for candidate in selected_candidates {
            let (mut row_meta, reference, snapshot_opt) = match candidate {
                Candidate::PendingPrep(_, _, row) => {
                    row_bytes = read_model::array_size(row_bytes, &row)?;
                    rows.push(*row);
                    continue;
                }
                Candidate::Cached(boxed, r) => (boxed.0, r, boxed.1),
                Candidate::Deferred(_, fp, r) => {
                    match self.hydrate_run(project, query, now_unix, r, fp, true) {
                        Some((row, snap)) => (row, r, snap),
                        None => continue,
                    }
                }
            };
            let snapshot = match snapshot_opt {
                Some(s) => s,
                None => match self.store.snapshot_metadata(reference) {
                    Ok(s) => s,
                    Err(_) => continue,
                },
            };
            let kind = RunKind::of(&snapshot.run.metadata);
            // A scan with a filter skips SQLite `actions.observe`, so its rows have no
            // `started_at`. Read it now for the bounded `<= limit` rows only.
            if kind == RunKind::Cloud && row_meta.started_at.is_none() {
                row_meta.started_at = self
                    .cloud
                    .as_ref()
                    .and_then(|cloud| {
                        let attempt = row_meta.attempt_id.as_deref();
                        cloud
                            .run_list_meta(project, &reference.run_id, attempt)
                            .ok()?
                    })
                    .and_then(|meta| cloud_start(&meta));
                if row_meta.is_terminal {
                    self.keep_start(project, &reference.run_id, &row_meta);
                }
            }
            let is_active = matches!(
                row_meta.state.as_str(),
                "RUNNING"
                    | "STARTING"
                    | "QUEUED"
                    | "BUILDING"
                    | "PREPARING_IMAGE"
                    | "AWAITING_SUBMISSION"
                    | "SUBMITTING"
            );
            let (latest_obs, records) = list_metrics(is_active, metric_columns, |mode| {
                read(&snapshot, row_meta.attempt_id.as_deref(), mode)
            });
            let mut step = latest_obs.get("step").cloned().unwrap_or(Value::Null);
            let latest_metric = if latest_obs.is_object() && latest_obs["name"].is_string() {
                serde_json::json!({
                    "name": latest_obs["name"],
                    "value": latest_obs["value"],
                })
            } else {
                Value::Null
            };
            if matches!(row_meta.state.as_str(), "STARTING" | "QUEUED")
                && (!step.is_null() || !latest_metric.is_null())
            {
                row_meta.state = "RUNNING".into();
                let stale_pre_run = row_meta.note.as_deref().is_none_or(|n| {
                    matches!(
                        n.trim().to_ascii_lowercase().as_str(),
                        "" | "envpreparing"
                            | "creating"
                            | "queuing"
                            | "queued"
                            | "initializing"
                            | "pending"
                            | "starting"
                    )
                });
                if stale_pre_run {
                    row_meta.note = Some("Running (metrics live)".into());
                }
            }
            // Live metrics can establish RUNNING without a scheduler clock.
            let elapsed_seconds = row_meta.slurm_elapsed.or_else(|| {
                if row_meta.state == "RUNNING" && kind == RunKind::Slurm {
                    return None;
                }
                parse_ts(
                    row_meta
                        .started_at
                        .as_deref()
                        .or(row_meta.created_at.as_deref()),
                )
                .and_then(|start| {
                    let end = if is_active || row_meta.state == "UNCONFIRMED" {
                        now_unix as i64
                    } else {
                        parse_ts(row_meta.end_at.as_deref())?
                    };
                    (end >= start).then_some((end - start) as u64)
                })
                .and_then(|seconds| {
                    let on_agent = row_meta.allocation.as_deref() == Some("agent");
                    if kind != RunKind::Cloud || is_active || on_agent {
                        return Some(seconds);
                    }
                    recent::possible_run_time(&snapshot.run.metadata, seconds)
                })
            });
            let mut selected_metrics = serde_json::Map::new();
            let mut tok_per_sec: Option<f64> = None;
            let total_steps = extract_total_steps(&snapshot.run.metadata);
            if let Some(records) = records {
                for record in records.iter().rev() {
                    if step.is_null() {
                        if let Some(s) = record.get("step").filter(|v| !v.is_null()) {
                            step = s.clone();
                        }
                    }
                    if let Some(name) = record.get("name").and_then(Value::as_str) {
                        if tok_per_sec.is_none() && is_throughput_metric(name) {
                            tok_per_sec = record.get("value").and_then(Value::as_f64);
                        }
                        if !metric_columns.is_empty()
                            && metric_columns.iter().any(|wanted| wanted == name)
                            && !selected_metrics.contains_key(name)
                        {
                            selected_metrics.insert(
                                name.to_owned(),
                                record.get("value").cloned().unwrap_or(Value::Null),
                            );
                        }
                    }
                    if selected_metrics.len() == metric_columns.len()
                        && (!is_active || tok_per_sec.is_some())
                    {
                        break;
                    }
                }
            }
            let mut row_obj = serde_json::json!({
                "project": project,
                "run_id": snapshot.run_id,
                "attempt_id": row_meta.attempt_id,
                "state": row_meta.state,
                "executor": row_meta.executor,
                "group": row_meta.group,
                "gpus": row_meta.gpus,
                "allocation": row_meta.allocation,
                "step": step,
                "latest_metric": latest_metric,
                "metrics": selected_metrics,
                "created_at": row_meta.created_at,
                "elapsed_seconds": elapsed_seconds,
                "queue_reason": row_meta.note,
            });
            if row_meta.state == "RUNNING" {
                let progress = || -> Option<Value> {
                    let attempt = row_meta.attempt_id.as_deref()?;
                    let records = crate::records::Store::read_only(&self.registry_root);
                    let guard = records.guard(project, &snapshot.run_id).ok()?;
                    if records.workspace_id(&guard).ok()? != self.workspace_id {
                        return None;
                    }
                    let binding = records.binding(&guard).ok()??;
                    if !journal_binding_matches(&snapshot, Some(&binding)) {
                        return None;
                    }
                    records
                        .cached_progress(&guard, attempt, now_unix as i64)
                        .ok()
                };
                if let Some(value) =
                    progress().filter(|v| v.as_object().is_some_and(|o| !o.is_empty()))
                {
                    row_obj["metric_progress"] = value;
                }
            }
            if expired(&row_meta) {
                row_obj["unconfirmed_expired"] = serde_json::json!(true);
            }
            if let Some(ts) = total_steps {
                row_obj["total_steps"] = serde_json::json!(ts);
            }
            if let Some(tps) = tok_per_sec {
                row_obj["tok_per_sec"] = serde_json::json!(tps);
            }
            let row = experiment_redact::redact_json(row_obj);
            row_bytes = read_model::array_size(row_bytes, &row)?;
            rows.push(row);
        }

        let payload = serde_json::json!({
            "project": project,
            "group": group_filter,
            "total_matched": total_matched,
            "metric_columns": metric_columns,
            "runs": rows,
        });
        read_model::encoded_size(&payload)?;
        Ok(payload)
    }
}

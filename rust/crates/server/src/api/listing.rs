//! Project and cross-project Run listing and aggregation (`project_runs`, `active_runs`).
use super::*;

// Visibility only. An old claim never authorizes a retry, cancellation or deletion.
// Use the claim time, not the Run creation time or the last reconciliation read.
const UNCONFIRMED_TTL_SECONDS: i64 = 24 * 60 * 60;

fn expired_unconfirmed(state: &str, started: Option<i64>, now: i64) -> bool {
    state == "UNCONFIRMED"
        && started.is_some_and(|at| now.saturating_sub(at) >= UNCONFIRMED_TTL_SECONDS)
}

#[test]
fn expiration_requires_an_old_unconfirmed_claim() {
    assert!(!expired_unconfirmed("UNCONFIRMED", None, 100_000));
    assert!(!expired_unconfirmed("UNCONFIRMED", Some(100_001), 100_000));
    assert!(!expired_unconfirmed("RUNNING", Some(0), 100_000));
    assert!(!expired_unconfirmed("PREPARING_IMAGE", Some(0), 100_000));
    assert!(expired_unconfirmed("UNCONFIRMED", Some(0), 100_000));
}

impl Api {
    pub fn project_runs(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
    ) -> Result<Value, Error> {
        self.project_runs_with_reader(project, query, now_unix, |snapshot, attempt, mode| {
            self.journal_metrics(snapshot, attempt, mode).ok()
        })
    }

    fn project_runs_with_reader(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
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
        let parse_ts = |s: Option<&str>| -> Option<i64> {
            let s = s?;
            time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                .ok()
                .map(|t| t.unix_timestamp())
        };
        let _ = time::OffsetDateTime::from_unix_timestamp_nanos((now_unix * 1e9) as i128)
            .map_err(|_| invalid_query())?;

        let hydrate_run =
            |reference: &RunRef,
             fingerprint: u128,
             include_cloud_action: bool|
             -> Option<(CachedRunListRow, Option<crate::experiments::Snapshot>)> {
                let _guard = self
                    .fence
                    .existing_observation_guard(project, &reference.run_id)
                    .ok()?;
                let snapshot = self.store.snapshot_metadata(reference).ok()?;
                let kind = RunKind::of(&snapshot.run.metadata);
                let mut attempt_id = snapshot.current_attempt_id.clone();
                let mut state = read_model::run_summary(&snapshot, now_unix)
                    .ok()
                    .and_then(|v| v["scheduler_state"].as_str().map(str::to_owned))
                    .unwrap_or_else(|| "UNKNOWN".into());
                let mut executor = snapshot
                    .run
                    .metadata
                    .get("backend")
                    .and_then(|b| b["executor"].as_str())
                    .map(str::to_owned);
                let default_campaign = format!("run-{}", reference.run_id);
                let group = snapshot
                    .run
                    .metadata
                    .get("group")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| {
                        snapshot
                            .run
                            .metadata
                            .get("campaign")
                            .and_then(Value::as_str)
                            .filter(|c| !c.is_empty() && *c != default_campaign)
                            .map(str::to_owned)
                    });
                if group_filter.is_some_and(|wanted| group.as_deref() != Some(wanted)) {
                    return None;
                }
                // A retry may select a backend different from the manifest. A
                // provider can discard a nonmatching slot early only when the
                // manifest fallback also cannot match.
                let slot_filter =
                    executor_filter.filter(|wanted| executor.as_deref() != Some(*wanted));
                let mut gpus = snapshot
                    .run
                    .metadata
                    .get("resources")
                    .and_then(|r| r["gpus"].as_u64());
                let mut allocation = snapshot
                    .run
                    .metadata
                    .get("native_cloud")
                    .and_then(|nc| nc["scheduling"]["allocation"].as_str())
                    .map(str::to_owned);
                let mut created_at = snapshot
                    .run
                    .metadata
                    .get("created_at")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let mut started_at: Option<String> = None;
                let mut end_at: Option<String> = None;
                let mut slurm_elapsed = None;
                let mut note: Option<String> = None;

                if snapshot
                    .run
                    .metadata
                    .get("native_creation")
                    .is_some_and(|v| v["format"] == ml_exp_core::local::FORMAT)
                {
                    executor = Some("local".into());
                    let local = self.local_status(project, &reference.run_id).ok()?;
                    state = local["state"].as_str()?.to_uppercase();
                } else if kind == RunKind::Cloud {
                    if let Some(cloud) = &self.cloud {
                        let meta_res = if include_cloud_action {
                            cloud.run_list_meta(project, &reference.run_id, attempt_id.as_deref())
                        } else {
                            cloud.run_list_meta_filtered(
                                project,
                                &reference.run_id,
                                attempt_id.as_deref(),
                                slot_filter,
                            )
                        };
                        if let Ok(Some(meta)) = meta_res {
                            if let Some(a) = meta["attempt_id"].as_str() {
                                attempt_id = Some(a.to_owned());
                            }
                            if let Some(st) = meta["run_state"]
                                .as_str()
                                .or_else(|| meta["state"].as_str())
                            {
                                state = st.to_uppercase();
                            }
                            if let Some(alloc) = meta["allocation"].as_str() {
                                allocation = Some(alloc.to_owned());
                            }
                            if let Some(g) = meta["gpus"].as_u64() {
                                gpus = Some(g);
                            }
                            if let Some(b) = meta["backend_id"].as_str() {
                                executor = Some(b.to_owned());
                            }
                            if created_at.is_none() {
                                created_at = meta["created_at"].as_str().map(str::to_owned);
                            }
                            started_at = meta["started_at"].as_str().map(str::to_owned);
                            end_at = meta["worker_observed_at"].as_str().map(str::to_owned);
                            note = meta["queue_reason"]
                                .as_str()
                                .or_else(|| meta["startup_failure"].as_str())
                                .or_else(|| meta["provider_state"].as_str())
                                .map(str::to_owned);
                            let worker_live = matches!(
                                meta["worker_phase"].as_str(),
                                Some("STARTED" | "RUNNING" | "FINISHED")
                            );
                            if worker_live && matches!(state.as_str(), "QUEUED" | "STARTING") {
                                state = "RUNNING".into();
                                let stale_pre_run = note.as_deref().is_none_or(|n| {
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
                                    note = Some("Running (worker live)".into());
                                }
                            }
                        }
                    }
                } else if let Some(slurm) = &self.submissions {
                    if let Ok(Some(meta)) = slurm.run_list_meta_filtered(
                        project,
                        &reference.run_id,
                        attempt_id.as_deref(),
                        slot_filter,
                    ) {
                        if let Some(a) = meta["attempt_id"].as_str() {
                            attempt_id = Some(a.to_owned());
                        }
                        if let Some(st) = meta["run_state"].as_str() {
                            if st != "UNCONFIRMED"
                                || matches!(state.as_str(), "UNKNOWN" | "NOT_SUBMITTED")
                            {
                                state = st.to_uppercase();
                            }
                        }
                        if let Some(g) = meta["gpus"].as_u64() {
                            gpus = Some(g);
                        }
                        if let Some(b) = meta["backend_id"].as_str() {
                            executor = Some(b.to_owned());
                        }
                        if let Some(p) = meta["partition"].as_str() {
                            allocation = Some(p.to_owned());
                        }
                        if created_at.is_none() {
                            created_at = meta["created_at"].as_str().map(str::to_owned);
                        }
                        if matches!(
                            meta["state"].as_str(),
                            Some(
                                "RUNNING"
                                    | "SUCCEEDED"
                                    | "FAILED"
                                    | "TIMEOUT"
                                    | "CANCELLED"
                                    | "PREEMPTED"
                            )
                        ) {
                            slurm_elapsed = meta["elapsed_seconds"].as_u64();
                        } else {
                            started_at = meta["started_at"].as_str().map(str::to_owned);
                        }
                        note = match state.as_str() {
                            "UNCONFIRMED" if meta["confirmation_reason"] == "MISSING_SLURM_PREPARATION" =>
                                Some("Slurm preparation record missing. Operator verification required before resubmitting".into()),
                            "UNCONFIRMED" => Some(
                                "Submission unconfirmed. Check status before resubmitting".into(),
                            ),
                            "FINALIZING" => Some("Waiting for training receipt".into()),
                            "UNVERIFIED" => Some("Training receipt unconfirmed".into()),
                            _ => meta["queue_reason"]
                                .as_str()
                                .or_else(|| meta["raw_state"].as_str())
                                .map(str::to_owned),
                        };
                    }
                }
                // Never cache a partial row skipped by the provider filter.
                if executor_filter.is_some_and(|wanted| executor.as_deref() != Some(wanted)) {
                    return None;
                }
                let created_unix = parse_ts(created_at.as_deref())
                    .or_else(|| parse_ts(started_at.as_deref()))
                    .unwrap_or(0);
                let is_terminal = matches!(state.as_str(), "SUCCEEDED" | "FAILED" | "CANCELLED");
                let entry = CachedRunListRow {
                    fingerprint,
                    created_unix,
                    attempt_id,
                    state,
                    executor,
                    group,
                    gpus,
                    allocation,
                    created_at,
                    started_at,
                    end_at,
                    slurm_elapsed,
                    note,
                    is_terminal,
                };
                if is_terminal {
                    if let Ok(mut guard) = self.run_list_cache.write() {
                        if guard.len() >= 20_000 {
                            guard.clear();
                        }
                        guard.insert(
                            (project.to_owned(), reference.run_id.clone()),
                            entry.clone(),
                        );
                    }
                }
                Some((entry, Some(snapshot)))
            };

        enum Candidate<'a> {
            Cached(
                Box<(CachedRunListRow, Option<crate::experiments::Snapshot>)>,
                &'a RunRef,
            ),
            Deferred(i64, u128, &'a RunRef),
            PendingPrep(i64, String, Box<Value>),
        }
        impl Candidate<'_> {
            fn sort_key(&self) -> (i64, &str) {
                match self {
                    Self::Cached(boxed, r) => (boxed.0.created_unix, r.run_id.as_str()),
                    Self::Deferred(ts, _, r) => (*ts, r.run_id.as_str()),
                    Self::PendingPrep(ts, run_id, _) => (*ts, run_id.as_str()),
                }
            }
        }

        let materialized_run_ids: std::collections::HashSet<&str> = references
            .iter()
            .map(|(r, _, _)| r.run_id.as_str())
            .collect();
        let mut candidates: Vec<Candidate<'_>> = Vec::with_capacity(references.len());
        if let Some(cloud) = &self.cloud {
            if let Ok(preps) = cloud.pending_preparations(project) {
                let mut seen_prep_runs = std::collections::HashSet::new();
                for (mtime_unix, prep) in preps {
                    let Some(run_id) = prep["run_id"].as_str().map(str::to_owned) else {
                        continue;
                    };
                    if prefix.is_some_and(|p| !run_id.starts_with(p)) {
                        continue;
                    }
                    if materialized_run_ids.contains(run_id.as_str())
                        || !seen_prep_runs.insert(run_id.clone())
                    {
                        continue;
                    }
                    let runtime = &prep["runtime"];
                    let build_error = &runtime["build_error"];
                    let started_at = runtime["progress"]["started_at"]
                        .as_str()
                        .or_else(|| build_error["started_at"].as_str())
                        .map(str::to_owned);
                    let age_seconds = (mtime_unix > 0)
                        .then(|| (now_unix as i64).saturating_sub(mtime_unix).max(0));
                    let classified = ml_exp_core::preparation::classify_pending(&prep, age_seconds);
                    let state = classified.state.to_owned();
                    let note = classified.note;
                    if states.is_some_and(|wanted| !wanted.contains(&state.to_ascii_lowercase())) {
                        continue;
                    }
                    let prep_group = prep["frozen"]["group"].as_str();
                    if group_filter.is_some_and(|g| prep_group != Some(g)) {
                        continue;
                    }
                    let prep_executor = prep["frozen"]["executor"].as_str();
                    if executor_filter.is_some_and(|e| prep_executor != Some(e)) {
                        continue;
                    }
                    let start_ts = parse_ts(started_at.as_deref()).unwrap_or(mtime_unix);
                    let elapsed_seconds = if state == "PREPARING_IMAGE" && start_ts > 0 {
                        let now_i = now_unix as i64;
                        (now_i >= start_ts).then_some((now_i - start_ts) as u64)
                    } else {
                        None
                    };
                    let sort_ts = mtime_unix.max(start_ts);
                    let row = experiment_redact::redact_json(serde_json::json!({
                        "project": project,
                        "run_id": run_id,
                        "attempt_id": Value::Null,
                        "state": state,
                        "executor": prep["frozen"]["executor"],
                        "group": prep_group,
                        "gpus": prep["frozen"]["gpus"],
                        "allocation": prep["frozen"]["allocation"],
                        "step": Value::Null,
                        "latest_metric": Value::Null,
                        "metrics": {},
                        "created_at": started_at,
                        "elapsed_seconds": elapsed_seconds,
                        "queue_reason": note,
                    }));
                    candidates.push(Candidate::PendingPrep(sort_ts, run_id, Box::new(row)));
                }
            }
        }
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
            } else if let Some((row, snapshot)) = hydrate_run(reference, fp, false) {
                if !matches_filters(&row) {
                    continue;
                }
                candidates.push(Candidate::Cached(Box::new((row, snapshot)), reference));
            }
        }

        let total_matched = candidates.len();
        let selected_candidates: Vec<Candidate<'_>> = if active_first {
            let state_rank = |state: &str| -> u8 {
                match state {
                    "RUNNING" | "FINALIZING" => 0,
                    "STARTING" => 1,
                    "PREPARING_IMAGE" | "AWAITING_SUBMISSION" | "SUBMITTING" => 2,
                    "BUILDING" => 3,
                    "QUEUED" | "UNCONFIRMED" => 4,
                    _ => 5,
                }
            };
            let cand_rank = |c: &Candidate<'_>| -> u8 {
                match c {
                    Candidate::Cached(boxed, _) => state_rank(&boxed.0.state),
                    Candidate::PendingPrep(_, _, row) => {
                        state_rank(row["state"].as_str().unwrap_or(""))
                    }
                    Candidate::Deferred(_, _, _) => 5,
                }
            };
            let mut active_cands = Vec::new();
            let mut terminal_cands = Vec::new();
            for c in candidates {
                if cand_rank(&c) < 5 {
                    active_cands.push(c);
                } else {
                    terminal_cands.push(c);
                }
            }
            active_cands.sort_by(|a, b| {
                cand_rank(a)
                    .cmp(&cand_rank(b))
                    .then_with(|| b.sort_key().0.cmp(&a.sort_key().0))
                    .then_with(|| b.sort_key().1.cmp(a.sort_key().1))
            });
            terminal_cands.sort_by(|a, b| {
                b.sort_key()
                    .0
                    .cmp(&a.sort_key().0)
                    .then_with(|| b.sort_key().1.cmp(a.sort_key().1))
            });
            let term_cap = 5usize;
            let active_cap = limit.max(active_cands.len()).min(200);
            active_cands.truncate(active_cap);
            terminal_cands.truncate(term_cap);
            active_cands.extend(terminal_cands);
            active_cands
        } else {
            candidates.sort_by(|a, b| {
                let ka = a.sort_key();
                let kb = b.sort_key();
                kb.0.cmp(&ka.0).then_with(|| kb.1.cmp(ka.1))
            });
            candidates.into_iter().take(limit).collect()
        };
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
                Candidate::Deferred(_, fp, r) => match hydrate_run(r, fp, true) {
                    Some((row, snap)) => (row, r, snap),
                    None => continue,
                },
            };
            let snapshot = match snapshot_opt {
                Some(s) => s,
                None => match self.store.snapshot_metadata(reference) {
                    Ok(s) => s,
                    Err(_) => continue,
                },
            };
            let kind = RunKind::of(&snapshot.run.metadata);
            // For active/filtered rows that skipped SQLite `actions.observe` during the
            // scan pass, enrich `started_at` now for the bounded `<= limit` rows only.
            if has_post_filter
                && kind == RunKind::Cloud
                && row_meta.started_at.is_none()
                && !row_meta.is_terminal
                && self.cloud.is_some()
            {
                if let Some(cloud) = &self.cloud {
                    if let Ok(Some(meta)) = cloud.run_list_meta(
                        project,
                        &reference.run_id,
                        row_meta.attempt_id.as_deref(),
                    ) {
                        if let Some(s) = meta["started_at"].as_str() {
                            row_meta.started_at = Some(s.to_owned());
                        }
                    }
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

    /// Aggregate active (or filtered) Runs across all active configured Projects,
    /// with a per-executor / per-allocation GPU & NPU usage summary.
    pub fn active_runs(&self, query: &ActiveRunsQuery, now_unix: f64) -> Result<Value, Error> {
        if !now_unix.is_finite() {
            return Err(error(
                503,
                "CLOCK_UNAVAILABLE",
                "observation clock is unavailable",
            ));
        }
        let visible = match &self.lifecycle {
            Some(service) => Some(service.active_projects()?),
            None => None,
        };
        let known: Vec<String> = self
            .settings
            .known_projects()
            .map_err(|_| {
                error(
                    409,
                    "PROJECT_EVIDENCE_UNAVAILABLE",
                    "project directory listing is unavailable",
                )
            })?
            .into_iter()
            .map(|p| p.project)
            .filter(|p| visible.as_ref().is_none_or(|vis| vis.contains(p)))
            .filter(|p| query.project.as_deref().is_none_or(|wanted| wanted == p))
            .collect();

        let effective_states = if query.all_states {
            None
        } else if let Some(explicit) = &query.states {
            Some(explicit.clone())
        } else {
            Some(
                [
                    "running",
                    "finalizing",
                    "unconfirmed",
                    "submitting",
                    "starting",
                    "queued",
                    "building",
                    "preparing_image",
                ]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            )
        };

        let per_project_query = ProjectRunsQuery {
            limit: query.limit.min(200),
            states: effective_states,
            include_expired: query.include_expired,
            metrics: Vec::new(),
            prefix: None,
            group: query.group.clone(),
            executor: query.executor.clone(),
            active_first: false,
        };

        let mut all_rows: Vec<Value> = Vec::new();
        let mut projects_scanned: usize = 0;
        for project in &known {
            projects_scanned += 1;
            if let Ok(doc) = self.project_runs(project, &per_project_query, now_unix) {
                if let Some(runs) = doc["runs"].as_array() {
                    all_rows.extend(runs.iter().cloned());
                }
            }
        }

        let parse_ts = |s: Option<&str>| -> i64 {
            s.and_then(|v| {
                time::OffsetDateTime::parse(v, &time::format_description::well_known::Rfc3339)
                    .ok()
                    .map(|t| t.unix_timestamp())
            })
            .unwrap_or(0)
        };
        all_rows.sort_by(|a, b| {
            let ta = parse_ts(a["created_at"].as_str());
            let tb = parse_ts(b["created_at"].as_str());
            tb.cmp(&ta)
                .then_with(|| a["project"].as_str().cmp(&b["project"].as_str()))
                .then_with(|| a["run_id"].as_str().cmp(&b["run_id"].as_str()))
        });

        let total_matched = all_rows.len();
        let mut by_executor: BTreeMap<String, (u64, u64, BTreeMap<String, u64>)> = BTreeMap::new();
        let mut total_gpus: u64 = 0;
        for row in &all_rows {
            let exec = row["executor"].as_str().unwrap_or("unknown").to_owned();
            let gpus = if row["state"] == "UNCONFIRMED" {
                0
            } else {
                row["gpus"].as_u64().unwrap_or(0)
            };
            let alloc = row["allocation"].as_str().unwrap_or("default").to_owned();
            total_gpus = total_gpus.saturating_add(gpus);
            let entry = by_executor
                .entry(exec)
                .or_insert_with(|| (0, 0, BTreeMap::new()));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(gpus);
            if gpus > 0 {
                *entry.2.entry(alloc).or_insert(0) += gpus;
            }
        }
        let by_executor_json: serde_json::Map<String, Value> = by_executor
            .into_iter()
            .map(|(exec, (runs_cnt, gpus_cnt, allocs))| {
                (
                    exec,
                    serde_json::json!({
                        "runs": runs_cnt,
                        "gpus": gpus_cnt,
                        "by_allocation": allocs,
                    }),
                )
            })
            .collect();

        all_rows.truncate(query.limit);
        let payload = serde_json::json!({
            "runs": all_rows,
            "total_matched": total_matched,
            "projects_scanned": projects_scanned,
            "group": query.group,
            "executor": query.executor,
            "project": query.project,
            "summary": {
                "total_runs": total_matched,
                "total_gpus": total_gpus,
                "by_executor": by_executor_json,
            },
        });
        read_model::encoded_size(&payload)?;
        Ok(payload)
    }
}

fn list_metrics(
    active: bool,
    columns: &[String],
    mut read: impl FnMut(MetricRead) -> Option<Vec<Value>>,
) -> (Value, Option<Vec<Value>>) {
    // Recent is in journal order. An empty window can mean the newest
    // batch exceeded the window budget, so keep the independent lookup.
    let recent = if active && columns.is_empty() {
        read(MetricRead::Recent)
    } else {
        None
    };
    let latest = recent
        .as_ref()
        .and_then(|rows| ml_exp_core::metric_view::progress(rows))
        .filter(|v| v.is_object() && !ml_exp_core::metric_view::is_evaluation(v))
        .cloned()
        .or_else(|| read(MetricRead::Latest).and_then(|mut rows| rows.pop()))
        .or_else(|| recent.as_ref().and_then(|rows| rows.last().cloned()))
        .unwrap_or(Value::Null);
    // History can include derived events that are not live observations.
    let records = if columns.is_empty() {
        recent
    } else {
        read(MetricRead::Selected(crate::records::Selection::Columns {
            names: columns,
            throughput: active.then_some(is_throughput_metric),
        }))
    };
    (latest, records)
}

fn is_throughput_metric(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "perf/tok_per_sec"
            | "perf/tokens_per_sec"
            | "perf/tps"
            | "train/tok_per_sec"
            | "train/tokens_per_sec"
            | "tok_per_sec"
            | "tokens_per_sec"
            | "throughput"
            | "tps"
    ) || lower.ends_with("/tok_per_sec")
        || lower.ends_with("/tokens_per_sec")
}

fn extract_total_steps(metadata: &serde_json::Map<String, Value>) -> Option<u64> {
    let parse_pos = |s: &str| s.trim().parse::<u64>().ok().filter(|&n| n > 0);
    if let Some(params) = metadata.get("parameters").and_then(Value::as_object) {
        for key in ["max_steps", "total_steps", "num_steps", "steps"] {
            let found = params.get(key).and_then(|v| {
                v.as_u64()
                    .filter(|&n| n > 0)
                    .or_else(|| v.as_str().and_then(parse_pos))
            });
            if found.is_some() {
                return found;
            }
        }
    }
    let cmd = metadata.get("command")?.as_array()?;
    let is_step_flag = |f: &str| {
        matches!(
            f,
            "--max-steps" | "--max_steps" | "--total-steps" | "--total_steps" | "--steps"
        )
    };
    let mut iter = cmd.iter().filter_map(Value::as_str);
    while let Some(arg) = iter.next() {
        let lower = arg.to_ascii_lowercase();
        let found = if let Some((flag, val)) = lower.split_once('=') {
            is_step_flag(flag).then(|| parse_pos(val)).flatten()
        } else if is_step_flag(&lower) {
            iter.next().and_then(parse_pos)
        } else {
            None
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

#[cfg(test)]
mod list_metric_tests {
    use super::{MetricRead, list_metrics};
    use serde_json::json;

    fn synthetic_list_api(root: &std::path::Path) -> super::Api {
        synthetic_list_with_slurm_state(root, None)
    }

    fn synthetic_list_with_slurm_state(
        root: &std::path::Path,
        native_state: Option<&str>,
    ) -> super::Api {
        use std::{fs, os::unix::fs::PermissionsExt};
        let mkdir = |path: &std::path::Path| {
            fs::create_dir(path).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        };
        let write = |path: std::path::PathBuf, value: &serde_json::Value| {
            fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
        };
        let registry = root.join("list-registry");
        crate::read_config::initialize(&registry).unwrap();
        let project = root.join("demo");
        mkdir(&project);
        let runs = project.join("runs");
        mkdir(&runs);
        write(
            project.join("project.json"),
            &json!({
                "schema_version":1,"project":"demo","title":"Synthetic list"
            }),
        );
        let mut bindings = Vec::new();
        for id in ["alpha", "beta", "gamma"] {
            let run = runs.join(id);
            mkdir(&run);
            mkdir(&run.join("attempts"));
            let attempt = run.join("attempts").join("attempt-001");
            mkdir(&attempt);
            let mut manifest = json!({
                "schema_version":1,"project":"demo","run_id":id,
                "source_id":"source.fixture","image_id":"sha256:fixture",
                "config_path":"config.json","seed":42,"campaign":"fixture",
                "created_at":"2026-10-27T00:00:00Z",
                "evaluation":{"protocol_id":"synthetic-protocol-v1"},
                "parameters":{"lr":0.001},"resources":{"gpus":1},
                "container":{"runtime_id":"runtime.fixture"},"backend":{"kind":"slurm"},"inputs":[]
            });
            if native_state.is_some() {
                manifest["native_creation"] = json!({"format":"native-run-creation.v1"});
            }
            write(run.join("manifest.json"), &manifest);
            manifest["attempt_id"] = json!("attempt-001");
            write(attempt.join("attempt.json"), &manifest);
            let status = json!({"project":"demo","run_id":id,"attempt_id":"attempt-001",
                "state":native_state.unwrap_or("RUNNING"),"updated_at":"2026-10-27T00:03:00Z"});
            write(run.join("status.json"), &status);
            write(attempt.join("status.json"), &status);
            bindings.push(json!({"run_id":id,"root_index":0,"relative_components":[id]}));
        }
        let settings = crate::read_config::Settings::from_json(
            &serde_json::to_vec(&json!({"schema_version":1,"registry_root":registry,
                "projects":[{"project":"demo","project_file":project.join("project.json"),
                    "run_roots":[runs],"runs":bindings}]}))
            .unwrap(),
        )
        .unwrap();
        super::Api::open(settings).unwrap()
    }

    #[test]
    fn live_metrics_do_not_turn_slurm_wait_time_into_runtime() {
        let query = super::project_runs_query(Some("limit=3")).unwrap();
        for state in ["QUEUED", "STARTING"] {
            let temp = tempfile::tempdir().unwrap();
            let api = synthetic_list_with_slurm_state(temp.path(), Some(state));
            let page = api
                .project_runs_with_reader(
                    "demo",
                    &query,
                    1_793_059_440.0,
                    |snapshot, attempt, _| {
                        assert_eq!(attempt, Some("attempt-001"));
                        match snapshot.run_id.as_str() {
                            "alpha" => Some(vec![json!({"step":7})]),
                            "beta" => Some(vec![json!({"name":"loss","value":1})]),
                            _ => None,
                        }
                    },
                )
                .unwrap();
            let rows = page["runs"].as_array().unwrap();
            assert_eq!(rows.len(), 3);
            for row in rows {
                if row["run_id"] == "gamma" {
                    assert_eq!(row["state"], state);
                    assert!(row["elapsed_seconds"].as_u64().is_some_and(|s| s > 0));
                } else {
                    assert_eq!(row["state"], "RUNNING");
                    assert_eq!(row["queue_reason"], "Running (metrics live)");
                    assert_eq!(row.get("elapsed_seconds"), Some(&serde_json::Value::Null));
                }
            }
        }
    }

    #[tokio::test]
    async fn active_project_list_avoids_duplicate_read_timeout_but_keeps_deadline() {
        use crate::http_effect::{OnTimeout, execute_timeout, tests::state};
        use serde_json::Value;
        use std::{
            sync::{Arc, mpsc},
            time::Duration,
        };

        let (temp, mut app) = state();
        Arc::get_mut(&mut app).unwrap().api = Some(Arc::new(synthetic_list_api(temp.path())));
        let slots = app.effect_slots.available_permits();
        let deadline = Duration::from_secs(1);
        let mut expected = None;
        for (legacy, cost_ms, times_out) in
            [(true, 200, true), (false, 200, false), (false, 400, true)]
        {
            let (release, gate) = mpsc::channel();
            let (done, result) = mpsc::channel();
            let response =
                execute_timeout(app.clone(), OnTimeout::NoEffect, deadline, move |api, _| {
                    let query = super::project_runs_query(Some("limit=3&state=running"))?;
                    let mut elapsed = Duration::ZERO;
                    let mut blocked = false;
                    // Charge virtual I/O time. Only the first read beyond the budget
                    // blocks, until the real HTTP timeout releases the test driver.
                    let mut slow_read = |mode: MetricRead, step: usize| {
                        elapsed += Duration::from_millis(cost_ms);
                        if elapsed > deadline && !blocked {
                            blocked = true;
                            gate.recv_timeout(Duration::from_secs(5)).unwrap();
                        }
                        let latest = json!({"name":"loss","value":1,"step":step});
                        match mode {
                            MetricRead::Latest => vec![latest],
                            MetricRead::Recent => vec![json!({"name":"tps","value":12}), latest],
                            MetricRead::Selected(_) => panic!("unexpected column read"),
                            MetricRead::History => panic!("unexpected history read"),
                        }
                    };
                    let page = api.project_runs_with_reader(
                        "demo",
                        &query,
                        1_793_059_440.0,
                        |snapshot, attempt, mode| {
                            assert_eq!(snapshot.project, "demo");
                            assert_eq!(attempt, Some("attempt-001"));
                            let step = match snapshot.run_id.as_str() {
                                "alpha" => 1,
                                "beta" => 2,
                                "gamma" => 3,
                                _ => panic!("unexpected run"),
                            };
                            if legacy && matches!(mode, MetricRead::Recent) {
                                // The old active row fetched Latest before Recent.
                                let latest = slow_read(MetricRead::Latest, step);
                                let recent = slow_read(mode, step);
                                assert_eq!(latest.last(), recent.last());
                                return Some(recent);
                            }
                            Some(slow_read(mode, step))
                        },
                    )?;
                    done.send((page.clone(), elapsed, blocked)).unwrap();
                    Ok(page)
                })
                .await;
            let status = response.status().as_u16();
            let body: Value = serde_json::from_slice(
                &axum::body::to_bytes(response.into_body(), 64 * 1024)
                    .await
                    .unwrap(),
            )
            .unwrap();
            if times_out {
                assert_eq!(status, 504);
                assert_eq!(body["code"], "READ_TIMEOUT");
                assert_eq!(app.effect_slots.available_permits(), slots - 1);
                release.send(()).unwrap();
            } else {
                assert_eq!(status, 200);
                assert_eq!(body["total_matched"], 3);
                let rows = body["runs"].as_array().unwrap();
                assert_eq!(rows.len(), 3);
                for (id, step) in [("alpha", 1), ("beta", 2), ("gamma", 3)] {
                    let row = rows.iter().find(|row| row["run_id"] == id).unwrap();
                    assert_eq!(row["attempt_id"], "attempt-001");
                    assert_eq!(row["state"], "RUNNING");
                    assert_eq!(row["step"], step);
                    assert_eq!(row["latest_metric"], json!({"name":"loss","value":1}));
                    assert_eq!(row["tok_per_sec"], 12.0);
                }
            }
            let (page, elapsed, blocked) = result.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!(blocked, times_out);
            assert_eq!(
                elapsed,
                Duration::from_millis(if legacy { 6 } else { 3 } * cost_ms)
            );
            if !times_out {
                assert_eq!(body, page);
            }
            assert_eq!(expected.get_or_insert_with(|| page.clone()), &page);
            let permits =
                tokio::time::timeout(deadline, app.effect_slots.acquire_many(slots as u32))
                    .await
                    .unwrap()
                    .unwrap();
            drop(permits);
        }
    }

    #[test]
    fn active_list_reuses_one_recent_read_per_row_in_arrival_order() {
        let mut reads = 0;
        let (latest, records) = list_metrics(true, &[], |mode| {
            assert!(matches!(mode, MetricRead::Recent));
            reads += 1;
            Some(vec![
                json!({"name":"tps","step":90,"value":12}),
                json!({"name":"loss","step":2,"value":1}),
            ])
        });
        assert_eq!(reads, 1);
        assert_eq!(latest["step"], 2);
        let records = records.unwrap();
        assert_eq!(records[0]["name"], "tps");
        assert_eq!(records[1], latest);
    }

    #[test]
    fn late_eval_uses_training_progress_even_beyond_the_recent_window() {
        let training = json!({"name":"train/loss","step":100,"status":"VALID"});
        let evaluation = json!({"name":"eval/score","step":50,"status":"VALID"});
        for active in [true, false] {
            for explicit in [true, false] {
                let names = if explicit {
                    vec!["eval/score".into()]
                } else {
                    vec![]
                };
                let (latest, _) = list_metrics(active, &names, |mode| match mode {
                    MetricRead::Recent | MetricRead::Selected(_) => Some(vec![evaluation.clone()]),
                    MetricRead::History => panic!("unexpected full history read"),
                    MetricRead::Latest => Some(vec![training.clone()]),
                });
                assert_eq!(latest, training);
            }
        }
    }
    #[test]
    fn missing_window_preserves_latest_and_history_never_supplies_live_state() {
        for window in [None, Some(vec![])] {
            let (latest, records) = list_metrics(true, &[], |mode| match mode {
                MetricRead::Recent => window.clone(),
                MetricRead::Latest => Some(vec![json!({"step":7})]),
                MetricRead::History | MetricRead::Selected(_) => panic!("unexpected history read"),
            });
            assert_eq!(latest["step"], 7);
            assert_eq!(records, window);
        }
        for active in [true, false] {
            let (latest, records) = list_metrics(active, &["loss".into()], |mode| match mode {
                MetricRead::Selected(_) => Some(vec![json!({"step":99})]),
                MetricRead::History => panic!("unexpected full history read"),
                MetricRead::Latest => Some(vec![json!({"step":7})]),
                MetricRead::Recent => panic!("unexpected recent read"),
            });
            assert_eq!(latest["step"], 7);
            assert_eq!(records.unwrap()[0]["step"], 99);
        }
        let (_, records) = list_metrics(false, &[], |mode| {
            assert!(matches!(mode, MetricRead::Latest));
            None
        });
        assert!(records.is_none());
    }
}

//! Read one Run or preparation into a list row.
use super::*;
use crate::api::reading::cloud_outputs_confirmed;

// The manifest fingerprint covers neither log window updates nor journal appends.
fn cache_terminal_row(kind: RunKind, state: &str) -> bool {
    kind != RunKind::Cloud || state != "SUCCEEDED"
}

#[test]
fn cloud_success_without_required_metrics_must_recheck_the_exchange() {
    let mut meta = serde_json::json!({"attempt_id":"attempt-001","state":"SUCCEEDED",
        "run_state":"SUCCEEDED"});
    let read = |meta: &Value| {
        cloud_list_state(meta, "UNKNOWN", Some("attempt-001"), None, |_| {
            panic!("no metric history required")
        })
    };
    let first = read(&meta);
    assert_eq!(first, "SUCCEEDED");
    assert!(!cache_terminal_row(RunKind::Cloud, &first));
    assert!(cache_terminal_row(RunKind::Slurm, &first));
    assert!(cache_terminal_row(RunKind::Cloud, "FAILED"));
    let mut stale = meta.clone();
    stale["attempt_id"] = Value::from("attempt-002");
    assert_eq!(read(&stale), "UNVERIFIED");
    meta["run_state"] = Value::from("UNVERIFIED");
    assert_eq!(read(&meta), "UNVERIFIED");
}

fn cloud_list_state(
    meta: &Value,
    fallback: &str,
    attempt: Option<&str>,
    contract: Option<&Value>,
    history: impl FnOnce(&str) -> Result<Vec<Value>, Error>,
) -> String {
    let state = meta["run_state"]
        .as_str()
        .or_else(|| meta["state"].as_str())
        .unwrap_or(fallback)
        .to_uppercase();
    if state != "SUCCEEDED" {
        return state;
    }
    let Some(id) = attempt else {
        return "UNVERIFIED".into();
    };
    if meta["run_state"] == "SUCCEEDED"
        && meta["attempt_id"] == id
        && contract
            .is_none_or(|c| cloud_outputs_confirmed(c, meta, || history(id)).unwrap_or(false))
    {
        state
    } else {
        "UNVERIFIED".into()
    }
}

#[test]
fn cloud_list_and_detail_check_the_same_required_training_history() {
    use serde_json::json;
    let contract = json!({"protocol_id":"fixture","metrics_schema":{
        "definitions":{"loss":{"unit":"u","required":true},"rate":{"unit":"u"}}
    }});
    let point = |name: &str, step: u64, protocol: &str| {
        ml_exp_core::metrics::observations(
            &json!({"name":name,"unit":"u","step":step,"value":1,"protocol_id":protocol}),
            &contract["metrics_schema"],
            Some("fixture"),
            Some("training"),
        )
        .unwrap()
        .remove(0)
    };
    let first = point("loss", 1, "fixture");
    let wrong = point("loss", 2, "other");
    assert_eq!(first["status"], "VALID");
    assert_eq!(wrong["status"], "FAILED");
    assert_eq!(wrong["error"], "PROTOCOL_MISMATCH");
    let id = "attempt-001";
    let importer = ml_exp_core::records::JsonlImporter::new("metrics.jsonl", json!({})).unwrap();
    let (importer, _) = importer
        .feed(
            br#"{"name":"loss","unit":"u","step":1,"value":1}
{"step":2,"value":
"#,
        )
        .unwrap();
    let counts = importer.finish().unwrap().counts;
    assert_eq!(counts.records, 1);
    assert_eq!(counts.invalid_lines, 1);
    let mut derived = first.clone();
    derived["source"] = json!("derived-post-hoc");
    let mut assessed_failure = wrong.clone();
    assessed_failure["source"] = json!("derived-post-hoc");
    let mut periodic = first.clone();
    periodic["source"] = json!("periodic-evaluation");
    let check =
        |contract: &Value, rows: Vec<Value>, complete: bool, invalid: u64, expected: &str| {
            let meta = json!({"attempt_id":id,"state":"SUCCEEDED","run_state":"SUCCEEDED",
            "metrics_complete":complete,"metrics_invalid_lines":invalid});
            let mut view = json!({"run_state":"SUCCEEDED",
            "worker_observation":{"metrics_complete":complete,"metrics_invalid_lines":invalid},
            "evidence":{"scheduler":{"source":"native-cloud-outbox","attempt_id":id,
                "state":"SUCCEEDED","detail":{"run_state":"SUCCEEDED",
                    "training_diagnostic":"EMPTY_TRAINING_LOGS"}}}});
            let listed = cloud_list_state(&meta, "UNKNOWN", Some(id), Some(contract), |attempt| {
                assert_eq!(attempt, id);
                Ok(rows.clone())
            });
            assert!(
                crate::api::reading::verify_cloud_outputs(&mut view, id, contract, || Ok(rows))
                    .is_ok()
            );
            assert_eq!(view["run_state"], expected);
            assert_eq!(listed, expected);
            let scheduler = &view["evidence"]["scheduler"];
            assert_eq!(scheduler["state"], "SUCCEEDED");
            assert_eq!(scheduler["detail"]["run_state"], expected);
            if expected == "UNVERIFIED" {
                assert_eq!(
                    scheduler["detail"]["training_diagnostic"],
                    "REQUIRED_METRICS_UNVERIFIED"
                );
            }
        };
    let invalid = counts.invalid_lines;
    let early = vec![first.clone(), point("rate", 2, "fixture")];
    for (rows, complete, invalid, expected) in [
        (early, true, 0, "UNVERIFIED"),
        (vec![], true, 0, "UNVERIFIED"),
        (vec![derived], true, 0, "UNVERIFIED"),
        (vec![periodic], true, 0, "UNVERIFIED"),
        (vec![first.clone(), assessed_failure], true, 0, "SUCCEEDED"),
        (vec![first.clone(), wrong], true, 0, "UNVERIFIED"),
        (vec![first.clone()], false, 0, "UNVERIFIED"),
        (vec![first.clone()], true, invalid, "UNVERIFIED"),
        (vec![first.clone()], true, 0, "SUCCEEDED"),
        (
            vec![first, point("loss", 2, "fixture")],
            true,
            0,
            "SUCCEEDED",
        ),
    ] {
        check(&contract, rows, complete, invalid, expected);
    }
    check(
        &json!({"metrics_schema":{"definitions":{}}}),
        vec![],
        true,
        0,
        "SUCCEEDED",
    );
    let mut conditional = contract;
    conditional["metrics_schema"]["definitions"]["loss"]["required_when"] =
        json!({"dataset_id":"validation"});
    check(&conditional, vec![], true, 0, "SUCCEEDED");
}

impl Api {
    /// Read one Run and its scheduler evidence into a list row. `None` when it is
    /// unavailable or a filter already excludes it.
    pub(super) fn hydrate_run(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
        reference: &RunRef,
        fingerprint: u128,
        include_cloud_action: bool,
    ) -> Option<HydratedRow> {
        let group_filter = query.group.as_deref();
        let executor_filter = query.executor.as_deref();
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
        let slot_filter = executor_filter.filter(|wanted| executor.as_deref() != Some(*wanted));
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
            let meta = self.cloud.as_ref().and_then(|cloud| {
                let result = if include_cloud_action {
                    cloud.run_list_meta(project, &reference.run_id, attempt_id.as_deref())
                } else {
                    cloud.run_list_meta_filtered(
                        project,
                        &reference.run_id,
                        attempt_id.as_deref(),
                        slot_filter,
                    )
                };
                result.ok().flatten()
            });
            match meta {
                Some(meta) => {
                    if attempt_id.is_none() {
                        attempt_id = meta["attempt_id"].as_str().map(str::to_owned);
                    }
                    state = cloud_list_state(
                        &meta,
                        &state,
                        attempt_id.as_deref(),
                        snapshot.run.metadata.get("evaluation"),
                        |id| self.training_metrics(&snapshot, id),
                    );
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
                    started_at = cloud_start(&meta);
                    end_at = meta["finished_at"]
                        .as_str()
                        .or_else(|| meta["worker_observed_at"].as_str())
                        .map(str::to_owned);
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
                None if state.eq_ignore_ascii_case("SUCCEEDED") => state = "UNVERIFIED".into(),
                None => {}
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
                    if st != "UNCONFIRMED" || matches!(state.as_str(), "UNKNOWN" | "NOT_SUBMITTED")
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
                        "RUNNING" | "SUCCEEDED" | "FAILED" | "TIMEOUT" | "CANCELLED" | "PREEMPTED"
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
        if is_terminal && cache_terminal_row(kind, &entry.state) {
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
    }

    /// Preparations that have no Run yet.
    pub(super) fn pending_candidates(
        &self,
        project: &str,
        query: &ProjectRunsQuery,
        now_unix: f64,
        materialized_run_ids: &std::collections::HashSet<&str>,
        candidates: &mut Vec<Candidate<'_>>,
    ) {
        let states = query.states.as_ref();
        let prefix = query.prefix.as_deref();
        let group_filter = query.group.as_deref();
        let executor_filter = query.executor.as_deref();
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
    }
}

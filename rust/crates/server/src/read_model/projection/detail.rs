//! Evidence layers and the detail of a Run.
use super::*;

pub(super) fn model_detail(record: &Value, normalized: bool, contract: &Value) -> Result<Value> {
    let normalized_record;
    let empty = json!({});
    let record = if normalized {
        record
    } else if record.get("name").is_some() {
        normalized_record = ml_exp_core::metrics::observations(
            record,
            contract.get("metrics_schema").unwrap_or(&empty),
            contract["protocol_id"].as_str(),
            None,
        )?
        .into_iter()
        .next()
        .ok_or(Error::Evidence)?;
        &normalized_record
    } else {
        record
    };
    let fields = record.as_object().ok_or(Error::Evidence)?;
    let mut detail = Map::new();
    for (key, value) in fields {
        if key == "timestamp" {
            continue;
        }
        if value.is_number() && ml_exp_core::metrics::finite(value)
            || [
                "name",
                "unit",
                "value",
                "status",
                "step",
                "epoch",
                "protocol_id",
                "checkpoint_id",
                "dataset_id",
                "variant_id",
                "numerator",
                "denominator",
                "summary",
            ]
            .contains(&key.as_str())
                && (value.is_null() || value.is_boolean() || value.is_string() || value.is_number())
        {
            detail.insert(key.clone(), value.clone());
        }
    }
    let mut detail = Value::Object(detail);
    clean_record_metadata(&mut detail);
    Ok(detail)
}

pub(super) fn layers(
    snapshot: &Snapshot,
    attempt: &AttemptSnapshot,
    now: f64,
    live: Option<LiveMetrics<'_>>,
) -> Result<Value> {
    if let Some(live) = live.as_ref() {
        let contract = snapshot
            .run
            .metadata
            .get("evaluation")
            .filter(|value| value.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        if live.complete {
            super::super::validate_journal_observations(live.records, &contract)?;
        }
    }
    let status_doc = scheduler(snapshot, attempt);
    let status = map(status_doc);
    let scheduler_state = status["state"].clone();
    let scope = LayerScope {
        attempt_id: &attempt.attempt_id,
        scheduler_state: &scheduler_state,
        now,
    };
    let mut detail = take(
        status.as_object().ok_or(Error::Evidence)?,
        &[
            "raw_state",
            "backend",
            "backend_job_id",
            "partition",
            "elapsed",
            "exit_code",
            "reason",
            "pending_reason",
        ],
    );
    if status["detail"]["queue"].is_object() {
        detail["queue"] = status["detail"]["queue"].clone();
    }
    let mut scheduler_layer = layer(
        scheduler_state.clone(),
        observed(status_doc, &["observed_at", "updated_at", "finished_at"]),
        source(status_doc),
        detail,
        "scheduler",
        &scope,
    );
    let collection_doc = &attempt.collection;
    let collected = map(&attempt.collection);
    let collection_time = first_present(&[
        collected["observed_at"].clone(),
        collected["collected_at"].clone(),
    ]);
    let worker_state = collected["worker_state"].clone();
    let process_state = collected["process_state"].clone();
    scheduler_layer["evidence_availability"] = evidence_view(status_doc);
    let mut worker = layer(
        worker_state,
        first_present(&[
            collected["worker_observed_at"].clone(),
            collection_time.clone(),
        ]),
        evidence_view(&attempt.collection)["source"].clone(),
        json!({}),
        "worker",
        &scope,
    );
    worker["evidence_availability"] = evidence_view(&attempt.collection);
    let mut process = layer(
        process_state,
        first_present(&[
            collected["process_evidence"]["observed_at"].clone(),
            collected["process_observed_at"].clone(),
            collection_time,
        ]),
        evidence_view(&attempt.collection)["source"].clone(),
        take(
            collected["process_evidence"]
                .as_object()
                .unwrap_or(&Map::new()),
            &[
                "exit_code",
                "return_code",
                "termination_signal",
                "launch_error",
                "observed",
                "pid",
                "process_running",
            ],
        ),
        "process",
        &scope,
    );
    process["evidence_availability"] = evidence_view(&attempt.collection);
    let model = if let Some((record, source, normalized)) = metric_last(attempt, live)? {
        let detail = model_detail(
            &record,
            normalized,
            snapshot
                .run
                .metadata
                .get("evaluation")
                .unwrap_or(&json!({})),
        )?;
        let state = record
            .get("step")
            .filter(|v| !v.is_null())
            .map(|v| json!(format!("step {}", json_text(v))))
            .unwrap_or_else(|| json!("present"));
        let mut value = layer(
            state,
            record.get("timestamp").cloned().unwrap_or(Value::Null),
            source,
            detail,
            "model",
            &scope,
        );
        value["not_a_heartbeat"] = json!(true);
        value["history_truncated"] = json!(attempt.metrics.truncated);
        value["history_diagnostics"] = json!(attempt.metrics.diagnostics);
        value
    } else {
        layer(
            collected["model_state"].clone(),
            observed(collection_doc, &["model_observed_at"]),
            source(collection_doc),
            json!({}),
            "model",
            &scope,
        )
    };
    Ok(
        json!({"scheduler":scheduler_layer,"worker":worker,"process":process,"model":model,"evaluation":empty_layer()}),
    )
}

pub(super) fn assessment(snapshot: &Snapshot, attempt: &AttemptSnapshot) -> Result<Value> {
    let collected = map(&attempt.collection);
    let status_doc = scheduler(snapshot, attempt);
    let mut context = AssessmentContext::new(&attempt.attempt_id);
    context.attempt_state = first(&[state(attempt), field(status_doc, "state")])
        .as_str()
        .map(str::to_owned);
    context.attempt_started_at = first_present(&[
        field(status_doc, "started_at"),
        attempt
            .manifest
            .metadata
            .get("started_at")
            .cloned()
            .unwrap_or(Value::Null),
    ]);
    context.observed_at = first_present(&[
        collected["observed_at"].clone(),
        collected["collected_at"].clone(),
    ]);
    for domain in ["process", "worker", "scheduler"] {
        let time = if domain == "process" {
            first_present(&[
                collected["process_evidence"]["observed_at"].clone(),
                collected["process_observed_at"].clone(),
                context.observed_at.clone(),
            ])
        } else {
            first_present(&[
                collected[format!("{domain}_observed_at")].clone(),
                context.observed_at.clone(),
            ])
        };
        context.domain_observed_at.insert(domain.into(), time);
        context
            .domain_attempt_ids
            .insert(domain.into(), collected["attempt_id"].clone());
        context.domain_evidence_sources.insert(
            domain.into(),
            evidence_view(&attempt.collection)["source"].clone(),
        );
    }
    if field(status_doc, "attempt_id").as_str() == Some(&attempt.attempt_id) {
        context.domain_observed_at.insert(
            "scheduler".into(),
            observed(status_doc, &["observed_at", "updated_at", "finished_at"]),
        );
        context
            .domain_attempt_ids
            .insert("scheduler".into(), json!(attempt.attempt_id));
        context
            .domain_evidence_sources
            .insert("scheduler".into(), source(status_doc));
    }
    // Classification is computed before outward removal, never copied from a
    // producer field into the authoritative response.
    Ok(failures::attempt_failure_evidence_assessment(
        &collected, &context,
    )?)
}

pub fn run_detail(
    snapshot: &Snapshot,
    now_unix: f64,
    live: Option<LiveMetrics<'_>>,
) -> Result<Value> {
    clock(now_unix)?;
    let current = current(snapshot)?;
    if live
        .as_ref()
        .is_some_and(|live| snapshot.current_attempt_id.as_deref() != Some(live.attempt_id))
    {
        return Err(Error::Identity);
    }
    let history_limited = live.as_ref().is_some_and(|live| !live.complete);
    let mut eval_metrics = Map::new();
    let mut eval_steps = std::collections::BTreeMap::new();
    if let Some(live_ref) = live.as_ref() {
        for rec in live_ref.records {
            let Some(name) = rec.get("name").and_then(Value::as_str) else {
                continue;
            };
            let is_eval_or_derived = rec.get("source").and_then(Value::as_str)
                == Some("derived-post-hoc")
                || name.starts_with("eval/");
            if is_eval_or_derived {
                if let Some(val) = rec
                    .get("value")
                    .filter(|v| v.is_number() && ml_exp_core::metrics::finite(v))
                {
                    let step = rec["step"].as_u64().unwrap_or(0);
                    if eval_steps
                        .get(name)
                        .is_none_or(|previous| step >= *previous)
                    {
                        eval_steps.insert(name, step);
                        eval_metrics.insert(name.to_owned(), val.clone());
                    }
                }
            }
        }
    }
    let evidence = if let Some(attempt) = current {
        layers(snapshot, attempt, now_unix, live)?
    } else {
        json!({"scheduler":empty_layer(),"worker":empty_layer(),"process":empty_layer(),"model":empty_layer(),"evaluation":empty_layer()})
    };
    let state = evidence["scheduler"]["state"].clone();
    let failure_assessment = if let Some(attempt) = current {
        assessment(snapshot, attempt)?
    } else {
        json!({"failure_summary":null,"diagnostic_evidence":[]})
    };
    let listing = run_attempts(snapshot)?;
    let mut value = json!({"project":snapshot.project,"run_id":snapshot.run_id,"current_attempt_id":snapshot.current_attempt_id,
        "current_selection_source":snapshot.current_selection_source,"scheduler_state":state,
        "is_terminal":matches!(state.as_str().map(str::to_uppercase).as_deref(),Some("SUCCEEDED"|"FAILED"|"CANCELLED"|"PREEMPTED")),
        "evidence":evidence,"attempts":listing["attempts"],"manifest":snapshot.run,
        "provenance":{"manifest_raw_sha256":snapshot.run.raw_sha256,"manifest_source":snapshot.run.source},
        "latest_metrics":{},"eval_metrics":eval_metrics,"diagnostics":snapshot.diagnostics,"scanned_at":now_unix});
    for key in ["campaign", "role"] {
        value[key] = snapshot
            .run
            .metadata
            .get(key)
            .cloned()
            .unwrap_or(Value::Null);
    }
    // Only daemon assessment may carry a failure_class after sanitizing all
    // producer-controlled metadata. Never re-sanitize and lose this distinction.
    let mut clean = sanitize(&value);
    clean["manifest"]["metadata_redacted"] = json!(true);
    clean["attempts"] = listing["attempts"].clone();
    clean["evidence"]["model"]["detail"] = value["evidence"]["model"]["detail"].clone();
    clean["failure_assessment"] = experiment_redact::redact_json(failure_assessment);
    if history_limited {
        clean["metric_history"] = json!({"complete_read":false,"validated":false,
            "reason":"METRIC_HISTORY_LIMIT","latest_only":true});
    }
    bounded(clean)
}

pub fn attempt_show(snapshot: &Snapshot, attempt_id: &str, now_unix: f64) -> Result<Value> {
    clock(now_unix)?;
    let attempt = exact(snapshot, attempt_id)?;
    let evidence = layers(snapshot, attempt, now_unix, None)?;
    let detail = evidence["model"]["detail"].clone();
    let mut value = sanitize(
        &json!({"scope":{"project":snapshot.project,"scope_type":"attempt","object_id":format!("{}::{attempt_id}",snapshot.run_id)},
        "run_id":snapshot.run_id,"attempt":summary(snapshot,attempt),"run_dir":".","attempt_dir":format!("attempts/{attempt_id}"),
        "manifest":attempt.manifest,"provenance":attempt.provenance,
        "collection":failures::compact_evidence(&map(&attempt.collection)),
        "evidence":evidence,"diagnostics":snapshot.diagnostics,
        "evidence_availability":{"status":evidence_view(&attempt.status),
            "collection":evidence_view(&attempt.collection)}}),
    );
    value["evidence"]["model"]["detail"] = detail;
    value["manifest"]["metadata_redacted"] = json!(true);
    value["failure_assessment"] = experiment_redact::redact_json(assessment(snapshot, attempt)?);
    bounded(value)
}

pub(super) fn loaded(diagnostics: &[crate::experiments::Diagnostic]) -> Result<()> {
    if diagnostics
        .iter()
        .any(|d| d.code == EvidenceProblem::NotLoaded)
    {
        Err(Error::Evidence)
    } else {
        Ok(())
    }
}

//! Recent metrics for Run lists and local Runs.
use super::*;

/// Match the baseline publication-config subset against immutable Run inputs.
/// A matching project/run string alone cannot authorize a copied journal.
pub fn journal_binding_matches(snapshot: &Snapshot, binding: Option<&Value>) -> bool {
    let Some(ml) = binding
        .and_then(|v| v.get("config"))
        .and_then(|v| v.get("ml_expd"))
        .and_then(Value::as_object)
    else {
        return false;
    };
    if ml.get("project").and_then(Value::as_str) != Some(&snapshot.project)
        || ml.get("run_id").and_then(Value::as_str) != Some(&snapshot.run_id)
    {
        return false;
    }
    if ml
        .get("native_run_sha256")
        .is_some_and(|v| v.as_str() != Some(&snapshot.run.raw_sha256))
    {
        return false;
    }
    let definition = &snapshot.run.metadata;
    let same = |left: &Value, right: Option<&Value>| {
        right.is_some_and(|right| {
            match (
                ml_exp_core::canonical::digest(left),
                ml_exp_core::canonical::digest(right),
            ) {
                (Ok(a), Ok(b)) => a == b,
                _ => false,
            }
        })
    };
    for key in [
        "run_id",
        "source_id",
        "image_id",
        "resources",
        "evaluation",
        "parameters",
        "resume_from",
    ] {
        if let Some(value) = definition.get(key) {
            if !same(value, ml.get(key)) {
                return false;
            }
        }
    }
    let runtime = definition
        .get("container")
        .and_then(|v| v.get("runtime_id"))
        .unwrap_or(&Value::Null);
    let backend = definition
        .get("backend")
        .and_then(|v| v.get("kind"))
        .unwrap_or(&Value::Null);
    let inputs = definition
        .get("inputs")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|v| {
                    let fields = ["asset_id", "sha256", "mount_path"]
                        .into_iter()
                        .filter_map(|key| v.get(key).map(|value| (key.to_string(), value.clone())))
                        .collect::<serde_json::Map<String, Value>>();
                    Value::Object(fields)
                })
                .collect()
        })
        .unwrap_or_default();
    same(runtime, ml.get("runtime_id"))
        && same(backend, ml.get("backend"))
        && same(&Value::Array(inputs), ml.get("inputs"))
}

pub(super) fn run_shape_summary(snapshot: &crate::experiments::Snapshot) -> Option<Value> {
    let run_meta = &snapshot.run.metadata;
    let requested_gpus = run_meta.get("resources").and_then(|r| r["gpus"].as_u64())?;
    let min_gpus = run_meta
        .get("native_cloud")
        .and_then(|nc| nc["min_gpus"].as_u64())
        .or_else(|| {
            run_meta
                .get("native_creation")
                .and_then(|nc| nc["min_gpus"].as_u64())
        });
    let mut current_gpus = requested_gpus;
    let mut allocation = run_meta
        .get("native_cloud")
        .and_then(|nc| nc["scheduling"]["allocation"].as_str())
        .map(str::to_owned);
    let mut history = Vec::new();
    let mut prev_gpus = requested_gpus;
    for attempt in &snapshot.attempts {
        let a_meta = &attempt.manifest.metadata;
        let a_gpus = a_meta
            .get("resources")
            .and_then(|r| r["gpus"].as_u64())
            .unwrap_or(prev_gpus);
        if a_gpus != prev_gpus {
            history.push(serde_json::json!({
                "attempt_id": attempt.attempt_id,
                "from_gpus": prev_gpus,
                "to_gpus": a_gpus,
            }));
        }
        prev_gpus = a_gpus;
        if snapshot.current_attempt_id.as_deref() == Some(attempt.attempt_id.as_str()) {
            current_gpus = a_gpus;
            if let Some(alloc) = a_meta
                .get("native_cloud")
                .and_then(|nc| nc["scheduling"]["allocation"].as_str())
            {
                allocation = Some(alloc.to_owned());
            }
        }
    }
    Some(serde_json::json!({
        "gpus": current_gpus,
        "requested_gpus": requested_gpus,
        "min_gpus": min_gpus,
        "allocation": allocation,
        "stepped_down": current_gpus < requested_gpus,
        "history": history,
    }))
}

/// The time limit that a Run was created with.
fn walltime_seconds(run_meta: &serde_json::Map<String, Value>) -> Option<u64> {
    let under = |section: &str| {
        run_meta
            .get(section)
            .and_then(|v| v["walltime_seconds"].as_u64())
    };
    run_meta
        .get("walltime_seconds")
        .and_then(Value::as_u64)
        .or_else(|| under("resources"))
        .or_else(|| under("native_cloud"))
        .or_else(|| {
            run_meta
                .get("backend")
                .and_then(|b| b["time"].as_str())
                .and_then(|t| ml_exp_core::slurm::walltime_seconds(t).ok())
        })
}

/// How long an ended PAI job ran, when that can be true. PAI ends a job at its limit, so
/// more than a few minutes beyond it also holds the queue, or the days until a sync read
/// the files.
pub(super) fn possible_run_time(
    run_meta: &serde_json::Map<String, Value>,
    seconds: u64,
) -> Option<u64> {
    walltime_seconds(run_meta)
        .is_none_or(|limit| seconds <= limit.saturating_add(300))
        .then_some(seconds)
}

impl Api {
    pub(super) fn run_timing_summary(
        &self,
        snapshot: &crate::experiments::Snapshot,
        kind: RunKind,
        project: &str,
        run_id: &str,
        now_unix: f64,
    ) -> Option<Value> {
        let attempt_id = snapshot.current_attempt_id.as_deref();
        let state = read_model::run_summary(snapshot, now_unix)
            .ok()
            .and_then(|v| v["scheduler_state"].as_str().map(str::to_owned))
            .unwrap_or_else(|| "UNKNOWN".into());
        let meta = if kind == RunKind::Cloud {
            self.cloud.as_ref().and_then(|cloud| {
                cloud
                    .run_list_meta(project, run_id, attempt_id)
                    .ok()
                    .flatten()
            })
        } else {
            self.submissions.as_ref().and_then(|slurm| {
                slurm
                    .run_list_meta(project, run_id, attempt_id)
                    .ok()
                    .flatten()
            })
        };
        Self::timing_from_meta(
            &snapshot.run.metadata,
            kind,
            attempt_id,
            state,
            meta.as_ref(),
            now_unix as i64,
        )
    }

    pub(super) fn timing_from_meta(
        run_meta: &serde_json::Map<String, Value>,
        kind: RunKind,
        attempt_id: Option<&str>,
        mut state: String,
        meta: Option<&Value>,
        now_i: i64,
    ) -> Option<Value> {
        let parse_rfc3339 = |raw: Option<&str>| -> Option<i64> {
            let s = raw?;
            time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                .ok()
                .map(|dt| dt.unix_timestamp())
        };
        let mut created_at = run_meta
            .get("created_at")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut agent_timing = Value::Null;
        let mut slurm_elapsed = None;
        let mut confirmation_wait = None;
        let mut confirmation_reason = Value::Null;
        let mut attempt_created = None;
        let mut started_at: Option<String> = None;
        let mut finished_at: Option<String> = None;
        // A submission can start well before the scheduler gives the job its machines.
        let scheduler_clock = kind == RunKind::Slurm || (kind != RunKind::Cloud && meta.is_some());
        let mut submission_started_at = None;
        if let Some(meta) = meta.filter(|m| {
            kind == RunKind::Cloud
                || attempt_id.is_some_and(|id| m["attempt_id"].as_str() == Some(id))
        }) {
            if let Some(st) = meta["state"].as_str() {
                state = st.to_uppercase();
            }
            if created_at.is_none() {
                created_at = meta["created_at"].as_str().map(str::to_owned);
            }
            submission_started_at = meta["started_at"].as_str();
            if kind == RunKind::Cloud {
                agent_timing = meta["agent_timing"].clone();
                attempt_created = meta["created_at"].as_str().map(str::to_owned);
                started_at = meta["running_at"].as_str().map(str::to_owned);
                finished_at = meta["finished_at"]
                    .as_str()
                    .or_else(|| meta["worker_observed_at"].as_str())
                    .map(str::to_owned);
            } else if meta["run_state"] == "UNCONFIRMED"
                && matches!(state.as_str(), "UNKNOWN" | "NOT_SUBMITTED")
            {
                confirmation_reason = meta["confirmation_reason"].clone();
                let start = parse_rfc3339(submission_started_at)?;
                confirmation_wait = now_i.checked_sub(start).and_then(|s| u64::try_from(s).ok());
            } else {
                slurm_elapsed = meta["elapsed_seconds"].as_u64();
            }
        }
        let walltime_seconds = walltime_seconds(run_meta);

        if created_at.is_none()
            && started_at.is_none()
            && walltime_seconds.is_none()
            && slurm_elapsed.is_none()
            && confirmation_wait.is_none()
        {
            return None;
        }

        let created_ts = parse_rfc3339(attempt_created.as_deref().or(created_at.as_deref()));
        let started_ts = parse_rfc3339(started_at.as_deref());
        let finished_ts = parse_rfc3339(finished_at.as_deref());
        let is_running = state == "RUNNING";
        let is_queued = matches!(
            state.as_str(),
            "QUEUED"
                | "PENDING"
                | "STARTING"
                | "BUILDING"
                | "PREPARING_IMAGE"
                | "AWAITING_SUBMISSION"
        );
        let is_terminal = matches!(
            state.as_str(),
            "SUCCEEDED" | "FAILED" | "CANCELLED" | "PREEMPTED" | "TIMEOUT"
        );

        let enqueued = parse_rfc3339(agent_timing["enqueued_at"].as_str());
        let claimed = parse_rfc3339(agent_timing["claimed_at"].as_str());
        if agent_timing.is_object() {
            started_at = agent_timing["claimed_at"].as_str().map(str::to_owned);
        }
        let started_ts = if agent_timing.is_object() {
            claimed
        } else {
            started_ts
        };
        let created_ts = if agent_timing.is_object() {
            enqueued
        } else {
            created_ts
        };
        let queued_seconds = match (created_ts, started_ts) {
            (Some(c), Some(s)) if !is_queued => (s >= c).then_some((s - c) as u64),
            (Some(c), _) if is_queued => (now_i >= c).then_some((now_i - c) as u64),
            _ => None,
        };
        let running_seconds = if agent_timing.is_object() && claimed.is_none() {
            None
        } else if is_running && scheduler_clock {
            slurm_elapsed
        } else if is_running {
            // A cloud job without a start time may have waited in the queue until just now.
            started_ts
                .or(created_ts.filter(|_| kind != RunKind::Cloud))
                .and_then(|s| (now_i >= s).then_some((now_i - s) as u64))
        } else if is_terminal && kind != RunKind::Cloud {
            slurm_elapsed
        } else if is_terminal {
            let submitted_ts = parse_rfc3339(submission_started_at);
            match (started_ts.or(submitted_ts).or(created_ts), finished_ts) {
                (Some(s), Some(e)) if e >= s && agent_timing.is_object() => Some((e - s) as u64),
                (Some(s), Some(e)) if e >= s => possible_run_time(run_meta, (e - s) as u64),
                _ => None,
            }
        } else {
            None
        };
        let remaining_seconds = match (is_running, walltime_seconds, running_seconds) {
            (true, Some(limit), Some(ran)) => Some(limit.saturating_sub(ran)),
            _ => None,
        };

        let mut timing = serde_json::json!({
            "created_at": created_at,
            "started_at": started_at,
            "finished_at": if is_terminal { finished_at } else { None },
            "walltime_seconds": walltime_seconds,
            "attempt_id":attempt_id,
            "agent_reason":agent_timing["reason"],
            "enqueued_at":agent_timing["enqueued_at"],
            "confirmation_wait_seconds": confirmation_wait,
            "confirmation_reason": confirmation_reason,
            "queued_seconds": queued_seconds,
            "running_seconds": running_seconds,
            "remaining_seconds": remaining_seconds,
        });
        if let Some(start) = submission_started_at {
            timing["submission_started_at"] = Value::from(start);
        }
        Some(timing)
    }
}

impl Api {
    pub fn with_administration(
        mut self,
        service: Arc<crate::administration::Service>,
    ) -> Result<Self, read_config::Error> {
        if !service.matches(&self.registry_root) {
            return Err(read_config::Error);
        }
        self.administration = Some(service);
        Ok(self)
    }
    pub fn administration(&self) -> Option<Arc<crate::administration::Service>> {
        self.administration.clone()
    }
}

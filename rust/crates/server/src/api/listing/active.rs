//! Active Runs and the metric columns of a list.
use super::*;

impl Api {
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
                    "awaiting_submission",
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
        // Each page is cut to the limit. These count every match.
        let mut total_matched: u64 = 0;
        let mut usage = Usage::default();
        for project in &known {
            projects_scanned += 1;
            let page = self.project_page(
                project,
                &per_project_query,
                now_unix,
                &mut usage,
                |snapshot, attempt, mode| self.journal_metrics(snapshot, attempt, mode).ok(),
            );
            if let Ok(doc) = page {
                total_matched += doc["total_matched"].as_u64().unwrap_or(0);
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

        let mut summary = usage.json(total_matched);
        if query.all_states {
            // Ended Runs hold no GPUs, and a list of all Runs does not read most of them.
            let active = ActiveRunsQuery {
                limit: 1,
                include_expired: false,
                states: None,
                all_states: false,
                group: query.group.clone(),
                executor: query.executor.clone(),
                project: query.project.clone(),
            };
            summary = self.active_runs(&active, now_unix)?["summary"].take();
            summary["total_runs"] = Value::from(total_matched);
        }

        all_rows.truncate(query.limit);
        let payload = serde_json::json!({
            "runs": all_rows,
            "total_matched": total_matched,
            "projects_scanned": projects_scanned,
            "group": query.group,
            "executor": query.executor,
            "project": query.project,
            "summary": summary,
        });
        read_model::encoded_size(&payload)?;
        Ok(payload)
    }
}

pub(super) fn list_metrics(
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

pub(super) fn is_throughput_metric(name: &str) -> bool {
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

pub(super) fn extract_total_steps(metadata: &serde_json::Map<String, Value>) -> Option<u64> {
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

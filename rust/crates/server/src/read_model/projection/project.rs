//! The summary of a project.
use super::*;

/// Public project-list DTO matches the established REST array member shape.
/// This read service has no collector and makes no collector observations.
pub fn project_summary(project: &str, title: &str, rows: &[Value]) -> Result<Value> {
    ml_exp_core::identity::validate_id(project).map_err(why!(Error::Identity))?;
    if title.chars().count() > 2000 {
        return Err(Error::OutputLimit);
    }
    let mut counts = Map::new();
    let mut ids = BTreeSet::new();
    let mut attention = 0usize;
    for row in rows {
        if row["project"] != project || !ids.insert(row["run_id"].as_str().ok_or(Error::Identity)?)
        {
            return Err(Error::Identity);
        }
        let state = match row["scheduler_state"].as_str() {
            Some(s) if !s.is_empty() => s,
            None if !row["scheduler_state"].is_null() => return Err(Error::Evidence),
            _ => "UNKNOWN",
        };
        let count = counts.get(state).and_then(Value::as_u64).unwrap_or(0) + 1;
        counts.insert(state.into(), json!(count));
        if matches!(state.to_uppercase().as_str(), "FAILED" | "PREEMPTED") {
            attention += 1;
        }
        match row["evidence_stale"].as_bool() {
            Some(true) => attention += 1,
            Some(false) => {}
            None => return Err(Error::Evidence),
        }
    }
    bounded(experiment_redact::redact_json(
        json!({"project":project,"title":title,"run_counts":counts,"attention_count":attention}),
    ))
}

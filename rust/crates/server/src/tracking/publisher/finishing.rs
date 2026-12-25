//! Finish a W&B Run and save the cursor.
use super::*;

/// Finish the W&B Run: `finished` for a Run that succeeded, `failed` otherwise. A Run that
/// a later scope continued shows that scope's end, which it sets itself when it comes.
pub(super) fn finish(
    visit: &Visit<'_, '_>,
    runtime: &Runtime,
    session: &mut Session,
    saved: &mut Saved,
    mut job: Value,
    exit_code: i32,
    cancelled: &AtomicBool,
) -> Result<Next> {
    let shown = match &visit.later {
        None => Some(i64::from(exit_code)),
        Some(later) if later["remote_finished"] == true => {
            Some(later["last_exit"].as_i64().unwrap_or(exit_code.into()))
        }
        Some(_) => None,
    };
    if let Some(shown) = shown {
        job["operation"] = json!("finish");
        job["exit_code"] = json!(shown);
        let finished = session.call(runtime, &job, cancelled)?;
        if finished["finished"] != true {
            return Err(Error::Transport);
        }
    }
    saved.ever_opened = true;
    saved.finished_through = Some(visit.total);
    saved.last_exit = Some(exit_code);
    saved.remote_finished = true;
    saved.state.finished = true;
    save(visit, saved, "FINISHED", None)?;
    Ok(Next::Idle)
}

/// Every name this journal summarizes. The SDK deletes only those it holds, so
/// a name with no valid value loses its stale summary and other keys stay.
pub(super) fn summary_names(display: &Value) -> Vec<String> {
    let names: BTreeSet<_> = display["series"]
        .as_object()
        .into_iter()
        .flat_map(|series| series.values())
        .filter_map(|row| row["result"].as_str().map(String::from))
        .collect();
    names.into_iter().collect()
}

pub(super) fn history_error(error: tracking::Error) -> Error {
    match error {
        tracking::Error::Display(code @ "DISPLAY_NAME_CONFLICT") => Error::Publication(code),
        _ => Error::Publication("JOURNAL_HISTORY_PROJECTION_INVALID"),
    }
}

pub(super) fn advance(visit: &Visit<'_, '_>, through: i64, display: bool) -> Result<()> {
    visit
        .store
        .advance_publication(
            visit.guard,
            visit.scope,
            visit.wandb_id,
            through,
            display,
            visit.at,
        )
        .map_err(why!(Error::Storage))
}

pub(super) fn save(
    visit: &Visit<'_, '_>,
    saved: &Saved,
    status: &str,
    error: Option<&str>,
) -> Result<()> {
    visit
        .store
        .save_publication_state(
            visit.guard,
            visit.scope,
            &serde_json::to_value(saved).map_err(why!(Error::Identity))?,
            status,
            error,
            visit.at,
        )
        .map_err(why!(Error::Storage))
}

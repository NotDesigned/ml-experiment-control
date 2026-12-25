//! Errors that end a publication.
use super::*;

/// A refused write to a run MLflow no longer has, or has deleted, means a person
/// removed it. It is never recreated: a partial copy under the same name would
/// mislead, so the scope stops and says why. MLflow deletes the runs of a deleted
/// experiment too, and restores them with it, so that is only a reason to wait.
pub(super) fn delivery_error(
    runtime: &Runtime,
    experiment: &str,
    run: &str,
    error: Error,
) -> Error {
    if !matches!(error, Error::NotFound | Error::Rejected) {
        return error;
    }
    match runtime.client.get_run(run) {
        Ok(None) => Error::RunMissing,
        Ok(Some(found)) if found["info"]["lifecycle_stage"] == "deleted" => {
            match runtime.client.experiment_by_name(experiment) {
                Ok(Some((_, stage))) if stage == "deleted" => Error::ExperimentDeleted,
                Ok(_) => Error::RunMissing,
                Err(other) => other,
            }
        }
        Ok(Some(_)) => error,
        Err(other) => other,
    }
}

pub(super) fn stop_if_missing(
    store: &Store,
    guard: &RecordGuard<'_>,
    scope: &str,
    state: &mut State,
    error: Error,
) -> Result<()> {
    if error != Error::RunMissing {
        return Err(error);
    }
    state.status = STOPPED.into();
    state.error = Some(error.code().into());
    save(store, guard, scope, state)
}

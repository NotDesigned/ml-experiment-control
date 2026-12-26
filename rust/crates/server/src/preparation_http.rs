use crate::{
    AppState, api,
    backends::{
        cloud::service::{Continue, ExternalExecutors},
        slurm::service as slurm,
    },
    error::Error,
    http_effect::{self, OnTimeout},
    runs::{self, Owner},
};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, RawQuery, State},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::sync::Arc;

mod auto_submit;
#[doc(hidden)]
pub use auto_submit::AutoSubmit;
pub use auto_submit::start_auto_submit_worker;

fn invalid() -> Error {
    Error {
        status: 422,
        code: "INVALID_EXPERIMENT_PREPARATION",
        detail: "invalid experiment configuration or exact preparation identity",
    }
}

fn cloud_preparation_missing(error: &crate::backends::cloud::Error) -> bool {
    error.code == "CLOUD_SUBMISSION_NOT_FOUND"
}
fn external(slurm: &Option<Arc<slurm::Service>>) -> Option<ExternalExecutors> {
    slurm.as_deref().map(|service| ExternalExecutors {
        executors: service.executors(),
        code_delivery: service.code_executors(),
    })
}
pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/runs/{project}/{run}/preparation", get(discover))
        .route(
            "/api/projects/{project}/experiment-preparations",
            post(prepare),
        )
        .route(
            "/api/projects/{project}/experiment-preparations/{identity}",
            get(show),
        )
        .route(
            "/api/projects/{project}/experiment-preparations/{identity}/continue",
            post(advance),
        )
        .route(
            "/api/projects/{project}/experiment-preparations/{identity}/cancel",
            post(cancel),
        )
        .route(
            "/api/projects/{project}/experiment-preparations/{identity}/auto-submit",
            post(arm_auto_submit),
        )
        .layer(DefaultBodyLimit::max(128 * 1024))
}
async fn discover(
    State(state): State<Arc<AppState>>,
    Path((project, run)): Path<(String, String)>,
    RawQuery(query): RawQuery,
) -> http_effect::Reply {
    if api::no_parameters(query.as_deref()).is_err() {
        return Err(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, now| {
        let preparation = match api.cloud() {
            Some(cloud) => cloud.experiment_for_run(&project, &run)?,
            None => None,
        };
        if let Some(value) = preparation {
            return Ok(value);
        }
        if let Some(slurm) = api.submissions() {
            if let Some(value) = slurm.experiment_for_run(&project, &run)? {
                return Ok(value);
            }
        }
        let now = http_effect::rfc3339(now, invalid())?;
        match api.run_owner(&project, &run)? {
            Owner::Cloud(cloud) => cloud.for_run(&project, &run, &now).map_err(Into::into),
            Owner::Slurm(slurm) => slurm.for_run(&project, &run, &now).map_err(Into::into),
        }
    })
    .await
}
async fn prepare(
    State(state): State<Arc<AppState>>,
    Path(project): Path<String>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> http_effect::Reply {
    if api::no_parameters(query.as_deref()).is_err() {
        return Err(invalid());
    }
    let request: ml_exp_core::preparation::Request =
        ml_exp_core::json::object(&body).ok_or_else(invalid)?;
    request.validate(&project).map_err(|reason| Error {
        status: 422,
        code: "INVALID_EXPERIMENT_PREPARATION",
        detail: reason,
    })?;
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        if let Some(slurm) = api.submissions() {
            let run = request
                .resolve(&project, &format!("sha256:{}", "0".repeat(64)))
                .map_err(|_| invalid())?;
            if slurm.accepts(&run.executor) {
                slurm
                    .check_state_sources(&project, &run)
                    .map_err(crate::submission_http::creation_failure)?;
            }
        }
        if let Some(cloud) = api.cloud() {
            return cloud
                .experiment_prepare(&project, request, external(&api.submissions()).as_ref())
                .map_err(Into::into);
        }
        if request.runtime.is_none() {
            if let Some(slurm) = api.submissions() {
                return slurm
                    .experiment_prepare(&project, request)
                    .map_err(Into::into);
            }
        }
        api.cloud_only()?
            .experiment_prepare(&project, request, external(&api.submissions()).as_ref())
            .map_err(Into::into)
    })
    .await
}
async fn show(
    State(state): State<Arc<AppState>>,
    Path((project, id)): Path<(String, String)>,
    RawQuery(query): RawQuery,
) -> http_effect::Reply {
    if api::no_parameters(query.as_deref()).is_err() {
        return Err(invalid());
    }
    http_effect::execute(state, OnTimeout::NoEffect, move |api, _| {
        if let Some(cloud) = api.cloud() {
            match cloud.experiment_status(&project, &id) {
                Ok(value) => return Ok(value),
                Err(error) if !cloud_preparation_missing(&error) => {
                    return Err(error.into());
                }
                Err(_) => {}
            }
        }
        if let Some(slurm) = api.submissions() {
            return slurm.experiment_status(&project, &id).map_err(Into::into);
        }
        api.cloud_only()?
            .experiment_status(&project, &id)
            .map_err(Into::into)
    })
    .await
}
async fn advance(
    State(state): State<Arc<AppState>>,
    Path((project, id)): Path<(String, String)>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> http_effect::Reply {
    if api::no_parameters(query.as_deref()).is_err() {
        return Err(invalid());
    }
    let confirmation = format!("PREPARE {id}");
    if ml_exp_core::json::mapping(&body).ok().map(Value::Object)
        != Some(json!({"confirmation":confirmation}))
    {
        return Err(invalid());
    }
    http_effect::execute(state, OnTimeout::RunCreate, move |api, _| {
        let (now, transition) = crate::projects::transition_context()?;
        let timestamp =
            time::OffsetDateTime::parse(&now, &time::format_description::well_known::Rfc3339)
                .map_err(|_| invalid())?;
        let expires = (timestamp + time::Duration::minutes(30))
            .format(&time::format_description::well_known::Rfc3339)
            .map_err(|_| invalid())?;
        let context = runs::Context {
            now: &now,
            expires: &expires,
            transition_id: &transition,
        };
        if let Some(cloud) = api.cloud() {
            match cloud.experiment_status(&project, &id) {
                Ok(_) => {}
                Err(error) if cloud_preparation_missing(&error) => {
                    if let Some(slurm) = api.submissions() {
                        let _guard = Transition::claim(api, &id)?;
                        return slurm
                            .experiment_continue(&project, &id, &confirmation, context)
                            .map_err(Into::into);
                    }
                }
                Err(error) => return Err(error.into()),
            }
        } else if let Some(slurm) = api.submissions() {
            let _guard = Transition::claim(api, &id)?;
            return slurm
                .experiment_continue(&project, &id, &confirmation, context)
                .map_err(Into::into);
        }
        // The server may be sending this very job. Its client then sees the result, and does
        // not send the same Submission beside it.
        match Transition::wait(api, &id) {
            Ok(guard) => guard.advance(&project, context),
            Err(busy) => {
                let view = api.cloud_only()?.experiment_status(&project, &id)?;
                if view["submission"].is_null() {
                    Err(busy)
                } else {
                    Ok(view)
                }
            }
        }
    })
    .await
}

// A cloud preparation can hand off to Slurm after releasing its storage lock.
// Serialize cancellation with both continuation paths across that handoff.
// The server also holds it while it sends an armed Submission.
// Never hold a mutex during a build, backend I/O or reconciliation.
struct Transition<'a> {
    api: &'a api::Api,
    id: &'a str,
}
impl Drop for Transition<'_> {
    fn drop(&mut self) {
        if let Ok(mut active) = self.api.advancing_preparations.lock() {
            active.remove(self.id);
        }
    }
}
impl<'a> Transition<'a> {
    fn claim(api: &'a api::Api, id: &'a str) -> Result<Self, Error> {
        let busy = Error {
            status: 503,
            code: "CLOUD_RUN_BUSY",
            detail: "preparation is advancing, check status and retry",
        };
        if !api
            .advancing_preparations
            .lock()
            .map_err(|_| busy)?
            .insert(id.to_owned())
        {
            return Err(busy);
        }
        Ok(Self { api, id })
    }

    /// Wait a little for whoever holds it, as for the service lock.
    fn wait(api: &'a api::Api, id: &'a str) -> Result<Self, Error> {
        for _ in 0..50 {
            if let Ok(claimed) = Self::claim(api, id) {
                return Ok(claimed);
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        Self::claim(api, id)
    }

    fn advance(&self, project: &str, context: runs::Context<'_>) -> Result<Value, Error> {
        let cloud = self.api.cloud_only()?;
        let id = self.id;
        let result = (|| -> Result<Value, Error> {
            match cloud.experiment_continue(
                project,
                id,
                &format!("PREPARE {id}"),
                external(&self.api.submissions()).as_ref(),
                context,
            )? {
                Continue::View(view) => Ok(view),
                Continue::SubmitElsewhere { run, approval } => {
                    let slurm = self.api.slurm_only()?;
                    let run_id = run.run_id.clone();
                    slurm
                        .create_run(project, *run, context.now)
                        .map_err(crate::submission_http::creation_failure)?;
                    let submission = slurm.prepare(project, &run_id, approval, context)?;
                    cloud
                        .experiment_finish(project, id, submission)
                        .map_err(Into::into)
                }
            }
        })();
        // Only deterministic pre-Run refusals are final. Preserve the original
        // HTTP error for the caller and the public, fixed diagnostic for status.
        if let Err(err) = &result {
            if permanent_refusal(err) {
                let view = cloud.experiment_status(project, id)?;
                let run = view["run_id"].as_str().ok_or_else(invalid)?;
                if view["submission"].is_null() && !self.api.preparation_run_exists(project, run)? {
                    cloud.abandon_preparation(
                        project,
                        id,
                        &format!("{}: {}", err.code, err.detail),
                    )?;
                }
            }
        }
        result
    }
}

/// A person cancels this submission. The server must not send it by itself afterwards,
/// also when the job was never sent and there is nothing to stop yet.
pub(crate) fn disarm(api: &api::Api, submission: &str, now_unix: f64) -> Result<(), Error> {
    let Some(cloud) = api.cloud() else {
        return Ok(());
    };
    let pending = cloud.pending_auto_submit_preparations();
    if pending.is_empty() {
        return Ok(());
    }
    // It only names the Run, so a failed read does not keep the cancellation from the job.
    let current = api.submission(submission, now_unix).unwrap_or_default();
    for armed in pending {
        if armed.submission.as_deref() == Some(submission)
            || current["project"] == armed.project && current["run_id"] == armed.run_id
        {
            let _guard = Transition::wait(api, &armed.id)?;
            cloud.disarm(&armed.project, &armed.id)?;
        }
    }
    Ok(())
}

fn permanent_refusal(err: &Error) -> bool {
    err.status == 422 || err.code == "RUN_CREATION_DISABLED" && err.status == 403
}

async fn cancel(
    State(state): State<Arc<AppState>>,
    Path((project, id)): Path<(String, String)>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> http_effect::Reply {
    if api::no_parameters(query.as_deref()).is_err() {
        return Err(invalid());
    }
    let payload = ml_exp_core::json::mapping(&body).map_err(|_| invalid())?;
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        let _guard = Transition::claim(api, &id)?;
        let cloud = api.cloud_only()?;
        let view = cloud.experiment_status(&project, &id)?;
        let run = view["run_id"].as_str().ok_or_else(invalid)?;
        if Value::Object(payload) != json!({"confirmation":format!("CANCEL {id}"),"run_id":run}) {
            return Err(invalid());
        }
        // A Run without a submission is what an interrupted step left. The server goes on
        // from there, so it can still be cancelled.
        if !view["submission"].is_null() || !view["attempt_id"].is_null()
            || (view["abandoned"] == true && view["cancelled"] != true)
            || (api.preparation_run_exists(&project, run)?
                && api.experiment_submissions(&project, run, None)?["submissions"] != json!([])) {
            return Err(Error {
                status:409, code:"PREPARATION_ALREADY_SETTLED",
                detail:"preparation has ended or its Run has a submission, check status before cancelling",
            });
        }
        cloud.cancel_preparation(&project, &id)?;
        Ok(json!({"project":project,"run_id":run,"preparation_id":id,"status":"CANCELLED","scheduler_submitted":false}))
    }).await
}

async fn arm_auto_submit(
    State(state): State<Arc<AppState>>,
    Path((project, id)): Path<(String, String)>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> http_effect::Reply {
    if api::no_parameters(query.as_deref()).is_err() {
        return Err(invalid());
    }
    let confirmation = format!("AUTO_SUBMIT {id}");
    if ml_exp_core::json::mapping(&body).ok().map(Value::Object)
        != Some(json!({"confirmation": confirmation}))
    {
        return Err(invalid());
    }
    http_effect::execute(state, OnTimeout::Effect, move |api, _| {
        api.cloud_only()?
            .arm_auto_submit(&project, &id, &confirmation)
            .map_err(Into::into)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::cloud_preparation_missing;
    use crate::backends::cloud::Error;

    #[test]
    fn only_missing_cloud_preparation_allows_slurm_fallback() {
        let missing = Error {
            code: "CLOUD_SUBMISSION_NOT_FOUND".into(),
            http_status: Some(404),
            uncertain: false,
        };
        let other = Error {
            code: "CLOUD_ACTION_UNAVAILABLE".into(),
            http_status: None,
            uncertain: false,
        };
        assert!(cloud_preparation_missing(&missing));
        assert!(!cloud_preparation_missing(&other));
    }
}

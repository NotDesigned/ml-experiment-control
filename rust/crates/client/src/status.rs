//! Read-only status as a consumed continuation. Pure steps return exact GETs;
//! the final `observe` shell alone executes them. No repair or mutation plans.
use crate::{
    Client, Error,
    observation::{self, Reference, Selection},
};
use ml_exp_core::identity::validate_attempt;
use serde_json::{Map, Value, json};

mod steps;
mod summary;
mod tracking;
mod training;
#[cfg(test)]
use summary::apply_run_state;
use tracking::attach_tracking;
pub use training::observe;
use training::{annotate_publication, annotate_training};

fn fail(message: &'static str) -> Error {
    Error::Observation(message)
}
fn truth(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Number(n) => n.as_f64().is_none_or(|v| v != 0.0),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
        Value::Bool(true) => true,
    }
}
fn mapping(value: &Value) -> Value {
    if value.is_object() {
        value.clone()
    } else {
        json!({})
    }
}
fn otherwise(value: &Value, default: Value) -> Value {
    if truth(value) { value.clone() } else { default }
}
fn get_or(value: &Value, key: &str, default: Value) -> Value {
    value.get(key).cloned().unwrap_or(default)
}
fn checked(value: &Value, project: &str, run: &str, attempt: Option<&str>) -> Result<(), Error> {
    let mut expected = vec![("project", json!(project)), ("run_id", json!(run))];
    if let Some(attempt) = attempt {
        expected.push(("attempt_id", json!(attempt)));
    }
    observation::bound_response(
        value,
        &expected,
        "status response differs from the requested exact Run/Attempt",
    )?;
    Ok(())
}
fn capability(health: &Value, name: &str) -> bool {
    health
        .get("capabilities")
        .and_then(Value::as_array)
        .is_some_and(|values| values.iter().any(|v| v.as_str() == Some(name)))
}

pub enum Step {
    Read(Read),
    Complete(Value),
}
pub struct Read {
    path: String,
    state: Pending,
}
enum Pending {
    Identity {
        read: Box<observation::Read>,
        health: Value,
        details: bool,
        saved: bool,
    },
    Flow {
        flow: Box<Flow>,
        phase: Phase,
    },
}
enum Phase {
    Preparation,
    DiscoverPreparation(Box<ml_exp_core::diagnostic::HttpFailure>),
    InitialProgress(String),
    Run,
    Attempts,
    Discover,
    DiscoveredProgress(String),
    Collection,
    Expanded,
}
struct Flow {
    reference: Reference,
    evidence: Map<String, Value>,
    preparation: Value,
    run: Value,
    listing: Value,
    attempt: Option<String>,
    materialized: bool,
    progress: Value,
    collection: Value,
    collection_error: Option<Value>,
    progress_enabled: bool,
    preparations_enabled: bool,
    details: bool,
    saved: bool,
}

pub fn begin(
    base: &str,
    health: &Value,
    saved: Option<&Value>,
    selection: Selection<'_>,
    details: bool,
) -> Result<Step, Error> {
    let step = observation::begin(base, saved, selection)?;
    identity_step(step, health.clone(), details, saved.is_some())
}
fn identity_step(
    step: observation::Step,
    health: Value,
    details: bool,
    saved: bool,
) -> Result<Step, Error> {
    match step {
        observation::Step::Read(read) => Ok(Step::Read(Read {
            path: read.path().into(),
            state: Pending::Identity {
                read: Box::new(read),
                health,
                details,
                saved,
            },
        })),
        observation::Step::Complete(reference) => {
            let attempt = reference.attempt_id.clone();
            Flow {
                reference,
                attempt,
                evidence: Map::new(),
                preparation: json!({"status":"NOT_OBSERVED","phase":null}),
                run: json!({}),
                listing: json!({}),
                materialized: false,
                progress: json!({"availability":"NOT_OBSERVED","diagnostic":null}),
                collection: json!({}),
                collection_error: None,
                progress_enabled: capability(&health, "execution-progress.v1"),
                preparations_enabled: capability(&health, "native-experiment-preparations.v1"),
                details,
                saved,
            }
            .start()
        }
    }
}
impl Read {
    pub fn path(&self) -> &str {
        &self.path
    }
    pub fn accept(self, response: Result<Value, Error>) -> Result<Step, Error> {
        match self.state {
            Pending::Identity {
                read,
                health,
                details,
                saved,
            } => identity_step((*read).accept(response?)?, health, details, saved),
            Pending::Flow { flow, phase } => flow.accept(phase, response),
        }
    }
}
impl Flow {
    fn request(self, phase: Phase, path: String) -> Result<Step, Error> {
        Ok(Step::Read(Read {
            path,
            state: Pending::Flow {
                flow: Box::new(self),
                phase,
            },
        }))
    }
    fn endpoint(&self) -> Result<String, Error> {
        Ok(format!(
            "/api/runs/{}/{}",
            observation::segment(&self.reference.project)?,
            observation::segment(&self.reference.run_id)?
        ))
    }
    fn start(mut self) -> Result<Step, Error> {
        if self.saved && truth(&self.reference.saved["preparation"]) {
            if let Some(value) = self.reference.preparation.clone() {
                self.preparation(value)?;
            } else {
                let id = self.reference.saved["preparation"]["preparation_id"]
                    .as_str()
                    .ok_or_else(|| fail("invalid saved Preparation identity"))?;
                let path = format!(
                    "/api/projects/{}/experiment-preparations/{}",
                    observation::segment(&self.reference.project)?,
                    observation::segment(id)?
                );
                return self.request(Phase::Preparation, path);
            }
        }
        self.reference_evidence()
    }
    fn record_preparation(&mut self, value: Value) {
        let mut prep = json!({
            "status": value["status"],
            "phase": value["phase"],
            "error_code": value["error_code"],
        });
        if let Some(runtime) = value.get("runtime").filter(|v| !v.is_null()) {
            prep["runtime"] = runtime.clone();
        }
        if let Some(frozen) = value.get("frozen").filter(|v| !v.is_null()) {
            prep["frozen"] = frozen.clone();
        }
        if let Some(reason) = value["abandoned_reason"].as_str() {
            prep["abandoned_reason"] = json!(reason);
        }
        for key in ["auto_submit", "auto_submitted", "abandoned", "cancelled"] {
            if let Some(flag) = value[key].as_bool() {
                prep[key] = json!(flag);
            }
        }
        self.preparation = prep;
        self.evidence.insert("preparation".into(), value);
    }
    fn preparation(&mut self, value: Value) -> Result<(), Error> {
        checked(
            &value,
            &self.reference.project,
            &self.reference.run_id,
            None,
        )?;
        if value["preparation_id"] != self.reference.saved["preparation"]["preparation_id"] {
            return Err(fail(
                "Preparation identity differs from the saved experiment",
            ));
        }
        self.record_preparation(value);
        Ok(())
    }
    fn reference_evidence(mut self) -> Result<Step, Error> {
        let mut progress = None;
        if self.saved {
            if let Some(value) = self.reference.submission.clone() {
                self.evidence.insert("submission".into(), value.clone());
                if self.preparation["status"] == "NOT_OBSERVED" {
                    self.preparation = json!({"status":value["status"],"phase":null});
                }
                if self.progress_enabled {
                    progress = value["submission_id"].as_str().map(str::to_owned);
                }
            }
        }
        if let Some(id) = progress {
            let path = format!("/api/submissions/{}/progress", observation::segment(&id)?);
            return self.request(Phase::InitialProgress(id), path);
        }
        self.read_run()
    }
    fn read_run(self) -> Result<Step, Error> {
        let path = self.endpoint()?;
        self.request(Phase::Run, path)
    }
    fn before_submission(&self) -> bool {
        let submission = mapping(self.evidence.get("submission").unwrap_or(&Value::Null));
        submission["status"] == "EXECUTING"
            && matches!(
                self.progress["phase"].as_str(),
                Some("VALIDATING_SOURCE" | "STAGING")
            )
            || submission["status"] == "FAILED"
                && submission["execution"]["resolution"] == "FAILED_BEFORE_SUBMISSION"
    }
    fn progress(&mut self, id: &str, value: Value) -> Result<(), Error> {
        observation::bound_response(
            &value,
            &[
                ("submission_id", json!(id)),
                ("run_id", json!(self.reference.run_id)),
                ("attempt_id", json!(self.attempt)),
            ],
            "progress identity differs from the saved exact Submission",
        )?;
        // Older progress responses may omit the project. Startup reports are attempt-bound.
        if value.get("project").is_some() || value["startup_failure"].is_object() {
            observation::bound_response(
                &value,
                &[("project", json!(self.reference.project))],
                "progress project differs from the selected Run",
            )?;
        }
        self.progress = value.clone();
        self.evidence.insert("progress".into(), value);
        Ok(())
    }
}

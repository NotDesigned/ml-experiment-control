//! Read-only status as a consumed continuation. Pure steps return exact GETs;
//! the final `observe` shell alone executes them. No repair or mutation plans.
use crate::{
    Client, Error,
    observation::{self, Reference, Selection},
};
use ml_exp_core::identity::validate_attempt;
use serde_json::{Map, Value, json};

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
    fn accept(
        mut self: Box<Self>,
        phase: Phase,
        response: Result<Value, Error>,
    ) -> Result<Step, Error> {
        match phase {
            Phase::Preparation => {
                self.preparation(response?)?;
                (*self).reference_evidence()
            }
            Phase::DiscoverPreparation(original_error) => match response {
                Ok(value)
                    if value.is_object()
                        && value["preparation_id"].is_string()
                        && checked(
                            &value,
                            &self.reference.project,
                            &self.reference.run_id,
                            None,
                        )
                        .is_ok() =>
                {
                    self.record_preparation(value);
                    (*self).after_attempts()
                }
                _ => Err(Error::Http(original_error)),
            },
            Phase::InitialProgress(id) => {
                match response {
                    Ok(value) => self.progress(&id, value)?,
                    Err(Error::Http(error)) if ![401, 403].contains(&error.status) => {
                        self.unavailable_progress(&error)
                    }
                    Err(error) => return Err(error),
                };
                (*self).read_run()
            }
            Phase::Run => {
                match response {
                    Ok(value) => {
                        checked(
                            &value,
                            &self.reference.project,
                            &self.reference.run_id,
                            None,
                        )?;
                        self.run = value;
                    }
                    Err(Error::Http(error))
                        if error.status == 404
                            && (self.before_submission()
                                || self.evidence.contains_key("preparation")
                                    && !truth(&self.reference.saved["submission"])) => {}
                    Err(Error::Http(error))
                        if error.status == 404
                            && self.preparations_enabled
                            && self.attempt.is_none()
                            && !self.saved
                            && !self.evidence.contains_key("preparation") =>
                    {
                        let path = format!("{}/preparation", self.endpoint()?);
                        return (*self).request(Phase::DiscoverPreparation(error), path);
                    }
                    Err(error) => return Err(error),
                }
                if truth(&self.run) {
                    let path = self.endpoint()? + "/attempts";
                    (*self).request(Phase::Attempts, path)
                } else {
                    (*self).after_attempts()
                }
            }
            Phase::Attempts => {
                let value = response?;
                checked(
                    &value,
                    &self.reference.project,
                    &self.reference.run_id,
                    None,
                )?;
                let entries = value["attempts"]
                    .as_array()
                    .ok_or_else(|| fail("invalid Run Attempt listing"))?;
                if self.attempt.is_none() && !self.saved {
                    self.attempt = value["current_attempt_id"].as_str().map(str::to_owned);
                    if !value["current_attempt_id"].is_null() && self.attempt.is_none() {
                        return Err(fail("choose an exact attempt-NNN identity"));
                    }
                }
                if let Some(attempt) = &self.attempt {
                    validate_attempt(attempt)
                        .map_err(|_| fail("choose an exact attempt-NNN identity"))?;
                    let identity = format!("{}::{attempt}", self.reference.run_id);
                    let selected = entries
                        .iter()
                        .filter(|v| {
                            v.is_object()
                                && v["attempt_id"] == attempt.as_str()
                                && v["identity"] == identity
                        })
                        .collect::<Vec<_>>();
                    if selected.len() > 1 {
                        return Err(fail("Run listing contains duplicate exact Attempts"));
                    }
                    if !selected.is_empty() {
                        self.materialized = true;
                    } else if !self.before_submission()
                        || value["current_attempt_id"] == attempt.as_str()
                        || entries
                            .iter()
                            .any(|v| v.is_object() && v["attempt_id"] == attempt.as_str())
                    {
                        return Err(fail(
                            "requested exact Attempt is absent from the Run listing",
                        ));
                    }
                } else if !entries.is_empty() && !self.saved {
                    return Err(fail(
                        "Run has Attempts but no current Attempt; choose --attempt",
                    ));
                }
                self.listing = value;
                (*self).after_attempts()
            }
            Phase::Discover => {
                let value = match response {
                    Ok(v) => v,
                    Err(Error::Http(e)) if ![401, 403].contains(&e.status) => {
                        self.unavailable_progress(&e);
                        return (*self).collection();
                    }
                    Err(e) => return Err(e),
                };
                checked(
                    &value,
                    &self.reference.project,
                    &self.reference.run_id,
                    None,
                )?;
                let rows = value["submissions"]
                    .as_array()
                    .ok_or_else(|| fail("invalid Submission listing"))?;
                let mut matches = Vec::new();
                for row in rows {
                    if !row.is_object()
                        || row["project"] != self.reference.project
                        || row["run_id"] != self.reference.run_id
                    {
                        return Err(fail("Submission listing contains a different Run identity"));
                    }
                    if row["attempt_id"] == json!(self.attempt) {
                        matches.push(row);
                    }
                }
                if matches.len() != 1 {
                    self.progress = json!({"availability":"UNAVAILABLE","diagnostic":if matches.is_empty(){"NO_EXACT_SUBMISSION"}else{"AMBIGUOUS_SUBMISSIONS"}});
                    return (*self).collection();
                }
                let selected = matches[0];
                let id = selected["submission_id"]
                    .as_str()
                    .ok_or_else(|| fail("invalid API identity"))?
                    .to_owned();
                let path = format!("/api/submissions/{}/progress", observation::segment(&id)?);
                self.evidence.insert("submission".into(), selected.clone());
                (*self).request(Phase::DiscoveredProgress(id), path)
            }
            Phase::DiscoveredProgress(id) => {
                match response {
                    Ok(v) => self.progress(&id, v)?,
                    Err(Error::Http(e)) if ![401, 403].contains(&e.status) => {
                        self.unavailable_progress(&e)
                    }
                    Err(e) => return Err(e),
                };
                (*self).collection()
            }
            Phase::Collection => {
                match response {
                    Ok(value) => {
                        checked(
                            &value,
                            &self.reference.project,
                            &self.reference.run_id,
                            self.attempt.as_deref(),
                        )?;
                        self.collection = value;
                    }
                    Err(Error::Http(error)) if [404, 409].contains(&error.status) => {
                        let brief = json!({"status":error.status,"error_code":error.error_code});
                        self.collection_error = Some(brief.clone());
                        self.evidence.insert("collection_error".into(),json!({"status":brief["status"],"error_code":brief["error_code"],"details":error.details}));
                    }
                    Err(error) => return Err(error),
                }
                (*self).expanded()
            }
            Phase::Expanded => {
                let value = response?;
                let identity = format!(
                    "{}::{}",
                    self.reference.run_id,
                    self.attempt.as_deref().unwrap_or("")
                );
                if !value.is_object()
                    || value["run_id"] != self.reference.run_id
                    || value["attempt"]["attempt_id"] != json!(self.attempt)
                    || value["scope"]
                        != json!({"project":self.reference.project,"scope_type":"attempt","object_id":identity})
                {
                    return Err(fail(
                        "expanded evidence differs from the requested exact Attempt",
                    ));
                }
                self.evidence.insert("attempt".into(), value);
                Ok(Step::Complete(self.finish()))
            }
        }
    }
    fn unavailable_progress(&mut self, error: &ml_exp_core::diagnostic::HttpFailure) {
        self.progress = json!({"availability":"UNAVAILABLE","diagnostic":"SUBMISSION_PROGRESS_UNAVAILABLE","error":{"status":error.status,"error_code":error.error_code}});
    }
    fn after_attempts(self) -> Result<Step, Error> {
        if self.materialized && self.progress_enabled && !self.evidence.contains_key("progress") {
            let path = format!(
                "/api/experiments/{}/{}/submissions",
                observation::segment(&self.reference.project)?,
                observation::segment(&self.reference.run_id)?
            );
            self.request(Phase::Discover, path)
        } else {
            self.collection()
        }
    }
    fn collection(self) -> Result<Step, Error> {
        if self.materialized {
            let path = format!(
                "{}/attempts/{}/collection",
                self.endpoint()?,
                observation::segment(
                    self.attempt
                        .as_deref()
                        .ok_or_else(|| fail("choose an exact attempt-NNN identity"))?
                )?
            );
            self.request(Phase::Collection, path)
        } else {
            self.expanded()
        }
    }
    fn expanded(mut self) -> Result<Step, Error> {
        if self.details {
            self.evidence.insert("run".into(), self.run.clone());
            self.evidence
                .insert("attempts".into(), self.listing.clone());
            self.evidence
                .insert("collection".into(), self.collection.clone());
        }
        // The Run view carries the current Attempt's layers only. Any other
        // Attempt needs its separately scoped exact GET.
        let exact_read = self.run["evidence"]["scheduler"]["attempt_id"] != json!(self.attempt);
        if self.materialized && (self.details || exact_read) {
            let identity = format!(
                "{}::{}",
                self.reference.run_id,
                self.attempt.as_deref().unwrap_or("")
            );
            let path = format!(
                "/api/attempts/{}/{}/show",
                observation::segment(&self.reference.project)?,
                observation::segment(&identity)?
            );
            return self.request(Phase::Expanded, path);
        }
        Ok(Step::Complete(self.finish()))
    }
    fn layer(&self, name: &str) -> Value {
        if !self.materialized {
            return json!({});
        }
        // The Run view carries current journal evidence. An earlier Attempt
        // needs the separately scoped exact-Attempt GET instead.
        let exact = self
            .evidence
            .get("attempt")
            .and_then(|value| value.get("evidence"))
            .unwrap_or(&Value::Null);
        for evidence in [&self.run["evidence"], exact] {
            let layer = mapping(&evidence[name]);
            if layer["attempt_id"] == json!(self.attempt) {
                return layer;
            }
        }
        json!({})
    }
    fn apply_delivery(&self, value: &mut Value) {
        let reported = self.progress.get("delivery_progress").is_some();
        if reported {
            value["progress"]["availability"] = json!("NOT_REPORTED");
        }
        if self
            .listing
            .get("current_attempt_id")
            .is_some_and(|id| id != &value["attempt_id"])
        {
            return;
        }
        // Both paths read collection and then expanded Attempt last. Their
        // enclosing identities were checked when accepting the responses.
        let exact = self
            .evidence
            .get("attempt")
            .and_then(|attempt| attempt.get("native_submission"))
            .or_else(|| self.collection.get("native_submission"));
        let native = &self.run["native_submission"];
        if reported
            && (self.progress["availability"] != "AVAILABLE"
                || self.progress["action_id"] != native["submission_id"]
                || self.progress["submission_id"] != native["submission_id"]
                || self.progress["project"] != value["project"]
                || self.progress["run_id"] != value["run_id"]
                || self.progress["attempt_id"] != value["attempt_id"])
        {
            return;
        }
        let latest = if let Some(record) = exact {
            if record["source"] != native["source"]
                || record["submission_id"] != native["submission_id"]
                || record["status"] != "PREPARED"
            {
                return;
            }
            record
        } else if self.saved && self.reference.submission.is_some() {
            native
        } else if reported {
            // Discovery reads progress after the Run. Saved references reverse that order.
            &self.progress
        } else if native.get("delivery_progress").is_some() {
            // A discovery read without a live transfer cannot confirm an older upload.
            return;
        } else {
            native
        };
        apply_delivery_record(&self.run, latest, value);
    }

    fn finish(self) -> Value {
        let scheduler = self.layer("scheduler");
        let process = self.layer("process");
        let worker = self.layer("worker");
        let model = self.layer("model");
        let scheduler_detail = mapping(&scheduler["detail"]);
        let scheduler_unknown = json!(if self.materialized {
            "UNKNOWN"
        } else {
            "NOT_SUBMITTED"
        });
        let queue = otherwise(
            &mapping(&self.progress["queue"]),
            mapping(&scheduler_detail["queue"]),
        );
        let training = mapping(&self.collection["training"]);
        let mut model_view = json!({"state":model["state"],"step":mapping(&model["detail"])["step"],"last_metric":otherwise(&model["detail"],Value::Null),
            "observed_at":model["as_of"],"stale":get_or(&model,"stale",json!(true)),
            "metric_record":if truth(&model["detail"]){json!({"source":if model.get("freshness").is_some(){otherwise(&model["source"],json!("indexed-model"))}else{json!("indexed-model")},"sequence":null,"event_id":null})}else{Value::Null}});
        let metric = mapping(&self.progress["last_metric"]);
        let observation = mapping(&metric["observation"]);
        if model["state"].is_null() && truth(&observation) {
            let step = &observation["step"];
            let timestamp = &observation["timestamp"];
            model_view = json!({"state":if step.is_null(){"present".into()}else{format!("step {}",ml_exp_core::metrics::json_text(step))},"step":step,
                "last_metric":observation,"metric_record":{"sequence":metric["sequence"],"event_id":metric["event_id"],"source":metric["source"]},
                "observed_at":timestamp,"stale":if timestamp.is_null(){json!(true)}else{Value::Null}});
        }
        let progress_keys = [
            "availability",
            "phase",
            "message",
            "phase_started_at",
            "last_progress_unix",
            "seconds_since_progress",
            "no_progress_warning",
            "diagnostic",
            "error",
        ];
        let progress = Value::Object(
            progress_keys
                .into_iter()
                .filter_map(|key| self.progress.get(key).map(|v| (key.to_owned(), v.clone())))
                .collect(),
        );
        let mut value = json!({"project":self.reference.project,"run_id":self.reference.run_id,"attempt_id":self.attempt,"preparation":self.preparation,
            "scheduler":{"state":otherwise(&scheduler["state"],scheduler_unknown),
                "backend":scheduler_detail["backend"],"job_id":scheduler_detail["backend_job_id"],"native_state":scheduler_detail["raw_state"],
                "observed_at":scheduler["as_of"],"stale":get_or(&scheduler,"stale",json!(true)),"reason":otherwise(&queue["reason"],otherwise(&scheduler_detail["reason"],scheduler_detail["pending_reason"].clone()))},
            "training":{"status":get_or(&training,"status",json!("UNKNOWN")),"exit_code":training["exit_code"],"process_state":process["state"],"observed_at":process["as_of"],"stale":get_or(&process,"stale",json!(true))},
            "publication":{"status":get_or(&self.collection,"status",json!("NOT_OBSERVED")),"phase":self.collection["phase"],"download_available":self.collection["status"]=="AVAILABLE"&&self.collection["verification"]=="SHA256_VERIFIED"&&self.collection["download_available"]==true,
                "diagnostic":self.collection["diagnostic"],"error":self.collection_error},
            "verification":{"status":get_or(&self.collection,"verification",json!("NOT_OBSERVED"))},"progress":progress,
            "queue":otherwise(&queue,Value::Null),"worker":{"state":worker["state"],"observed_at":worker["as_of"],"stale":get_or(&worker,"stale",json!(true))},
            "model":model_view,"input_delivery":self.progress["input_delivery"],"worker_phase":self.progress["worker_phase"]});

        let launch_error = [
            &training["launch_error"],
            &self.collection["process"]["launch_error"],
            &process["detail"]["launch_error"],
        ]
        .into_iter()
        .find(|v| v.is_object())
        .cloned();
        if let Some(err_obj) = launch_error {
            if value["training"]["status"] == "UNKNOWN" {
                value["training"]["status"] = json!("FAILED");
            }
            value["training"]["launch_error"] = err_obj;
            let run_meta = &self.run["manifest"]["metadata"];
            let cmd_opt = training["launch_command"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| {
                    let is_tr = run_meta["native_cloud"]["torchrun"] == true
                        || run_meta["native_creation"]["torchrun"] == true;
                    if is_tr {
                        Some("torchrun".into())
                    } else {
                        run_meta["command"]
                            .as_array()
                            .and_then(|a| a.first())
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                    }
                });
            if let Some(cmd) = cmd_opt {
                value["training"]["launch_command"] = json!(cmd);
            }
        }
        if let Some(sig) = self.collection["process"]["termination_signal"]
            .as_i64()
            .or_else(|| process["detail"]["termination_signal"].as_i64())
        {
            value["training"]["termination_signal"] = json!(sig);
        }
        // Only a worker that never reported says this, so it is no Run state.
        if self.progress["startup_failure"].is_object() {
            value["startup_failure"] = self.progress["startup_failure"].clone();
        }
        // What the frozen Run says it was made from, for telling results apart.
        let run = &self.run["manifest"]["metadata"];
        if run["source_id"].is_string() {
            let mut identity = json!({"environment_source_id":run["source_id"],
                "runtime_id":run["container"]["runtime_id"],"image_id":run["image_id"]});
            if run["code_source_id"].is_string() {
                identity["code_source_id"] = run["code_source_id"].clone();
            }
            value["identity"] = identity;
        }
        if self.run.get("shape").is_some_and(Value::is_object) {
            value["shape"] = self.run["shape"].clone();
        }
        if self.run.get("timing").is_some_and(Value::is_object)
            && (self.run["timing"]["attempt_id"].is_null()
                || self.run["timing"]["attempt_id"] == value["attempt_id"])
        {
            value["timing"] = self.run["timing"].clone();
            if value["attempt_id"].is_null() || value["timing"]["attempt_id"] != value["attempt_id"]
            {
                if let Some(timing) = value["timing"].as_object_mut() {
                    timing.remove("confirmation_reason");
                    timing.remove("confirmation_wait_seconds");
                }
            }
            if let Some(reason) = value["timing"]
                .as_object_mut()
                .and_then(|t| t.remove("agent_reason"))
                .filter(Value::is_string)
            {
                value["scheduler"]["reason"] = reason;
            }
        }
        annotate_submission(&mut value, &self.run);
        self.apply_delivery(&mut value);
        annotate_training(&mut value);
        apply_run_state(&mut value, &scheduler_detail["run_state"]);
        if let Some(prep) = self.evidence.get("preparation") {
            let pending = observation::pending_preparation(&self.reference, prep)
                .filter(|_| !self.materialized && self.attempt.is_none() && !truth(&self.run));
            // Preserve the eligibility decision without exposing the Submission payload.
            value["preparation"]["pending_preparation"] = json!(pending.is_some());
            value["preparation"]["pending_image"] = json!(pending == Some("PREPARING_IMAGE"));
            if let Some(state) = pending {
                value["run_state"] = json!(state);
            } else if let Some(stopped) = observation::stopped_preparation(&self.reference, prep)
                .filter(|_| !self.materialized && self.attempt.is_none() && !truth(&self.run))
            {
                value["run_state"] = json!(stopped.state);
            }
        }
        annotate_publication(&mut value, &self.collection);
        if self
            .run
            .get("eval_metrics")
            .and_then(Value::as_object)
            .is_some_and(|m| !m.is_empty())
        {
            value["eval_metrics"] = self.run["eval_metrics"].clone();
            if let Some(rules) = self.run.get("display") {
                value["display"] = rules.clone();
            }
        }
        if self.details {
            // Keep ephemeral transfers only in the reconciled progress view.
            let mut evidence = Value::Object(self.evidence);
            for path in [
                "/progress",
                "/submission",
                "/run/native_submission",
                "/attempt/native_submission",
                "/collection/native_submission",
            ] {
                if let Some(record) = evidence.pointer_mut(path).and_then(Value::as_object_mut) {
                    record.remove("delivery_progress");
                    record.remove("delivery_failure");
                }
            }
            value["evidence"] = evidence;
        }
        value
    }
}

fn apply_delivery_record(run: &Value, latest: &Value, value: &mut Value) {
    let native = &run["native_submission"];
    let Some(id) = current_submission(run, &value["attempt_id"]) else {
        return;
    };
    if native["status"] != "PREPARED"
        || native["source"] != "native-action-commit"
        || run["project"] != value["project"]
        || run["run_id"] != value["run_id"]
        || !value["scheduler"]["job_id"].is_null()
        || !matches!(
            value["scheduler"]["state"].as_str(),
            Some("NOT_SUBMITTED" | "UNKNOWN")
        )
    {
        return;
    }
    if let Some(transfer) = ml_exp_core::first_submission::native::delivery_progress(latest) {
        value["progress"] =
            json!({"availability":"AVAILABLE","action_id":id,"delivery_progress":transfer});
    } else if let Ok(reason) = serde_json::from_value::<ml_exp_core::slurm::delivery::DeliveryFailure>(
        latest["delivery_failure"].clone(),
    ) {
        value["delivery_failure"] =
            json!({"code":reason.code(),"reason":reason,"detail":reason.detail()});
    }
}

#[test]
fn status_uses_current_delivery_evidence_for_the_same_prepared_action() {
    use ml_exp_core::first_submission::native::project_run;

    let id = "action-0123456789abcdef";
    let run = json!({"project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
        "evidence":{"scheduler":{"attempt_id":"attempt-001","state":"NOT_SUBMITTED"}}});
    let worker = json!({"phase":"UPLOADING_WORKER","total_bytes":12582912});
    let code = json!({"phase":"UPLOADING_CODE","total_bytes":1024});
    let submission = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
        "submission_id":id,"operation":"SUBMIT_RUN","status":"PREPARED",
        "execution":{"status":"PREPARED"},"delivery_progress":worker});
    let snapshot = |run: Value, saved: bool| {
        let mut flow = Flow {
            reference: Reference {
                server: String::new(),
                project: "sample".into(),
                run_id: "trial".into(),
                attempt_id: Some("attempt-001".into()),
                saved: Value::Null,
                preparation: None,
                submission: saved.then(|| submission.clone()),
            },
            attempt: Some("attempt-001".into()),
            evidence: Map::new(),
            preparation: json!({}),
            run,
            listing: json!({"current_attempt_id":"attempt-001"}),
            materialized: true,
            progress: json!({}),
            collection: json!({}),
            collection_error: None,
            progress_enabled: true,
            preparations_enabled: false,
            details: true,
            saved,
        };
        flow.progress(id, json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
            "action_id":id,"submission_id":id,"availability":"AVAILABLE","delivery_progress":worker})).unwrap();
        flow.evidence.insert("run".into(), flow.run.clone());
        flow
    };
    let finish =
        |run, saved| crate::presentation::compact_status_json(&snapshot(run, saved).finish());
    let prepared = project_run(run.clone(), &submission).unwrap();
    let live = finish(prepared.clone(), true);
    assert_eq!(live["progress"]["action_id"], id);
    assert_eq!(live["progress"]["delivery_progress"], worker);

    let mut updated = submission.clone();
    updated["delivery_progress"] = code.clone();
    let uploading = project_run(run.clone(), &updated).unwrap();
    let mut failed_submission = submission.clone();
    failed_submission
        .as_object_mut()
        .unwrap()
        .remove("delivery_progress");
    failed_submission["delivery_failure"] = json!("CONNECTION_FAILED");
    let failed = project_run(run.clone(), &failed_submission).unwrap();

    // Discovery sees the old failure before the same Action starts uploading again.
    let resumed = finish(failed.clone(), false);
    assert_eq!(resumed["progress"]["action_id"], id);
    assert_eq!(resumed["progress"]["delivery_progress"], worker);
    assert!(resumed.get("delivery_failure").is_none());
    assert!(
        resumed["evidence"]["run"]["native_submission"]
            .get("delivery_failure")
            .is_none()
    );

    let mut retry = snapshot(failed.clone(), false);
    retry.collection = failed.clone();
    retry.evidence.insert("attempt".into(), uploading.clone());
    let resumed = retry.finish();
    assert_eq!(resumed["progress"]["delivery_progress"], code);
    assert!(resumed.get("delivery_failure").is_none());

    let mut ended = snapshot(prepared.clone(), false);
    ended.progress = json!({"availability":"NOT_REPORTED","submission_id":id});
    assert!(
        ended.finish()["progress"]
            .get("delivery_progress")
            .is_none()
    );

    let mut unrelated = snapshot(failed.clone(), false);
    unrelated.collection = uploading.clone();
    unrelated.collection["native_submission"]["submission_id"] = json!("action-fedcba9876543210");
    let unrelated = unrelated.finish();
    assert!(unrelated.get("delivery_failure").is_none());
    assert!(unrelated["progress"].get("delivery_progress").is_none());

    let mut stopped = snapshot(prepared.clone(), false);
    stopped.collection = failed.clone();
    let stopped = stopped.finish();
    assert_eq!(stopped["delivery_failure"]["reason"], "CONNECTION_FAILED");
    assert!(stopped["progress"].get("delivery_progress").is_none());
    assert_eq!(
        finish(failed, true)["delivery_failure"]["reason"],
        "CONNECTION_FAILED"
    );

    assert_eq!(
        finish(uploading.clone(), true)["progress"]["delivery_progress"],
        code
    );
    assert_eq!(
        finish(uploading, false)["progress"]["delivery_progress"],
        worker
    );

    updated.as_object_mut().unwrap().remove("delivery_progress");
    let ended = project_run(run, &updated).unwrap();
    let mut replaced = prepared.clone();
    replaced["native_submission"]["submission_id"] = json!("action-fedcba9876543210");
    let mut submitted = prepared.clone();
    submitted["native_submission"]["status"] = json!("VERIFIED");
    let mut running = prepared.clone();
    running["evidence"]["scheduler"]["state"] = json!("RUNNING");
    let mut assigned = prepared.clone();
    assigned["evidence"]["scheduler"]["state"] = json!("UNKNOWN");
    assigned["evidence"]["scheduler"]["detail"] = json!({"backend_job_id":"123"});
    let mut next = prepared;
    next["current_attempt_id"] = json!("attempt-002");
    for snapshot in [ended, replaced, submitted, running, assigned, next] {
        let status = finish(snapshot, true);
        assert!(status["progress"].get("delivery_progress").is_none());
        assert!(status["progress"].get("action_id").is_none());
        assert_eq!(status["progress"]["availability"], "NOT_REPORTED");
        assert!(
            status["evidence"]["progress"]
                .get("delivery_progress")
                .is_none()
        );
    }
}

#[test]
fn prepared_delivery_failure_survives_status_without_changing_scheduler_state() {
    let run = json!({"project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
        "evidence":{"scheduler":{"state":"NOT_SUBMITTED"}}});
    let mut submission = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
        "submission_id":"action-0123456789abcdef","operation":"SUBMIT_RUN",
        "status":"PREPARED","execution":{"status":"PREPARED"},"delivery_failure":"CONNECTION_FAILED"});
    let projected =
        ml_exp_core::first_submission::native::project_run(run.clone(), &submission).unwrap();
    let original = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
        "scheduler":{"state":"NOT_SUBMITTED"}});
    let mut status = original.clone();
    apply_delivery_record(&projected, &projected["native_submission"], &mut status);
    assert_eq!(status["scheduler"], original["scheduler"]);
    assert_eq!(
        crate::presentation::compact_status_json(&status)["delivery_failure"]["code"],
        "SLURM_DELIVERY_UNCONFIRMED"
    );
    let rendered = crate::presentation::concise_status_for(&status, true).unwrap();
    assert!(rendered.contains("SSH connection to the Slurm gateway failed"));
    for (attempt, state) in [("attempt-002", "NOT_SUBMITTED"), ("attempt-001", "RUNNING")] {
        let mut other = original.clone();
        other["attempt_id"] = json!(attempt);
        other["scheduler"]["state"] = json!(state);
        apply_delivery_record(&projected, &projected["native_submission"], &mut other);
        assert!(other.get("delivery_failure").is_none());
    }
    let mut invalid = projected;
    invalid["native_submission"]["submission_id"] = json!("invalid");
    let mut other = original.clone();
    apply_delivery_record(&invalid, &invalid["native_submission"], &mut other);
    assert!(other.get("delivery_failure").is_none());

    submission["delivery_failure"] = json!("UNCONFIRMED");
    let generic =
        ml_exp_core::first_submission::native::project_run(run.clone(), &submission).unwrap();
    apply_delivery_record(&generic, &generic["native_submission"], &mut other);
    let rendered = crate::presentation::concise_status_for(&other, true).unwrap();
    assert!(rendered.contains("SLURM_DELIVERY_UNCONFIRMED"));
    assert!(!rendered.contains("SSH connection"));
    assert_eq!(other["scheduler"], original["scheduler"]);

    submission["delivery_failure"] = json!("untrusted text");
    let rejected = ml_exp_core::first_submission::native::project_run(run, &submission).unwrap();
    assert!(
        rejected["native_submission"]
            .get("delivery_failure")
            .is_none()
    );
}

// Use only a server-confirmed binding. The last submission for a run can be
// from an earlier attempt, even when the current attempt has no submission.
fn annotate_submission(value: &mut Value, run: &Value) {
    if value["project"] != run["project"] || value["run_id"] != run["run_id"] {
        return;
    }
    let native = &run["native_submission"];
    if let Some(id) = reconcile_submission(run, &value["attempt_id"]) {
        value["reconcile_submission"] = json!(id);
    } else if native["source"] == "native-action-commit"
        && current_submission(run, &value["attempt_id"]).is_some()
        && (native["status"] == "EXECUTING"
            || (native["status"] == "PREPARED" && native["next_action"] == "EXECUTE"))
    {
        value["submission_status"] = native["status"].clone();
    }
}

fn reconcile_submission<'a>(run: &'a Value, attempt: &Value) -> Option<&'a str> {
    if run["native_submission"]["status"] != "RECONCILE_REQUIRED" {
        return None;
    }
    current_submission(run, attempt)
}

fn current_submission<'a>(run: &'a Value, attempt: &Value) -> Option<&'a str> {
    if !attempt.is_string() || run["current_attempt_id"] != *attempt {
        return None;
    }
    run["native_submission"]["submission_id"]
        .as_str()
        .filter(|id| ml_exp_core::operations::validate_action_id(id).is_ok())
}

#[test]
fn ready_preparation_does_not_hide_slurm_submission_during_an_outage() {
    use crate::presentation::concise_status_for;
    use ml_exp_core::first_submission::native::project_run;

    for (status, expected) in [
        ("PREPARED", "SUBMISSION_PREPARED"),
        ("EXECUTING", "SUBMITTING"),
        ("RECONCILE_REQUIRED", "UNKNOWN"),
    ] {
        let run = project_run(
            json!({"project":"sample","run_id":"trial","current_attempt_id":"attempt-001",
                "evidence":{"scheduler":{"attempt_id":"attempt-001","state":"NOT_SUBMITTED"}}}),
            &json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
                "operation":"SUBMIT_RUN","submission_id":"action-0123456789abcdef",
                "status":status,"execution":{"status":status},
                "next_action":if status == "PREPARED" {"EXECUTE"} else {"WAIT"}}),
        )
        .unwrap();
        let mut value = json!({"project":"sample","run_id":"trial","attempt_id":"attempt-001",
            "scheduler":run["evidence"]["scheduler"],
            "preparation":{"status":"READY","phase":"SUBMISSION_PREPARED",
                "runtime":{"status":"EXISTING"}}});
        for key in ["project", "run_id", "attempt_id"] {
            let mut other = value.clone();
            other[key] = json!("other");
            annotate_submission(&mut other, &run);
            assert!(other.get("submission_status").is_none());
            assert!(other.get("reconcile_submission").is_none());
        }

        annotate_submission(&mut value, &run);
        let shown = concise_status_for(&value, false).unwrap();
        assert!(shown.contains(&format!("State: {expected}")), "{shown}");
        assert!(shown.contains("before resubmitting"), "{shown}");
        assert_eq!(shown.contains("reconcile"), status == "RECONCILE_REQUIRED");
        value["scheduler"] = json!({"state":"SUCCEEDED","job_id":"42"});
        let done = concise_status_for(&value, false).unwrap();
        assert!(done.contains("State: SUCCEEDED"));
        assert!(!done.contains("resubmitting"));
    }
}

#[test]
fn reconciliation_requires_an_uncertain_current_attempt() {
    let mut run = json!({"current_attempt_id":"attempt-002","native_submission":{"status":"RECONCILE_REQUIRED","submission_id":"action-0123456789abcdef"}});
    assert_eq!(
        reconcile_submission(&run, &json!("attempt-002")),
        Some("action-0123456789abcdef")
    );
    assert_eq!(reconcile_submission(&run, &json!("attempt-001")), None);
    run["native_submission"]["status"] = json!("VERIFIED");
    assert_eq!(reconcile_submission(&run, &json!("attempt-002")), None);
}

// The scheduler layer is exact-attempt scoped. Never take a verdict from a
// different attempt or infer training success from downloadable artifacts.
fn apply_run_state(v: &mut Value, verdict: &Value) {
    if v["scheduler"]["state"] != "SUCCEEDED"
        || (verdict.is_null()
            && v["scheduler"]["native_state"] != "COMPLETED"
            && !matches!(
                v["scheduler"]["native_state"].as_str(),
                Some("Succeeded" | "SucceededReserving")
            ))
    {
        return;
    }
    let state = match verdict.as_str() {
        Some("FAILED" | "CANCELLED" | "TIMEOUT" | "UNVERIFIED" | "FINALIZING") => verdict.clone(),
        _ if v["training"]["status"] == "FAILED" => json!("FAILED"),
        _ if v["training"]["status"] == "TIMED_OUT" => json!("TIMEOUT"),
        _ if v["training"]["status"] == "CANCELLED" => json!("CANCELLED"),
        _ if v["worker"]["state"] == "FINISHED"
            && v["training"]["status"] == "COMPLETED"
            && v["training"]["exit_code"] == 0 =>
        {
            json!("SUCCEEDED")
        }
        // Legacy cloud servers have no bounded receipt poll after termination.
        _ if matches!(
            v["scheduler"]["native_state"].as_str(),
            Some("Succeeded" | "SucceededReserving")
        ) =>
        {
            json!("UNVERIFIED")
        }
        // Older servers omit the verdict. Separate GETs can also straddle the receipt.
        _ => json!("FINALIZING"),
    };
    if state == "FINALIZING" || state == "UNVERIFIED" {
        v["training"]["diagnostic"] = json!("SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT");
    }
    v["run_state"] = state;
}

fn annotate_publication(v: &mut Value, collection: &Value) {
    if v["run_state"] != "SUCCEEDED"
        || v["publication"]["diagnostic"] != "ARTIFACT_PUBLICATION_NOT_OBSERVED"
        || collection["status"] != "NOT_OBSERVED"
        || collection["verification"] != "PENDING"
        || collection["download_available"] != false
        || ["project", "run_id", "attempt_id"]
            .iter()
            .any(|&key| collection[key] != v[key])
    {
        return;
    }
    let (Some(project), Some(run), Some(attempt)) = (
        v["project"].as_str(),
        v["run_id"].as_str(),
        v["attempt_id"].as_str(),
    ) else {
        return;
    };
    if ml_exp_core::identity::validate_id(project).is_err()
        || ml_exp_core::identity::validate_id(run).is_err()
        || validate_attempt(attempt).is_err()
    {
        return;
    }
    let (state, reason) = match collection["background_collection"].as_str() {
        Some("RETRIES_EXHAUSTED") => (
            "RETRIES_EXHAUSTED",
            "automatic collection retries exhausted",
        ),
        Some("LAST_BUSY") => (
            "LAST_BUSY",
            "last automatic collection was busy, queue status unknown",
        ),
        Some("LAST_FAILED") => (
            "LAST_FAILED",
            "last automatic collection failed, queue status unknown",
        ),
        Some("LAST_SUCCEEDED") => (
            "LAST_SUCCEEDED",
            "last collection reported success but publication is still unverified",
        ),
        Some("NO_SAMPLE") => (
            "NO_SAMPLE",
            "no automatic collection recorded, queue status unknown",
        ),
        _ if v["scheduler"]["native_state"] == "COMPLETED" => {
            ("UNCONFIRMED", "collection queue status unknown")
        }
        _ => return,
    };
    let recovery = format!(
        "Publication not observed ({reason}). To collect and list this attempt, use `ml-exp results {project}/{run} --attempt {attempt} --collect --list`."
    );
    v["publication"]["background_collection"] = json!(state);
    v["publication"]["recovery"] = json!(recovery);
}

fn annotate_training(v: &mut Value) {
    if v["scheduler"]["state"] == "SUCCEEDED"
        && v["worker"]["state"] != "FINISHED"
        && v["training"]["status"] == "UNKNOWN"
        && v["publication"]["download_available"] != true
    {
        v["training"]["diagnostic"] = json!("SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT");
    } else if v["scheduler"]["state"] == "FAILED"
        && v["worker"]["state"] == "PREPARED"
        && v["training"]["status"] == "UNKNOWN"
    {
        v["training"]["diagnostic"] = json!("WORKER_FAILED_BEFORE_START_RECEIPT");
    }
}
#[test]
fn cloud_success_without_verdict_requires_training_receipt() {
    let mut v = json!({
        "project": "demo",
        "run_id": "sample",
        "scheduler": {"state": "SUCCEEDED", "native_state": "Succeeded"},
        "worker": {"state": "STARTED"},
        "training": {"status": "UNKNOWN"},
        "publication": {"download_available": false}
    });
    apply_run_state(&mut v, &Value::Null);
    assert_eq!(v["run_state"], "UNVERIFIED");
    assert_eq!(v["scheduler"]["state"], "SUCCEEDED");
    assert_eq!(
        v["training"]["diagnostic"],
        "SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT"
    );
    let rendered = crate::presentation::concise_status_for(&v, false).unwrap();
    assert!(rendered.contains("State: UNVERIFIED"));
    assert!(!rendered.contains("State: SUCCEEDED"));
    assert!(!rendered.contains("Slurm"));
    assert_eq!(
        crate::wait::evaluate_run(&v, crate::wait::WaitUntil::Succeeded),
        crate::wait::RunOutcome::FailedEarly
    );
    v["worker"]["state"] = json!("FINISHED");
    v["training"] = json!({"status":"COMPLETED","exit_code":0});
    apply_run_state(&mut v, &Value::Null);
    assert_eq!(v["run_state"], "SUCCEEDED");
}

#[test]
fn slurm_success_waits_for_exact_receipt_independently_of_publication() {
    let mut v = json!({"project":"p","run_id":"r","scheduler":{"state":"SUCCEEDED","native_state":"COMPLETED"},"worker":{"state":"STARTED"},"training":{"status":"UNKNOWN"},"publication":{"download_available":true}});
    apply_run_state(&mut v, &Value::Null);
    assert_eq!(v["run_state"], "FINALIZING");
    assert_eq!(v["scheduler"]["state"], "SUCCEEDED");
    let rendered = crate::presentation::concise_status_for(&v, false).unwrap();
    assert!(rendered.contains("State: FINALIZING"));
    assert!(!rendered.contains("State: SUCCEEDED"));
    assert_eq!(
        crate::presentation::compact_status_json(&v)["run_state"],
        "FINALIZING"
    );
    apply_run_state(&mut v, &json!("UNVERIFIED"));
    assert_eq!(v["run_state"], "UNVERIFIED");
    v["worker"]["state"] = json!("FINISHED");
    v["training"] = json!({"status":"COMPLETED","exit_code":0});
    v["publication"]["download_available"] = json!(false);
    apply_run_state(&mut v, &json!("SUCCEEDED"));
    assert_eq!(v["run_state"], "SUCCEEDED");
    v["training"] = json!({"status":"FAILED","exit_code":1});
    apply_run_state(&mut v, &json!("FAILED"));
    assert_eq!(v["run_state"], "FAILED");
}

#[test]
fn completed_slurm_attempt_keeps_publication_recovery_separate() {
    let finish = |collection: Value| {
        Flow {
            reference: Reference {
                server: String::new(),
                project: "demo".into(),
                run_id: "trial".into(),
                attempt_id: Some("attempt-002".into()),
                saved: Value::Null,
                preparation: None,
                submission: None,
            },
            attempt: Some("attempt-002".into()),
            evidence: Map::new(),
            preparation: json!({}),
            run: json!({"evidence":{
                "scheduler":{"attempt_id":"attempt-002","state":"SUCCEEDED",
                    "detail":{"raw_state":"COMPLETED","run_state":"SUCCEEDED"}},
                "worker":{"attempt_id":"attempt-002","state":"FINISHED"}
            }}),
            listing: json!({}),
            materialized: true,
            progress: json!({}),
            collection,
            collection_error: None,
            progress_enabled: false,
            preparations_enabled: false,
            details: false,
            saved: false,
        }
        .finish()
    };
    let mut collection = json!({"project":"demo","run_id":"trial","attempt_id":"attempt-002",
        "training":{"status":"COMPLETED","exit_code":0},
        "status":"NOT_OBSERVED","phase":"NOT_OBSERVED","verification":"PENDING",
        "download_available":false,"diagnostic":"ARTIFACT_PUBLICATION_NOT_OBSERVED",
        "background_collection":"RETRIES_EXHAUSTED"});
    let v = finish(collection.clone());
    assert_eq!(v["run_state"], "SUCCEEDED");
    assert_eq!(v["publication"]["download_available"], false);
    assert_eq!(
        crate::presentation::compact_status_json(&v)["publication"]["background_collection"],
        "RETRIES_EXHAUSTED"
    );
    for rendered in [
        crate::presentation::concise_status_for(&v, false).unwrap(),
        crate::presentation::status_summary(&v).unwrap(),
    ] {
        assert!(
            rendered.contains("automatic collection retries exhausted"),
            "{rendered}"
        );
        assert!(
            rendered.contains("ml-exp results demo/trial --attempt attempt-002 --collect --list")
        );
    }
    collection["background_collection"] = json!("NO_SAMPLE");
    assert!(
        finish(collection.clone())["publication"]["recovery"]
            .as_str()
            .unwrap()
            .contains("queue status unknown")
    );
    collection["attempt_id"] = json!("attempt-001");
    assert!(finish(collection.clone())["publication"]["recovery"].is_null());
    collection["attempt_id"] = json!("attempt-002");
    collection["status"] = json!("AVAILABLE");
    collection["verification"] = json!("SHA256_VERIFIED");
    collection["download_available"] = json!(true);
    collection["diagnostic"] = Value::Null;
    let ready = finish(collection);
    assert!(ready["publication"]["recovery"].is_null());
    assert_eq!(ready["publication"]["download_available"], true);
}

#[test]
fn terminal_scheduler_state_does_not_prove_training_success() {
    let mut v = json!({"scheduler":{"state":"SUCCEEDED"},"worker":{"state":"STARTED"},"training":{"status":"UNKNOWN"}});
    annotate_training(&mut v);
    assert_eq!(
        v["training"]["diagnostic"],
        "SCHEDULER_SUCCESS_WITHOUT_TRAINING_RECEIPT"
    );
    assert_eq!(v["scheduler"]["state"], "SUCCEEDED");
    let mut v = json!({"scheduler":{"state":"FAILED"},"worker":{"state":"PREPARED"},"training":{"status":"UNKNOWN"}});
    annotate_training(&mut v);
    assert_eq!(
        v["training"]["diagnostic"],
        "WORKER_FAILED_BEFORE_START_RECEIPT"
    );
}

/// Explicit effect shell: every planned operation is a GET. No provider refresh,
/// result collection, retry, cancellation or acknowledgement is dispatched.
pub fn observe(
    client: &Client,
    health: &Value,
    saved: Option<&Value>,
    selection: Selection<'_>,
    details: bool,
) -> Result<Value, Error> {
    let mut step = begin(client.base_url(), health, saved, selection, details)?;
    loop {
        step = match step {
            Step::Complete(mut value) => {
                if capability(health, "metric-health.v1") && value["attempt_id"].is_string() {
                    let path = format!(
                        "/api/runs/{}/{}/tracking",
                        observation::segment(value["project"].as_str().ok_or(Error::Response)?)?,
                        observation::segment(value["run_id"].as_str().ok_or(Error::Response)?)?
                    );
                    match client.get(&path) {
                        Ok(doc) => attach_tracking(&mut value, &doc),
                        Err(_) => value["tracking"] = json!({"status":"UNAVAILABLE"}),
                    }
                }
                return Ok(value);
            }
            Step::Read(read) => {
                let response = client.get(read.path());
                read.accept(response)?
            }
        };
    }
}

// Join only the requested Attempt. A publishing outage must not hide training.
fn attach_tracking(value: &mut Value, tracking: &Value) {
    if tracking["project"] != value["project"] || tracking["run_id"] != value["run_id"] {
        value["tracking"] = json!({"status":"UNAVAILABLE"});
        return;
    }
    let Some(scope) = tracking["scopes"]
        .as_array()
        .and_then(|a| a.iter().find(|s| s["attempt"] == value["attempt_id"]))
    else {
        value["tracking"] = json!({"status":"NOT_STARTED"});
        return;
    };
    value["metrics"] = scope["metrics"].clone();
    let mut view = json!({});
    for (name, state, route) in [
        ("wandb", scope, &tracking["wandb"]),
        ("mlflow", &scope["mlflow"], &tracking["wandb"]["mlflow"]),
    ] {
        if route["enabled"] != true {
            view[name] = json!({"status":"DISABLED","reason":route["reason"]});
            continue;
        }
        let mut target = json!({});
        for field in [
            "status",
            "error",
            "confirmed",
            "total",
            "pending",
            "last_confirmed_at",
            "skipped_points",
            "skipped_names",
            "skipped_params",
            "url",
        ] {
            if !state[field].is_null() {
                target[field] = state[field].clone();
            }
        }
        if target["status"].is_null() {
            target["status"] = json!("UNAVAILABLE");
        }
        view[name] = target;
    }
    value["tracking"] = view;
}

#[test]
fn unknown_run_with_empty_discovery_explains_only_exact_confirmation_evidence() {
    for timing_attempt in [json!("attempt-001"), json!("attempt-002"), Value::Null] {
        let mut step = begin(
            "",
            &json!({"capabilities":["execution-progress.v1"]}),
            None,
            Selection {
                project: Some("sample"),
                run: Some("example"),
                attempt: None,
            },
            false,
        )
        .unwrap();
        for (path, mut response) in [
            (
                "/api/runs/sample/example",
                json!({
                    "evidence":{"scheduler":{"state":"UNKNOWN","attempt_id":"attempt-001"}},
                    "timing":{"attempt_id":timing_attempt,"confirmation_wait_seconds":960,
                        "confirmation_reason":"MISSING_SLURM_PREPARATION"}
                }),
            ),
            (
                "/api/runs/sample/example/attempts",
                json!({
                    "current_attempt_id":"attempt-001",
                    "attempts":[{"attempt_id":"attempt-001","identity":"example::attempt-001"}]
                }),
            ),
            (
                "/api/experiments/sample/example/submissions",
                json!({"submissions":[]}),
            ),
            (
                "/api/runs/sample/example/attempts/attempt-001/collection",
                json!({"attempt_id":"attempt-001"}),
            ),
        ] {
            let Step::Read(read) = step else {
                panic!("missing observation")
            };
            assert_eq!(read.path(), path);
            response["project"] = json!("sample");
            response["run_id"] = json!("example");
            step = read.accept(Ok(response)).unwrap();
        }
        let Step::Complete(mut value) = step else {
            panic!("unexpected extra observation")
        };
        attach_tracking(
            &mut value,
            &json!({"project":"sample","run_id":"example","scopes":[]}),
        );
        assert_eq!(value["tracking"]["status"], "NOT_STARTED");
        assert_eq!(value["progress"]["diagnostic"], "NO_EXACT_SUBMISSION");
        let rendered = crate::presentation::concise_status_for(&value, false).unwrap();
        assert!(rendered.contains("State: UNKNOWN"));
        let exact = timing_attempt == "attempt-001";
        assert_eq!(rendered.contains("reconciliation is blocked"), exact);
        assert_eq!(
            rendered.contains("Waiting for submission confirmation"),
            exact
        );
    }
}

#[test]
fn tracking_follows_the_selected_attempt_and_disabled_route() {
    let mut v = json!({"project":"p","run_id":"r","attempt_id":"attempt-002"});
    attach_tracking(
        &mut v,
        &json!({"project":"p","run_id":"r","wandb":{"enabled":false,"mlflow":{"enabled":true}},
        "scopes":[{"attempt":"attempt-001","metrics":{"records":100}},{"attempt":"attempt-002","metrics":{"records":3},"mlflow":{"status":"MLFLOW_SYNCED","confirmed":6,"total":6}}]}),
    );
    assert_eq!(v["metrics"]["records"], 3);
    assert_eq!(v["tracking"]["wandb"]["status"], "DISABLED");
    assert_eq!(v["tracking"]["mlflow"]["confirmed"], 6);
}

#[test]
fn metric_warnings_and_independent_provider_cursors_are_visible() {
    let doc = json!({"project":"p","run_id":"r","attempt_id":"attempt-001",
        "metrics":{"records":14,"invalid":2,"issues":[{"name":"train/loss","reason":"UNIT_MISMATCH","count":2}]},
        "tracking":{"wandb":{"status":"RETRY_PENDING","confirmed":7,"total":19},
                    "mlflow":{"status":"MLFLOW_SYNCED","confirmed":19,"total":19}}});
    for rendered in [
        crate::presentation::concise_status_for(&doc, false).unwrap(),
        crate::presentation::status_summary(&doc).unwrap(),
    ] {
        assert!(
            rendered.contains("UNIT_MISMATCH")
                && rendered.contains("7/19")
                && rendered.contains("19/19"),
            "{rendered}"
        );
    }
}

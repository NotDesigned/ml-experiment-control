//! Accept each response and choose the next read.
use super::*;

impl Flow {
    pub(super) fn accept(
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
                // Multiple live preparations can exist before the Run is materialized.
                // Keep the server's advice to query the exact saved preparation.
                Err(Error::Http(error))
                    if original_error.error_code == "EXPERIMENT_NOT_FOUND"
                        && error.status == 409
                        && error.error_code == "PREPARATION_ID_REQUIRED" =>
                {
                    Err(Error::Http(error))
                }
                // Let polling callers recover from transient discovery failures.
                Err(error) if crate::transport::is_transient_poll_error(&error) => Err(error),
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

    pub(super) fn unavailable_progress(&mut self, error: &ml_exp_core::diagnostic::HttpFailure) {
        self.progress = json!({"availability":"UNAVAILABLE","diagnostic":"SUBMISSION_PROGRESS_UNAVAILABLE","error":{"status":error.status,"error_code":error.error_code}});
    }

    pub(super) fn after_attempts(self) -> Result<Step, Error> {
        if self.materialized && self.progress_enabled && !self.evidence.contains_key("progress") {
            let mut path = format!(
                "/api/experiments/{}/{}/submissions",
                observation::segment(&self.reference.project)?,
                observation::segment(&self.reference.run_id)?
            );
            // Without a name the server lists the current Attempt only.
            if let Some(attempt) = self
                .attempt
                .as_deref()
                .filter(|id| self.listing["current_attempt_id"] != *id)
            {
                path.push_str(&format!("?attempt={}", observation::segment(attempt)?));
            }
            self.request(Phase::Discover, path)
        } else {
            self.collection()
        }
    }

    pub(super) fn collection(self) -> Result<Step, Error> {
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

    pub(super) fn expanded(mut self) -> Result<Step, Error> {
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

    pub(super) fn layer(&self, name: &str) -> Value {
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

    // The final exchange can land between the Run and Collection GETs.
    // Take the receipt layers together only when the same cloud job now has
    // a terminal verdict and matching worker and training evidence.
    pub(super) fn receipt_layers(&self) -> (Value, Value, Value) {
        let scheduler = self.layer("scheduler");
        let old = &scheduler["detail"];
        let evidence = &self.collection["evidence"];
        let current = &evidence["scheduler"];
        let detail = &current["detail"];
        let training = &self.collection["training"];
        let confirmed = match (detail["run_state"].as_str(), training["status"].as_str()) {
            (Some("SUCCEEDED"), Some("COMPLETED")) => training["exit_code"] == 0,
            (Some("FAILED"), Some("FAILED"))
            | (Some("TIMEOUT"), Some("TIMED_OUT"))
            | (Some("CANCELLED"), Some("CANCELLED")) => true,
            _ => false,
        };
        if confirmed
            && scheduler["state"] == "SUCCEEDED"
            && old["run_state"] == "UNVERIFIED"
            && current["state"] == "SUCCEEDED"
            && self.collection["run_state"] == detail["run_state"]
            && [old, detail].iter().all(|d| {
                matches!(
                    d["raw_state"].as_str(),
                    Some("Succeeded" | "SucceededReserving")
                )
            })
            && ["backend", "backend_job_id"].iter().all(|&key| {
                old[key].as_str().is_some_and(|id| !id.is_empty()) && old[key] == detail[key]
            })
            && ["scheduler", "worker", "process"]
                .iter()
                .all(|&name| evidence[name]["attempt_id"] == scheduler["attempt_id"])
            && evidence["worker"]["state"] == "FINISHED"
            && evidence["process"]["state"] == training["status"]
        {
            return (
                current.clone(),
                evidence["process"].clone(),
                evidence["worker"].clone(),
            );
        }
        (scheduler, self.layer("process"), self.layer("worker"))
    }
}

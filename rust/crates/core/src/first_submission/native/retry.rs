//! Explicit same-Run continuation. No clock, checkpoint selection or scheduler
//! effect is hidden in this module. Resource estimates do not gate retries.
use super::{Binding, Error, Result, creation::StateSource, decode, field};
use crate::{canonical, checkpoints, identity, slurm};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

pub const CONTRACT: &str = "native-attempt-retry.v1";
/// The checkpoint an Attempt begins with, and its archive.
const START: [&str; 3] = ["resume_from", "native_checkpoint", slurm::staging::ARCHIVE];
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartFrom {
    pub run_id: String,
    /// Left out by a request, it is the retried Attempt; the server fills it in.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub attempt_id: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    #[serde(default)]
    pub confirmation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_from: Option<checkpoints::Reference>,
    /// Explicit restart after the parent job is terminal. It begins as the Run did, with
    /// the checkpoint that the Run was frozen with, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart_from: Option<StartFrom>,
    /// Optional cost metadata; this value does not gate submission.
    #[serde(default)]
    pub max_gpu_hours: f64,
    #[serde(default)]
    pub reason: String,
}
impl Request {
    pub fn validate(&self, action: &str) -> Result<()> {
        crate::operations::validate_action_id(action).map_err(|_| Error("parent Action"))?;
        match (&self.resume_from, &self.restart_from) {
            (Some(reference), None) => reference
                .validate()
                .map_err(|_| Error("retry checkpoint"))?,
            (None, Some(reference)) => {
                identity::validate_id(&reference.run_id).map_err(|_| Error("retry Run"))?;
                number(&reference.attempt_id)?;
            }
            _ => return Err(Error("exactly one retry source is required")),
        }
        Ok(())
    }
    /// Whether the request leaves an Attempt for the server to fill in.
    pub fn unresolved(&self) -> bool {
        self.resume_from
            .as_ref()
            .is_some_and(checkpoints::Reference::unresolved)
            || self
                .restart_from
                .as_ref()
                .is_some_and(|start| start.attempt_id.is_empty())
    }
    /// Validate a request as received, whose Attempt may be left to the server.
    /// Nothing is planned, hashed or frozen until [`Request::validate`] passes.
    pub fn validate_received(&self, action: &str) -> Result<()> {
        let mut filled = self.clone();
        if let Some(reference) = filled.resume_from.as_mut() {
            reference
                .validate_received()
                .map_err(|_| Error("retry checkpoint"))?;
            if reference.unresolved() {
                reference.attempt_id = "attempt-001".into();
            }
        }
        if let Some(start) = filled
            .restart_from
            .as_mut()
            .filter(|start| start.attempt_id.is_empty())
        {
            start.attempt_id = "attempt-001".into();
        }
        filled.validate(action)
    }
    pub fn parent(&self) -> Result<(&str, &str)> {
        match (&self.resume_from, &self.restart_from) {
            (Some(r), None) => Ok((&r.run_id, &r.attempt_id)),
            (None, Some(r)) => Ok((&r.run_id, &r.attempt_id)),
            _ => Err(Error("exactly one retry source is required")),
        }
    }
    pub fn checkpoint(&self) -> Result<&checkpoints::Reference> {
        self.resume_from
            .as_ref()
            .filter(|_| self.restart_from.is_none())
            .ok_or(Error("checkpoint retry required"))
    }
    pub fn identity(&self, action: &str) -> Result<String> {
        self.validate(action)?;
        canonical::protocol_identity(
            &json!({"contract":CONTRACT,"parent_action":action,"request":self}),
        )
        .map_err(|_| Error("retry request identity"))
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub contract: String,
    pub parent_action: String,
    pub parent_binding: Binding,
    pub parent_job_id: String,
    pub backend_id: String,
    pub termination: slurm::StatusObservation,
    pub request: Request,
    pub request_sha256: String,
    pub reserved_gpu_seconds: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_resources: Option<slurm::Resources>,
    pub created_at: String,
}

pub fn number(attempt: &str) -> Result<u32> {
    identity::validate_attempt(attempt).map_err(|_| Error("Attempt identity"))?;
    let n: u32 = attempt
        .strip_prefix("attempt-")
        .ok_or(Error("Attempt identity"))?
        .parse()
        .map_err(|_| Error("Attempt identity"))?;
    if n == 0 || format!("attempt-{n:03}") != attempt {
        return Err(Error("Attempt limit"));
    }
    Ok(n)
}
pub fn next(attempt: &str) -> Result<String> {
    let n = number(attempt)?
        .checked_add(1)
        .ok_or(Error("Attempt limit"))?;
    let value = format!("attempt-{n:03}");
    number(&value)?;
    Ok(value)
}
fn reservation(run: &Value, count: u32) -> Result<u64> {
    let gpus = run["resources"]["gpus"]
        .as_u64()
        .ok_or(Error("GPU reservation"))?;
    reservation_for_gpus(run, gpus, count)
}
fn reservation_for_gpus(run: &Value, gpus: u64, count: u32) -> Result<u64> {
    let seconds = slurm::walltime_seconds(field(&run["backend"], "time")?)
        .map_err(|_| Error("walltime reservation"))?;
    gpus.checked_mul(seconds)
        .and_then(|v| v.checked_mul(u64::from(count)))
        .ok_or(Error("cumulative reservation"))
}
impl Receipt {
    pub fn validate(&self, run: &Value, attempt_id: &str) -> Result<()> {
        let parent = &self.parent_binding;
        let status = &self.termination.status;
        let count = number(attempt_id)?;
        status
            .validate()
            .map_err(|_| Error("retry terminal evidence"))?;
        let valid_budget = if let Some(fb) = &self.fallback_resources {
            fb.validate_compute()
                .map_err(|_| Error("fallback resources"))?;
            let max_g = run["resources"]["gpus"]
                .as_u64()
                .ok_or(Error("GPU reservation"))?;
            u64::from(fb.gpus) >= 1
                && u64::from(fb.gpus) <= max_g
                && self.reserved_gpu_seconds == reservation_for_gpus(run, u64::from(fb.gpus), 1)?
        } else {
            [reservation(run, 1)?, reservation(run, count)?].contains(&self.reserved_gpu_seconds)
        };
        if self.contract != CONTRACT
            || next(&parent.attempt_id)? != attempt_id
            || parent.project != field(run, "project")?
            || parent.run_id != field(run, "run_id")?
            || self.request.parent()? != (parent.run_id.as_str(), parent.attempt_id.as_str())
            || self.request_sha256 != self.request.identity(&self.parent_action)?
            || self.termination.retained_previous
            || !status.state.is_terminal()
            || status.job_id.as_str() != self.parent_job_id
            || status.scheduler_name
                != slurm::scheduler_job_name(&parent.run_id, &parent.attempt_id)
                    .map_err(|_| Error("parent scheduler name"))?
            || status.ssh_alias != self.backend_id
            || !slurm::component(&self.backend_id)
            || status.partition != field(&run["backend"], "partition")?
            || !valid_budget
            || OffsetDateTime::parse(&self.created_at, &Rfc3339).is_err()
            || [
                &parent.project_sha256,
                &parent.run_sha256,
                &parent.attempt_sha256,
                &parent.source_receipt_sha256,
                &parent.backend_config_sha256,
            ]
            .iter()
            .any(|v| !slurm::helper::valid_digest(v))
        {
            return Err(Error("retry receipt or cumulative budget"));
        }
        Ok(())
    }
}
pub fn validate_attempt(run: &Value, attempt: &Value, binding: &Binding) -> Result<Receipt> {
    let receipt: Receipt = serde_json::from_value(attempt["native_retry"].clone())
        .map_err(|_| Error("retry receipt"))?;
    receipt.validate(run, &binding.attempt_id)?;
    // Earlier servers left the Run's own checkpoint out of a restart.
    let requested = attempt.get(slurm::staging::ARCHIVE).is_none()
        && attempt["resume_from"] == json!(receipt.request.resume_from);
    let frozen = receipt.request.resume_from.is_none()
        && START.iter().all(|key| attempt.get(key) == run.get(key));
    // An operator may edit the SSH settings between two Attempts, so the parent's hash of
    // them is not compared.
    if !(requested || frozen)
        || receipt.parent_binding.run_sha256 != binding.run_sha256
        || receipt.parent_binding.project_sha256 != binding.project_sha256
        || receipt.parent_binding.source_receipt_sha256 != binding.source_receipt_sha256
        || attempt["attempt_created_at"] != receipt.created_at
    {
        return Err(Error("retry authority binding"));
    }
    let strip = |v: &Value| -> Result<Value> {
        let mut value = v.as_object().cloned().ok_or(Error("retry manifest"))?;
        for key in ["attempt_id", "attempt_created_at", "native_retry"]
            .iter()
            .chain(&START)
        {
            value.remove(*key);
        }
        Ok(Value::Object(value))
    };
    let mut expected_run = run.clone();
    if let Some(fb) = &receipt.fallback_resources {
        let gpu =
            slurm::parse_gres(field(&run["backend"], "gres")?).map_err(|_| Error("GPU request"))?;
        expected_run["resources"] = json!(fb);
        expected_run["backend"]["gres"] = json!(format!("gpu:{}:{}", gpu.gpu_type, fb.gpus));
    }
    let state = &attempt["native_creation"]["resume_state_from"];
    if *state != run["native_creation"]["resume_state_from"] {
        let source: StateSource = decode(state)?;
        if source.project.is_some()
            || source.run_id != binding.run_id
            || number(&source.attempt_id)? >= number(&binding.attempt_id)?
        {
            return Err(Error("retry state source"));
        }
        expected_run["native_creation"]["resume_state_from"] = state.clone();
    }
    if strip(&expected_run)? != strip(attempt)? {
        return Err(Error("retry changed scientific manifest"));
    }
    Ok(receipt)
}
pub struct Authority<'a> {
    pub backend_id: &'a str,
    pub parent: Binding,
    pub action: &'a str,
    pub job: &'a str,
    pub termination: slurm::StatusObservation,
    pub checkpoint: &'a Value,
    /// The earlier Attempt of this Run whose `state/` the next one reads. None keeps what
    /// the Run was frozen with.
    pub resume_state_from: Option<StateSource>,
}
pub fn plan(run: &Value, request: Request, authority: Authority<'_>, now: &str) -> Result<Value> {
    plan_with_resources(run, request, authority, None, now)
}
pub fn plan_with_resources(
    run: &Value,
    request: Request,
    authority: Authority<'_>,
    fallback_resources: Option<slurm::Resources>,
    now: &str,
) -> Result<Value> {
    let Authority {
        backend_id,
        parent,
        action,
        job,
        termination,
        checkpoint,
        resume_state_from,
    } = authority;
    let attempt_id = next(&parent.attempt_id)?;
    let reserved_gpu_seconds = match &fallback_resources {
        Some(fb) => reservation_for_gpus(run, u64::from(fb.gpus), 1)?,
        None => reservation(run, 1)?,
    };
    let receipt = Receipt {
        contract: CONTRACT.into(),
        parent_action: action.into(),
        parent_binding: parent,
        parent_job_id: job.into(),
        backend_id: backend_id.into(),
        termination,
        request: request.clone(),
        request_sha256: request.identity(action)?,
        reserved_gpu_seconds,
        fallback_resources: fallback_resources.clone(),
        created_at: now.into(),
    };
    receipt.validate(run, &attempt_id)?;
    if let Some(reference) = &request.resume_from {
        let (context, _) =
            checkpoints::validate_document(checkpoint, None, Some(&reference.checkpoint_id))
                .map_err(|_| Error("retry checkpoint receipt"))?;
        if context.project != field(run, "project")?
            || context.run_id != reference.run_id
            || context.attempt_id != reference.attempt_id
            || context.source_id != field(run, "source_id")?
            || context.image_id != field(run, "image_id")?
        {
            return Err(Error("retry checkpoint provenance"));
        }
    } else if !checkpoint.is_null() {
        return Err(Error("restart checkpoint"));
    }
    let mut attempt = run.clone();
    if let Some(fb) = &fallback_resources {
        let gpu =
            slurm::parse_gres(field(&run["backend"], "gres")?).map_err(|_| Error("GPU request"))?;
        attempt["resources"] = json!(fb);
        attempt["backend"]["gres"] = json!(format!("gpu:{}:{}", gpu.gpu_type, fb.gpus));
    }
    attempt["attempt_id"] = json!(attempt_id);
    attempt["attempt_created_at"] = json!(now);
    if let Some(reference) = &request.resume_from {
        attempt
            .as_object_mut()
            .ok_or(Error("retry manifest"))?
            .remove(slurm::staging::ARCHIVE);
        attempt["resume_from"] = json!(reference);
        attempt["native_checkpoint"] = checkpoint.clone();
    }
    if let Some(source) = resume_state_from {
        attempt["native_creation"]["resume_state_from"] = json!(source);
    }
    attempt["native_retry"] = json!(receipt);
    Ok(attempt)
}

#[cfg(test)]
mod tests {
    use super::*;
    const ACTION: &str = "action-0123456789abcdef";
    fn checkpoint() -> String {
        format!("checkpoint.{}", "e".repeat(64))
    }
    #[test]
    fn a_request_may_leave_its_attempt_to_the_server_but_not_be_hashed_so() {
        for body in [
            json!({"resume_from":{"run_id":"trial","checkpoint_id":checkpoint()}}),
            json!({"restart_from":{"run_id":"trial"}}),
        ] {
            let request: Request = serde_json::from_value(body.clone()).unwrap();
            assert!(request.unresolved());
            request.validate_received(ACTION).unwrap();
            assert!(request.validate(ACTION).is_err());
            assert!(request.identity(ACTION).is_err());
        }
        let explicit: Request = serde_json::from_value(
            json!({"resume_from":{"run_id":"trial","attempt_id":"attempt-001","checkpoint_id":checkpoint()}}),
        )
        .unwrap();
        assert!(!explicit.unresolved());
        explicit.validate_received(ACTION).unwrap();
        let mut filled: Request = serde_json::from_value(
            json!({"resume_from":{"run_id":"trial","checkpoint_id":checkpoint()}}),
        )
        .unwrap();
        filled.resume_from.as_mut().unwrap().attempt_id = "attempt-001".into();
        // Filled in, it is the same request and identity as the explicit one.
        assert_eq!(filled, explicit);
        assert_eq!(
            filled.identity(ACTION).unwrap(),
            explicit.identity(ACTION).unwrap()
        );
        let malformed: Request = serde_json::from_value(
            json!({"resume_from":{"run_id":"trial","attempt_id":"attempt-1","checkpoint_id":checkpoint()}}),
        )
        .unwrap();
        assert!(malformed.validate_received(ACTION).is_err());
    }
}

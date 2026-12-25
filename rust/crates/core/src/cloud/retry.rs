//! Cloud continuation is a new immutable Attempt, never a replay of an unknown
//! provider create. The caller supplies a freshly reconciled exact parent job.
use super::*;
use crate::{
    checkpoints,
    first_submission::native::{
        Binding,
        retry::{self, Request},
    },
};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};
pub const CONTRACT: &str = "native-cloud-retry.v1";
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub contract: String,
    pub parent_action: String,
    pub parent_binding: Binding,
    pub parent_job_sha256: String,
    pub termination: JobObservation,
    pub request: Request,
    pub request_sha256: String,
    pub reserved_gpu_seconds: u64,
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_resources: Option<crate::slurm::Resources>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_allocation: Option<pai::Allocation>,
    /// Provenance-resolved ancestor Attempt `state/` to expose as `$RESUME_STATE_DIR`
    /// (skips empty/unstarted intermediate Attempts and cross-Run rescale placeholders).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_state_from: Option<crate::first_submission::native::creation::StateSource>,
    /// The parent's own `resume_from`, when an automatic step replaces a job that never ran:
    /// the next one restores the same checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_resume_from: Option<checkpoints::Reference>,
}
impl Receipt {
    pub fn validate(&self, run: &Value, attempt: &str) -> Result<()> {
        self.request
            .validate(&self.parent_action)
            .map_err(|_| Error("retry request"))?;
        let b = &self.parent_binding;
        let count = retry::number(attempt).map_err(|_| Error("retry count"))?;
        if self.parent_resume_from.as_ref().is_some_and(|earlier| {
            self.request.restart_from.is_none()
                || earlier.run_id != b.run_id
                || retry::number(&earlier.attempt_id).unwrap_or(count) >= count - 1
        }) {
            return Err(Error("retry checkpoint"));
        }
        let run_gpus = run["resources"]["gpus"]
            .as_u64()
            .ok_or(Error("retry budget"))?;
        let walltime = run["native_cloud"]["walltime_seconds"]
            .as_u64()
            .ok_or(Error("retry budget"))?;
        let per_attempt = run_gpus
            .checked_mul(walltime)
            .ok_or(Error("retry budget"))?;
        let valid_budget = if let Some(fb) = &self.fallback_resources {
            fb.validate_compute()
                .map_err(|_| Error("fallback resources"))?;
            if fb.memory_gb.is_none() || fb.gpus == 0 || u64::from(fb.gpus) > run_gpus {
                return Err(Error("fallback resources bounds"));
            }
            self.reserved_gpu_seconds <= per_attempt
        } else {
            self.reserved_gpu_seconds == per_attempt
                || per_attempt.checked_mul(u64::from(count)) == Some(self.reserved_gpu_seconds)
        };
        if self.contract != CONTRACT
            || retry::next(&b.attempt_id).map_err(|_| Error("retry sequence"))? != attempt
            || run["project"] != b.project
            || run["run_id"] != b.run_id
            || !helper::valid_digest(&self.parent_job_sha256)
            || self.request.parent().map_err(|_| Error("retry parent"))?
                != (b.run_id.as_str(), b.attempt_id.as_str())
            || !self.termination.state.is_terminal()
            || self.termination.job_id.is_empty()
            || self.request_sha256
                != self
                    .request
                    .identity(&self.parent_action)
                    .map_err(|_| Error("retry identity"))?
            || !valid_budget
            || OffsetDateTime::parse(&self.created_at, &Rfc3339).is_err()
            || [
                &b.project_sha256,
                &b.run_sha256,
                &b.attempt_sha256,
                &b.source_receipt_sha256,
                &b.backend_config_sha256,
            ]
            .iter()
            .any(|v| !helper::valid_digest(v))
        {
            return Err(Error("cloud retry authority"));
        }
        Ok(())
    }
}
pub fn plan(run: &Value, receipt: Receipt, checkpoint: &Value) -> Result<Value> {
    let next =
        retry::next(&receipt.parent_binding.attempt_id).map_err(|_| Error("retry sequence"))?;
    receipt.validate(run, &next)?;
    let restored = receipt
        .request
        .resume_from
        .as_ref()
        .or(receipt.parent_resume_from.as_ref());
    if let Some(reference) = restored {
        let (context, _) =
            checkpoints::validate_document(checkpoint, None, Some(&reference.checkpoint_id))
                .map_err(|_| Error("retry checkpoint"))?;
        if context.project != receipt.parent_binding.project
            || context.run_id != reference.run_id
            || context.attempt_id != reference.attempt_id
            || run["source_id"] != context.source_id
            || run["image_id"] != context.image_id
        {
            return Err(Error("retry checkpoint provenance"));
        }
    } else if !checkpoint.is_null() && *checkpoint != run["native_checkpoint"] {
        return Err(Error("startup retry cannot restore another checkpoint"));
    }
    let mut attempt = run.clone();
    attempt["attempt_id"] = json!(next);
    attempt["attempt_created_at"] = json!(receipt.created_at);
    if let Some(fb) = &receipt.fallback_resources {
        attempt["resources"] = json!(fb);
    }
    if let Some(reference) = restored {
        attempt["resume_from"] = json!(reference);
        attempt["native_checkpoint"] = checkpoint.clone();
    } else if run["native_checkpoint"].is_null() {
        // The Run's science says it continues from something this cannot restore.
        if !run["resume_from"].is_null() {
            return Err(Error("retry cannot restore the Run's frozen checkpoint"));
        }
        attempt["resume_from"] = Value::Null;
        attempt["native_checkpoint"] = Value::Null;
    }
    // Otherwise the copy above keeps the checkpoint the Run was frozen with: its
    // `resume_from` and `protocol_id` claim it, so training from step 0 would be false.
    attempt["native_cloud_retry"] = json!(receipt);
    Ok(attempt)
}
pub fn validate_attempt(run: &Value, attempt: &Value, binding: &Binding) -> Result<()> {
    let receipt: Receipt = serde_json::from_value(attempt["native_cloud_retry"].clone())
        .map_err(|_| Error("retry receipt"))?;
    receipt.validate(run, &binding.attempt_id)?;
    let b = &receipt.parent_binding;
    if b.project != binding.project
        || b.run_id != binding.run_id
        || b.project_sha256 != binding.project_sha256
        || b.run_sha256 != binding.run_sha256
        || b.source_receipt_sha256 != binding.source_receipt_sha256
        || b.backend_config_sha256 != binding.backend_config_sha256
        || plan(run, receipt, &attempt["native_checkpoint"])? != *attempt
    {
        return Err(Error("retry frozen manifest"));
    }
    Ok(())
}
#[cfg(test)]
mod tests;

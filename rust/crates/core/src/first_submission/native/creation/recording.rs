//! What a request writes into the frozen documents of its Run on every backend. A backend
//! adds only what no other one has.
use super::*;

/// Set each field whose value is given.
fn set<const N: usize>(document: &mut Value, fields: [(&str, Option<Value>); N]) {
    for (name, value) in fields {
        if let Some(value) = value {
            document[name] = value;
        }
    }
}
fn given<T: Serialize>(list: &[T]) -> Option<Value> {
    (!list.is_empty()).then(|| json!(list))
}

impl Request {
    /// The inputs that decide whether two evaluations can be compared.
    pub(crate) fn record_protocol(&self, protocol: &mut Value) {
        set(
            protocol,
            [
                ("data", given(&self.data)),
                ("env", (!self.env.is_empty()).then(|| json!(self.env))),
                (
                    "data_preparation",
                    self.data_preparation.as_ref().map(|v| json!(v)),
                ),
                ("resume_from", self.resume_from.as_ref().map(|v| json!(v))),
                (
                    "code_source_id",
                    self.code_source_id.as_ref().map(|v| json!(v)),
                ),
                ("mount_runs", given(&self.mount_runs)),
                ("shared_data", given(&self.shared_data)),
                ("torchrun", self.torchrun.then(|| json!(true))),
            ],
        );
    }

    /// What the Run is, and the inputs that were chosen for it.
    pub(crate) fn record_description(
        &self,
        run: &mut Value,
        datasets: &[crate::datasets::Mount],
        checkpoint: Option<&Value>,
    ) {
        set(
            run,
            [
                ("workspace", self.workspace.as_ref().map(|v| json!(v))),
                (
                    "display",
                    (!self.display.is_empty()).then(|| json!(self.display)),
                ),
                ("group", self.group.as_ref().map(|v| json!(v))),
                (
                    "resume_from",
                    checkpoint.is_some().then(|| json!(self.resume_from)),
                ),
                ("native_checkpoint", checkpoint.cloned()),
                ("artifacts", self.artifacts.as_ref().map(|v| json!(v))),
                (
                    "data_preparation",
                    self.data_preparation.as_ref().map(|v| json!(v)),
                ),
                ("native_datasets", given(datasets)),
                ("wandb", self.wandb.as_ref().map(|v| v.to_value())),
                ("mlflow", self.mlflow.as_ref().map(|v| v.to_value())),
            ],
        );
    }

    /// How the job runs and continues: the options below `native_creation` on Slurm and
    /// `native_cloud` elsewhere. `managed::options` reads them back for the worker.
    pub(crate) fn record_options(&self, options: &mut Value) {
        set(
            options,
            [
                ("torchrun", self.torchrun.then(|| json!(true))),
                (
                    "resume_state_from",
                    self.resume_state_from.as_ref().map(|v| json!(v)),
                ),
                (
                    "drain_grace_seconds",
                    self.drain_grace_seconds.map(|v| json!(v)),
                ),
                (
                    "stall_timeout_seconds",
                    self.stall_timeout_seconds.map(|v| json!(v)),
                ),
                ("mount_runs", given(&self.mount_runs)),
                ("min_gpus", self.min_gpus.map(|v| json!(v))),
                (
                    "fallback_timeout_seconds",
                    self.fallback_timeout_seconds.map(|v| json!(v)),
                ),
                ("target_gpus", self.target_gpus.map(|v| json!(v))),
            ],
        );
    }
}

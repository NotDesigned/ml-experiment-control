//! The one decision about which backend owns a Run or an Action. It sits above
//! each backend's service and reaches a provider only by calling those services.
//! A failed read is an answer of its own: it never falls through to a backend.
use crate::{
    api::Api,
    backends::{cloud::service as cloud, slurm::service as slurm},
    error::{Error, error},
};
use ml_exp_core::records::{ActionKind, RunKind};
use serde::Deserialize;
use serde_json::Value;
use std::sync::{Arc, atomic::AtomicBool};

pub enum Owner {
    Slurm(Arc<slurm::Service>),
    Cloud(Arc<cloud::Service>),
}
pub(crate) mod continuation {
    use serde::{Deserialize, Serialize};
    use serde_json::{Value, json};

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct ContinueRequest {
        /// Bind native continuation to the submission observed before uploading code.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub parent_submission_id: Option<String>,
        #[serde(default)]
        pub new_run_id: Option<String>,
        #[serde(default)]
        pub gpus: Option<u32>,
        #[serde(default)]
        pub cpus: Option<u32>,
        #[serde(default)]
        pub memory_gb: Option<u32>,
        #[serde(default)]
        pub walltime_seconds: Option<u64>,
        #[serde(default)]
        pub allocation: Option<ml_exp_core::cloud::pai::Allocation>,
        #[serde(default)]
        pub priority: Option<u8>,
        #[serde(default)]
        pub retry_on_preempt: Option<u32>,
        #[serde(default)]
        pub max_continuations: Option<u32>,
        #[serde(default)]
        pub drain_grace_seconds: Option<u64>,
        #[serde(default)]
        pub stall_timeout_seconds: Option<u64>,
        #[serde(default)]
        pub min_gpus: Option<u32>,
        #[serde(default)]
        pub fallback_timeout_seconds: Option<u64>,
        #[serde(default)]
        pub target_gpus: Option<u32>,
        #[serde(default)]
        pub checkpoint_id: Option<String>,
        /// Optional newly uploaded code source ID (`--update-code` / `--reupload-code`); omitted freezes the parent's exact code snapshot.
        #[serde(default)]
        pub code_source_id: Option<String>,
        /// Optional target executor for cross-executor OSS checkpoint continuation (e.g. `colab-a100` -> `pai-h200`).
        #[serde(default)]
        pub executor: Option<String>,
        /// Optional target runtime ID (or prebuilt runtime name) when switching executors.
        #[serde(default)]
        pub runtime_id: Option<String>,
        /// Optional complete command replacement (`-- <CMD...>`).
        #[serde(default)]
        pub command: Option<Vec<String>>,
        /// Optional `KEY=VALUE` training hyperparameter overrides (`--override train.micro_batch_size=16`).
        #[serde(default)]
        pub overrides: Vec<String>,
        /// Optional environment variable overrides (`--env KEY=VALUE`).
        #[serde(default)]
        pub env: std::collections::BTreeMap<String, String>,
        /// Explicitly start a new W&B Run instead of continuing the parent Run's W&B curve.
        #[serde(default)]
        pub new_wandb_run: bool,
    }

    fn parse_override_scalar(raw: &str) -> Value {
        if let Ok(b) = raw.parse::<bool>() {
            return json!(b);
        }
        if let Ok(i) = raw.parse::<i64>() {
            return json!(i);
        }
        if let Ok(f) = raw.parse::<f64>() {
            if f.is_finite() {
                return json!(f);
            }
        }
        json!(raw)
    }

    /// Default name of a continuation: the parent's own name and a digest of the
    /// request, so a repeated request finds the Run it already created.
    pub(crate) fn default_run_id(parent: &str, digest: &str) -> String {
        let base: String = parent.chars().take(56).collect();
        let base = base.trim_end_matches(['-', '_', '.']);
        format!("{base}-c{}", &digest[..6])
    }

    /// Apply `KEY=VALUE` training overrides to `command` (updating matching existing
    /// `KEY=...`, `--KEY=...`, `--override KEY=...`, or `--KEY VAL` tokens in place,
    /// or appending cleanly when absent) and mirror them into `parameters`.
    pub(crate) fn apply_command_overrides(
        command: &mut Vec<String>,
        parameters: &mut serde_json::Map<String, Value>,
        overrides: &[String],
    ) -> Result<(), &'static str> {
        for item in overrides {
            let trimmed = item.trim();
            let Some((raw_key, val)) = trimmed.split_once('=') else {
                return Err("invalid command override");
            };
            let key = raw_key.trim().trim_start_matches('-');
            if key.is_empty() || key.len() > 256 || trimmed.contains('\0') || trimmed.len() > 4096 {
                return Err("invalid command override");
            }
            let plain_prefix = format!("{key}=");
            let flag_prefix = format!("--{key}=");
            let exact_flag = format!("--{key}");
            let mut replaced = false;

            let mut i = 0usize;
            while i < command.len() {
                if matches!(command[i].as_str(), "--override" | "-o") && i + 1 < command.len() {
                    let next_tok = command[i + 1].trim_start_matches('-');
                    if next_tok.starts_with(&plain_prefix) {
                        command[i + 1] = format!("{key}={val}");
                        replaced = true;
                    }
                    i += 2;
                    continue;
                }
                if command[i].starts_with(&plain_prefix) {
                    command[i] = format!("{key}={val}");
                    replaced = true;
                } else if command[i].starts_with(&flag_prefix) {
                    command[i] = format!("--{key}={val}");
                    replaced = true;
                } else if command[i] == exact_flag
                    && i + 1 < command.len()
                    && !command[i + 1].starts_with("--")
                {
                    command[i + 1] = val.to_owned();
                    replaced = true;
                    i += 2;
                    continue;
                }
                i += 1;
            }

            if !replaced {
                let uses_override_flag = command
                    .windows(2)
                    .any(|w| matches!(w[0].as_str(), "--override" | "-o") && w[1].contains('='));
                if uses_override_flag {
                    command.push("--override".into());
                    command.push(format!("{key}={val}"));
                } else if raw_key.trim().starts_with("--") {
                    command.push(format!("--{key}={val}"));
                } else {
                    command.push(format!("{key}={val}"));
                }
            }
            parameters.insert(key.to_owned(), parse_override_scalar(val));
        }
        Ok(())
    }
}

impl Owner {
    pub(crate) fn continue_run(
        &self,
        project: &str,
        run: &str,
        request: continuation::ContinueRequest,
        now: &str,
    ) -> Result<Value, Error> {
        match self {
            Self::Cloud(service) => service
                .continue_run(project, run, request, now)
                .map_err(Into::into),
            Self::Slurm(service) => service
                .continue_run(project, run, request, now)
                .map_err(Into::into),
        }
    }
}

type Cloud = Option<Arc<cloud::Service>>;
type Slurm = Option<Arc<slurm::Service>>;

fn cloud_absent() -> Error {
    error(
        501,
        "CLOUD_NOT_CONFIGURED",
        "cloud submission service is not configured",
    )
}
fn slurm_absent() -> Error {
    error(
        501,
        "SUBMISSION_NOT_CONFIGURED",
        "native submissions are not explicitly configured",
    )
}
impl Owner {
    /// The Action store is shared, so either configured service can read it. An
    /// unknown Action keeps the reading service's own answer.
    pub fn of_action(cloud: Cloud, slurm: Slurm, action: &str) -> Result<Self, Error> {
        let kind = match (&cloud, &slurm) {
            (Some(service), _) => service.action_kind(action)?,
            (None, Some(service)) => service.action_kind(action)?,
            (None, None) => return Err(slurm_absent()),
        };
        Self::of_action_kind(kind, cloud, slurm)
    }
    fn of_action_kind(kind: ActionKind, cloud: Cloud, slurm: Slurm) -> Result<Self, Error> {
        match kind {
            ActionKind::Cloud => cloud.map(Self::Cloud).ok_or_else(cloud_absent),
            ActionKind::Slurm => slurm.map(Self::Slurm).ok_or_else(slurm_absent),
            ActionKind::Other => Err(error(
                404,
                "UNKNOWN_SUBMISSION",
                "Action is not an experiment Submission",
            )),
        }
    }
    /// Its only failure is an absent service, which a read-only view can tolerate.
    /// A Local or Authored Run reaches Slurm, whose admission refuses it by format.
    pub(crate) fn of_kind(kind: RunKind, cloud: Cloud, slurm: Slurm) -> Result<Self, Error> {
        match kind {
            RunKind::Cloud => cloud.map(Self::Cloud).ok_or_else(cloud_absent),
            RunKind::Slurm | RunKind::Local | RunKind::Authored => {
                slurm.map(Self::Slurm).ok_or_else(slurm_absent)
            }
        }
    }
    /// The owner, once it has confirmed the workspace, the deletion fence and an
    /// active Project. Every Run route passes this before any effect.
    pub fn of_run(
        kind: RunKind,
        cloud: Cloud,
        slurm: Slurm,
        project: &str,
        run: &str,
    ) -> Result<Self, Error> {
        let owner = Self::of_kind(kind, cloud, slurm)?;
        owner.gate(project, run)?;
        Ok(owner)
    }
    pub(crate) fn gate(&self, project: &str, run: &str) -> Result<(), Error> {
        match self {
            Self::Cloud(service) => service.validate_run(project, run)?,
            Self::Slurm(service) => service.validate_workspace(project, run)?,
        }
        Ok(())
    }
}
impl Api {
    pub fn action_owner(&self, action: &str) -> Result<Owner, Error> {
        Owner::of_action(self.cloud(), self.submissions(), action)
    }
    pub fn run_owner(&self, project: &str, run: &str) -> Result<Owner, Error> {
        Owner::of_run(
            self.run_kind(project, run)?,
            self.cloud(),
            self.submissions(),
            project,
            run,
        )
    }
    pub(crate) fn append_derived(
        &self,
        project: &str,
        run: &str,
        attempt: &str,
        sha256: &str,
        bytes: &[u8],
        now: &str,
    ) -> Result<Value, Error> {
        // Keep the original endpoint error when neither service is configured.
        if self.cloud().is_none() && self.submissions().is_none() {
            return Err(cloud_absent());
        }
        let owner = self.run_owner(project, run)?;
        let (_fence, records) = match &owner {
            Owner::Cloud(service) => service.derived_journal(project, run, attempt)?,
            Owner::Slurm(service) => service.derived_journal(project, run, attempt)?,
        };
        records
            .append_derived_jsonl(project, run, attempt, sha256, bytes, now)
            .map_err(Into::into)
    }
    /// For routes only the cloud service has. This chooses nothing.
    pub fn cloud_only(&self) -> Result<Arc<cloud::Service>, Error> {
        self.cloud().ok_or_else(cloud_absent)
    }
    /// For routes only the Slurm service has. This chooses nothing.
    pub fn slurm_only(&self) -> Result<Arc<slurm::Service>, Error> {
        self.submissions().ok_or_else(slurm_absent)
    }
}

/// The clock and identities of one operator request.
#[derive(Clone, Copy)]
pub struct Context<'a> {
    pub now: &'a str,
    pub expires: &'a str,
    pub transition_id: &'a str,
}
pub enum Operation {
    DownloadTicket(u64),
    Sync(ml_exp_core::cloud::exchange::Sync),
    Renew(ml_exp_core::renewal::Request),
    Execute {
        confirmation: String,
        reason: String,
    },
    Cancel(String),
    Retry(ml_exp_core::first_submission::native::retry::Request),
    Reconcile,
    Refresh,
    History,
    Checkpoint,
    Collect,
    Acknowledge(Acknowledge),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Acknowledge {
    pub proof: ml_exp_core::artifacts::DownloadProof,
    pub release: bool,
}
/// One operator change to an existing Submission, on the backend that owns it.
/// The two arms are written out on purpose: each operation keeps its own call and
/// its own ordering rules inside that backend's service.
pub fn apply(
    owner: Owner,
    action: &str,
    operation: Operation,
    context: Context<'_>,
) -> Result<Value, Error> {
    let cancelled = AtomicBool::new(false);
    let Context {
        now,
        transition_id: transition,
        ..
    } = context;
    match owner {
        Owner::Cloud(cloud) => match operation {
            Operation::DownloadTicket(part) => cloud.download_ticket(action, part, now),
            Operation::Sync(request) => cloud.synchronize(action, &request, now, &cancelled),
            Operation::Renew(request) => cloud.renew(action, request, context),
            Operation::Execute {
                confirmation,
                reason,
            } => cloud.execute(action, &confirmation, &reason, now, transition, &cancelled),
            Operation::Cancel(confirmation) => cloud.cancel(action, &confirmation, now, &cancelled),
            Operation::Retry(request) => cloud.retry(action, request, now, &cancelled),
            Operation::Reconcile => cloud.reconcile(action, now, transition, &cancelled),
            Operation::Refresh => cloud.refresh(action, now, &cancelled),
            // Counts of what the worker already pushed. Nothing is fetched.
            Operation::History => cloud.history(action),
            // The newest checkpoint the worker registered. Nothing is fetched.
            Operation::Checkpoint => cloud.latest_registered_checkpoint(action),
            Operation::Collect => cloud.collect_artifacts(action, now, &cancelled),
            Operation::Acknowledge(request) => {
                cloud.acknowledge_artifacts(action, request.proof, request.release, now)
            }
        }
        .map_err(Into::into),
        Owner::Slurm(slurm) => {
            let refreshing = matches!(
                &operation,
                Operation::History
                    | Operation::Refresh
                    | Operation::Checkpoint
                    | Operation::Collect
                    | Operation::Acknowledge(_)
            );
            match operation {
                Operation::DownloadTicket(_) => {
                    return Err(error(
                        422,
                        "DIRECT_DOWNLOAD_UNAVAILABLE",
                        "this backend streams downloads through its gateway",
                    ));
                }
                Operation::Sync(_) => {
                    return Err(error(
                        501,
                        "CLOUD_SYNC_NOT_CONFIGURED",
                        "CPU cloud synchronization is not configured for this submission",
                    ));
                }
                Operation::Renew(request) => slurm.renew(action, request, context),
                Operation::Execute {
                    confirmation,
                    reason,
                } => slurm.dispatch(action, &confirmation, &reason, context, &cancelled),
                Operation::Cancel(confirmation) => {
                    slurm.cancel(action, &confirmation, now, &cancelled)
                }
                Operation::Retry(request) => slurm.retry(action, request, now, &cancelled),
                Operation::Reconcile => slurm.reconcile(action, now, &cancelled),
                Operation::Refresh => slurm.refresh(action, now, &cancelled),
                // Pulls new metric lines over the gateway, because no worker pushes them.
                Operation::History => slurm.ingest_history(action, &cancelled),
                // Verifies the backend's ready marker before registering a checkpoint.
                Operation::Checkpoint => slurm.refresh_checkpoint(action, now, &cancelled),
                Operation::Collect => slurm.collect_artifacts(action, &cancelled),
                Operation::Acknowledge(request) => slurm.acknowledge_artifacts(
                    action,
                    request.proof,
                    request.release,
                    now,
                    &cancelled,
                ),
            }
            .map_err(|cause| slurm_failure(refreshing, cause))
        }
    }
}
fn slurm_failure(refreshing: bool, cause: slurm::Error) -> Error {
    if refreshing && matches!(cause, slurm::Error::Uncertain) {
        error(
            503,
            "WORKER_OBSERVATION_CACHE_UNCERTAIN",
            "the sample may have been saved; query it or repeat refresh; no scheduler effect was requested",
        )
    } else {
        cause.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_slurm_refresh_reports_an_uncertain_sample_instead_of_an_uncertain_effect() {
        let refreshed = slurm_failure(true, slurm::Error::Uncertain);
        assert_eq!(
            (refreshed.status, refreshed.code),
            (503, "WORKER_OBSERVATION_CACHE_UNCERTAIN")
        );
        let effect = slurm_failure(false, slurm::Error::Uncertain);
        let public = Error::from(slurm::Error::Uncertain);
        assert_eq!((effect.status, effect.code), (public.status, public.code));
        let other = slurm_failure(true, slurm::Error::Busy);
        assert_eq!((other.status, other.code), (503, "SUBMISSION_BUSY"));
    }

    fn answer(result: Result<Owner, Error>) -> (u16, &'static str) {
        let error = result.err().unwrap();
        (error.status, error.code)
    }
    #[test]
    fn an_absent_owner_answers_501_and_an_action_with_no_owner_is_unknown() {
        for (kind, expected) in [
            (ActionKind::Cloud, (501, "CLOUD_NOT_CONFIGURED")),
            (ActionKind::Slurm, (501, "SUBMISSION_NOT_CONFIGURED")),
            (ActionKind::Other, (404, "UNKNOWN_SUBMISSION")),
        ] {
            assert_eq!(answer(Owner::of_action_kind(kind, None, None)), expected);
        }
        for (kind, expected) in [
            (RunKind::Cloud, (501, "CLOUD_NOT_CONFIGURED")),
            (RunKind::Slurm, (501, "SUBMISSION_NOT_CONFIGURED")),
            (RunKind::Local, (501, "SUBMISSION_NOT_CONFIGURED")),
            (RunKind::Authored, (501, "SUBMISSION_NOT_CONFIGURED")),
        ] {
            assert_eq!(answer(Owner::of_kind(kind, None, None)), expected);
        }
        assert_eq!(
            answer(Owner::of_action(None, None, "action-1111111111111111")),
            (501, "SUBMISSION_NOT_CONFIGURED")
        );
    }
}

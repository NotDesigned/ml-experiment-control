//! Result effects with immutable bundle metadata and durable ACK intent. Payload
//! stays on the backend; download uses a separate bounded SSH byte stream.
use super::*;
use crate::backends::slurm::call;
use ml_exp_core::artifacts::{
    self,
    publication::{Command, State},
};
use serde::{Deserialize, Serialize};
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    request_sha256: String,
    state: State,
}
// A background collection can hold the shared submission namespace across SSH.
// Allow one more 25s lock window within the 120s HTTP budget. Never repeat
// an ACK intent, helper call or publication after acquiring the lock.
fn artifact_lock<T>(cancelled: &AtomicBool, mut acquire: impl FnMut() -> Result<T>) -> Result<T> {
    use std::sync::atomic::Ordering;
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Busy);
    }
    let lock = match acquire() {
        Err(Error::Busy) if !cancelled.load(Ordering::Relaxed) => acquire(),
        outcome => outcome,
    }?;
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Busy);
    }
    Ok(lock)
}

#[test]
fn result_lock_retries_only_pre_effect_contention() {
    use std::sync::atomic::Ordering;
    let stop = AtomicBool::new(false);
    let mut attempts = [Err(Error::Busy), Ok(7)].into_iter();
    assert_eq!(
        artifact_lock(&stop, || attempts.next().unwrap()).unwrap(),
        7
    );

    let mut busy = [Err::<(), _>(Error::Busy), Err(Error::Busy)].into_iter();
    assert!(matches!(
        artifact_lock(&stop, || busy.next().unwrap()),
        Err(Error::Busy)
    ));
    assert_eq!(busy.len(), 0);

    let mut invalid = Some(Err::<(), _>(Error::Authority));
    assert!(matches!(
        artifact_lock(&stop, || invalid.take().unwrap()),
        Err(Error::Authority)
    ));

    for outcome in [Err(Error::Busy), Ok(())] {
        stop.store(false, Ordering::Relaxed);
        let mut once = Some(outcome);
        assert!(matches!(
            artifact_lock(&stop, || {
                stop.store(true, Ordering::Relaxed);
                once.take().unwrap()
            }),
            Err(Error::Busy)
        ));
    }
}

fn artifact_reply(
    outcome: crate::backends::slurm::CallOutcome,
    command: Option<&Command>,
) -> Result<helper::Reply> {
    use crate::backends::slurm::{CallOutcome, Uncertainty};
    // Preserve the transport's diagnostic log and the original ACK error contract.
    let failure = match (&outcome, command) {
        (CallOutcome::Uncertain { reason, .. }, Some(Command::Collect)) => match reason {
            Uncertainty::DeadlineExceeded => Error::CollectionTimeout,
            Uncertainty::SshExit { .. } => Error::CollectionSsh,
            Uncertainty::IncompleteInput | Uncertainty::IncompleteOutput => {
                Error::CollectionIncomplete
            }
            Uncertainty::Remote {
                reason: helper::UnknownReason::StorageUnavailable,
            } => Error::CollectionUnavailable,
            _ => Error::ArtifactsUnavailable,
        },
        _ => Error::ArtifactsUnavailable,
    };
    outcome.reply().ok_or(failure)
}

#[test]
fn collection_reports_helper_failures_without_claiming_publication() {
    use crate::backends::slurm::{CallOutcome, SshDiagnostic, Uncertainty};
    for (reason, code) in [
        (Uncertainty::DeadlineExceeded, "ARTIFACT_COLLECTION_TIMEOUT"),
        (
            Uncertainty::SshExit {
                diagnostic: SshDiagnostic::ConnectionFailed,
            },
            "ARTIFACT_COLLECTION_SSH_FAILED",
        ),
        (
            Uncertainty::IncompleteInput,
            "ARTIFACT_COLLECTION_INCOMPLETE",
        ),
        (
            Uncertainty::IncompleteOutput,
            "ARTIFACT_COLLECTION_INCOMPLETE",
        ),
        (
            Uncertainty::Remote {
                reason: helper::UnknownReason::StorageUnavailable,
            },
            "ARTIFACT_COLLECTION_UNAVAILABLE",
        ),
        (Uncertainty::ForeignReply, "ARTIFACTS_UNAVAILABLE"),
    ] {
        let outcome = CallOutcome::Uncertain {
            reason,
            local: Default::default(),
        };
        let failure = artifact_reply(outcome.clone(), Some(&Command::Collect)).unwrap_err();
        let response = crate::error::Error::from(failure);
        assert_eq!(response.status, 503);
        assert_eq!(response.code, code);
        assert!(matches!(
            artifact_reply(outcome, None),
            Err(Error::ArtifactsUnavailable)
        ));
    }
}

impl Service {
    fn artifact_name(prepared: &Prepared) -> Result<String> {
        Ok(format!(
            "{}.artifacts.json",
            native::attempt_slot(
                &prepared.binding.project,
                &prepared.binding.run_id,
                &prepared.binding.attempt_id
            )?
        ))
    }
    pub(super) fn artifact_saved(&self, prepared: &Prepared) -> Result<Option<State>> {
        let name = Self::artifact_name(prepared)?;
        if !self
            .slots
            .entry_exists(OsStr::new(&name))
            .map_err(why!(Error::Authority))?
        {
            return Ok(None);
        }
        let bytes = self
            .slots
            .read_whole(OsStr::new(&name))
            .map_err(why!(Error::Authority))?;
        let saved: Saved = serde_json::from_value(Value::Object(
            ml_exp_core::json::own_mapping(&bytes).map_err(why!(Error::Authority))?,
        ))
        .map_err(why!(Error::Authority))?;
        if saved.request_sha256
            != prepared
                .request
                .identity()
                .map_err(why!(Error::Authority))?
                .request_sha256
        {
            return Err(Error::Authority);
        }
        saved.state.validate().map_err(why!(Error::Authority))?;
        saved
            .state
            .bundle
            .bind(prepared.request.intent(), None)
            .map_err(why!(Error::Authority))?;
        Ok(Some(saved.state))
    }
    fn artifact_save(&self, prepared: &Prepared, state: &State) -> Result<()> {
        state.validate().map_err(why!(Error::Authority))?;
        state
            .bundle
            .bind(prepared.request.intent(), None)
            .map_err(why!(Error::Authority))?;
        if let Some(old) = self.artifact_saved(prepared)? {
            old.validate_successor(state)
                .map_err(why!(Error::Conflict))?;
        }
        let saved = Saved {
            request_sha256: prepared
                .request
                .identity()
                .map_err(why!(Error::Authority))?
                .request_sha256,
            state: state.clone(),
        };
        let bytes = serde_json::to_vec(&saved).map_err(why!(Error::Authority))?;
        self.slots
            .replace_regular(OsStr::new(&Self::artifact_name(prepared)?), &bytes)
            .map_err(why!(Error::Uncertain))?;
        Ok(())
    }
    fn artifact_request(
        &self,
        prepared: &Prepared,
        command: Command,
    ) -> Result<(helper::Request, SshConfig)> {
        let action = prepared.plan["action_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        let snapshot = self.actions.observe(action)?;
        if snapshot["execution"]["status"] != "VERIFIED" {
            return Err(Error::Conflict);
        }
        let job = snapshot["execution"]["result"]["submission"]["backend_job_id"]
            .as_str()
            .ok_or(Error::Authority)?;
        let request =
            helper::Request::artifacts(prepared.request.intent().clone(), job.into(), command)
                .map_err(why!(Error::Authority))?;
        let backend = self
            .backends
            .values()
            .find(|b| b.profile.target == request.intent().target)
            .ok_or(Error::Authority)?;
        Ok((request, backend.ssh.clone()))
    }
    pub fn artifacts(&self, action: &str) -> Result<Value> {
        let prepared = self.load(action)?;
        let Some(state) = self.artifact_saved(&prepared)? else {
            if self.actions.observe(action)?["execution"]["status"] == "RECONCILE_REQUIRED" {
                return Err(Error::ArtifactNeedsReconciliation);
            }
            return Err(Error::ArtifactsPending);
        };
        Ok(
            json!({"submission_id":action,"state":state,"download_available":state.available().map_err(why!(Error::Authority))?,"scheduler_mutation_performed":false}),
        )
    }
    pub fn collect_artifacts(&self, action: &str, cancelled: &AtomicBool) -> Result<Value> {
        self.artifact_change(action, Command::Collect, cancelled)
    }
    pub fn acknowledge_artifacts(
        &self,
        action: &str,
        proof: artifacts::DownloadProof,
        release: bool,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        // Freeze the local acknowledgement intent before a possibly lost
        // remote release reply. Repeated ACK never regenerates an archive.
        self.artifact_change(
            action,
            Command::Acknowledge {
                proof,
                verified_at: now.into(),
                release,
            },
            cancelled,
        )
    }
    fn artifact_change(
        &self,
        action: &str,
        command: Command,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        let _lock = artifact_lock(cancelled, || self.lock_cancellable(Some(cancelled)))?;
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        if let Command::Acknowledge {
            proof,
            verified_at,
            release,
        } = &command
        {
            let state = self
                .artifact_saved(&prepared)?
                .ok_or(Error::ArtifactsPending)?;
            let state = state
                .acknowledge(proof.clone(), verified_at, *release)
                .map_err(why!(Error::Conflict))?;
            self.artifact_save(&prepared, &state)?;
        }
        let (request, ssh) = self.artifact_request(&prepared, command)?;
        let outcome = call(&ssh, &request, cancelled).map_err(why!(Error::ArtifactsUnavailable))?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let reply = artifact_reply(outcome, request.artifact_command())?;
        let helper::ReplyOutcome::Artifacts { publication: state } = reply.outcome else {
            return Err(Error::ArtifactsUnavailable);
        };
        self.artifact_save(&prepared, &state)?;
        self.artifacts(action)
    }
    pub(crate) fn artifact_download(
        &self,
        action: &str,
        sha256: &str,
    ) -> Result<crate::backends::slurm::artifact_stream::Download> {
        let prepared = self.load(action)?;
        let guard = self
            .fence
            .existing_observation_guard(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        let state = self
            .artifact_saved(&prepared)?
            .ok_or(Error::ArtifactsPending)?;
        if !state.available().map_err(why!(Error::Authority))? {
            return Err(
                if state.retention.status == artifacts::RetentionStatus::Released {
                    Error::ArtifactsReleased
                } else {
                    Error::ArtifactsUnavailable
                },
            );
        }
        if state.bundle.archive.sha256 != sha256 {
            return Err(Error::Conflict);
        }
        let (request, ssh) = self.artifact_request(
            &prepared,
            Command::Download {
                sha256: sha256.into(),
            },
        )?;
        let stream =
            crate::backends::slurm::artifact_stream::Download::open(&ssh, &request, &state)
                .map_err(|err| match err.kind() {
                    std::io::ErrorKind::TimedOut => Error::ArtifactTimeout,
                    std::io::ErrorKind::UnexpectedEof => Error::ArtifactIncomplete,
                    std::io::ErrorKind::Other | std::io::ErrorKind::InvalidData => {
                        Error::ArtifactsUnavailable
                    }
                    _ => Error::ArtifactTransport,
                })?;
        guard
            .require_observed_live(&prepared.binding.project, &prepared.binding.run_id)
            .map_err(why!(Error::Authority))?;
        Ok(stream)
    }
    pub(crate) fn apply_artifacts(
        &self,
        snapshot: &mut crate::experiments::Snapshot,
    ) -> Result<()> {
        let ids: Vec<_> = snapshot
            .attempts
            .iter()
            .map(|v| v.attempt_id.clone())
            .collect();
        for id in ids {
            let Some(prepared) = self.saved_attempt(&snapshot.project, &snapshot.run_id, &id)?
            else {
                continue;
            };
            let Some(state) = self.artifact_saved(&prepared)? else {
                continue;
            };
            crate::read_model::project_artifacts(snapshot, &prepared.binding, &state)
                .map_err(why!(Error::Authority))?;
        }
        Ok(())
    }
}

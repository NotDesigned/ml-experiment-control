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
// Collect and ACK write the same Attempt record, even across action renewal.
// Keep the lock separate from both the replaceable JSON and the submission lock.
fn lock_artifact_slot<T>(
    project: &str,
    run: &str,
    attempt: &str,
    cancelled: &AtomicBool,
    mut acquire: impl FnMut(&str) -> Result<T>,
) -> Result<T> {
    let slot = native::attempt_slot(project, run, attempt)?;
    let name = format!(".{slot}.artifacts.lock");
    artifact_lock(cancelled, || acquire(&name))
}

// Allow one more 25s lock window within the 120s HTTP budget. Never repeat
// an ACK intent, helper call or publication after acquiring the lock.
fn artifact_lock<T>(cancelled: &AtomicBool, mut acquire: impl FnMut() -> Result<T>) -> Result<T> {
    use std::sync::atomic::Ordering;
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Busy);
    }
    let lock = match acquire() {
        Err(Error::Busy) if !cancelled.load(Ordering::Relaxed) => {
            #[cfg(test)]
            if let Some(after_wait) = AFTER_ARTIFACT_WAIT.take() {
                after_wait();
            }
            acquire()
        }
        outcome => outcome,
    }?;
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Busy);
    }
    Ok(lock)
}

#[test]
fn background_collection_blocks_only_writers_of_the_same_attempt() {
    let stop = AtomicBool::new(false);
    let held = lock_artifact_slot("alpha", "train", "attempt-001", &stop, |name| {
        Ok(name.to_owned())
    })
    .unwrap();
    assert_ne!(held, LOCK);
    let acquire = |name: &str| {
        if name == held || name == LOCK {
            Err(Error::Busy)
        } else {
            Ok(())
        }
    };
    for (project, run, attempt) in [
        ("alpha", "train", "attempt-002"),
        ("alpha", "eval", "attempt-001"),
        ("beta", "train", "attempt-001"),
    ] {
        lock_artifact_slot(project, run, attempt, &stop, acquire).unwrap();
    }
    assert!(matches!(
        lock_artifact_slot("alpha", "train", "attempt-001", &stop, acquire),
        Err(Error::Busy)
    ));
    assert!(
        lock_artifact_slot::<()>("alpha", "train", "invalid", &stop, |_| {
            panic!("invalid Attempt reached lock acquisition")
        })
        .is_err()
    );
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

// Interleave a fixture change between two real lock attempts without sleeps.
#[cfg(test)]
type WaitCallback = Box<dyn FnOnce()>;
#[cfg(test)]
thread_local! {
    static AFTER_ARTIFACT_WAIT: std::cell::Cell<Option<WaitCallback>> =
        const { std::cell::Cell::new(None) };
}

impl Service {
    #[cfg(test)]
    pub(crate) fn after_artifact_wait(callback: impl FnOnce() + 'static) {
        AFTER_ARTIFACT_WAIT.set(Some(Box::new(callback)));
    }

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
        let original = self.load(action)?;
        let binding = &original.binding;
        let _lock = lock_artifact_slot(
            &binding.project,
            &binding.run_id,
            &binding.attempt_id,
            cancelled,
            |name| self.lock_cancellable(name, true, Some(cancelled)),
        )?;
        let prepared = self.load(action)?;
        if prepared.binding != original.binding || prepared.request != original.request {
            return Err(Error::Authority);
        }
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
        let reply = outcome.reply().ok_or(Error::ArtifactsUnavailable)?;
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

//! What a continuation starts from.
use super::*;
use ml_exp_core::{
    checkpoints::{self, Reference},
    first_submission::native::{creation::StateSource, retry},
    managed::evidence::Phase,
};

impl Service {
    /// The checkpoint and the `state/` that a continuation of a Run starts from.
    ///
    /// Its newest Attempt may have ended before its first checkpoint, so the Attempts before
    /// it count too, and after them the checkpoint that the Run itself started from.
    pub(super) fn continuation_start(
        &self,
        (project, run, attempt): (&str, &str, &str),
        named: Option<String>,
        own: Option<Reference>,
        same_storage: bool,
    ) -> cloud::Result<(Option<Reference>, Option<StateSource>)> {
        let newest = retry::number(attempt).map_err(why!(cloud::Error::evidence()))?;
        let (mut found, mut copied, mut left_state) = (None, false, false);
        for number in (1..=newest).rev() {
            let attempt_id = format!("attempt-{number:03}");
            let Some(prepared) = self.saved_attempt(project, run, &attempt_id)? else {
                continue;
            };
            left_state |= !same_storage
                && self.exchange_saved(&prepared)?.is_some_and(|saved| {
                    let worker = &saved.evidence.worker;
                    worker.phase != Phase::Prepared && worker.state_bytes.unwrap_or(1) > 0
                });
            let listing = self.checkpoints(project, run, &attempt_id, None)?;
            let row = match named.as_deref() {
                Some(id) => listing["checkpoints"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|row| row["checkpoint_id"] == id),
                None => checkpoints::latest(&listing, same_storage),
            };
            if let Some(id) = row.and_then(|row| row["checkpoint_id"].as_str()) {
                copied = listing["archives"].get(id).is_some();
                found = Some(Reference {
                    run_id: run.into(),
                    attempt_id,
                    checkpoint_id: id.into(),
                });
                break;
            }
        }
        if same_storage && named.is_none() && found.is_none() {
            // Every other executor needs a verified copy, so naming none asks for just that.
            copied = own
                .as_ref()
                .is_some_and(|own| self.restore_reference_with_scope(project, "", own).is_ok());
        }
        let checkpoint = match named {
            // Authorship finds its Attempt, or answers that no such checkpoint exists.
            Some(checkpoint_id) => Some(Reference {
                run_id: run.into(),
                attempt_id: String::new(),
                checkpoint_id,
            }),
            None => found.or(own),
        };
        if !same_storage {
            // Another executor cannot read `state/`. Without a checkpoint the job would
            // train from step 0, and nothing would say so.
            if checkpoint.is_none() && left_state {
                return Err(cloud::Error {
                    code: "NO_CHECKPOINT_TO_CONTINUE".into(),
                    http_status: Some(422),
                    uncertain: false,
                });
            }
            return Ok((checkpoint, None));
        }
        let source = self
            .resolve_provenance_state_source(project, run, attempt)
            .unwrap_or_else(|| StateSource {
                project: None,
                run_id: run.into(),
                attempt_id: attempt.into(),
            });
        let owner = source.project.as_deref().unwrap_or(project);
        let purge = match self.saved_attempt(owner, &source.run_id, &source.attempt_id)? {
            Some(prepared) => self.purge_summary(&prepared)?,
            None => Value::Null,
        };
        // Naming a purged `state/` is refused, and the copy of the checkpoint does without it.
        let needless = copied && checkpoints::purged(&json!({"state_purge":purge}));
        Ok((checkpoint, (!needless).then_some(source)))
    }

    /// CPUs or memory for another number of GPUs, in the proportion the Run asked for. A Run
    /// without GPUs has no proportion, so it gets `each` for every GPU.
    pub(super) fn scaled(own: u32, (old, new): (u32, u32), each: u32, most: u32) -> u32 {
        let wanted = if old == 0 || new == 0 {
            u64::from(new.max(1)) * u64::from(each)
        } else {
            u64::from(own) * u64::from(new) / u64::from(old)
        };
        u32::try_from(wanted).unwrap_or(u32::MAX).min(most).max(1)
    }
}

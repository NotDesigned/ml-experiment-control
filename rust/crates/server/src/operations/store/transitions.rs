//! Claim, commit and recover Actions.
use super::*;

impl Store {
    pub(super) fn apply(
        &self,
        action_id: &str,
        transition: &Transition,
        transition_id: &str,
        _lock: &Lock,
    ) -> Result<()> {
        self.database.commit(
            action_id,
            &transition.execution,
            &transition.event,
            transition.expected_status.as_deref(),
            transition_id,
        )?;
        Ok(())
    }

    /// Persist intent before returning dispatch information. The caller must
    /// enqueue at most once; existing EXECUTING/unknown effects never replay.
    pub fn claim(
        &self,
        action_id: &str,
        confirmation: &str,
        files: &FrozenFiles,
        context: ClaimContext<'_>,
    ) -> Result<Claimed> {
        let ClaimContext {
            now,
            transition_id,
            pid,
            reason,
        } = context;
        self.locked(|lock| {
        // A crash may have published plan.json before its initial database row.
        // Bootstrap and claim are distinct audit transitions, and event keys are unique.
        let bootstrap = format!(
            "{:x}",
            Sha256::digest(format!("bootstrap:{action_id}:{transition_id}"))
        );
        let snapshot = self.snapshot_unlocked(action_id, now, &bootstrap[..32], lock)?;
        match operations::claim(
            &snapshot,
            &snapshot["execution"],
            confirmation,
            files,
            reason,
            now,
        )? {
            Claim::AlreadyVerified => Ok(Claimed {
                snapshot,
                execute: false,
            }),
            Claim::Execute { transition } => {
                self.apply(action_id, &transition, transition_id,lock)?;
                // Auxiliary evidence only: failure here cannot undo or replay
                // the authoritative SQLite execution claim and audit event.
                let claim =
                    json!({"claimed_at":now,"pid":pid,"intent_digest":snapshot["intent_digest"]});
                let _ = self.action_directory(action_id,false,lock)?.replace_regular(OsStr::new("execution.claim"), &serde_json::to_vec_pretty(&claim)?);
                Ok(Claimed {
                    snapshot: self.snapshot_unlocked(action_id, now, transition_id,lock)?,
                    execute: true,
                })
            }
        }
        })
    }

    /// Commit an executor's already planned result with revision CAS. This does
    /// not dispatch or make an uncertain submission safe for automatic retry.
    pub fn commit(
        &self,
        action_id: &str,
        transition: &Transition,
        transition_id: &str,
        now: &str,
    ) -> Result<Value> {
        self.locked(|lock| {
            self.apply(action_id, transition, transition_id, lock)?;
            self.snapshot_unlocked(action_id, now, transition_id, lock)
        })
    }

    pub(super) fn list_unlocked(
        &self,
        scope: Option<&Scope>,
        now: &str,
        transition_id: &str,
        lock: &Lock,
    ) -> Result<Vec<Value>> {
        let mut ids = Vec::new();
        for name in self.directory.entry_names()? {
            let Some(id) = name.to_str() else {
                continue;
            };
            if operations::validate_action_id(id).is_err() {
                continue;
            }
            match self.action_directory(id, false, lock) {
                Ok(_) => ids.push(id.to_owned()),
                Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotADirectory => {
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        ids.sort();
        let expected = scope.map(serde_json::to_value).transpose()?;
        let mut items = Vec::new();
        for id in ids {
            let plan = match self.plan(&id, lock) {
                Ok(plan) => plan,
                Err(Error::NotFound) => continue,
                Err(error) => return Err(error),
            };
            if expected
                .as_ref()
                .is_some_and(|expected| plan.get("scope") != Some(expected))
            {
                continue;
            }
            items.push(self.snapshot_unlocked(&id, now, transition_id, lock)?);
        }
        Ok(items)
    }

    pub fn list(
        &self,
        scope: Option<&Scope>,
        now: &str,
        transition_id: &str,
    ) -> Result<Vec<Value>> {
        self.locked(|lock| self.list_unlocked(scope, now, transition_id, lock))
    }

    /// Prove no prior plan/committed execution belongs to this Run. An orphaned
    /// committed row cannot be interpreted as absence merely because cleanup
    /// removed its plan directory. Called only by explicit native admission.
    pub fn has_scope_history(&self, scope: &Scope) -> Result<bool> {
        self.locked(|lock| {
            let committed = self.database.admission_action_ids()?;
            let mut ids = std::collections::BTreeSet::from_iter(committed.iter().cloned());
            for name in self.directory.entry_names()? {
                if let Some(id) = name
                    .to_str()
                    .filter(|id| operations::validate_action_id(id).is_ok())
                {
                    ids.insert(id.to_owned());
                }
            }
            let expected = serde_json::to_value(scope)?;
            let mut found = false;
            for id in ids {
                let plan = self.plan(&id, lock)?;
                if plan.get("scope") == Some(&expected) {
                    found = true;
                }
            }
            Ok(found)
        })
    }

    /// Startup must run before the daemon serves or resumes any queue worker.
    /// Merely records abandoned claims; it never issues provider submit calls.
    pub fn recover_interrupted(&self, now: &str, transition_id: &str) -> Result<Vec<Value>> {
        self.locked(|lock| {
            let mut recovered = Vec::new();
            for snapshot in self.list_unlocked(None, now, transition_id, lock)? {
                if let Some(transition) = operations::interrupted(&snapshot["execution"], now)? {
                    let id = snapshot["action_id"]
                        .as_str()
                        .ok_or(Error::Invalid("action_id"))?;
                    self.apply(id, &transition, transition_id, lock)?;
                    recovered.push(self.snapshot_unlocked(id, now, transition_id, lock)?);
                }
            }
            Ok(recovered)
        })
    }
}

//! Continue, finish, submit or cancel a preparation.
use super::*;

/// A preparation that the server submits by itself and has not settled yet.
pub struct Armed {
    pub project: String,
    pub id: String,
    pub run_id: String,
    pub submission: Option<String>,
    /// Since a client last armed it, or since it started if that was later.
    pub waited: std::time::Duration,
}

impl Service {
    /// When this record last changed.
    fn changed_at(&self, slot: &OsStr) -> Option<std::time::SystemTime> {
        std::fs::metadata(self.slots.path().join(slot))
            .ok()?
            .modified()
            .ok()
    }

    /// Discover retained preparation slots before a Run or Action exists. One that was
    /// given up or cancelled does not hide a later one of the same Run, and is shown only
    /// when there is no other.
    pub fn experiment_for_run(&self, project: &str, run: &str) -> cloud::Result<Option<Value>> {
        ml_exp_core::identity::validate_id(project)
            .and_then(|_| ml_exp_core::identity::validate_id(run))
            .map_err(why!(cloud::Error::configuration()))?;
        self.project_hash(project)?;
        let mut live: Option<Saved> = None;
        let mut ended: Option<(Option<std::time::SystemTime>, Saved)> = None;
        for slot in self.slots.entry_names().map_err(io)? {
            let Some(id) = slot.to_str().and_then(|s| s.strip_suffix(".setup.json")) else {
                continue;
            };
            let value = read(&self.slots, &name(id)?)?;
            if value["project"] != project || value["request"]["run"]["run_id"] != run {
                continue;
            }
            let saved = self.setup_load(project, id)?;
            if saved.is_abandoned() {
                let at = self.changed_at(&slot);
                if ended.as_ref().is_none_or(|(newest, _)| at > *newest) {
                    ended = Some((at, saved));
                }
            } else if live.replace(saved).is_some() {
                return Err(cloud::Error {
                    code: "PREPARATION_ID_REQUIRED".into(),
                    http_status: Some(409),
                    uncertain: false,
                });
            }
        }
        live.or(ended.map(|(_, saved)| saved))
            .map(|saved| self.setup_view(&saved))
            .transpose()
    }

    /// Read all `.setup.json` slots that have not yet settled (submitted + auto-submit
    /// finished), caching settled IDs in memory so repeated scans skip disk I/O.
    pub(super) fn unsettled_setups(
        &self,
    ) -> cloud::Result<Vec<(String, std::ffi::OsString, Saved)>> {
        let mut out = Vec::new();
        for slot in self.slots.entry_names().map_err(io)? {
            let Some(id) = slot.to_str().and_then(|s| s.strip_suffix(".setup.json")) else {
                continue;
            };
            if self
                .settled_setups
                .lock()
                .is_ok_and(|guard| guard.contains(id))
            {
                continue;
            }
            let Ok(slot_name) = name(id) else {
                continue;
            };
            let Ok(raw) = read(&self.slots, &slot_name) else {
                continue;
            };
            let Ok(saved) = serde_json::from_value::<Saved>(raw) else {
                continue;
            };
            if saved.is_settled() {
                if let Ok(mut guard) = self.settled_setups.lock() {
                    guard.insert(id.to_owned());
                }
                continue;
            }
            out.push((id.to_owned(), slot, saved));
        }
        Ok(out)
    }

    /// List in-flight or unsubmitted `.setup.json` preparations for `project` so
    /// `ml-exp list` and `ml-exp list --active` can surface `PREPARING_IMAGE` Runs
    /// before scheduler submission.
    pub fn pending_preparations(&self, project: &str) -> cloud::Result<Vec<(i64, Value)>> {
        ml_exp_core::identity::validate_id(project).map_err(why!(cloud::Error::configuration()))?;
        self.project_hash(project)?;
        let mut results = Vec::new();
        for (_, slot, saved) in self.unsettled_setups()? {
            if saved.submission.is_some() || saved.is_abandoned() || saved.project != project {
                continue;
            }
            let mtime = self
                .changed_at(&slot)
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            if let Ok(view) = self.setup_view(&saved) {
                results.push((mtime, view));
            }
        }
        Ok(results)
    }

    pub fn experiment_continue(
        self: &Arc<Self>,
        project: &str,
        id: &str,
        confirmation: &str,
        external: Option<&ExternalExecutors>,
        context: crate::runs::Context<'_>,
    ) -> cloud::Result<Continue> {
        let crate::runs::Context {
            now,
            expires,
            transition_id: transition,
        } = context;
        if !self.enabled || confirmation != format!("PREPARE {id}") {
            return Err(cloud::Error::configuration());
        }
        // The record comes before anything that points at it, and creating it twice is
        // harmless, so a busy lock or a stop at any point here recovers on the next continue.
        let needed = {
            let _lock = self.lock("preparations.experiment_continue#1")?;
            let mut saved = self.setup_load(project, id)?;
            if saved.submission.is_some() || saved.is_abandoned() {
                return self.setup_view(&saved).map(Continue::View);
            }
            self.check_pai_run_name(project, &saved.request)?;
            if self.follow_current_worker(&mut saved)? {
                saved.request.runtime.clone()
            } else {
                None
            }
        };
        if let Some(definition) = needed {
            self.prepare_runtime(project, definition)?;
        }
        let (saved, still_needed) = {
            let _lock = self.lock("preparations.experiment_continue#2")?;
            let mut saved = self.setup_load(project, id)?;
            if saved.submission.is_some() || saved.is_abandoned() {
                return self.setup_view(&saved).map(Continue::View);
            }
            let before = encode(&saved)?;
            saved.started = true;
            let still_needed = self.follow_current_worker(&mut saved)?;
            let bytes = encode(&saved)?;
            // The age of an armed preparation is the time of its file, so a step that
            // changes nothing must not renew it.
            if !saved.auto_submit || bytes != before {
                self.slots
                    .replace_regular(OsStr::new(&name(id)?), &bytes)
                    .map_err(io)?;
            }
            (saved, still_needed)
        };
        // Only if the old build became retryable between the two looks.
        if still_needed {
            if let Some(definition) = &saved.request.runtime {
                self.prepare_runtime(project, definition.clone())?;
            }
        }
        let run = saved
            .request
            .resolve(project, saved.frozen())
            .map_err(why!(cloud::Error::evidence()))?;
        self.setup_preflight(project, &saved.request, saved.frozen(), external)?;
        if saved.request.runtime.is_some() {
            let runtime = self.runtime_status(project, &run.runtime_id)?;
            if runtime["status"] != "READY" {
                let needs_slurm_sif = !runtime["runtime"].is_null()
                    && runtime["slurm_runtime"].is_null()
                    && self
                        .builds
                        .as_ref()
                        .is_some_and(|s| s.slurm.contains_key(&run.executor));
                if runtime["retry_safe"] == true {
                    self.execute_runtime(
                        project,
                        &run.runtime_id,
                        &format!("BUILD {}", run.runtime_id),
                    )?;
                } else if needs_slurm_sif && runtime["status"] != "EXECUTING" {
                    // DSW image is already built; check fast `get` first, and if SIF is not
                    // ready yet, launch async OCI -> SIF conversion instead of blocking/503.
                    if self
                        .materialize_runtime(project, &run.runtime_id, false)
                        .is_err()
                    {
                        self.start_materialize_runtime(project, &run.runtime_id)?;
                    }
                } else {
                    self.reconcile_runtime(project, &run.runtime_id)?;
                }
                return self.setup_view(&saved).map(Continue::View);
            }
        }
        if !self.accepts(&run.executor) {
            return Ok(Continue::SubmitElsewhere {
                run: Box::new(run),
                approval: saved.request.approval,
            });
        }
        let backend = self.backend(&run.executor)?;
        if backend.collector.is_some() {
            for input in &run.data {
                if self
                    .data_saved(project, &run.executor, &input.asset_id)?
                    .is_some_and(|s| s.state.ready.is_none())
                {
                    let data = self.ensure_dataset_materialized(
                        project,
                        &run.executor,
                        &input.asset_id,
                        id,
                        Some(run.runtime_id.as_str()),
                    )?;
                    if data["ready"].is_null() {
                        let mut view = self.setup_view(&saved)?;
                        view["phase"] = json!("DATA_PREPARATION");
                        view["data"] = data;
                        return Ok(Continue::View(view));
                    }
                }
            }
        }
        // An old preparation may name a directory that has gone since it was checked.
        self.confirm_new_inputs(project, &run)?;
        // The preflight above has checked this, and a build frozen here keeps its worker.
        self.author_run(project, run.clone(), now)?;
        let submission = self.prepare(
            project,
            &run.run_id,
            saved.request.approval.clone(),
            now,
            expires,
            transition,
        )?;
        self.experiment_finish(project, id, submission)
            .map(Continue::View)
    }

    /// Record the prepared submission. A repeat must name the same one, because its
    /// Action already exists and nothing may point this preparation at another.
    pub fn experiment_finish(
        &self,
        project: &str,
        id: &str,
        submission: Value,
    ) -> cloud::Result<Value> {
        let _lock = self.lock("preparations.experiment_finish")?;
        let mut saved = self.setup_load(project, id)?;
        if saved.is_abandoned()
            || saved
                .submission
                .as_ref()
                .is_some_and(|old| old["submission_id"] != submission["submission_id"])
        {
            return Err(cloud::Error::evidence());
        }
        saved.submission = Some(submission);
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&saved)?)
            .map_err(io)?;
        self.setup_view(&saved)
    }

    /// Record explicit client authorization to automatically advance and execute
    /// this preparation once its runtime environment and datasets become READY.
    pub fn arm_auto_submit(
        &self,
        project: &str,
        id: &str,
        confirmation: &str,
    ) -> cloud::Result<Value> {
        if !self.enabled || confirmation != format!("AUTO_SUBMIT {id}") {
            return Err(cloud::Error::configuration());
        }
        let _lock = self.lock("preparations.arm_auto_submit")?;
        let mut saved = self.setup_load(project, id)?;
        if saved.is_abandoned() || saved.auto_submitted {
            return self.setup_view(&saved);
        }
        saved.auto_submit = true;
        saved.auto_submitted = false;
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&saved)?)
            .map_err(io)?;
        self.setup_view(&saved)
    }

    /// All preparations armed for server-side auto-submit that have not yet settled.
    pub fn pending_auto_submit_preparations(&self) -> Vec<Armed> {
        let Ok(setups) = self.unsettled_setups() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (id, slot, saved) in setups {
            if saved.auto_submit && !saved.auto_submitted && !saved.is_abandoned() {
                // Without an age nothing bounds it, so it waits for a pass that can read it.
                let Some(changed) = self.changed_at(&slot) else {
                    continue;
                };
                out.push(Armed {
                    run_id: saved
                        .request
                        .run
                        .get("run_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    submission: saved
                        .submission
                        .as_ref()
                        .and_then(|s| s["submission_id"].as_str())
                        .map(str::to_owned),
                    waited: changed.elapsed().unwrap_or_default(),
                    project: saved.project,
                    id,
                });
            }
        }
        out
    }

    /// A person cancelled the Run of this preparation, so the server must not submit it
    /// by itself any more.
    pub(crate) fn disarm(&self, project: &str, id: &str) -> cloud::Result<()> {
        let saved = self.setup_load(project, id)?;
        if saved.is_settled() {
            Ok(())
        } else if saved.submission.is_some() {
            self.mark_auto_submitted(project, id)
        } else {
            self.cancel_preparation(project, id)
        }
    }

    pub fn mark_auto_submitted(&self, project: &str, id: &str) -> cloud::Result<()> {
        let _lock = self.lock("preparations.mark_auto_submitted")?;
        let mut saved = self.setup_load(project, id)?;
        saved.auto_submitted = true;
        if saved.submission.is_none() {
            saved.abandoned = true;
        }
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&saved)?)
            .map_err(io)?;
        if saved.is_settled() {
            let _ = self
                .settled_setups
                .lock()
                .map(|mut guard| guard.insert(id.to_owned()));
        }
        Ok(())
    }

    /// Permanently mark a preparation as abandoned so a subsequent rebuild of its shared
    /// `runtime_id` can never resurrect it back into `PREPARING_IMAGE` or auto-submit.
    pub fn abandon_preparation(&self, project: &str, id: &str, reason: &str) -> cloud::Result<()> {
        self.settle_unsubmitted(project, id, reason, false)
    }

    pub(crate) fn cancel_preparation(&self, project: &str, id: &str) -> cloud::Result<()> {
        self.settle_unsubmitted(project, id, "cancelled before submission", true)
    }

    pub(super) fn settle_unsubmitted(
        &self,
        project: &str,
        id: &str,
        reason: &str,
        cancelled: bool,
    ) -> cloud::Result<()> {
        let _lock = self.lock("preparations.abandon")?;
        let mut saved = self.setup_load(project, id)?;
        if saved.submission.is_some() || saved.is_abandoned() {
            return if cancelled && !saved.cancelled {
                Err(cloud::Error::evidence())
            } else {
                Ok(())
            };
        }
        saved.cancelled = cancelled;
        saved.abandoned = true;
        if !reason.is_empty() {
            saved.abandoned_reason = Some(reason.chars().take(240).collect());
        }
        self.slots
            .replace_regular(OsStr::new(&name(id)?), &encode(&saved)?)
            .map_err(io)?;
        let _ = self
            .settled_setups
            .lock()
            .map(|mut guard| guard.insert(id.to_owned()));
        Ok(())
    }
}

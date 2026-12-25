//! The steps that every automatic change of a job shares.
use super::*;

/// Marker suffixes, one for each change that cancels a job before it sends the next.
pub(super) const GPU_FALLBACK: &str = ".gpu-fallback.json";
pub(super) const ALLOCATION_FALLBACK: &str = ".alloc-fallback.json";
pub(super) const GPU_UPSCALE: &str = ".gpu-upscale.json";
const STEPS: [&str; 3] = [GPU_FALLBACK, ALLOCATION_FALLBACK, GPU_UPSCALE];

/// How long after its end a job may still be continued without being asked for.
const CONTINUE_WITHIN: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

/// Whether at most `CONTINUE_WITHIN` has passed since this many seconds after that time.
fn recent(at: &Value, seconds: u64) -> bool {
    let after = std::time::Duration::from_secs(seconds);
    at.as_str()
        .and_then(|at| {
            time::OffsetDateTime::parse(at, &time::format_description::well_known::Rfc3339).ok()
        })
        .is_some_and(|at| time::OffsetDateTime::now_utc() - (at + after) <= CONTINUE_WITHIN)
}

impl Service {
    /// The saved Attempt, when this service may change its job by itself.
    pub(super) fn automatic(&self, action: &str) -> cloud::Result<Option<Prepared>> {
        if !self.enabled || !self.creation {
            return Ok(None);
        }
        let prepared = self.load(action)?;
        let agent = self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| bk.adapter.profile.is_agent());
        Ok((!agent).then_some(prepared))
    }

    /// The manifest of a Run whose directory still exists.
    pub(super) fn run_manifest(&self, b: &Binding) -> cloud::Result<Option<Value>> {
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(None);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        read(&run_dir, "manifest.json").map(Some)
    }

    /// The frozen document of an Attempt.
    pub(super) fn attempt_document(&self, b: &Binding) -> cloud::Result<Value> {
        let root = self.authority(&b.project, &b.run_id)?;
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let attempts = run_dir.child(OsStr::new("attempts"), false).map_err(io)?;
        let attempt = attempts
            .child(OsStr::new(&b.attempt_id), false)
            .map_err(io)?;
        read(&attempt, "attempt.json")
    }

    /// Whether the job of an ended Attempt certainly ended within `CONTINUE_WITHIN`. No
    /// record holds its end, but it is not before any of these: a read by this process that
    /// found the job alive, the last packet of its worker, the creation of the Attempt, and
    /// for a job that ran to its limit that much later. A sync job sends packets for a job
    /// that may have ended weeks ago, so with one the packets prove nothing.
    pub(super) fn ended_recently(&self, prepared: &Prepared, trigger: &str) -> cloud::Result<bool> {
        let action = prepared.plan["action_id"].as_str().unwrap_or_default();
        if self.seen_alive.lock().is_ok_and(|seen| {
            seen.get(action)
                .is_some_and(|at| at.elapsed() <= CONTINUE_WITHIN)
        }) {
            return Ok(true);
        }
        let b = &prepared.execution.binding;
        let slot = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let syncs = format!("{slot}.syncs.json");
        let synced = self.slots.entry_exists(OsStr::new(&syncs)).map_err(io)?
            && !read(&self.slots, &syncs)?["jobs"].is_null();
        if !synced {
            if let Some(saved) = self.exchange_saved(prepared)? {
                if recent(&json!(saved.observed_at), 0) {
                    return Ok(true);
                }
            }
        }
        let ran = if trigger == "walltime" {
            prepared.execution.job.max_time_seconds
        } else {
            0
        };
        let attempt = self.attempt_document(b)?;
        // Only a retry has a creation time of its own; the first Attempt has its Run's.
        Ok(recent(&attempt["attempt_created_at"], ran) || recent(&attempt["created_at"], ran))
    }

    /// The name of the marker, whether this service cancelled the job for that change, and
    /// the job's saved state. None before the job has a state, or when its last read failed:
    /// a change asks the provider again, and it holds the service lock meanwhile.
    pub(super) fn marker(
        &self,
        prepared: &Prepared,
        kind: &str,
    ) -> cloud::Result<Option<(String, bool, Value)>> {
        let b = &prepared.execution.binding;
        let slot = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let name = format!("{slot}{kind}");
        let exists = self.slots.entry_exists(OsStr::new(&name)).map_err(io)?;
        let state = self.outbox.optional_status(&prepared.execution.job)?;
        let state = state.filter(|state| !read_may_pass(&state["diagnostic"]));
        Ok(state.map(|state| {
            let cancelled = exists && state["cancellation_started"] == true;
            (name, cancelled, state)
        }))
    }

    /// Whether the change that this marker stands for is still wanted.
    pub(super) fn marked(&self, name: &str) -> cloud::Result<bool> {
        self.slots.entry_exists(OsStr::new(name)).map_err(io)
    }

    fn unmark(&self, name: &str) -> cloud::Result<()> {
        if self.marked(name)? {
            self.slots
                .remove_non_directory(OsStr::new(name))
                .map_err(io)?;
        }
        Ok(())
    }

    /// Forget every change that was to follow the end of this job. The caller holds the
    /// service lock.
    pub(in super::super) fn give_up_changes(&self, prepared: &Prepared) -> cloud::Result<()> {
        let b = &prepared.execution.binding;
        let slot = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        STEPS
            .into_iter()
            .try_for_each(|kind| self.unmark(&format!("{slot}{kind}")))
    }

    /// Save the marker, then cancel the job. The marker goes away again when no cancellation
    /// started, so that a later cancel by a user is not taken for this change.
    pub(super) fn cancel_to_change(
        &self,
        (action, prepared): (&str, &Prepared),
        name: &str,
        mut marker: Value,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<()> {
        let started = || {
            let state = self.outbox.optional_status(&prepared.execution.job)?;
            cloud::Result::Ok(state.is_some_and(|v| v["cancellation_started"] == true))
        };
        let b = &prepared.execution.binding;
        marker["project"] = json!(b.project);
        marker["run_id"] = json!(b.run_id);
        marker["attempt_id"] = json!(b.attempt_id);
        marker["triggered_at"] = json!(now);
        {
            // A user's cancel holds this lock as well. Either it came first and the job is
            // theirs, or it finds the marker and removes it.
            let _lock = self.lock("retry.mark")?;
            if started()? {
                return Ok(());
            }
            self.slots
                .replace_regular(OsStr::new(name), &encode(&marker)?)
                .map_err(io)?;
        }
        let _ = self.stop_job(action, false, now, cancelled);
        if !started()? {
            self.unmark(name)?;
        }
        Ok(())
    }

    /// Prepare the current Attempt of a Run and send it once. The Submission, and whether
    /// it was sent now. A create whose reply was lost is only read, by the identity of the
    /// original job: nobody asked for this job, so nobody else would look for it. Not
    /// finding it is an error, so that the observer looks less often each time.
    pub(super) fn dispatch_next(
        &self,
        (project, run): (&str, &str),
        approval: Approval,
        reason: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<(String, bool)> {
        let configuration = || cloud::Error::configuration();
        let expires =
            (time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                .map_err(why!(configuration()))?
                + std::time::Duration::from_secs(1800))
            .format(&time::format_description::well_known::Rfc3339)
            .map_err(why!(configuration()))?;
        let (_, transition) = projects::transition_context().map_err(why!(configuration()))?;
        let view = self.prepare(project, run, approval, now, &expires, &transition)?;
        let action = view["submission_id"]
            .as_str()
            .ok_or_else(cloud::Error::evidence)?
            .to_owned();
        let (_, transition) = projects::transition_context().map_err(why!(configuration()))?;
        let prepared = match view["status"].as_str() {
            Some("PREPARED") => {
                let confirmation = format!("EXECUTE {action}");
                self.execute(&action, &confirmation, reason, now, &transition, cancelled)?;
                true
            }
            Some("EXECUTING" | "RECONCILE_REQUIRED") => {
                let view = self.reconcile(&action, now, &transition, cancelled)?;
                if view["status"] != "VERIFIED" {
                    return Err(unread());
                }
                false
            }
            _ => false,
        };
        Ok((action, prepared))
    }

    /// Whether the Attempt after this one was already sent. None when it can have no next.
    pub(super) fn next_dispatched(&self, b: &Binding) -> Option<bool> {
        let next = common::next(&b.attempt_id).ok()?;
        let sent = || {
            let saved = self.saved_attempt(&b.project, &b.run_id, &next).ok()??;
            let seen = self
                .actions
                .observe(saved.plan["action_id"].as_str()?)
                .ok()?;
            Some(seen["execution"]["status"] == "VERIFIED")
        };
        Some(sent().unwrap_or(false))
    }

    /// Actions this service cancelled itself to change their GPUs or allocation, and whose
    /// next job was not sent yet. A restart between the two steps leaves one behind.
    /// Nobody expects a job from a change that is older than `CONTINUE_WITHIN`.
    pub fn pending_continuations(&self) -> cloud::Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        if !self.enabled || !self.creation {
            return Ok(out);
        }
        for name in self.slots.entry_names().map_err(io)? {
            // A marker is named after the whole slot file, `.json` included.
            let Some((name, slot, kind)) = name.to_str().and_then(|name| {
                STEPS
                    .into_iter()
                    .find_map(|kind| Some((name, name.strip_suffix(kind)?, kind)))
            }) else {
                continue;
            };
            let saved = read(&self.slots, slot).ok();
            let Some(prepared) = saved.and_then(|v| serde_json::from_value::<Prepared>(v).ok())
            else {
                continue;
            };
            let Ok(marker) = read(&self.slots, name) else {
                continue;
            };
            if !recent(&marker["triggered_at"], 0) {
                continue;
            }
            let b = &prepared.execution.binding;
            let waiting = if kind == GPU_UPSCALE {
                marker["dispatched"] != true
            } else {
                self.next_dispatched(b) == Some(false)
            };
            let cancelled = self
                .outbox
                .optional_status(&prepared.execution.job)
                .is_ok_and(|v| v.is_some_and(|v| v["observation"]["state"] == "CANCELLED"));
            if !waiting || !cancelled || !matches!(self.run_manifest(b), Ok(Some(_))) {
                continue;
            }
            if let Some(action) = prepared.plan["action_id"].as_str() {
                if !self.auto_retry_settled(action) {
                    out.insert(action.to_owned());
                }
            }
        }
        Ok(out)
    }
}

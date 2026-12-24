//! The steps that every automatic change of a job shares.
use super::*;

/// Marker suffixes, one for each change that cancels a job before it sends the next.
pub(super) const GPU_FALLBACK: &str = ".gpu-fallback.json";
pub(super) const ALLOCATION_FALLBACK: &str = ".alloc-fallback.json";
pub(super) const GPU_UPSCALE: &str = ".gpu-upscale.json";

/// How long after its cancellation a job may still be continued without being asked for.
const CONTINUE_WITHIN: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

fn recent(triggered_at: &Value) -> bool {
    triggered_at
        .as_str()
        .and_then(|at| {
            time::OffsetDateTime::parse(at, &time::format_description::well_known::Rfc3339).ok()
        })
        .is_some_and(|at| time::OffsetDateTime::now_utc() - at <= CONTINUE_WITHIN)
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

    /// The name of the marker, whether this service cancelled the job for that change, and
    /// the job's saved state. None before the job has a state.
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
        Ok(state.map(|state| {
            let cancelled = exists && state["cancellation_started"] == true;
            (name, cancelled, state)
        }))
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
        if started()? {
            return Ok(());
        }
        let b = &prepared.execution.binding;
        marker["project"] = json!(b.project);
        marker["run_id"] = json!(b.run_id);
        marker["attempt_id"] = json!(b.attempt_id);
        marker["triggered_at"] = json!(now);
        let name = OsStr::new(name);
        self.slots
            .replace_regular(name, &encode(&marker)?)
            .map_err(io)?;
        let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
        if !started()? {
            self.slots.remove_non_directory(name).map_err(io)?;
        }
        Ok(())
    }

    /// Prepare the current Attempt of a Run and send it once. The Submission, and whether
    /// it was sent now.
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
        let prepared = view["status"] == "PREPARED";
        if prepared {
            let (_, transition) = projects::transition_context().map_err(why!(configuration()))?;
            let confirmation = format!("EXECUTE {action}");
            self.execute(&action, &confirmation, reason, now, &transition, cancelled)?;
        }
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
                [GPU_FALLBACK, ALLOCATION_FALLBACK, GPU_UPSCALE]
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
            if !recent(&marker["triggered_at"]) {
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

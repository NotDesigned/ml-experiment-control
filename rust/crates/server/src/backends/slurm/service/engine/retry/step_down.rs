//! Step a job that waits too long down to fewer GPUs: cancel it, then send a smaller
//! Attempt. A marker beside the slot of the cancelled Attempt says that this service asked
//! for the cancellation, so a restart between the two steps still knows what comes next.
use super::super::cancellation::Asked;
use super::*;
use ml_exp_core::{
    slurm::{JobStatus, Resources},
    state::RunState,
};
use time::{Duration, OffsetDateTime, format_description::well_known::Rfc3339};

/// How long after its cancellation a job may still be continued without being asked for.
const CONTINUE_WITHIN: Duration = Duration::hours(24);

fn instant(at: &str) -> Result<OffsetDateTime> {
    OffsetDateTime::parse(at, &Rfc3339).map_err(why!(Error::Configuration))
}

fn recent(marker: &Value, now: &str) -> Result<bool> {
    let now = instant(now)?;
    Ok(marker["triggered_at"]
        .as_str()
        .and_then(|at| OffsetDateTime::parse(at, &Rfc3339).ok())
        .is_some_and(|at| now - at <= CONTINUE_WITHIN))
}

impl Service {
    fn step_down_name(prepared: &Prepared) -> Result<String> {
        let b = &prepared.binding;
        Ok(format!(
            "{}.gpu-fallback.json",
            native::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?
        ))
    }

    pub(in crate::backends::slurm) fn step_down_marker(
        &self,
        prepared: &Prepared,
    ) -> Result<Option<Value>> {
        let name = Self::step_down_name(prepared)?;
        let name = OsStr::new(&name);
        if !self
            .slots
            .entry_exists(name)
            .map_err(why!(Error::Authority))?
        {
            return Ok(None);
        }
        let bytes = self
            .slots
            .read_whole(name)
            .map_err(why!(Error::Authority))?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(why!(Error::Authority))
    }

    pub(in super::super) fn save_step_down(
        &self,
        prepared: &Prepared,
        marker: &Value,
    ) -> Result<()> {
        self.slots
            .replace_regular(
                OsStr::new(&Self::step_down_name(prepared)?),
                &serde_json::to_vec(marker).map_err(why!(Error::Configuration))?,
            )
            .map_err(why!(Error::Uncertain))
    }

    /// From here on the job is an ordinary one: how it ends is final.
    pub(in super::super) fn forget_step_down(&self, prepared: &Prepared) -> Result<()> {
        if self.step_down_marker(prepared)?.is_some() {
            self.slots
                .remove_non_directory(OsStr::new(&Self::step_down_name(prepared)?))
                .map_err(why!(Error::Uncertain))?;
        }
        Ok(())
    }

    /// Monitor a QUEUED Slurm Attempt on a Run configured with `min_gpus`: if queued past
    /// `fallback_timeout_seconds` (default 120s, or 20s when cached partition allocation
    /// shows single-node GPU fragmentation), cancel the queued job and dispatch the next
    /// Attempt at half GPUs (`>= min_gpus`). Whether it was dispatched now.
    pub(in crate::backends::slurm) fn maybe_fallback_queued_gpus(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<bool> {
        self.observe_gpu_fallback(action, now, cancelled, || {})
    }

    pub(in crate::backends::slurm) fn observe_gpu_fallback(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
        after_cancellation_read: impl FnOnce(),
    ) -> Result<bool> {
        if !self.enabled || !self.can_create_runs() {
            return Ok(false);
        }
        let prepared = self.load(action)?;
        let b = &prepared.binding;
        let Some(manifest) = self.created_manifest(b)? else {
            return Ok(false);
        };
        let gpus = |value: Option<&Value>| value.and_then(Value::as_u64).map(|g| g as u32);
        let (Some(min_gpus), Some(cur_gpus)) = (
            gpus(manifest.pointer("/native_creation/min_gpus")),
            gpus(prepared.plan.pointer("/preflight_summary/resources/gpus")),
        ) else {
            return Ok(false);
        };
        let action_doc = self.actions.observe(action)?;
        let cancellation = self.cancellation_state(&prepared)?;
        after_cancellation_read();
        let Some(marker) = self.step_down_marker(&prepared)? else {
            let Some(status) = self.last_status(&prepared, cancellation.as_ref(), &action_doc)?
            else {
                return Ok(false);
            };
            // A cancellation without a marker is somebody's own.
            if status.state == RunState::Queued
                && cur_gpus > min_gpus
                && cancellation.is_none()
                && self.overdue(
                    (&prepared, &manifest),
                    &action_doc,
                    &status,
                    (cur_gpus, min_gpus),
                    now,
                )?
            {
                let marker = json!({
                    "project": b.project,
                    "run_id": b.run_id,
                    "attempt_id": b.attempt_id,
                    "from_gpus": cur_gpus,
                    "next_gpus": (cur_gpus / 2).max(min_gpus),
                    "triggered_at": now,
                });
                let _ = self.cancel_job(action, Asked::StepDown(&marker), now, cancelled);
            }
            return Ok(false);
        };
        // Another observer can publish the marker and cancellation between our reads.
        // Only clean up the same marker, using the records protected by the writer's lock.
        let job = self.lock_job(&prepared, cancelled)?;
        let saved = self.cancellation_state(&prepared)?;
        if self.step_down_marker(&prepared)?.as_ref() != Some(&marker) {
            return Ok(false);
        }
        if !recent(&marker, now)? || saved.is_none() {
            self.forget_step_down(&prepared)?;
            return Ok(false);
        }
        // Leave a cancellation first seen under the lock for the next scheduler poll.
        if cancellation.is_none() {
            return Ok(false);
        }
        let Some(status) = self.last_status(&prepared, saved.as_ref(), &action_doc)? else {
            return Ok(false);
        };
        match status.state {
            RunState::Cancelled => {}
            // The cancellation may not have reached the scheduler.
            RunState::Queued => {
                drop(job);
                let _ = self.cancel_job(action, Asked::Again, now, cancelled);
                return Ok(false);
            }
            RunState::Unknown => return Ok(false),
            // The job started, and is being stopped now.
            RunState::Running if status.raw_state.starts_with("COMPLETING") => return Ok(false),
            // It runs, or it ended by itself. Both are final.
            _ => {
                self.forget_step_down(&prepared)?;
                return Ok(false);
            }
        }
        drop(job);
        let next_gpus = (cur_gpus / 2).max(min_gpus);
        if marker["project"] != b.project
            || marker["run_id"] != b.run_id
            || marker["attempt_id"] != b.attempt_id
            || marker["from_gpus"] != cur_gpus
            || marker["next_gpus"] != next_gpus
            || next_gpus == 0
            || next_gpus >= cur_gpus
        {
            return Err(Error::Authority);
        }
        self.send_smaller(
            action,
            &prepared,
            (cur_gpus, next_gpus, &marker),
            now,
            cancelled,
        )
    }

    /// The manifest of a Run in a directory where this service creates Runs.
    fn created_manifest(&self, b: &Binding) -> Result<Option<Value>> {
        let root = if let Some(dir) = self.creation_roots.get(&b.project) {
            dir.clone()
        } else if let Some(found) = self
            .settings
            .find_project(&b.project)
            .filter(|p| p.discovery_enabled() && p.run_roots.len() == 1)
        {
            Directory::open(&found.run_roots[0], false).map_err(why!(Error::Authority))?
        } else {
            return Ok(None);
        };
        if !root
            .entry_exists(OsStr::new(&b.run_id))
            .map_err(why!(Error::Authority))?
        {
            return Ok(None);
        }
        let run_dir = root
            .child(OsStr::new(&b.run_id), false)
            .map_err(why!(Error::Authority))?;
        read_json(&run_dir, "manifest.json").map(Some)
    }

    /// The last known state of the job: a verified end, else the last poll, else the
    /// observation that the submission was committed with.
    fn last_status(
        &self,
        prepared: &Prepared,
        cancellation: Option<&ml_exp_core::slurm::cancellation::State>,
        action_doc: &Value,
    ) -> Result<Option<JobStatus>> {
        if let Some(ended) = cancellation
            .filter(|state| state.termination_verified)
            .and_then(|state| state.observation.as_ref())
        {
            return Ok(Some(ended.status.clone()));
        }
        if let Some(saved) = self.scheduler_observation(prepared)? {
            return Ok(Some(saved.observation.status));
        }
        Ok(serde_json::from_value(
            action_doc["execution"]["result"]["observation"]["status"].clone(),
        )
        .ok())
    }

    /// Whether the job has waited in the queue for as long as its Run allows.
    fn overdue(
        &self,
        (prepared, manifest): (&Prepared, &Value),
        action_doc: &Value,
        status: &JobStatus,
        (cur_gpus, min_gpus): (u32, u32),
        now: &str,
    ) -> Result<bool> {
        let submitted = action_doc["execution"]["started_at"]
            .as_str()
            .and_then(|at| OffsetDateTime::parse(at, &Rfc3339).ok());
        let waited = match submitted {
            Some(at) => (instant(now)? - at).whole_seconds().max(0) as u64,
            None => 0,
        };
        let limit = manifest["native_creation"]["fallback_timeout_seconds"]
            .as_u64()
            .unwrap_or(120);
        let executor = prepared
            .plan
            .pointer("/preflight_summary/backend")
            .and_then(Value::as_str)
            .unwrap_or("");
        let fragmented = status
            .reason
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("resources")
            && self
                .capacity(executor, false, now)
                .ok()
                .and_then(|cap| {
                    let qs = &cap["data"]["queue_summary"];
                    let usable = qs["usable_gpus_free"].as_u64()?;
                    let max_node = qs["max_single_node_free_gpus"].as_u64()?;
                    Some(usable >= u64::from(min_gpus) && max_node < u64::from(cur_gpus))
                })
                .unwrap_or(false);
        Ok(waited >= if fragmented { limit.min(20) } else { limit })
    }

    /// Author the next Attempt with fewer GPUs, and CPUs and memory in proportion, then
    /// prepare and send it once.
    pub(in crate::backends::slurm) fn send_smaller(
        &self,
        action: &str,
        prepared: &Prepared,
        (cur_gpus, next_gpus, marker): (u32, u32, &Value),
        now: &str,
        cancelled: &AtomicBool,
    ) -> Result<bool> {
        let b = &prepared.binding;
        let scaled = |name: &str| {
            let current = prepared.plan["preflight_summary"]["resources"][name]
                .as_u64()
                .unwrap_or(1);
            (current * u64::from(next_gpus) / u64::from(cur_gpus.max(1))).max(1) as u32
        };
        let next = retry::next(&b.attempt_id)?;
        if self.facts(&b.project, &b.run_id)?.binding.attempt_id == b.attempt_id {
            let request = retry::Request {
                confirmation: String::new(),
                resume_from: None,
                restart_from: Some(retry::StartFrom {
                    run_id: b.run_id.clone(),
                    attempt_id: b.attempt_id.clone(),
                }),
                max_gpu_hours: prepared.approval.max_gpu_hours,
                reason: format!("automatic queue fallback {cur_gpus} -> {next_gpus} GPUs"),
            };
            let resources = Resources {
                gpus: next_gpus,
                cpus: scaled("cpus"),
                memory_gb: Some(scaled("memory_gb")),
                nodes: 1,
            };
            if self
                .retry_with_resources(action, request, Some((resources, marker)), now, cancelled)?
                .is_none()
            {
                return Ok(false);
            }
        }
        if self.facts(&b.project, &b.run_id)?.binding.attempt_id != next {
            return Ok(false);
        }
        let expires = (instant(now)? + Duration::minutes(30))
            .format(&Rfc3339)
            .map_err(why!(Error::Configuration))?;
        let (_, transition) = projects::transition_context().map_err(why!(Error::Configuration))?;
        let view = self.prepare(
            &b.project,
            &b.run_id,
            prepared.approval.clone(),
            Context {
                now,
                expires: &expires,
                transition_id: &transition,
            },
        )?;
        // A person may have cancelled the Run since.
        if view["status"] != "PREPARED" || self.step_down_marker(prepared)?.as_ref() != Some(marker)
        {
            return Ok(false);
        }
        let next_action = view["submission_id"].as_str().ok_or(Error::Authority)?;
        let (_, transition) = projects::transition_context().map_err(why!(Error::Configuration))?;
        let result = self.execute_with_fallback(
            next_action,
            &format!("EXECUTE {next_action}"),
            "auto-fallback on queued GPUs",
            Context {
                now,
                expires: &expires,
                transition_id: &transition,
            },
            cancelled,
            Some((prepared, marker)),
        )?;
        Ok(result.is_some())
    }
}

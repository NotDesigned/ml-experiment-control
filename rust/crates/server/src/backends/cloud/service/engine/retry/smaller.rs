//! Fall back to fewer GPUs.
use super::*;

impl Service {
    /// Monitor a QUEUED Attempt on a Run configured with `min_gpus`: if queued past
    /// `fallback_timeout_seconds` (default 120s, or 20s when scheduler reports `fragment`),
    /// cancel the queued job and dispatch the next Attempt at half GPUs (`>= min_gpus`).
    pub fn maybe_fallback_queued_gpus(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<bool> {
        if !self.enabled || !self.creation {
            return Ok(false);
        }
        let prepared = self.load(action)?;
        if self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| bk.adapter.profile.is_agent())
        {
            return Ok(false);
        }
        let b = &prepared.execution.binding;
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(false);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let manifest = read(&run_dir, "manifest.json")?;
        let Some(min_gpus) = manifest["native_cloud"]["min_gpus"]
            .as_u64()
            .map(|g| g as u32)
        else {
            return Ok(false);
        };
        let cur_gpus = prepared.execution.job.gpus;
        let slot_stem = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let marker_name = format!("{slot_stem}.gpu-fallback.json");
        let has_marker = self
            .slots
            .entry_exists(OsStr::new(&marker_name))
            .map_err(io)?;

        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        let obs_state = state["observation"]["state"].as_str().unwrap_or("");

        // Phase 1: Still QUEUED and eligible to step down.
        if obs_state == "QUEUED" && cur_gpus > min_gpus && !has_marker {
            let now_dt =
                time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                    .map_err(why!(cloud::Error::configuration()))?;
            let action_doc = self.actions.observe(action).map_err(op)?;
            let started_dt = action_doc["execution"]["started_at"]
                .as_str()
                .and_then(|s| {
                    time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
                        .ok()
                });
            let elapsed_secs = started_dt
                .map(|st| (now_dt.unix_timestamp() - st.unix_timestamp()).max(0) as u64)
                .unwrap_or(0);
            let q = &state["observation"]["queue"];
            let queue_blob = format!(
                "{} {} {}",
                q["reason_code"].as_str().unwrap_or(""),
                q["reason"].as_str().unwrap_or(""),
                q["code"].as_str().unwrap_or("")
            )
            .to_ascii_lowercase();
            let base_timeout = manifest["native_cloud"]["fallback_timeout_seconds"]
                .as_u64()
                .unwrap_or(120);
            let threshold = if queue_blob.contains("fragment") {
                base_timeout.min(20)
            } else {
                base_timeout
            };
            if elapsed_secs >= threshold {
                let next_gpus = (cur_gpus / 2).max(min_gpus);
                let marker = json!({
                    "project": b.project,
                    "run_id": b.run_id,
                    "attempt_id": b.attempt_id,
                    "from_gpus": cur_gpus,
                    "next_gpus": next_gpus,
                    "triggered_at": now,
                });
                self.slots
                    .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                    .map_err(io)?;
                let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
            }
            return Ok(false);
        }

        // Phase 2: Cancelled by Phase 1 -> author & dispatch scaled-down Attempt.
        if obs_state == "CANCELLED" && has_marker {
            let marker = read(&self.slots, &marker_name)?;
            let next_gpus = marker["next_gpus"]
                .as_u64()
                .map(|g| g as u32)
                .unwrap_or(min_gpus)
                .max(1);
            let next_cpus = ((u64::from(prepared.execution.job.cpus) * u64::from(next_gpus))
                / u64::from(cur_gpus.max(1)))
            .max(1) as u32;
            let next_mem = ((u64::from(prepared.execution.job.memory_gb) * u64::from(next_gpus))
                / u64::from(cur_gpus.max(1)))
            .max(1) as u32;
            let scaled = ml_exp_core::slurm::Resources {
                gpus: next_gpus,
                cpus: next_cpus,
                memory_gb: Some(next_mem),
                nodes: 1,
            };
            let next = common::next(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
            if self.current_attempt(&b.project, &b.run_id)? == b.attempt_id {
                let req = common::Request {
                    confirmation: String::new(),
                    resume_from: None,
                    restart_from: Some(common::StartFrom {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                    }),
                    max_gpu_hours: prepared.approval.max_gpu_hours,
                    reason: format!("automatic queue fallback {cur_gpus} -> {next_gpus} GPUs"),
                };
                self.retry_with_overrides(action, req, Some(scaled), None, now, cancelled)?;
            }
            if self.current_attempt(&b.project, &b.run_id)? != next {
                return Ok(false);
            }
            let parsed_now =
                time::OffsetDateTime::parse(now, &time::format_description::well_known::Rfc3339)
                    .map_err(why!(cloud::Error::configuration()))?;
            let expires = (parsed_now + std::time::Duration::from_secs(1800))
                .format(&time::format_description::well_known::Rfc3339)
                .map_err(why!(cloud::Error::configuration()))?;
            let (_, transition) =
                projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
            let prep_view = self.prepare(
                &b.project,
                &b.run_id,
                prepared.approval.clone(),
                now,
                &expires,
                &transition,
            )?;
            let next_action = prep_view["submission_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?
                .to_owned();
            if prep_view["status"] == "PREPARED" {
                let (_, exec_tx) =
                    projects::transition_context().map_err(why!(cloud::Error::configuration()))?;
                self.execute(
                    &next_action,
                    &format!("EXECUTE {next_action}"),
                    "auto-fallback on queued GPUs",
                    now,
                    &exec_tx,
                    cancelled,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Actions of CANCELLED Attempts stopped by `--target-gpus` / `--auto-upscale` that
    /// still need their upgraded continuation Run authored and dispatched.
    pub fn pending_gpu_upscales(&self) -> cloud::Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        if !self.enabled || !self.creation {
            return Ok(out);
        }
        for name in self.slots.entry_names().map_err(io)? {
            let Some(name) = name.to_str() else {
                continue;
            };
            let Some(slot_stem) = name.strip_suffix(".gpu-upscale.json") else {
                continue;
            };
            let Ok(marker) = read(&self.slots, name) else {
                continue;
            };
            if marker.get("dispatched").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            let slot_file = format!("{slot_stem}.json");
            if !super::super::super::observer::preparation_slot(&slot_file) {
                continue;
            }
            let Ok(prepared) = read(&self.slots, &slot_file).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            if let Some(action) = prepared.plan["action_id"].as_str() {
                if !self.auto_retry_settled(action) {
                    out.insert(action.to_owned());
                }
            }
        }
        Ok(out)
    }
}

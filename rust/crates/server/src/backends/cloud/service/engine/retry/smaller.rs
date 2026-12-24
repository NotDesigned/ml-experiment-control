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
        let Some(prepared) = self.automatic(action)? else {
            return Ok(false);
        };
        let b = &prepared.execution.binding;
        let Some(manifest) = self.run_manifest(b)? else {
            return Ok(false);
        };
        let Some(min_gpus) = manifest["native_cloud"]["min_gpus"]
            .as_u64()
            .map(|g| g as u32)
        else {
            return Ok(false);
        };
        let cur_gpus = prepared.execution.job.gpus;
        let Some((marker_name, has_marker, state)) =
            self.marker(&prepared, ".gpu-fallback.json")?
        else {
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
            let (_, sent) = self.dispatch_next(
                (&b.project, &b.run_id),
                prepared.approval.clone(),
                "auto-fallback on queued GPUs",
                now,
                cancelled,
            )?;
            return Ok(sent);
        }
        Ok(false)
    }

    /// Actions of CANCELLED Attempts stopped by `--target-gpus` / `--auto-upscale` that
    /// still need their upgraded continuation Run authored and dispatched.
    pub fn pending_gpu_upscales(&self) -> cloud::Result<BTreeSet<String>> {
        self.pending_after_marker(".gpu-upscale.json", |marker, _| {
            read(&self.slots, marker)
                .is_ok_and(|v| v.get("dispatched").and_then(Value::as_bool) != Some(true))
        })
    }
}

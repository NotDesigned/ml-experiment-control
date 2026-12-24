//! Move to more GPUs when they become free.
use super::*;

impl Service {
    /// Monitor a RUNNING Attempt whose Run has `target_gpus > cur_gpus` (from `--target-gpus`
    /// or `--auto-upscale` after a `--min-gpus` step-down): once a fresh checkpoint has landed
    /// on this Attempt AND the cluster has a contiguous single-node `target_gpus` slot free,
    /// gracefully cancel and dispatch an upgraded continuation Run inheriting `state/` and W&B.
    pub fn maybe_auto_upscale_running_gpus(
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
        let Some(target_gpus) = manifest["native_cloud"]["target_gpus"]
            .as_u64()
            .map(|g| g as u32)
        else {
            return Ok(false);
        };
        let cur_gpus = prepared.execution.job.gpus;
        if cur_gpus >= target_gpus {
            return Ok(false);
        }
        let Some((marker_name, has_marker, state)) = self.marker(&prepared, ".gpu-upscale.json")?
        else {
            return Ok(false);
        };
        let obs_state = state["observation"]["state"].as_str().unwrap_or("");

        // Phase 1: RUNNING below target_gpus -> wait for fresh checkpoint + free whole node.
        if obs_state == "RUNNING" && !has_marker {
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
                .map(|st| (now_dt.unix_timestamp() - st.unix_timestamp()).max(0))
                .unwrap_or(0);
            if elapsed_secs < 120 {
                return Ok(false);
            }
            // Require a checkpoint registered by THIS Attempt within the last 240s so
            // migration fires immediately after a checkpoint lands (near-zero wasted steps).
            let fresh_ckpt = self
                .checkpoints(&b.project, &b.run_id, &b.attempt_id, None)
                .ok()
                .and_then(|doc| {
                    let last = doc["checkpoints"].as_array()?.last()?;
                    if last["attempt_id"].as_str() != Some(b.attempt_id.as_str()) {
                        return None;
                    }
                    let cid = last["checkpoint_id"].as_str()?.to_owned();
                    let created_ok = match last["created_at"].as_str().and_then(|s| {
                        time::OffsetDateTime::parse(
                            s,
                            &time::format_description::well_known::Rfc3339,
                        )
                        .ok()
                    }) {
                        Some(ts) => (now_dt.unix_timestamp() - ts.unix_timestamp()).abs() <= 240,
                        None => true,
                    };
                    created_ok.then_some(cid)
                });
            let Some(ckpt_id) = fresh_ckpt else {
                return Ok(false);
            };

            // Use cached capacity if fresh (<= 90s), otherwise refresh live capacity.
            let cap_file = format!("capacity-{}.json", prepared.execution.backend_id);
            let cached_cap = self
                .slots
                .entry_exists(OsStr::new(&cap_file))
                .ok()
                .filter(|&ok| ok)
                .and_then(|_| {
                    let mtime = std::fs::metadata(self.slots.path().join(&cap_file))
                        .ok()?
                        .modified()
                        .ok()?;
                    let age = std::time::SystemTime::now().duration_since(mtime).ok()?;
                    (age.as_secs() <= 90).then(|| read(&self.slots, &cap_file).ok())?
                });
            let cap_doc = match cached_cap {
                Some(doc) => Some(doc),
                None => self
                    .capacity(&prepared.execution.backend_id, true, now)
                    .or_else(|_| self.capacity(&prepared.execution.backend_id, false, now))
                    .ok(),
            };
            let Some(ref cap) = cap_doc else {
                return Ok(false);
            };
            let manifest_alloc = manifest["native_cloud"]["scheduling"]["allocation"].as_str();
            let backend_auto = self
                .try_backend(&prepared.execution.backend_id)
                .is_some_and(|bk| {
                    bk.definition.allocation == ml_exp_core::cloud::pai::Allocation::Auto
                });
            let strict_guaranteed = manifest_alloc == Some("guaranteed")
                || (manifest_alloc.is_none()
                    && !backend_auto
                    && prepared.execution.allocation
                        == ml_exp_core::cloud::pai::Allocation::Guaranteed);
            let own_guar = if prepared.execution.allocation
                == ml_exp_core::cloud::pai::Allocation::Guaranteed
            {
                cur_gpus
            } else {
                0
            };
            if has_contiguous_capacity_for_upscale(cap, target_gpus, own_guar, strict_guaranteed) {
                let marker = json!({
                    "project": b.project,
                    "run_id": b.run_id,
                    "attempt_id": b.attempt_id,
                    "from_gpus": cur_gpus,
                    "target_gpus": target_gpus,
                    "checkpoint_id": ckpt_id,
                    "triggered_at": now,
                    "dispatched": false,
                });
                self.slots
                    .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                    .map_err(io)?;
                let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
            }
            return Ok(false);
        }

        // Phase 2: Stopped after Phase 1 -> author & dispatch `target_gpus` continuation Run.
        if obs_state == "CANCELLED" && has_marker {
            let mut marker = read(&self.slots, &marker_name)?;
            if marker.get("dispatched").and_then(Value::as_bool) == Some(true) {
                return Ok(false);
            }
            let wanted_gpus = marker["target_gpus"]
                .as_u64()
                .map(|g| g as u32)
                .unwrap_or(target_gpus);
            let ckpt_id = marker["checkpoint_id"].as_str().map(str::to_owned);
            let created = self.continue_run(
                &b.project,
                &b.run_id,
                super::super::authorship::ContinueRequest {
                    gpus: Some(wanted_gpus),
                    checkpoint_id: ckpt_id,
                    ..Default::default()
                },
                now,
            )?;
            let new_run_id = created["run_id"]
                .as_str()
                .ok_or_else(cloud::Error::evidence)?
                .to_owned();
            let mut approval = prepared.approval.clone();
            if approval.max_gpu_hours > 0.0 && cur_gpus > 0 {
                approval.max_gpu_hours =
                    (approval.max_gpu_hours * f64::from(wanted_gpus)) / f64::from(cur_gpus);
            }
            let (next_action, _) = self.dispatch_next(
                (&b.project, &new_run_id),
                approval,
                &format!("auto-upscale {cur_gpus} -> {wanted_gpus} GPUs"),
                now,
                cancelled,
            )?;
            marker["dispatched"] = json!(true);
            marker["continued_run_id"] = json!(new_run_id);
            marker["continued_submission_id"] = json!(next_action);
            self.slots
                .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                .map_err(io)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Actions of CANCELLED Attempts that were cancelled by `--allocation auto` fallback
    /// (after `CheckSelfQuotaFailed`) and still need their `allow_idle` Attempt dispatched.
    pub fn pending_alloc_fallbacks(&self) -> cloud::Result<BTreeSet<String>> {
        self.pending_after_marker(".alloc-fallback.json", |_, prepared| {
            let b = &prepared.execution.binding;
            self.current_attempt(&b.project, &b.run_id)
                .is_ok_and(|current| current == b.attempt_id)
                && self
                    .outbox
                    .optional_status(&prepared.execution.job)
                    .is_ok_and(|state| {
                        state.is_some_and(|v| v["observation"]["state"] == "CANCELLED")
                    })
        })
    }
}

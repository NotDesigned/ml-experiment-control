//! Change the allocation of a job blocked by quota.
use super::*;

impl Service {
    /// Monitor a QUEUED `guaranteed` Attempt on a Run configured with `--allocation auto`
    /// (explicitly or via backend default): if PAI reports `CheckSelfQuotaFailed` /
    /// `GuaranteedCheckSelfFail` (and NOT purely a CPU-only role cap) while idle GPU
    /// capacity exists (or guaranteed cap is below requested GPUs), automatically cancel
    /// and dispatch the next Attempt as `allow_idle`.
    pub fn maybe_fallback_self_quota_allocation(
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
        if prepared.execution.allocation != ml_exp_core::cloud::pai::Allocation::Guaranteed {
            return Ok(false);
        }
        let b = &prepared.execution.binding;
        let root = self.authority(&b.project, &b.run_id)?;
        if !root.entry_exists(OsStr::new(&b.run_id)).map_err(io)? {
            return Ok(false);
        }
        let run_dir = root.child(OsStr::new(&b.run_id), false).map_err(io)?;
        let manifest = read(&run_dir, "manifest.json")?;
        let manifest_alloc = manifest["native_cloud"]["scheduling"]["allocation"].as_str();
        let backend_default_auto = self
            .try_backend(&prepared.execution.backend_id)
            .is_some_and(|bk| {
                bk.definition.allocation == ml_exp_core::cloud::pai::Allocation::Auto
            });
        let is_auto =
            manifest_alloc == Some("auto") || (manifest_alloc.is_none() && backend_default_auto);
        if !is_auto {
            return Ok(false);
        }
        let slot_stem = Self::attempt_slot(&b.project, &b.run_id, &b.attempt_id)?;
        let marker_name = format!("{slot_stem}.alloc-fallback.json");
        let has_marker = self
            .slots
            .entry_exists(OsStr::new(&marker_name))
            .map_err(io)?;
        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        let obs_state = state["observation"]["state"].as_str().unwrap_or("");

        // Phase 1: QUEUED with CheckSelfQuotaFailed -> verify GPU self-quota block + idle availability -> write marker & cancel.
        if obs_state == "QUEUED" && !has_marker {
            let q = &state["observation"]["queue"];
            if is_self_gpu_quota_blocked_queue(q) {
                let req_gpus = prepared.execution.job.gpus;
                let cap_doc = self
                    .capacity(&prepared.execution.backend_id, true, now)
                    .or_else(|_| self.capacity(&prepared.execution.backend_id, false, now))
                    .ok();
                let should_fallback = cap_doc
                    .as_ref()
                    .is_none_or(|doc| has_idle_capacity_for_fallback(doc, req_gpus));
                if should_fallback {
                    let marker = json!({
                        "project": b.project,
                        "run_id": b.run_id,
                        "attempt_id": b.attempt_id,
                        "from_allocation": "guaranteed",
                        "next_allocation": "allow_idle",
                        "triggered_at": now,
                    });
                    self.slots
                        .replace_regular(OsStr::new(&marker_name), &encode(&marker)?)
                        .map_err(io)?;
                    let _ = self.cancel(action, &format!("CANCEL {action}"), now, cancelled);
                }
            }
            return Ok(false);
        }

        // Phase 2: Cancelled by Phase 1 -> author & dispatch allow_idle Attempt.
        if obs_state == "CANCELLED" && has_marker {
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
                    reason: "automatic allocation fallback guaranteed -> allow_idle (CheckSelfQuotaFailed)".into(),
                };
                self.retry_with_overrides(
                    action,
                    req,
                    None,
                    Some(ml_exp_core::cloud::pai::Allocation::AllowIdle),
                    now,
                    cancelled,
                )?;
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
                    "auto-fallback guaranteed -> allow_idle",
                    now,
                    &exec_tx,
                    cancelled,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Detect whether a PAI queue observation indicates a GPU self-quota block
/// (`CheckSelfQuotaFailed` / `GuaranteedCheckSelfFail`) rather than a pure CPU-only role cap.
pub(in super::super) fn is_self_gpu_quota_blocked_queue(q: &Value) -> bool {
    let queue_blob = format!(
        "{} {} {} {} {} {} {}",
        q["provider_code"].as_str().unwrap_or(""),
        q["reason_code"].as_str().unwrap_or(""),
        q["reason"].as_str().unwrap_or(""),
        q["code"].as_str().unwrap_or(""),
        q["sub_status"].as_str().unwrap_or(""),
        q["blocker"]["Code"].as_str().unwrap_or(""),
        q["blocker"]["Reason"].as_str().unwrap_or(""),
    )
    .to_ascii_lowercase();
    let is_self_blocked = queue_blob.contains("checkselfquotafailed")
        || queue_blob.contains("guaranteedcheckselffail");
    if !is_self_blocked {
        return false;
    }
    // Pure CPU role cap (e.g. `Current Limit is CPU: 200` with no GPU limit) is NOT
    // bypassed by switching guaranteed -> allow_idle, so keep waiting in guaranteed.
    let cpu_only = queue_blob.contains("current limit is cpu:")
        && !queue_blob.contains("gpu:")
        && !queue_blob.contains("guaranteedcheckselffail");
    !cpu_only
}

/// Return true if cached/live backend capacity shows idle GPU slots that `allow_idle`
/// can grab immediately, OR if personal guaranteed cap is strictly below `requested_gpus`
/// (in which case `guaranteed` can never start and `allow_idle` is the only viable path).
pub(in super::super) fn has_idle_capacity_for_fallback(
    cap_doc: &Value,
    requested_gpus: u32,
) -> bool {
    let req = u64::from(requested_gpus);
    let data = cap_doc.get("data").unwrap_or(cap_doc);
    let qs = &data["queue_summary"];
    if qs["self_quota"]["guaranteed_cap_gpus"]
        .as_u64()
        .is_some_and(|cap| cap < req)
    {
        return true;
    }
    let usable_free = qs["usable_gpus_free"].as_u64().unwrap_or(0);
    let max_node_free = qs["max_single_node_free_gpus"].as_u64().unwrap_or(0);
    let unallocated = data["resources"]["gpus"]["unallocated"]
        .as_u64()
        .unwrap_or(0);
    usable_free >= req || max_node_free >= req || unallocated >= req
}

/// Decide upfront whether an `--allocation auto` submission should start directly in
/// `allow_idle` mode using both quota gates on an oversubscribed shared PAI quota:
/// 1. Personal guaranteed cap (e.g. `8g/user`) cannot fit `requested_gpus`, or
/// 2. Shared sub-quota guaranteed pool (e.g. `64g` across `10×8g` users) cannot fit
///    `requested_gpus` (either `workspace_guaranteed_free_gpus < req` or an already
///    blocked queued job of size `<= req`).
pub(in super::super) fn should_use_allow_idle_upfront(
    cap_doc: &Value,
    requested_gpus: u32,
) -> bool {
    let data = cap_doc.get("data").unwrap_or(cap_doc);
    let qs = &data["queue_summary"];
    let sq = &qs["self_quota"];
    let req_g = u64::from(requested_gpus);

    let cap_below_req = sq["guaranteed_cap_gpus"]
        .as_u64()
        .is_some_and(|cap| cap < req_g);
    let min_blocked = sq["min_blocked_request_gpus"].as_u64();

    // Gate 1: personal guaranteed cap.
    let personal_blocked_for_req = if let Some(free) = sq["free_gpus"].as_u64() {
        free < req_g
    } else {
        sq["personal_gpu_quota_blocked"] == true && min_blocked.is_none_or(|b| req_g >= b)
    };

    // Gate 2: shared sub-quota guaranteed pool.
    let pool_free_short = qs["workspace_guaranteed_free_gpus"]
        .as_u64()
        .is_some_and(|free| free < req_g);
    let subquota_blocked_for_req = pool_free_short
        || (sq["subquota_guaranteed_blocked"] == true && min_blocked.is_none_or(|b| req_g >= b));

    // Legacy fallback for older cached capacity snapshots lacking split gate booleans.
    let legacy_blocked = sq["personal_gpu_quota_blocked"].is_null()
        && sq["subquota_guaranteed_blocked"].is_null()
        && sq["self_quota_blocked"] == true
        && min_blocked.is_none_or(|b| req_g >= b);

    let guaranteed_blocked = personal_blocked_for_req || subquota_blocked_for_req || legacy_blocked;
    let idle_avail = has_idle_capacity_for_fallback(cap_doc, requested_gpus);
    cap_below_req || (guaranteed_blocked && idle_avail)
}

/// Return `true` when `cap_doc` proves a single physical node has at least `target_gpus`
/// contiguous free GPUs (`max_single_node_free_gpus >= target_gpus`) AND, when
/// `strict_guaranteed` is true, personal/workspace guaranteed quota can accommodate
/// `target_gpus` once `own_guaranteed_gpus` from the running job are released.
pub(in super::super) fn has_contiguous_capacity_for_upscale(
    cap_doc: &Value,
    target_gpus: u32,
    own_guaranteed_gpus: u32,
    strict_guaranteed: bool,
) -> bool {
    let target = u64::from(target_gpus);
    let own = u64::from(own_guaranteed_gpus);
    let data = cap_doc.get("data").unwrap_or(cap_doc);
    let qs = &data["queue_summary"];
    let node_ok = match qs["max_single_node_free_gpus"].as_u64() {
        Some(max_node) => max_node >= target,
        None => {
            let usable = qs["usable_gpus_free"].as_u64().unwrap_or(0);
            let unalloc = data["resources"]["gpus"]["unallocated"]
                .as_u64()
                .unwrap_or(0);
            usable >= target || unalloc >= target
        }
    };
    if !node_ok {
        return false;
    }
    if strict_guaranteed {
        let sq = &qs["self_quota"];
        if sq["guaranteed_cap_gpus"]
            .as_u64()
            .is_some_and(|cap| cap < target)
        {
            return false;
        }
        if sq["free_gpus"]
            .as_u64()
            .is_some_and(|free| free.saturating_add(own) < target)
        {
            return false;
        }
        if qs["workspace_guaranteed_free_gpus"]
            .as_u64()
            .is_some_and(|free| free.saturating_add(own) < target)
        {
            return false;
        }
    }
    true
}

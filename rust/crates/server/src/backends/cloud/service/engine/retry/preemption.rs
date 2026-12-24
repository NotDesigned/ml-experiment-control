//! Retry a preempted job and find stalled GPU requests.
use super::*;

impl Service {
    /// Actions of terminal Attempts whose Run qualifies for automatic same-Run retry
    /// or continuation (preemption, walltime, pre-expiry exit 99/SIGUSR1, or stall watchdog)
    /// and whose next Attempt has not been verified-dispatched yet.
    pub fn pending_preempt_retries(&self) -> cloud::Result<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        if !self.enabled || !self.creation {
            return Ok(out);
        }
        let settle = |name: &str| {
            if let Ok(mut guard) = self.settled_preempt_slots.lock() {
                guard.insert(name.to_owned());
            }
        };
        for name in self.slots.entry_names().map_err(io)? {
            let Some(name) = name.to_str() else {
                continue;
            };
            if !super::super::super::observer::preparation_slot(name) {
                continue;
            }
            if self
                .settled_preempt_slots
                .lock()
                .is_ok_and(|guard| guard.contains(name))
            {
                continue;
            }
            let Ok(prepared) = read(&self.slots, name).and_then(|v| {
                serde_json::from_value::<Prepared>(v).map_err(|_| cloud::Error::evidence())
            }) else {
                continue;
            };
            let Ok(Some(state)) = self.outbox.optional_status(&prepared.execution.job) else {
                continue;
            };
            let obs_state = state["observation"]["state"].as_str().unwrap_or("");
            if matches!(obs_state, "SUCCEEDED" | "CANCELLED")
                || state["cancellation_started"] == true
            {
                settle(name);
                continue;
            }
            if !matches!(obs_state, "PREEMPTED" | "FAILED" | "TIMEOUT") {
                continue;
            }
            if prepared.plan["action_id"]
                .as_str()
                .is_some_and(|act| self.auto_retry_settled(act))
            {
                settle(name);
                continue;
            }
            let b = &prepared.execution.binding;
            let Ok(attempt_num) = common::number(&b.attempt_id) else {
                continue;
            };
            let Ok(root) = self.authority(&b.project, &b.run_id) else {
                continue;
            };
            if !root.entry_exists(OsStr::new(&b.run_id)).unwrap_or(false) {
                settle(name);
                continue;
            }
            let Ok(run_dir) = root.child(OsStr::new(&b.run_id), false) else {
                continue;
            };
            let Ok(manifest) = read(&run_dir, "manifest.json") else {
                continue;
            };
            let Some((_, max_allowed)) = self.auto_continue_trigger(&prepared, &state, &manifest)
            else {
                let no_auto_policy = manifest["native_cloud"]["retry_on_preempt"]
                    .as_u64()
                    .unwrap_or(0)
                    == 0
                    && manifest["native_cloud"]["max_continuations"]
                        .as_u64()
                        .unwrap_or(0)
                        == 0;
                let exchange_known = obs_state != "FAILED"
                    || self.exchange_saved(&prepared).ok().flatten().is_some();
                if no_auto_policy || exchange_known {
                    settle(name);
                }
                continue;
            };
            if max_allowed == 0 || attempt_num > max_allowed {
                settle(name);
                continue;
            }
            let Some(already_dispatched) = self.next_dispatched(b) else {
                continue;
            };
            if already_dispatched {
                settle(name);
            } else if let Some(action) = prepared.plan["action_id"].as_str() {
                out.insert(action.to_owned());
            }
        }
        Ok(out)
    }

    /// Automatically create, prepare and dispatch the next Attempt when an Attempt
    /// qualifies for preemption retry, walltime/SIGUSR1/exit-99 continuation, or
    /// stall-watchdog self-healing.
    pub fn maybe_auto_retry_preempted(
        &self,
        action: &str,
        now: &str,
        cancelled: &AtomicBool,
    ) -> cloud::Result<bool> {
        let Some(prepared) = self.automatic(action)? else {
            return Ok(false);
        };
        let b = &prepared.execution.binding;
        let attempt_num = common::number(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
        let Some(manifest) = self.run_manifest(b)? else {
            return Ok(false);
        };
        self.require_live(&b.project, &b.run_id)?;
        let Some(state) = self.outbox.optional_status(&prepared.execution.job)? else {
            return Ok(false);
        };
        let Some((trigger, max_allowed)) = self.auto_continue_trigger(&prepared, &state, &manifest)
        else {
            return Ok(false);
        };
        if max_allowed == 0 || attempt_num > max_allowed {
            return Ok(false);
        }
        let next = common::next(&b.attempt_id).map_err(why!(cloud::Error::evidence()))?;
        if self.current_attempt(&b.project, &b.run_id)? == b.attempt_id {
            let ckpts = self
                .checkpoints(&b.project, &b.run_id, &b.attempt_id, None)
                .ok();
            let latest_ckpt = ckpts
                .as_ref()
                .and_then(|v| v["checkpoints"].as_array())
                .and_then(|arr| arr.last())
                .and_then(|c| c["checkpoint_id"].as_str())
                .map(str::to_owned);
            let req = common::Request {
                confirmation: String::new(),
                resume_from: latest_ckpt
                    .as_ref()
                    .map(|cid| ml_exp_core::checkpoints::Reference {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                        checkpoint_id: cid.clone(),
                    }),
                restart_from: if latest_ckpt.is_none() {
                    Some(common::StartFrom {
                        run_id: b.run_id.clone(),
                        attempt_id: b.attempt_id.clone(),
                    })
                } else {
                    None
                },
                max_gpu_hours: prepared.approval.max_gpu_hours,
                reason: format!("automatic {trigger} continuation {attempt_num}/{max_allowed}"),
            };
            self.retry(action, req, now, cancelled)?;
        }
        if self.current_attempt(&b.project, &b.run_id)? != next {
            return Ok(false);
        }
        let (_, sent) = self.dispatch_next(
            (&b.project, &b.run_id),
            prepared.approval.clone(),
            &format!("auto-continue on {trigger}"),
            now,
            cancelled,
        )?;
        Ok(sent)
    }

    /// Actions of CANCELLED Attempts that were stopped by our own `--min-gpus` fallback
    /// controller and still need their scaled-down continuation Attempt dispatched.
    pub fn pending_gpu_fallbacks(&self) -> cloud::Result<BTreeSet<String>> {
        self.pending_after_marker(".gpu-fallback.json", |_, prepared| {
            self.next_dispatched(&prepared.execution.binding) == Some(false)
        })
    }
}

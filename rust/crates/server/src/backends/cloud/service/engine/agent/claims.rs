//! Heartbeats and job claims.
use super::*;

impl AgentBroker {
    pub fn heartbeat(
        &self,
        auth: &AuthorizedToken,
        req: HeartbeatRequest,
        expected_worker_sha256: Option<String>,
    ) -> cloud::Result<HeartbeatResponse> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let Some(sess) = guard.sessions.get_mut(&req.session_id) else {
            return Ok(HeartbeatResponse {
                ok: false,
                server_time: now_rfc,
                queued_matching_jobs: 0,
                cancel_job_ids: Vec::new(),
                drain_job_ids: Vec::new(),
                executor_draining: false,
                disconnect: true,
                upgrade_requested: false,
                target_worker_sha256: None,
            });
        };
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        if sess.force_disconnect {
            return Ok(HeartbeatResponse {
                ok: false,
                server_time: now_rfc,
                queued_matching_jobs: 0,
                cancel_job_ids: Vec::new(),
                drain_job_ids: Vec::new(),
                executor_draining: true,
                disconnect: true,
                upgrade_requested: false,
                target_worker_sha256: None,
            });
        }
        let draining_changed = sess.draining != req.draining;
        sess.last_heartbeat_unix = now_unix;
        sess.last_heartbeat_at = now_rfc.clone();
        sess.draining = req.draining || sess.upgrade_requested;
        sess.uptime_secs = req.uptime_secs;
        if !req.gpus.is_empty() {
            sess.gpu_heartbeats = req.gpus;
        }
        sess.disk_avail_bytes = req.disk_avail_bytes;
        let executor_id = sess.executor_id.clone();
        let emit_upgrade = sess.upgrade_requested && version(&sess.agent_version) >= REMOTE_UPGRADE;

        let executor = guard.executors.get(&executor_id);
        let executor_draining = executor.is_some_and(|e| e.draining);
        let lease_ttl = executor
            .map(|e| e.profile.lease_ttl_secs)
            .unwrap_or(agent::DEFAULT_LEASE_TTL_SECS);

        let mut jobs_dirty = false;
        let mut cancel_job_ids = Vec::new();
        // Adopt any valid active lease on this executor whose session_id rotated across
        // a reconnect, and ask the agent to cancel any lease that is terminal/cancelled/mismatched.
        for active in &req.active_leases {
            let valid = if let Some(j) = guard.jobs.get_mut(&active.job_id) {
                if !j.is_terminal()
                    && j.executor == executor_id
                    && j.lease_id.as_deref() == Some(active.lease_id.as_str())
                    && !j.cancel_requested
                {
                    if j.session_id.as_deref() != Some(req.session_id.as_str()) {
                        j.session_id = Some(req.session_id.clone());
                        j.updated_at = now_rfc.clone();
                        j.updated_unix = now_unix;
                        jobs_dirty = true;
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !valid && !cancel_job_ids.contains(&active.job_id) {
                cancel_job_ids.push(active.job_id.clone());
            }
        }

        let active_job_ids: std::collections::BTreeSet<&str> = req
            .active_leases
            .iter()
            .map(|a| a.job_id.as_str())
            .collect();
        let mut drain_job_ids = Vec::new();
        let mut queued_matching_jobs = 0usize;
        for job in guard.jobs.values_mut() {
            if job.executor != executor_id || job.is_terminal() {
                continue;
            }
            if job.provider_state == "QueuedForAgent" && !job.cancel_requested {
                queued_matching_jobs += 1;
            } else if job.session_id.as_deref() == Some(req.session_id.as_str()) {
                if job.cancel_requested {
                    if !cancel_job_ids.contains(&job.job_id) {
                        cancel_job_ids.push(job.job_id.clone());
                    }
                } else if job.drain_requested {
                    drain_job_ids.push(job.job_id.clone());
                }
                if active_job_ids.contains(job.job_id.as_str()) {
                    job.missing_since = None;
                } else if self.settle_missing_job(job, lease_ttl, &now_rfc, now_unix) {
                    jobs_dirty = true;
                }
            }
        }
        if jobs_dirty {
            let _ = self.save_jobs_locked(&mut guard);
        }
        if draining_changed || now_unix.saturating_sub(guard.sessions_saved_unix) >= 60 {
            let _ = self.save_sessions_locked(&mut guard, now_unix);
        }

        Ok(HeartbeatResponse {
            ok: true,
            server_time: now_rfc,
            queued_matching_jobs,
            cancel_job_ids,
            drain_job_ids,
            executor_draining,
            disconnect: false,
            upgrade_requested: emit_upgrade,
            target_worker_sha256: if emit_upgrade {
                expected_worker_sha256
            } else {
                None
            },
        })
    }

    pub fn session_executor(
        &self,
        auth: &AuthorizedToken,
        session_id: &str,
    ) -> cloud::Result<String> {
        let guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        let sess = guard
            .sessions
            .get(session_id)
            .ok_or_else(|| agent_err(404, "AGENT_SESSION_NOT_FOUND"))?;
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        Ok(sess.executor_id.clone())
    }

    pub fn try_claim(
        &self,
        auth: &AuthorizedToken,
        req: &ClaimRequest,
        resolve_package: impl Fn(&AgentJobRecord) -> cloud::Result<ClaimPackageInfo>,
    ) -> cloud::Result<Option<ClaimedJob>> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        if guard.stopping {
            return Ok(None);
        }
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let Some(sess) = guard.sessions.get_mut(&req.session_id) else {
            return Err(agent_err(404, "AGENT_SESSION_NOT_FOUND"));
        };
        if sess.token_id != auth.token_id {
            return Err(agent_err(403, "AGENT_SESSION_FORBIDDEN"));
        }
        if sess.force_disconnect {
            return Err(agent_err(409, "AGENT_SESSION_DISCONNECTED"));
        }
        sess.last_heartbeat_unix = now_unix;
        sess.last_heartbeat_at = now_rfc.clone();
        sess.disk_avail_bytes = req.disk_avail_bytes;
        if sess.draining || version(&sess.agent_version) < TRAINING {
            return Ok(None);
        }
        let executor_id = sess.executor_id.clone();
        let max_concurrent = sess.max_concurrent_jobs as usize;
        let shared_datasets = sess.shared_datasets.clone();

        if guard
            .executors
            .get(&executor_id)
            .is_some_and(|e| e.draining)
        {
            return Ok(None);
        }

        let active_on_session = guard
            .jobs
            .values()
            .filter(|j| {
                !j.is_terminal() && j.session_id.as_deref() == Some(req.session_id.as_str())
            })
            .count();
        if active_on_session >= max_concurrent {
            return Ok(None);
        }

        let mut candidates: Vec<AgentJobRecord> = guard
            .jobs
            .values()
            .filter(|j| j.queued_for(&executor_id))
            .cloned()
            .collect();
        candidates.sort_by(AgentJobRecord::queue_order);

        for cand in candidates {
            if cand.gpus as usize > req.free_gpu_indices.len() {
                continue;
            }
            if cand.cpus > req.free_cpus {
                continue;
            }
            // Allow 4 GiB slack for OS/kernel memory reporting (e.g. Colab reports 83.5 GiB).
            let need_mb = u64::from(cand.memory_gb).saturating_mul(1024);
            if need_mb > req.free_memory_mb.saturating_add(4096) {
                continue;
            }
            let Ok(pkg_info) = resolve_package(&cand) else {
                continue;
            };
            if !req.supported_runtimes.is_empty()
                && !req
                    .supported_runtimes
                    .iter()
                    .any(|r| r == &pkg_info.runtime_name)
            {
                continue;
            }
            let assigned: Vec<u32> = req
                .free_gpu_indices
                .iter()
                .take(cand.gpus as usize)
                .copied()
                .collect();
            let lease_id = format!("lease_{}", random_hex(16)?);

            let Some(job_mut) = guard.jobs.get_mut(&cand.job_id) else {
                continue;
            };
            job_mut.provider_state = "Claimed".into();
            job_mut.claimed_at = Some(now_rfc.clone());
            job_mut.reason = None;
            job_mut.session_id = Some(req.session_id.clone());
            job_mut.lease_id = Some(lease_id.clone());
            job_mut.assigned_gpu_indices = assigned.clone();
            job_mut.missing_since = None;
            job_mut.updated_at = now_rfc.clone();
            job_mut.updated_unix = now_unix;
            self.save_jobs_locked(&mut guard)?;

            let mut env_overrides = BTreeMap::new();
            env_overrides.insert("ML_EXP_EXECUTOR_KIND".into(), "agent".into());
            env_overrides.insert("ML_EXP_AGENT_EXECUTOR".into(), executor_id.clone());
            for ds in &shared_datasets {
                let key = format!(
                    "ML_EXP_SHARED_{}",
                    ds.name
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() {
                            c.to_ascii_uppercase()
                        } else {
                            '_'
                        })
                        .collect::<String>()
                );
                env_overrides.insert(key, ds.path.clone());
            }

            return Ok(Some(ClaimedJob {
                job_id: cand.job_id,
                lease_id,
                project: cand.project,
                run_id: cand.run_id,
                attempt_id: cand.attempt_id,
                runtime_name: pkg_info.runtime_name,
                assigned_gpu_indices: assigned,
                gpus: cand.gpus,
                cpus: cand.cpus,
                memory_gb: cand.memory_gb,
                max_time_seconds: cand.max_time_seconds,
                drain_grace_seconds: pkg_info.drain_grace_seconds,
                package_url: pkg_info.package_url,
                package_token: pkg_info.package_token,
                package_sha256: pkg_info.package_sha256,
                env_overrides,
            }));
        }

        Ok(None)
    }

    /// The newest worker version among the online agents of an executor.
    pub fn online_version(&self, executor: &str) -> Option<(u32, u32)> {
        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().ok()?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);
        guard
            .sessions
            .values()
            .filter(|s| s.executor_id == executor && !s.force_disconnect && !s.draining)
            .map(|s| version(&s.agent_version))
            .max()
    }

    pub fn exec_code_source(&self, exec_id: &str) -> Option<String> {
        let guard = self.state.lock().ok()?;
        guard
            .execs
            .get(exec_id)
            .and_then(|e| e.code_source_id.clone())
    }
}

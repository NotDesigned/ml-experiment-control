//! Register or resume an agent session.
use super::*;

const AGENT_RESTARTED_REASON: &str = "AGENT_RESTARTED";

impl AgentBroker {
    // ---- Agent Data Plane (`/api/agent/v1/*`) ----

    pub fn register(
        &self,
        auth: &AuthorizedToken,
        req: RegisterRequest,
        expected_worker_sha256: Option<String>,
        existing_non_agent_executor: impl Fn(&str) -> bool,
    ) -> cloud::Result<(RegisterResponse, Option<agent::Profile>)> {
        let resolved_executor = match (&auth.executor, &auth.executor_prefix) {
            (Some(bound), None) => {
                if req.executor_id == "auto" || req.executor_id == *bound {
                    bound.clone()
                } else {
                    return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
                }
            }
            (None, Some(prefix)) => {
                let candidate = if req.executor_id == "auto" {
                    let slug = req
                        .gpus
                        .first()
                        .map(|g| agent::gpu_model_slug(&g.name))
                        .unwrap_or_else(|| "cpu".into());
                    format!("{prefix}{slug}")
                } else {
                    req.executor_id.clone()
                };
                if !candidate.starts_with(prefix)
                    || ml_exp_core::identity::validate_id(&candidate).is_err()
                {
                    return Err(agent_err(403, "AGENT_SCOPE_MISMATCH"));
                }
                candidate
            }
            _ => return Err(agent_err(401, "AGENT_AUTH_REQUIRED")),
        };

        let (now_unix, now_rfc) = now_utc();
        let mut guard = self.state.lock().map_err(|_| cloud::Error::evidence())?;
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let mut newly_created = None;
        if !guard.executors.contains_key(&resolved_executor) {
            if existing_non_agent_executor(&resolved_executor) {
                return Err(agent_err(409, "EXECUTOR_ALREADY_EXISTS"));
            }
            let profile = auth.template.to_profile(&resolved_executor)?;
            guard.executors.insert(
                resolved_executor.clone(),
                SavedAgentExecutor {
                    profile: profile.clone(),
                    draining: false,
                    known_runtime_names: vec!["host".into()],
                    known_shared_datasets: Vec::new(),
                    created_at: now_rfc.clone(),
                },
            );
            self.save_executors_locked(&guard)?;
            newly_created = Some(profile);
        }

        let saved_exec = guard
            .executors
            .get(&resolved_executor)
            .ok_or_else(cloud::Error::configuration)?
            .clone();
        let profile = &saved_exec.profile;

        if req.work_root != profile.work_root {
            return Err(agent_err(422, "AGENT_WORK_ROOT_MISMATCH"));
        }
        if let Some(required_model) = &profile.require_gpu_model {
            if req.gpus.is_empty()
                || !req
                    .gpus
                    .iter()
                    .any(|g| agent::gpu_matches_requirement(&g.name, required_model))
            {
                return Err(agent_err(409, "AGENT_GPU_MODEL_MISMATCH"));
            }
        }

        // Enforce pool size (`max_sessions`) before mutating sessions or jobs:
        let same_host_ids: Vec<String> = guard
            .sessions
            .values()
            .filter(|s| s.executor_id == resolved_executor && s.hostname == req.hostname)
            .map(|s| s.session_id.clone())
            .collect();
        let other_active_sids: Vec<String> = guard
            .sessions
            .values()
            .filter(|s| {
                s.executor_id == resolved_executor
                    && !s.force_disconnect
                    && !same_host_ids.contains(&s.session_id)
            })
            .map(|s| s.session_id.clone())
            .collect();
        let victim_to_remove = if other_active_sids.len() >= profile.max_sessions as usize {
            if profile.max_sessions == 1 {
                let idle_victim = other_active_sids
                    .iter()
                    .find(|sid| {
                        !guard.jobs.values().any(|j| {
                            !j.is_terminal() && j.session_id.as_deref() == Some(sid.as_str())
                        })
                    })
                    .cloned();
                match idle_victim {
                    Some(v) => Some(v),
                    None => return Err(agent_err(409, "AGENT_POOL_FULL")),
                }
            } else {
                return Err(agent_err(409, "AGENT_POOL_FULL"));
            }
        } else {
            None
        };
        if let Some(victim) = victim_to_remove {
            guard.sessions.remove(&victim);
        }

        let session_id = format!("sess_{}", random_hex(16)?);

        // Adopt any live leases carried over by an agent re-registering with active children.
        let mut jobs_dirty = false;
        for active in &req.active_leases {
            if !active.pid_alive {
                continue;
            }
            if let Some(job) = guard.jobs.get_mut(&active.job_id) {
                if !job.is_terminal()
                    && job.executor == resolved_executor
                    && job.lease_id.as_deref() == Some(active.lease_id.as_str())
                    && !job.cancel_requested
                {
                    job.session_id = Some(session_id.clone());
                    job.updated_at = now_rfc.clone();
                    job.updated_unix = now_unix;
                    jobs_dirty = true;
                }
            }
        }

        // Replace any prior session from the exact same hostname, reconciling any remaining
        // non-adopted jobs against finished worker receipts before falling back to Preempted.
        for old_sid in same_host_ids {
            guard.sessions.remove(&old_sid);
            for job in guard.jobs.values_mut() {
                if !job.is_terminal() && job.session_id.as_deref() == Some(old_sid.as_str()) {
                    if let Some((prov_state, code, reason)) = self.worker_terminal_receipt(job) {
                        job.provider_state = prov_state.into();
                        job.exit_code = code;
                        job.reason = reason;
                        job.worker_receipt_delivered = true;
                    } else {
                        job.provider_state = "Preempted".into();
                        job.reason = Some(AGENT_RESTARTED_REASON.into());
                    }
                    job.updated_at = now_rfc.clone();
                    job.updated_unix = now_unix;
                    jobs_dirty = true;
                }
            }
        }

        // Record any newly advertised runtime names on the executor so they remain resolvable.
        let mut runtimes = req.runtimes;
        if runtimes.is_empty() {
            runtimes.push(AgentRuntimeSpec {
                name: "host".into(),
                python: "python3".into(),
                python_version: None,
                torch_version: None,
                cuda_version: None,
                default: true,
            });
        }
        if let Some(ex_mut) = guard.executors.get_mut(&resolved_executor) {
            let mut meta_changed = false;
            for rt in &runtimes {
                if !ex_mut.known_runtime_names.contains(&rt.name) {
                    ex_mut.known_runtime_names.push(rt.name.clone());
                    meta_changed = true;
                }
            }
            for ds in &req.shared_datasets {
                if let Some(existing) = ex_mut
                    .known_shared_datasets
                    .iter_mut()
                    .find(|x| x.name == ds.name)
                {
                    if *existing != *ds {
                        *existing = ds.clone();
                        meta_changed = true;
                    }
                } else {
                    ex_mut.known_shared_datasets.push(ds.clone());
                    meta_changed = true;
                }
            }
            if meta_changed {
                let _ = self.save_executors_locked(&guard);
            }
        }

        let initial_heartbeats: Vec<GpuHeartbeat> = req
            .gpus
            .iter()
            .map(|g| GpuHeartbeat {
                index: g.index,
                memory_used_mb: g.memory_total_mb.saturating_sub(g.memory_free_mb),
                memory_free_mb: g.memory_free_mb,
                utilization_pct: Some(0),
                external_busy: false,
                leased_by_job_id: None,
            })
            .collect();
        let secs_until = req
            .session_deadline_unix
            .map(|d| d.saturating_sub(now_unix).max(0) as u64);
        let supports_exec = version_supports_exec(&req.agent_version);
        guard.sessions.insert(
            session_id.clone(),
            LiveSession {
                session_id: session_id.clone(),
                executor_id: resolved_executor.clone(),
                token_id: auth.token_id.clone(),
                hostname: req.hostname,
                agent_version: req.agent_version,
                worker_sha256: req.worker_sha256,
                work_root: req.work_root,
                ephemeral: req.ephemeral,
                max_concurrent_jobs: req.max_concurrent_jobs.max(1),
                gpus: req.gpus,
                gpu_heartbeats: initial_heartbeats,
                cpu_count: req.cpu_count,
                memory_total_mb: req.memory_total_mb,
                disk_total_bytes: req.disk_total_bytes,
                disk_avail_bytes: req.disk_avail_bytes,
                runtimes,
                shared_datasets: req.shared_datasets,
                session_deadline_unix: req.session_deadline_unix,
                labels: req.labels,
                registered_at: now_rfc.clone(),
                last_heartbeat_at: now_rfc,
                last_heartbeat_unix: now_unix,
                draining: false,
                uptime_secs: 0,
                seconds_until_deadline: secs_until,
                force_disconnect: false,
                supports_exec,
                upgrade_requested: false,
            },
        );
        let _ = self.save_sessions_locked(&mut guard, now_unix);
        if jobs_dirty {
            self.save_jobs_locked(&mut guard)?;
        }

        let resp = RegisterResponse {
            session_id,
            executor_id: resolved_executor,
            heartbeat_interval_secs: DEFAULT_HEARTBEAT_INTERVAL_SECS,
            lease_ttl_secs: profile.lease_ttl_secs,
            expected_worker_sha256,
            work_root: profile.work_root.clone(),
            draining: saved_exec.draining,
        };
        Ok((resp, newly_created))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_host_reregister_marks_unadopted_jobs_and_preserves_terminal_jobs() {
        let root = tempfile::tempdir().unwrap();
        let broker = AgentBroker::open(root.path()).unwrap();
        let profile = agent::Profile {
            executor: "local-synthetic".into(),
            work_root: "/synthetic/work".into(),
            max_gpus: 1,
            max_cpus: 1,
            max_memory_gb: 1,
            max_walltime_seconds: 60,
            ephemeral: false,
            require_gpu_model: None,
            max_sessions: 2,
            lease_ttl_secs: agent::DEFAULT_LEASE_TTL_SECS,
        };
        broker.ensure_static_executor(&profile).unwrap();

        let (now, stamp) = now_utc();
        let old_session: LiveSession = serde_json::from_value(json!({
            "session_id":"old-session","executor_id":"local-synthetic","token_id":"token",
            "hostname":"synthetic-host","agent_version":"0.40.0",
            "worker_sha256":"worker","work_root":"/synthetic/work",
            "registered_at":stamp,"last_heartbeat_at":stamp,"last_heartbeat_unix":now
        }))
        .unwrap();
        let running: AgentJobRecord = serde_json::from_value(json!({
            "job_id":"running-job","executor":"local-synthetic","project":"synthetic-project",
            "run_id":"synthetic-run","attempt_id":"attempt-001","submission_token":"fixture",
            "gpus":1,"cpus":1,"memory_gb":1,"max_time_seconds":60,"priority":1,
            "provider_state":"Running","enqueued_at":stamp,"updated_at":stamp,
            "updated_unix":now,"session_id":"old-session","lease_id":"lease-001"
        }))
        .unwrap();
        let finished: AgentJobRecord = serde_json::from_value(json!({
            "job_id":"finished-job","executor":"local-synthetic","project":"synthetic-project",
            "run_id":"synthetic-run","attempt_id":"attempt-002","submission_token":"fixture",
            "gpus":1,"cpus":1,"memory_gb":1,"max_time_seconds":60,"priority":1,
            "provider_state":"Succeeded","enqueued_at":stamp,"updated_at":stamp,
            "updated_unix":now,"session_id":"old-session","exit_code":0,
            "reason":"worker receipt","worker_receipt_delivered":true
        }))
        .unwrap();
        {
            let mut state = broker.state.lock().unwrap();
            state
                .sessions
                .insert(old_session.session_id.clone(), old_session);
            state.jobs.insert(running.job_id.clone(), running);
            state.jobs.insert(finished.job_id.clone(), finished);
        }

        let auth = AuthorizedToken {
            token_id: "token".into(),
            executor: Some("local-synthetic".into()),
            executor_prefix: None,
            template: AgentExecutorTemplate {
                work_root: "/synthetic/work".into(),
                max_gpus: 1,
                max_cpus: 1,
                max_memory_gb: 1,
                max_walltime_seconds: 60,
                ephemeral: false,
                require_gpu_model: None,
                max_sessions: 2,
                lease_ttl_secs: agent::DEFAULT_LEASE_TTL_SECS,
            },
        };
        let request = RegisterRequest {
            executor_id: "local-synthetic".into(),
            hostname: "synthetic-host".into(),
            agent_version: "0.41.0".into(),
            worker_sha256: "worker".into(),
            work_root: "/synthetic/work".into(),
            ephemeral: false,
            max_concurrent_jobs: 1,
            gpus: Vec::new(),
            cpu_count: 1,
            memory_total_mb: 1024,
            disk_total_bytes: 4096,
            disk_avail_bytes: 2048,
            runtimes: Vec::new(),
            shared_datasets: Vec::new(),
            session_deadline_unix: None,
            labels: BTreeMap::new(),
            active_leases: Vec::new(),
        };

        broker.register(&auth, request, None, |_| false).unwrap();

        let state = broker.state.lock().unwrap();
        assert!(!state.sessions.contains_key("old-session"));
        assert_eq!(state.sessions.len(), 1);
        let restarted = &state.jobs["running-job"];
        assert_eq!(restarted.provider_state, "Preempted");
        assert_eq!(restarted.reason.as_deref(), Some(AGENT_RESTARTED_REASON));
        assert!(!restarted.worker_receipt_delivered);
        let preserved = &state.jobs["finished-job"];
        assert_eq!(preserved.provider_state, "Succeeded");
        assert_eq!(preserved.reason.as_deref(), Some("worker receipt"));
        assert!(preserved.worker_receipt_delivered);
    }
}

//! Executor snapshots and agent lists.
use super::*;

impl AgentBroker {
    // ---- Capacity, Catalogue & Admin Views ----

    pub fn executor_snapshot(&self, executor: &str) -> ExecutorSnapshot {
        let (now_unix, now_rfc) = now_utc();
        let Ok(mut guard) = self.state.lock() else {
            return ExecutorSnapshot {
                claim_blocker: None,
                online: false,
                draining: false,
                session_count: 0,
                total_gpus: 0,
                free_gpus: 0,
                allocated_gpus: 0,
                external_busy_gpus: 0,
                total_cpus: 0,
                total_memory_gb: 0,
                disk_avail_bytes: None,
                disk_total_bytes: None,
                last_heartbeat_at: None,
                min_seconds_until_deadline: None,
                gpu_models: Vec::new(),
                runtimes: Vec::new(),
                shared_datasets: Vec::new(),
                queued_jobs: 0,
                running_jobs: 0,
                sessions_view: Vec::new(),
                autoscale_ready: false,
                provisioner: None,
            };
        };
        self.reap_expired_locked(&mut guard, now_unix, &now_rfc);

        let draining = guard.executors.get(executor).is_some_and(|e| e.draining);
        let known_rt_names = guard
            .executors
            .get(executor)
            .map(|e| e.known_runtime_names.clone())
            .unwrap_or_else(|| vec!["host".into()]);
        let known_shared_ds = guard
            .executors
            .get(executor)
            .map(|e| e.known_shared_datasets.clone())
            .unwrap_or_default();
        let sessions: Vec<&LiveSession> = guard
            .sessions
            .values()
            .filter(|s| s.executor_id == executor && !s.force_disconnect)
            .collect();

        let mut total_gpus = 0u64;
        let mut free_gpus = 0u64;
        let mut allocated_gpus = 0u64;
        let mut external_busy_gpus = 0u64;
        let mut total_cpus = 0u64;
        let mut total_mem_mb = 0u64;
        let mut disk_avail: Option<u64> = None;
        let mut disk_total: Option<u64> = None;
        let mut latest_hb: Option<String> = None;
        let mut min_deadline: Option<u64> = None;
        let mut gpu_models = Vec::new();
        let mut runtimes: Vec<AgentRuntimeSpec> = Vec::new();
        let mut shared_datasets: Vec<SharedDataset> = Vec::new();
        let mut sessions_view = Vec::new();

        for s in &sessions {
            total_gpus += s.gpus.len() as u64;
            if !s.draining {
                free_gpus += s.free_gpu_count();
            }
            allocated_gpus += s.leased_gpu_count();
            external_busy_gpus += s.external_busy_gpu_count();
            total_cpus += u64::from(s.cpu_count);
            total_mem_mb += s.memory_total_mb;
            disk_avail =
                Some(disk_avail.map_or(s.disk_avail_bytes, |cur| cur.max(s.disk_avail_bytes)));
            disk_total =
                Some(disk_total.map_or(s.disk_total_bytes, |cur| cur.max(s.disk_total_bytes)));
            if latest_hb
                .as_deref()
                .is_none_or(|prev| s.last_heartbeat_at.as_str() > prev)
            {
                latest_hb = Some(s.last_heartbeat_at.clone());
            }
            let remaining = s
                .session_deadline_unix
                .map(|d| d.saturating_sub(now_unix).max(0) as u64);
            if let Some(rem) = remaining {
                min_deadline = Some(min_deadline.map_or(rem, |cur| cur.min(rem)));
            }
            for g in &s.gpus {
                if !gpu_models.contains(&g.name) {
                    gpu_models.push(g.name.clone());
                }
            }
            for rt in &s.runtimes {
                if !runtimes.iter().any(|x| x.name == rt.name) {
                    runtimes.push(rt.clone());
                }
            }
            for ds in &s.shared_datasets {
                if !shared_datasets.iter().any(|x| x.name == ds.name) {
                    shared_datasets.push(ds.clone());
                }
            }
            let active_jobs: Vec<String> = guard
                .jobs
                .values()
                .filter(|j| {
                    !j.is_terminal() && j.session_id.as_deref() == Some(s.session_id.as_str())
                })
                .map(|j| format!("{}/{}", j.project, j.run_id))
                .collect();
            sessions_view.push(json!({
                "session_id": s.session_id,
                "hostname": s.hostname,
                "agent_version": s.agent_version,
                "sdk_ready": !s.draining && !s.force_disconnect && version(&s.agent_version) >= TRAINING,
                "worker_sha256": s.worker_sha256,
                "work_root": s.work_root,
                "ephemeral": s.ephemeral,
                "draining": s.draining,
                "gpus": s.gpus,
                "gpu_heartbeats": s.gpu_heartbeats,
                "free_gpus": s.free_gpu_count(),
                "external_busy_gpus": s.external_busy_gpu_count(),
                "cpu_count": s.cpu_count,
                "memory_total_mb": s.memory_total_mb,
                "disk_avail_bytes": s.disk_avail_bytes,
                "disk_total_bytes": s.disk_total_bytes,
                "registered_at": s.registered_at,
                "last_heartbeat_at": s.last_heartbeat_at,
                "uptime_secs": s.uptime_secs,
                "seconds_until_deadline": remaining,
                "active_jobs": active_jobs,
                "labels": s.labels,
            }));
        }

        // Always advertise known prebuilt runtimes (including default "host") even while offline.
        for name in known_rt_names {
            if !runtimes.iter().any(|r| r.name == name) {
                runtimes.push(AgentRuntimeSpec {
                    default: name == "host",
                    name,
                    python: "python3".into(),
                    python_version: None,
                    torch_version: None,
                    cuda_version: None,
                });
            }
        }
        if !runtimes.iter().any(|r| r.default) {
            if let Some(first) = runtimes.first_mut() {
                first.default = true;
            }
        }
        for ds in known_shared_ds {
            if !shared_datasets.iter().any(|x| x.name == ds.name) {
                shared_datasets.push(ds);
            }
        }

        let mut queued_jobs = 0usize;
        let mut running_jobs = 0usize;
        for j in guard.jobs.values() {
            if j.executor != executor || j.is_terminal() {
                continue;
            }
            if j.provider_state == "QueuedForAgent" {
                queued_jobs += 1;
            } else {
                running_jobs += 1;
            }
        }

        let provisioner = guard
            .provisioners
            .get(executor)
            .filter(|p| p.expires_unix > now_unix)
            .map(|p| {
                json!({
                    "provider": p.provider,
                    "balance_cu": p.balance_cu,
                    "usage_rate_hr": p.usage_rate_hr,
                    "balance_usd": p.balance_usd,
                    "price_per_hr_usd": p.price_per_hr_usd,
                    "active_vms": p.active_vms,
                    "max_vms": p.max_vms,
                    "updated_at": p.updated_at,
                })
            });
        let autoscale_ready = provisioner.is_some();

        ExecutorSnapshot {
            online: !sessions.is_empty(),
            claim_blocker: guard.claim_blocker(executor).map(|(_, reason)| reason),
            draining,
            session_count: sessions.len(),
            total_gpus,
            free_gpus,
            allocated_gpus,
            external_busy_gpus,
            total_cpus,
            total_memory_gb: total_mem_mb / 1024,
            disk_avail_bytes: disk_avail,
            disk_total_bytes: disk_total,
            last_heartbeat_at: latest_hb,
            min_seconds_until_deadline: min_deadline,
            gpu_models,
            runtimes,
            shared_datasets,
            queued_jobs,
            running_jobs,
            sessions_view,
            autoscale_ready,
            provisioner,
        }
    }

    pub fn resolve_runtime(
        &self,
        executor: &str,
        runtime_id: &str,
        worker_sha256: Option<&str>,
    ) -> Option<ml_exp_core::cloud::run::Runtime> {
        let snap = self.executor_snapshot(executor);
        for rt in &snap.runtimes {
            if let Ok(built) =
                agent::prebuilt_runtime(executor, &rt.name, worker_sha256, rt.default)
            {
                if built.runtime_id == runtime_id {
                    return Some(built);
                }
            }
        }
        // Fallback: always accept canonical "host" runtime for any agent executor.
        if let Ok(host) = agent::prebuilt_runtime(executor, "host", worker_sha256, true) {
            if host.runtime_id == runtime_id {
                return Some(host);
            }
        }
        None
    }

    pub fn prebuilt_runtimes(
        &self,
        executor: &str,
        worker_sha256: Option<&str>,
    ) -> Vec<ml_exp_core::cloud::run::Runtime> {
        let snap = self.executor_snapshot(executor);
        let mut out = Vec::new();
        for rt in &snap.runtimes {
            if let Ok(built) =
                agent::prebuilt_runtime(executor, &rt.name, worker_sha256, rt.default)
            {
                out.push(built);
            }
        }
        if out.is_empty() {
            if let Ok(host) = agent::prebuilt_runtime(executor, "host", worker_sha256, true) {
                out.push(host);
            }
        }
        out
    }

    /// The jobs that wait for a machine of this executor, in claim order, and what each needs.
    fn queue_view(&self, executor: &str) -> Vec<Value> {
        let Ok(guard) = self.state.lock() else {
            return Vec::new();
        };
        let mut jobs: Vec<&AgentJobRecord> = guard
            .jobs
            .values()
            .filter(|job| job.queued_for(executor))
            .collect();
        jobs.sort_by(|a, b| a.queue_order(b));
        jobs.iter()
            .map(|job| {
                json!({
                    "job_id": job.job_id,
                    "run": format!("{}/{}", job.project, job.run_id),
                    "gpus": job.gpus,
                    "cpus": job.cpus,
                    "memory_gb": job.memory_gb,
                })
            })
            .collect()
    }

    pub fn list_agents_view(&self) -> Value {
        let executors: Vec<SavedAgentExecutor> = self.saved_executors();
        let mut items = Vec::with_capacity(executors.len());
        for saved in executors {
            let ex = &saved.profile.executor;
            let snap = self.executor_snapshot(ex);
            items.push(json!({
                "executor_id": ex,
                "hidden_by_default": snap.idle_offline(),
                "online": snap.online,
                "draining": snap.draining,
                "ephemeral": saved.profile.ephemeral,
                "work_root": saved.profile.work_root,
                "require_gpu_model": saved.profile.require_gpu_model,
                "max_sessions": saved.profile.max_sessions,
                "session_count": snap.session_count,
                "total_gpus": snap.total_gpus,
                "free_gpus": snap.free_gpus,
                "allocated_gpus": snap.allocated_gpus,
                "external_busy_gpus": snap.external_busy_gpus,
                "gpu_models": snap.gpu_models,
                "disk_avail_bytes": snap.disk_avail_bytes,
                "disk_total_bytes": snap.disk_total_bytes,
                "min_seconds_until_deadline": snap.min_seconds_until_deadline,
                "queued_jobs": snap.queued_jobs,
                "queue": self.queue_view(ex),
                "running_jobs": snap.running_jobs,
                "last_heartbeat_at": snap.last_heartbeat_at,
                "autoscale_ready": snap.autoscale_ready,
                "provisioner": snap.provisioner,
                "sessions": snap.sessions_view,
                "created_at": saved.created_at,
            }));
        }
        json!({ "agents": items })
    }
}

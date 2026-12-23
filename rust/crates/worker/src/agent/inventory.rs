//! What this machine offers: its registration and its free resources.
use super::*;

/// Refuse to serve jobs on another accelerator than the operator asked for.
pub(super) fn check_gpu_model(
    config: &AgentConfig,
    initial_gpus: &[GpuSample],
) -> Result<(), String> {
    if let Some(req_model) = &config.require_gpu_model {
        if initial_gpus.is_empty()
            || !initial_gpus
                .iter()
                .any(|g| agent::gpu_matches_requirement(&g.name, req_model))
        {
            let found: Vec<String> = initial_gpus.iter().map(|g| g.name.clone()).collect();
            return Err(format!(
                "GPU model guard failed: required '{req_model}', found {:?}",
                found
            ));
        }
    }
    Ok(())
}

/// Everything about this machine that stays the same between registrations.
pub(super) struct Registration<'a> {
    pub(super) config: &'a AgentConfig,
    pub(super) server: &'a str,
    pub(super) hostname: String,
    pub(super) worker_sha256: String,
    pub(super) work_root: &'a Path,
    pub(super) max_concurrent: u32,
    pub(super) cpu_count: u32,
    pub(super) runtimes: Vec<AgentRuntimeSpec>,
    pub(super) session_deadline_unix: Option<i64>,
    pub(super) labels: BTreeMap<String, String>,
}

impl Registration<'_> {
    pub(super) fn send(
        &self,
        client: &reqwest::blocking::Client,
        active_leases: Vec<ActiveLeaseReport>,
    ) -> Result<RegisterResponse, ApiError> {
        let gpus_now = probe_accelerators(
            self.config.allow_gpus.as_ref(),
            self.config.tpu_model.as_deref(),
        );
        let (mem_total_mb, _) = probe_meminfo_mb();
        let (disk_total_bytes, disk_avail_bytes) = probe_disk_bytes(self.work_root);
        let req = RegisterRequest {
            executor_id: self.config.executor.clone(),
            hostname: self.hostname.clone(),
            agent_version: env!("CARGO_PKG_VERSION").into(),
            worker_sha256: self.worker_sha256.clone(),
            work_root: self.work_root.to_string_lossy().into_owned(),
            ephemeral: self.config.ephemeral,
            max_concurrent_jobs: self.max_concurrent,
            gpus: gpus_now
                .into_iter()
                .map(|g| GpuInventory {
                    index: g.index,
                    uuid: g.uuid,
                    name: g.name,
                    memory_total_mb: g.memory_total_mb,
                    memory_free_mb: g.memory_free_mb,
                })
                .collect(),
            cpu_count: self.cpu_count,
            memory_total_mb: mem_total_mb,
            disk_total_bytes,
            disk_avail_bytes,
            runtimes: self.runtimes.clone(),
            shared_datasets: self.config.shared_datasets.clone(),
            session_deadline_unix: self.session_deadline_unix,
            labels: self.labels.clone(),
            active_leases,
        };
        let url = format!("{}/api/agent/v1/register", self.server);
        post_json::<_, RegisterResponse>(client, &url, &self.config.token, &req)?
            .ok_or_else(|| ApiError::Transport("empty register response".into()))
    }
}

/// GPUs or TPUs, CPUs, memory and disk that no job uses.
pub(super) struct Free {
    pub(super) gpu_indices: Vec<u32>,
    pub(super) cpus: u32,
    pub(super) memory_mb: u64,
    pub(super) disk_bytes: u64,
}

impl Free {
    /// None after another thread panicked while it held the shared state.
    pub(super) fn now(
        config: &AgentConfig,
        shared: &Mutex<SharedState>,
        work_root: &Path,
        cpu_count: u32,
        at_job_capacity: bool,
    ) -> Option<Self> {
        let gpu_samples =
            probe_accelerators(config.allow_gpus.as_ref(), config.tpu_model.as_deref());
        let (leased_gpus, leased_cpus, leased_mem_mb) = {
            let st = shared.lock().ok()?;
            let mut lg = BTreeSet::new();
            let mut lc = 0u32;
            let mut lm = 0u64;
            for r in st.running.values() {
                for &idx in &r.assigned_gpus {
                    lg.insert(idx);
                }
                lc = lc.saturating_add(r.cpus);
                lm = lm.saturating_add(u64::from(r.memory_gb).saturating_mul(1024));
            }
            (lg, lc, lm)
        };
        let free_gpu_indices: Vec<u32> = if at_job_capacity {
            Vec::new()
        } else {
            gpu_samples
                .iter()
                .filter(|g| {
                    !leased_gpus.contains(&g.index)
                        && !gpu_is_externally_busy(
                            g,
                            config.external_vram_threshold_mb,
                            config.min_free_vram_mb,
                        )
                })
                .map(|g| g.index)
                .collect()
        };
        let (mem_total_mb, _) = probe_meminfo_mb();
        let free_cpus = if at_job_capacity {
            0
        } else {
            cpu_count.saturating_sub(leased_cpus)
        };
        let free_memory_mb = if at_job_capacity {
            0
        } else {
            mem_total_mb.saturating_sub(leased_mem_mb)
        };
        let (_, disk_avail_bytes) = probe_disk_bytes(work_root);

        Some(Self {
            gpu_indices: free_gpu_indices,
            cpus: free_cpus,
            memory_mb: free_memory_mb,
            disk_bytes: disk_avail_bytes,
        })
    }
}

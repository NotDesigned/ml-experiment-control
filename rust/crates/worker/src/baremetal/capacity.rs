//! The capacity of this host.
use super::*;

/// Query live Ascend NPU & lease capacity snapshot for `GET /api/backends/{executor}/capacity`.
pub fn capacity(cfg: &DriverConfig, cancelled: &AtomicBool) -> io::Result<Value> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    if reconcile_leases(cfg, &mut state, cancelled) {
        write_state(&dir, &state)?;
    }
    let inventory = query_npu_smi(cfg, cancelled)?;
    let active_jobs: BTreeSet<String> = state.leases.values().cloned().collect();
    let mut allocated_cpus = 0u64;
    let mut allocated_memory_bytes = 0u64;
    for job_id in &active_jobs {
        if let Some(job) = state.jobs.get(job_id) {
            allocated_cpus = allocated_cpus.saturating_add(u64::from(job.cpus));
            allocated_memory_bytes = allocated_memory_bytes.saturating_add(
                u64::from(job.memory_gb.unwrap_or(0)).saturating_mul(1024 * 1024 * 1024),
            );
        }
    }
    let host = HostResources {
        node_name: cfg.node_name.clone(),
        total_cpus: read_host_cpus(),
        allocated_cpus,
        total_memory_bytes: read_host_memory_bytes(),
        allocated_memory_bytes,
    };
    build_capacity_document(
        &host,
        &inventory,
        cfg.allowed_npu_ids.as_deref(),
        &state.leases,
        cfg.hbm_busy_threshold_mb,
    )
    .map_err(|e| io::Error::other(e.to_string()))
}

//! The capacity document of one bare-metal host.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostResources {
    pub node_name: String,
    pub total_cpus: u64,
    pub allocated_cpus: u64,
    pub total_memory_bytes: u64,
    pub allocated_memory_bytes: u64,
}

/// Build a standard `AllocationSnapshot` + Ascend-specific device details for
/// `GET /api/backends/{executor}/capacity`.
pub fn build_capacity_document(
    host: &HostResources,
    inventory: &NpuInventory,
    allowed_ids: Option<&[u32]>,
    leased_by_npu: &BTreeMap<u32, String>,
    hbm_busy_threshold_mb: u64,
) -> Result<Value, Error> {
    if !component(&host.node_name) || !printable(&host.node_name, 128) {
        return Err(Error::Configuration("node_name"));
    }
    let allowed: Option<BTreeSet<u32>> = allowed_ids.map(|ids| ids.iter().copied().collect());
    let mut total_npus = 0u64;
    let mut allocated_npus = 0u64;
    let mut healthy_total = 0u64;
    let mut free_npu_ids = Vec::new();
    let mut device_views = Vec::new();

    for dev in &inventory.devices {
        if allowed
            .as_ref()
            .is_some_and(|set| !set.contains(&dev.npu_id))
        {
            continue;
        }
        total_npus += 1;
        let lease_job = leased_by_npu.get(&dev.npu_id);
        let healthy = dev.is_healthy();
        if healthy {
            healthy_total += 1;
        }
        let external_busy = lease_job.is_none() && dev.is_externally_busy(hbm_busy_threshold_mb);
        let busy = !healthy || lease_job.is_some() || external_busy;
        if busy {
            allocated_npus += 1;
        } else {
            free_npu_ids.push(dev.npu_id);
        }
        let owner = if !healthy {
            "unhealthy"
        } else if lease_job.is_some() {
            "ml-exp"
        } else if external_busy {
            "external"
        } else {
            "free"
        };
        device_views.push(json!({
            "npu_id": dev.npu_id,
            "name": dev.name,
            "health": dev.health,
            "temp_c": dev.temp_c,
            "power_w": dev.power_w_tenths.map(|t| f64::from(t) / 10.0),
            "aicore_util_pct": dev.aicore_util_pct,
            "hbm_used_mb": dev.hbm_used_mb,
            "hbm_total_mb": dev.hbm_total_mb,
            "process_count": dev.processes.len(),
            "busy": busy,
            "owner": owner,
            "job_id": lease_job,
        }));
    }

    if total_npus == 0 {
        return Err(Error::Evidence("no allowed Ascend NPU devices observed"));
    }

    let alloc_cpus = host.allocated_cpus.min(host.total_cpus);
    let alloc_mem = host.allocated_memory_bytes.min(host.total_memory_bytes);
    let state = if healthy_total == 0 {
        "DOWN"
    } else if allocated_npus == 0 {
        "IDLE"
    } else if allocated_npus >= total_npus {
        "ALLOCATED"
    } else {
        "MIXED"
    };

    let node_resources = AllocationResources {
        gpus: ResourceCount {
            total: total_npus,
            allocated: allocated_npus,
            unallocated: total_npus - allocated_npus,
        },
        cpus: ResourceCount {
            total: host.total_cpus,
            allocated: alloc_cpus,
            unallocated: host.total_cpus - alloc_cpus,
        },
        memory_bytes: ResourceCount {
            total: host.total_memory_bytes,
            allocated: alloc_mem,
            unallocated: host.total_memory_bytes - alloc_mem,
        },
    };
    let snapshot = AllocationSnapshot {
        resources: node_resources.clone(),
        nodes: vec![AllocationNode {
            reserved_cpus: None,
            node: host.node_name.clone(),
            state: state.into(),
            resources: node_resources,
        }],
        pending_queue_entries: 0,
    };

    let mut doc = json!(snapshot);
    doc["source"] = json!("baremetal");
    doc["scope"] = json!("node");
    doc["accelerator"] = json!("npu");
    doc["device_model"] = json!(
        inventory
            .devices
            .first()
            .map(|d| d.name.as_str())
            .unwrap_or("Ascend")
    );
    doc["queue_summary"] = summarize_allocation(&snapshot);
    doc["ascend"] = json!({
        "free_npu_ids": free_npu_ids,
        "devices": device_views,
    });
    Ok(doc)
}

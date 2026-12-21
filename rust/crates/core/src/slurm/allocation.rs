use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{Error, component, printable};

pub const ALLOCATION_QUEUE_MARKER: &str = "\nML_EXPD_QUEUE\n";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceCount {
    pub total: u64,
    pub allocated: u64,
    pub unallocated: u64,
}
impl ResourceCount {
    fn new(total: u64, allocated: u64) -> Result<Self, Error> {
        let unallocated = total
            .checked_sub(allocated)
            .ok_or(Error::Evidence("allocation exceeds total"))?;
        Ok(Self {
            total,
            allocated,
            unallocated,
        })
    }
    fn add(&mut self, other: &Self) -> Result<(), Error> {
        self.total = self
            .total
            .checked_add(other.total)
            .ok_or(Error::Evidence("allocation overflow"))?;
        self.allocated = self
            .allocated
            .checked_add(other.allocated)
            .ok_or(Error::Evidence("allocation overflow"))?;
        self.unallocated = self
            .unallocated
            .checked_add(other.unallocated)
            .ok_or(Error::Evidence("allocation overflow"))?;
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationResources {
    pub gpus: ResourceCount,
    pub cpus: ResourceCount,
    pub memory_bytes: ResourceCount,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationNode {
    /// Only set for a confirmed partial CPU-only reservation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserved_cpus: Option<u64>,
    pub node: String,
    pub state: String,
    pub resources: AllocationResources,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationSnapshot {
    pub resources: AllocationResources,
    pub nodes: Vec<AllocationNode>,
    /// Counts visible squeue rows, including a compressed array as one row.
    /// It is not a count of individual array tasks or an admission estimate.
    pub pending_queue_entries: usize,
}
fn count(value: &str) -> Result<u64, Error> {
    if value.is_empty() || !value.bytes().all(|c| c.is_ascii_digit()) {
        return Err(Error::Evidence("scheduler count"));
    }
    value
        .parse()
        .map_err(|_| Error::Evidence("scheduler count overflow"))
}
fn required<'a>(fields: &'a BTreeMap<&str, &str>, name: &str) -> Result<&'a str, Error> {
    fields
        .get(name)
        .copied()
        .ok_or(Error::Evidence("allocation field missing"))
}
fn tres(value: &str) -> Result<BTreeMap<&str, &str>, Error> {
    let mut result = BTreeMap::new();
    for part in value.split(',').filter(|part| !part.is_empty()) {
        let Some((key, value)) = part.split_once('=') else {
            return Err(Error::Evidence("TRES field"));
        };
        if key.is_empty() || value.is_empty() || result.insert(key, value).is_some() {
            return Err(Error::Evidence("duplicate or empty TRES"));
        }
    }
    Ok(result)
}
// Keep RESERVED excluded unless every active reservation is attributable to
// a single node and all reservations on this node cover only part of its CPUs.
fn partial_cpu_reservation(rows: &str, node: &str, total: u64) -> Option<u64> {
    let mut reserved = 0u64;
    for row in rows.lines().filter(|r| !r.is_empty()) {
        let (name, resources) = row.split_once(' ')?;
        if !component(name) || name == "ALL" {
            return None;
        }
        if name == node {
            let cpus = count(resources.strip_prefix("cpu=")?).ok()?;
            if cpus == 0 {
                return None;
            }
            reserved = reserved.checked_add(cpus)?;
        }
    }
    (reserved > 0 && reserved < total).then_some(reserved)
}

/// Supplement the node snapshot only if the independently observed job totals
/// reconcile. QoS eligibility never changes physical capacity or placement hints.
pub fn parse_capacity(output: &str, partition: &str) -> Result<serde_json::Value, Error> {
    use serde_json::json;
    let (primary, extra) = output.split_once("\nML_EXPD_QOS\n").unwrap_or((output, ""));
    let snapshot = parse_allocation(primary, partition)?;
    let mut value = json!(snapshot);
    value["source"] = json!("slurm");
    value["scope"] = json!("partition");
    value["partition"] = json!(partition);
    let mut summary = summarize_allocation(&snapshot);
    let mut extra = extra.trim_start();
    if let Some(rest) = extra.strip_prefix("ML_EXPD_BACKFILL ") {
        let (interval, tail) = rest.split_once('\n').unwrap_or((rest, ""));
        let seconds = interval.parse::<u32>().ok().filter(|n| *n > 0);
        if interval == "-" || seconds.is_some() {
            summary["backfill"] =
                json!({"scheduler_type":"sched/backfill","interval_seconds":seconds});
        }
        extra = tail;
    }
    if let Some(qos) = qos_summary(extra, snapshot.resources.gpus.allocated) {
        summary["slurm_qos"] = qos;
    }
    value["queue_summary"] = summary;
    Ok(value)
}

fn qos_summary(extra: &str, allocated: u64) -> Option<serde_json::Value> {
    let mut fields = extra.split_whitespace();
    let standard = count(fields.next()?).ok()?;
    let preemptible = count(fields.next()?).ok()?;
    let used = count(fields.next()?).ok()?;
    let limit = match fields.next()? {
        "-" => None,
        n => Some(count(n).ok()?),
    };
    if fields.next().is_some() || standard.checked_add(preemptible)? != allocated {
        return None;
    }
    Some(serde_json::json!({
        "standard_gpus_allocated": standard,
        "preemptible_gpus_allocated": preemptible,
        "personal_gpus_used": used,
        "personal_gpu_limit": limit,
    }))
}

/// Parse the deployed `scontrol show nodes --oneliner` + queue marker protocol.
/// Down/drained nodes remain part of scheduler totals. Unallocated is arithmetic
/// headroom and never a promise of immediately usable GPUs.
pub fn parse_allocation(output: &str, partition: &str) -> Result<AllocationSnapshot, Error> {
    if !component(partition) {
        return Err(Error::Configuration("partition"));
    }
    if output.len() > 1024 * 1024 {
        return Err(Error::Evidence("allocation size"));
    }
    let Some((nodes_text, queue)) = output.split_once(ALLOCATION_QUEUE_MARKER) else {
        return Err(Error::Evidence("queue marker missing"));
    };
    if queue.contains(ALLOCATION_QUEUE_MARKER) {
        return Err(Error::Evidence("duplicate queue marker"));
    }
    let (nodes_text, reservations) = nodes_text
        .split_once("\nML_EXPD_RESERVATIONS\n")
        .unwrap_or((nodes_text, ""));
    let mut nodes = Vec::new();
    let mut names = BTreeSet::new();
    for line in nodes_text.lines() {
        let mut values = BTreeMap::new();
        for item in line.split_whitespace() {
            if let Some((key, value)) = item.split_once('=') {
                if values.insert(key, value).is_some() {
                    return Err(Error::Evidence("duplicate allocation field"));
                }
            }
        }
        if !values
            .get("Partitions")
            .is_some_and(|v| v.split(',').any(|p| p == partition))
        {
            continue;
        }
        let name = required(&values, "NodeName")?;
        if !component(name) || !names.insert(name.to_owned()) {
            return Err(Error::Evidence("duplicate or invalid node"));
        }
        let configured = tres(required(&values, "CfgTRES")?)?;
        let allocated = tres(required(&values, "AllocTRES")?)?;
        let cpu_total = count(required(&values, "CPUTot")?)?;
        let cpu_allocated = count(required(&values, "CPUAlloc")?)?;
        let memory_total = count(required(&values, "RealMemory")?)?
            .checked_mul(1024 * 1024)
            .ok_or(Error::Evidence("memory overflow"))?;
        let memory_allocated = count(required(&values, "AllocMem")?)?
            .checked_mul(1024 * 1024)
            .ok_or(Error::Evidence("memory overflow"))?;
        if allocated.is_empty() && (cpu_allocated != 0 || memory_allocated != 0) {
            return Err(Error::Evidence("allocation evidence missing"));
        }
        let gpu_total = count(required(&configured, "gres/gpu")?)?;
        let gpu_allocated = count(allocated.get("gres/gpu").unwrap_or(&"0"))?;
        let state = required(&values, "State")?;
        if !printable(state, 128) {
            return Err(Error::Evidence("node state"));
        }
        nodes.push(AllocationNode {
            reserved_cpus: if state.split('+').any(|flag| flag == "RESERVED") {
                partial_cpu_reservation(reservations, name, cpu_total)
            } else {
                None
            },
            node: name.into(),
            state: state.into(),
            resources: AllocationResources {
                gpus: ResourceCount::new(gpu_total, gpu_allocated)?,
                cpus: ResourceCount::new(cpu_total, cpu_allocated)?,
                memory_bytes: ResourceCount::new(memory_total, memory_allocated)?,
            },
        });
    }
    if nodes.is_empty() {
        return Err(Error::Evidence("partition not visible"));
    }
    let mut resources = AllocationResources {
        gpus: ResourceCount::new(0, 0)?,
        cpus: ResourceCount::new(0, 0)?,
        memory_bytes: ResourceCount::new(0, 0)?,
    };
    for node in &nodes {
        resources.gpus.add(&node.resources.gpus)?;
        resources.cpus.add(&node.resources.cpus)?;
        resources.memory_bytes.add(&node.resources.memory_bytes)?;
    }
    let mut pending_queue_entries = 0;
    for row in queue.lines().filter(|line| !line.trim().is_empty()) {
        // Validate the limited ID/compressed-array output without exposing IDs.
        if !row.as_bytes().first().is_some_and(u8::is_ascii_digit)
            || row.len() > 256
            || !row
                .bytes()
                .all(|c| c.is_ascii_digit() || b"_[],-%:".contains(&c))
        {
            return Err(Error::Evidence("pending queue row"));
        }
        pending_queue_entries += 1;
    }
    Ok(AllocationSnapshot {
        resources,
        nodes,
        pending_queue_entries,
    })
}

/// Whether a Slurm node's state allows new single-node allocations to start on it.
/// Excludes `DOWN`, `DRAIN*`, `MAINT`, `FAIL*`, `RESERVED`, `NOT_RESPONDING`,
/// `POWER_DOWN`, `REBOOT_*`, `FUTURE`, and `UNKNOWN` flags/states.
pub fn node_is_schedulable(state: &str) -> bool {
    schedulable(state, false)
}

fn schedulable(state: &str, partial: bool) -> bool {
    let mut saw_token = false;
    for raw_part in state.split('+') {
        let token = raw_part
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .to_ascii_uppercase();
        if token.is_empty() || (partial && token == "RESERVED") {
            continue;
        }
        saw_token = true;
        if matches!(
            token.as_str(),
            "DOWN"
                | "DRAIN"
                | "DRAINED"
                | "DRAINING"
                | "FAIL"
                | "FAILING"
                | "MAINT"
                | "RESERVED"
                | "NOT_RESPONDING"
                | "POWER_DOWN"
                | "POWERING_DOWN"
                | "REBOOT_ISSUED"
                | "REBOOT_REQUESTED"
                | "FUTURE"
                | "UNKNOWN"
                | "INVAL"
        ) {
            return false;
        }
    }
    saw_token
}

/// Summarize healthy contiguous GPU slots, fragmented headroom, drained/down GPUs,
/// and partition pending queue entries from an [`AllocationSnapshot`].
pub fn summarize_allocation(snapshot: &AllocationSnapshot) -> serde_json::Value {
    use serde_json::json;

    let mut usable_gpus_free = 0u64;
    let mut unavailable_gpus_free = 0u64;
    let mut usable_cpus_free = 0u64;
    let mut usable_memory_bytes_free = 0u64;
    let mut usable_nodes = 0u64;
    let mut unavailable_nodes = 0u64;
    let mut max_single_node_free_gpus = 0u64;
    let mut slots_8 = 0u64;
    let mut slots_4 = 0u64;
    let mut slots_2 = 0u64;
    let mut slots_1 = 0u64;
    let mut free_nodes = Vec::new();
    let mut unavailable_node_list = Vec::new();

    for n in &snapshot.nodes {
        let g_free = n.resources.gpus.unallocated;
        let g_tot = n.resources.gpus.total;
        let c_free = n
            .resources
            .cpus
            .unallocated
            .saturating_sub(n.reserved_cpus.unwrap_or(0));
        let m_free = n.resources.memory_bytes.unallocated;
        if schedulable(&n.state, n.reserved_cpus.is_some()) {
            usable_nodes += 1;
            usable_cpus_free = usable_cpus_free.saturating_add(c_free);
            usable_memory_bytes_free = usable_memory_bytes_free.saturating_add(m_free);
            // A node with 0 free CPUs or 0 free RAM cannot launch a new GPU job even if GPUs are unallocated.
            let launchable_gpus = if c_free > 0 && m_free > 0 { g_free } else { 0 };
            usable_gpus_free = usable_gpus_free.saturating_add(launchable_gpus);
            if launchable_gpus > max_single_node_free_gpus {
                max_single_node_free_gpus = launchable_gpus;
            }
            if c_free >= 8 && m_free > 0 {
                slots_8 = slots_8.saturating_add(launchable_gpus / 8);
            }
            if c_free >= 4 && m_free > 0 {
                slots_4 = slots_4.saturating_add(launchable_gpus / 4);
            }
            if c_free >= 2 && m_free > 0 {
                slots_2 = slots_2.saturating_add(launchable_gpus / 2);
            }
            if c_free >= 1 && m_free > 0 {
                slots_1 = slots_1.saturating_add(launchable_gpus);
            }
            if g_free > 0 {
                free_nodes.push((
                    launchable_gpus,
                    json!({
                        "node": n.node,
                        "state": n.state,
                        "free_gpus": g_free,
                        "launchable_gpus": launchable_gpus,
                        "total_gpus": g_tot,
                        "free_cpus": c_free,
                        "free_mem_gib": m_free / (1024 * 1024 * 1024),
                    }),
                ));
            }
        } else {
            unavailable_nodes += 1;
            unavailable_gpus_free = unavailable_gpus_free.saturating_add(g_free);
            unavailable_node_list.push(json!({
                "node": n.node,
                "state": n.state,
                "free_gpus": g_free,
                "total_gpus": g_tot,
            }));
        }
    }

    free_nodes.sort_by(|a, b| b.0.cmp(&a.0));
    let free_nodes: Vec<_> = free_nodes.into_iter().map(|(_, v)| v).collect();

    let min_fragment_blocked_gpus = if usable_gpus_free >= 8 && slots_8 == 0 {
        Some(8u64)
    } else if usable_gpus_free >= 4 && slots_4 == 0 {
        Some(4u64)
    } else if usable_gpus_free >= 2 && slots_2 == 0 {
        Some(2u64)
    } else {
        None
    };

    let pending = snapshot.pending_queue_entries;
    let dispatch_hint = if usable_gpus_free == 0 {
        if unavailable_gpus_free > 0 {
            format!(
                "{pending} pending in partition; 0 usable GPUs free ({unavailable_gpus_free} unallocated on {unavailable_nodes} unavailable node(s))"
            )
        } else {
            format!("{pending} pending in partition; 0 GPUs free now")
        }
    } else if let Some(blocked) = min_fragment_blocked_gpus {
        let fallback = max_single_node_free_gpus.max(1);
        let fallback_slots = match fallback {
            4..=7 => slots_4,
            2..=3 => slots_2,
            _ => slots_1,
        };
        format!(
            "{pending} pending in partition; {blocked}-GPU contiguous: 0 (fragmented across nodes, max {max_single_node_free_gpus}/node); {fallback}-GPU: {fallback_slots} slot(s) available now"
        )
    } else {
        let mut slot_parts = Vec::new();
        for (k, s) in [(8u64, slots_8), (4, slots_4), (2, slots_2), (1, slots_1)] {
            if s > 0 {
                slot_parts.push(format!("{k}-GPU: {s}"));
            }
        }
        format!(
            "{pending} pending in partition; {} slot(s) available now",
            slot_parts.join(", ")
        )
    };

    json!({
        "queued_workloads": pending,
        "usable_gpus_free": usable_gpus_free,
        "unavailable_gpus_free": unavailable_gpus_free,
        "usable_cpus_free": usable_cpus_free,
        "usable_memory_bytes_free": usable_memory_bytes_free,
        "usable_nodes": usable_nodes,
        "unavailable_nodes": unavailable_nodes,
        "max_single_node_free_gpus": max_single_node_free_gpus,
        "min_fragment_blocked_gpus": min_fragment_blocked_gpus,
        "slots_by_gpus": {
            "8": slots_8,
            "4": slots_4,
            "2": slots_2,
            "1": slots_1,
        },
        "free_nodes": free_nodes,
        "unavailable_node_list": unavailable_node_list,
        "dispatch_hint": dispatch_hint,
    })
}

#[cfg(test)]
mod summary_tests {
    use super::*;

    #[test]
    fn qos_is_optional_and_never_increases_available_slots() {
        let raw = "NodeName=n1 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=64,gres/gpu=8 CPUTot=64 CPUAlloc=64 RealMemory=512000 AllocMem=256000 State=ALLOCATED\nML_EXPD_QUEUE\n1001\n";
        let primary = parse_capacity(raw, "gpu").unwrap();
        let with_qos =
            |extra: &str| parse_capacity(&format!("{raw}\nML_EXPD_QOS\n{extra}\n"), "gpu").unwrap();
        for invalid in [
            "",
            "4 5 0 32",
            "4 4 ? 32",
            "4 4 0 32 extra",
            "18446744073709551615 1 0 32",
        ] {
            assert_eq!(with_qos(invalid), primary);
        }
        let doc = with_qos("4 4 12 32");
        let mut enabled = with_qos("ML_EXPD_BACKFILL 15\n4 4 12 32");
        let reported = enabled["queue_summary"]
            .as_object_mut()
            .unwrap()
            .remove("backfill")
            .unwrap();
        assert_eq!(reported["scheduler_type"], "sched/backfill");
        assert_eq!(reported["interval_seconds"], 15);
        assert_eq!(enabled, doc);
        let no_qos = with_qos("ML_EXPD_BACKFILL -");
        assert_eq!(
            no_qos["queue_summary"]["backfill"]["scheduler_type"],
            "sched/backfill"
        );
        assert!(no_qos["queue_summary"]["slurm_qos"].is_null());
        assert_eq!(with_qos("ML_EXPD_BACKFILL invalid"), primary);
        let summary = &doc["queue_summary"];
        assert_eq!(summary["slurm_qos"]["personal_gpus_used"], 12);
        assert_eq!(summary["slurm_qos"]["personal_gpu_limit"], 32);
        assert_eq!(summary["slurm_qos"]["preemptible_gpus_allocated"], 4);
        assert_eq!(summary["queued_workloads"], 1);
        assert_eq!(summary["usable_gpus_free"], 0);
        assert_eq!(summary["slots_by_gpus"]["1"], 0);
        assert!(with_qos("8 0 1 -")["queue_summary"]["slurm_qos"]["personal_gpu_limit"].is_null());
    }

    #[test]
    fn partial_reservations_require_positive_cpu_only_evidence() {
        for (state, rows, free) in [
            ("IDLE+RESERVED", "n1 cpu=88", 8),
            ("IDLE+RESERVED", "n1 cpu=88\nn1 cpu=104", 0),
            ("IDLE+RESERVED", "n1 cpu=88,gres/gpu=1", 0),
            ("IDLE+RESERVED", "n1 cpu=88\nn[1-3] cpu=1", 0),
            ("IDLE+RESERVED", "", 0),
            ("IDLE+RESERVED+DRAIN", "n1 cpu=88", 0),
        ] {
            let raw = format!(
                "NodeName=n1 Partitions=gpu CfgTRES=cpu=192,gres/gpu=8 AllocTRES= CPUTot=192 CPUAlloc=0 RealMemory=512000 AllocMem=0 State={state}\nML_EXPD_RESERVATIONS\n{rows}\nML_EXPD_QUEUE\n123\n"
            );
            let snap = parse_allocation(&raw, "gpu").unwrap();
            let sum = summarize_allocation(&snap);
            assert_eq!(sum["usable_gpus_free"], free);
            assert_eq!(sum["usable_cpus_free"], if free == 8 { 104 } else { 0 });
            assert_eq!(sum["queued_workloads"], 1);
        }
    }

    #[test]
    fn summarize_allocation_detects_fragmentation_and_excludes_drained_nodes() {
        let raw = concat!(
            "NodeName=n1 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
            "NodeName=n2 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
            "NodeName=n3 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES= CPUTot=64 CPUAlloc=0 RealMemory=512000 AllocMem=0 State=IDLE+DRAIN\n",
            "\nML_EXPD_QUEUE\n1001\n1002\n"
        );
        let snap = parse_allocation(raw, "gpu").unwrap();
        assert_eq!(snap.resources.gpus.unallocated, 16);
        let sum = summarize_allocation(&snap);
        assert_eq!(sum["usable_gpus_free"], 8);
        assert_eq!(sum["unavailable_gpus_free"], 8);
        assert_eq!(sum["usable_nodes"], 2);
        assert_eq!(sum["unavailable_nodes"], 1);
        assert_eq!(sum["max_single_node_free_gpus"], 4);
        assert_eq!(sum["min_fragment_blocked_gpus"], 8);
        assert_eq!(sum["slots_by_gpus"]["8"], 0);
        assert_eq!(sum["slots_by_gpus"]["4"], 2);
        assert_eq!(sum["slots_by_gpus"]["2"], 4);
        assert_eq!(sum["queued_workloads"], 2);
        assert!(
            sum["dispatch_hint"]
                .as_str()
                .unwrap()
                .contains("8-GPU contiguous: 0 (fragmented")
        );
    }
}

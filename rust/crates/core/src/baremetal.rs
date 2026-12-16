//! Pure bare-metal Docker + Huawei Ascend NPU contracts, `npu-smi info` parser,
//! NPU allocation decisions and capacity projection.
//!
//! No SSH, Docker invocation, clock or filesystem I/O occurs here.
use crate::slurm::{
    AllocationNode, AllocationResources, AllocationSnapshot, Error, ResourceCount, absolute_path,
    component, helper, path_within, printable, summarize_allocation,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const LAUNCH_FORMAT: &str = "ml-expd-baremetal-docker.v1";

/// Default container runtime environment variables preserved for Ascend/CANN images.
/// Each key is explicitly approved by `crate::managed::environment_policy`.
pub const DEFAULT_ASCEND_RUNTIME_ENV: &[&str] = &[
    "ASCEND_RT_VISIBLE_DEVICES",
    "ASCEND_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "PATH",
    "PYTHONPATH",
    "ASCEND_HOME_PATH",
    "ASCEND_OPP_PATH",
    "ASCEND_AICPU_PATH",
    "ASCEND_TOOLKIT_HOME",
    "ASCEND_TOOLKIT_LATEST_HOME",
    "ATB_HOME_PATH",
    "TOOLCHAIN_HOME",
    "CMAKE_PREFIX_PATH",
    "HCCL_WHITELIST_DISABLE",
    "HCCL_IF_IP",
    "HCCL_SOCKET_IFNAME",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "VIRTUAL_ENV",
];

/// Frozen launch plan serialized as the helper's `script` payload for bare-metal
/// Docker + Ascend runs. Its SHA256 binds `FrozenIntent.script_sha256` directly,
/// avoiding shell-interpolated Docker commands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchPlan {
    pub format: String,
    pub job_name: String,
    pub submission_marker: String,
    pub image: String,
    pub image_id: String,
    pub npus: u32,
    pub cpus: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_gb: Option<u32>,
    pub walltime_seconds: u64,
    pub mount_root: String,
    pub run_dir: String,
    pub attempt_dir: String,
    pub attempt_sha256: String,
    pub worker_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_sha256: Option<String>,
    pub workdir: String,
    #[serde(default)]
    pub dataset_roots: Vec<String>,
    pub command: Vec<String>,
}

pub fn valid_docker_image_ref(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 512
        && value.as_bytes()[0].is_ascii_alphanumeric()
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._:/@-".contains(&c))
        && !value.contains("..")
}

impl LaunchPlan {
    pub fn validate(&self) -> Result<(), Error> {
        if self.format != LAUNCH_FORMAT
            || self.job_name.is_empty()
            || self.job_name.len() > 256
            || self.submission_marker.is_empty()
            || self.submission_marker.len() > 256
            || !valid_docker_image_ref(&self.image)
            || !helper::valid_digest(&self.image_id)
            || self.npus == 0
            || self.cpus == 0
            || self.memory_gb == Some(0)
            || self.walltime_seconds == 0
            || !absolute_path(&self.mount_root)
            || self.mount_root == "/"
            || !path_within(&self.run_dir, &self.mount_root)
            || !path_within(&self.attempt_dir, &self.run_dir)
            || !helper::valid_digest(&self.attempt_sha256)
            || !absolute_path(&self.worker_path)
            || self
                .worker_sha256
                .as_deref()
                .is_some_and(|sha| !helper::valid_digest(sha))
            || !absolute_path(&self.workdir)
            || self.command.is_empty()
            || self
                .command
                .iter()
                .any(|arg| arg.is_empty() || arg.contains('\0'))
        {
            return Err(Error::Configuration("baremetal launch plan"));
        }
        for root in &self.dataset_roots {
            if !absolute_path(root) || root == "/" {
                return Err(Error::Configuration("baremetal dataset root"));
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<String, Error> {
        self.validate()?;
        crate::canonical::text(
            &serde_json::to_value(self)
                .map_err(|_| Error::Configuration("baremetal launch plan"))?,
        )
        .map_err(|_| Error::Configuration("baremetal launch plan"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let value = crate::json::mapping(bytes)
            .map_err(|_| Error::Configuration("baremetal launch plan"))?;
        let plan: Self = serde_json::from_value(Value::Object(value))
            .map_err(|_| Error::Configuration("baremetal launch plan"))?;
        plan.validate()?;
        Ok(plan)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuProcess {
    pub npu_id: u32,
    pub pid: u32,
    pub name: String,
    pub memory_mb: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuDevice {
    pub npu_id: u32,
    pub name: String,
    pub health: String,
    pub temp_c: Option<i32>,
    pub power_w_tenths: Option<u32>,
    pub aicore_util_pct: Option<u32>,
    pub hbm_used_mb: u64,
    pub hbm_total_mb: u64,
    pub processes: Vec<NpuProcess>,
}

impl NpuDevice {
    pub fn is_healthy(&self) -> bool {
        self.health.eq_ignore_ascii_case("OK")
    }

    /// True if an external process or substantial HBM allocation is present.
    /// Ascend950DT firmware reserves ~4.8 GB HBM even when completely idle, so
    /// `hbm_busy_threshold_mb` (e.g. 16384 MB) distinguishes real workloads from baseline.
    pub fn is_externally_busy(&self, hbm_busy_threshold_mb: u64) -> bool {
        !self.processes.is_empty()
            || (hbm_busy_threshold_mb > 0 && self.hbm_used_mb >= hbm_busy_threshold_mb)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuInventory {
    pub devices: Vec<NpuDevice>,
}

/// Parse `npu-smi info` output (supports Ascend 950DT / 910B / 910C table layout).
pub fn parse_npu_smi(output: &str) -> Result<NpuInventory, Error> {
    if output.len() > 1024 * 1024 {
        return Err(Error::Evidence("npu-smi output size"));
    }
    let mut devices: BTreeMap<u32, NpuDevice> = BTreeMap::new();
    let mut in_processes = false;
    let mut pending_npu: Option<u32> = None;

    for raw_line in output.lines() {
        let line = raw_line.trim();
        if !line.starts_with('|') || !line.ends_with('|') {
            continue;
        }
        let inner = &line[1..line.len() - 1];
        if inner.contains("Process id") && inner.contains("Process name") {
            in_processes = true;
            pending_npu = None;
            continue;
        }
        if inner.contains("NPU ID")
            || inner.contains("npu-smi ")
            || inner.contains("Bus-Id")
            || inner.trim().is_empty()
        {
            continue;
        }

        if !in_processes {
            let cols: Vec<&str> = inner.split('|').map(str::trim).collect();
            if cols.len() < 4 {
                continue;
            }
            if !cols[0].is_empty() {
                // Header row of a device pair:
                // | 0 | Ascend950DT | OK | 390.6  51  0 / 0 |
                // Some Ascend models write "0  910B4" in col 0 or split across cols 0/1.
                let first_token = cols[0].split_whitespace().next().unwrap_or("");
                let Ok(npu_id) = first_token.parse::<u32>() else {
                    continue;
                };
                let name = if !cols[1].is_empty() {
                    cols[1]
                        .split_whitespace()
                        .next()
                        .unwrap_or(cols[1])
                        .to_owned()
                } else {
                    cols[0]
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("Ascend")
                        .to_owned()
                };
                let health = cols[2]
                    .split_whitespace()
                    .next()
                    .unwrap_or("UNKNOWN")
                    .to_owned();
                let metrics_tokens: Vec<&str> = cols[3].split_whitespace().collect();
                let power_w_tenths = metrics_tokens.first().and_then(|s| parse_tenths(s));
                let temp_c = metrics_tokens.get(1).and_then(|s| s.parse::<i32>().ok());
                if devices.contains_key(&npu_id) {
                    return Err(Error::Evidence("duplicate npu id"));
                }
                devices.insert(
                    npu_id,
                    NpuDevice {
                        npu_id,
                        name,
                        health,
                        temp_c,
                        power_w_tenths,
                        aicore_util_pct: None,
                        hbm_used_mb: 0,
                        hbm_total_mb: 0,
                        processes: Vec::new(),
                    },
                );
                pending_npu = Some(npu_id);
            } else if let Some(npu_id) = pending_npu.take() {
                // Second row of the device pair:
                // | | | NA | 0   0 / 0   4818 / 98304 |
                if let Some(dev) = devices.get_mut(&npu_id) {
                    let tokens: Vec<&str> = cols[3].split_whitespace().collect();
                    dev.aicore_util_pct = tokens.first().and_then(|s| s.parse::<u32>().ok());
                    // Extract all `A / B` pairs; the last pair is HBM-Usage(MB) on 950DT/910B.
                    let pairs = parse_slash_pairs(cols[3]);
                    if let Some((used, total)) = pairs.last().copied() {
                        dev.hbm_used_mb = used;
                        dev.hbm_total_mb = total;
                    }
                }
            }
        } else {
            // Process table section:
            // | No running processes found in NPU 0 |
            // or | 0  0 | 12345 | python3 | 40960 | 123 |
            if inner.contains("No running processes found") {
                continue;
            }
            let cols: Vec<&str> = inner.split('|').map(str::trim).collect();
            if cols.len() < 4 {
                continue;
            }
            let npu_token = cols[0].split_whitespace().next().unwrap_or("");
            let Ok(npu_id) = npu_token.parse::<u32>() else {
                continue;
            };
            let Ok(pid) = cols[1]
                .split_whitespace()
                .next()
                .unwrap_or("")
                .parse::<u32>()
            else {
                continue;
            };
            let name = cols[2].to_owned();
            let memory_mb = cols[3]
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            if let Some(dev) = devices.get_mut(&npu_id) {
                dev.processes.push(NpuProcess {
                    npu_id,
                    pid,
                    name,
                    memory_mb,
                });
            }
        }
    }

    if devices.is_empty() {
        return Err(Error::Evidence("no Ascend NPU devices observed"));
    }
    Ok(NpuInventory {
        devices: devices.into_values().collect(),
    })
}

fn parse_tenths(raw: &str) -> Option<u32> {
    if let Some((whole, frac)) = raw.split_once('.') {
        let w: u32 = whole.parse().ok()?;
        let f_char = frac.bytes().next()?;
        if !f_char.is_ascii_digit() {
            return None;
        }
        w.checked_mul(10)?.checked_add(u32::from(f_char - b'0'))
    } else {
        raw.parse::<u32>().ok()?.checked_mul(10)
    }
}

fn parse_slash_pairs(text: &str) -> Vec<(u64, u64)> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut pairs = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == "/" && i > 0 && i + 1 < tokens.len() {
            if let (Ok(a), Ok(b)) = (tokens[i - 1].parse::<u64>(), tokens[i + 1].parse::<u64>()) {
                pairs.push((a, b));
            }
            i += 2;
            continue;
        }
        if let Some((a, b)) = tokens[i].split_once('/') {
            if let (Ok(a), Ok(b)) = (a.parse::<u64>(), b.parse::<u64>()) {
                pairs.push((a, b));
            }
        }
        i += 1;
    }
    pairs
}

/// Select `requested` free NPU IDs respecting operator allowlist, active ml-exp leases,
/// device health, and external non-ml-exp processes.
pub fn select_free_npus(
    inventory: &NpuInventory,
    allowed_ids: Option<&[u32]>,
    leased_ids: &BTreeSet<u32>,
    requested: u32,
    hbm_busy_threshold_mb: u64,
) -> Result<Vec<u32>, Error> {
    if requested == 0 {
        return Err(Error::Configuration("requested npus"));
    }
    let allowed: Option<BTreeSet<u32>> = allowed_ids.map(|ids| ids.iter().copied().collect());
    let mut free = Vec::new();
    for dev in &inventory.devices {
        if allowed
            .as_ref()
            .is_some_and(|set| !set.contains(&dev.npu_id))
        {
            continue;
        }
        if !dev.is_healthy() {
            continue;
        }
        if leased_ids.contains(&dev.npu_id) {
            continue;
        }
        if dev.is_externally_busy(hbm_busy_threshold_mb) {
            continue;
        }
        free.push(dev.npu_id);
        if free.len() == requested as usize {
            return Ok(free);
        }
    }
    Err(Error::Unavailable)
}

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

#[cfg(test)]
mod tests {
    use super::*;

    const HIDEVLAB_950DT_IDLE: &str = "\
+------------------------------------------------------------------------------------------------------------------+
| npu-smi 25.1.rc3                                 Version: 25.1.rc3                                               |
+--------+------------------+---------------+----------------------------------------------------------------------+
| NPU ID | Name             | Health        | Power(W)              Temp(C)                  Hugepages-Usage(page) |
|        |                  | Bus-Id        | NPU Util(%)           Memory-Usage(MB)         HBM-Usage(MB)         |
+========+==================+===============+======================================================================+
| 0      | Ascend950DT      | OK            | 390.6                 51                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4818  / 98304         |
+===========================+===============+======================================================================+
| 1      | Ascend950DT      | OK            | 392.5                 50                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4817  / 98304         |
+===========================+===============+======================================================================+
| 2      | Ascend950DT      | OK            | 391.0                 51                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4819  / 98304         |
+===========================+===============+======================================================================+
| 3      | Ascend950DT      | WARN          | 387.7                 48                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4815  / 98304         |
+===========================+===============+======================================================================+
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU ID                    | Process id    | Process name       | Process memory(MB)    | Process id in container |
+===========================+===============+======================================================================+
| No running processes found in NPU 0                                                                              |
+===========================+===============+======================================================================+
| 1                         | 42424         | python3            | 65536                 | 101                     |
+===========================+===============+======================================================================+
| No running processes found in NPU 2                                                                              |
+===========================+===============+======================================================================+
| No running processes found in NPU 3                                                                              |
+===========================+===============+======================================================================+
";

    #[test]
    fn parses_real_hidevlab_ascend950dt_output_and_selects_only_free_healthy_npus() {
        let inv = parse_npu_smi(HIDEVLAB_950DT_IDLE).unwrap();
        assert_eq!(inv.devices.len(), 4);
        assert_eq!(inv.devices[0].name, "Ascend950DT");
        assert_eq!(inv.devices[0].hbm_used_mb, 4818);
        assert_eq!(inv.devices[0].hbm_total_mb, 98304);
        assert_eq!(inv.devices[0].temp_c, Some(51));
        assert_eq!(inv.devices[0].power_w_tenths, Some(3906));
        assert!(inv.devices[0].processes.is_empty());
        assert_eq!(inv.devices[1].processes.len(), 1);
        assert_eq!(inv.devices[1].processes[0].pid, 42424);
        assert_eq!(inv.devices[1].processes[0].memory_mb, 65536);

        // NPU 1 has an external process, NPU 3 has WARN health -> only 0 and 2 are free.
        let leased = BTreeSet::new();
        let picked = select_free_npus(&inv, None, &leased, 2, 16384).unwrap();
        assert_eq!(picked, vec![0, 2]);

        // If NPU 0 is leased by ml-exp, requesting 2 fails with Unavailable, requesting 1 picks 2.
        let leased = BTreeSet::from([0]);
        assert_eq!(
            select_free_npus(&inv, None, &leased, 2, 16384),
            Err(Error::Unavailable)
        );
        assert_eq!(
            select_free_npus(&inv, None, &leased, 1, 16384).unwrap(),
            vec![2]
        );
    }

    #[test]
    fn capacity_document_exposes_standard_slots_and_ascend_details() {
        let inv = parse_npu_smi(HIDEVLAB_950DT_IDLE).unwrap();
        let host = HostResources {
            node_name: "hidevlab-bj".into(),
            total_cpus: 192,
            allocated_cpus: 16,
            total_memory_bytes: 2 * 1024 * 1024 * 1024 * 1024,
            allocated_memory_bytes: 64 * 1024 * 1024 * 1024,
        };
        let leased = BTreeMap::from([(0, "100001".to_owned())]);
        let doc = build_capacity_document(&host, &inv, None, &leased, 16384).unwrap();
        assert_eq!(doc["source"], "baremetal");
        assert_eq!(doc["accelerator"], "npu");
        assert_eq!(doc["device_model"], "Ascend950DT");
        assert_eq!(doc["resources"]["gpus"]["total"], 4);
        assert_eq!(doc["resources"]["gpus"]["allocated"], 3); // 0=ml-exp, 1=external, 3=unhealthy
        assert_eq!(doc["resources"]["gpus"]["unallocated"], 1);
        assert_eq!(doc["queue_summary"]["usable_gpus_free"], 1);
        assert_eq!(doc["ascend"]["free_npu_ids"], json!([2]));
        assert_eq!(doc["ascend"]["devices"][0]["owner"], "ml-exp");
        assert_eq!(doc["ascend"]["devices"][1]["owner"], "external");
        assert_eq!(doc["ascend"]["devices"][2]["owner"], "free");
        assert_eq!(doc["ascend"]["devices"][3]["owner"], "unhealthy");
    }

    #[test]
    fn launch_plan_roundtrips_and_rejects_bad_paths() {
        let sha = format!("sha256:{}", "a".repeat(64));
        let plan = LaunchPlan {
            format: LAUNCH_FORMAT.into(),
            job_name: "r1--attempt-001".into(),
            submission_marker: "ml-expd-sub-00000000000000000000000000000001".into(),
            image: "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-mm:v26.2.0".into(),
            image_id: sha.clone(),
            npus: 2,
            cpus: 16,
            memory_gb: Some(64),
            walltime_seconds: 3600,
            mount_root: "/mnt/share/ml-exp".into(),
            run_dir: "/mnt/share/ml-exp/runs/demo/r1".into(),
            attempt_dir: "/mnt/share/ml-exp/runs/demo/r1/attempts/attempt-001".into(),
            attempt_sha256: sha.clone(),
            worker_path: "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
            worker_sha256: Some(sha),
            workdir: "/mnt/share/ml-exp/delivered/code/source.0/code".into(),
            dataset_roots: vec!["/mnt/share/ml-exp/datasets/demo/asset".into()],
            command: vec![
                "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
                "managed-launch".into(),
            ],
        };
        let encoded = plan.encode().unwrap();
        assert_eq!(LaunchPlan::decode(encoded.as_bytes()).unwrap(), plan);

        let mut bad = plan;
        bad.run_dir = "/etc/evil".into();
        assert!(bad.validate().is_err());
    }
}

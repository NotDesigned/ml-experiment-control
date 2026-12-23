//! Probe accelerators and the host.
use super::*;

pub fn parse_nvidia_smi_csv(raw: &str) -> Vec<GpuSample> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 6 {
            continue;
        }
        let Ok(index) = cols[0].parse::<u32>() else {
            continue;
        };
        let uuid = cols[1].to_owned();
        let name = cols[2].to_owned();
        let memory_total_mb = cols[3].parse::<u64>().unwrap_or(0);
        let memory_used_mb = cols[4].parse::<u64>().unwrap_or(0);
        let memory_free_mb = cols[5]
            .parse::<u64>()
            .unwrap_or_else(|_| memory_total_mb.saturating_sub(memory_used_mb));
        let utilization_pct = cols.get(6).and_then(|s| s.parse::<u32>().ok());
        out.push(GpuSample {
            index,
            uuid,
            name,
            memory_total_mb,
            memory_used_mb,
            memory_free_mb,
            utilization_pct,
        });
    }
    out
}

/// Map a Google PCI device ID (vendor `0x1ae0`) to `(canonical_name, hbm_mib)`.
pub fn tpu_pci_device_info(device_hex: &str) -> (&'static str, u64) {
    let norm = device_hex
        .trim()
        .trim_start_matches("0x")
        .to_ascii_lowercase();
    match norm.as_str() {
        "006f" => ("Google TPU v6e1", 32_768),
        "0063" | "0062" => ("Google TPU v5e1", 16_384),
        "005e" => ("Google TPU v5p", 98_304),
        "0056" => ("Google TPU v4", 32_768),
        "0027" => ("Google TPU v2", 8_192),
        _ => ("Google TPU", 16_384),
    }
}

/// Normalize an explicit or environment-provided TPU hint (e.g. `"v5e1"`, `"v6e-1"`,
/// `"v5litepod-1"`) into `(canonical_name, hbm_mib)`.
pub fn normalize_tpu_model(hint: Option<&str>, pci_fallback: Option<(&str, u64)>) -> (String, u64) {
    if let Some(raw) = hint.map(str::trim).filter(|s| !s.is_empty()) {
        let upper = raw.to_ascii_uppercase();
        if upper.contains("V6E") {
            return ("Google TPU v6e1".into(), 32_768);
        }
        if upper.contains("V5E") || upper.contains("V5LITEPOD") {
            return ("Google TPU v5e1".into(), 16_384);
        }
        if upper.contains("V5P") {
            return ("Google TPU v5p".into(), 98_304);
        }
        if upper.contains("V4") {
            return ("Google TPU v4".into(), 32_768);
        }
        if upper.contains("V3") {
            return ("Google TPU v3".into(), 16_384);
        }
        if upper.contains("V2") {
            return ("Google TPU v2".into(), 8_192);
        }
        let label = if upper.contains("TPU") {
            raw.to_owned()
        } else {
            format!("Google TPU {raw}")
        };
        return (label, pci_fallback.map_or(16_384, |(_, m)| m));
    }
    match pci_fallback {
        Some((name, hbm)) => (name.to_owned(), hbm),
        None => ("Google TPU".into(), 16_384),
    }
}

pub(super) fn probe_tpus(
    allow_gpus: Option<&BTreeSet<u32>>,
    tpu_hint: Option<&str>,
) -> Vec<GpuSample> {
    // 1. Scan /sys/bus/pci/devices for Google PCI vendor 0x1ae0 (TPU v2/v4/v5e/v5p/v6e).
    let mut pci_count = 0u32;
    let mut pci_info: Option<(&'static str, u64)> = None;
    if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(vendor) = fs::read_to_string(p.join("vendor")) else {
                continue;
            };
            if vendor.trim().eq_ignore_ascii_case("0x1ae0") {
                pci_count = pci_count.saturating_add(1);
                if pci_info.is_none() {
                    if let Ok(dev) = fs::read_to_string(p.join("device")) {
                        pci_info = Some(tpu_pci_device_info(&dev));
                    }
                }
            }
        }
    }
    // 2. Check /dev/accel* and /dev/vfio/<group> passthrough character devices.
    let mut dev_count = 0u32;
    if let Ok(entries) = fs::read_dir("/dev") {
        for entry in entries.flatten() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("accel"))
            {
                dev_count = dev_count.saturating_add(1);
            }
        }
    }
    if dev_count == 0 {
        if let Ok(entries) = fs::read_dir("/dev/vfio") {
            for entry in entries.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n != "vfio" && n.bytes().all(|b| b.is_ascii_digit()))
                {
                    dev_count = dev_count.saturating_add(1);
                }
            }
        }
    }
    // 3. Check standard Colab / Cloud TPU runtime environment variables.
    let env_type = std::env::var("TPU_ACCELERATOR_TYPE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let env_tpu_present = env_type.is_some()
        || std::env::var("COLAB_TPU_ADDR").is_ok_and(|s| !s.trim().is_empty())
        || std::env::var("TPU_NAME").is_ok_and(|s| !s.trim().is_empty())
        || std::env::var("XRT_TPU_CONFIG").is_ok_and(|s| !s.trim().is_empty())
        || std::env::var("PJRT_DEVICE")
            .ok()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("TPU"));
    let explicit_hint = tpu_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(env_type.as_deref());

    if pci_count == 0 && dev_count == 0 && !env_tpu_present && explicit_hint.is_none() {
        return Vec::new();
    }

    let (name, hbm_mb) = normalize_tpu_model(explicit_hint, pci_info);
    let chip_count = pci_count.max(dev_count).max(1);
    let mut samples = Vec::with_capacity(chip_count as usize);
    for idx in 0..chip_count {
        if let Some(allowed) = allow_gpus {
            if !allowed.contains(&idx) {
                continue;
            }
        }
        samples.push(GpuSample {
            index: idx,
            uuid: format!("TPU-{idx}"),
            name: name.clone(),
            memory_total_mb: hbm_mb,
            memory_used_mb: 0,
            memory_free_mb: hbm_mb,
            utilization_pct: None,
        });
    }
    samples
}

pub fn probe_gpus(allow_gpus: Option<&BTreeSet<u32>>) -> Vec<GpuSample> {
    probe_accelerators(allow_gpus, None)
}

pub fn probe_accelerators(
    allow_gpus: Option<&BTreeSet<u32>>,
    tpu_hint: Option<&str>,
) -> Vec<GpuSample> {
    if let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout);
            let mut gpus = parse_nvidia_smi_csv(&text);
            if let Some(allowed) = allow_gpus {
                gpus.retain(|g| allowed.contains(&g.index));
            }
            if !gpus.is_empty() {
                return gpus;
            }
        }
    }
    probe_tpus(allow_gpus, tpu_hint)
}

pub(super) fn probe_hostname() -> String {
    let mut buf = [0u8; 256];
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len() - 1) };
    if rc == 0 {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let s = String::from_utf8_lossy(&buf[..len]).trim().to_owned();
        if !s.is_empty() {
            return s;
        }
    }
    std::env::var("HOSTNAME").unwrap_or_else(|_| "agent-host".into())
}

pub(super) fn probe_meminfo_mb() -> (u64, u64) {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return (16_384, 16_384);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
    }
    let total_mb = (total_kb / 1024).max(1024);
    let avail_mb = if avail_kb > 0 {
        avail_kb / 1024
    } else {
        total_mb
    };
    (total_mb, avail_mb)
}

#[allow(clippy::unnecessary_cast)]
pub(super) fn probe_disk_bytes(path: &Path) -> (u64, u64) {
    let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) else {
        return (0, 0);
    };
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut stat) };
    if rc != 0 {
        return (0, 0);
    }
    let frsize = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    let total = (stat.f_blocks as u64).saturating_mul(frsize);
    let avail = (stat.f_bavail as u64).saturating_mul(frsize);
    (total, avail)
}

pub(super) fn which_python() -> PathBuf {
    for candidate in ["python3", "python"] {
        if let Ok(out) = Command::new("which")
            .arg(candidate)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                if !s.is_empty() {
                    return PathBuf::from(s);
                }
            }
        }
    }
    PathBuf::from("/usr/bin/python3")
}

pub(super) fn probe_runtime(name: &str, python: &Path, default: bool) -> AgentRuntimeSpec {
    let probe_script = r#"import json, sys
out = {"py": ".".join(map(str, sys.version_info[:3])), "torch": None, "cuda": None}
try:
    import torch
    out["torch"] = getattr(torch, "__version__", None)
    out["cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
except Exception:
    pass
print(json.dumps(out))"#;
    let mut py_ver = None;
    let mut torch_ver = None;
    let mut cuda_ver = None;
    if let Ok(output) = Command::new(python)
        .args(["-c", probe_script])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        if output.status.success() {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
                py_ver = val["py"].as_str().map(str::to_owned);
                torch_ver = val["torch"].as_str().map(str::to_owned);
                cuda_ver = val["cuda"].as_str().map(str::to_owned);
            }
        }
    }
    AgentRuntimeSpec {
        name: name.to_owned(),
        python: python.to_string_lossy().into_owned(),
        python_version: py_ver,
        torch_version: torch_ver,
        cuda_version: cuda_ver,
        default,
    }
}

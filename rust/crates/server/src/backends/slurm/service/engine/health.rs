//! Lightweight background SSH gateway health probe and automatic OFFLINE/ONLINE
//! circuit breaker for Slurm & bare-metal executors.
//!
//! Deduplicates probes by unique `(ssh_config_file, ssh_alias)` so multiple partitions
//! sharing one gateway (e.g. `wyd-{h200,h100,l40s,rtx5880}`) trigger only one lightweight
//! `ssh ... true` check per 60s interval.
use super::*;
use serde::{Deserialize, Serialize};
use std::time::Duration;

const PROBE_INTERVAL_SECS: u64 = 60;
const PROBE_TIMEOUT_SECS: u64 = 8;
const OFFLINE_FAILURE_THRESHOLD: u32 = 2;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GatewayHealth {
    /// `"ONLINE"`, `"OFFLINE"`, or `"UNKNOWN"` (before first probe).
    pub status: String,
    pub consecutive_failures: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_checked_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_online_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offline_since: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

impl Default for GatewayHealth {
    fn default() -> Self {
        Self {
            status: "UNKNOWN".into(),
            consecutive_failures: 0,
            last_checked_at: None,
            last_online_at: None,
            offline_since: None,
            last_error: None,
        }
    }
}

impl GatewayHealth {
    pub fn is_offline(&self) -> bool {
        self.status == "OFFLINE"
    }

    pub fn record_success(&mut self, now: &str) {
        self.status = "ONLINE".into();
        self.consecutive_failures = 0;
        self.last_checked_at = Some(now.to_owned());
        self.last_online_at = Some(now.to_owned());
        self.offline_since = None;
        self.last_error = None;
    }

    pub fn record_failure(&mut self, now: &str, err: String, immediate: bool) {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.last_checked_at = Some(now.to_owned());
        self.last_error = Some(err);
        if immediate || self.consecutive_failures >= OFFLINE_FAILURE_THRESHOLD {
            if self.status != "OFFLINE" {
                self.offline_since = Some(now.to_owned());
            }
            self.status = "OFFLINE".into();
        }
    }
}

pub struct HealthProbeHandle {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Drop for HealthProbeHandle {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn gateway_key(backend: &Backend) -> String {
    format!(
        "{}::{}",
        backend.ssh.config_file.display(),
        backend.profile.ssh_alias
    )
}

fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".into())
}

fn probe_ssh_once(backend: &Backend) -> std::result::Result<(), String> {
    let mut ssh = backend.ssh.clone();
    ssh.budget.timeout = Duration::from_secs(PROBE_TIMEOUT_SECS);
    let mut argv = ssh.argv();
    let Some(sep) = argv.iter().position(|s| s == "--") else {
        return Err("invalid ssh argv".into());
    };
    argv.truncate(sep + 2);
    argv.push("true".into());
    let env = ssh.environment();
    let res = ml_exp_io::process::execute(ml_exp_io::process::Request {
        argv: &argv,
        cwd: &ssh.local_cwd,
        environment: ml_exp_io::process::Environment::Replace(&env),
        stdin: ml_exp_io::process::Input::Null,
        stdout: ml_exp_io::process::Capture::Memory { limit: 4096 },
        stderr: ml_exp_io::process::Capture::Memory { limit: 8192 },
        deadline: std::time::Instant::now() + Duration::from_secs(PROBE_TIMEOUT_SECS),
        termination_grace: Duration::from_secs(1),
        drain_grace: Duration::from_secs(1),
        cancelled: &AtomicBool::new(false),
    })
    .map_err(|e| format!("ssh probe error: {e}"))?;

    if res.exit_code == Some(0) && !res.timed_out && !res.cancelled && res.failure.is_none() {
        Ok(())
    } else if res.timed_out {
        Err("SSH gateway timed out".into())
    } else {
        let stderr = String::from_utf8_lossy(&res.stderr.bytes);
        let line = stderr
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("SSH gateway unreachable");
        let sanitized = experiment_redact::redact_line(line);
        let short: String = sanitized.chars().take(160).collect();
        Err(short)
    }
}

impl Service {
    pub(super) fn backend_health(&self, backend: &Backend) -> GatewayHealth {
        let key = gateway_key(backend);
        self.gateway_health
            .read()
            .ok()
            .and_then(|map| map.get(&key).cloned())
            .unwrap_or_default()
    }

    pub(super) fn record_backend_probe_ok(&self, backend: &Backend, now: &str) {
        let key = gateway_key(backend);
        if let Ok(mut map) = self.gateway_health.write() {
            map.entry(key).or_default().record_success(now);
        }
    }

    pub(super) fn record_backend_probe_fail(
        &self,
        backend: &Backend,
        now: &str,
        err: String,
        immediate: bool,
    ) {
        let key = gateway_key(backend);
        if let Ok(mut map) = self.gateway_health.write() {
            map.entry(key)
                .or_default()
                .record_failure(now, err, immediate);
        }
    }

    /// Run one deduplicated probe pass across all configured Slurm/bare-metal gateways.
    pub fn probe_all_gateways_once(&self, immediate_offline: bool) {
        let mut seen = std::collections::BTreeSet::new();
        for backend in self.backends.values() {
            let key = gateway_key(backend);
            if !seen.insert(key) {
                continue;
            }
            let now = now_rfc3339();
            match probe_ssh_once(backend) {
                Ok(()) => self.record_backend_probe_ok(backend, &now),
                Err(err) => self.record_backend_probe_fail(backend, &now, err, immediate_offline),
            }
        }
    }

    /// Spawn the background gateway health prober (initial probe 2s after startup, then
    /// every 60s). Automatically marks unreachable Slurm gateways `OFFLINE` and restores
    /// them to `ONLINE` on the first successful probe after recovery.
    pub fn start_gateway_health_probe(self: Arc<Self>) -> HealthProbeHandle {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let join = std::thread::Builder::new()
            .name("slurm-gateway-health".into())
            .spawn(move || {
                // Quick initial probe shortly after boot (immediate_offline=true so a dead
                // tunnel at startup is detected right away without waiting 2 minutes).
                for _ in 0..4 {
                    if stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(500));
                }
                if !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                    self.probe_all_gateways_once(true);
                }
                while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                    for _ in 0..(PROBE_INTERVAL_SECS * 2) {
                        if stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(500));
                    }
                    self.probe_all_gateways_once(false);
                }
            })
            .ok();
        HealthProbeHandle { stop, join }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_health_trips_offline_after_threshold_and_recovers_online_immediately() {
        let mut h = GatewayHealth::default();
        assert_eq!(h.status, "UNKNOWN");
        assert!(!h.is_offline());

        h.record_failure("2026-12-08T00:00:00Z", "connection reset".into(), false);
        assert_eq!(h.status, "UNKNOWN");
        assert_eq!(h.consecutive_failures, 1);

        h.record_failure("2026-12-08T00:01:00Z", "connection reset".into(), false);
        assert_eq!(h.status, "OFFLINE");
        assert!(h.is_offline());
        assert_eq!(h.offline_since.as_deref(), Some("2026-12-08T00:01:00Z"));

        // Further failures preserve original offline_since timestamp.
        h.record_failure("2026-12-08T00:02:00Z", "still down".into(), false);
        assert_eq!(h.offline_since.as_deref(), Some("2026-12-08T00:01:00Z"));

        // Single successful probe immediately brings it back ONLINE.
        h.record_success("2026-12-08T00:03:00Z");
        assert_eq!(h.status, "ONLINE");
        assert!(!h.is_offline());
        assert_eq!(h.consecutive_failures, 0);
        assert_eq!(h.offline_since, None);
        assert_eq!(h.last_error, None);
    }
}

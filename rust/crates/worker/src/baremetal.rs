//! Single-node bare-metal Docker + Huawei Ascend NPU scheduler driver.
//!
//! Coordinates durable NPU leases under an exclusive `flock`, checks real-time
//! external NPU occupancy via `npu-smi info`, launches detached Docker containers
//! with explicit ownership labels and `ASCEND_RT_VISIBLE_DEVICES`, and projects
//! container lifecycle onto exact scheduler observations and capacity snapshots.
#![forbid(unsafe_code)]

use ml_exp_core::{
    baremetal::{
        HostResources, LaunchPlan, NpuInventory, build_capacity_document, parse_npu_smi,
        select_free_npus,
    },
    slurm::{self, helper},
};
use ml_exp_io::{
    directory::{Directory, FileLock, LockOptions, Wait},
    process,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    io,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

mod capacity;
mod containers;
mod jobs;
mod leases;
pub use capacity::capacity;
use containers::{Left, after_failed_run, inspect_container, owns, remove_old_containers};
pub use jobs::{cancel, observe_sacct, observe_squeue, submit};
use jobs::{read_host_cpus, read_host_memory_bytes};
pub use leases::preflight_submit;
use leases::{
    build_container_verify_command, classify_container, parse_rfc3339_secs, reconcile_leases,
};

pub const ENV_CONFIG_PATH: &str = "ML_EXPD_BAREMETAL_CONFIG";
const LOCK_FILE: &str = ".baremetal.lock";
const STATE_FILE: &str = "baremetal-state.json";
const STATE_VERSION: u16 = 1;
const INITIAL_JOB_ID: u64 = 100_001;

const LABEL_JOB_ID: &str = "org.ml-expd.job_id";
const LABEL_JOB_NAME: &str = "org.ml-expd.job_name";
const LABEL_COMMENT: &str = "org.ml-expd.comment";
const LABEL_PARTITION: &str = "org.ml-expd.partition";
const LABEL_NPU_IDS: &str = "org.ml-expd.npu_ids";

/// Trusted bare-metal Docker + Ascend configuration stored inside the private
/// helper JSON file on the bare-metal host.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverConfig {
    pub state_root: PathBuf,
    pub node_name: String,
    pub partition: String,
    #[serde(default = "default_docker")]
    pub docker_program: PathBuf,
    #[serde(default = "default_npu_smi")]
    pub npu_smi_program: PathBuf,
    /// Optional subset of NPU IDs `ml-exp` is allowed to schedule on.
    /// When omitted, all healthy free NPUs reported by `npu-smi info` are eligible.
    #[serde(default)]
    pub allowed_npu_ids: Option<Vec<u32>>,
    /// HBM threshold (MB) above which an unleased NPU is considered externally busy.
    /// Ascend950DT firmware reserves ~4.8 GB even when idle, so default is 16384 MB.
    #[serde(default = "default_hbm_threshold")]
    pub hbm_busy_threshold_mb: u64,
    #[serde(default = "default_true")]
    pub privileged: bool,
    #[serde(default = "default_host")]
    pub network_mode: String,
    #[serde(default = "default_host")]
    pub ipc_mode: String,
    #[serde(default)]
    pub shm_size: Option<String>,
    #[serde(default)]
    pub enforce_resource_limits: bool,
    /// Host bind mounts (`host_path:container_path[:ro]`) for Ascend drivers,
    /// firmware, DCMI, npu-smi, hccn, urma_admin and read-only weights.
    #[serde(default)]
    pub host_binds: Vec<String>,
    /// Extra static environment variables injected into launched containers.
    #[serde(default)]
    pub extra_env: BTreeMap<String, String>,
}

fn default_docker() -> PathBuf {
    PathBuf::from("/usr/bin/docker")
}
fn default_npu_smi() -> PathBuf {
    PathBuf::from("/usr/local/bin/npu-smi")
}
fn default_hbm_threshold() -> u64 {
    16_384
}
fn default_true() -> bool {
    true
}
fn default_host() -> String {
    "host".into()
}

impl DriverConfig {
    pub fn validate(&self) -> io::Result<()> {
        for path in [
            &self.state_root,
            &self.docker_program,
            &self.npu_smi_program,
        ] {
            if !ml_exp_core::managed::absolute(path) {
                return Err(io::Error::other("baremetal path must be absolute"));
            }
        }
        if self.node_name.is_empty()
            || self.node_name.len() > 128
            || !self
                .node_name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
            || self.partition.is_empty()
            || self.partition.len() > 128
            || !self
                .partition
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        {
            return Err(io::Error::other("invalid baremetal node_name or partition"));
        }
        for bind in &self.host_binds {
            let parts: Vec<&str> = bind.split(':').collect();
            if !(2..=3).contains(&parts.len())
                || !parts[0].starts_with('/')
                || !parts[1].starts_with('/')
                || parts.get(2).is_some_and(|opt| *opt != "ro" && *opt != "rw")
                || bind.contains('\0')
            {
                return Err(io::Error::other("invalid baremetal host bind mount"));
            }
        }
        for (k, v) in &self.extra_env {
            if k.is_empty()
                || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || v.contains('\0')
            {
                return Err(io::Error::other("invalid baremetal extra_env"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TerminalRecord {
    raw_state: String,
    elapsed: String,
    exit_code: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct JobRecord {
    job_id: String,
    container_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    container_id: Option<String>,
    job_name: String,
    comment: String,
    partition: String,
    npu_ids: Vec<u32>,
    cpus: u32,
    memory_gb: Option<u32>,
    created_at: String,
    #[serde(default)]
    cancel_requested: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    terminal: Option<TerminalRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u16,
    next_job_id: u64,
    jobs: BTreeMap<String, JobRecord>,
    /// Active NPU leases: `npu_id -> job_id`.
    leases: BTreeMap<u32, String>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            version: STATE_VERSION,
            next_job_id: INITIAL_JOB_ID,
            jobs: BTreeMap::new(),
            leases: BTreeMap::new(),
        }
    }
}

struct ContainerInspect {
    status: String,
    exit_code: i32,
    oom_killed: bool,
    started_at: String,
    finished_at: String,
    label_job_id: String,
    label_job_name: String,
    label_comment: String,
    label_partition: String,
}

fn lock_state(cfg: &DriverConfig, create_dir: bool) -> io::Result<(Directory, FileLock)> {
    let dir = Directory::open(&cfg.state_root, create_dir)?;
    dir.require_private()?;
    let lock = dir.lock(
        OsStr::new(LOCK_FILE),
        LockOptions {
            create: true,
            wait: Wait::Until {
                deadline: Instant::now() + Duration::from_secs(15),
                cancelled: None,
            },
            ..Default::default()
        },
    )?;
    Ok((dir, lock))
}

fn read_state(dir: &Directory) -> io::Result<State> {
    if !dir.entry_exists(OsStr::new(STATE_FILE))? {
        return Ok(State::default());
    }
    let bytes = dir.read_regular(OsStr::new(STATE_FILE), 16 * 1024 * 1024)?;
    let state: State =
        serde_json::from_slice(&bytes).map_err(|_| io::Error::other("corrupt baremetal state"))?;
    if state.version != STATE_VERSION {
        return Err(io::Error::other("unsupported baremetal state version"));
    }
    Ok(state)
}

fn write_state(dir: &Directory, state: &State) -> io::Result<()> {
    let bytes = serde_json::to_vec(state)
        .map_err(|_| io::Error::other("failed encoding baremetal state"))?;
    dir.replace_regular(OsStr::new(STATE_FILE), &bytes)
}

pub fn initialize(cfg: &DriverConfig) -> io::Result<()> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, true)?;
    if !dir.entry_exists(OsStr::new(STATE_FILE))? {
        dir.publish_new(
            OsStr::new(STATE_FILE),
            &serde_json::to_vec(&State::default())
                .map_err(|_| io::Error::other("failed encoding baremetal state"))?,
        )?;
    }
    Ok(())
}

fn run_tool(
    program: &Path,
    args: &[String],
    cwd: &Path,
    timeout: Duration,
    cancelled: &AtomicBool,
) -> io::Result<process::Outcome> {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push(program.display().to_string());
    argv.extend(args.iter().cloned());
    let env = BTreeMap::from([
        (
            "PATH".into(),
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
        ),
        ("LANG".into(), "C".into()),
    ]);
    process::execute(process::Request {
        argv: &argv,
        cwd,
        environment: process::Environment::Replace(&env),
        stdin: process::Input::Null,
        stdout: process::Capture::Memory { limit: 1024 * 1024 },
        stderr: process::Capture::Memory { limit: 65536 },
        deadline: Instant::now() + timeout,
        termination_grace: Duration::from_secs(2),
        drain_grace: Duration::from_secs(1),
        cancelled,
    })
}

fn query_npu_smi(cfg: &DriverConfig, cancelled: &AtomicBool) -> io::Result<NpuInventory> {
    let outcome = run_tool(
        &cfg.npu_smi_program,
        &["info".into()],
        &cfg.state_root,
        Duration::from_secs(10),
        cancelled,
    )?;
    if outcome.exit_code != Some(0) || outcome.timed_out || outcome.cancelled {
        return Err(io::Error::other("npu-smi info failed"));
    }
    let text = String::from_utf8(outcome.stdout.bytes)
        .map_err(|_| io::Error::other("non-utf8 npu-smi output"))?;
    parse_npu_smi(&text).map_err(|e| io::Error::other(e.to_string()))
}

fn verify_docker_image(
    cfg: &DriverConfig,
    image: &str,
    expected_id: &str,
    cancelled: &AtomicBool,
) -> io::Result<()> {
    let args = vec![
        "image".into(),
        "inspect".into(),
        "--format".into(),
        "{{.Id}}|{{range .RepoDigests}}{{.}} {{end}}".into(),
        image.into(),
    ];
    let outcome = run_tool(
        &cfg.docker_program,
        &args,
        &cfg.state_root,
        Duration::from_secs(10),
        cancelled,
    )?;
    if outcome.exit_code != Some(0) || outcome.timed_out || outcome.cancelled {
        return Err(io::Error::other("docker image not present locally"));
    }
    let text = String::from_utf8(outcome.stdout.bytes)
        .map_err(|_| io::Error::other("invalid docker image inspect output"))?;
    let line = text.trim();
    let (id, digests) = line.split_once('|').unwrap_or((line, ""));
    let matches_id = id.trim() == expected_id;
    let matches_digest = digests.split_whitespace().any(|d| {
        d.rsplit_once('@')
            .is_some_and(|(_, sha)| sha == expected_id)
    });
    if !matches_id && !matches_digest {
        return Err(io::Error::other("docker image digest mismatch"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;

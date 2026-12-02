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

fn inspect_container(
    cfg: &DriverConfig,
    container_name: &str,
    cancelled: &AtomicBool,
) -> io::Result<Option<ContainerInspect>> {
    let format = format!(
        "{{{{.State.Status}}}}|{{{{.State.ExitCode}}}}|{{{{.State.OOMKilled}}}}|{{{{.State.StartedAt}}}}|{{{{.State.FinishedAt}}}}|{{{{index .Config.Labels \"{LABEL_JOB_ID}\"}}}}|{{{{index .Config.Labels \"{LABEL_JOB_NAME}\"}}}}|{{{{index .Config.Labels \"{LABEL_COMMENT}\"}}}}|{{{{index .Config.Labels \"{LABEL_PARTITION}\"}}}}"
    );
    let args = vec![
        "inspect".into(),
        "--type".into(),
        "container".into(),
        "--format".into(),
        format,
        container_name.into(),
    ];
    let outcome = run_tool(
        &cfg.docker_program,
        &args,
        &cfg.state_root,
        Duration::from_secs(10),
        cancelled,
    )?;
    if outcome.timed_out || outcome.cancelled {
        return Err(io::Error::other("docker inspect timed out"));
    }
    if outcome.exit_code != Some(0) {
        return Ok(None);
    }
    let text = String::from_utf8(outcome.stdout.bytes)
        .map_err(|_| io::Error::other("invalid docker inspect output"))?;
    let parts: Vec<&str> = text.trim_end_matches(['\r', '\n']).split('|').collect();
    if parts.len() != 9 {
        return Err(io::Error::other("malformed docker inspect fields"));
    }
    let exit_code = parts[1]
        .parse::<i32>()
        .map_err(|_| io::Error::other("invalid container exit code"))?;
    let oom_killed = parts[2] == "true";
    Ok(Some(ContainerInspect {
        status: parts[0].to_owned(),
        exit_code,
        oom_killed,
        started_at: parts[3].to_owned(),
        finished_at: parts[4].to_owned(),
        label_job_id: parts[5].to_owned(),
        label_job_name: parts[6].to_owned(),
        label_comment: parts[7].to_owned(),
        label_partition: parts[8].to_owned(),
    }))
}

fn parse_rfc3339_secs(raw: &str) -> Option<i64> {
    if raw.is_empty() || raw.starts_with("0001-01-01") {
        return None;
    }
    OffsetDateTime::parse(raw, &Rfc3339)
        .ok()
        .map(|dt| dt.unix_timestamp())
}

fn format_elapsed(started_at: &str, finished_at: &str) -> String {
    let Some(start) = parse_rfc3339_secs(started_at) else {
        return "00:00:00".into();
    };
    let end = parse_rfc3339_secs(finished_at)
        .unwrap_or_else(|| OffsetDateTime::now_utc().unix_timestamp());
    let secs = (end - start).max(0) as u64;
    let hours = secs / 3600;
    let minutes = (secs % 3600) / 60;
    let seconds = secs % 60;
    format!("{hours:02}:{minutes:02}:{seconds:02}")
}

fn classify_container(
    record: &JobRecord,
    inspected: &ContainerInspect,
) -> (String, String, String, bool) {
    let elapsed = format_elapsed(&inspected.started_at, &inspected.finished_at);
    let code = inspected.exit_code.max(0);
    match inspected.status.as_str() {
        "created" => ("PENDING".into(), "00:00:00".into(), "0:0".into(), false),
        "running" | "restarting" | "paused" => ("RUNNING".into(), elapsed, "0:0".into(), false),
        "exited" | "dead" | "removing" => {
            let (raw_state, exit_str) = if record.cancel_requested {
                ("CANCELLED".into(), format!("{code}:0"))
            } else if inspected.oom_killed {
                ("OUT_OF_MEMORY".into(), format!("{code}:0"))
            } else if code == 0 {
                ("COMPLETED".into(), "0:0".into())
            } else {
                ("FAILED".into(), format!("{code}:0"))
            };
            (raw_state, elapsed, exit_str, true)
        }
        _ => ("UNKNOWN".into(), elapsed, format!("{code}:0"), false),
    }
}

/// Reconcile every leased job against live Docker status, releasing leases of
/// any container that has already exited or disappeared.
fn reconcile_leases(cfg: &DriverConfig, state: &mut State, cancelled: &AtomicBool) -> bool {
    let leased_jobs: BTreeSet<String> = state.leases.values().cloned().collect();
    let mut changed = false;
    for job_id in leased_jobs {
        let Some(record) = state.jobs.get(&job_id).cloned() else {
            state.leases.retain(|_, v| v != &job_id);
            changed = true;
            continue;
        };
        if record.terminal.is_some() {
            state.leases.retain(|_, v| v != &job_id);
            changed = true;
            continue;
        }
        match inspect_container(cfg, &record.container_name, cancelled) {
            Ok(Some(inspected)) => {
                let (raw_state, elapsed, exit_code, terminal) =
                    classify_container(&record, &inspected);
                if terminal {
                    if let Some(slot) = state.jobs.get_mut(&job_id) {
                        slot.terminal = Some(TerminalRecord {
                            raw_state,
                            elapsed,
                            exit_code,
                        });
                    }
                    state.leases.retain(|_, v| v != &job_id);
                    changed = true;
                }
            }
            Ok(None) => {
                // Container disappeared externally; release its lease so NPUs are not stuck.
                if let Some(slot) = state.jobs.get_mut(&job_id) {
                    slot.terminal = Some(TerminalRecord {
                        raw_state: if slot.cancel_requested {
                            "CANCELLED".into()
                        } else {
                            "FAILED".into()
                        },
                        elapsed: "00:00:00".into(),
                        exit_code: "1:0".into(),
                    });
                }
                state.leases.retain(|_, v| v != &job_id);
                changed = true;
            }
            Err(_) => {
                // Conservative: keep lease if docker inspect temporarily failed.
            }
        }
    }
    changed
}

/// Called by `slurm-helper` BEFORE `ledger.rs` commits `START`.
/// Rejecting here when NPUs are busy or the image is absent prevents false
/// `RECONCILE_REQUIRED` actions.
pub fn preflight_submit(
    cfg: &DriverConfig,
    helper_root: &Path,
    request: &helper::Request,
    cancelled: &AtomicBool,
) -> Result<(), helper::Rejection> {
    let intent = request.intent();
    let script_path = helper_root
        .join(&intent.scope.project)
        .join("runs")
        .join(&intent.scope.run_id)
        .join(format!(".submission-{}", intent.scope.attempt_id))
        .join("job.sbatch");
    let Ok(bytes) = std::fs::read(&script_path) else {
        // Missing ledger will be handled by `slurm::Helper` directly.
        return Ok(());
    };
    if helper::sha256_bytes(&bytes) != intent.script_sha256 {
        return Ok(());
    }
    let Ok(plan) = LaunchPlan::decode(&bytes) else {
        return Err(helper::Rejection::UnsupportedOperation);
    };
    let Ok((dir, _lock)) = lock_state(cfg, false) else {
        return Err(helper::Rejection::CapacityFull);
    };
    let Ok(mut state) = read_state(&dir) else {
        return Err(helper::Rejection::CapacityFull);
    };
    if reconcile_leases(cfg, &mut state, cancelled) {
        let _ = write_state(&dir, &state);
    }
    if verify_docker_image(cfg, &plan.image, &plan.image_id, cancelled).is_err() {
        return Err(helper::Rejection::UnsupportedOperation);
    }
    let Ok(inventory) = query_npu_smi(cfg, cancelled) else {
        return Err(helper::Rejection::CapacityFull);
    };
    let leased: BTreeSet<u32> = state.leases.keys().copied().collect();
    select_free_npus(
        &inventory,
        cfg.allowed_npu_ids.as_deref(),
        &leased,
        plan.npus,
        cfg.hbm_busy_threshold_mb,
    )
    .map(|_| ())
    .map_err(|_| helper::Rejection::CapacityFull)
}

fn build_container_verify_command(plan: &LaunchPlan) -> io::Result<String> {
    let attempt_path = format!("{}/attempt.json", plan.attempt_dir);
    let mut script = format!(
        "set -eu\nif ! printf '%s  %s\\n' {} {} | sha256sum --check --status; then\n  printf '%s\\n' 'ML_EXPD_STAGING=FAILED code=ATTEMPT_VERIFICATION_FAILED' >&2\n  exit 78\nfi\nprintf '%s\\n' ML_EXPD_STAGING=READY\n",
        slurm::shell_quote(&plan.attempt_sha256[7..])
            .map_err(|_| io::Error::other("invalid attempt hash"))?,
        slurm::shell_quote(&attempt_path).map_err(|_| io::Error::other("invalid attempt path"))?,
    );
    if let Some(worker_sha) = &plan.worker_sha256 {
        script.push_str(&format!(
            "if ! printf '%s  %s\\n' {} {} | sha256sum --check --status; then\n  printf '%s\\n' 'ML_EXPD_WORKER=FAILED code=WORKER_VERIFICATION_FAILED' >&2\n  exit 78\nfi\nprintf '%s\\n' ML_EXPD_WORKER=VERIFIED\n",
            slurm::shell_quote(&worker_sha[7..])
                .map_err(|_| io::Error::other("invalid worker hash"))?,
            slurm::shell_quote(&plan.worker_path)
                .map_err(|_| io::Error::other("invalid worker path"))?,
        ));
    }
    let exec_cmd =
        slurm::shell_join(&plan.command).map_err(|_| io::Error::other("invalid launch command"))?;
    script.push_str(&format!("exec {exec_cmd}\n"));
    Ok(script)
}

/// Invoked as `sbatch_program` by `ledger.rs`.
/// Reads the frozen `LaunchPlan` JSON from `plan_bytes`, allocates free NPUs,
/// starts a detached Ascend Docker container, and returns the numeric `job_id`.
pub fn submit(
    cfg: &DriverConfig,
    job_name: &str,
    comment: &str,
    plan_bytes: &[u8],
    cancelled: &AtomicBool,
) -> io::Result<String> {
    cfg.validate()?;
    let plan = LaunchPlan::decode(plan_bytes)
        .map_err(|e| io::Error::other(format!("invalid baremetal launch plan: {e}")))?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let _ = reconcile_leases(cfg, &mut state, cancelled);

    verify_docker_image(cfg, &plan.image, &plan.image_id, cancelled)?;
    let inventory = query_npu_smi(cfg, cancelled)?;
    let leased: BTreeSet<u32> = state.leases.keys().copied().collect();
    let chosen_npus = select_free_npus(
        &inventory,
        cfg.allowed_npu_ids.as_deref(),
        &leased,
        plan.npus,
        cfg.hbm_busy_threshold_mb,
    )
    .map_err(|_| io::Error::other("insufficient free Ascend NPUs"))?;

    let job_id = state.next_job_id.to_string();
    state.next_job_id = state
        .next_job_id
        .checked_add(1)
        .ok_or_else(|| io::Error::other("job_id overflow"))?;
    let container_name = format!("ml-expd-job-{job_id}");
    let npu_csv = chosen_npus
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let now = OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|_| io::Error::other("clock format"))?;

    let record = JobRecord {
        job_id: job_id.clone(),
        container_name: container_name.clone(),
        container_id: None,
        job_name: job_name.to_owned(),
        comment: comment.to_owned(),
        partition: cfg.partition.clone(),
        npu_ids: chosen_npus.clone(),
        cpus: plan.cpus,
        memory_gb: plan.memory_gb,
        created_at: now,
        cancel_requested: false,
        terminal: None,
    };

    // Reserve leases durably before launching the container.
    for &npu in &chosen_npus {
        state.leases.insert(npu, job_id.clone());
    }
    state.jobs.insert(job_id.clone(), record);
    write_state(&dir, &state)?;

    let mut args: Vec<String> = vec![
        "run".into(),
        "-d".into(),
        "--name".into(),
        container_name.clone(),
        "--label".into(),
        format!("{LABEL_JOB_ID}={job_id}"),
        "--label".into(),
        format!("{LABEL_JOB_NAME}={job_name}"),
        "--label".into(),
        format!("{LABEL_COMMENT}={comment}"),
        "--label".into(),
        format!("{LABEL_PARTITION}={}", cfg.partition),
        "--label".into(),
        format!("{LABEL_NPU_IDS}={npu_csv}"),
        "--network".into(),
        cfg.network_mode.clone(),
        "--ipc".into(),
        cfg.ipc_mode.clone(),
    ];
    if let Some(shm) = &cfg.shm_size {
        args.extend(["--shm-size".into(), shm.clone()]);
    }
    if cfg.privileged {
        args.push("--privileged".into());
    } else {
        for &npu in &chosen_npus {
            args.extend(["--device".into(), format!("/dev/davinci{npu}")]);
        }
        args.extend([
            "--device".into(),
            "/dev/davinci_manager".into(),
            "--device".into(),
            "/dev/hisi_hdc".into(),
        ]);
    }
    if cfg.enforce_resource_limits {
        args.extend(["--cpus".into(), plan.cpus.to_string()]);
        if let Some(mem_gb) = plan.memory_gb {
            args.extend(["--memory".into(), format!("{mem_gb}g")]);
        }
    }
    args.extend([
        "-e".into(),
        format!("ASCEND_RT_VISIBLE_DEVICES={npu_csv}"),
        "-e".into(),
        format!("ASCEND_VISIBLE_DEVICES={npu_csv}"),
    ]);
    for (k, v) in &cfg.extra_env {
        args.extend(["-e".into(), format!("{k}={v}")]);
    }
    for bind in &cfg.host_binds {
        args.extend(["-v".into(), bind.clone()]);
    }
    args.extend([
        "-v".into(),
        format!("{}:{}", plan.mount_root, plan.mount_root),
    ]);
    for ds_root in &plan.dataset_roots {
        args.extend(["-v".into(), format!("{ds_root}:{ds_root}:ro")]);
    }
    let verify_cmd = build_container_verify_command(&plan)?;
    args.extend([
        "-w".into(),
        plan.workdir.clone(),
        "--entrypoint".into(),
        "/bin/sh".into(),
        plan.image.clone(),
        "-c".into(),
        verify_cmd,
    ]);

    let outcome = run_tool(
        &cfg.docker_program,
        &args,
        &cfg.state_root,
        Duration::from_secs(60),
        cancelled,
    )?;
    if outcome.exit_code != Some(0) || outcome.timed_out || outcome.cancelled {
        // Roll back the reserved lease if docker run failed to create the container.
        state.leases.retain(|_, v| v != &job_id);
        state.jobs.remove(&job_id);
        let _ = write_state(&dir, &state);
        return Err(io::Error::other("docker run failed"));
    }

    let container_id = String::from_utf8_lossy(&outcome.stdout.bytes)
        .trim()
        .to_owned();
    if let Some(slot) = state.jobs.get_mut(&job_id) {
        slot.container_id = (!container_id.is_empty()).then_some(container_id);
    }
    write_state(&dir, &state)?;
    Ok(job_id)
}

struct ObservedJob {
    record: JobRecord,
    raw_state: String,
    elapsed: String,
    exit_code: String,
    terminal: bool,
}

fn observe_record(
    cfg: &DriverConfig,
    dir: &Directory,
    state: &mut State,
    job_id: &str,
    cancelled: &AtomicBool,
) -> io::Result<Option<ObservedJob>> {
    let Some(record) = state.jobs.get(job_id).cloned() else {
        return Ok(None);
    };
    if let Some(term) = &record.terminal {
        return Ok(Some(ObservedJob {
            record: record.clone(),
            raw_state: term.raw_state.clone(),
            elapsed: term.elapsed.clone(),
            exit_code: term.exit_code.clone(),
            terminal: true,
        }));
    }
    let Some(inspected) = inspect_container(cfg, &record.container_name, cancelled)? else {
        // Container disappeared without prior terminal record.
        let term = TerminalRecord {
            raw_state: if record.cancel_requested {
                "CANCELLED".into()
            } else {
                "FAILED".into()
            },
            elapsed: "00:00:00".into(),
            exit_code: "1:0".into(),
        };
        if let Some(slot) = state.jobs.get_mut(job_id) {
            slot.terminal = Some(term.clone());
        }
        state.leases.retain(|_, v| v != job_id);
        write_state(dir, state)?;
        return Ok(Some(ObservedJob {
            record,
            raw_state: term.raw_state,
            elapsed: term.elapsed,
            exit_code: term.exit_code,
            terminal: true,
        }));
    };
    if inspected.label_job_id != record.job_id
        || inspected.label_job_name != record.job_name
        || inspected.label_comment != record.comment
        || inspected.label_partition != record.partition
    {
        return Err(io::Error::other("container ownership labels mismatch"));
    }
    let (raw_state, elapsed, exit_code, terminal) = classify_container(&record, &inspected);
    if terminal {
        if let Some(slot) = state.jobs.get_mut(job_id) {
            slot.terminal = Some(TerminalRecord {
                raw_state: raw_state.clone(),
                elapsed: elapsed.clone(),
                exit_code: exit_code.clone(),
            });
        }
        state.leases.retain(|_, v| v != job_id);
        write_state(dir, state)?;
    }
    Ok(Some(ObservedJob {
        record,
        raw_state,
        elapsed,
        exit_code,
        terminal,
    }))
}

/// Emits one exact `sacct -X -n -P -o JobIDRaw,JobName,Comment,Partition,State,Elapsed,ExitCode` row.
pub fn observe_sacct(
    cfg: &DriverConfig,
    job_id: &str,
    cancelled: &AtomicBool,
) -> io::Result<String> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let Some(observed) = observe_record(cfg, &dir, &mut state, job_id, cancelled)? else {
        return Ok(String::new());
    };
    Ok(format!(
        "{}|{}|{}|{}|{}|{}|{}\n",
        observed.record.job_id,
        observed.record.job_name,
        observed.record.comment,
        observed.record.partition,
        observed.raw_state,
        observed.elapsed,
        observed.exit_code
    ))
}

/// Emits one exact `squeue -h -o %i|%j|%k|%P|%T|%M|0:0|%R` row if the container is active.
pub fn observe_squeue(
    cfg: &DriverConfig,
    job_id: &str,
    cancelled: &AtomicBool,
) -> io::Result<String> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let Some(observed) = observe_record(cfg, &dir, &mut state, job_id, cancelled)? else {
        return Ok(String::new());
    };
    if observed.terminal {
        return Ok(String::new());
    }
    let ObservedJob {
        record,
        raw_state,
        elapsed,
        ..
    } = observed;
    Ok(format!(
        "{}|{}|{}|{}|{}|{}|0:0|None\n",
        record.job_id, record.job_name, record.comment, record.partition, raw_state, elapsed
    ))
}

/// Stops the Docker container for `job_id`, marks cancel intent, and releases its NPU lease.
/// Falls back to `docker kill` if `docker stop -t 5` fails, times out, or leaves the container running.
pub fn cancel(cfg: &DriverConfig, job_id: &str, cancelled: &AtomicBool) -> io::Result<()> {
    cfg.validate()?;
    let (dir, _lock) = lock_state(cfg, false)?;
    let mut state = read_state(&dir)?;
    let Some(record) = state.jobs.get_mut(job_id) else {
        return Ok(());
    };
    record.cancel_requested = true;
    let container_name = record.container_name.clone();
    write_state(&dir, &state)?;

    let _ = run_tool(
        &cfg.docker_program,
        &[
            "stop".into(),
            "-t".into(),
            "5".into(),
            container_name.clone(),
        ],
        &cfg.state_root,
        Duration::from_secs(10),
        cancelled,
    );

    let still_active =
        |status: &str| matches!(status, "running" | "restarting" | "paused" | "created");
    if let Ok(Some(inspected)) = inspect_container(cfg, &container_name, cancelled) {
        if still_active(inspected.status.as_str()) {
            let _ = run_tool(
                &cfg.docker_program,
                &["kill".into(), container_name.clone()],
                &cfg.state_root,
                Duration::from_secs(10),
                cancelled,
            );
            for _ in 0..10 {
                match inspect_container(cfg, &container_name, cancelled) {
                    Ok(Some(after)) if still_active(after.status.as_str()) => {
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    _ => break,
                }
            }
        }
    }

    if let Some(observed) = observe_record(cfg, &dir, &mut state, job_id, cancelled)? {
        if !observed.terminal {
            return Err(io::Error::other(format!(
                "container {container_name} is still {} after docker stop + kill",
                observed.raw_state
            )));
        }
    }
    Ok(())
}

fn read_host_cpus() -> u64 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1)
}

fn read_host_memory_bytes() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    fn fake_npu_smi_body(busy_npu1: bool) -> String {
        let proc1 = if busy_npu1 {
            "| 1                         | 9999          | python3            | 60000                 | 12                      |"
        } else {
            "| No running processes found in NPU 1                                                                              |"
        };
        format!(
            "#!/bin/sh\ncat <<'EOF'\n\
+------------------------------------------------------------------------------------------------------------------+\n\
| npu-smi 25.1.rc3                                 Version: 25.1.rc3                                               |\n\
+--------+------------------+---------------+----------------------------------------------------------------------+\n\
| NPU ID | Name             | Health        | Power(W)              Temp(C)                  Hugepages-Usage(page) |\n\
|        |                  | Bus-Id        | NPU Util(%)           Memory-Usage(MB)         HBM-Usage(MB)         |\n\
+========+==================+===============+======================================================================+\n\
| 0      | Ascend950DT      | OK            | 390.6                 51                       0     / 0             |\n\
|        |                  | NA            | 0                     0     / 0                4818  / 98304         |\n\
+===========================+===============+======================================================================+\n\
| 1      | Ascend950DT      | OK            | 392.5                 50                       0     / 0             |\n\
|        |                  | NA            | 0                     0     / 0                4817  / 98304         |\n\
+===========================+===============+======================================================================+\n\
+---------------------------+---------------+----------------------------------------------------------------------+\n\
| NPU ID                    | Process id    | Process name       | Process memory(MB)    | Process id in container |\n\
+===========================+===============+======================================================================+\n\
| No running processes found in NPU 0                                                                              |\n\
+===========================+===============+======================================================================+\n\
{proc1}\n\
+===========================+===============+======================================================================+\n\
EOF\n"
        )
    }

    #[test]
    fn baremetal_docker_lifecycle_allocates_npus_observes_and_cancels() {
        let tmp = tempfile::tempdir().unwrap();
        let state_root = tmp.path().join("bm-state");
        let docker_db = tmp.path().join("docker-db");
        std::fs::create_dir_all(&docker_db).unwrap();
        let image_sha = format!("sha256:{}", "a".repeat(64));
        let docker = write_script(
            tmp.path(),
            "fake-docker",
            &format!(
                r#"#!/bin/sh
set -eu
db="{db}"
cmd="$1"
shift
case "$cmd" in
  image)
    echo "{img}|"
    ;;
  run)
    name=""
    labels=""
    npu_env=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --name) name="$2"; shift 2 ;;
        --label) labels="$labels|$2"; shift 2 ;;
        -e)
          case "$2" in
            ASCEND_RT_VISIBLE_DEVICES=*) npu_env="$2" ;;
          esac
          shift 2 ;;
        *) shift ;;
      esac
    done
    echo "running|0|false|2026-12-02T00:00:00Z|0001-01-01T00:00:00Z$labels" > "$db/$name.state"
    echo "$npu_env" > "$db/$name.env"
    echo "cid-$name"
    ;;
  inspect)
    # last arg is container name
    for arg in "$@"; do last="$arg"; done
    if [ ! -f "$db/$last.state" ]; then exit 1; fi
    raw="$(cat "$db/$last.state")"
    status="$(echo "$raw" | cut -d'|' -f1)"
    code="$(echo "$raw" | cut -d'|' -f2)"
    oom="$(echo "$raw" | cut -d'|' -f3)"
    start="$(echo "$raw" | cut -d'|' -f4)"
    fin="$(echo "$raw" | cut -d'|' -f5)"
    jid="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.job_id=//p')"
    jname="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.job_name=//p')"
    comm="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.comment=//p')"
    part="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.partition=//p')"
    printf '%s|%s|%s|%s|%s|%s|%s|%s|%s\n' "$status" "$code" "$oom" "$start" "$fin" "$jid" "$jname" "$comm" "$part"
    ;;
  stop)
    for arg in "$@"; do last="$arg"; done
    if [ -f "$db/$last.state" ]; then
      sed -i 's/^running|0|/exited|143|/' "$db/$last.state"
    fi
    ;;
esac
"#,
                db = docker_db.display(),
                img = image_sha
            ),
        );
        // NPU 1 is externally busy, NPU 0 is free.
        let npu_smi = write_script(tmp.path(), "fake-npu-smi", &fake_npu_smi_body(true));
        let cfg = DriverConfig {
            state_root: state_root.clone(),
            node_name: "hidevlab-bj".into(),
            partition: "ascend950dt".into(),
            docker_program: docker,
            npu_smi_program: npu_smi,
            allowed_npu_ids: Some(vec![0, 1]),
            hbm_busy_threshold_mb: 16_384,
            privileged: true,
            network_mode: "host".into(),
            ipc_mode: "host".into(),
            shm_size: None,
            enforce_resource_limits: false,
            host_binds: vec!["/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro".into()],
            extra_env: BTreeMap::from([("HCCL_WHITELIST_DISABLE".into(), "1".into())]),
        };
        initialize(&cfg).unwrap();
        let cancel_flag = AtomicBool::new(false);

        let plan = LaunchPlan {
            format: ml_exp_core::baremetal::LAUNCH_FORMAT.into(),
            job_name: "r1--attempt-001".into(),
            submission_marker: "ml-exp-sub-00000000000000000000000000000001".into(),
            image: "mindspeed-mm:v26.2.0".into(),
            image_id: image_sha.clone(),
            npus: 1,
            cpus: 8,
            memory_gb: Some(32),
            walltime_seconds: 600,
            mount_root: "/mnt/share/ml-exp".into(),
            run_dir: "/mnt/share/ml-exp/runs/demo/r1".into(),
            attempt_dir: "/mnt/share/ml-exp/runs/demo/r1/attempts/attempt-001".into(),
            attempt_sha256: image_sha.clone(),
            worker_path: "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
            worker_sha256: Some(image_sha),
            workdir: "/mnt/share/ml-exp/delivered/code/source.0/code".into(),
            dataset_roots: vec![],
            command: vec![
                "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
                "managed-launch".into(),
            ],
        };
        let encoded = plan.encode().unwrap();

        // Requesting 1 NPU succeeds and picks NPU 0 (since NPU 1 is externally busy).
        let job_id = submit(
            &cfg,
            "r1--attempt-001",
            "ml-exp-sub-00000000000000000000000000000001",
            encoded.as_bytes(),
            &cancel_flag,
        )
        .unwrap();
        assert_eq!(job_id, "100001");
        let env_written =
            std::fs::read_to_string(docker_db.join("ml-expd-job-100001.env")).unwrap();
        assert_eq!(env_written.trim(), "ASCEND_RT_VISIBLE_DEVICES=0");

        // Second 1-NPU job fails because NPU 0 is leased and NPU 1 is externally busy.
        assert!(
            submit(
                &cfg,
                "r2--attempt-001",
                "ml-exp-sub-00000000000000000000000000000002",
                encoded.as_bytes(),
                &cancel_flag,
            )
            .is_err()
        );

        // Observe running state via sacct & squeue formats.
        let sacct = observe_sacct(&cfg, &job_id, &cancel_flag).unwrap();
        assert!(sacct.contains("|RUNNING|"));
        let squeue = observe_squeue(&cfg, &job_id, &cancel_flag).unwrap();
        assert!(squeue.contains("|RUNNING|"));

        // Capacity reports 2 total, 2 allocated (0=ml-exp, 1=external), 0 free.
        let cap = capacity(&cfg, &cancel_flag).unwrap();
        assert_eq!(cap["resources"]["gpus"]["total"], 2);
        assert_eq!(cap["resources"]["gpus"]["unallocated"], 0);
        assert_eq!(cap["ascend"]["devices"][0]["owner"], "ml-exp");
        assert_eq!(cap["ascend"]["devices"][1]["owner"], "external");

        // Cancel stops container, reports CANCELLED, and releases NPU 0!
        cancel(&cfg, &job_id, &cancel_flag).unwrap();
        let sacct_after = observe_sacct(&cfg, &job_id, &cancel_flag).unwrap();
        assert!(sacct_after.contains("|CANCELLED|"));
        assert!(
            observe_squeue(&cfg, &job_id, &cancel_flag)
                .unwrap()
                .is_empty()
        );

        let cap_after = capacity(&cfg, &cancel_flag).unwrap();
        assert_eq!(cap_after["resources"]["gpus"]["unallocated"], 1);
        assert_eq!(cap_after["ascend"]["free_npu_ids"], serde_json::json!([0]));
    }

    #[test]
    fn cancel_falls_back_to_docker_kill_when_stop_fails_to_exit() {
        let tmp = tempfile::tempdir().unwrap();
        let state_root = tmp.path().join("state");
        let docker_db = tmp.path().join("docker_db");
        std::fs::create_dir_all(&docker_db).unwrap();
        let image_sha = format!("sha256:{}", "b".repeat(64));

        // Fake docker where `stop` fails (exit 1) and leaves container running,
        // while `kill` terminates it (exit code 137).
        let docker = write_script(
            tmp.path(),
            "fake-docker-stubborn",
            &format!(
                r#"#!/bin/sh
db="{db}"
cmd="$1"
shift
case "$cmd" in
  image)
    printf '%s|\n' "{img}"
    ;;
  run)
    name=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --name) name="$2"; shift 2 ;;
        --label)
          kv="$2"
          k="${{kv%%=*}}"
          v="${{kv#*=}}"
          case "$k" in
            org.ml-expd.job_id) jid="$v" ;;
            org.ml-expd.job_name) jname="$v" ;;
            org.ml-expd.comment) jcomment="$v" ;;
            org.ml-expd.partition) jpart="$v" ;;
          esac
          shift 2 ;;
        *) shift ;;
      esac
    done
    printf 'running|0|false|2026-04-17T00:00:00Z|0001-01-01T00:00:00Z|%s|%s|%s|%s\n' "$jid" "$jname" "$jcomment" "$jpart" > "$db/$name.state"
    printf 'cid-%s\n' "$name"
    ;;
  inspect)
    for arg in "$@"; do last="$arg"; done
    if [ -f "$db/$last.state" ]; then
      cat "$db/$last.state"
    else
      exit 1
    fi
    ;;
  stop)
    # Simulate stubborn container that ignores SIGTERM / stop failure.
    exit 1
    ;;
  kill)
    for arg in "$@"; do last="$arg"; done
    printf 'killed\n' > "$db/$last.killed"
    if [ -f "$db/$last.state" ]; then
      sed -i 's/^running|0|/exited|137|/' "$db/$last.state"
    fi
    ;;
esac
"#,
                db = docker_db.display(),
                img = image_sha
            ),
        );
        let npu_smi = write_script(tmp.path(), "fake-npu-smi", &fake_npu_smi_body(false));
        let cfg = DriverConfig {
            state_root,
            node_name: "hidevlab-bj".into(),
            partition: "ascend950dt".into(),
            docker_program: docker,
            npu_smi_program: npu_smi,
            allowed_npu_ids: Some(vec![0]),
            hbm_busy_threshold_mb: 16_384,
            privileged: true,
            network_mode: "host".into(),
            ipc_mode: "host".into(),
            shm_size: None,
            enforce_resource_limits: false,
            host_binds: vec![],
            extra_env: BTreeMap::new(),
        };
        initialize(&cfg).unwrap();
        let cancel_flag = AtomicBool::new(false);
        let plan = LaunchPlan {
            format: ml_exp_core::baremetal::LAUNCH_FORMAT.into(),
            job_name: "r2--attempt-001".into(),
            submission_marker: "ml-exp-sub-00000000000000000000000000000009".into(),
            image: "mindspeed-mm:v26.2.0".into(),
            image_id: image_sha.clone(),
            npus: 1,
            cpus: 8,
            memory_gb: Some(32),
            walltime_seconds: 600,
            mount_root: "/mnt/share/ml-exp".into(),
            run_dir: "/mnt/share/ml-exp/runs/demo/r2".into(),
            attempt_dir: "/mnt/share/ml-exp/runs/demo/r2/attempts/attempt-001".into(),
            attempt_sha256: image_sha.clone(),
            worker_path: "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
            worker_sha256: Some(image_sha),
            workdir: "/mnt/share/ml-exp/delivered/code/source.0/code".into(),
            dataset_roots: vec![],
            command: vec!["/bin/true".into()],
        };
        let encoded = plan.encode().unwrap();
        let job_id = submit(
            &cfg,
            "r2--attempt-001",
            "ml-exp-sub-00000000000000000000000000000009",
            encoded.as_bytes(),
            &cancel_flag,
        )
        .unwrap();
        cancel(&cfg, &job_id, &cancel_flag).unwrap();
        assert!(docker_db.join("ml-expd-job-100001.killed").exists());
        let sacct_after = observe_sacct(&cfg, &job_id, &cancel_flag).unwrap();
        assert!(sacct_after.contains("|CANCELLED|"), "{sacct_after}");
        let cap_after = capacity(&cfg, &cancel_flag).unwrap();
        assert_eq!(cap_after["resources"]["gpus"]["unallocated"], 1);
    }
}

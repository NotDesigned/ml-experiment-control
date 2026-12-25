//! Agent, Colab and RunPod subcommands.
use super::*;

#[derive(clap::Args)]
pub(crate) struct ProjectTarget {
    pub(crate) project: String,
    #[arg(long, default_value = "")]
    pub(crate) reason: String,
    /// Compare-and-swap against a revision returned by project list.
    #[arg(long)]
    pub(crate) expected_revision: Option<u64>,
}

#[derive(Subcommand)]
pub(crate) enum AgentCmd {
    /// List active agent executors, standby pools and pending work.
    #[command(visible_alias = "list")]
    Ls {
        /// Include idle offline and operator-hidden executors.
        #[arg(long)]
        all: bool,
    },
    /// Manage scoped `ml_exp_agt_...` agent authentication tokens.
    Token {
        #[command(subcommand)]
        command: AgentTokenCmd,
    },
    /// Gracefully stop an agent executor from claiming new jobs (pass `--resume` to re-enable).
    Drain {
        executor: String,
        /// Re-enable claiming on a previously drained agent executor.
        #[arg(long)]
        resume: bool,
    },
    /// Remotely trigger a zero-downtime worker binary upgrade (`drain` -> SHA-256 download -> in-place `exec()`) on online agent session(s).
    #[command(visible_alias = "update")]
    Upgrade {
        /// One or more agent executor IDs (e.g. `local-5090`).
        #[arg(required = true)]
        executors: Vec<String>,
    },
    /// Print a ready-to-paste Google Colab 1-cell bootstrap script (uses Colab Secrets, zero hardcoded tokens).
    ColabSnippet {
        /// Target executor ID or `auto` (works with exact and `--executor-prefix` tokens).
        #[arg(long, default_value = "auto")]
        executor: String,
        /// Canonical local work root on Colab.
        #[arg(long, default_value = "/content/ml-exp")]
        work_root: String,
        /// Optional GPU/TPU model guard (e.g. `A100`, `L4`, `T4`, `H100`, `TPU v5e1`, `TPU v6e1`).
        #[arg(long)]
        require_gpu_model: Option<String>,
        /// Override control-plane server URL (defaults to saved `ml-exp config` URL).
        #[arg(long)]
        server: Option<String>,
    },
    /// Headless Google Colab GPU & TPU provisioner and queue-driven auto-scaler via official `google-colab-cli`.
    Colab {
        #[command(subcommand)]
        command: AgentColabCmd,
    },
    /// Native RunPod On-Demand & Spot GPU Cloud provisioner, live marketplace pricing (`quote`), and queue-driven auto-scaler.
    Runpod {
        #[command(subcommand)]
        command: AgentRunpodCmd,
    },
    /// Serverless per-second GPU container provisioner and queue-driven auto-scaler via official `modal` (`H100`, `A100`, `L40S`, `L4`, `B200`).
    Modal {
        #[command(subcommand)]
        command: AgentModalCmd,
    },
}

#[derive(Subcommand)]
pub(crate) enum AgentColabCmd {
    /// Show Google Colab Compute Units balance, burn rate, and active assignments via `colab usage`.
    Usage {
        /// Path to official `colab` CLI binary (default `colab` or `COLAB_CLI_BIN`).
        #[arg(long, env = "COLAB_CLI_BIN", default_value = "colab")]
        colab_bin: String,
    },
    /// List active `colab sessions` alongside `ml-exp` agent pools.
    #[command(visible_alias = "list")]
    Ls {
        /// Path to official `colab` CLI binary.
        #[arg(long, env = "COLAB_CLI_BIN", default_value = "colab")]
        colab_bin: String,
    },
    /// Provision 1..N headless Google Colab GPU/TPU VMs (`colab new` + `colab exec` + auto `colab stop` on exit).
    Up {
        /// Colab GPU model (`T4`, `L4`, `G4`, `A100`, `H100`).
        #[arg(long, conflicts_with = "tpu")]
        gpu: Option<String>,
        /// Colab TPU model (`v5e1`, `v6e1`).
        #[arg(long, conflicts_with = "gpu")]
        tpu: Option<String>,
        /// Request Colab Pro/Pro+ high-RAM machine shape (`--high-mem`).
        #[arg(long)]
        high_mem: bool,
        /// Number of concurrent Colab VMs to spin up into the pool (1..=8, default `1`).
        #[arg(long, default_value_t = 1)]
        count: u32,
        /// Custom `colab` session name prefix (defaults to `ml-exp-<accel>`).
        #[arg(long)]
        session_prefix: Option<String>,
        /// Target executor ID or `auto` (resolves `colab-a100`, `colab-tpu-v5e1`, etc.).
        #[arg(long, default_value = "auto")]
        executor: String,
        /// Canonical local work root on Colab.
        #[arg(long, default_value = "/content/ml-exp")]
        work_root: String,
        /// Environment variable holding an existing `ml_exp_agt_...` token (auto-mints & revokes an ephemeral `colab-*` token if unset).
        #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
        token_env: String,
        /// Optional private file (`0600`) holding an existing `ml_exp_agt_...` token.
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// Proactive session deadline drain in hours (default `11.0`).
        #[arg(long, default_value_t = 11.0)]
        max_session_hours: f64,
        /// Auto-exit and stop Colab VM after this many idle minutes (default `15`).
        #[arg(long, default_value_t = 15)]
        idle_shutdown_minutes: u64,
        /// Keep the Colab VM running after exit instead of calling `colab stop`.
        #[arg(long)]
        keep: bool,
        /// Override control-plane HTTPS URL (defaults to saved `ml-exp config` URL).
        #[arg(long)]
        server: Option<String>,
        /// Path to official `colab` CLI binary.
        #[arg(long, env = "COLAB_CLI_BIN", default_value = "colab")]
        colab_bin: String,
    },
    /// Stop one or more Colab CLI sessions (`--all` stops all `ml-exp-*` sessions).
    Down {
        /// Session names to stop (from `ml-exp agent colab ls`).
        sessions: Vec<String>,
        /// Stop all active `ml-exp-*` Colab CLI sessions.
        #[arg(long)]
        all: bool,
        /// Path to official `colab` CLI binary.
        #[arg(long, env = "COLAB_CLI_BIN", default_value = "colab")]
        colab_bin: String,
    },
    /// Run a queue-driven headless Colab auto-scaler: advertises `STANDBY`, spins up GPU/TPU VMs when jobs queue, and tears them down when idle.
    Autoscale {
        /// Comma-separated `colab-*` executors to auto-scale (e.g. `colab-t4,colab-l4,colab-a100,colab-tpu-v5e1,colab-tpu-v6e1`).
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "colab-t4,colab-l4,colab-a100,colab-tpu-v5e1"
        )]
        executors: Vec<String>,
        /// Request Colab Pro/Pro+ high-RAM machine shape (`--high-mem`).
        #[arg(long)]
        high_mem: bool,
        /// Maximum concurrent Colab VMs managed by this autoscaler (default `2`).
        #[arg(long, default_value_t = 2)]
        max_vms: u32,
        /// Refuse scaling up new VMs if `colab usage` balance drops below this Compute Units floor.
        #[arg(long)]
        min_balance_cu: Option<f64>,
        /// Canonical local work root on Colab.
        #[arg(long, default_value = "/content/ml-exp")]
        work_root: String,
        /// Environment variable holding an existing `ml_exp_agt_...` token (auto-mints & revokes if unset).
        #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
        token_env: String,
        /// Optional private file (`0600`) holding an existing `ml_exp_agt_...` token.
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// Proactive session deadline drain in hours (default `11.0`).
        #[arg(long, default_value_t = 11.0)]
        max_session_hours: f64,
        /// Auto-exit and stop Colab VM after this many idle minutes (default `10`).
        #[arg(long, default_value_t = 10)]
        idle_shutdown_minutes: u64,
        /// Queue poll & STANDBY heartbeat interval in seconds (5..=60, default `10`).
        #[arg(long, default_value_t = 10)]
        poll_secs: u64,
        /// Override control-plane HTTPS URL (defaults to saved `ml-exp config` URL).
        #[arg(long)]
        server: Option<String>,
        /// Path to official `colab` CLI binary.
        #[arg(long, env = "COLAB_CLI_BIN", default_value = "colab")]
        colab_bin: String,
    },
}

#[derive(Subcommand)]
pub(crate) enum AgentRunpodCmd {
    /// Query live RunPod GPU marketplace stock, On-Demand `$/hr`, and Spot `$/hr` pricing (`RUNPOD_API_KEY`).
    Quote {
        /// Optional GPU filter (e.g. `H100`, `A100`, `L40S`, `4090`, `5090`).
        #[arg(long)]
        gpu: Option<String>,
        /// GPU count per Pod for stock & minimum bid lookup (default `1`).
        #[arg(long, default_value_t = 1)]
        gpus: u32,
        /// Cloud tier filter: `all`, `secure`, or `community` (default `all`).
        #[arg(long, default_value = "all")]
        cloud: String,
        /// RunPod API key (defaults to `RUNPOD_API_KEY` or `~/.runpod/config.toml`).
        #[arg(long, hide_env_values = true, env = "RUNPOD_API_KEY")]
        api_key: Option<String>,
    },
    /// Show RunPod USD account balance, live burn rate (`$/hr`), and active GPU Pods.
    Usage {
        /// RunPod API key (defaults to `RUNPOD_API_KEY` or `~/.runpod/config.toml`).
        #[arg(long, hide_env_values = true, env = "RUNPOD_API_KEY")]
        api_key: Option<String>,
    },
    /// List active RunPod GPU Pods alongside `ml-exp` `runpod-*` agent pools.
    #[command(visible_alias = "list")]
    Ls {
        /// RunPod API key (defaults to `RUNPOD_API_KEY` or `~/.runpod/config.toml`).
        #[arg(long, hide_env_values = true, env = "RUNPOD_API_KEY")]
        api_key: Option<String>,
    },
    /// Provision an On-Demand or `--spot` RunPod GPU Pod, attach it to `ml-exp`, and auto-terminate on idle/exit.
    Up {
        /// GPU model selector (e.g. `H100`, `H200`, `B200`, `A100`, `L40S`, `L4`, `5090`, `4090`).
        #[arg(long)]
        gpu: String,
        /// Number of GPUs inside the Pod (`1..=8`, default `1`).
        #[arg(long, default_value_t = 1)]
        gpus: u32,
        /// Rent an interruptible Spot GPU Pod (`podRentInterruptable`) instead of On-Demand.
        #[arg(long)]
        spot: bool,
        /// Maximum Spot bid in USD/GPU-hr (defaults to 1.05x current `minimumBidPrice`).
        #[arg(long)]
        max_bid: Option<f64>,
        /// Cloud tier: `secure`, `community`, or `all` (default `secure`).
        #[arg(long, default_value = "secure")]
        cloud: String,
        /// Container image URI (default PyTorch 2.4 CUDA 12.4 Ubuntu 22.04).
        #[arg(long, default_value = ml_exp_client::runpod::DEFAULT_RUNPOD_IMAGE)]
        image: String,
        /// Ephemeral container disk size in GB (default `80`).
        #[arg(long, default_value_t = 80)]
        disk_gb: u32,
        /// Optional persistent `/workspace` volume size in GB (default `0`).
        #[arg(long, default_value_t = 0)]
        volume_gb: u32,
        /// Target executor ID or `auto` (resolves `runpod-h100`, `runpod-rtx4090`, etc.).
        #[arg(long, default_value = "auto")]
        executor: String,
        /// Workspace root inside the Pod.
        #[arg(long, default_value = ml_exp_client::runpod::DEFAULT_RUNPOD_WORK_ROOT)]
        work_root: String,
        /// Environment variable holding an existing `ml_exp_agt_...` token (auto-mints & revokes if unset).
        #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
        token_env: String,
        /// Optional private file (`0600`) holding an existing `ml_exp_agt_...` token.
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// Auto-exit and terminate Pod after this many idle minutes (default `10`).
        #[arg(long, default_value_t = 10)]
        idle_shutdown_minutes: u64,
        /// Claim and run a single queued job, then exit and terminate the Pod immediately.
        #[arg(long)]
        once: bool,
        /// Return immediately after deploying the Pod. Nothing here watches it then: the Pod deletes itself when its agent exits, and `ml-exp agent runpod down` ends it earlier.
        #[arg(long)]
        detach: bool,
        /// Keep the RunPod Pod alive when this command or its agent exits. It bills until `ml-exp agent runpod down`.
        #[arg(long)]
        keep: bool,
        /// Override control-plane HTTPS URL (defaults to saved `ml-exp config` URL).
        #[arg(long)]
        server: Option<String>,
        /// RunPod API key (defaults to `RUNPOD_API_KEY` or `~/.runpod/config.toml`).
        #[arg(long, hide_env_values = true, env = "RUNPOD_API_KEY")]
        api_key: Option<String>,
    },
    /// Terminate one or more RunPod GPU Pods (`--all` terminates all `ml-exp-*` Pods).
    Down {
        /// RunPod Pod IDs to terminate (from `ml-exp agent runpod ls`).
        pods: Vec<String>,
        /// Terminate all active `ml-exp-*` RunPod Pods.
        #[arg(long)]
        all: bool,
        /// RunPod API key (defaults to `RUNPOD_API_KEY` or `~/.runpod/config.toml`).
        #[arg(long, hide_env_values = true, env = "RUNPOD_API_KEY")]
        api_key: Option<String>,
    },
    /// Run a queue-driven RunPod auto-scaler: advertises `STANDBY` + live USD balance/price, boots Pods on queued jobs, and terminates when idle.
    Autoscale {
        /// Comma-separated `runpod-*` executors to auto-scale.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "runpod-rtx4090,runpod-l40s,runpod-a100,runpod-h100"
        )]
        executors: Vec<String>,
        /// Use interruptible Spot GPU Pods instead of On-Demand.
        #[arg(long)]
        spot: bool,
        /// Optional Spot bid cap in USD/GPU-hr.
        #[arg(long)]
        max_bid: Option<f64>,
        /// Cloud tier: `secure`, `community`, or `all` (default `secure`).
        #[arg(long, default_value = "secure")]
        cloud: String,
        /// Container image URI.
        #[arg(long, default_value = ml_exp_client::runpod::DEFAULT_RUNPOD_IMAGE)]
        image: String,
        /// Container disk size in GB (default `80`).
        #[arg(long, default_value_t = 80)]
        disk_gb: u32,
        /// Maximum concurrent RunPod Pods managed by this autoscaler (default `2`).
        #[arg(long, default_value_t = 2)]
        max_pods: u32,
        /// Stop launching new Pods if RunPod account balance drops below this USD floor (default `2.0`).
        #[arg(long, default_value_t = 2.0)]
        min_balance_usd: f64,
        /// Workspace root inside each Pod.
        #[arg(long, default_value = ml_exp_client::runpod::DEFAULT_RUNPOD_WORK_ROOT)]
        work_root: String,
        /// Environment variable holding an existing `ml_exp_agt_...` token (auto-mints & revokes if unset).
        #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
        token_env: String,
        /// Optional private file (`0600`) holding an existing `ml_exp_agt_...` token.
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// Auto-exit and terminate each Pod after this many idle minutes (default `5`).
        #[arg(long, default_value_t = 5)]
        idle_shutdown_minutes: u64,
        /// Queue poll & STANDBY heartbeat interval in seconds (5..=60, default `10`).
        #[arg(long, default_value_t = 10)]
        poll_secs: u64,
        /// Override control-plane HTTPS URL (defaults to saved `ml-exp config` URL).
        #[arg(long)]
        server: Option<String>,
        /// RunPod API key (defaults to `RUNPOD_API_KEY` or `~/.runpod/config.toml`).
        #[arg(long, hide_env_values = true, env = "RUNPOD_API_KEY")]
        api_key: Option<String>,
    },
}

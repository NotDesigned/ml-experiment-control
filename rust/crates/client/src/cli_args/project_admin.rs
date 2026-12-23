//! Modal, token, project and config subcommands, and the Run selector.
use super::*;

#[derive(Subcommand)]
pub(crate) enum AgentModalCmd {
    /// List active `ml-exp-*` Modal serverless apps alongside `ml-exp` `modal-*` agent pools.
    #[command(visible_alias = "list")]
    Ls {
        /// Path to official `modal` CLI binary (default `modal` or `MODAL_CLI_BIN`).
        #[arg(long, env = "MODAL_CLI_BIN", default_value = "modal")]
        modal_bin: String,
    },
    /// Launch a sub-5s cold-start, per-second-billed Modal Serverless GPU container (`H100`, `H200`, `B200`, `A100`, `A100-80GB`, `L40S`, `L4`, `T4`).
    Up {
        /// Modal GPU model (`T4`, `L4`, `A10G`, `L40S`, `A100`, `A100-80GB`, `H100`, `H200`, `B200`).
        #[arg(long)]
        gpu: String,
        /// GPUs per container (`1..=8`, default `1`).
        #[arg(long, default_value_t = 1)]
        gpus: u32,
        /// CPU cores per container (default `8`).
        #[arg(long, default_value_t = 8)]
        cpus: u32,
        /// Memory in GB per container (default `64`).
        #[arg(long, default_value_t = 64)]
        memory_gb: u32,
        /// Maximum container lifetime (e.g. `4h`, `24h`; default `12h`).
        #[arg(long, default_value = "12h", value_parser = ml_exp_client::submit::parse_time)]
        timeout: u64,
        /// Target executor ID or `auto` (resolves `modal-h100`, `modal-a100-80gb`, etc.).
        #[arg(long, default_value = "auto")]
        executor: String,
        /// Ephemeral workspace root inside the Modal container.
        #[arg(long, default_value = ml_exp_client::modal::DEFAULT_MODAL_WORK_ROOT)]
        work_root: String,
        /// Optional custom container registry image (defaults to Debian Python 3.11 + PyTorch + `uv`).
        #[arg(long)]
        image: Option<String>,
        /// Optional persistent `modal.Volume` name mounted at `/vol` for dataset/HF caches.
        #[arg(long)]
        volume: Option<String>,
        /// Environment variable holding an existing `ml_exp_agt_...` token (auto-mints & revokes if unset).
        #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
        token_env: String,
        /// Optional private file (`0600`) holding an existing `ml_exp_agt_...` token.
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// Auto-exit container after this many idle minutes (default `2` to save per-second credits).
        #[arg(long, default_value_t = 2)]
        idle_shutdown_minutes: u64,
        /// Run a single queued job and immediately tear down the Modal container.
        #[arg(long)]
        once: bool,
        /// Pass `--detach` to `modal run` so the serverless container continues independently.
        #[arg(long)]
        detach: bool,
        /// Override control-plane HTTPS URL (defaults to saved `ml-exp config` URL).
        #[arg(long)]
        server: Option<String>,
        /// Path to official `modal` CLI binary.
        #[arg(long, env = "MODAL_CLI_BIN", default_value = "modal")]
        modal_bin: String,
    },
    /// Stop one or more active Modal serverless apps (`--all` stops all `ml-exp-*` apps).
    Down {
        /// Modal App IDs to stop (from `ml-exp agent modal ls`).
        apps: Vec<String>,
        /// Stop all active `ml-exp-*` Modal apps.
        #[arg(long)]
        all: bool,
        /// Path to official `modal` CLI binary.
        #[arg(long, env = "MODAL_CLI_BIN", default_value = "modal")]
        modal_bin: String,
    },
    /// Run a queue-driven Modal Serverless auto-scaler: advertises `STANDBY`, launches `--once` GPU containers on queued jobs, and bills strictly per second.
    Autoscale {
        /// Comma-separated `modal-*` executors to auto-scale.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "modal-l4,modal-l40s,modal-a100,modal-h100"
        )]
        executors: Vec<String>,
        /// Maximum concurrent Modal containers spawned by this autoscaler (default `4`).
        #[arg(long, default_value_t = 4)]
        max_containers: u32,
        /// CPU cores per spawned container (default `8`).
        #[arg(long, default_value_t = 8)]
        cpus: u32,
        /// Memory in GB per spawned container (default `64`).
        #[arg(long, default_value_t = 64)]
        memory_gb: u32,
        /// Maximum container walltime (default `12h`).
        #[arg(long, default_value = "12h", value_parser = ml_exp_client::submit::parse_time)]
        timeout: u64,
        /// Workspace root inside each Modal container.
        #[arg(long, default_value = ml_exp_client::modal::DEFAULT_MODAL_WORK_ROOT)]
        work_root: String,
        /// Optional custom container registry image.
        #[arg(long)]
        image: Option<String>,
        /// Optional persistent `modal.Volume` name mounted at `/vol`.
        #[arg(long)]
        volume: Option<String>,
        /// Environment variable holding an existing `ml_exp_agt_...` token (auto-mints & revokes if unset).
        #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
        token_env: String,
        /// Optional private file (`0600`) holding an existing `ml_exp_agt_...` token.
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// Idle timeout in minutes if no job claims immediately (default `2`).
        #[arg(long, default_value_t = 2)]
        idle_shutdown_minutes: u64,
        /// Queue poll & STANDBY heartbeat interval in seconds (5..=60, default `8`).
        #[arg(long, default_value_t = 8)]
        poll_secs: u64,
        /// Override control-plane HTTPS URL (defaults to saved `ml-exp config` URL).
        #[arg(long)]
        server: Option<String>,
        /// Path to official `modal` CLI binary.
        #[arg(long, env = "MODAL_CLI_BIN", default_value = "modal")]
        modal_bin: String,
    },
}

#[derive(Subcommand)]
pub(crate) enum AgentTokenCmd {
    /// Create a scoped agent token bound to one executor (`--executor`) or a prefix pool (`--executor-prefix`).
    Create {
        /// Bind token strictly to one executor ID (e.g. `colab-a100` or `local-5090`).
        #[arg(long, conflicts_with = "executor_prefix")]
        executor: Option<String>,
        /// Bind token to an executor prefix pool (e.g. `colab-` -> auto-registers `colab-a100`, `colab-l4`, `colab-t4`).
        #[arg(long, conflicts_with = "executor")]
        executor_prefix: Option<String>,
        /// Canonical absolute workspace root on the agent host (default `/content/ml-exp` ephemeral, `/var/lib/ml-exp-agent` persistent).
        #[arg(long)]
        work_root: Option<String>,
        /// Max GPUs/TPUs accepted per job on this executor (default `1`).
        #[arg(long, visible_alias = "max-tpus", default_value_t = 1)]
        max_gpus: u32,
        /// Max CPUs accepted per job (default `16`).
        #[arg(long, default_value_t = 16)]
        max_cpus: u32,
        /// Max RAM in GB accepted per job (default `128`).
        #[arg(long, default_value_t = 128)]
        max_memory_gb: u32,
        /// Max walltime per job (e.g. `24h`).
        #[arg(long, default_value = "24h", value_parser = ml_exp_client::submit::parse_time)]
        walltime: u64,
        /// Ephemeral disk host such as Google Colab (default; enables OSS checkpoint archiving and default pool size 4).
        #[arg(long, conflicts_with = "persistent")]
        ephemeral: bool,
        /// Persistent workstation host such as a local `2x RTX 5090` box (default pool size 1).
        #[arg(long, conflicts_with = "ephemeral")]
        persistent: bool,
        /// Refuse agent sessions whose GPU name does not contain this substring (e.g. `A100`).
        #[arg(long)]
        require_gpu_model: Option<String>,
        /// Max concurrent agent sessions allowed in this executor pool (default `4` ephemeral, `1` persistent).
        #[arg(long)]
        max_sessions: Option<u32>,
        /// Heartbeat lease TTL in seconds before an unresponsive agent's jobs transition to PREEMPTED (default `120`).
        #[arg(long, default_value_t = 120)]
        lease_ttl: u64,
        /// Optional human note describing this token.
        #[arg(long)]
        note: Option<String>,
    },
    /// List agent tokens (secrets redacted).
    #[command(visible_alias = "list")]
    Ls,
    /// Revoke an agent token and disconnect any live sessions using it.
    Revoke { token_id: String },
}

#[derive(Subcommand)]
pub(crate) enum Project {
    /// List registered projects and lifecycle audit events.
    List,
    /// Create or confirm a managed Project on the server; uploads no file.
    Create {
        project: String,
        #[arg(long)]
        title: Option<String>,
    },
    /// Register an approved manifest already on the daemon host; uploads no file.
    Register {
        /// Absolute daemon-host path, not a path on this client.
        manifest_path: String,
        #[arg(long)]
        expected_revision: Option<u64>,
    },
    /// Pause daemon tracking without stopping training jobs.
    Pause(ProjectTarget),
    /// Resume a paused project.
    Resume(ProjectTarget),
    /// Archive daemon tracking; requires a nonempty --reason.
    Archive(ProjectTarget),
    /// Restore an archived project to paused.
    Restore(ProjectTarget),
    /// Remove one registration; research files and jobs are unchanged.
    Unregister(ProjectTarget),
    /// Remove all registrations; research files and jobs are unchanged.
    UnregisterAll {
        #[arg(long, default_value = "")]
        reason: String,
        #[arg(long)]
        expected_revision: Option<u64>,
    },
}

impl Project {
    pub(crate) fn plan(&self) -> Result<projects::Plan, ml_exp_client::Error> {
        let (target, action) = match self {
            Self::List => return projects::plan(projects::Command::List),
            Self::Create { project, title } => {
                return projects::plan(projects::Command::Create {
                    project,
                    title: title.as_deref(),
                });
            }
            Self::Register {
                manifest_path,
                expected_revision,
            } => {
                return projects::plan(projects::Command::Register {
                    manifest_path,
                    expected_revision: *expected_revision,
                });
            }
            Self::UnregisterAll {
                reason,
                expected_revision,
            } => {
                return projects::plan(projects::Command::UnregisterAll {
                    reason,
                    expected_revision: *expected_revision,
                });
            }
            Self::Pause(t) => (t, projects::Action::Pause),
            Self::Resume(t) => (t, projects::Action::Resume),
            Self::Archive(t) => (t, projects::Action::Archive),
            Self::Restore(t) => (t, projects::Action::Restore),
            Self::Unregister(t) => (t, projects::Action::Unregister),
        };
        projects::plan(projects::Command::Change {
            project: &target.project,
            action,
            reason: &target.reason,
            expected_revision: target.expected_revision,
        })
    }
}

#[derive(Subcommand)]
pub(crate) enum Config {
    Set {
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// The Project `submit` uses when none is given.
        #[arg(long)]
        project: Option<String>,
        /// The executor `submit` uses when none is given.
        #[arg(long)]
        executor: Option<String>,
        /// Opt in (`true`) or out (`false`) of ambient `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` / `NO_PROXY`.
        #[arg(long)]
        use_system_proxy: Option<bool>,
    },
    Show,
}

pub(crate) fn parse_attempt_arg(raw: &str) -> Result<String, String> {
    Ok(ml_exp_client::submit::normalize_attempt_id(raw))
}

#[derive(clap::Args)]
pub(crate) struct Target {
    /// Original private experiment JSON state.
    #[arg(long)]
    pub(crate) state: Option<PathBuf>,
    #[arg(long)]
    pub(crate) project: Option<String>,
    #[arg(long)]
    pub(crate) run: Option<String>,
    /// Attempt identity (`attempt-001` or short numeric `1`).
    #[arg(long, value_parser = parse_attempt_arg)]
    pub(crate) attempt: Option<String>,
}

impl Target {
    /// Bind only after submissions::response has validated the Show response.
    pub(crate) fn bind_log_submission(
        &mut self,
        value: &serde_json::Value,
    ) -> Result<(), ml_exp_client::Error> {
        let project = value["project"]
            .as_str()
            .ok_or(ml_exp_client::Error::Response)?;
        let run = value["run_id"]
            .as_str()
            .ok_or(ml_exp_client::Error::Response)?;
        let attempt = value["attempt_id"]
            .as_str()
            .ok_or(ml_exp_client::Error::Response)?;
        if value["status"] != "VERIFIED" {
            return Err(ml_exp_client::Error::Observation(
                "logs require a verified Submission",
            ));
        }
        if self.state.is_some()
            || self.run.is_some()
            || self.project.as_deref().is_some_and(|p| p != project)
            || self.attempt.as_deref().is_some_and(|a| a != attempt)
        {
            return Err(ml_exp_client::Error::Observation(
                "requested log target conflicts with the exact Submission",
            ));
        }
        self.project = Some(project.into());
        self.run = Some(run.into());
        self.attempt = Some(attempt.into());
        Ok(())
    }

    pub(crate) fn selection(&self) -> observation::Selection<'_> {
        observation::Selection {
            project: self.project.as_deref(),
            run: self.run.as_deref(),
            attempt: self.attempt.as_deref(),
        }
    }
}

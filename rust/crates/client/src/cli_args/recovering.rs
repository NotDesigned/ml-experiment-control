//! Arguments that evaluate, retry, reconcile or pause a Run.
use super::*;

#[derive(clap::Args)]
pub(crate) struct AttachEvalArgs {
    /// Target Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    /// Optional `--run` flag alias.
    #[arg(long)]
    pub(crate) run: Option<String>,
    /// Uses `ml-exp.toml` or saved project unless given.
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Optional Attempt ID override (defaults to `<RUN>`'s current Attempt).
    #[arg(long)]
    pub(crate) attempt: Option<String>,
    /// Target executor override (defaults to `<RUN>`'s executor where `state/` lives).
    #[arg(long)]
    pub(crate) executor: Option<String>,
    /// GPU count for the evaluation job (default 1). Slurm executors run on the login node: pass `--gpus 0` for a CPU-only evaluation, or use `submit` for GPUs.
    #[arg(long, default_value_t = 1)]
    pub(crate) gpus: u32,
    /// Scheduling tier when `--gpus > 0` (`auto`, `dedicated`, `spot`, `spot-only`).
    #[arg(long, value_parser = parse_allocation_tier)]
    pub(crate) allocation: Option<String>,
    /// CPU count for the evaluation job (default 8).
    #[arg(long, default_value_t = 8)]
    pub(crate) cpus: u32,
    /// Memory in GB for the evaluation job (default 32).
    #[arg(long, default_value_t = 32)]
    pub(crate) memory: u32,
    /// Maximum runtime, e.g. `30m`, `1h` (default `30m`).
    #[arg(long, default_value = "30m", value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) time: u64,
    /// Specific checkpoint path/filename hint inside `state/` (default auto-discovers latest `step_*.pt` / `*.safetensors` and sets `$CHECKPOINT_PATH`).
    #[arg(long)]
    pub(crate) checkpoint: Option<String>,
    /// Pack & mount fresh local workspace code instead of `<RUN>`'s frozen code snapshot (`--with-code` or `--with-code <DIR>`).
    #[arg(
            long = "with-code",
            visible_alias = "code",
            num_args = 0..=1,
            default_missing_value = "."
        )]
    pub(crate) with_code: Option<PathBuf>,
    /// Do not mount `<RUN>`'s frozen code snapshot.
    #[arg(long, conflicts_with = "with_code")]
    pub(crate) no_code: bool,
    /// Extra path/glob pattern(s) excluded when packing `--with-code`.
    #[arg(long = "exclude")]
    pub(crate) exclude: Vec<String>,
    /// Environment variable (`KEY=VALUE`, repeatable).
    #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
    pub(crate) env: Vec<(String, String)>,
    /// Namespace prefix applied to bare evaluation metric keys (default `eval`).
    #[arg(long, default_value = "eval")]
    pub(crate) metric_prefix: String,
    /// Explicit step coordinate for attached metrics (defaults to `<RUN>`'s latest training step).
    #[arg(long)]
    pub(crate) step: Option<i64>,
    /// Attach an already-computed local `eval_results.json` or `metrics.jsonl` directly onto `<RUN>` without spawning a job.
    #[arg(long)]
    pub(crate) metrics_file: Option<PathBuf>,
    /// Preview resolved executor, checkpoint/code bindings, or parsed local metrics without mutating.
    #[arg(long)]
    pub(crate) dry_run: bool,
    /// Evaluation command to run after `--` (receives `$CHECKPOINT_PATH`, `$RESUME_DIR`, `$STATE_DIR`, `$OUTPUT_DIR`, `$EVAL_RESULTS_PATH` and the ml_exp SDK).
    #[arg(last = true)]
    pub(crate) command: Vec<String>,
}

#[derive(clap::Args)]
pub(crate) struct StorageArgs {
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Summarize across all Projects instead of only the current default Project.
    #[arg(long, short = 'A')]
    pub(crate) all_projects: bool,
    /// Only list unpurged Attempts (`LIVE`, `ACTIVE`, `PURGE_PENDING`); this is the default.
    #[arg(long, conflicts_with = "all")]
    pub(crate) live: bool,
    /// Include already-`PURGED` Attempts in the detailed table (by default only unpurged Attempts are listed).
    #[arg(long)]
    pub(crate) all: bool,
}

#[derive(clap::Args)]
pub(crate) struct ReconcileArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    /// Optional `--run` flag alias.
    #[arg(long)]
    pub(crate) run: Option<String>,
    #[arg(long)]
    pub(crate) project: Option<String>,
}

/// What a continuation may change. `retry`, `resume` and `rescale` take the same set.
#[derive(clap::Args)]
pub(crate) struct ContinuationArgs {
    /// Checkpoint ID to resume from (`ml-exp status <RUN> --checkpoints`).
    #[arg(long)]
    pub(crate) checkpoint: Option<String>,
    /// Optional target executor for cross-executor checkpoint resume (e.g. `colab-a100` -> `pai-h200`).
    #[arg(long)]
    pub(crate) executor: Option<String>,
    /// Optional target runtime ID or prebuilt alias (e.g. `host` or `runtime.<hash>`) when switching executors.
    #[arg(long)]
    pub(crate) runtime: Option<String>,
    /// New GPU/TPU/NPU count. The Run continues as a new one with the same image and state/.
    /// On PAI and agents its CPUs and memory change in proportion.
    #[arg(long, visible_aliases = ["npus", "tpus"])]
    pub(crate) gpus: Option<u32>,
    /// New CPU count.
    #[arg(long)]
    pub(crate) cpus: Option<u32>,
    /// New memory in GB.
    #[arg(long)]
    pub(crate) memory: Option<u32>,
    /// New walltime, e.g. `4h` or `12h`.
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) time: Option<u64>,
    /// New scheduling tier (`auto`, `dedicated`/`guaranteed`, `spot`/`preemptible`/`allow_idle`, `spot-only`/`idle_only`).
    #[arg(long, value_parser = parse_allocation_tier)]
    pub(crate) allocation: Option<String>,
    /// New queue priority (`1..=9`, default `5`; higher jumps ahead in queue).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=9))]
    pub(crate) priority: Option<u8>,
    /// New minimum GPU floor for elastic step-down.
    #[arg(long)]
    pub(crate) min_gpus: Option<u32>,
    /// New queue wait before stepping down toward `--min-gpus` (e.g. `5m`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) queue_timeout: Option<u64>,
    /// PAI only: new automatic preemption retry count (`0..=20`).
    #[arg(long)]
    pub(crate) retry_on_preempt: Option<u32>,
    /// PAI only: new automatic walltime/drain/stall continuation count under the same Run ID (`0..=50`).
    #[arg(long)]
    pub(crate) max_continuations: Option<u32>,
    /// New pre-expiry `SIGUSR1` drain lead time (e.g. `4m`, `10s..=1h`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) drain_grace: Option<u64>,
    /// New training stall watchdog timeout (e.g. `20m`, `1m..=24h`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) stall_timeout: Option<u64>,
    /// Upload a fresh local code snapshot instead of freezing the parent Run's exact code.
    #[arg(long, visible_alias = "update-code")]
    pub(crate) reupload_code: bool,
    /// Local directory to pack when `--update-code` / `--reupload-code` is set (default `.`).
    #[arg(long, requires = "reupload_code")]
    pub(crate) dir: Option<PathBuf>,
    /// Extra path/glob exclusions when packing `--update-code` / `--reupload-code`.
    #[arg(long = "exclude")]
    pub(crate) exclude: Vec<String>,
    /// Override or append `KEY=VALUE` training hyperparameters in the frozen command (repeatable, e.g. `-o train.micro_batch_size=16`).
    #[arg(long = "override", short = 'o', visible_alias = "param")]
    pub(crate) overrides: Vec<String>,
    /// Override or add environment variables (`KEY=VALUE`, repeatable).
    #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
    pub(crate) env: Vec<(String, String)>,
    /// PAI only: target whole-node GPU count for automatic cluster upscale once contiguous capacity opens (e.g. `--target-gpus 8`).
    #[arg(long)]
    pub(crate) target_gpus: Option<u32>,
    /// PAI only: auto-upscale to the executor's full-node GPU count once a whole node frees up and a fresh checkpoint lands.
    #[arg(long)]
    pub(crate) auto_upscale: bool,
    /// Explicitly fork a new W&B Run instead of continuing the parent Run's W&B curve.
    #[arg(long)]
    pub(crate) new_wandb_run: bool,
    /// Name of the continuation Run (default `<RUN>-c` and a short digest).
    #[arg(long)]
    pub(crate) new_run: Option<String>,
    /// Optional complete command replacement after `--`.
    #[arg(last = true)]
    pub(crate) command: Vec<String>,
}
impl From<ContinuationArgs> for ml_exp_client::submit::RetryOverrides {
    fn from(args: ContinuationArgs) -> Self {
        Self {
            new_run_id: args.new_run,
            gpus: args.gpus,
            cpus: args.cpus,
            memory_gb: args.memory,
            walltime_seconds: args.time,
            allocation: args.allocation,
            priority: args.priority,
            retry_on_preempt: args.retry_on_preempt,
            max_continuations: args.max_continuations,
            drain_grace_seconds: args.drain_grace,
            stall_timeout_seconds: args.stall_timeout,
            min_gpus: args.min_gpus,
            fallback_timeout_seconds: args.queue_timeout,
            target_gpus: args.target_gpus,
            auto_upscale: args.auto_upscale,
            checkpoint: args.checkpoint,
            reupload_code_dir: args
                .reupload_code
                .then(|| args.dir.unwrap_or_else(|| PathBuf::from("."))),
            exclude: args.exclude,
            executor: args.executor,
            runtime_id: args.runtime,
            command: (!args.command.is_empty()).then_some(args.command),
            overrides: args.overrides,
            env: args.env.into_iter().collect(),
            new_wandb_run: args.new_wandb_run,
        }
    }
}

#[derive(clap::Args)]
pub(crate) struct RetryArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    /// Optional `--run` flag alias.
    #[arg(long)]
    pub(crate) run: Option<String>,
    #[arg(long)]
    pub(crate) project: Option<String>,
    #[command(flatten)]
    pub(crate) changes: ContinuationArgs,
    /// Follow the retried job until it ends (async return by default).
    #[arg(long, short = 'w')]
    pub(crate) wait: bool,
    /// Ask interactive confirmation before retrying.
    #[arg(long)]
    pub(crate) confirm: bool,
    #[arg(long, hide = true)]
    pub(crate) yes: bool,
    #[arg(long, hide = true)]
    pub(crate) detach: bool,
}

#[derive(clap::Args)]
pub(crate) struct RescaleArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    /// Optional `--run` flag alias.
    #[arg(long)]
    pub(crate) run: Option<String>,
    #[arg(long)]
    pub(crate) project: Option<String>,
    #[command(flatten)]
    pub(crate) changes: ContinuationArgs,
    /// Maximum time to wait for the active Run to stop after cancel (e.g. `5m`, `300`).
    #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
    pub(crate) timeout: u64,
    /// Follow the new continuation Run until completion (async return by default).
    #[arg(long, short = 'w')]
    pub(crate) wait: bool,
    /// Ask interactive confirmation before cancelling and rescaling.
    #[arg(long)]
    pub(crate) confirm: bool,
    #[arg(long, hide = true)]
    pub(crate) yes: bool,
}

#[derive(clap::Args)]
pub(crate) struct PauseArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    /// Optional `--run` flag alias.
    #[arg(long)]
    pub(crate) run: Option<String>,
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Maximum time to wait for the active Run to stop after cancel (e.g. `5m`, `300`).
    #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
    pub(crate) timeout: u64,
    /// Ask interactive confirmation before pausing.
    #[arg(long)]
    pub(crate) confirm: bool,
    #[arg(long, hide = true)]
    pub(crate) yes: bool,
}

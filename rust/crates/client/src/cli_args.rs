//! CLI argument and subcommand definitions for the `ml-exp` binary.
use clap::{Parser, Subcommand};
use ml_exp_client::{observation, projects, submissions};
use std::path::PathBuf;

mod agents;
mod detailed;
mod observing;
mod project_admin;
mod recovering;
mod resources;
mod submission;
pub(crate) use agents::{AgentCmd, AgentColabCmd, AgentRunpodCmd, ProjectTarget};
pub(crate) use detailed::{Run, RunLogsArgs, RunMetricsArgs, RunStatusArgs};
pub(crate) use observing::{
    CancelArgs, CatArgs, CheckpointsArgs, ExecArgs, LogsArgs, MetricsArgs, PurgeArgs, ResultsArgs,
    ShowArgs, WaitArgs,
};
pub(crate) use project_admin::{
    AgentModalCmd, AgentTokenCmd, Config, Project, Target, parse_attempt_arg,
};
pub(crate) use recovering::{
    AttachEvalArgs, ContinuationArgs, PauseArgs, ReconcileArgs, RescaleArgs, RetryArgs, StorageArgs,
};
pub(crate) use resources::{
    BackendArgs, ChangelogArgs, Data, ResumeArgs, Source, StateCmd, UpdateArgs,
};
pub(crate) use submission::SubmitArgs;

pub(crate) fn parse_allocation_tier(raw: &str) -> Result<String, String> {
    ml_exp_core::cloud::pai::Allocation::parse_flexible(raw)
        .map(|a| a.name().to_owned())
        .ok_or_else(|| {
            format!(
                "invalid allocation tier '{raw}' (expected `auto`, `dedicated`/`guaranteed`, `spot`/`preemptible`/`allow_idle`, or `spot-only`/`idle_only`)"
            )
        })
}

fn parse_checkpoint_archive_mode(s: &str) -> Result<String, String> {
    ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::parse_flexible(s)
        .map(|m| m.as_str().to_owned())
        .ok_or_else(|| {
            format!("invalid --checkpoint-archive '{s}' (expected `all`, `final`, or `off`)")
        })
}

fn parse_wandb_mirror_arg(s: &str) -> Result<String, String> {
    ml_exp_core::tracking::parse_wandb_mirror(s)
        .map(str::to_owned)
        .ok_or_else(|| {
            format!("invalid --wandb-mirror '{s}' (expected `off`, `on_metric`, or `always`)")
        })
}

#[derive(Parser)]
#[command(
    name = "ml-exp",
    version,
    about = "Submit experiments, inspect progress and retrieve verified results",
    after_help = "Every command, including recovery and administration: ml-exp --help-all"
)]
pub(crate) struct Args {
    #[arg(long, global = true, env = "ML_EXPD_API_URL")]
    pub(crate) url: Option<String>,
    #[arg(long, global = true, env = "ML_EXPD_CLIENT_CONFIG")]
    pub(crate) config: Option<PathBuf>,
    /// Explicit proxy URL for API & update traffic (`http://`, `https://`, `socks5://`, `socks5h://`, `system`, or `direct`; also `ML_EXPD_PROXY`).
    #[arg(long, global = true)]
    pub(crate) proxy: Option<String>,
    /// Return complete JSON rather than the human status summary.
    #[arg(long, global = true)]
    pub(crate) json: bool,
    #[command(subcommand)]
    pub(crate) command: Command,
}
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
pub(crate) enum Command {
    /// Check for a verified update at an agent session boundary and emit new release notes.
    SessionStart,
    /// Write an example and a new config or merge snippet. Existing files are preserved.
    Init(InitArgs),
    /// Inspect existing metrics and propose a project configuration.
    Tracking(TrackingArgs),
    /// Queue W&B workspace creation or refresh from a Run group.
    Workspace(WorkspaceArgs),
    /// Send sanitized feedback to the configured server or list grouped reports.
    Feedback(FeedbackArgs),
    /// Submit an experiment asynchronously (reads defaults from `ml-exp.toml` / `pyproject.toml`).
    #[command(
        after_help = "Examples:\n  ml-exp submit my-run --gpus 4 -- python src/train.py --lr 3e-4\n  ml-exp submit my-run --gpus 4 --seeds 0,1,2 --torchrun -- src/train.py\n\n\
Repeating the same command finds the same job and sends nothing new.\n\n\
Managed runs reserve $OUTPUT_DIR/metrics.jsonl for the ml_exp SDK.\n\
Write custom history to a separate file such as $OUTPUT_DIR/history.jsonl.\n\
The code directory is read-only in a job. Write results under $OUTPUT_DIR and resumable state under $STATE_DIR."
    )]
    Submit(Box<SubmitArgs>),
    /// Show active Runs across ALL Projects with per-executor GPU/NPU usage summary.
    #[command(hide = true, visible_alias = "active")]
    Ps(PsArgs),
    /// List recent Runs in the Project with state, GPUs, north-star metrics and queue note.
    #[command(visible_alias = "ls")]
    List(ListArgs),
    /// Show recent Project Runs (when bare), concise status of `<RUN>`, or a compact table for multiple Runs / globs.
    Status(StatusArgs),
    /// Show the frozen submission specification, command, overrides, datasets, source hash, and copy-pasteable `ml-exp submit` command for `<RUN>`.
    #[command(hide = true, visible_alias = "describe")]
    Show(ShowArgs),
    /// Stream plain-text logs of `<RUN>` (`-n` tail, `--head`, `--summary`, `--no-stderr`, `--grep`).
    Logs(LogsArgs),
    /// Compare and align structured metric curves across one or more Runs by step.
    #[command(name = "compare", visible_alias = "metrics")]
    Metrics(MetricsArgs),
    /// Verify and unpack results of one or more Runs, `--list` (`-l`), `--glob`, or `--cat` a single file.
    Results(ResultsArgs),
    /// List registered checkpoints of `<RUN>` (or inspect one `--checkpoint` identity).
    #[command(hide = true)]
    Checkpoints(CheckpointsArgs),
    /// Wait until one or more Runs reach a condition.
    ///
    /// `results-ready` waits for success and a verified, downloadable archive for the same Attempt.
    Wait(WaitArgs),
    /// Print a single file (or list files) from a Run's verified result archive without unpacking.
    #[command(hide = true)]
    Cat(CatArgs),
    /// Cancel one or more explicitly named Runs (`--pause` pins `state/` for later `ml-exp resume`).
    Cancel(CancelArgs),
    /// Explicitly reclaim backend workspace `state/` of ended Run(s), batch-purge (`--failed` + `--older-than 1d`), or inspect `--usage`.
    Purge(PurgeArgs),
    /// Run a zero-GPU ephemeral diagnostic command on backend workspace / shared storage without creating a Run (`ml-exp ls` stays clean).
    Exec(ExecArgs),
    /// Run post-hoc evaluation against an ended Run's latest checkpoint and write `eval/*` metrics back onto `<RUN>` in-place (`ml-exp list` / `compare` stay unified).
    #[command(name = "attach-eval", visible_aliases = ["eval", "re-eval"])]
    AttachEval(AttachEvalArgs),
    /// Inspect backend workspace `state/` inventory across Projects and Attempts (LIVE / ACTIVE / PENDING / PURGED, sizes, pins, checkpoint policy).
    #[command(hide = true)]
    Storage(StorageArgs),
    /// Reconcile an uncertain (`RECONCILE_REQUIRED`) Run against its scheduler ledger.
    #[command(hide = true)]
    Reconcile(ReconcileArgs),
    /// Retry or continue `<RUN>` (supports `--gpus` / `--time` / `--allocation` overrides).
    #[command(hide = true)]
    Retry(RetryArgs),
    /// Gracefully cancel an active Run, wait until stopped, and continue as a new Run with a new GPU/time/allocation shape inheriting `state/`. The new Run is named after the original (`<RUN>-c1a2b3`) unless you pass `--new-run`.
    #[command(hide = true)]
    Rescale(RescaleArgs),
    /// Pause an active Run: pin `state/` (`keep_state = true`) and cancel cleanly so it can be resumed anytime with `ml-exp resume <RUN>`.
    #[command(hide = true)]
    Pause(PauseArgs),
    /// Continue or retry an ended/paused Run, or live-rescale an active Run (`--gpus` / `--time` / `--executor`).
    Resume(ResumeArgs),
    /// List or pull lightweight small files (JSON/logs/summaries) from a Run's collected outputs & `state/` (including `CANCELLED` Runs).
    #[command(hide = true)]
    State {
        #[command(subcommand)]
        command: StateCmd,
    },
    /// Enroll and manage elastic & BYO compute agents (RunPod, Modal Serverless, Google Colab GPU/TPU, local workstations).
    Agent {
        #[command(subcommand)]
        command: AgentCmd,
    },
    /// Read scheduler allocation and queue fragmentation evidence (`--refresh` for live query; accepts multiple executors for parallel summary table).
    Backend(BackendArgs),
    /// Plan and execute administrative payload removal or Run retirement.
    #[command(hide = true)]
    Admin {
        #[command(subcommand)]
        command: ml_exp_client::administration::Command,
    },
    /// Create, inspect and stop an explicitly leased SSH debug machine.
    #[command(hide = true)]
    Debug {
        #[command(subcommand)]
        command: ml_exp_client::debug::Command,
    },
    /// Build, inspect and reconcile a reusable Dockerfile environment (alias: `runtime`).
    #[command(hide = true, name = "env", visible_alias = "runtime")]
    Environment {
        #[command(subcommand)]
        command: ml_exp_client::runtime::Command,
    },
    /// Check or install a checksum-verified standalone native release (or view embedded `--changelog`).
    Update(UpdateArgs),
    /// Show offline release notes embedded in `ml-exp` (defaults to the 3 most recent releases).
    #[command(hide = true, visible_alias = "whatsnew")]
    Changelog(ChangelogArgs),
    /// Upload or inspect immutable datasets and `@ALIAS` bindings.
    Data {
        #[command(subcommand)]
        command: Data,
    },
    /// Validate the authenticated connection (no job submission).
    #[command(hide = true)]
    Check,
    /// Read a JSON endpoint under /api/.
    #[command(hide = true)]
    Get { path: String },
    /// Create, submit or observe an experiment through explicit low-level protocol operations.
    #[command(hide = true)]
    Run {
        #[command(subcommand)]
        command: Run,
    },
    /// Register and manage daemon tracking; research files and jobs are unchanged.
    #[command(hide = true)]
    Project {
        #[command(subcommand)]
        command: Project,
    },
    /// Pack and publish immutable source, or inspect an exact source identity.
    #[command(hide = true)]
    Source {
        #[command(subcommand)]
        command: Source,
    },
    /// Save URL-bound private credentials, or show redacted settings.
    Config {
        #[command(subcommand)]
        command: Config,
    },
    /// Print the standalone Python training module for local use (ml-exp sdk > ml_exp.py).
    Sdk,
    /// Print the installed `ml-exp` version.
    #[command(hide = true)]
    Version,
}

#[derive(clap::Args)]
pub(crate) struct InitArgs {
    #[arg(long,value_parser=["llm-training"])]
    pub(crate) template: String,
    #[arg(long, default_value = ".")]
    pub(crate) dir: PathBuf,
}

#[derive(clap::Args)]
pub(crate) struct TrackingArgs {
    #[arg(value_parser=["suggest"])]
    pub(crate) action: String,
    #[arg(value_name = "PROJECT/RUN")]
    pub(crate) run: String,
}

#[derive(clap::Args)]
pub(crate) struct WorkspaceArgs {
    #[arg(value_parser=["sync"])]
    pub(crate) action: String,
    #[arg(long)]
    pub(crate) project: Option<String>,
    #[arg(long)]
    pub(crate) group: String,
}

#[derive(clap::Args)]
pub(crate) struct FeedbackArgs {
    #[arg(required_unless_present = "list", conflicts_with = "list")]
    pub(crate) message: Option<String>,
    #[arg(long,value_parser=["bug","friction","suggestion"],requires="message")]
    pub(crate) kind: Option<String>,
    #[arg(long, requires = "message")]
    pub(crate) run: Option<String>,
    #[arg(long, requires = "message")]
    pub(crate) executor: Option<String>,
    #[arg(long)]
    pub(crate) list: bool,
}

#[derive(clap::Args)]
pub(crate) struct PsArgs {
    /// Restrict to a single Project (default: all active Projects).
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Filter by experiment group/campaign (ignores `ML_EXP_GROUP` unless explicitly passed).
    #[arg(long, visible_alias = "campaign")]
    pub(crate) group: Option<String>,
    /// Filter by executor name, e.g. `pai-h200` or `ascend-950dt`.
    #[arg(long)]
    pub(crate) executor: Option<String>,
    /// Comma-separated state filter (default: active states `running,starting,queued,building,preparing_image,awaiting_submission,finalizing,submitting,unconfirmed`).
    /// Unconfirmed submissions are hidden after 24 hours. Use --state unconfirmed or --all to include them.
    #[arg(long)]
    pub(crate) state: Option<String>,
    /// Include terminal Runs across all Projects as well (up to `--limit`).
    #[arg(long)]
    pub(crate) all: bool,
    /// Maximum Runs to show (1..500).
    #[arg(long, short = 'n', default_value_t = 50)]
    pub(crate) limit: usize,
    /// Do not truncate long Run names, groups, or queue notes.
    #[arg(long, visible_alias = "no-truncate")]
    pub(crate) wide: bool,
}

#[derive(clap::Args)]
pub(crate) struct ListArgs {
    /// Uses `ml-exp.toml` or saved project unless given.
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// List Runs across ALL active Projects (`ml-exp ps` view).
    #[arg(long, short = 'A')]
    pub(crate) all_projects: bool,
    /// Filter by experiment group/campaign (defaults to `ML_EXP_GROUP` env var if set).
    #[arg(long, visible_alias = "campaign")]
    pub(crate) group: Option<String>,
    /// Show Runs from all groups even when `ML_EXP_GROUP` is set.
    #[arg(long)]
    pub(crate) all_groups: bool,
    /// Filter by executor name, e.g. `pai-h200` or `ascend-950dt`.
    #[arg(long)]
    pub(crate) executor: Option<String>,
    /// Maximum Runs to show (1..500).
    #[arg(long, short = 'n', default_value_t = 20)]
    pub(crate) limit: usize,
    /// Comma-separated state filter, e.g. `running,queued,failed`.
    /// Unconfirmed submissions are hidden after 24 hours. Use --state unconfirmed or --all to include them.
    #[arg(long)]
    pub(crate) state: Option<String>,
    /// Show only active Runs (`running,starting,queued,building,preparing_image,awaiting_submission,finalizing,submitting,unconfirmed`).
    #[arg(long, conflicts_with = "state")]
    pub(crate) active: bool,
    /// Put all active Runs first (`RUNNING > STARTING > PREPARING_IMAGE / AWAITING_SUBMISSION > QUEUED`), followed by 5 most recent terminal Runs.
    #[arg(long, conflicts_with = "active")]
    pub(crate) active_first: bool,
    /// Pin specific metric column(s), e.g. `--cols val/loss,eval/recall6_f1_mean`.
    #[arg(long, visible_alias = "cols", value_delimiter = ',')]
    pub(crate) metric: Vec<String>,
    /// Show up to 100 Runs (including unsubmitted `NOT_SUBMITTED` rows) unless `--limit` was given.
    #[arg(long)]
    pub(crate) all: bool,
    /// Do not truncate long Run names, groups, or queue notes.
    #[arg(long, visible_alias = "no-truncate")]
    pub(crate) wide: bool,
}

#[derive(clap::Args)]
pub(crate) struct StatusArgs {
    /// Run name(s) or glob pattern(s) (`RUN`, `A B`, `A,B`, `pc-rgdn-*`). Omit to list recent Runs.
    #[arg(value_delimiter = ',')]
    pub(crate) runs_pos: Vec<String>,
    #[command(flatten)]
    pub(crate) target: Target,
    /// Show active Runs across ALL Projects (shorthand for `ml-exp list -A`).
    #[arg(long, short = 'A', conflicts_with_all = ["details", "watch", "spec", "checkpoints"])]
    pub(crate) all_projects: bool,
    /// Filter listed Runs by experiment group/campaign (defaults to `ML_EXP_GROUP` env var if set).
    #[arg(long, visible_alias = "campaign")]
    pub(crate) group: Option<String>,
    /// Show Runs from all groups even when `ML_EXP_GROUP` is set.
    #[arg(long)]
    pub(crate) all_groups: bool,
    /// Show full multi-layer protocol diagnostics.
    #[arg(long, short = 'v', visible_alias = "verbose")]
    pub(crate) details: bool,
    /// Emit full unpruned protocol JSON (with `--json`; default `--json` omits null/hash boilerplate).
    #[arg(long)]
    pub(crate) verbose_json: bool,
    /// Show a compact overview of recent Runs in the Project (`ml-exp list`).
    #[arg(long, conflicts_with_all = ["details", "watch", "spec", "checkpoints"])]
    pub(crate) all: bool,
    /// Observe the same Attempt until terminal.
    #[arg(long, short = 'w')]
    pub(crate) watch: bool,
    /// Observation budget; an in-flight HTTP read keeps its own timeout.
    #[arg(long, default_value_t = 1800.0)]
    pub(crate) seconds: f64,
    /// Show the frozen submission specification, source/git hash, datasets, overrides, and copy-pasteable `ml-exp submit` command.
    #[arg(long)]
    pub(crate) spec: bool,
    /// List registered checkpoints of `<RUN>` (or inspect one `--checkpoint` identity).
    #[arg(
            long,
            conflicts_with_all = ["details", "watch", "spec", "all", "all_projects"]
        )]
    pub(crate) checkpoints: bool,
    /// Inspect one exact checkpoint ID (`checkpoint.<sha256>`) with `--checkpoints`.
    #[arg(long, requires = "checkpoints")]
    pub(crate) checkpoint: Option<String>,
    /// Do not truncate long Run names in multi-run / overview tables.
    #[arg(long, visible_alias = "no-truncate")]
    pub(crate) wide: bool,
}

#[cfg(test)]
mod doc_examples;

#[cfg(test)]
mod v025_cli_alias_tests;

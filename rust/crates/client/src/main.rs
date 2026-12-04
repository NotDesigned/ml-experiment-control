use clap::{CommandFactory, Parser, Subcommand};
use ml_exp_client::{
    Client, artifacts, config, credentials, datasets, observation, presentation, projects, read,
    session, sources, status, submissions, watch,
};
use std::{io::Read, path::PathBuf};

#[derive(Parser)]
#[command(
    name = "ml-exp",
    version,
    about = "Submit experiments, inspect progress and retrieve verified results",
    after_help = "Every command, including recovery and administration: ml-exp --help-all"
)]
struct Args {
    #[arg(long, global = true, env = "ML_EXPD_API_URL")]
    url: Option<String>,
    #[arg(long, global = true, env = "ML_EXPD_CLIENT_CONFIG")]
    config: Option<PathBuf>,
    /// Explicit proxy URL for API & update traffic (`http://`, `https://`, `socks5://`, `socks5h://`, `system`, or `direct`; also `ML_EXPD_PROXY`).
    #[arg(long, global = true)]
    proxy: Option<String>,
    /// Return complete JSON rather than the human status summary.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: Command,
}
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Command {
    /// Submit an experiment asynchronously (reads defaults from `ml-exp.toml` / `pyproject.toml`).
    #[command(
        after_help = "Examples:\n  ml-exp submit my-run --gpus 4 -- python src/train.py --lr 3e-4\n  ml-exp submit my-run --gpus 4 --seeds 0,1,2 --torchrun -- src/train.py\n\n\
Repeating the same command finds the same job and sends nothing new."
    )]
    Submit {
        /// Run name (`my-run`) or source directory (`.` when omitted).
        target: Option<String>,
        #[arg(long, visible_alias = "npus")]
        gpus: Option<u32>,
        /// Minimum acceptable GPUs for automatic queue/fragmentation fallback (`1..gpus`).
        #[arg(long)]
        min_gpus: Option<u32>,
        /// Queue wait before stepping down toward `--min-gpus` (default `2m`, e.g. `90s`, `3m`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        queue_timeout: Option<u64>,
        /// Longest the job may run, such as 90s, 10m, 2h or 1d.
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        time: Option<u64>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// Uses `ml-exp.toml` or saved executor unless given; `ml-exp backend` lists them.
        #[arg(long)]
        executor: Option<String>,
        /// Explicit source directory when positional `<TARGET>` names the Run.
        #[arg(long, short = 'C')]
        dir: Option<PathBuf>,
        /// Sized from --gpus unless given. A fixed shape always runs whole.
        #[arg(long)]
        cpus: Option<u32>,
        /// In GB. Sized from --gpus unless given. A fixed shape always runs whole.
        #[arg(long)]
        memory: Option<u32>,
        /// Dataset as `NAME=asset.HASH` or `NAME=@ALIAS` (also symlinked at `./data/NAME`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_data)]
        data: Vec<(String, String)>,
        /// Environment variable for the job, as `KEY=VALUE`.
        #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
        env: Vec<(String, String)>,
        /// PAI allocation: `auto`, `allow_idle`, `idle_only`, or `guaranteed`.
        #[arg(long, value_parser = ["auto", "guaranteed", "allow_idle", "idle_only"])]
        allocation: Option<String>,
        /// Where the server publishes metrics: `mlflow,wandb`, `mlflow`, `wandb` or `none`.
        #[arg(long, value_parser = ml_exp_client::submit::parse_tracking)]
        tracking: Option<ml_exp_client::submit::Tracking>,
        /// MLflow experiment name, overriding `<prefix><project>`.
        #[arg(long)]
        mlflow_experiment: Option<String>,
        /// W&B project name, overriding `ml-exp.toml` or Project name.
        #[arg(long)]
        wandb_project: Option<String>,
        /// Append W&B metrics onto an existing Run's W&B curve (`RUN` in the same Project; supports multi-hop chains).
        #[arg(long = "wandb-resume-from", visible_alias = "lineage")]
        wandb_resume_from: Option<String>,
        /// Keep backend state/ from automatic purge until `ml-exp purge <run>`.
        #[arg(long)]
        keep_state: bool,
        /// `$STATE_DIR`-relative glob pattern (e.g. `work/train/checkpoints/step_*.pt`) watched by the worker sidecar to hash and archive checkpoints to OSS off the training thread.
        #[arg(long)]
        checkpoint_glob: Option<String>,
        /// Declare that this Run writes no checkpoints (e.g. eval/benchmark/diagnostic jobs) when server enforces checkpoint management.
        #[arg(long, conflicts_with_all = ["keep_state", "checkpoint_glob"])]
        no_checkpoints: bool,
        /// Automatically retry in-place up to N times (`0..=20`) when preempted/evicted.
        #[arg(long)]
        retry_on_preempt: Option<u32>,
        /// Resume weights/state (deep copy) from an existing Run (`RUN` or `RUN:CHECKPOINT`).
        #[arg(long, conflicts_with = "fork_state")]
        resume_from: Option<String>,
        /// Fork an existing Run's latest `state/` as `$RESUME_STATE_DIR` without requiring a registered checkpoint (`RUN` or `RUN:ATTEMPT`).
        #[arg(long, conflicts_with = "resume_from")]
        fork_state: Option<String>,
        /// Submit a matrix of Runs serially from a TOML or JSON spec file and print one summary table.
        #[arg(long, conflicts_with = "seeds")]
        batch: Option<PathBuf>,
        /// Mount an existing Run's `state/` zero-copy (`RUN` or `ALIAS=RUN`, sets `MOUNTED_RUNS_JSON` & `./mounted_runs/ALIAS`).
        #[arg(long = "mount-run", visible_alias = "mount-state")]
        mount_runs: Vec<String>,
        /// Wrap command with `python -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$GPUS`.
        #[arg(long)]
        torchrun: bool,
        /// Launcher mode (`torchrun`, `direct`, or `none`); `--launcher torchrun` is an alias for `--torchrun`.
        #[arg(long, value_parser = ["torchrun", "direct", "none"])]
        launcher: Option<String>,
        /// Apply a reusable `[profiles.<NAME>]` task template from `ml-exp.toml`.
        #[arg(long)]
        profile: Option<String>,
        /// Lightweight experiment batch / campaign label within the Project (also reads `ML_EXP_GROUP`).
        #[arg(long, visible_alias = "campaign")]
        group: Option<String>,
        /// Single seed (0 unless given).
        #[arg(long, conflicts_with = "seeds")]
        seed: Option<i64>,
        /// Submit multiple seeds from one source pack, e.g. `--seeds 0,1,2`.
        #[arg(long, value_delimiter = ',')]
        seeds: Vec<i64>,
        /// Explicit Run name (compatible with `--run NAME`; positional `ml-exp submit NAME` also works).
        #[arg(long)]
        run: Option<String>,
        /// Dockerfile inside the directory (`Dockerfile` or `ml-exp.toml` unless given).
        #[arg(long)]
        dockerfile: Option<String>,
        /// Prebuilt runtime alias or `runtime.<hash>` for bare-metal executors (no Dockerfile needed).
        #[arg(long)]
        runtime: Option<String>,
        /// Optional experiment JSON file; CLI options win.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Follow build and job status until completion (default submits and returns once dispatched).
        #[arg(long, short = 'w')]
        wait: bool,
        /// Validate config, Dockerfile, executor limits and backend capacity without uploading or submitting.
        #[arg(long, alias = "dry-run")]
        preflight: bool,
        /// Ask interactive confirmation before submitting.
        #[arg(long)]
        confirm: bool,
        /// Accepted for backwards compatibility (non-interactive is now default).
        #[arg(long, hide = true)]
        yes: bool,
        /// Accepted for backwards compatibility (async return is now default).
        #[arg(long, hide = true)]
        detach: bool,
        /// The command to run in the image, after `--`.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Show active Runs across ALL Projects with per-executor GPU/NPU usage summary.
    #[command(visible_alias = "active")]
    Ps {
        /// Restrict to a single Project (default: all active Projects).
        #[arg(long)]
        project: Option<String>,
        /// Filter by experiment group/campaign (ignores `ML_EXP_GROUP` unless explicitly passed).
        #[arg(long, visible_alias = "campaign")]
        group: Option<String>,
        /// Filter by executor name, e.g. `pai-h200` or `ascend-950dt`.
        #[arg(long)]
        executor: Option<String>,
        /// Comma-separated state filter (default: active states `running,starting,queued,building,preparing_image`).
        #[arg(long)]
        state: Option<String>,
        /// Include terminal Runs across all Projects as well (up to `--limit`).
        #[arg(long)]
        all: bool,
        /// Maximum Runs to show (1..500).
        #[arg(long, short = 'n', default_value_t = 50)]
        limit: usize,
    },
    /// List recent Runs in the Project with state, GPUs, north-star metrics and queue note.
    #[command(visible_alias = "ls")]
    List {
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// List Runs across ALL active Projects (`ml-exp ps` view).
        #[arg(long, short = 'A')]
        all_projects: bool,
        /// Filter by experiment group/campaign (defaults to `ML_EXP_GROUP` env var if set).
        #[arg(long, visible_alias = "campaign")]
        group: Option<String>,
        /// Show Runs from all groups even when `ML_EXP_GROUP` is set.
        #[arg(long)]
        all_groups: bool,
        /// Filter by executor name, e.g. `pai-h200` or `ascend-950dt`.
        #[arg(long)]
        executor: Option<String>,
        /// Maximum Runs to show (1..500).
        #[arg(long, short = 'n', default_value_t = 20)]
        limit: usize,
        /// Comma-separated state filter, e.g. `running,queued,failed`.
        #[arg(long)]
        state: Option<String>,
        /// Show only active Runs (`running,starting,queued,building,preparing_image`).
        #[arg(long, conflicts_with = "state")]
        active: bool,
        /// Pin specific metric column(s), e.g. `--cols val/loss,eval/recall6_f1_mean`.
        #[arg(long, visible_alias = "cols", value_delimiter = ',')]
        metric: Vec<String>,
        /// Show up to 100 Runs (including unsubmitted `NOT_SUBMITTED` rows) unless `--limit` was given.
        #[arg(long)]
        all: bool,
    },
    /// Show recent Project Runs (when bare), concise status of `<RUN>`, or a compact table for multiple Runs / globs.
    Status {
        /// Run name(s) or glob pattern(s) (`RUN`, `A B`, `A,B`, `pc-rgdn-*`). Omit to list recent Runs.
        #[arg(value_delimiter = ',')]
        runs_pos: Vec<String>,
        #[command(flatten)]
        target: Target,
        /// Show active Runs across ALL Projects (shorthand for `ml-exp ps`).
        #[arg(long, short = 'A', conflicts_with_all = ["details", "watch"])]
        all_projects: bool,
        /// Filter listed Runs by experiment group/campaign (defaults to `ML_EXP_GROUP` env var if set).
        #[arg(long, visible_alias = "campaign")]
        group: Option<String>,
        /// Show Runs from all groups even when `ML_EXP_GROUP` is set.
        #[arg(long)]
        all_groups: bool,
        /// Show full multi-layer protocol diagnostics.
        #[arg(long, short = 'v', visible_alias = "verbose")]
        details: bool,
        /// Emit full unpruned protocol JSON (with `--json`; default `--json` omits null/hash boilerplate).
        #[arg(long)]
        verbose_json: bool,
        /// Show a compact overview of recent Runs in the Project (`ml-exp list`).
        #[arg(long, conflicts_with_all = ["details", "watch"])]
        all: bool,
        /// Observe the same Attempt until terminal.
        #[arg(long, short = 'w')]
        watch: bool,
        /// Observation budget; an in-flight HTTP read keeps its own timeout.
        #[arg(long, default_value_t = 1800.0)]
        seconds: f64,
    },
    /// Stream plain-text logs of `<RUN>` (`-n` tail, `--head`, `--summary`, `--no-stderr`, `--grep`).
    Logs {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[command(flatten)]
        target: Target,
        #[arg(long, default_value = "both", value_parser = ["both", "stdout", "stderr"])]
        stream: String,
        /// Omit stderr stream (shorthand for `--stream stdout`).
        #[arg(long)]
        no_stderr: bool,
        #[arg(long, short = 'n', visible_alias = "tail", default_value_t = 80)]
        lines: i64,
        /// Return the first N lines of the log buffer instead of tailing.
        #[arg(long, conflicts_with = "lines")]
        head: Option<i64>,
        /// Emit a compact ~12-line digest (startup config + val milestones + recent perf + alerts).
        #[arg(long)]
        summary: bool,
        /// Disable automatic collapsing of repeated stderr / multi-rank warnings.
        #[arg(long)]
        raw: bool,
        /// Keep only lines containing this substring.
        #[arg(long)]
        grep: Option<String>,
    },
    /// Query structured metrics and align curves across one or more Runs by step.
    #[command(visible_alias = "compare")]
    Metrics {
        /// Run name(s) (`RUN`, `A,B,C`, or `PROJECT/RUN`).
        #[arg(value_delimiter = ',')]
        runs_pos: Vec<String>,
        /// Optional `--run A,B,C` flag alias.
        #[arg(long = "run", value_delimiter = ',')]
        runs_flag: Vec<String>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// Metric key(s) to display, e.g. `--metrics val/loss,eval/passkey_acc_mean`.
        #[arg(long, short = 'k', visible_aliases = ["metric", "metrics"], value_delimiter = ',')]
        keys: Vec<String>,
        /// Exact milestone step(s) to align as a compact Markdown table, e.g. `--steps 500,1000,1908`.
        #[arg(long, value_delimiter = ',')]
        steps: Vec<i64>,
        /// Maximum step rows to print.
        #[arg(long, short = 'n', default_value_t = 40)]
        rows: usize,
        /// Maximum raw points fetched per Run.
        #[arg(long, default_value_t = 2000)]
        max_points: i64,
    },
    /// Verify and unpack results of one or more Runs into local directories (read-only on server by default).
    Results {
        /// Run name(s) (`RUN`, `A B`, `A,B`, or `PROJECT/RUN`).
        #[arg(value_delimiter = ',')]
        runs_pos: Vec<String>,
        /// Optional `--run` flag alias.
        #[arg(long, value_delimiter = ',')]
        run: Vec<String>,
        /// Optional Project override.
        #[arg(long)]
        project: Option<String>,
        /// Destination directory (`./results/<run>` by default), or `.tar` file if ending in `.tar` (single Run).
        #[arg(long, short = 'o', visible_alias = "out-dir")]
        output: Option<PathBuf>,
        /// Print compact one-line summary per Run (`<run>: N files OK`).
        #[arg(long, short = 'q')]
        quiet: bool,
        /// Accepted for backwards compatibility (server copy is now kept by default).
        #[arg(long, hide = true)]
        keep: bool,
        /// Explicitly release the server's archive copy after verification.
        #[arg(long)]
        purge_server: bool,
        /// Also pin backend `state/` indefinitely against TTL auto-purge.
        #[arg(long, conflicts_with = "collect")]
        keep_state: bool,
        /// Publish results an ended job could not upload, with a zero-GPU job.
        #[arg(long, conflicts_with_all = ["output", "purge_server"])]
        collect: bool,
    },
    /// Wait until one or more Runs reach a condition (`running`, `terminal`, `succeeded`, or `step>=N`).
    Wait {
        /// Run(s) to wait on (`RUN`, `A,B`, or `PROJECT/RUN`).
        #[arg(required = true, value_delimiter = ',')]
        runs: Vec<String>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// Condition to wait for: `running`, `terminal`, `succeeded`, or `step>=N`.
        #[arg(long, default_value = "terminal")]
        until: String,
        /// Return as soon as ANY Run satisfies `--until` (default waits for all).
        #[arg(long)]
        any: bool,
        /// Maximum time to wait, e.g. `30m`, `2h`, `1800` (`0` waits indefinitely).
        #[arg(long, default_value = "30m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
        /// Polling interval in seconds (minimum 2).
        #[arg(long, default_value_t = 10)]
        interval: u64,
        /// Tail log lines printed on early failure (`0` disables).
        #[arg(long, default_value_t = 40)]
        tail: i64,
    },
    /// Print a single file (or list files) from a Run's verified result archive without unpacking.
    Cat {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run: String,
        /// Relative file path inside results (omit to list available files).
        path: Option<String>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// Maximum bytes to print (`4194304` = 4 MiB by default; `0` = unlimited).
        #[arg(long, default_value_t = 4_194_304)]
        max_bytes: usize,
        /// Print the complete file with no byte limit (shorthand for `--max-bytes 0`).
        #[arg(long)]
        no_limit: bool,
        /// Stream the complete verified file directly to this local path without truncation.
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,
        /// Expand collapsed cache directories (e.g. `cache/triton/*`) when listing files.
        #[arg(long)]
        all: bool,
    },
    /// Cancel one or more explicitly named Runs (`ml-exp cancel <RUN>...`).
    Cancel {
        /// Run(s) to cancel (`RUN`, `A,B`, or `PROJECT/RUN`). Required to prevent accidental kills.
        #[arg(value_delimiter = ',')]
        runs_pos: Vec<String>,
        /// Optional `--run` flag alias.
        #[arg(long, value_delimiter = ',')]
        run: Vec<String>,
        #[arg(long)]
        project: Option<String>,
        /// Ask interactive confirmation before cancelling.
        #[arg(long)]
        confirm: bool,
        #[arg(long, hide = true)]
        yes: bool,
    },
    /// Explicitly reclaim backend CPFS `state/` of ended Run(s).
    Purge {
        /// Run(s) whose backend `state/` should be purged (`RUN` or `PROJECT/RUN`).
        #[arg(required = true, value_delimiter = ',')]
        runs: Vec<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        attempt: Option<String>,
        /// Allow purging an unfinished/preempted Attempt after its state has been synced.
        #[arg(long)]
        unfinished: bool,
        /// Force-discard unsynced/unarchived backend `state/` of an ended Run to urgently reclaim CPFS quota (bypasses SYNC_REQUIRED / CHECKPOINT_NOT_ARCHIVED; still refuses running Runs).
        #[arg(long, alias = "discard")]
        force: bool,
    },
    /// Inspect backend CPFS `state/` inventory across Projects and Attempts (LIVE / ACTIVE / PENDING / PURGED, sizes, pins, checkpoint policy).
    Storage {
        #[arg(long)]
        project: Option<String>,
        /// Summarize across all Projects instead of only the current default Project.
        #[arg(long, short = 'A')]
        all_projects: bool,
        /// Only list unpurged Attempts (`LIVE`, `ACTIVE`, `PURGE_PENDING`); this is the default.
        #[arg(long, conflicts_with = "all")]
        live: bool,
        /// Include already-`PURGED` Attempts in the detailed table (by default only unpurged Attempts are listed).
        #[arg(long)]
        all: bool,
    },
    /// Reconcile an uncertain (`RECONCILE_REQUIRED`) Run against its scheduler ledger.
    Reconcile {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        #[arg(long)]
        project: Option<String>,
    },
    /// Retry or continue `<RUN>` (supports `--gpus` / `--time` / `--allocation` overrides).
    Retry {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// A checkpoint from `ml-exp run checkpoints`.
        #[arg(long)]
        checkpoint: Option<String>,
        /// Override GPU count (creates an idempotent continuation Run reusing the built image and state/).
        #[arg(long, visible_alias = "npus")]
        gpus: Option<u32>,
        /// Override CPU count when continuing with new resources.
        #[arg(long)]
        cpus: Option<u32>,
        /// Override memory in GB when continuing with new resources.
        #[arg(long)]
        memory: Option<u32>,
        /// Override walltime, e.g. 2h or 6h (creates an idempotent continuation Run inheriting state/).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        time: Option<u64>,
        /// Override PAI allocation (`auto`, `guaranteed`, `allow_idle`, `idle_only`).
        #[arg(long, value_parser = ["auto", "guaranteed", "allow_idle", "idle_only"])]
        allocation: Option<String>,
        /// Override minimum acceptable GPU floor for elastic step-down.
        #[arg(long)]
        min_gpus: Option<u32>,
        /// Override queue wait before stepping down toward `--min-gpus` (e.g. `5m`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        queue_timeout: Option<u64>,
        /// Override automatic preemption retry count (`0..=20`).
        #[arg(long)]
        retry_on_preempt: Option<u32>,
        /// Explicit Run name for the continuation Run when overriding shape/time.
        #[arg(long)]
        new_run: Option<String>,
        /// Follow the retried job until it ends (async return by default).
        #[arg(long, short = 'w')]
        wait: bool,
        /// Ask interactive confirmation before retrying.
        #[arg(long)]
        confirm: bool,
        #[arg(long, hide = true)]
        yes: bool,
        #[arg(long, hide = true)]
        detach: bool,
    },
    /// Gracefully cancel an active Run, wait until stopped, and continue with a new GPU/time/allocation shape inheriting `state/`.
    Rescale {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// New GPU count for the continuation Run.
        #[arg(long)]
        gpus: Option<u32>,
        /// New minimum GPU floor for elastic step-down.
        #[arg(long)]
        min_gpus: Option<u32>,
        /// Queue wait before stepping down toward `--min-gpus` (e.g. `5m`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        queue_timeout: Option<u64>,
        /// New CPU count.
        #[arg(long)]
        cpus: Option<u32>,
        /// New memory in GB.
        #[arg(long)]
        memory: Option<u32>,
        /// New walltime, e.g. `4h` or `12h`.
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        time: Option<u64>,
        /// New PAI allocation (`auto`, `guaranteed`, `allow_idle`, `idle_only`).
        #[arg(long, value_parser = ["auto", "guaranteed", "allow_idle", "idle_only"])]
        allocation: Option<String>,
        /// New automatic preemption retry count (`0..=20`).
        #[arg(long)]
        retry_on_preempt: Option<u32>,
        /// Explicit checkpoint ID to resume from.
        #[arg(long)]
        checkpoint: Option<String>,
        /// Explicit Run name for the continuation Run.
        #[arg(long)]
        new_run: Option<String>,
        /// Maximum time to wait for the active Run to stop after cancel (e.g. `5m`, `300`).
        #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
        /// Follow the new continuation Run until completion (async return by default).
        #[arg(long, short = 'w')]
        wait: bool,
        /// Ask interactive confirmation before cancelling and rescaling.
        #[arg(long)]
        confirm: bool,
        #[arg(long, hide = true)]
        yes: bool,
    },
    /// List or pull lightweight small files (JSON/logs/summaries) from a Run's collected outputs & `state/` (including `CANCELLED` Runs).
    State {
        #[command(subcommand)]
        command: StateCmd,
    },
    /// Read scheduler allocation and queue fragmentation evidence (`--refresh` for live query).
    Backend {
        /// Executor name (`ml-exp.toml` or saved executor when `--refresh` is passed without one).
        executor: Option<String>,
        #[arg(long)]
        refresh: bool,
    },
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
    /// Build, inspect and reconcile a reusable Dockerfile environment.
    #[command(name = "env")]
    Environment {
        #[command(subcommand)]
        command: ml_exp_client::runtime::Command,
    },
    /// Check or install a checksum-verified standalone native release.
    Update {
        /// Exact native version; omitted selects the latest stable native release.
        #[arg(long)]
        version: Option<String>,
        /// Check whether a newer release exists without replacing the binary.
        #[arg(long)]
        check: bool,
    },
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
    /// Print the installed `ml-exp` version.
    #[command(hide = true)]
    Version,
}
#[derive(Subcommand)]
enum StateCmd {
    /// List small collected files (outputs + lightweight `state/` JSON/logs) for `<RUN>`, triggering zero-GPU collection if needed.
    #[command(visible_alias = "list")]
    Ls {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run: String,
        #[arg(long)]
        project: Option<String>,
        /// Explicitly request/re-check zero-GPU collection even if not yet collected.
        #[arg(long)]
        collect: bool,
        /// Return immediately after requesting collection instead of waiting for the archive.
        #[arg(long)]
        no_wait: bool,
        /// Maximum time to wait for zero-GPU collection to finish (e.g. `3m`, `180`).
        #[arg(long, default_value = "3m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
        /// Expand collapsed cache directories (e.g. `cache/triton/*`).
        #[arg(long)]
        all: bool,
    },
    /// Pull one lightweight file from `<RUN>`'s verified archive to stdout or `-o <PATH>`.
    #[command(visible_alias = "get")]
    Pull {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run: String,
        /// Relative path inside the Run's archive (see `ml-exp state ls <RUN>`).
        path: String,
        #[arg(long)]
        project: Option<String>,
        /// Save to a local file instead of printing to stdout.
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,
        /// Maximum bytes to print when streaming to stdout (default 65536).
        #[arg(long, default_value_t = 65536)]
        max_bytes: usize,
        /// Trigger zero-GPU collection and wait if the Run's archive is not yet published.
        #[arg(long)]
        collect: bool,
        /// Maximum time to wait when collection is triggered (e.g. `3m`, `180`).
        #[arg(long, default_value = "3m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
    },
}

#[derive(Subcommand)]
enum Data {
    /// Inspect an existing PAI data copy with one read-only, zero-GPU diagnostic.
    Diagnose {
        #[arg(long)]
        project: String,
        #[arg(long)]
        executor: String,
        #[arg(long)]
        asset: String,
        #[arg(long)]
        request_id: String,
        /// Read retained diagnostic evidence only; no provider query or creation.
        #[arg(long, conflicts_with = "provider")]
        status: bool,
        /// Ask the provider for this copy's reason, events and log tail; creates nothing.
        #[arg(long)]
        provider: bool,
        #[arg(long, default_value_t = 200, requires = "provider")]
        lines: u32,
    },
    /// Import a complete plain tar already in an approved OSS dataset prefix.
    ImportOss {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        executor: Option<String>,
        #[arg(long)]
        object_key: String,
        #[arg(long)]
        sha256: String,
        #[arg(long)]
        archive_bytes: u64,
        /// Optional short alias (`@ALIAS`) to bind to the imported asset.
        #[arg(long)]
        alias: Option<String>,
    },
    /// List retained dataset identities and delivery readiness; no backend query.
    #[command(visible_alias = "ls")]
    List {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        executor: Option<String>,
    },
    /// Bind or delete a project-scoped dataset short alias (`--data name=@ALIAS`).
    Alias {
        /// Short alias name (without `@`).
        alias: String,
        /// Target `asset.<sha256>` (required unless `--delete`).
        #[arg(required_unless_present = "delete", conflicts_with = "delete")]
        asset: Option<String>,
        /// Remove this alias instead of binding it.
        #[arg(long)]
        delete: bool,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
    },
    /// List project-scoped dataset aliases (`@ALIAS -> asset.<sha256>`).
    Aliases {
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
    },
    Download {
        /// Asset ID (`asset.<sha256>`).
        asset_pos: Option<String>,
        #[arg(long)]
        asset: Option<String>,
        #[arg(long, short = 'o')]
        output: PathBuf,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        executor: Option<String>,
    },
    /// Prepare data on persistent storage with a zero-GPU copy (PAI: existing Runtime).
    Publish {
        #[arg(long)]
        project: String,
        #[arg(long)]
        executor: String,
        #[arg(long)]
        asset: String,
        #[arg(long)]
        request_id: String,
        #[arg(long)]
        confirmation: String,
        /// PAI: reuse this READY Runtime; no image build is performed.
        #[arg(long)]
        runtime: Option<String>,
    },
    /// Upload a directory as an immutable dataset (`ml-exp data upload ./dir --alias name`).
    Upload {
        /// Directory to upload.
        dir_pos: Option<PathBuf>,
        /// Optional `--directory` flag alias.
        #[arg(long)]
        directory: Option<PathBuf>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// Uses `ml-exp.toml` or saved executor unless given.
        #[arg(long)]
        executor: Option<String>,
        /// Send the parts through the server, when object storage cannot be reached.
        #[arg(long)]
        via_server: bool,
        /// Optional short alias (`@ALIAS`) to bind once the upload completes.
        #[arg(long)]
        alias: Option<String>,
    },
    Show {
        /// Asset ID (`asset.<sha256>`).
        asset_pos: Option<String>,
        #[arg(long)]
        asset: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        executor: Option<String>,
    },
}

#[derive(Subcommand)]
enum Source {
    /// Pack local code without running it, then upload once to an approved Project.
    Import {
        #[arg(long)]
        project: String,
        #[arg(long)]
        directory: PathBuf,
    },
    /// Read and verify one immutable source metadata record.
    Show {
        #[arg(long)]
        project: String,
        #[arg(long)]
        source: String,
    },
    /// Reconcile a possibly lost publication response using its archive SHA.
    Lookup {
        #[arg(long)]
        project: String,
        #[arg(long)]
        sha256: String,
    },
}
impl Source {
    fn validate(&self) -> Result<(), Box<dyn std::error::Error>> {
        let project = match self {
            Self::Import { project, .. }
            | Self::Show { project, .. }
            | Self::Lookup { project, .. } => project,
        };
        ml_exp_core::identity::validate_id(project)?;
        match self {
            Self::Show { source, .. } => {
                ml_exp_core::sources::validate_source_id(source)?;
            }
            Self::Lookup { sha256, .. } => {
                ml_exp_core::sources::validate_archive_digest(sha256)?;
            }
            _ => {}
        }
        Ok(())
    }
}
#[derive(clap::Args)]
struct ProjectTarget {
    project: String,
    #[arg(long, default_value = "")]
    reason: String,
    /// Compare-and-swap against a revision returned by project list.
    #[arg(long)]
    expected_revision: Option<u64>,
}
#[derive(Subcommand)]
enum Project {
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
    fn plan(&self) -> Result<projects::Plan, ml_exp_client::Error> {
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
enum Config {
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
fn parse_attempt_arg(raw: &str) -> Result<String, String> {
    Ok(ml_exp_client::submit::normalize_attempt_id(raw))
}

#[derive(clap::Args)]
struct Target {
    /// Original private experiment JSON state.
    #[arg(long)]
    state: Option<PathBuf>,
    #[arg(long)]
    project: Option<String>,
    #[arg(long)]
    run: Option<String>,
    /// Attempt identity (`attempt-001` or short numeric `1`).
    #[arg(long, value_parser = parse_attempt_arg)]
    attempt: Option<String>,
}
impl Target {
    fn selection(&self) -> observation::Selection<'_> {
        observation::Selection {
            project: self.project.as_deref(),
            run: self.run.as_deref(),
            attempt: self.attempt.as_deref(),
        }
    }
}
#[derive(Subcommand)]
enum Run {
    /// Upload an existing local JSONL stream; never start, stop or signal training.
    Attach {
        #[arg(long)]
        project: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        metrics: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long, conflicts_with = "finish")]
        watch: bool,
        #[arg(long, value_parser = ["succeeded", "failed", "cancelled"])]
        finish: Option<String>,
    },
    /// Read local ingress cursor and daemon W&B progress; no process/provider probe.
    LocalStatus {
        #[arg(long)]
        project: String,
        #[arg(long)]
        run: String,
    },
    /// Prepare a bounded parameter/seed matrix; saves every recovery identity.
    Batch {
        #[arg(long)]
        project: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        state_dir: PathBuf,
    },
    /// Read one status row per saved experiment without submitting any work.
    BatchStatus {
        #[arg(long)]
        state_dir: PathBuf,
    },
    /// Advance environment and data preparation for every saved experiment.
    BatchContinue {
        #[arg(long)]
        state_dir: PathBuf,
        #[arg(long)]
        confirmation: String,
    },
    /// Submit prepared children once, within this batch's concurrency cap.
    BatchSubmit {
        #[arg(long)]
        state_dir: PathBuf,
        #[arg(long)]
        max_active: usize,
        #[arg(long)]
        confirmation: String,
    },
    /// Freeze one experiment configuration; save its recovery identity before sending.
    Start {
        #[arg(long)]
        project: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        state: PathBuf,
    },
    /// Advance the same environment/Run preparation; never submit training.
    Continue {
        #[arg(long)]
        project: String,
        preparation: String,
        #[arg(long)]
        confirmation: String,
    },
    /// Deliver retained cloud metadata with an explicit zero-GPU CPU job.
    Sync {
        submission: String,
        #[arg(long)]
        request_id: String,
        #[arg(long, default_value = "")]
        confirmation: String,
        /// Read retained evidence only; never submit or query the provider.
        #[arg(long, conflicts_with = "retry_failed_job")]
        status: bool,
        /// One CPU retry under the same request, bound to this exact FAILED job.
        #[arg(long)]
        retry_failed_job: Option<String>,
        /// Create or observe one read-only CPU diagnostic; no worker replay.
        #[arg(long, conflicts_with = "retry_failed_job")]
        diagnose: bool,
    },
    /// Show the frozen W&B route and local publication cursors/errors; no cloud request.
    Tracking {
        #[arg(long)]
        project: String,
        #[arg(long)]
        run: String,
    },
    /// Ingest the next metrics history page; repeat until COMPLETE. Does not change the job.
    History { submission: String },
    /// Append a new Attempt from an explicit checkpoint or full restart; does not submit.
    Retry {
        submission: String,
        #[arg(long, default_value = "")]
        confirmation: String,
        #[arg(long)]
        run: String,
        /// The submission's Attempt unless given; a checkpoint names its own.
        #[arg(long)]
        attempt: Option<String>,
        #[arg(
            long,
            required_unless_present = "from_start",
            conflicts_with = "from_start"
        )]
        checkpoint: Option<String>,
        /// Restart from the beginning after the parent job is terminal.
        #[arg(long)]
        from_start: bool,
        #[arg(long, default_value_t = 0.)]
        max_gpu_hours: f64,
        #[arg(long, default_value = "")]
        reason: String,
    },
    /// Cancel an exact owned job; repeated calls reconcile the same cancel intent.
    Cancel {
        submission: String,
        #[arg(long)]
        confirmation: String,
    },
    /// Create immutable Run/Attempt metadata from one local JSON configuration; does not submit.
    Create {
        #[arg(long)]
        project: String,
        #[arg(long)]
        file: PathBuf,
    },
    /// Prepare the already-authored first Run/Attempt; never dispatch a job.
    Prepare {
        #[arg(long)]
        project: String,
        #[arg(long)]
        run: String,
        #[arg(long, default_value_t = 0.)]
        max_gpu_hours: f64,
        #[arg(long, default_value = "")]
        reason: String,
    },
    /// Recover the original preparation after a lost response, without creating one.
    Preparation {
        #[arg(long)]
        project: String,
        #[arg(long)]
        run: String,
    },
    /// Read the exact original Submission.
    Submission { submission: String },
    /// Replace an expired, never-started gate with a fresh one.
    Renew {
        submission: String,
        #[arg(long)]
        request_id: String,
        #[arg(long)]
        confirmation: String,
    },
    /// Dispatch once using the exact confirmation shown by preparation.
    Execute {
        submission: String,
        #[arg(long)]
        confirmation: String,
        /// Why this is being sent; recorded with the execution.
        #[arg(long, default_value = "")]
        reason: String,
    },
    /// Inspect the original scheduler identity; never submit a second job.
    Reconcile { submission: String },
    /// Sample bounded logs, metrics and process evidence from the exact remote worker.
    Refresh { submission: String },
    /// Collect completed process outputs on backend storage.
    Collect { submission: String },
    /// Read the original backend result bundle and retention.
    Artifacts { submission: String },
    /// List files in the verified result archive; reads metadata only.
    Files { submission: String },
    /// Download one file while verifying the archive; never ACK or release it.
    File {
        submission: String,
        #[arg(long)]
        path: String,
        #[arg(long)]
        output: PathBuf,
    },
    /// Download, verify every file, then acknowledge (use --keep to retain the generated archive).
    Download {
        submission: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        keep: bool,
        #[arg(long)]
        keep_state: bool,
    },
    /// Verify a complete backend checkpoint and register its metadata.
    Checkpoint { submission: String },
    /// List registered checkpoints, or read one exact --checkpoint identity.
    Checkpoints {
        #[arg(long)]
        project: String,
        #[arg(long)]
        run: String,
        /// The Run's current Attempt unless given; with --checkpoint, the Attempt that
        /// registered it.
        #[arg(long)]
        attempt: Option<String>,
        #[arg(long)]
        checkpoint: Option<String>,
    },
    /// Remove an ended Attempt's state/ on backend storage once every checkpoint it
    /// registered has a verified object-store copy; outputs/ and records stay.
    PurgeState {
        #[arg(long)]
        project: String,
        #[arg(long)]
        run: String,
        /// The Run's current Attempt unless given.
        #[arg(long)]
        attempt: Option<String>,
        /// PURGE PROJECT/RUN/ATTEMPT; a wrong value prints the exact one.
        #[arg(long)]
        confirmation: String,
    },
    /// Show independent scheduler, training and result-publication evidence.
    Status {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        details: bool,
        /// Observe the same Attempt without submitting or restarting it.
        #[arg(long)]
        watch: bool,
        /// Observation budget; an in-flight HTTP read keeps its own timeout.
        #[arg(long, default_value_t = 1800.0)]
        seconds: f64,
        #[arg(skip)]
        concise: bool,
        #[arg(skip)]
        verbose_json: bool,
    },
    /// Read bounded logs from the bound Attempt.
    Logs {
        #[command(flatten)]
        target: Target,
        #[arg(long, default_value = "both", value_parser = ["both", "stdout", "stderr"])]
        stream: String,
        #[arg(long, short = 'n', visible_alias = "tail", default_value_t = 80)]
        lines: i64,
        /// Return the first N lines instead of tailing.
        #[arg(long)]
        head: bool,
        /// Compact ~12-line digest (startup + milestones + perf + alerts).
        #[arg(long)]
        summary: bool,
        /// Disable stderr duplicate warning collapsing.
        #[arg(long)]
        raw: bool,
        /// Keep only lines containing this substring.
        #[arg(long)]
        grep: Option<String>,
    },
    /// Ask the provider why this Attempt is in its state: reason, pods, events and log tail.
    Diagnose {
        #[command(flatten)]
        target: Target,
        #[arg(long, default_value_t = 200)]
        lines: u32,
    },
    /// Add post-hoc metrics to an ended Attempt as one separate batch; W&B shows them on its Run.
    AppendDerived {
        #[command(flatten)]
        target: Target,
        /// JSONL, one record per line with name, value and unit.
        #[arg(long)]
        metrics: PathBuf,
        /// APPEND PROJECT/RUN/ATTEMPT; a wrong value prints the exact one.
        #[arg(long)]
        confirmation: String,
    },
    /// Publish a finished Attempt again to a new W&B Run without some metric names; deletes no W&B Run.
    RebuildWandb {
        #[command(flatten)]
        target: Target,
        /// One full metric name per line, matched exactly; blank lines are ignored.
        #[arg(long)]
        exclude_names: PathBuf,
        /// REBUILD PROJECT/RUN/ATTEMPT; a wrong value prints the exact one.
        #[arg(long)]
        confirmation: String,
    },
    /// Query arbitrary declared metrics with their original context and units.
    Metrics {
        #[command(flatten)]
        target: Target,
        #[arg(long, default_value_t = 2000)]
        max_points: i64,
        #[arg(long = "name")]
        names: Vec<String>,
    },
}
impl Run {
    fn target(&self) -> Option<&Target> {
        match self {
            Self::Status { target, .. }
            | Self::Logs { target, .. }
            | Self::Diagnose { target, .. }
            | Self::AppendDerived { target, .. }
            | Self::RebuildWandb { target, .. }
            | Self::Metrics { target, .. } => Some(target),
            _ => None,
        }
    }
    fn submission_plan(&self) -> Result<Option<submissions::Plan>, ml_exp_client::Error> {
        let command = match self {
            Self::Sync {
                submission,
                request_id,
                confirmation,
                status,
                retry_failed_job,
                diagnose,
            } => {
                if *diagnose {
                    submissions::Command::SyncDiagnostic {
                        submission,
                        request_id,
                        status: *status,
                    }
                } else if *status {
                    submissions::Command::SyncStatus {
                        submission,
                        request_id,
                    }
                } else if let Some(id) = retry_failed_job {
                    submissions::Command::SyncRetry {
                        submission,
                        request_id,
                        request: ml_exp_core::cloud::exchange::SyncRetry {
                            expected_failed_job_id: id.clone(),
                            confirmation: confirmation.clone(),
                        },
                    }
                } else {
                    submissions::Command::Sync {
                        submission,
                        request_id,
                        confirmation,
                    }
                }
            }
            Self::Tracking { project, run } => submissions::Command::Tracking { project, run },
            Self::History { submission } => submissions::Command::History { submission },
            Self::Cancel {
                submission,
                confirmation,
            } => submissions::Command::Cancel {
                submission,
                confirmation,
            },
            Self::Prepare {
                project,
                run,
                max_gpu_hours,
                reason,
            } => submissions::Command::Prepare {
                project,
                run,
                max_gpu_hours: *max_gpu_hours,
                reason,
            },
            Self::Preparation { project, run } => submissions::Command::Discovery { project, run },
            Self::Submission { submission } => submissions::Command::Show { submission },
            Self::Renew {
                submission,
                request_id,
                confirmation,
            } => submissions::Command::Renew {
                submission,
                request_id,
                confirmation,
            },
            Self::Execute {
                submission,
                confirmation,
                reason,
            } => submissions::Command::Execute {
                submission,
                confirmation,
                reason,
            },
            Self::Reconcile { submission } => submissions::Command::Reconcile { submission },
            Self::Refresh { submission } => submissions::Command::Refresh { submission },
            Self::Checkpoint { submission } => submissions::Command::Checkpoint { submission },
            Self::Checkpoints {
                project,
                run,
                attempt,
                checkpoint,
            } => submissions::Command::Checkpoints {
                project,
                run,
                attempt: attempt.as_deref(),
                checkpoint: checkpoint.as_deref(),
            },
            _ => return Ok(None),
        };
        submissions::plan(command).map(Some)
    }
}

enum Output {
    Json(serde_json::Value),
    Text(String),
}
fn config_path(selected: Option<PathBuf>) -> PathBuf {
    selected.unwrap_or_else(|| {
        let xdg = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from);
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from);
        config::default_config_path(xdg.as_deref(), home.as_deref())
    })
}
fn submissions_directory(config: &std::path::Path) -> PathBuf {
    config
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("submissions")
}
fn default_project_hint(config: &std::path::Path, directory: &std::path::Path) -> Option<String> {
    ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .ok()
        .and_then(|c| c.project)
        .or_else(|| {
            credentials::load_settings(config)
                .ok()
                .and_then(|s| s.project)
        })
        .or_else(|| {
            ml_exp_client::submit::latest(directory)
                .ok()
                .map(|l| l.project)
        })
}

fn merge_positional_run(
    target: &mut Target,
    run_pos: Option<String>,
    config: &std::path::Path,
    directory: &std::path::Path,
) -> Result<(), ml_exp_client::Error> {
    if let Some(pos) = run_pos {
        if target.run.is_some() {
            return Err(ml_exp_client::Error::Submit(
                "pass `<RUN>` positionally or `--run <RUN>`, not both".into(),
            ));
        }
        let (inline_proj, run_name) = {
            let (p, r) = ml_exp_client::submit::split_project_run(target.project.as_deref(), &pos)?;
            (p.map(str::to_owned), r.to_owned())
        };
        if let Some(p) = inline_proj {
            target.project = Some(p);
        }
        target.run = Some(run_name);
    } else if let Some(raw_run) = target.run.clone() {
        if raw_run.contains('/') {
            let (inline_proj, run_name) = {
                let (p, r) =
                    ml_exp_client::submit::split_project_run(target.project.as_deref(), &raw_run)?;
                (p.map(str::to_owned), r.to_owned())
            };
            if let Some(p) = inline_proj {
                target.project = Some(p);
            }
            target.run = Some(run_name);
        }
    }
    if target.run.is_some() && target.project.is_none() && target.state.is_none() {
        let run_name = target.run.as_deref().unwrap_or_default();
        let from_local = ml_exp_client::submit::run_directory(directory, None, run_name)
            .ok()
            .and_then(|d| ml_exp_client::submit::latest(&d).ok().map(|l| l.project));
        target.project = from_local.or_else(|| default_project_hint(config, directory));
    }
    Ok(())
}

/// The short commands are the `run` commands, with defaults filled in.
fn expand(command: Command, config: &std::path::Path) -> Result<Command, ml_exp_client::Error> {
    let directory = submissions_directory(config);
    let unnamed = |target: &Target| target.state.is_none() && target.run.is_none();
    Ok(match command {
        Command::Status {
            runs_pos,
            mut target,
            all_projects,
            group,
            all_groups,
            details,
            verbose_json,
            all,
            watch,
            seconds,
        } => {
            if all_projects {
                return Ok(Command::Ps {
                    project: target.project,
                    group: if all_groups { None } else { group },
                    executor: None,
                    state: None,
                    all,
                    limit: if all { 100 } else { 50 },
                });
            }
            let is_multi_or_glob = runs_pos.len() > 1
                || runs_pos
                    .first()
                    .is_some_and(|s| s.contains('*') || s.contains('?'));
            if is_multi_or_glob {
                return Ok(Command::Status {
                    runs_pos,
                    target,
                    all_projects: false,
                    group,
                    all_groups,
                    details,
                    verbose_json,
                    all,
                    watch,
                    seconds,
                });
            }
            let run_pos = runs_pos.into_iter().next();
            merge_positional_run(&mut target, run_pos, config, &directory)?;
            if all || (unnamed(&target) && !watch && !details) {
                return Ok(Command::List {
                    project: target.project,
                    all_projects: false,
                    group,
                    all_groups,
                    executor: None,
                    limit: if all { 50 } else { 10 },
                    state: None,
                    active: false,
                    metric: Vec::new(),
                    all,
                });
            }
            if unnamed(&target) {
                return Err(ml_exp_client::Error::Submit(
                    "specify which Run to inspect: `ml-exp status <RUN>`".into(),
                ));
            }
            Command::Run {
                command: Run::Status {
                    target,
                    details,
                    watch,
                    seconds,
                    concise: !details,
                    verbose_json: verbose_json || details,
                },
            }
        }
        Command::Logs {
            run_pos,
            mut target,
            stream,
            no_stderr,
            lines,
            head,
            summary,
            raw,
            grep,
        } => {
            merge_positional_run(&mut target, run_pos, config, &directory)?;
            if unnamed(&target) {
                return Err(ml_exp_client::Error::Submit(
                    "specify which Run to inspect: `ml-exp logs <RUN>`".into(),
                ));
            }
            let effective_stream = if no_stderr {
                "stdout".to_owned()
            } else {
                stream
            };
            let (effective_lines, is_head) = match head {
                Some(h) => (h, true),
                None => (lines, false),
            };
            Command::Run {
                command: Run::Logs {
                    target,
                    stream: effective_stream,
                    lines: effective_lines,
                    head: is_head,
                    summary,
                    raw,
                    grep,
                },
            }
        }
        Command::Results {
            ref runs_pos,
            ref run,
            ..
        } if runs_pos.is_empty() && run.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to fetch results from: `ml-exp results <RUN>`".into(),
            ));
        }
        Command::Retry {
            ref run_pos,
            ref run,
            ..
        } if run_pos.is_none() && run.is_none() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to retry: `ml-exp retry <RUN>`".into(),
            ));
        }
        Command::Cancel {
            ref runs_pos,
            ref run,
            ..
        } if runs_pos.is_empty() && run.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "refusing implicit cancel: specify `<RUN>` (`ml-exp cancel <RUN>`)".into(),
            ));
        }
        Command::Metrics {
            ref runs_pos,
            ref runs_flag,
            ..
        } if runs_pos.is_empty() && runs_flag.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "specify one or more Runs: `ml-exp metrics <RUNS>`".into(),
            ));
        }
        other => other,
    })
}
fn run(mut args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let is_human_layer1 = !args.json
        && matches!(
            args.command,
            Command::Submit { .. }
                | Command::Ps { .. }
                | Command::List { .. }
                | Command::Status { .. }
                | Command::Logs { .. }
                | Command::Metrics { .. }
                | Command::Results { .. }
                | Command::Wait { .. }
                | Command::Cat { .. }
                | Command::Reconcile { .. }
                | Command::Retry { .. }
                | Command::Rescale { .. }
                | Command::State { .. }
                | Command::Cancel { .. }
                | Command::Purge { .. }
                | Command::Storage { .. }
                | Command::Backend { .. }
                | Command::Data { .. }
                | Command::Environment { .. }
        );
    ml_exp_client::update::set_banner_suppressed(!is_human_layer1);
    args.command = expand(args.command, &config_path(args.config.clone()))?;
    let results = |value: serde_json::Value| Output::Json(value);
    if let Command::Backend {
        executor: Some(executor),
        ..
    } = &args.command
    {
        ml_exp_core::identity::validate_id(executor)?;
    }
    let batch = match &args.command {
        Command::Run {
            command: Run::Batch { project, file, .. },
        } => Some(ml_exp_client::batch::load(project, file)?),
        _ => None,
    };
    let experiment = match &args.command {
        Command::Run {
            command: Run::Start { project, file, .. },
        } => Some(ml_exp_client::preparations::load(project, file)?),
        _ => None,
    };
    if let Command::Version = &args.command {
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(&serde_json::json!({
                "version": env!("CARGO_PKG_VERSION")
            }))?)?;
        } else {
            write_stdout_line(&format!("ml-exp {}", env!("CARGO_PKG_VERSION")))?;
        }
        return Ok(());
    }
    if let Command::Update { version, check } = &args.command {
        let config_file = config_path(args.config.clone());
        let settings = credentials::load_settings(&config_file).unwrap_or_default();
        let cli_or_env_proxy = args
            .proxy
            .clone()
            .or_else(|| std::env::var("ML_EXPD_PROXY").ok());
        let env_use_system_proxy = std::env::var("ML_EXPD_USE_SYSTEM_PROXY")
            .ok()
            .map(|raw| config::parse_bool_env(&raw))
            .transpose()?;
        let proxy_policy =
            settings.resolve_proxy(cli_or_env_proxy.as_deref(), env_use_system_proxy)?;
        let value =
            ml_exp_client::update::run_with_proxy(version.as_deref(), *check, &proxy_policy)?;
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
        } else {
            write_stdout_line(&presentation::update_summary(&value))?;
        }
        return Ok(());
    }
    let (ambient_repo_cfg, ambient_settings) = if matches!(
        args.command,
        Command::Environment { .. } | Command::Data { .. } | Command::Backend { .. }
    ) || is_human_layer1
    {
        let config_file = config_path(args.config.clone());
        let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
            .unwrap_or_default();
        let settings = credentials::load_settings(&config_file).ok();
        (repo_cfg, settings)
    } else {
        (Default::default(), None)
    };
    let default_proj_pre = ambient_repo_cfg
        .project
        .as_deref()
        .or_else(|| ambient_settings.as_ref().and_then(|s| s.project.as_deref()));
    let default_exec_pre = ambient_repo_cfg.executor.as_deref().or_else(|| {
        ambient_settings
            .as_ref()
            .and_then(|s| s.executor.as_deref())
    });
    let resolve_data_pe = |p: &Option<String>,
                           e: &Option<String>|
     -> Result<(String, String), Box<dyn std::error::Error>> {
        let proj = p
            .as_deref()
            .or(default_proj_pre)
            .ok_or("pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`")?
            .to_owned();
        let exec = e
            .as_deref()
            .or(default_exec_pre)
            .ok_or("pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`")?
            .to_owned();
        Ok((proj, exec))
    };

    let admin_plan = if let Command::Admin { command } = &args.command {
        Some(command.plan()?)
    } else {
        None
    };
    let debug_plan = if let Command::Debug { command } = &args.command {
        Some(command.plan()?)
    } else {
        None
    };
    let runtime_plan = if let Command::Environment { command } = &args.command {
        Some(command.plan_with_default(default_proj_pre)?)
    } else {
        None
    };
    if let Command::Data { command } = &args.command {
        match command {
            Data::Diagnose {
                project,
                executor,
                asset,
                request_id,
                ..
            } => {
                datasets::validate(project, executor, Some(asset))?;
                ml_exp_core::submission::validate_submission_token(request_id)?;
            }
            Data::ImportOss {
                project,
                executor,
                object_key,
                sha256,
                archive_bytes,
                alias,
            } => {
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, None)?;
                if let Some(a) = alias {
                    ml_exp_core::identity::validate_id(a)?;
                }
                ml_exp_core::datasets::oss::Import {
                    object_key: object_key.clone(),
                    sha256: sha256.clone(),
                    archive_bytes: *archive_bytes,
                }
                .validate()?;
            }
            Data::Download {
                asset_pos,
                asset,
                project,
                executor,
                ..
            } => {
                if asset_pos.is_some() && asset.is_some() {
                    return Err("pass `<ASSET>` positionally or `--asset`, not both".into());
                }
                let chosen_asset = asset_pos
                    .as_deref()
                    .or(asset.as_deref())
                    .ok_or("specify `<ASSET>` (`asset.<sha256>`)")?;
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, Some(chosen_asset))?;
            }
            Data::Publish {
                project,
                executor,
                asset,
                request_id,
                confirmation,
                runtime,
            } => {
                datasets::validate(project, executor, Some(asset))?;
                ml_exp_core::submission::validate_submission_token(request_id)?;
                if confirmation != &format!("PUBLISH {asset}") {
                    return Err("invalid exact data publication confirmation".into());
                }
                if runtime.as_deref().is_some_and(|id| {
                    !id.strip_prefix("runtime.").is_some_and(|s| {
                        ml_exp_core::slurm::helper::valid_digest(&format!("sha256:{s}"))
                    })
                }) {
                    return Err("invalid data materialization Runtime identity".into());
                }
            }
            Data::List { project, executor } => {
                for id in [project.as_deref(), executor.as_deref()]
                    .into_iter()
                    .flatten()
                {
                    ml_exp_core::identity::validate_id(id)?;
                }
            }
            Data::Alias {
                alias,
                asset,
                project,
                ..
            } => {
                ml_exp_core::identity::validate_id(alias)?;
                if let Some(p) = project {
                    ml_exp_core::identity::validate_id(p)?;
                }
                if let Some(a) = asset {
                    if !ml_exp_core::datasets::asset_id(a) {
                        return Err("dataset asset must be asset.<64-hex>".into());
                    }
                }
            }
            Data::Aliases { project } => {
                if let Some(p) = project {
                    ml_exp_core::identity::validate_id(p)?;
                }
            }
            Data::Upload {
                dir_pos,
                directory,
                project,
                executor,
                alias,
                ..
            } => {
                if dir_pos.is_some() && directory.is_some() {
                    return Err("pass `<DIRECTORY>` positionally or `--directory`, not both".into());
                }
                if dir_pos.is_none() && directory.is_none() {
                    return Err("specify directory to upload: `ml-exp data upload <DIR>`".into());
                }
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, None)?;
                if let Some(a) = alias {
                    ml_exp_core::identity::validate_id(a)?;
                }
            }
            Data::Show {
                asset_pos,
                asset,
                project,
                executor,
            } => {
                if asset_pos.is_some() && asset.is_some() {
                    return Err("pass `<ASSET>` positionally or `--asset`, not both".into());
                }
                let chosen_asset = asset_pos
                    .as_deref()
                    .or(asset.as_deref())
                    .ok_or("specify `<ASSET>` (`asset.<sha256>`)")?;
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, Some(chosen_asset))?;
            }
        }
    }
    // Business parameter validation precedes config or credential file loading.
    if let Command::Run {
        command:
            Run::Collect { submission }
            | Run::Artifacts { submission }
            | Run::Files { submission }
            | Run::File { submission, .. }
            | Run::Download { submission, .. },
    } = &args.command
    {
        ml_exp_core::operations::validate_action_id(submission).map_err(|_| {
            ml_exp_client::Error::Observation("invalid submission identity; no request sent")
        })?;
    }

    let project_plan = match &args.command {
        Command::Project { command } => Some(command.plan()?),
        _ => None,
    };
    let submission_plan = match &args.command {
        Command::Run {
            command: Run::Create { project, file },
        } => {
            ml_exp_core::identity::validate_id(project)?;
            let mut bytes = Vec::new();
            std::fs::File::open(file)?
                .take(ml_exp_core::first_submission::native::creation::MAX_REQUEST_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            let request =
                ml_exp_core::first_submission::native::creation::Request::from_slice(&bytes)?;
            Some(submissions::plan(submissions::Command::Create {
                project,
                request: &request,
            })?)
        }
        Command::Run {
            command:
                Run::Retry {
                    submission,
                    confirmation,
                    run,
                    attempt,
                    checkpoint,
                    from_start,
                    max_gpu_hours,
                    reason,
                },
        } => {
            let request = ml_exp_core::first_submission::native::retry::Request {
                confirmation: confirmation.clone(),
                resume_from: checkpoint.as_ref().map(|checkpoint| {
                    ml_exp_core::checkpoints::Reference {
                        run_id: run.clone(),
                        attempt_id: attempt.clone().unwrap_or_default(),
                        checkpoint_id: checkpoint.clone(),
                    }
                }),
                restart_from: if *from_start {
                    Some(ml_exp_core::first_submission::native::retry::StartFrom {
                        run_id: run.clone(),
                        attempt_id: attempt.clone().unwrap_or_default(),
                    })
                } else {
                    None
                },
                max_gpu_hours: *max_gpu_hours,
                reason: reason.clone(),
            };
            Some(submissions::plan(submissions::Command::Retry {
                submission,
                request: &request,
            })?)
        }
        Command::Run { command } => command.submission_plan()?,
        _ => None,
    };
    if let Command::Source { command } = &args.command {
        command.validate()?;
    }
    let watch_duration = match &args.command {
        Command::Run {
            command:
                Run::Status {
                    watch: true,
                    seconds,
                    ..
                },
        } => Some(
            std::time::Duration::try_from_secs_f64(*seconds).map_err(|_| {
                ml_exp_client::Error::Observation("status --seconds must be finite and nonnegative")
            })?,
        ),
        _ => None,
    };
    let config = config_path(args.config);
    let settings = credentials::load_settings(&config)?;
    let result = match args.command {
        Command::Config {
            command: Config::Show,
        } => Output::Json(settings.public()),
        Command::Config {
            command:
                Config::Set {
                    token_file,
                    project,
                    executor,
                    use_system_proxy,
                },
        } => {
            if token_file.is_none()
                && project.is_none()
                && executor.is_none()
                && args.proxy.is_none()
                && use_system_proxy.is_none()
            {
                return Err(
                    "set --token-file, --project, --executor, --proxy or --use-system-proxy".into(),
                );
            }
            for id in [&project, &executor].into_iter().flatten() {
                ml_exp_core::identity::validate_id(id)?;
            }
            let project = project.or_else(|| settings.project.clone());
            let executor = executor.or_else(|| settings.executor.clone());
            let mut saved_proxy = settings.proxy.clone();
            let mut saved_use_system_proxy = settings.use_system_proxy;
            if let Some(raw_proxy) = args.proxy.as_deref() {
                match config::parse_proxy_override(raw_proxy)? {
                    config::ProxyPolicy::Direct => {
                        saved_proxy = None;
                        saved_use_system_proxy = false;
                    }
                    config::ProxyPolicy::System => {
                        saved_proxy = None;
                        saved_use_system_proxy = true;
                    }
                    config::ProxyPolicy::Explicit(url) => {
                        saved_proxy = Some(url);
                    }
                }
            }
            if let Some(flag) = use_system_proxy {
                saved_use_system_proxy = flag;
            }
            let mut settings = match token_file {
                Some(token_file) => {
                    let url = args
                        .url
                        .as_deref()
                        .or(settings.url.as_deref())
                        .ok_or("set --url")?;
                    credentials::settings_from_token_file(url, token_file)?
                }
                None => settings,
            };
            settings.project = project;
            settings.executor = executor;
            settings.proxy = saved_proxy;
            settings.use_system_proxy = saved_use_system_proxy;
            credentials::save_settings(&settings, &config)?;
            Output::Json(settings.public())
        }
        command => {
            let target = match &command {
                Command::Run { command } => command.target(),
                _ => None,
            };
            let saved = target
                .and_then(|t| t.state.as_deref())
                .map(session::load_saved)
                .transpose()?;
            let env_token = std::env::var("ML_EXPD_API_TOKEN").ok();
            let env_file = std::env::var_os("ML_EXPD_API_TOKEN_FILE").map(PathBuf::from);
            let cli_or_env_proxy = args
                .proxy
                .clone()
                .or_else(|| std::env::var("ML_EXPD_PROXY").ok());
            let env_use_system_proxy = std::env::var("ML_EXPD_USE_SYSTEM_PROXY")
                .ok()
                .map(|raw| config::parse_bool_env(&raw))
                .transpose()?;
            let proxy_policy =
                settings.resolve_proxy(cli_or_env_proxy.as_deref(), env_use_system_proxy)?;
            let plan = session::connection(
                &settings,
                args.url.as_deref(),
                env_token.as_deref(),
                env_file.as_deref(),
                saved.as_ref(),
                target.map(Target::selection).unwrap_or_default(),
            )?;
            if let Some(target) = target {
                // Reject incomplete or conflicting local identities before even
                // reading the credential or sending the health request.
                observation::begin(&plan.base_url, saved.as_ref(), target.selection())?;
            }
            let token = credentials::load_token(plan.token_source)?;
            let client = Client::new_with_proxy(&plan.base_url, token, &proxy_policy)?;
            if is_human_layer1 {
                let cache_dir = config.parent().unwrap_or(std::path::Path::new("."));
                ml_exp_client::update::set_cache_dir(cache_dir.to_path_buf());
                ml_exp_client::update::check_cached_or_auto_update(
                    cache_dir,
                    Some(&plan.base_url),
                    ambient_repo_cfg.auto_update == Some(true),
                    &proxy_policy,
                );
            }
            match command {
                Command::Submit {
                    target,
                    gpus,
                    min_gpus,
                    queue_timeout,
                    time,
                    project,
                    executor,
                    dir,
                    cpus,
                    memory,
                    data,
                    env,
                    allocation,
                    tracking,
                    mlflow_experiment,
                    wandb_project,
                    wandb_resume_from,
                    keep_state,
                    checkpoint_glob,
                    no_checkpoints,
                    retry_on_preempt,
                    resume_from,
                    fork_state,
                    batch,
                    mount_runs,
                    torchrun,
                    launcher,
                    profile,
                    group,
                    seed,
                    seeds,
                    run,
                    dockerfile,
                    runtime,
                    file,
                    wait,
                    preflight,
                    confirm: ask_confirm,
                    yes: _,
                    detach: _,
                    command,
                } => {
                    let (directory, resolved_run) = match (dir, target, run) {
                        (Some(d), Some(t), None) => (d, Some(t)),
                        (Some(_), Some(_), Some(_)) => {
                            return Err("pass Run name positionally or with --run, not both".into());
                        }
                        (Some(d), None, r) => (d, r),
                        (None, Some(t), Some(r)) => (PathBuf::from(t), Some(r)),
                        (None, Some(t), None) => {
                            let p = std::path::Path::new(&t);
                            if t == "." || p.is_dir() {
                                (PathBuf::from(t), None)
                            } else {
                                (PathBuf::from("."), Some(t))
                            }
                        }
                        (None, None, r) => (PathBuf::from("."), r),
                    };
                    let raw_repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(&directory)?;
                    let file_bytes = file
                        .map(|path| {
                            std::fs::read(&path).map_err(|_| {
                                format!("cannot read the experiment file {}", path.display())
                            })
                        })
                        .transpose()?;
                    if let Some(batch_path) = batch {
                        let raw_text = std::fs::read_to_string(&batch_path).map_err(|_| {
                            format!("cannot read batch spec {}", batch_path.display())
                        })?;
                        let batch_spec = ml_exp_client::batch_submit::BatchSpec::parse(&raw_text)?;
                        let defs = &batch_spec.defaults;
                        let parse_opt_time = |raw: Option<&str>| -> Result<Option<u64>, String> {
                            raw.map(ml_exp_client::submit::parse_time).transpose()
                        };
                        let parse_opt_tracking = |raw: Option<&str>| -> Result<
                            Option<ml_exp_client::submit::Tracking>,
                            String,
                        > {
                            raw.map(ml_exp_client::submit::parse_tracking).transpose()
                        };
                        let def_time = parse_opt_time(defs.time.as_deref())?;
                        let def_qtimeout = parse_opt_time(defs.queue_timeout.as_deref())?;
                        let def_tracking = parse_opt_tracking(defs.tracking.as_deref())?;

                        // Validate all specs up front before submitting any Run.
                        let mut specs = Vec::with_capacity(batch_spec.runs.len());
                        for item in &batch_spec.runs {
                            let eff_profile = item
                                .profile
                                .as_deref()
                                .or(defs.profile.as_deref())
                                .or(profile.as_deref());
                            let profiled = match eff_profile {
                                Some(name) => raw_repo_cfg.with_profile(name)?,
                                None => raw_repo_cfg.clone(),
                            };
                            let eff_exec_opt = item
                                .executor
                                .clone()
                                .or_else(|| defs.executor.clone())
                                .or_else(|| executor.clone());
                            let target_exec = eff_exec_opt
                                .as_deref()
                                .or(profiled.executor.as_deref())
                                .or(settings.executor.as_deref());
                            let repo_cfg = profiled.for_executor(target_exec);
                            let (inline_proj, bare_run) = ml_exp_client::submit::split_project_run(
                                item.project
                                    .as_deref()
                                    .or(defs.project.as_deref())
                                    .or(project.as_deref()),
                                &item.name,
                            )?;
                            let eff_alloc = item
                                .allocation
                                .clone()
                                .or_else(|| defs.allocation.clone())
                                .or_else(|| allocation.clone());
                            let allocation_from_config =
                                eff_alloc.is_none() && repo_cfg.allocation.is_some();

                            let mut merged_env: Vec<(String, String)> =
                                repo_cfg.effective_env().into_iter().collect();
                            for (k, v) in &defs.env {
                                merged_env.retain(|(ek, _)| ek != k);
                                merged_env.push((k.clone(), v.clone()));
                            }
                            for (k, v) in &env {
                                merged_env.retain(|(ek, _)| ek != k);
                                merged_env.push((k.clone(), v.clone()));
                            }
                            for (k, v) in &item.env {
                                merged_env.retain(|(ek, _)| ek != k);
                                merged_env.push((k.clone(), v.clone()));
                            }

                            let mut merged_data = repo_cfg.data.clone();
                            for (n, v) in
                                defs.data.iter().chain(data.iter()).chain(item.data.iter())
                            {
                                merged_data.retain(|(dn, _)| dn != n);
                                merged_data.push((n.clone(), v.clone()));
                            }

                            let mut eff_cmd = if !item.command.is_empty() {
                                item.command.clone()
                            } else if !defs.command.is_empty() {
                                defs.command.clone()
                            } else if !command.is_empty() {
                                command.clone()
                            } else {
                                repo_cfg.command.clone()
                            };
                            if !repo_cfg.args.is_empty() {
                                eff_cmd.extend(repo_cfg.args.clone());
                            }
                            eff_cmd.extend(item.args.clone());

                            let item_launcher = item
                                .launcher
                                .as_deref()
                                .or(defs.launcher.as_deref())
                                .or(launcher.as_deref());
                            let eff_torchrun = match item_launcher {
                                Some(l) if l.eq_ignore_ascii_case("torchrun") => true,
                                Some(l)
                                    if l.eq_ignore_ascii_case("direct")
                                        || l.eq_ignore_ascii_case("none") =>
                                {
                                    false
                                }
                                _ => item
                                    .torchrun
                                    .or(defs.torchrun)
                                    .unwrap_or(torchrun || repo_cfg.torchrun == Some(true)),
                            };
                            let eff_resume = item
                                .fork_state
                                .as_ref()
                                .map(|s| format!("state:{s}"))
                                .or_else(|| item.resume_from.clone())
                                .or_else(|| fork_state.as_ref().map(|s| format!("state:{s}")))
                                .or_else(|| resume_from.clone());
                            let item_time = parse_opt_time(item.time.as_deref())?;
                            let item_qtimeout = parse_opt_time(item.queue_timeout.as_deref())?;
                            let spec = ml_exp_client::submit::spec(
                                ml_exp_client::submit::Options {
                                    project: inline_proj
                                        .map(str::to_owned)
                                        .or_else(|| item.project.clone())
                                        .or_else(|| defs.project.clone())
                                        .or_else(|| project.clone())
                                        .or(repo_cfg.project),
                                    executor: eff_exec_opt.or(repo_cfg.executor),
                                    directory: directory.clone(),
                                    dockerfile: item
                                        .dockerfile
                                        .clone()
                                        .or_else(|| defs.dockerfile.clone())
                                        .or_else(|| dockerfile.clone())
                                        .or(repo_cfg.dockerfile),
                                    runtime: runtime.clone().or(repo_cfg.runtime),
                                    command: eff_cmd,
                                    gpus: item.gpus.or(defs.gpus).or(gpus).or(repo_cfg.gpus),
                                    cpus: item.cpus.or(defs.cpus).or(cpus).or(repo_cfg.cpus),
                                    memory_gb: item
                                        .memory
                                        .or(defs.memory)
                                        .or(memory)
                                        .or(repo_cfg.memory),
                                    walltime_seconds: item_time
                                        .or(def_time)
                                        .or(time)
                                        .or(repo_cfg.walltime_seconds),
                                    seed: item.seed.or(seed),
                                    run_id: Some(bare_run.to_owned()),
                                    data: merged_data,
                                    env: merged_env,
                                    allocation: eff_alloc.or(repo_cfg.allocation),
                                    allocation_from_config,
                                    tracking: tracking.or(def_tracking).or(repo_cfg.tracking),
                                    mlflow_experiment: mlflow_experiment
                                        .clone()
                                        .or_else(|| defs.mlflow_experiment.clone())
                                        .or(repo_cfg.mlflow_experiment),
                                    wandb_project: wandb_project
                                        .clone()
                                        .or_else(|| defs.wandb_project.clone())
                                        .or(repo_cfg.wandb_project),
                                    wandb_resume_from: item
                                        .wandb_resume_from
                                        .clone()
                                        .or_else(|| wandb_resume_from.clone()),
                                    keep_state: item
                                        .keep_state
                                        .or(defs.keep_state)
                                        .unwrap_or(keep_state || repo_cfg.keep_state == Some(true)),
                                    checkpoint_glob: item
                                        .checkpoint_glob
                                        .clone()
                                        .or_else(|| defs.checkpoint_glob.clone())
                                        .or_else(|| checkpoint_glob.clone())
                                        .or(repo_cfg.checkpoint_glob),
                                    no_checkpoints: item
                                        .no_checkpoints
                                        .or(defs.no_checkpoints)
                                        .unwrap_or(
                                            no_checkpoints || repo_cfg.no_checkpoints == Some(true),
                                        ),
                                    retry_on_preempt: item
                                        .retry_on_preempt
                                        .or(defs.retry_on_preempt)
                                        .or(retry_on_preempt)
                                        .or(repo_cfg.retry_on_preempt),
                                    resume_from: eff_resume,
                                    mount_runs: mount_runs.clone(),
                                    torchrun: eff_torchrun,
                                    min_gpus: item
                                        .min_gpus
                                        .or(defs.min_gpus)
                                        .or(min_gpus)
                                        .or(repo_cfg.min_gpus),
                                    fallback_timeout_seconds: item_qtimeout
                                        .or(def_qtimeout)
                                        .or(queue_timeout)
                                        .or(repo_cfg.fallback_timeout_seconds),
                                    group: item
                                        .group
                                        .clone()
                                        .or_else(|| defs.group.clone())
                                        .or_else(|| group.clone())
                                        .or_else(env_group)
                                        .or(repo_cfg.group),
                                },
                                file_bytes.as_deref(),
                                settings.project.as_deref(),
                                settings.executor.as_deref(),
                            )?;
                            ml_exp_core::identity::validate_id(&spec.project)?;
                            ml_exp_core::identity::validate_id(&spec.executor)?;
                            specs.push(spec);
                        }
                        let state_dir = submissions_directory(&config);
                        let mut rows_json = Vec::with_capacity(specs.len());
                        let mut rows_text = Vec::with_capacity(specs.len());
                        let mut had_error = false;
                        for spec in &specs {
                            let rname = spec.run_id.as_deref().unwrap_or("-");
                            let outcome = if preflight {
                                ml_exp_client::submit::preflight(&client, spec)
                            } else {
                                ml_exp_client::submit::run(
                                    &client,
                                    spec,
                                    &state_dir,
                                    hooks(&mut |_| Ok(true), &mut printed, wait),
                                )
                            };
                            match outcome {
                                Ok(val) => {
                                    let st = if preflight {
                                        match val["preflight"].as_str() {
                                            Some("OK") => "PREFLIGHT_OK",
                                            Some("WARNING") => "PREFLIGHT_WARN",
                                            _ if val["ok"] == true => "PREFLIGHT_OK",
                                            _ => "PREFLIGHT_ERR",
                                        }
                                    } else {
                                        val["job_state"]
                                            .as_str()
                                            .or_else(|| val["status"].as_str())
                                            .unwrap_or("SUBMITTED")
                                    };
                                    let sub = val["submission_id"].as_str().unwrap_or("-");
                                    rows_text.push((
                                        rname.to_owned(),
                                        st.to_owned(),
                                        spec.executor.clone(),
                                        format!("{}g", spec.gpus),
                                        sub.to_owned(),
                                    ));
                                    rows_json.push(val);
                                }
                                Err(err) => {
                                    had_error = true;
                                    rows_text.push((
                                        rname.to_owned(),
                                        "ERROR".into(),
                                        spec.executor.clone(),
                                        format!("{}g", spec.gpus),
                                        err.to_string(),
                                    ));
                                    rows_json.push(serde_json::json!({
                                        "run_id": rname,
                                        "executor": spec.executor,
                                        "gpus": spec.gpus,
                                        "status": "ERROR",
                                        "error": err.to_string(),
                                    }));
                                }
                            }
                        }
                        if args.json {
                            let doc = serde_json::json!({
                                "batch_count": rows_json.len(),
                                "ok": !had_error,
                                "runs": rows_json,
                            });
                            if had_error {
                                write_stdout_line(&serde_json::to_string_pretty(&doc)?)?;
                                return Err(Box::new(Reported(
                                    "one or more batch Runs failed to submit".into(),
                                )));
                            }
                            Output::Json(doc)
                        } else {
                            let mut w = [3usize, 5, 8, 4];
                            for (r, s, e, g, _) in &rows_text {
                                w[0] = w[0].max(r.len());
                                w[1] = w[1].max(s.len());
                                w[2] = w[2].max(e.len());
                                w[3] = w[3].max(g.len());
                            }
                            let mut out = vec![format!(
                                "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  SUBMISSION",
                                "RUN",
                                "STATE",
                                "EXECUTOR",
                                "GPUS",
                                w0 = w[0],
                                w1 = w[1],
                                w2 = w[2],
                                w3 = w[3]
                            )];
                            for (r, s, e, g, sub) in &rows_text {
                                out.push(format!(
                                    "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {sub}",
                                    r,
                                    s,
                                    e,
                                    g,
                                    w0 = w[0],
                                    w1 = w[1],
                                    w2 = w[2],
                                    w3 = w[3]
                                ));
                            }
                            let rendered = out.join("\n");
                            if had_error {
                                write_stdout_line(&rendered)?;
                                return Err(Box::new(Reported(
                                    "one or more batch Runs failed to submit".into(),
                                )));
                            }
                            Output::Text(rendered)
                        }
                    } else {
                        let (inline_proj, run_id) = match resolved_run.as_deref() {
                            Some(raw) => {
                                let (ip, rn) = ml_exp_client::submit::split_project_run(
                                    project.as_deref(),
                                    raw,
                                )?;
                                (ip.map(str::to_owned), Some(rn.to_owned()))
                            }
                            None => (None, None),
                        };
                        let profiled_cfg = match profile.as_deref() {
                            Some(name) => raw_repo_cfg.with_profile(name)?,
                            None => raw_repo_cfg,
                        };
                        let target_executor = executor
                            .as_deref()
                            .or(profiled_cfg.executor.as_deref())
                            .or(settings.executor.as_deref());
                        let repo_cfg = profiled_cfg.for_executor(target_executor);
                        let allocation_from_config =
                            allocation.is_none() && repo_cfg.allocation.is_some();
                        let mut merged_env: Vec<(String, String)> =
                            repo_cfg.effective_env().into_iter().collect();
                        for (k, v) in env {
                            merged_env.retain(|(ek, _)| ek != &k);
                            merged_env.push((k, v));
                        }
                        let mut merged_data = repo_cfg.data.clone();
                        for (name, val) in data {
                            merged_data.retain(|(dn, _)| dn != &name);
                            merged_data.push((name, val));
                        }
                        let effective_command = if command.is_empty() {
                            let mut combined = repo_cfg.command.clone();
                            combined.extend(repo_cfg.args.clone());
                            combined
                        } else if !repo_cfg.command.is_empty()
                            && command.first().is_some_and(|first| first.starts_with('-'))
                        {
                            let mut combined = repo_cfg.command.clone();
                            combined.extend(repo_cfg.args.clone());
                            combined.extend(command);
                            combined
                        } else {
                            let mut combined = command;
                            if !repo_cfg.args.is_empty() {
                                combined.extend(repo_cfg.args.clone());
                            }
                            combined
                        };
                        let effective_torchrun = match launcher.as_deref() {
                            Some(l) if l.eq_ignore_ascii_case("torchrun") => true,
                            Some(l)
                                if l.eq_ignore_ascii_case("direct")
                                    || l.eq_ignore_ascii_case("none") =>
                            {
                                false
                            }
                            _ => torchrun || repo_cfg.torchrun == Some(true),
                        };
                        let effective_resume =
                            fork_state.map(|s| format!("state:{s}")).or(resume_from);
                        let spec = ml_exp_client::submit::spec(
                            ml_exp_client::submit::Options {
                                project: inline_proj.or(project).or(repo_cfg.project),
                                executor: executor.or(repo_cfg.executor),
                                directory,
                                dockerfile: dockerfile.or(repo_cfg.dockerfile),
                                runtime: runtime.or(repo_cfg.runtime),
                                command: effective_command,
                                gpus: gpus.or(repo_cfg.gpus),
                                cpus: cpus.or(repo_cfg.cpus),
                                memory_gb: memory.or(repo_cfg.memory),
                                walltime_seconds: time.or(repo_cfg.walltime_seconds),
                                seed,
                                run_id,
                                data: merged_data,
                                env: merged_env,
                                allocation: allocation.or(repo_cfg.allocation),
                                allocation_from_config,
                                tracking: tracking.or(repo_cfg.tracking),
                                mlflow_experiment: mlflow_experiment.or(repo_cfg.mlflow_experiment),
                                wandb_project: wandb_project.or(repo_cfg.wandb_project),
                                wandb_resume_from,
                                keep_state: keep_state || repo_cfg.keep_state == Some(true),
                                checkpoint_glob: checkpoint_glob.or(repo_cfg.checkpoint_glob),
                                no_checkpoints: no_checkpoints
                                    || repo_cfg.no_checkpoints == Some(true),
                                retry_on_preempt: retry_on_preempt.or(repo_cfg.retry_on_preempt),
                                resume_from: effective_resume,
                                mount_runs,
                                torchrun: effective_torchrun,
                                min_gpus: min_gpus.or(repo_cfg.min_gpus),
                                fallback_timeout_seconds: queue_timeout
                                    .or(repo_cfg.fallback_timeout_seconds),
                                group: group.or_else(env_group).or(repo_cfg.group),
                            },
                            file_bytes.as_deref(),
                            settings.project.as_deref(),
                            settings.executor.as_deref(),
                        )?;
                        ml_exp_core::identity::validate_id(&spec.project)?;
                        ml_exp_core::identity::validate_id(&spec.executor)?;
                        if preflight {
                            let val = ml_exp_client::submit::preflight_with_seeds(
                                &client, &spec, &seeds,
                            )?;
                            if args.json {
                                Output::Json(val)
                            } else {
                                Output::Text(presentation::preflight_summary(&val))
                            }
                        } else {
                            let auto_yes = !ask_confirm;
                            let value = if !seeds.is_empty() {
                                ml_exp_client::submit::run_seeds(
                                    &client,
                                    &spec,
                                    &seeds,
                                    &submissions_directory(&config),
                                    hooks(
                                        &mut |summary| confirm(summary, auto_yes),
                                        &mut printed,
                                        wait,
                                    ),
                                )?
                            } else {
                                ml_exp_client::submit::run(
                                    &client,
                                    &spec,
                                    &submissions_directory(&config),
                                    hooks(
                                        &mut |summary| confirm(summary, auto_yes),
                                        &mut printed,
                                        wait,
                                    ),
                                )?
                            };
                            report(value, args.json)?
                        }
                    }
                }
                Command::Status {
                    runs_pos,
                    target,
                    details,
                    verbose_json,
                    all,
                    ..
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let state_dir = submissions_directory(&config);
                    let default_proj = target
                        .project
                        .as_deref()
                        .or(repo_cfg.project.as_deref())
                        .or(settings.project.as_deref())
                        .map(str::to_owned)
                        .or_else(|| {
                            ml_exp_client::submit::latest(&state_dir)
                                .ok()
                                .map(|l| l.project)
                        });
                    let health = client.health()?;
                    let mut cached_lists: std::collections::BTreeMap<
                        (String, String),
                        Vec<String>,
                    > = std::collections::BTreeMap::new();
                    let mut resolved: Vec<(String, String)> = Vec::new();
                    for raw in &runs_pos {
                        let (inline_p, r_pat) = if let Some((p, r)) = raw.split_once('/') {
                            (Some(p), r)
                        } else {
                            (None, raw.as_str())
                        };
                        let proj = inline_p
                            .or(default_proj.as_deref())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?
                            .to_owned();
                        ml_exp_core::identity::validate_id(&proj)?;
                        if r_pat.contains('*') || r_pat.contains('?') {
                            let literal_prefix = r_pat
                                .split(['*', '?'])
                                .next()
                                .filter(|p| {
                                    !p.is_empty()
                                        && p.len() <= 128
                                        && p.bytes().all(|b| {
                                            b.is_ascii_alphanumeric()
                                                || matches!(b, b'.' | b'_' | b'-')
                                        })
                                })
                                .unwrap_or("");
                            let cache_key = (proj.clone(), literal_prefix.to_owned());
                            let names = match cached_lists.get(&cache_key) {
                                Some(list) => list.clone(),
                                None => {
                                    let mut path = format!(
                                        "/api/runs/{}?limit=200",
                                        observation::segment(&proj)?
                                    );
                                    if !literal_prefix.is_empty() {
                                        path.push_str("&prefix=");
                                        path.push_str(literal_prefix);
                                    }
                                    let list_val = client.get(&path)?;
                                    let ids: Vec<String> = list_val["runs"]
                                        .as_array()
                                        .map(|arr| {
                                            arr.iter()
                                                .filter(|r| {
                                                    all || r.get("state").and_then(|v| v.as_str())
                                                        != Some("NOT_SUBMITTED")
                                                })
                                                .filter_map(|r| {
                                                    r.get("run_id")
                                                        .and_then(|v| v.as_str())
                                                        .map(str::to_owned)
                                                })
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    cached_lists.insert(cache_key, ids.clone());
                                    ids
                                }
                            };
                            for id in names {
                                if presentation::glob_match(r_pat, &id) {
                                    let pair = (proj.clone(), id);
                                    if !resolved.contains(&pair) {
                                        resolved.push(pair);
                                    }
                                }
                            }
                        } else {
                            ml_exp_core::identity::validate_id(r_pat)?;
                            let pair = (proj, r_pat.to_owned());
                            if !resolved.contains(&pair) {
                                resolved.push(pair);
                            }
                        }
                    }
                    if resolved.is_empty() {
                        if args.json {
                            Output::Json(serde_json::json!([]))
                        } else {
                            Output::Text("No Runs matched.".into())
                        }
                    } else {
                        const MAX_MULTI_STATUS: usize = 30;
                        const MAX_STATUS_CONCURRENCY: usize = 4;
                        if resolved.len() > MAX_MULTI_STATUS {
                            eprintln!(
                                "note: showing first {MAX_MULTI_STATUS} of {} matched Runs",
                                resolved.len()
                            );
                            resolved.truncate(MAX_MULTI_STATUS);
                        }
                        let total = resolved.len();
                        let workers = total.min(MAX_STATUS_CONCURRENCY);
                        let next_idx = std::sync::atomic::AtomicUsize::new(0);
                        let slots: Vec<
                            std::sync::Mutex<
                                Option<Result<serde_json::Value, ml_exp_client::Error>>,
                            >,
                        > = (0..total).map(|_| std::sync::Mutex::new(None)).collect();
                        std::thread::scope(|scope| {
                            for _ in 0..workers {
                                let client_ref = &client;
                                let health_ref = &health;
                                let resolved_ref = &resolved;
                                let next_ref = &next_idx;
                                let slots_ref = &slots;
                                scope.spawn(move || {
                                    loop {
                                        let idx = next_ref
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        if idx >= resolved_ref.len() {
                                            break;
                                        }
                                        let (proj, run_id) = &resolved_ref[idx];
                                        let sel = observation::Selection {
                                            project: Some(proj.as_str()),
                                            run: Some(run_id.as_str()),
                                            attempt: None,
                                        };
                                        let res = status::observe(
                                            client_ref, health_ref, None, sel, details,
                                        );
                                        if let Ok(mut guard) = slots_ref[idx].lock() {
                                            *guard = Some(res);
                                        }
                                    }
                                });
                            }
                        });
                        let mut statuses = Vec::with_capacity(total);
                        for slot in slots {
                            let res = slot
                                .into_inner()
                                .ok()
                                .flatten()
                                .ok_or(ml_exp_client::Error::Response)?;
                            statuses.push(res?);
                        }
                        if args.json {
                            if verbose_json || details {
                                Output::Json(serde_json::Value::Array(statuses))
                            } else {
                                Output::Json(serde_json::Value::Array(
                                    statuses
                                        .iter()
                                        .map(presentation::compact_status_json)
                                        .collect(),
                                ))
                            }
                        } else {
                            Output::Text(presentation::compact_status_table(&statuses))
                        }
                    }
                }
                Command::Metrics {
                    runs_pos,
                    runs_flag,
                    project,
                    keys,
                    steps,
                    rows,
                    max_points,
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = project
                        .as_deref()
                        .or(repo_cfg.project.as_deref())
                        .or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let mut raw_runs = runs_pos;
                    raw_runs.extend(runs_flag);
                    raw_runs.retain(|s| !s.trim().is_empty());
                    if raw_runs.is_empty() {
                        return Err(
                            "specify which Run(s) to compare: `ml-exp metrics <RUN>[,<RUN2>...]`"
                                .into(),
                        );
                    }
                    let wanted_keys = if keys.is_empty() {
                        repo_cfg.metrics
                    } else {
                        keys
                    };
                    client.health()?;
                    let mut fetched: Vec<(String, serde_json::Value)> =
                        Vec::with_capacity(raw_runs.len());
                    for raw in &raw_runs {
                        let (inline_p, r_name) =
                            ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
                        let proj = inline_p
                            .or(default_proj)
                            .map(str::to_owned)
                            .or_else(|| {
                                ml_exp_client::submit::latest(&state_dir)
                                    .ok()
                                    .map(|l| l.project)
                            })
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?;
                        let sel = observation::Selection {
                            project: Some(&proj),
                            run: Some(r_name),
                            attempt: None,
                        };
                        let payload = read::observe(
                            &client,
                            None,
                            sel,
                            read::View::Metrics {
                                max_points,
                                names: (!wanted_keys.is_empty()).then(|| wanted_keys.clone()),
                            },
                        )?;
                        fetched.push((r_name.to_owned(), payload));
                    }
                    if args.json {
                        if fetched.len() == 1 {
                            Output::Json(fetched.remove(0).1)
                        } else {
                            let map: serde_json::Map<String, serde_json::Value> =
                                fetched.into_iter().collect();
                            Output::Json(serde_json::Value::Object(map))
                        }
                    } else {
                        Output::Text(presentation::metrics_compare_at_steps(
                            &fetched,
                            &wanted_keys,
                            &steps,
                            rows,
                        ))
                    }
                }
                Command::Results {
                    runs_pos,
                    run,
                    project,
                    output,
                    keep: _,
                    purge_server,
                    keep_state,
                    collect,
                    quiet,
                } => {
                    let mut targets = runs_pos;
                    targets.extend(run);
                    targets.retain(|s| !s.trim().is_empty());
                    if targets.is_empty() {
                        return Err(
                            "specify which Run's results to fetch: `ml-exp results <RUN> [<RUN2>...]`"
                                .into(),
                        );
                    }
                    let is_tar_output = output
                        .as_ref()
                        .and_then(|p| p.extension())
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("tar"));
                    if targets.len() > 1 && is_tar_output {
                        return Err(
                            "--output *.tar can only be used with a single Run; pass a directory for multiple Runs"
                                .into(),
                        );
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;
                    let multi = targets.len() > 1;
                    let mut collected: Vec<(String, String, serde_json::Value)> =
                        Vec::with_capacity(targets.len());
                    for raw_target in &targets {
                        let chosen_dir = ml_exp_client::submit::sync_run_directory(
                            &client,
                            &state_dir,
                            project.as_deref(),
                            default_proj,
                            raw_target,
                        )?;
                        let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                        let submission =
                            latest
                                .submission_id
                                .ok_or(ml_exp_client::Error::Observation(
                                    "this Run is still being prepared, so it has no results yet",
                                ))?;
                        let val = if collect {
                            artifacts::observe(&client, &submission, true, &health)?
                        } else {
                            if keep_state {
                                ml_exp_client::purge_state::set_keep_state_for_submission(
                                    &client,
                                    &submission,
                                    true,
                                )?;
                            }
                            let dest = match output.as_ref() {
                                Some(base) if multi => base.join(&latest.run_id),
                                Some(base) => base.clone(),
                                None => PathBuf::from("results").join(&latest.run_id),
                            };
                            let is_tar = dest
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("tar"));
                            let mut downloaded = if is_tar {
                                artifacts::download(
                                    &client,
                                    &submission,
                                    &dest,
                                    purge_server,
                                    &health,
                                )?
                            } else {
                                artifacts::download_and_extract(
                                    &client,
                                    &submission,
                                    &dest,
                                    purge_server,
                                    &health,
                                )?
                            };
                            if keep_state {
                                if let Some(obj) = downloaded.as_object_mut() {
                                    obj.insert("keep_state".into(), serde_json::json!(true));
                                }
                            }
                            downloaded
                        };
                        collected.push((latest.project, latest.run_id, val));
                    }
                    if args.json {
                        if collected.len() == 1 {
                            Output::Json(collected.remove(0).2)
                        } else {
                            let arr: Vec<_> = collected.into_iter().map(|(_, _, v)| v).collect();
                            Output::Json(serde_json::json!({ "results": arr }))
                        }
                    } else if quiet || multi {
                        let lines: Vec<String> = collected
                            .iter()
                            .map(|(_, r, v)| {
                                if let Some(dir) = v.get("extracted_dir").and_then(|x| x.as_str()) {
                                    let count = v
                                        .get("files_extracted")
                                        .and_then(|x| x.as_u64())
                                        .unwrap_or(0);
                                    format!("{r}: {count} files OK -> {dir}")
                                } else if let Some(arch) =
                                    v.get("local_archive").and_then(|x| x.as_str())
                                {
                                    format!("{r}: verified -> {arch}")
                                } else {
                                    let st = v
                                        .get("status")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("collection requested");
                                    format!("{r}: {st}")
                                }
                            })
                            .collect();
                        Output::Text(lines.join("\n"))
                    } else {
                        let (p, r, v) = &collected[0];
                        Output::Text(presentation::results(p, r, v))
                    }
                }
                Command::Wait {
                    runs,
                    project,
                    until,
                    any,
                    timeout,
                    interval,
                    tail,
                } => {
                    let cond = ml_exp_client::wait::WaitUntil::parse(&until)?;
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let health = client.health()?;
                    let mut targets = Vec::with_capacity(runs.len());
                    for raw in runs {
                        let (inline_proj, run_id) =
                            ml_exp_client::submit::split_project_run(project.as_deref(), &raw)?;
                        let proj = inline_proj
                            .or(project.as_deref())
                            .or(default_proj)
                            .ok_or(
                                "specify --project (or set project in ml-exp.toml / ml-exp config)",
                            )?
                            .to_owned();
                        ml_exp_core::identity::validate_id(&proj)?;
                        ml_exp_core::identity::validate_id(run_id)?;
                        targets.push(ml_exp_client::wait::WaitTarget {
                            project: proj,
                            run_id: run_id.to_owned(),
                            attempt: None,
                        });
                    }
                    let opts = ml_exp_client::wait::Options {
                        until: cond,
                        any,
                        timeout: std::time::Duration::from_secs(timeout),
                        interval: std::time::Duration::from_secs(interval),
                        tail_lines: tail,
                    };
                    let res = ml_exp_client::wait::run(&client, &health, &targets, &opts, |msg| {
                        eprintln!("{msg}");
                    })?;
                    if !res.exit_ok {
                        if args.json {
                            write_stdout_line(&serde_json::to_string_pretty(&res.value)?)?;
                        } else {
                            eprintln!("{}", presentation::wait_summary(&res.value));
                        }
                        return Err(format!(
                            "wait ended with {}",
                            res.value["status"].as_str().unwrap_or("FAILED")
                        )
                        .into());
                    }
                    if args.json {
                        Output::Json(res.value)
                    } else {
                        Output::Text(presentation::wait_summary(&res.value))
                    }
                }
                Command::Cat {
                    run,
                    path,
                    project,
                    max_bytes,
                    no_limit,
                    output,
                    all,
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &run,
                    )?;
                    let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                    let submission =
                        latest
                            .submission_id
                            .ok_or(ml_exp_client::Error::Observation(
                                "this Run is still being prepared, so it has no results yet",
                            ))?;
                    match path {
                        None => {
                            if output.is_some() {
                                return Err("`-o/--output` requires `<PATH>` (`ml-exp cat <RUN> <PATH> -o FILE`)".into());
                            }
                            let listed = artifacts::files(&client, &submission, &health)?;
                            if args.json {
                                Output::Json(listed)
                            } else {
                                Output::Text(presentation::archive_file_list(
                                    &latest.project,
                                    &latest.run_id,
                                    &listed,
                                    all,
                                ))
                            }
                        }
                        Some(rel_path) => {
                            if let Some(dest) = output {
                                let val = artifacts::download_file(
                                    &client,
                                    &submission,
                                    &rel_path,
                                    &dest,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    Output::Text(format!(
                                        "Pulled {}/{} -> {}",
                                        latest.run_id,
                                        rel_path,
                                        dest.display()
                                    ))
                                }
                            } else {
                                let effective_limit = if no_limit { 0 } else { max_bytes };
                                let val = artifacts::cat_file(
                                    &client,
                                    &submission,
                                    &rel_path,
                                    effective_limit,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    if val["truncated"] == true {
                                        eprintln!(
                                            "warning: truncated {} to {} of {} bytes (pass --no-limit, --max-bytes 0, or -o FILE for the full file)",
                                            rel_path, val["returned_bytes"], val["bytes"]
                                        );
                                    }
                                    Output::Text(
                                        val["content"].as_str().unwrap_or_default().to_owned(),
                                    )
                                }
                            }
                        }
                    }
                }
                Command::Reconcile {
                    run_pos,
                    run,
                    project,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to reconcile: `ml-exp reconcile <RUN>`")?;
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                    let submission =
                        latest
                            .submission_id
                            .ok_or(ml_exp_client::Error::Observation(
                                "this Run has no submission to reconcile yet",
                            ))?;
                    let plan = submissions::plan(submissions::Command::Reconcile {
                        submission: &submission,
                    })?;
                    let val = submissions::execute(&client, &plan, &health)?;
                    if args.json {
                        Output::Json(val)
                    } else {
                        let st = val["status"].as_str().unwrap_or("UNKNOWN");
                        let err = val["execution"]["error"]
                            .as_str()
                            .map(|e| format!(" ({e})"))
                            .unwrap_or_default();
                        let sched_state = val
                            .pointer("/cloud_observation/observation/state")
                            .or_else(|| val.pointer("/execution/result/observation/status/state"))
                            .or_else(|| val.pointer("/execution/result/observation/state"))
                            .and_then(serde_json::Value::as_str);
                        let native_state = val
                            .pointer("/cloud_observation/observation/provider_state")
                            .and_then(serde_json::Value::as_str);
                        let sched_suffix = match (sched_state, native_state) {
                            (Some(s), Some(n)) if !n.is_empty() && !s.eq_ignore_ascii_case(n) => {
                                format!(" · {s} ({n})")
                            }
                            (Some(s), _) => format!(" · {s}"),
                            _ => String::new(),
                        };
                        Output::Text(format!(
                            "Reconciled {}/{} ({submission}): {st}{sched_suffix}{err}",
                            latest.project, latest.run_id
                        ))
                    }
                }
                Command::Cancel {
                    runs_pos,
                    run,
                    project,
                    confirm: ask_confirm,
                    yes: _,
                } => {
                    let mut targets = runs_pos;
                    targets.extend(run);
                    targets.retain(|s| !s.trim().is_empty());
                    if targets.is_empty() {
                        return Err(
                            "specify which Run(s) to cancel: `ml-exp cancel <RUN> [<RUN2>...]`"
                                .into(),
                        );
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let auto_yes = !ask_confirm;
                    let mut cancelled_vals = Vec::with_capacity(targets.len());
                    let mut cancelled_names = Vec::with_capacity(targets.len());
                    for raw in &targets {
                        let chosen_dir = ml_exp_client::submit::sync_run_directory(
                            &client,
                            &state_dir,
                            project.as_deref(),
                            default_proj,
                            raw,
                        )?;
                        let rec = ml_exp_client::submit::latest(&chosen_dir)?;
                        let value = ml_exp_client::submit::cancel(
                            &client,
                            &chosen_dir,
                            hooks(
                                &mut |summary| confirm(summary, auto_yes),
                                &mut printed,
                                false,
                            ),
                        )?;
                        cancelled_names.push(rec.run_id);
                        cancelled_vals.push(value);
                    }
                    if args.json {
                        if cancelled_vals.len() == 1 {
                            Output::Json(cancelled_vals.remove(0))
                        } else {
                            Output::Json(serde_json::json!({ "cancelled": cancelled_vals }))
                        }
                    } else {
                        let mut verified: Vec<String> = Vec::new();
                        let mut pending: Vec<String> = Vec::new();
                        let mut uncertain: Vec<String> = Vec::new();
                        for (name, val) in cancelled_names.iter().zip(cancelled_vals.iter()) {
                            let is_uncertain = val["delivery_uncertain"] == true;
                            let is_verified = val["cancellation"]["termination_verified"] == true
                                || val["cloud_observation"]["termination_verified"] == true;
                            if is_uncertain {
                                let reason = val["delivery_reason"]
                                    .as_str()
                                    .unwrap_or("backend unreachable or timeout");
                                uncertain.push(format!("{name} ({reason})"));
                            } else if is_verified {
                                verified.push(name.clone());
                            } else {
                                pending.push(name.clone());
                            }
                        }
                        let mut lines = Vec::new();
                        if !verified.is_empty() {
                            lines.push(format!(
                                "Cancelled (termination verified): {}.",
                                verified.join(", ")
                            ));
                        }
                        if !pending.is_empty() {
                            lines.push(format!(
                                "Cancel requested for: {}. `ml-exp status` shows when stopped.",
                                pending.join(", ")
                            ));
                        }
                        if !uncertain.is_empty() {
                            lines.push(format!(
                                "WARNING: cancel delivery UNCERTAIN (remote job/container may STILL BE RUNNING): {}. Re-run `ml-exp cancel` once the backend is reachable.",
                                uncertain.join(", ")
                            ));
                            write_stdout_line(&lines.join("\n"))?;
                            return Err(Box::new(Reported(
                                "cancel could not be confirmed on remote backend".into(),
                            )));
                        }
                        Output::Text(lines.join("\n"))
                    }
                }
                Command::Purge {
                    runs,
                    project,
                    attempt,
                    unfinished,
                    force,
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    client.health()?;
                    let mut results_list = Vec::with_capacity(runs.len());
                    for raw in &runs {
                        let (inline_p, r_name) =
                            ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
                        let proj = inline_p
                            .or(default_proj)
                            .map(str::to_owned)
                            .or_else(|| {
                                ml_exp_client::submit::latest(&state_dir)
                                    .ok()
                                    .map(|l| l.project)
                            })
                            .ok_or("pass --project or set `project` in ml-exp.toml")?;
                        let val = ml_exp_client::purge_state::purge_auto(
                            &client,
                            &proj,
                            r_name,
                            attempt.as_deref(),
                            unfinished,
                            force,
                        )?;
                        results_list.push((proj, r_name.to_owned(), val));
                    }
                    if args.json {
                        if results_list.len() == 1 {
                            Output::Json(results_list.remove(0).2)
                        } else {
                            let arr: Vec<_> = results_list.into_iter().map(|(_, _, v)| v).collect();
                            Output::Json(serde_json::json!({ "purges": arr }))
                        }
                    } else {
                        let mut any_force_hint = false;
                        let lines: Vec<String> = results_list
                            .iter()
                            .map(|(p, r, v)| {
                                let status = v["status"].as_str().unwrap_or("REQUESTED");
                                let codes: Vec<&str> = v["blocked_by"]
                                    .as_array()
                                    .map(|b| b.iter().filter_map(|x| x.as_str()).collect())
                                    .unwrap_or_default();
                                if !force
                                    && status == "BLOCKED"
                                    && !codes.contains(&"ATTEMPT_NOT_TERMINAL")
                                    && !codes.contains(&"SYNC_IN_PROGRESS")
                                    && !codes.contains(&"MOUNTED_BY_ACTIVE_RUN")
                                    && !codes.is_empty()
                                {
                                    any_force_hint = true;
                                }
                                let dependents: Vec<&str> = v["active_dependents"]
                                    .as_array()
                                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                                    .unwrap_or_default();
                                let dep_note = if dependents.is_empty() {
                                    String::new()
                                } else {
                                    format!("; active dependents: {}", dependents.join(", "))
                                };
                                let blocked = if codes.is_empty() {
                                    String::new()
                                } else {
                                    format!(" (blocked by: {}{dep_note})", codes.join(", "))
                                };
                                format!("{p}/{r}: state/ purge {status}{blocked}")
                            })
                            .collect();
                        let mut text = lines.join("\n");
                        if any_force_hint {
                            text.push_str("\nhint: pass --force (or --discard) to discard unsynced/unarchived state/ and reclaim CPFS quota immediately");
                        }
                        Output::Text(text)
                    }
                }
                Command::Storage {
                    project,
                    all_projects,
                    live: _,
                    all,
                } => {
                    let target_project = if all_projects {
                        None
                    } else {
                        let repo_project = ml_exp_client::repo_config::RepoConfig::discover(
                            std::path::Path::new("."),
                        )
                        .ok()
                        .and_then(|c| c.project);
                        project
                            .or(repo_project)
                            .or_else(|| settings.project.clone())
                    };
                    let doc = ml_exp_client::purge_state::storage(
                        &client,
                        target_project.as_deref(),
                        !all,
                    )?;
                    if args.json {
                        Output::Json(doc)
                    } else {
                        Output::Text(ml_exp_client::purge_state::render_storage(&doc, all))
                    }
                }
                Command::Retry {
                    run_pos,
                    run,
                    project,
                    checkpoint,
                    gpus,
                    cpus,
                    memory,
                    time,
                    allocation,
                    min_gpus,
                    queue_timeout,
                    retry_on_preempt,
                    new_run,
                    wait,
                    confirm: ask_confirm,
                    yes: _,
                    detach: _,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let overrides = ml_exp_client::submit::RetryOverrides {
                        new_run_id: new_run,
                        gpus,
                        cpus,
                        memory_gb: memory,
                        walltime_seconds: time,
                        allocation,
                        retry_on_preempt,
                        min_gpus,
                        fallback_timeout_seconds: queue_timeout,
                        checkpoint: checkpoint.clone(),
                    };
                    let state_dir = submissions_directory(&config);
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to retry: `ml-exp retry <RUN>`")?;
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let auto_yes = !ask_confirm;
                    let value = if overrides.has_shape_changes() {
                        ml_exp_client::submit::continue_with_overrides(
                            &client,
                            &state_dir,
                            &chosen_dir,
                            overrides,
                            hooks(
                                &mut |summary| confirm(summary, auto_yes),
                                &mut printed,
                                wait,
                            ),
                        )?
                    } else {
                        ml_exp_client::submit::retry(
                            &client,
                            &chosen_dir,
                            checkpoint,
                            hooks(
                                &mut |summary| confirm(summary, auto_yes),
                                &mut printed,
                                wait,
                            ),
                        )?
                    };
                    report(value, args.json)?
                }
                Command::Rescale {
                    run_pos,
                    run,
                    project,
                    gpus,
                    min_gpus,
                    queue_timeout,
                    cpus,
                    memory,
                    time,
                    allocation,
                    retry_on_preempt,
                    checkpoint,
                    new_run,
                    timeout,
                    wait,
                    confirm: ask_confirm,
                    yes: _,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to rescale: `ml-exp rescale <RUN> --gpus N`")?;
                    let overrides = ml_exp_client::submit::RetryOverrides {
                        new_run_id: new_run,
                        gpus,
                        cpus,
                        memory_gb: memory,
                        walltime_seconds: time,
                        allocation,
                        retry_on_preempt,
                        min_gpus,
                        fallback_timeout_seconds: queue_timeout,
                        checkpoint,
                    };
                    if !overrides.has_shape_changes() {
                        return Err(
                            "specify at least one new resource/time/allocation override (e.g. `--gpus 4`, `--time 6h`, `--allocation guaranteed`)"
                                .into(),
                        );
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let auto_yes = !ask_confirm;
                    let value = ml_exp_client::submit::rescale(
                        &client,
                        &state_dir,
                        &chosen_dir,
                        overrides,
                        std::time::Duration::from_secs(timeout),
                        hooks(
                            &mut |summary| confirm(summary, auto_yes),
                            &mut printed,
                            wait,
                        ),
                    )?;
                    report(value, args.json)?
                }
                Command::State { command } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;
                    let ensure_files = |submission: &str,
                                        force_collect: bool,
                                        wait_ready: bool,
                                        timeout_secs: u64|
                     -> Result<
                        Option<serde_json::Value>,
                        ml_exp_client::Error,
                    > {
                        if !force_collect {
                            if let Ok(listed) = artifacts::files(&client, submission, &health) {
                                return Ok(Some(listed));
                            }
                        }
                        let _ = artifacts::observe(&client, submission, true, &health)?;
                        if !wait_ready {
                            return Ok(None);
                        }
                        if !args.json {
                            eprintln!(
                                "waiting for 0-GPU state collector (up to {timeout_secs}s)..."
                            );
                        }
                        let deadline = std::time::Instant::now()
                            + std::time::Duration::from_secs(timeout_secs);
                        loop {
                            if let Ok(listed) = artifacts::files(&client, submission, &health) {
                                return Ok(Some(listed));
                            }
                            if std::time::Instant::now() >= deadline {
                                return Ok(None);
                            }
                            std::thread::sleep(std::time::Duration::from_secs(5));
                        }
                    };
                    match command {
                        StateCmd::Ls {
                            run,
                            project,
                            collect,
                            no_wait,
                            timeout,
                            all,
                        } => {
                            let chosen_dir = ml_exp_client::submit::sync_run_directory(
                                &client,
                                &state_dir,
                                project.as_deref(),
                                default_proj,
                                &run,
                            )?;
                            let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                            let submission =
                                latest
                                    .submission_id
                                    .ok_or(ml_exp_client::Error::Observation(
                                        "this Run has no submission yet",
                                    ))?;
                            match ensure_files(&submission, collect, !no_wait, timeout)? {
                                Some(listed) => {
                                    if args.json {
                                        Output::Json(listed)
                                    } else {
                                        Output::Text(presentation::archive_file_list(
                                            &latest.project,
                                            &latest.run_id,
                                            &listed,
                                            all,
                                        ))
                                    }
                                }
                                None => {
                                    let pending = serde_json::json!({
                                        "project": latest.project,
                                        "run_id": latest.run_id,
                                        "submission_id": submission,
                                        "status": "COLLECTING",
                                    });
                                    if args.json {
                                        Output::Json(pending)
                                    } else {
                                        Output::Text(format!(
                                            "{}/{}: zero-GPU collection in progress; re-run `ml-exp state ls {}` shortly.",
                                            latest.project, latest.run_id, latest.run_id
                                        ))
                                    }
                                }
                            }
                        }
                        StateCmd::Pull {
                            run,
                            path,
                            project,
                            output,
                            max_bytes,
                            collect,
                            timeout,
                        } => {
                            let chosen_dir = ml_exp_client::submit::sync_run_directory(
                                &client,
                                &state_dir,
                                project.as_deref(),
                                default_proj,
                                &run,
                            )?;
                            let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                            let submission =
                                latest
                                    .submission_id
                                    .ok_or(ml_exp_client::Error::Observation(
                                        "this Run has no submission yet",
                                    ))?;
                            if collect {
                                let _ = ensure_files(&submission, true, true, timeout)?;
                            }
                            if let Some(dest) = output {
                                let val = artifacts::download_file(
                                    &client,
                                    &submission,
                                    &path,
                                    &dest,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    Output::Text(format!(
                                        "Pulled {}/{} -> {}",
                                        latest.run_id,
                                        path,
                                        dest.display()
                                    ))
                                }
                            } else {
                                let val = artifacts::cat_file(
                                    &client,
                                    &submission,
                                    &path,
                                    max_bytes,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    if val["truncated"] == true {
                                        eprintln!(
                                            "warning: truncated {} to {} of {} bytes (pass -o FILE or --max-bytes 0 for the full file)",
                                            path, val["returned_bytes"], val["bytes"]
                                        );
                                    }
                                    Output::Text(
                                        val["content"].as_str().unwrap_or_default().to_owned(),
                                    )
                                }
                            }
                        }
                    }
                }
                Command::Ps {
                    project,
                    group,
                    executor,
                    state,
                    all,
                    limit,
                } => {
                    if !(1..=500).contains(&limit) {
                        return Err("ps --limit must be 1..500".into());
                    }
                    let health = client.health()?;
                    let value = fetch_active_runs(
                        &client,
                        &health,
                        limit,
                        state.as_deref(),
                        all,
                        project.as_deref(),
                        group.as_deref(),
                        executor.as_deref(),
                    )?;
                    if args.json {
                        Output::Json(value)
                    } else {
                        Output::Text(presentation::active_runs(&value))
                    }
                }
                Command::List {
                    project,
                    all_projects,
                    group,
                    all_groups,
                    executor,
                    limit,
                    state,
                    active,
                    metric,
                    all,
                } => {
                    let limit = if all && limit == 20 { 100 } else { limit };
                    if !(1..=500).contains(&limit) {
                        return Err("list --limit must be 1..500".into());
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let effective_group = if all_groups {
                        None
                    } else {
                        group.or_else(env_group).or(repo_cfg.group.clone())
                    };
                    if let Some(ref g) = effective_group {
                        ml_exp_core::identity::validate_id(g)?;
                    }
                    if let Some(ref ex) = executor {
                        ml_exp_core::identity::validate_id(ex)?;
                    }
                    if all_projects {
                        let health = client.health()?;
                        let value = fetch_active_runs(
                            &client,
                            &health,
                            limit,
                            state.as_deref(),
                            !active && state.is_none(),
                            project.as_deref(),
                            effective_group.as_deref(),
                            executor.as_deref(),
                        )?;
                        if args.json {
                            Output::Json(value)
                        } else {
                            Output::Text(presentation::active_runs(&value))
                        }
                    } else {
                        let project = project
                            .or(repo_cfg.project)
                            .or_else(|| settings.project.clone())
                            .or_else(|| {
                                ml_exp_client::submit::latest(&submissions_directory(&config))
                                    .ok()
                                    .map(|l| l.project)
                            })
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?;
                        ml_exp_core::identity::validate_id(&project)?;
                        client.health()?;
                        let mut path = format!(
                            "/api/runs/{}?limit={limit}",
                            observation::segment(&project)?
                        );
                        let effective_state = if active {
                            Some("running,starting,queued,building,preparing_image")
                        } else {
                            state.as_deref()
                        };
                        if let Some(st) = effective_state {
                            let cleaned: Vec<&str> = st
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .collect();
                            if cleaned.is_empty()
                                || cleaned.iter().any(|s| {
                                    !s.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
                                })
                            {
                                return Err("invalid --state filter".into());
                            }
                            path.push_str(&format!("&state={}", cleaned.join(",")));
                        }
                        if let Some(ref g) = effective_group {
                            path.push_str(&format!("&group={}", observation::segment(g)?));
                        }
                        if let Some(ref ex) = executor {
                            path.push_str(&format!("&executor={}", observation::segment(ex)?));
                        }
                        let explicit_cols = !metric.is_empty();
                        let wanted_metrics = if metric.is_empty() {
                            repo_cfg.metrics
                        } else {
                            metric
                        };
                        let mut requested_cols: Vec<String> = Vec::new();
                        for m in &wanted_metrics {
                            let trimmed = m.trim();
                            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("step") {
                                let mapped = match trimmed.to_ascii_lowercase().as_str() {
                                    "tok/s" | "tps" | "tok_s" => "perf/tokens_per_sec",
                                    _ => trimmed,
                                };
                                requested_cols.push(mapped.to_owned());
                                let enc: String =
                                    url::form_urlencoded::byte_serialize(mapped.as_bytes())
                                        .collect();
                                path.push_str(&format!("&metric={enc}"));
                            }
                        }
                        let value = client.get(&path)?;
                        if args.json {
                            Output::Json(value)
                        } else {
                            let hide_unsubmitted = state.is_none() && !active && !all;
                            if explicit_cols && !requested_cols.is_empty() {
                                if let Some(runs) = value["runs"].as_array() {
                                    let empty_cols: Vec<&str> = requested_cols
                                        .iter()
                                        .map(String::as_str)
                                        .filter(|col| {
                                            !runs.iter().any(|r| {
                                                r.get("metrics")
                                                    .and_then(|m| m.get(col))
                                                    .is_some_and(|v| !v.is_null())
                                            })
                                        })
                                        .collect();
                                    if !empty_cols.is_empty() && !runs.is_empty() {
                                        eprintln!(
                                            "note: no values found for column(s) {} (common keys: val/loss, val/bpb, train/loss, perf/tokens_per_sec)",
                                            empty_cols.join(", ")
                                        );
                                    }
                                }
                            }
                            Output::Text(presentation::run_list_filtered(&value, hide_unsubmitted))
                        }
                    }
                }
                Command::Backend { executor, refresh } => {
                    client.health()?;
                    let resolved_executor = executor.or_else(|| {
                        if refresh {
                            ambient_repo_cfg
                                .executor
                                .clone()
                                .or_else(|| settings.executor.clone())
                        } else {
                            None
                        }
                    });
                    if refresh && resolved_executor.is_none() {
                        return Err(
                            "specify `<EXECUTOR>` to refresh, or set `executor` in ml-exp.toml"
                                .into(),
                        );
                    }
                    if let Some(ref ex) = resolved_executor {
                        ml_exp_core::identity::validate_id(ex)?;
                    }
                    let value = if let Some(executor) = resolved_executor {
                        let path = format!("/api/backends/{executor}/capacity");
                        if refresh {
                            client.post(&format!("{path}/refresh"), &serde_json::json!({}))?
                        } else {
                            client.get(&path)?
                        }
                    } else {
                        client.get("/api/executors")?
                    };
                    if args.json {
                        Output::Json(value)
                    } else {
                        Output::Text(presentation::backend_summary(&value))
                    }
                }
                Command::Admin { .. } => {
                    let health = client.health()?;
                    Output::Json(ml_exp_client::administration::execute(
                        &client,
                        admin_plan.ok_or("admin plan unavailable")?,
                        &health,
                    )?)
                }
                Command::Debug { .. } => {
                    let health = client.health()?;
                    Output::Json(ml_exp_client::debug::execute(
                        &client,
                        debug_plan.ok_or("debug plan unavailable")?,
                        &health,
                    )?)
                }
                Command::Environment { .. } => {
                    let health = client.health()?;
                    let value = ml_exp_client::runtime::execute(
                        &client,
                        runtime_plan.ok_or("runtime plan unavailable")?,
                        &health,
                    )?;
                    if args.json {
                        Output::Json(value)
                    } else {
                        Output::Text(presentation::runtime_view(&value))
                    }
                }
                Command::Data { command } => {
                    let health = client.health()?;
                    let default_p = || {
                        ambient_repo_cfg
                            .project
                            .clone()
                            .or_else(|| settings.project.clone())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`",
                            )
                    };
                    let default_e = || {
                        ambient_repo_cfg
                            .executor
                            .clone()
                            .or_else(|| settings.executor.clone())
                            .ok_or(
                                "pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`",
                            )
                    };
                    match command {
                        Data::Diagnose { project,executor,asset,request_id,provider:true,lines,.. } => {
                            if !(1..=2000).contains(&lines) {
                                return Err(ml_exp_client::Error::Observation("diagnose requires 1..2000 lines").into());
                            }
                            Output::Json(client.post(&format!("/api/projects/{project}/datasets/{executor}/{asset}/publications/{request_id}/provider-diagnostics/refresh?lines={lines}"),&serde_json::json!({}))?)
                        },
                        Data::Diagnose { project,executor,asset,request_id,status,.. } => {
                            let path=format!("/api/projects/{project}/datasets/{executor}/{asset}/publications/{request_id}/diagnostic");
                            let value=if status { client.get(&path)? } else { client.post(&path,&serde_json::json!({}))? };
                            Output::Json(ml_exp_client::submissions::diagnostic_response(value,&serde_json::json!({"project":project,"executor":executor,"asset_id":asset,"request_id":request_id}))?)
                        },
                        Data::ImportOss { project, executor, object_key, sha256, archive_bytes, alias } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let mut value = datasets::import_oss(
                                &client,
                                &project,
                                &executor,
                                ml_exp_core::datasets::oss::Import { object_key, sha256, archive_bytes },
                                &health,
                            )?;
                            if let Some(alias_name) = alias.as_deref() {
                                if let Some(asset_id) = value["asset_id"].as_str().map(str::to_owned) {
                                    datasets::set_alias(&client, &project, alias_name, Some(&asset_id))?;
                                    if let Some(obj) = value.as_object_mut() {
                                        obj.insert("alias".into(), serde_json::json!(alias_name));
                                    }
                                }
                            }
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_upload(&value))
                            }
                        }
                        Data::List { project, executor } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            datasets::validate(&project, &executor, None)?;
                            let mut list_val = datasets::list(&client, &project, &executor, &health)?;
                            if let Ok(aliases_doc) = datasets::aliases(&client, &project) {
                                if let Some(obj) = list_val.as_object_mut() {
                                    obj.insert("aliases".into(), aliases_doc["aliases"].clone());
                                }
                            }
                            if args.json {
                                Output::Json(list_val)
                            } else {
                                Output::Text(presentation::dataset_list(&list_val))
                            }
                        }
                        Data::Alias {
                            alias,
                            asset,
                            delete,
                            project,
                        } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let target = if delete { None } else { asset.as_deref() };
                            let value = datasets::set_alias(&client, &project, &alias, target)?;
                            if args.json {
                                Output::Json(value)
                            } else if delete {
                                Output::Text(format!("Deleted alias @{alias} in project {project}."))
                            } else {
                                Output::Text(format!(
                                    "Bound @{alias} -> {} in project {project}.",
                                    asset.as_deref().unwrap_or("-")
                                ))
                            }
                        }
                        Data::Aliases { project } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let value = datasets::aliases(&client, &project)?;
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_aliases(&value))
                            }
                        }
                        Data::Download { asset_pos, asset, output, project, executor } => {
                            let asset = asset_pos.or(asset).ok_or("specify `<ASSET>`")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let value = datasets::download(&client, &project, &executor, &asset, &output, &health)?;
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(format!("Downloaded {asset} to {}.", output.display()))
                            }
                        }
                        Data::Publish{project,executor,asset,request_id,confirmation,runtime}=>Output::Json(client.post(&format!("/api/projects/{project}/datasets/{executor}/{asset}/publish"),&serde_json::json!({"request_id":request_id,"confirmation":confirmation,"runtime_id":runtime}))?),
                        Data::Upload {
                            dir_pos,
                            directory,
                            project,
                            executor,
                            via_server,
                            alias,
                        } => {
                            let directory = dir_pos.or(directory).ok_or("specify directory to upload")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let mut value = datasets::upload(
                                &client,
                                &project,
                                &executor,
                                &directory,
                                &health,
                                via_server,
                            )?;
                            if let Some(alias_name) = alias.as_deref() {
                                if let Some(asset_id) = value["asset_id"].as_str().map(str::to_owned) {
                                    datasets::set_alias(&client, &project, alias_name, Some(&asset_id))?;
                                    if let Some(obj) = value.as_object_mut() {
                                        obj.insert("alias".into(), serde_json::json!(alias_name));
                                    }
                                }
                            }
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_upload(&value))
                            }
                        }
                        Data::Show {
                            asset_pos,
                            asset,
                            project,
                            executor,
                        } => {
                            let asset = asset_pos.or(asset).ok_or("specify `<ASSET>`")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            Output::Json(datasets::show(&client, &project, &executor, &asset, &health)?)
                        }
                    }
                }
                Command::Check => Output::Json(client.health()?),
                Command::Get { path } => Output::Json(client.get(&path)?),
                Command::Project { .. } => {
                    let health = client.health()?;
                    Output::Json(projects::execute(
                        &client,
                        project_plan.as_ref().expect("validated project plan"),
                        &health,
                    )?)
                }
                Command::Source { command } => {
                    let health = client.health()?;
                    Output::Json(match command {
                        Source::Import { project, directory } => {
                            sources::import_directory(&client, &project, &directory, &health)?
                        }
                        Source::Show { project, source } => {
                            sources::read(&client, &project, &source, &health)?
                        }
                        Source::Lookup { project, sha256 } => {
                            sources::lookup_archive(&client, &project, &sha256, &health)?
                        }
                    })
                }
                Command::Run {
                    command:
                        Run::Attach {
                            project,
                            file,
                            metrics,
                            state,
                            watch,
                            finish,
                        },
                } => {
                    let finish = finish
                        .map(|f| serde_json::from_value(serde_json::json!(f.to_uppercase())))
                        .transpose()?;
                    let mode = if watch {
                        ml_exp_client::local::Mode::Watch
                    } else {
                        finish
                            .map(ml_exp_client::local::Mode::Finish)
                            .unwrap_or(ml_exp_client::local::Mode::Once)
                    };
                    Output::Json(ml_exp_client::local::attach(
                        &client,
                        &project,
                        &file,
                        &metrics,
                        &state,
                        mode,
                        |value| {
                            if watch {
                                let _ = write_stdout_line(&value.to_string());
                            }
                        },
                    )?)
                }
                Command::Run {
                    command: Run::LocalStatus { project, run },
                } => {
                    client.health()?;
                    Output::Json(ml_exp_client::local::status(&client, &project, &run)?)
                }
                Command::Run { command } => {
                    let health = client.health()?;
                    match command {
                        Run::Batch {
                            project, state_dir, ..
                        } => Output::Json(ml_exp_client::batch::prepare(
                            &client,
                            &project,
                            batch.as_ref().ok_or("batch unavailable")?,
                            &state_dir,
                            &health,
                        )?),
                        Run::BatchStatus { state_dir } => {
                            Output::Json(ml_exp_client::batch::status(&client, &state_dir)?)
                        }
                        Run::BatchContinue {
                            state_dir,
                            confirmation,
                        } => Output::Json(ml_exp_client::batch::advance(
                            &client,
                            &state_dir,
                            &confirmation,
                        )?),
                        Run::BatchSubmit {
                            state_dir,
                            max_active,
                            confirmation,
                        } => Output::Json(ml_exp_client::batch::dispatch(
                            &client,
                            &state_dir,
                            max_active,
                            &confirmation,
                            &health,
                        )?),
                        Run::Start { project, state, .. } => {
                            Output::Json(ml_exp_client::preparations::prepare(
                                &client,
                                &project,
                                experiment.as_ref().ok_or("experiment unavailable")?,
                                &state,
                                &health,
                            )?)
                        }
                        Run::Continue {
                            project,
                            preparation,
                            confirmation,
                        } => Output::Json(ml_exp_client::preparations::advance(
                            &client,
                            &project,
                            &preparation,
                            &confirmation,
                        )?),
                        Run::Collect { submission } => {
                            results(artifacts::observe(&client, &submission, true, &health)?)
                        }
                        Run::PurgeState {
                            project,
                            run,
                            attempt,
                            confirmation,
                        } => Output::Json(ml_exp_client::purge_state::purge(
                            &client,
                            &project,
                            &run,
                            attempt.as_deref(),
                            &confirmation,
                        )?),
                        Run::Artifacts { submission } => {
                            Output::Json(artifacts::observe(&client, &submission, false, &health)?)
                        }
                        Run::Files { submission } => {
                            Output::Json(artifacts::files(&client, &submission, &health)?)
                        }
                        Run::File {
                            submission,
                            path,
                            output,
                        } => Output::Json(artifacts::download_file(
                            &client,
                            &submission,
                            &path,
                            &output,
                            &health,
                        )?),
                        Run::Download {
                            submission,
                            output,
                            keep,
                            keep_state,
                        } => {
                            if keep_state {
                                ml_exp_client::purge_state::set_keep_state_for_submission(
                                    &client,
                                    &submission,
                                    true,
                                )?;
                            }
                            let mut val =
                                artifacts::download(&client, &submission, &output, !keep, &health)?;
                            if keep_state {
                                if let Some(obj) = val.as_object_mut() {
                                    obj.insert("keep_state".into(), serde_json::json!(true));
                                }
                            }
                            results(val)
                        }
                        Run::Attach { .. } | Run::LocalStatus { .. } => {
                            unreachable!("local commands handled above")
                        }
                        Run::Checkpoints { attempt, .. } if !args.json => {
                            Output::Text(presentation::checkpoints(
                                &submissions::execute(
                                    &client,
                                    submission_plan.as_ref().expect("validated native plan"),
                                    &health,
                                )?,
                                attempt.is_some(),
                            ))
                        }
                        Run::Tracking { .. } if !args.json => {
                            Output::Text(presentation::tracking(&submissions::execute(
                                &client,
                                submission_plan.as_ref().expect("validated native plan"),
                                &health,
                            )?))
                        }
                        Run::Tracking { .. }
                        | Run::Sync { .. }
                        | Run::History { .. }
                        | Run::Retry { .. }
                        | Run::Create { .. }
                        | Run::Prepare { .. }
                        | Run::Preparation { .. }
                        | Run::Submission { .. }
                        | Run::Renew { .. }
                        | Run::Execute { .. }
                        | Run::Cancel { .. }
                        | Run::Reconcile { .. }
                        | Run::Refresh { .. }
                        | Run::Checkpoint { .. }
                        | Run::Checkpoints { .. } => Output::Json(submissions::execute(
                            &client,
                            submission_plan.as_ref().expect("validated native plan"),
                            &health,
                        )?),
                        Run::Status {
                            target,
                            details,
                            concise,
                            verbose_json,
                            ..
                        } => {
                            let named = target.attempt.is_some();
                            let render = |val: &serde_json::Value| {
                                if concise && !details {
                                    presentation::concise_status_for(val, named)
                                } else {
                                    presentation::status_summary_for(val, named)
                                }
                            };
                            let json_view = |val: &serde_json::Value| {
                                if !concise || verbose_json || details {
                                    val.clone()
                                } else {
                                    presentation::compact_status_json(val)
                                }
                            };
                            let value = if let Some(duration) = watch_duration {
                                watch::observe(
                                    &client,
                                    &health,
                                    saved.as_ref(),
                                    target.selection(),
                                    details,
                                    duration,
                                    |value| {
                                        let update = if args.json {
                                            serde_json::to_string(&json_view(value))
                                                .map_err(|_| ml_exp_client::Error::Response)?
                                        } else {
                                            render(value).map_err(|_| {
                                                ml_exp_client::Error::Observation(
                                                    "cannot render malformed experiment evidence",
                                                )
                                            })?
                                        };
                                        eprintln!("{update}");
                                        Ok(())
                                    },
                                )?
                            } else {
                                status::observe(
                                    &client,
                                    &health,
                                    saved.as_ref(),
                                    target.selection(),
                                    details,
                                )?
                            };
                            if args.json {
                                Output::Json(json_view(&value))
                            } else {
                                Output::Text(render(&value)?)
                            }
                        }
                        Run::Logs {
                            target,
                            stream,
                            lines,
                            head,
                            summary,
                            raw,
                            grep,
                        } => {
                            if summary {
                                let head_logs_val = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Logs {
                                        stream: "stdout".into(),
                                        lines: 25,
                                        head: true,
                                    },
                                )
                                .ok();
                                let logs_val = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Logs {
                                        stream: "both".into(),
                                        lines: 200,
                                        head: false,
                                    },
                                )?;
                                let metrics_val = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Metrics {
                                        max_points: 5000,
                                        names: None,
                                    },
                                )
                                .or_else(|_| {
                                    read::observe(
                                        &client,
                                        saved.as_ref(),
                                        target.selection(),
                                        read::View::Metrics {
                                            max_points: 1000,
                                            names: None,
                                        },
                                    )
                                })
                                .ok();
                                let run_label = target
                                    .run
                                    .as_deref()
                                    .or_else(|| logs_val["run_id"].as_str())
                                    .unwrap_or("run");
                                let structured = presentation::logs_summary_structured(
                                    run_label,
                                    head_logs_val.as_ref(),
                                    &logs_val,
                                    metrics_val.as_ref(),
                                    &ambient_repo_cfg.metrics,
                                );
                                if args.json {
                                    Output::Json(structured)
                                } else {
                                    Output::Text(
                                        structured["summary"]
                                            .as_str()
                                            .unwrap_or_default()
                                            .to_owned(),
                                    )
                                }
                            } else {
                                if !(1..=10000).contains(&lines) {
                                    return Err(ml_exp_client::Error::Observation(
                                        "logs require stdout/stderr/both and 1..10000 lines",
                                    )
                                    .into());
                                }
                                let fetch_lines = if grep.is_some() {
                                    lines.clamp(2000, 10000)
                                } else {
                                    lines
                                };
                                let mut value = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Logs {
                                        stream: stream.clone(),
                                        lines: fetch_lines,
                                        head,
                                    },
                                )?;
                                if let Some(pat) = grep.as_deref() {
                                    presentation::filter_logs(&mut value, pat, lines as usize);
                                }
                                if args.json {
                                    Output::Json(value)
                                } else {
                                    let rendered =
                                        presentation::logs_with_options(&value, &stream, !raw);
                                    if rendered.is_empty() {
                                        let hint = presentation::empty_logs_hint(
                                            &value,
                                            &stream,
                                            grep.as_deref(),
                                        );
                                        Output::Text(hint)
                                    } else {
                                        Output::Text(rendered)
                                    }
                                }
                            }
                        }
                        Run::AppendDerived {
                            target,
                            metrics,
                            confirmation,
                        } => Output::Json(ml_exp_client::derived::append(
                            &client,
                            saved.as_ref(),
                            target.selection(),
                            &metrics,
                            &confirmation,
                        )?),
                        Run::RebuildWandb {
                            target,
                            exclude_names,
                            confirmation,
                        } => Output::Json(ml_exp_client::wandb_rebuild::rebuild(
                            &client,
                            saved.as_ref(),
                            target.selection(),
                            &exclude_names,
                            &confirmation,
                        )?),
                        Run::Diagnose { target, lines } => {
                            let value = read::provider_diagnostics(
                                &client,
                                saved.as_ref(),
                                target.selection(),
                                lines,
                            )?;
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::provider_diagnostics(&value))
                            }
                        }
                        Run::Metrics {
                            target,
                            max_points,
                            names,
                        } => Output::Json(read::observe(
                            &client,
                            saved.as_ref(),
                            target.selection(),
                            read::View::Metrics {
                                max_points,
                                names: (!names.is_empty()).then_some(names),
                            },
                        )?),
                    }
                }
                _ => unreachable!(),
            }
        }
    };
    match result {
        Output::Json(value) => write_stdout_line(&serde_json::to_string_pretty(&value)?)?,
        Output::Text(text) => write_stdout_line(&text)?,
    }
    Ok(())
}
/// Read optional default experiment group from `ML_EXP_GROUP` environment variable.
fn env_group() -> Option<String> {
    std::env::var("ML_EXP_GROUP")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Query cross-project active (or filtered) Runs via `/api/active-runs`, falling back
/// to `/api/projects` + per-project `/api/runs/{project}` against older servers.
#[allow(clippy::too_many_arguments)]
fn fetch_active_runs(
    client: &Client,
    health: &serde_json::Value,
    limit: usize,
    state: Option<&str>,
    all_states: bool,
    project: Option<&str>,
    group: Option<&str>,
    executor: Option<&str>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    if let Some(p) = project {
        ml_exp_core::identity::validate_id(p)?;
    }
    if let Some(g) = group {
        ml_exp_core::identity::validate_id(g)?;
    }
    if let Some(e) = executor {
        ml_exp_core::identity::validate_id(e)?;
    }
    let cleaned_state = if let Some(st) = state {
        let parts: Vec<&str> = st
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty()
            || parts
                .iter()
                .any(|s| !s.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_'))
        {
            return Err("invalid --state filter".into());
        }
        Some(parts.join(","))
    } else {
        None
    };

    let has_native_active = health["capabilities"].as_array().is_some_and(|caps| {
        caps.iter()
            .any(|c| c.as_str() == Some("native-active-runs.v1"))
    });
    if has_native_active {
        let mut path = format!("/api/active-runs?limit={limit}");
        if all_states && cleaned_state.is_none() {
            path.push_str("&state=all");
        } else if let Some(ref st) = cleaned_state {
            path.push_str(&format!("&state={st}"));
        }
        if let Some(p) = project {
            path.push_str(&format!("&project={}", observation::segment(p)?));
        }
        if let Some(g) = group {
            path.push_str(&format!("&group={}", observation::segment(g)?));
        }
        if let Some(e) = executor {
            path.push_str(&format!("&executor={}", observation::segment(e)?));
        }
        return Ok(client.get(&path)?);
    }

    // Fallback for servers before v0.21.0: enumerate projects and query each one.
    let project_list: Vec<String> = if let Some(p) = project {
        vec![p.to_owned()]
    } else {
        client
            .get("/api/projects")?
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| {
                        v.get("project")
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| v.as_str())
                            .map(str::to_owned)
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let effective_state = if all_states && cleaned_state.is_none() {
        None
    } else {
        Some(
            cleaned_state
                .as_deref()
                .unwrap_or("running,starting,queued,building,preparing_image"),
        )
    };
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let projects_scanned = project_list.len();
    for proj in &project_list {
        let mut path = format!("/api/runs/{}?limit={limit}", observation::segment(proj)?);
        if let Some(st) = effective_state {
            path.push_str(&format!("&state={st}"));
        }
        if let Ok(doc) = client.get(&path) {
            if let Some(arr) = doc["runs"].as_array() {
                for r in arr {
                    if let Some(g) = group {
                        if r["group"].as_str() != Some(g) {
                            continue;
                        }
                    }
                    if let Some(e) = executor {
                        if r["executor"].as_str() != Some(e) {
                            continue;
                        }
                    }
                    rows.push(r.clone());
                }
            }
        }
    }
    let total_matched = rows.len();
    let mut by_executor: std::collections::BTreeMap<
        String,
        (u64, u64, std::collections::BTreeMap<String, u64>),
    > = std::collections::BTreeMap::new();
    let mut total_gpus: u64 = 0;
    for r in &rows {
        let exec = r["executor"].as_str().unwrap_or("unknown").to_owned();
        let gpus = r["gpus"].as_u64().unwrap_or(0);
        let alloc = r["allocation"].as_str().unwrap_or("default").to_owned();
        total_gpus = total_gpus.saturating_add(gpus);
        let e = by_executor
            .entry(exec)
            .or_insert_with(|| (0, 0, std::collections::BTreeMap::new()));
        e.0 += 1;
        e.1 = e.1.saturating_add(gpus);
        if gpus > 0 {
            *e.2.entry(alloc).or_insert(0) += gpus;
        }
    }
    let by_executor_json: serde_json::Map<String, serde_json::Value> = by_executor
        .into_iter()
        .map(|(k, (runs_n, gpus_n, allocs))| {
            (
                k,
                serde_json::json!({"runs": runs_n, "gpus": gpus_n, "by_allocation": allocs}),
            )
        })
        .collect();
    rows.truncate(limit);
    Ok(serde_json::json!({
        "runs": rows,
        "total_matched": total_matched,
        "projects_scanned": projects_scanned,
        "group": group,
        "executor": executor,
        "project": project,
        "summary": {
            "total_runs": total_matched,
            "total_gpus": total_gpus,
            "by_executor": by_executor_json,
        },
    }))
}

/// Write one line to stdout without panicking when downstream pipes close early (`| head`, `| grep`).
fn write_stdout_line(text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    match out
        .write_all(text.as_bytes())
        .and_then(|_| out.write_all(b"\n"))
    {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err),
    }
}
type Confirm<'a> = &'a mut dyn FnMut(&str) -> Result<bool, ml_exp_client::Error>;
fn hooks<'a>(
    confirm: Confirm<'a>,
    progress: &'a mut dyn FnMut(&str),
    follow: bool,
) -> ml_exp_client::submit::Hooks<'a> {
    ml_exp_client::submit::Hooks {
        confirm,
        progress,
        poll: std::time::Duration::from_secs(5),
        deadline: std::time::Duration::from_secs(6 * 3600),
        silence: std::time::Duration::from_secs(600),
        follow,
        follow_poll: std::time::Duration::from_secs(30),
    }
}
fn printed(line: &str) {
    eprintln!("{line}");
}
/// The output is complete, and the command still fails if the job did not succeed.
fn report(value: serde_json::Value, json: bool) -> Result<Output, Box<dyn std::error::Error>> {
    let failed = ml_exp_client::submit::failure(&value);
    let output = if json {
        Output::Json(value)
    } else {
        Output::Text(ml_exp_client::submit::report_any(&value))
    };
    let Some(reason) = failed else {
        return Ok(output);
    };
    match output {
        Output::Json(value) => write_stdout_line(&serde_json::to_string_pretty(&value)?)?,
        Output::Text(text) => write_stdout_line(&text)?,
    }
    Err(Box::new(Reported(reason)))
}
/// A failure whose complete output is already on stdout, so `--json` adds no second
/// document for it.
#[derive(Debug)]
struct Reported(String);
impl std::fmt::Display for Reported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Reported {}
/// Show what will be spent and ask only when `--confirm` was requested (`!yes`).
fn confirm(summary: &str, yes: bool) -> Result<bool, ml_exp_client::Error> {
    use std::io::{IsTerminal, Write};
    if yes {
        return Ok(true);
    }
    eprintln!("{summary}");
    if !std::io::stdin().is_terminal() {
        return Err(ml_exp_client::Error::Observation(
            "nothing was done: pass --yes to go ahead without a terminal",
        ));
    }
    eprint!("Proceed? [y/N] ");
    std::io::stderr().flush().ok();
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|_| ml_exp_client::Error::Observation("nothing was done: no answer"))?;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes"))
}
/// The default help lists what most people need. This one hides nothing.
fn help_all() -> std::process::ExitCode {
    let mut command = Args::command();
    let names: Vec<String> = command
        .get_subcommands()
        .map(|sub| sub.get_name().to_owned())
        .collect();
    for name in names {
        command = command.mut_subcommand(name, |sub| sub.hide(false));
    }
    if command.print_help().is_err() {
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
fn client() -> std::process::ExitCode {
    if std::env::args().nth(1).as_deref() == Some("--help-all") {
        return help_all();
    }
    let args = Args::parse();
    let json = args.json;
    match run(args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            // A caller parsing stdout still reads one document; the exit stays non-zero.
            if json && !error.is::<Reported>() {
                let _ = write_stdout_line(&ml_exp_client::error_document(&*error).to_string());
            }
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
/// The command tree is large, and it outgrew the 1 MB main thread of a Windows debug build.
const STACK_BYTES: usize = 8 * 1024 * 1024;
fn main() -> std::process::ExitCode {
    let thread = std::thread::Builder::new()
        .stack_size(STACK_BYTES)
        .spawn(client);
    match thread.map(std::thread::JoinHandle::join) {
        Ok(Ok(code)) => code,
        Ok(Err(_)) => std::process::ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}

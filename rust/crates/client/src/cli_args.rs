//! CLI argument and subcommand definitions for the `ml-exp` binary.
use clap::{CommandFactory, Parser, Subcommand};
use ml_exp_client::{observation, projects, submissions};
use std::path::PathBuf;

pub(crate) fn parse_allocation_tier(raw: &str) -> Result<String, String> {
    ml_exp_core::cloud::pai::Allocation::parse_flexible(raw)
        .map(|a| a.name().to_owned())
        .ok_or_else(|| {
            format!(
                "invalid allocation tier '{raw}' (expected `auto`, `dedicated`/`guaranteed`, `spot`/`preemptible`/`allow_idle`, or `spot-only`/`idle_only`)"
            )
        })
}

pub(crate) fn unknown_submit_arguments(raw: &[String]) -> Option<String> {
    let submit_index = raw.iter().position(|arg| arg == "submit")?;
    let mut known = std::collections::HashSet::new();
    let mut add_arguments = |command: &clap::Command| {
        for arg in command.get_arguments() {
            if let Some(long) = arg.get_long() {
                known.insert(format!("--{long}"));
            }
            known.extend(
                arg.get_visible_aliases()
                    .iter()
                    .map(|alias| format!("--{alias}")),
            );
        }
    };
    let command = Args::command();
    add_arguments(&command);
    if let Some(submit) = command.find_subcommand("submit") {
        add_arguments(submit);
    }
    let unknown = raw
        .iter()
        .skip(submit_index + 1)
        .take_while(|arg| arg.as_str() != "--")
        .filter(|arg| arg.starts_with("--"))
        .map(|arg| arg.split('=').next().unwrap_or(arg).to_owned())
        .filter(|arg| !known.contains(arg))
        .collect::<Vec<_>>();
    (!unknown.is_empty()).then(|| {
        format!(
            "error: unexpected arguments {} found",
            unknown
                .iter()
                .map(|arg| format!("'{arg}'"))
                .collect::<Vec<_>>()
                .join(", ")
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
    Init {
        #[arg(long,value_parser=["llm-training"])]
        template: String,
        #[arg(long, default_value = ".")]
        dir: PathBuf,
    },
    /// Inspect existing metrics and propose a project configuration.
    Tracking {
        #[arg(value_parser=["suggest"])]
        action: String,
        #[arg(value_name = "PROJECT/RUN")]
        run: String,
    },
    /// Queue W&B workspace creation or refresh from a Run group.
    Workspace {
        #[arg(value_parser=["sync"])]
        action: String,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        group: String,
    },
    /// Send sanitized feedback to the configured server or list grouped reports.
    Feedback {
        #[arg(required_unless_present = "list", conflicts_with = "list")]
        message: Option<String>,
        #[arg(long,value_parser=["bug","friction","suggestion"],requires="message")]
        kind: Option<String>,
        #[arg(long, requires = "message")]
        run: Option<String>,
        #[arg(long, requires = "message")]
        executor: Option<String>,
        #[arg(long)]
        list: bool,
    },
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
        /// Comma-separated state filter (default: active states `running,starting,queued,building,preparing_image,finalizing,unconfirmed`).
        /// Unconfirmed submissions are hidden after 24 hours. Use --state unconfirmed or --all to include them.
        #[arg(long)]
        state: Option<String>,
        /// Include terminal Runs across all Projects as well (up to `--limit`).
        #[arg(long)]
        all: bool,
        /// Maximum Runs to show (1..500).
        #[arg(long, short = 'n', default_value_t = 50)]
        limit: usize,
        /// Do not truncate long Run names, groups, or queue notes.
        #[arg(long, visible_alias = "no-truncate")]
        wide: bool,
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
        /// Unconfirmed submissions are hidden after 24 hours. Use --state unconfirmed or --all to include them.
        #[arg(long)]
        state: Option<String>,
        /// Show only active Runs (`running,starting,queued,building,preparing_image,finalizing,unconfirmed`).
        #[arg(long, conflicts_with = "state")]
        active: bool,
        /// Put all active Runs first (`RUNNING > STARTING > PREPARING_IMAGE / AWAITING_SUBMISSION > QUEUED`), followed by 5 most recent terminal Runs.
        #[arg(long, conflicts_with = "active")]
        active_first: bool,
        /// Pin specific metric column(s), e.g. `--cols val/loss,eval/recall6_f1_mean`.
        #[arg(long, visible_alias = "cols", value_delimiter = ',')]
        metric: Vec<String>,
        /// Show up to 100 Runs (including unsubmitted `NOT_SUBMITTED` rows) unless `--limit` was given.
        #[arg(long)]
        all: bool,
        /// Do not truncate long Run names, groups, or queue notes.
        #[arg(long, visible_alias = "no-truncate")]
        wide: bool,
    },
    /// Show recent Project Runs (when bare), concise status of `<RUN>`, or a compact table for multiple Runs / globs.
    Status {
        /// Run name(s) or glob pattern(s) (`RUN`, `A B`, `A,B`, `pc-rgdn-*`). Omit to list recent Runs.
        #[arg(value_delimiter = ',')]
        runs_pos: Vec<String>,
        #[command(flatten)]
        target: Target,
        /// Show active Runs across ALL Projects (shorthand for `ml-exp list -A`).
        #[arg(long, short = 'A', conflicts_with_all = ["details", "watch", "spec", "checkpoints"])]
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
        #[arg(long, conflicts_with_all = ["details", "watch", "spec", "checkpoints"])]
        all: bool,
        /// Observe the same Attempt until terminal.
        #[arg(long, short = 'w')]
        watch: bool,
        /// Observation budget; an in-flight HTTP read keeps its own timeout.
        #[arg(long, default_value_t = 1800.0)]
        seconds: f64,
        /// Show the frozen submission specification, source/git hash, datasets, overrides, and copy-pasteable `ml-exp submit` command.
        #[arg(long)]
        spec: bool,
        /// List registered checkpoints of `<RUN>` (or inspect one `--checkpoint` identity).
        #[arg(
            long,
            conflicts_with_all = ["details", "watch", "spec", "all", "all_projects"]
        )]
        checkpoints: bool,
        /// Inspect one exact checkpoint ID (`checkpoint.<sha256>`) with `--checkpoints`.
        #[arg(long, requires = "checkpoints")]
        checkpoint: Option<String>,
        /// Do not truncate long Run names in multi-run / overview tables.
        #[arg(long, visible_alias = "no-truncate")]
        wide: bool,
    },
    /// Show the frozen submission specification, command, overrides, datasets, source hash, and copy-pasteable `ml-exp submit` command for `<RUN>`.
    #[command(hide = true, visible_alias = "describe")]
    Show {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[command(flatten)]
        target: Target,
    },
    /// Stream plain-text logs of `<RUN>` (`-n` tail, `--head`, `--summary`, `--no-stderr`, `--grep`).
    Logs {
        /// Read the exact Attempt bound to a verified Submission from run execute.
        #[arg(long, conflicts_with_all = ["state", "run", "run_pos"])]
        submission: Option<String>,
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
        /// Return the first N lines of the log buffer instead of tailing (`--head 15`, `--head -n 15`, or `--head`).
        #[arg(long, num_args = 0..=1, default_missing_value = "0")]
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
        /// Scan the complete log across startup head, provider/archive logs, and live tail (returns all matches with `--grep`).
        #[arg(long, short = 'a', conflicts_with = "summary")]
        all: bool,
    },
    /// Compare and align structured metric curves across one or more Runs by step.
    #[command(name = "compare", visible_alias = "metrics")]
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
        /// Milestone step(s) to align as a compact step-aligned comparison table, e.g. `--at-steps 500,1000,2000`.
        #[arg(
            long = "at-steps",
            visible_aliases = ["steps", "at-step"],
            value_delimiter = ','
        )]
        steps: Vec<i64>,
        /// Maximum step rows to print.
        #[arg(long, short = 'n', default_value_t = 40)]
        rows: usize,
        /// Maximum raw points fetched per Run.
        #[arg(long, default_value_t = 10000)]
        max_points: i64,
    },
    /// Verify and unpack results of one or more Runs, `--list` (`-l`), `--glob`, or `--cat` a single file.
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
        /// Exact historical Attempt ID (e.g. attempt-001). Defaults to the current attempt.
        #[arg(long)]
        attempt: Option<String>,
        /// Destination directory (`./results/<run>` by default), `.tar` file if ending in `.tar`, or file path with `--cat`.
        #[arg(long, short = 'o', visible_aliases = ["out", "out-dir"])]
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
        /// Publish results/state an ended job could not upload, with a zero-GPU collector job.
        #[arg(long, conflicts_with = "purge_server")]
        collect: bool,
        /// Only download/extract result files matching glob pattern(s) (repeatable, e.g. `--glob '*eval_results.json'`).
        #[arg(long = "glob", visible_aliases = ["filter", "include"], conflicts_with = "purge_server")]
        globs: Vec<String>,
        /// List available files in `<RUN>`'s verified result archive without downloading or extracting.
        #[arg(long, short = 'l', visible_alias = "ls", conflicts_with_all = ["output", "purge_server"])]
        list: bool,
        /// Stream or save (`-o FILE`) a single file from `<RUN>`'s verified archive without unpacking.
        #[arg(
            long = "cat",
            visible_alias = "file",
            conflicts_with_all = ["purge_server", "globs", "list"]
        )]
        cat_file: Option<String>,
        /// Maximum bytes printed by `--cat` (`4194304` = 4 MiB by default; `0` = unlimited).
        #[arg(long, default_value_t = 4_194_304)]
        max_bytes: usize,
        /// Print complete `--cat` file with no byte limit (shorthand for `--max-bytes 0`).
        #[arg(long)]
        no_limit: bool,
        /// Maximum time to wait when `--collect` triggers zero-GPU collection before `--list`, `--cat`, or `--glob` (e.g. `3m`).
        #[arg(long, default_value = "3m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
    },
    /// List registered checkpoints of `<RUN>` (or inspect one `--checkpoint` identity).
    #[command(hide = true)]
    Checkpoints {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// Attempt identity (`attempt-001` or short numeric `1`; defaults to `<RUN>`'s current Attempt).
        #[arg(long, value_parser = parse_attempt_arg)]
        attempt: Option<String>,
        /// Inspect one exact checkpoint ID (`checkpoint.<sha256>`).
        #[arg(long)]
        checkpoint: Option<String>,
        /// Queue an OSS archive of the highest step on a terminal pre-scanner Slurm attempt.
        #[arg(long, requires = "attempt", conflicts_with = "checkpoint")]
        archive_final: bool,
    },
    /// Wait until one or more Runs reach a condition.
    ///
    /// `results-ready` waits for success and a verified, downloadable archive for the same Attempt.
    Wait {
        /// Run(s) to wait on (`RUN`, `A,B`, or `PROJECT/RUN`).
        #[arg(required = true, value_delimiter = ',')]
        runs: Vec<String>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        #[arg(long, default_value = "terminal", help = ml_exp_client::wait::CONDITIONS)]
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
    #[command(hide = true)]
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
    /// Cancel one or more explicitly named Runs (`--pause` pins `state/` for later `ml-exp resume`).
    Cancel {
        /// Run(s) to cancel (`RUN`, `A,B`, or `PROJECT/RUN`). Required to prevent accidental kills.
        #[arg(value_delimiter = ',')]
        runs_pos: Vec<String>,
        /// Optional `--run` flag alias.
        #[arg(long, value_delimiter = ',')]
        run: Vec<String>,
        #[arg(long)]
        project: Option<String>,
        /// Pin `state/` (`keep_state = true`) and wait for clean stop so `<RUN>` can be resumed anytime with `ml-exp resume <RUN>`.
        #[arg(long, visible_alias = "keep-state")]
        pause: bool,
        /// Maximum time to wait for clean stop when `--pause` is set (e.g. `5m`, `300`).
        #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
        /// Ask interactive confirmation before cancelling.
        #[arg(long)]
        confirm: bool,
        #[arg(long, hide = true)]
        yes: bool,
    },
    /// Explicitly reclaim backend workspace `state/` of ended Run(s), batch-purge (`--failed` + `--older-than 1d`), or inspect `--usage`.
    Purge {
        /// Run(s) whose backend `state/` should be purged (`RUN` or `PROJECT/RUN`; optional when using `--usage` / `--failed` / `--cancelled` / `--terminal` / `--unpin`).
        #[arg(
            required_unless_present_any = ["failed", "cancelled", "terminal", "usage", "unpin"],
            value_delimiter = ','
        )]
        runs: Vec<String>,
        #[arg(long)]
        project: Option<String>,
        /// Scan across all Projects when batch-purging or inspecting `--usage`.
        #[arg(long, short = 'A')]
        all_projects: bool,
        #[arg(long)]
        attempt: Option<String>,
        /// Inspect backend workspace `state/` storage inventory across Runs and Attempts without deleting anything.
        #[arg(
            long,
            visible_aliases = ["list", "ls", "storage"],
            conflicts_with_all = ["failed", "cancelled", "terminal", "dry_run", "force", "runs", "unpin", "include_pinned"]
        )]
        usage: bool,
        /// Include already-`PURGED` Attempts when inspecting storage with `--usage`.
        #[arg(long, requires = "usage")]
        all: bool,
        /// Batch-select unpurged `FAILED` Runs (skips `keep_state` pinned checkpoints unless `--include-pinned`).
        #[arg(long)]
        failed: bool,
        /// Batch-select unpurged `CANCELLED` / `TIMEOUT` / `PREEMPTED` Runs (skips `keep_state` unless `--include-pinned`).
        #[arg(long)]
        cancelled: bool,
        /// Batch-select all unpurged terminal Runs (`FAILED`, `CANCELLED`, `TIMEOUT`, `PREEMPTED`, `SUCCEEDED`; skips `keep_state` unless `--include-pinned`).
        #[arg(long)]
        terminal: bool,
        /// Include `keep_state` pinned Runs in batch `--failed` / `--cancelled` / `--terminal` selection (still protects Runs mounted by an active Run).
        #[arg(long)]
        include_pinned: bool,
        /// Unpin `keep_state` (`keep_state = false`) on target `<RUN>...` or all pinned terminal Runs in scope so automatic archive-verified purge can reclaim them safely.
        #[arg(long)]
        unpin: bool,
        /// Only batch-select Runs ended at least this long ago (e.g. `1d`, `12h`, `30m`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        older_than: Option<u64>,
        /// Preview a batch without purging or unpinning. Explicit Run names are unsupported.
        #[arg(long, conflicts_with = "runs")]
        dry_run: bool,
        /// Allow purging an unfinished/preempted Attempt after its state has been synced.
        #[arg(long)]
        unfinished: bool,
        /// Force-discard unsynced/unarchived backend `state/` of an ended Run to urgently reclaim workspace storage (bypasses SYNC_REQUIRED / CHECKPOINT_NOT_ARCHIVED; still refuses running Runs and active mounts).
        #[arg(long, alias = "discard")]
        force: bool,
    },
    /// Run a zero-GPU ephemeral diagnostic command on backend workspace / shared storage without creating a Run (`ml-exp ls` stays clean).
    Exec {
        /// Target executor (defaults to `ml-exp.toml` or saved default executor).
        #[arg(long)]
        executor: Option<String>,
        /// Project used to resolve `--mount-run` names (defaults to `ml-exp.toml` or saved project).
        #[arg(long)]
        project: Option<String>,
        /// Mount existing Run(s)' `state/` read-only (`RUN`, `ALIAS=RUN`, or `PROJECT/RUN`; sets `./mounted_runs/<ALIAS>`, `/ml-exp/mounts/<ALIAS>`, `ML_EXP_MOUNT_<ALIAS>`, `MOUNTED_RUNS_JSON`).
        #[arg(
            long = "mount-run",
            visible_alias = "mount-state",
            value_delimiter = ','
        )]
        mount_runs: Vec<String>,
        /// Optional local script file to upload inline (up to 512 KiB) and run (`$ML_EXP_SCRIPT`).
        /// For PAI DLC, ml-exp limits the full shell-quoted UserCommand to 32 KiB,
        /// including the launcher, compressed or plain script, environment and code delivery metadata.
        #[arg(long)]
        script: Option<PathBuf>,
        /// Incrementally bundle & deliver local workspace code (`--with-code` or `--with-code <DIR>`; sets `SOURCE_DIR` & `PYTHONPATH` so 0-GPU X-Ray scripts can `import src...` directly).
        #[arg(
            long = "with-code",
            visible_alias = "code",
            num_args = 0..=1,
            default_missing_value = "."
        )]
        with_code: Option<PathBuf>,
        /// Extra path/glob pattern(s) excluded when packing `--with-code` (also honors `.mlexpignore` and `exclude = [...]` in `ml-exp.toml`).
        #[arg(long = "exclude")]
        exclude: Vec<String>,
        /// Optional GPU count for ephemeral diagnostic execution (default 0; Slurm executors run on the login node and accept only 0).
        #[arg(long, default_value_t = 0)]
        gpus: u32,
        /// CPU count for the zero-GPU diagnostic container/task (default 4).
        #[arg(long, default_value_t = 4)]
        cpus: u32,
        /// Memory in GB for the zero-GPU diagnostic container/task (default 8).
        #[arg(long, default_value_t = 8)]
        memory: u32,
        /// Maximum runtime, e.g. `5m`, `15m` (default `10m`).
        #[arg(long, default_value = "10m", value_parser = ml_exp_client::submit::parse_time)]
        time: u64,
        /// Optional pinned container image URI override (`repo@sha256:...`; defaults to mounted run's image).
        #[arg(long)]
        image: Option<String>,
        /// Environment variable (`KEY=VALUE`, repeatable).
        #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
        env: Vec<(String, String)>,
        /// Return immediately with `exec_id` without waiting/streaming logs.
        #[arg(long)]
        detach: bool,
        /// Command to run after `--`.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Run post-hoc evaluation against an ended Run's latest checkpoint and write `eval/*` metrics back onto `<RUN>` in-place (`ml-exp list` / `compare` stay unified).
    #[command(name = "attach-eval", visible_aliases = ["eval", "re-eval"])]
    AttachEval {
        /// Target Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        /// Uses `ml-exp.toml` or saved project unless given.
        #[arg(long)]
        project: Option<String>,
        /// Optional Attempt ID override (defaults to `<RUN>`'s current Attempt).
        #[arg(long)]
        attempt: Option<String>,
        /// Target executor override (defaults to `<RUN>`'s executor where `state/` lives).
        #[arg(long)]
        executor: Option<String>,
        /// GPU count for the evaluation job (default 1). Slurm executors run on the login node: pass `--gpus 0` for a CPU-only evaluation, or use `submit` for GPUs.
        #[arg(long, default_value_t = 1)]
        gpus: u32,
        /// Scheduling tier when `--gpus > 0` (`auto`, `dedicated`, `spot`, `spot-only`).
        #[arg(long, value_parser = parse_allocation_tier)]
        allocation: Option<String>,
        /// CPU count for the evaluation job (default 8).
        #[arg(long, default_value_t = 8)]
        cpus: u32,
        /// Memory in GB for the evaluation job (default 32).
        #[arg(long, default_value_t = 32)]
        memory: u32,
        /// Maximum runtime, e.g. `30m`, `1h` (default `30m`).
        #[arg(long, default_value = "30m", value_parser = ml_exp_client::submit::parse_time)]
        time: u64,
        /// Specific checkpoint path/filename hint inside `state/` (default auto-discovers latest `step_*.pt` / `*.safetensors` and sets `$CHECKPOINT_PATH`).
        #[arg(long)]
        checkpoint: Option<String>,
        /// Pack & mount fresh local workspace code instead of `<RUN>`'s frozen code snapshot (`--with-code` or `--with-code <DIR>`).
        #[arg(
            long = "with-code",
            visible_alias = "code",
            num_args = 0..=1,
            default_missing_value = "."
        )]
        with_code: Option<PathBuf>,
        /// Do not mount `<RUN>`'s frozen code snapshot.
        #[arg(long, conflicts_with = "with_code")]
        no_code: bool,
        /// Extra path/glob pattern(s) excluded when packing `--with-code`.
        #[arg(long = "exclude")]
        exclude: Vec<String>,
        /// Environment variable (`KEY=VALUE`, repeatable).
        #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
        env: Vec<(String, String)>,
        /// Namespace prefix applied to bare evaluation metric keys (default `eval`).
        #[arg(long, default_value = "eval")]
        metric_prefix: String,
        /// Explicit step coordinate for attached metrics (defaults to `<RUN>`'s latest training step).
        #[arg(long)]
        step: Option<i64>,
        /// Attach an already-computed local `eval_results.json` or `metrics.jsonl` directly onto `<RUN>` without spawning a job.
        #[arg(long)]
        metrics_file: Option<PathBuf>,
        /// Preview resolved executor, checkpoint/code bindings, or parsed local metrics without mutating.
        #[arg(long)]
        dry_run: bool,
        /// Evaluation command to run after `--` (receives `$CHECKPOINT_PATH`, `$RESUME_DIR`, `$STATE_DIR`, `$OUTPUT_DIR`, `$EVAL_RESULTS_PATH` and the ml_exp SDK).
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Inspect backend workspace `state/` inventory across Projects and Attempts (LIVE / ACTIVE / PENDING / PURGED, sizes, pins, checkpoint policy).
    #[command(hide = true)]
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
    #[command(hide = true)]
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
    #[command(hide = true)]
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
        /// Optional target executor for cross-executor OSS checkpoint resume (e.g. `colab-a100` -> `pai-h200`).
        #[arg(long)]
        executor: Option<String>,
        /// Optional target runtime ID or prebuilt alias (e.g. `host` or `runtime.<hash>`) when switching executors.
        #[arg(long)]
        runtime: Option<String>,
        /// Override GPU/TPU/NPU count (creates an idempotent continuation Run reusing the built image and state/).
        #[arg(long, visible_aliases = ["npus", "tpus"])]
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
        /// Override scheduling tier (`auto`, `dedicated`/`guaranteed`, `spot`/`preemptible`/`allow_idle`, `spot-only`/`idle_only`).
        #[arg(long, value_parser = parse_allocation_tier)]
        allocation: Option<String>,
        /// Override queue priority (`1..=9`, default `5`; higher jumps ahead in queue).
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=9))]
        priority: Option<u8>,
        /// Override minimum acceptable GPU floor for elastic step-down.
        #[arg(long)]
        min_gpus: Option<u32>,
        /// Override queue wait before stepping down toward `--min-gpus` (e.g. `5m`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        queue_timeout: Option<u64>,
        /// Override automatic preemption retry count (`0..=20`).
        #[arg(long)]
        retry_on_preempt: Option<u32>,
        /// Override automatic walltime/drain/stall continuation count under the same Run ID (`0..=50`).
        #[arg(long)]
        max_continuations: Option<u32>,
        /// Override pre-expiry `SIGUSR1` drain lead time (e.g. `4m`, `10s..=1h`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        drain_grace: Option<u64>,
        /// Override training stall watchdog timeout (e.g. `20m`, `1m..=24h`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        stall_timeout: Option<u64>,
        /// Upload a fresh local code snapshot instead of freezing the parent Run's exact code.
        #[arg(long, visible_alias = "update-code")]
        reupload_code: bool,
        /// Local directory to pack when `--update-code` / `--reupload-code` is set (default `.`).
        #[arg(long, requires = "reupload_code")]
        dir: Option<PathBuf>,
        /// Extra path/glob exclusions when packing `--update-code` / `--reupload-code`.
        #[arg(long = "exclude")]
        exclude: Vec<String>,
        /// Override or append `KEY=VALUE` training hyperparameters in the frozen command (repeatable, e.g. `-o train.micro_batch_size=16`).
        #[arg(long = "override", short = 'o', visible_alias = "param")]
        overrides: Vec<String>,
        /// Override or add environment variables (`KEY=VALUE`, repeatable).
        #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
        env: Vec<(String, String)>,
        /// Target whole-node GPU count for automatic cluster upscale once contiguous capacity opens (e.g. `--target-gpus 8`).
        #[arg(long)]
        target_gpus: Option<u32>,
        /// Auto-upscale to the executor's full-node GPU count once a whole node frees up and a fresh checkpoint lands.
        #[arg(long)]
        auto_upscale: bool,
        /// Explicitly fork a new W&B Run instead of continuing the parent Run's W&B curve.
        #[arg(long)]
        new_wandb_run: bool,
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
        /// Optional complete command replacement after `--`.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Gracefully cancel an active Run, wait until stopped, and continue as a new Run with a new GPU/time/allocation shape inheriting `state/`. The new Run is named after the original (`<RUN>-c1a2b3`) unless you pass `--new-run`.
    #[command(hide = true)]
    Rescale {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// Optional target executor for cross-executor OSS checkpoint resume (e.g. `colab-a100` -> `pai-h200`).
        #[arg(long)]
        executor: Option<String>,
        /// Optional target runtime ID or prebuilt alias when switching executors.
        #[arg(long)]
        runtime: Option<String>,
        /// New GPU/TPU/NPU count for the continuation Run.
        #[arg(long, visible_aliases = ["npus", "tpus"])]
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
        /// New scheduling tier (`auto`, `dedicated`/`guaranteed`, `spot`/`preemptible`/`allow_idle`, `spot-only`/`idle_only`).
        #[arg(long, value_parser = parse_allocation_tier)]
        allocation: Option<String>,
        /// New queue priority (`1..=9`, default `5`; higher jumps ahead in queue).
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=9))]
        priority: Option<u8>,
        /// New automatic preemption retry count (`0..=20`).
        #[arg(long)]
        retry_on_preempt: Option<u32>,
        /// New automatic walltime/drain/stall continuation count under the same Run ID (`0..=50`).
        #[arg(long)]
        max_continuations: Option<u32>,
        /// New pre-expiry `SIGUSR1` drain lead time (e.g. `4m`, `10s..=1h`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        drain_grace: Option<u64>,
        /// New training stall watchdog timeout (e.g. `20m`, `1m..=24h`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        stall_timeout: Option<u64>,
        /// Upload a fresh local code snapshot instead of freezing the parent Run's exact code.
        #[arg(long, visible_alias = "update-code")]
        reupload_code: bool,
        /// Local directory to pack when `--update-code` / `--reupload-code` is set (default `.`).
        #[arg(long, requires = "reupload_code")]
        dir: Option<PathBuf>,
        /// Extra path/glob exclusions when packing `--update-code` / `--reupload-code`.
        #[arg(long = "exclude")]
        exclude: Vec<String>,
        /// Override or append `KEY=VALUE` training hyperparameters in the frozen command (repeatable, e.g. `-o train.micro_batch_size=16`).
        #[arg(long = "override", short = 'o', visible_alias = "param")]
        overrides: Vec<String>,
        /// Override or add environment variables (`KEY=VALUE`, repeatable).
        #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
        env: Vec<(String, String)>,
        /// Target whole-node GPU count for automatic cluster upscale once contiguous capacity opens (e.g. `--target-gpus 8`).
        #[arg(long)]
        target_gpus: Option<u32>,
        /// Auto-upscale to the executor's full-node GPU count once a whole node frees up and a fresh checkpoint lands.
        #[arg(long)]
        auto_upscale: bool,
        /// Explicitly fork a new W&B Run instead of continuing the parent Run's W&B curve.
        #[arg(long)]
        new_wandb_run: bool,
        /// Explicit checkpoint ID to resume from.
        #[arg(long)]
        checkpoint: Option<String>,
        /// Explicit Run name for the continuation Run (default `<RUN>-c` and a short digest).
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
        /// Optional complete command replacement after `--`.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Pause an active Run: pin `state/` (`keep_state = true`) and cancel cleanly so it can be resumed anytime with `ml-exp resume <RUN>`.
    #[command(hide = true)]
    Pause {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// Maximum time to wait for the active Run to stop after cancel (e.g. `5m`, `300`).
        #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
        /// Ask interactive confirmation before pausing.
        #[arg(long)]
        confirm: bool,
        #[arg(long, hide = true)]
        yes: bool,
    },
    /// Continue or retry an ended/paused Run, or live-rescale an active Run (`--gpus` / `--time` / `--executor`).
    Resume {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        /// Optional `--run` flag alias.
        #[arg(long)]
        run: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// Explicit checkpoint ID to resume from (`ml-exp status <RUN> --checkpoints`).
        #[arg(long)]
        checkpoint: Option<String>,
        /// Optional target executor for cross-executor checkpoint resume (e.g. `pai-h200` -> `runpod-h100` or `local-5090`).
        #[arg(long)]
        executor: Option<String>,
        /// Optional target runtime ID or prebuilt alias when switching executors.
        #[arg(long)]
        runtime: Option<String>,
        /// Optional new GPU/TPU/NPU count (live-rescales if `<RUN>` is currently active).
        #[arg(long, visible_aliases = ["npus", "tpus"])]
        gpus: Option<u32>,
        /// Optional new CPU count when continuing with new resources.
        #[arg(long)]
        cpus: Option<u32>,
        /// Optional new memory in GB when continuing with new resources.
        #[arg(long)]
        memory: Option<u32>,
        /// Optional new walltime (e.g. `12h`, `24h`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        time: Option<u64>,
        /// Optional new scheduling tier (`auto`, `dedicated`/`guaranteed`, `spot`/`preemptible`/`allow_idle`, `spot-only`/`idle_only`).
        #[arg(long, value_parser = parse_allocation_tier)]
        allocation: Option<String>,
        /// Optional queue priority (`1..=9`, default `5`; higher jumps ahead in queue).
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=9))]
        priority: Option<u8>,
        /// Optional minimum GPU floor for elastic step-down.
        #[arg(long)]
        min_gpus: Option<u32>,
        /// Optional queue wait before stepping down toward `--min-gpus` (e.g. `5m`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        queue_timeout: Option<u64>,
        /// Optional automatic preemption retry count (`0..=20`).
        #[arg(long)]
        retry_on_preempt: Option<u32>,
        /// Optional automatic walltime/drain/stall continuation count under the same Run ID (`0..=50`).
        #[arg(long)]
        max_continuations: Option<u32>,
        /// Optional pre-expiry `SIGUSR1` drain lead time (e.g. `4m`, `10s..=1h`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        drain_grace: Option<u64>,
        /// Optional training stall watchdog timeout (e.g. `20m`, `1m..=24h`).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        stall_timeout: Option<u64>,
        /// Upload a fresh local code snapshot instead of freezing the parent Run's exact code.
        #[arg(long, visible_alias = "update-code")]
        reupload_code: bool,
        /// Local directory to pack when `--update-code` / `--reupload-code` is set (default `.`).
        #[arg(long, requires = "reupload_code")]
        dir: Option<PathBuf>,
        /// Extra path/glob exclusions when packing `--update-code` / `--reupload-code`.
        #[arg(long = "exclude")]
        exclude: Vec<String>,
        /// Override or append `KEY=VALUE` training hyperparameters in the frozen command (repeatable, e.g. `-o train.micro_batch_size=16`).
        #[arg(long = "override", short = 'o', visible_alias = "param")]
        overrides: Vec<String>,
        /// Override or add environment variables (`KEY=VALUE`, repeatable).
        #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
        env: Vec<(String, String)>,
        /// Target whole-node GPU count for automatic cluster upscale once contiguous capacity opens (e.g. `--target-gpus 8`).
        #[arg(long)]
        target_gpus: Option<u32>,
        /// Auto-upscale to the executor's full-node GPU count once a whole node frees up and a fresh checkpoint lands.
        #[arg(long)]
        auto_upscale: bool,
        /// Explicitly fork a new W&B Run instead of continuing the parent Run's W&B curve.
        #[arg(long)]
        new_wandb_run: bool,
        /// Explicit Run name when overriding shape/priority/code.
        #[arg(long)]
        new_run: Option<String>,
        /// Explicitly cancel an active `<RUN>`, wait for stop, and dispatch continuation with overrides.
        #[arg(long, conflicts_with = "reconcile")]
        rescale: bool,
        /// Reconcile an uncertain (`RECONCILE_REQUIRED`) Run against its scheduler ledger instead of dispatching.
        #[arg(long, conflicts_with = "rescale")]
        reconcile: bool,
        /// Maximum time to wait for an active Run to stop when live-rescaling (e.g. `5m`, `300`).
        #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
        timeout: u64,
        /// Follow the resumed job until completion (async return by default).
        #[arg(long, short = 'w')]
        wait: bool,
        /// Ask interactive confirmation before resuming or live-rescaling.
        #[arg(long)]
        confirm: bool,
        #[arg(long, hide = true)]
        yes: bool,
        #[arg(long, hide = true)]
        detach: bool,
        /// Optional complete command replacement after `--`.
        #[arg(last = true)]
        command: Vec<String>,
    },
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
    Backend {
        /// Zero, one, or multiple executor names (e.g. `ml-exp backend --refresh pai-h200 wyd-h200 wyd-h100 wyd-l40s`).
        executors: Vec<String>,
        #[arg(long)]
        refresh: bool,
        /// Per-backend query timeout (e.g. `3s`, `5s`; defaults to `backend_timeout` in `ml-exp.toml` or 30s for refresh and 5s for cached reads).
        #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
        timeout: Option<u64>,
        /// Include idle offline agents and executors hidden by the operator or ml-exp.toml.
        #[arg(long)]
        all: bool,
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
    /// Build, inspect and reconcile a reusable Dockerfile environment (alias: `runtime`).
    #[command(hide = true, name = "env", visible_alias = "runtime")]
    Environment {
        #[command(subcommand)]
        command: ml_exp_client::runtime::Command,
    },
    /// Check or install a checksum-verified standalone native release (or view embedded `--changelog`).
    Update {
        /// Exact native version; omitted selects the latest stable native release.
        #[arg(long)]
        version: Option<String>,
        /// Check whether a newer release exists without replacing the binary.
        #[arg(long, conflicts_with = "changelog")]
        check: bool,
        /// Show offline release notes embedded in `ml-exp` instead of updating.
        #[arg(long, visible_alias = "whatsnew")]
        changelog: bool,
        /// Show embedded release notes strictly newer than this version (implies `--changelog`).
        #[arg(long, conflicts_with = "check")]
        since: Option<String>,
    },
    /// Show offline release notes embedded in `ml-exp` (defaults to the 3 most recent releases).
    #[command(hide = true, visible_alias = "whatsnew")]
    Changelog {
        /// Show release notes for one exact version (e.g. `0.23.0` or `v0.23.0`).
        #[arg(long, conflicts_with_all = ["since", "all"])]
        version: Option<String>,
        /// Show all release notes strictly newer than this version (e.g. `0.22.0`).
        #[arg(long, conflicts_with = "all")]
        since: Option<String>,
        /// Number of most recent releases to show when neither `--version`, `--since`, nor `--all` is given.
        #[arg(short = 'n', long, default_value_t = 3)]
        limit: usize,
        /// Show the complete embedded changelog history.
        #[arg(long)]
        all: bool,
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
    /// Print the standalone Python training module for local use (ml-exp sdk > ml_exp.py).
    Sdk,
    /// Print the installed `ml-exp` version.
    #[command(hide = true)]
    Version,
}
#[derive(Subcommand)]
pub(crate) enum StateCmd {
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
pub(crate) enum Data {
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
    /// List retained dataset identities and delivery readiness; `--shared` lists pre-staged shared datasets across executors.
    #[command(visible_alias = "ls")]
    List {
        #[arg(long, short = 'p')]
        project: Option<String>,
        #[arg(long)]
        executor: Option<String>,
        /// List operator-registered read-only shared datasets available across executors (zero backend query).
        #[arg(long)]
        shared: bool,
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
    /// Sync a shared dataset across executors (zero-copy alias on shared Slurm FS, or SHA256-verified OSS relay across PAI <-> Slurm).
    Sync {
        /// Shared dataset name (e.g. `fineweb_edu`; omit when checking `--status <SYNC_ID>`).
        #[arg(required_unless_present = "status")]
        name: Option<String>,
        /// Source executor (e.g. `pai-h200`).
        #[arg(long = "from", required_unless_present = "status")]
        from_executor: Option<String>,
        /// Destination executor (e.g. `wyd-l40s`).
        #[arg(long = "to", required_unless_present = "status")]
        to_executor: Option<String>,
        /// Optional custom source path on `from_executor` (defaults to registered shared dataset path).
        #[arg(long)]
        src_path: Option<String>,
        /// Optional custom destination path on `to_executor`.
        #[arg(long)]
        dst_path: Option<String>,
        /// Optional description stored with the registered shared dataset.
        #[arg(long)]
        description: Option<String>,
        /// Poll an existing sync job by its `sync_id`.
        #[arg(long, conflicts_with_all = ["name", "from_executor", "to_executor"])]
        status: Option<String>,
        /// Start the sync and return immediately with `sync_id` without waiting.
        #[arg(long)]
        detach: bool,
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
pub(crate) enum Source {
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
    pub(crate) fn validate(&self) -> Result<(), Box<dyn std::error::Error>> {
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
        /// Return immediately after deploying the Pod without waiting for teardown.
        #[arg(long)]
        detach: bool,
        /// Keep the RunPod Pod alive when this command exits instead of calling `podTerminate`.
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
        /// Heartbeat lease TTL in seconds before an unresponsive agent's jobs transition to PREEMPTED (default `45`).
        #[arg(long, default_value_t = 45)]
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
#[derive(Subcommand)]
pub(crate) enum Run {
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
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        run: Option<String>,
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
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        run: Option<String>,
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
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        run: Option<String>,
        /// The Run's current Attempt unless given; with --checkpoint, the Attempt that
        /// registered it.
        #[arg(long, value_parser = parse_attempt_arg)]
        attempt: Option<String>,
        #[arg(long)]
        checkpoint: Option<String>,
        /// Queue an OSS archive of the highest step on a terminal pre-scanner Slurm attempt.
        #[arg(long, requires = "attempt", conflicts_with = "checkpoint")]
        archive_final: bool,
    },
    /// Remove an ended Attempt's state/ on backend storage once every checkpoint it
    /// registered has a verified object-store copy; outputs/ and records stay.
    PurgeState {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        run: Option<String>,
        /// The Run's current Attempt unless given.
        #[arg(long, value_parser = parse_attempt_arg)]
        attempt: Option<String>,
        /// PURGE PROJECT/RUN/ATTEMPT; a wrong value prints the exact one.
        #[arg(long)]
        confirmation: String,
    },
    /// Show independent scheduler, training and result-publication evidence.
    Status {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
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
        #[arg(long)]
        spec: bool,
    },
    /// Read bounded logs from the bound Attempt.
    Logs {
        /// Read the exact Attempt bound to a verified Submission from run execute.
        #[arg(long, conflicts_with_all = ["state", "run", "run_pos"])]
        submission: Option<String>,
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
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
        /// Scan the complete log across startup head, provider/archive logs, and live tail.
        #[arg(long, short = 'a', conflicts_with = "summary")]
        all: bool,
    },
    /// Ask the provider why this Attempt is in its state: reason, pods, events and log tail.
    Diagnose {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[command(flatten)]
        target: Target,
        #[arg(long, default_value_t = 200)]
        lines: u32,
    },
    /// Add post-hoc metrics to an ended Attempt as one separate batch; W&B shows them on its Run.
    AppendDerived {
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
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
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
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
        /// Run name (`RUN` or `PROJECT/RUN`).
        run_pos: Option<String>,
        #[command(flatten)]
        target: Target,
        /// Show grouped primary curves and scores, with latest, best and final by step.
        #[arg(long)]
        overview: bool,
        /// Include diagnostic and detail series in the overview.
        #[arg(long, requires = "overview")]
        details: bool,
        /// Exact final checkpoint, never inferred from the last received score.
        #[arg(long, requires = "overview")]
        final_step: Option<u64>,
        #[arg(long, default_value_t = 2000)]
        max_points: i64,
        #[arg(long = "name")]
        names: Vec<String>,
    },
}
impl Run {
    pub(crate) fn target(&self) -> Option<&Target> {
        match self {
            Self::Status { target, .. }
            | Self::Logs {
                target,
                submission: None,
                ..
            }
            | Self::Diagnose { target, .. }
            | Self::AppendDerived { target, .. }
            | Self::RebuildWandb { target, .. }
            | Self::Metrics { target, .. } => Some(target),
            _ => None,
        }
    }
    pub(crate) fn submission_plan(
        &self,
    ) -> Result<Option<submissions::Plan>, ml_exp_client::Error> {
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
            Self::Tracking { project, run, .. } => submissions::Command::Tracking {
                project: project.as_deref().ok_or_else(|| {
                    ml_exp_client::Error::Submit(
                        "pass --project or set `project` in ml-exp.toml".into(),
                    )
                })?,
                run: run.as_deref().ok_or_else(|| {
                    ml_exp_client::Error::Submit(
                        "specify which Run to inspect: `ml-exp run tracking <RUN>`".into(),
                    )
                })?,
            },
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
            Self::Preparation { project, run, .. } => submissions::Command::Discovery {
                project: project.as_deref().ok_or_else(|| {
                    ml_exp_client::Error::Submit(
                        "pass --project or set `project` in ml-exp.toml".into(),
                    )
                })?,
                run: run.as_deref().ok_or_else(|| {
                    ml_exp_client::Error::Submit(
                        "specify which Run to inspect: `ml-exp run preparation <RUN>`".into(),
                    )
                })?,
            },
            Self::Submission { submission }
            | Self::Logs {
                submission: Some(submission),
                ..
            } => submissions::Command::Show { submission },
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
                ..
            } => submissions::Command::Checkpoints {
                project: project.as_deref().ok_or_else(|| {
                    ml_exp_client::Error::Submit(
                        "pass --project, set `project` in ml-exp.toml, or use `PROJECT/RUN`".into(),
                    )
                })?,
                run: run.as_deref().ok_or_else(|| {
                    ml_exp_client::Error::Submit(
                        "specify which Run to inspect: `ml-exp checkpoints <RUN>`".into(),
                    )
                })?,
                attempt: attempt.as_deref(),
                checkpoint: checkpoint.as_deref(),
            },
            _ => return Ok(None),
        };
        let plan = submissions::plan(command)?;
        if matches!(
            self,
            Self::Checkpoints {
                archive_final: true,
                ..
            }
        ) {
            return plan.archive_final().map(Some);
        }
        Ok(Some(plan))
    }
}

#[derive(clap::Args)]
pub(crate) struct SubmitArgs {
    /// Run name (`my-run`) or source directory (`.` when omitted).
    pub(crate) target: Option<String>,
    #[arg(long, visible_aliases = ["npus", "tpus"])]
    pub(crate) gpus: Option<u32>,
    /// Minimum acceptable GPUs for automatic queue/fragmentation fallback (`1..gpus`).
    #[arg(long)]
    pub(crate) min_gpus: Option<u32>,
    /// Queue wait before stepping down toward `--min-gpus` (default `2m`, e.g. `90s`, `3m`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) queue_timeout: Option<u64>,
    /// Target whole-node GPU count for automatic cluster upscale once contiguous capacity opens (e.g. `--target-gpus 8`).
    #[arg(long)]
    pub(crate) target_gpus: Option<u32>,
    /// Auto-upscale to the executor's full-node GPU count (e.g. 8 GPUs) once a whole node frees up and a fresh checkpoint lands.
    #[arg(long)]
    pub(crate) auto_upscale: bool,
    /// Longest the job may run, such as 90s, 10m, 2h or 1d.
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) time: Option<u64>,
    /// Uses `ml-exp.toml` or saved project unless given.
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Uses `ml-exp.toml` or saved executor unless given; `ml-exp backend` lists them.
    #[arg(long)]
    pub(crate) executor: Option<String>,
    /// Explicit source directory when positional `<TARGET>` names the Run.
    #[arg(long, short = 'C')]
    pub(crate) dir: Option<PathBuf>,
    /// Sized from --gpus unless given. A fixed shape always runs whole.
    #[arg(long)]
    pub(crate) cpus: Option<u32>,
    /// In GB. Sized from --gpus unless given. A fixed shape always runs whole.
    #[arg(long)]
    pub(crate) memory: Option<u32>,
    /// Uploaded dataset asset as `NAME=asset.HASH` or `NAME=@ALIAS` (symlinked at `./data/NAME`; for pre-staged shared datasets use `--shared-data`).
    #[arg(long, visible_alias = "data-asset", value_parser = ml_exp_client::submit::parse_data)]
    pub(crate) data: Vec<(String, String)>,
    /// Required pre-staged read-only shared dataset name to validate during `--preflight` (e.g. `--shared-data fineweb-10BT`).
    #[arg(long = "shared-data")]
    pub(crate) shared_datasets: Vec<String>,
    /// Environment variable for the job, as `KEY=VALUE`.
    #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
    pub(crate) env: Vec<(String, String)>,
    /// Scheduling tier: `auto`, `dedicated` (PAI: `guaranteed`), `spot` / `preemptible` (PAI: `allow_idle`), or `spot-only` (`idle_only`).
    #[arg(long, value_parser = parse_allocation_tier)]
    pub(crate) allocation: Option<String>,
    /// Queue priority (`1..=9`, default `5`; higher schedules earlier within quota).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=9))]
    pub(crate) priority: Option<u8>,
    /// Where the server publishes metrics: `mlflow,wandb`, `mlflow`, `wandb` or `none`.
    #[arg(long, value_parser = ml_exp_client::submit::parse_tracking)]
    pub(crate) tracking: Option<ml_exp_client::submit::Tracking>,
    /// MLflow experiment name, overriding `<prefix><project>`.
    #[arg(long)]
    pub(crate) mlflow_experiment: Option<String>,
    /// W&B project name, overriding `ml-exp.toml` or Project name.
    #[arg(long)]
    pub(crate) wandb_project: Option<String>,
    /// Tiered W&B mirroring policy: `on_metric` (default: skip empty shell unless >=1 metric logged), `always`, or `off`.
    #[arg(long, value_parser = parse_wandb_mirror_arg)]
    pub(crate) wandb_mirror: Option<String>,
    /// Keep this submission off W&B (same as `--wandb-mirror off`).
    #[arg(long, conflicts_with = "wandb_mirror")]
    pub(crate) no_wandb: bool,
    /// Append W&B metrics onto an existing Run's W&B curve (`RUN` in the same Project; supports multi-hop chains).
    #[arg(long = "wandb-resume-from", visible_alias = "lineage")]
    pub(crate) wandb_resume_from: Option<String>,
    /// Explicitly start a fresh W&B Run instead of inheriting the parent Run's W&B curve on `--fork-state`.
    #[arg(long, conflicts_with = "wandb_resume_from")]
    pub(crate) new_wandb_run: bool,
    /// Keep backend state/ and disable automatic checkpoint pruning on managed Slurm.
    #[arg(long, conflicts_with = "auto_purge_state_on_success")]
    pub(crate) keep_state: bool,
    /// Immediately auto-purge backend `state/` once a `SUCCEEDED` Run's artifacts & checkpoints are verified (bypasses purge delay).
    #[arg(
        long = "auto-purge-state",
        visible_alias = "purge-on-success",
        conflicts_with = "keep_state"
    )]
    pub(crate) auto_purge_state_on_success: bool,
    /// `$STATE_DIR`-relative glob pattern (e.g. `work/train/checkpoints/step_*.pt`) watched by the worker sidecar to hash and archive checkpoints to OSS off the training thread.
    /// Managed Slurm with archive=all keeps two local generations and reclaims verified state 24h after success. Use --keep-state to opt out.
    #[arg(long)]
    pub(crate) checkpoint_glob: Option<String>,
    /// Object-store checkpoint upload policy (`all`, `final`, or `off`; set `off` or `final` on local agents to save uplink bandwidth).
    #[arg(long, value_parser = parse_checkpoint_archive_mode)]
    pub(crate) checkpoint_archive: Option<String>,
    /// Extra path/glob pattern(s) excluded when packing the local code archive (repeatable; also reads `.mlexpignore` and `exclude = [...]` in `ml-exp.toml`).
    #[arg(long = "exclude")]
    pub(crate) exclude: Vec<String>,
    /// Declare that this Run writes no checkpoints (e.g. eval/benchmark/diagnostic jobs) when server enforces checkpoint management.
    #[arg(long, conflicts_with_all = ["keep_state", "checkpoint_glob"])]
    pub(crate) no_checkpoints: bool,
    /// Authorize the bounded [periodic_eval] plan in ml-exp.toml for each submitted Run.
    #[arg(long, conflicts_with = "no_checkpoints")]
    pub(crate) periodic_eval: bool,
    /// Automatically retry in-place up to N times (`0..=20`) when preempted/evicted.
    #[arg(long)]
    pub(crate) retry_on_preempt: Option<u32>,
    /// Automatically continue under the SAME Run ID up to N times (`0..=50`) on walltime expiry, clean drain (`exit 99`/`SIGUSR1`), or stall watchdog.
    #[arg(long)]
    pub(crate) max_continuations: Option<u32>,
    /// Desired total training time across walltime continuations (e.g. `--total-time 72h --time 24h` auto-sets `--max-continuations 2`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time, conflicts_with = "max_continuations")]
    pub(crate) total_time: Option<u64>,
    /// Send `SIGUSR1` to the training process group this long before `--time` expiry for clean checkpoint + `exit 99` (e.g. `4m`, `10s..=1h`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) drain_grace: Option<u64>,
    /// Terminate and auto-continue the attempt if stdout/stderr, the SDK metrics file, and `$ML_EXP_HEARTBEAT_PATH` all stop updating (e.g. `20m`, `1m..=24h`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) stall_timeout: Option<u64>,
    /// Resume weights/state (deep copy) from an existing Run (`RUN` or `RUN:CHECKPOINT`).
    #[arg(long, conflicts_with = "fork_state")]
    pub(crate) resume_from: Option<String>,
    /// Fork an existing Run's latest `state/` as `$RESUME_STATE_DIR` without requiring a registered checkpoint (`RUN` or `RUN:ATTEMPT`).
    #[arg(long, conflicts_with = "resume_from")]
    pub(crate) fork_state: Option<String>,
    /// Submit a matrix of Runs serially from a TOML or JSON spec file and print one summary table.
    #[arg(long, conflicts_with = "seeds")]
    pub(crate) batch: Option<PathBuf>,
    /// Mount an existing Run's `state/` zero-copy (`RUN` or `ALIAS=RUN`, sets `MOUNTED_RUNS_JSON` & `./mounted_runs/ALIAS`).
    #[arg(long = "mount-run", visible_alias = "mount-state")]
    pub(crate) mount_runs: Vec<String>,
    /// Wrap command with `python -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$GPUS`.
    #[arg(long)]
    pub(crate) torchrun: bool,
    /// Launcher mode (`torchrun`, `direct`, or `none`); `--launcher torchrun` is an alias for `--torchrun`.
    #[arg(long, value_parser = ["torchrun", "direct", "none"])]
    pub(crate) launcher: Option<String>,
    /// Apply a reusable `[profiles.<NAME>]` task template from `ml-exp.toml`.
    #[arg(long)]
    pub(crate) profile: Option<String>,
    /// Lightweight experiment batch / campaign label within the Project (also reads `ML_EXP_GROUP`).
    #[arg(long, visible_alias = "campaign")]
    pub(crate) group: Option<String>,
    /// Single seed (0 unless given).
    #[arg(long, conflicts_with = "seeds")]
    pub(crate) seed: Option<i64>,
    /// Submit multiple seeds from one source pack, e.g. `--seeds 0,1,2`.
    #[arg(long, value_delimiter = ',')]
    pub(crate) seeds: Vec<i64>,
    /// Explicit Run name (compatible with `--run NAME`; positional `ml-exp submit NAME` also works).
    #[arg(long)]
    pub(crate) run: Option<String>,
    /// Dockerfile inside the directory (`Dockerfile` or `ml-exp.toml` unless given).
    #[arg(long)]
    pub(crate) dockerfile: Option<String>,
    /// Prebuilt runtime alias or `runtime.<hash>` for bare-metal or agent executors (no Dockerfile needed).
    #[arg(long)]
    pub(crate) runtime: Option<String>,
    /// Relative pip/uv requirements file inside the code directory for content-addressed delta venvs on Agent hosts (or `none` to disable `requirements-agent.txt` auto-detection).
    #[arg(long, visible_alias = "pip-requirements")]
    pub(crate) requirements: Option<String>,
    /// Optional experiment JSON file; CLI options win.
    #[arg(long)]
    pub(crate) file: Option<PathBuf>,
    /// Follow build and job status until completion (default submits and returns once dispatched).
    #[arg(long, short = 'w')]
    pub(crate) wait: bool,
    /// Validate config, Dockerfile, executor limits and backend capacity without uploading or submitting.
    #[arg(long, alias = "dry-run")]
    pub(crate) preflight: bool,
    /// Ask interactive confirmation before submitting.
    #[arg(long)]
    pub(crate) confirm: bool,
    /// Accepted for backwards compatibility (non-interactive is now default).
    #[arg(long, hide = true)]
    pub(crate) yes: bool,
    /// Accepted for backwards compatibility (async return is now default).
    #[arg(long, short = 'd', hide = true)]
    pub(crate) detach: bool,
    /// The command to run in the image, after `--`.
    #[arg(last = true)]
    pub(crate) command: Vec<String>,
}

#[cfg(test)]
mod doc_examples;

#[cfg(test)]
mod v025_cli_alias_tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    #[test]
    fn submit_reports_all_unknown_long_arguments_before_clap_exits() {
        let args = [
            "ml-exp",
            "submit",
            "--name",
            "synthetic-run",
            "--cmd",
            "python",
            "--mystery",
            "--",
            "pytest",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
        let error = unknown_submit_arguments(&args).expect("unknown flags");
        assert!(error.contains("'--name'"), "{error}");
        assert!(error.contains("'--cmd'"), "{error}");
        assert!(error.contains("'--mystery'"), "{error}");
    }

    #[test]
    fn submit_detach_aliases_preserve_async_defaults_and_payload() {
        std::thread::Builder::new()
            .stack_size(crate::STACK_BYTES)
            .spawn(|| {
                for flag in [None, Some("-d"), Some("--detach")] {
                    let mut args = vec![
                        "ml-exp",
                        "submit",
                        "sample-run",
                        "--profile",
                        "sample",
                        "--gpus",
                        "1",
                        "--time",
                        "210m",
                    ];
                    args.extend(flag);
                    args.extend(["--", "payload", "-d", "--detach"]);
                    let Command::Submit(submit) = Args::try_parse_from(args).unwrap().command
                    else {
                        panic!("expected submit");
                    };
                    assert_eq!(submit.detach, flag.is_some());
                    assert!(!submit.wait);
                    assert!(!submit.confirm);
                    assert_eq!(submit.target.as_deref(), Some("sample-run"));
                    assert_eq!(submit.profile.as_deref(), Some("sample"));
                    assert_eq!(submit.gpus, Some(1));
                    assert_eq!(submit.command, ["payload", "-d", "--detach"]);
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn submit_help_identifies_reserved_sdk_metrics_file() {
        // Building the full clap tree needs the same stack as the CLI in debug builds.
        let help = std::thread::Builder::new()
            .stack_size(crate::STACK_BYTES)
            .spawn(|| {
                let mut cli = Args::command();
                cli.find_subcommand_mut("submit")
                    .unwrap()
                    .render_long_help()
                    .to_string()
            })
            .unwrap()
            .join()
            .unwrap();
        assert!(help.contains("reserve $OUTPUT_DIR/metrics.jsonl"));
        assert!(help.contains("$OUTPUT_DIR/history.jsonl"));
        assert!(help.contains("code directory is read-only"));
    }

    #[test]
    fn data_list_project_and_no_wandb_shorthands_parse() {
        std::thread::Builder::new()
            .stack_size(crate::STACK_BYTES)
            .spawn(|| {
                assert!(Args::try_parse_from(["ml-exp", "data", "list", "-p", "demo"]).is_ok());
                let submit = |extra: &[&str]| {
                    let mut args = vec!["ml-exp", "submit", "sample-run", "--no-wandb"];
                    args.extend(extra);
                    args.extend(["--", "true"]);
                    Args::try_parse_from(args)
                };
                let Command::Submit(parsed) = submit(&[]).unwrap().command else {
                    panic!("expected submit");
                };
                assert!(parsed.no_wandb);
                assert!(submit(&["--wandb-mirror", "always"]).is_err());
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn continuation_logs_reject_another_submission_or_attempt() {
        use ml_exp_client::read::{self, Step};
        use serde_json::json;

        let id = "action-aaaaaaaaaaaaaaaa";
        let plan = submissions::plan(submissions::Command::Show { submission: id }).unwrap();
        assert!(!plan.is_mutation());
        let mut submission = json!({
            "submission_id":id, "project":"demo", "run_id":"continue-synthetic",
            "attempt_id":"attempt-001", "operation":"SUBMIT_RUN",
            "confirmation":format!("EXECUTE {id}"), "status":"VERIFIED",
            "execution":{"status":"VERIFIED","revision":2}
        });
        let other = "action-bbbbbbbbbbbbbbbb";
        let other_plan =
            submissions::plan(submissions::Command::Show { submission: other }).unwrap();
        assert!(submissions::response(&other_plan, submission.clone()).is_err());
        let mut target = Target {
            project: None,
            run: None,
            attempt: None,
            state: None,
        };
        submission = submissions::response(&plan, submission).unwrap();
        target.bind_log_submission(&submission).unwrap();
        assert_eq!(target.run.as_deref(), Some("continue-synthetic"));
        for (field, wrong) in [
            ("project", "another"),
            ("run_id", "parent"),
            ("attempt_id", "attempt-002"),
        ] {
            let Step::Read(request) = read::begin(
                "",
                None,
                target.selection(),
                read::View::Logs {
                    stream: "stderr".into(),
                    lines: 12,
                    head: false,
                },
            )
            .unwrap() else {
                panic!("expected an exact log read")
            };
            assert!(
                request.path().ends_with(
                    "demo/continue-synthetic%3A%3Aattempt-001/logs?stream=stderr&lines=12"
                )
            );
            let mut response = json!({
                "project":"demo", "run_id":"continue-synthetic", "attempt_id":"attempt-001",
                "streams":{"stderr":{"lines":["unrelated failure"]}}
            });
            response[field] = json!(wrong);
            assert!(request.accept(Ok(response)).is_err(), "{field}");
        }
    }

    #[test]
    fn failed_continuation_submission_reads_exact_stderr() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(check_continuation_logs)
            .unwrap()
            .join()
            .unwrap();
    }

    fn check_continuation_logs() {
        use ml_exp_client::read::{self, Step};
        use serde_json::json;
        let id = "action-0123456789abcdef";
        let short =
            Args::try_parse_from(["ml-exp", "logs", "--submission", id, "--stream", "stderr"])
                .unwrap();
        assert!(matches!(short.command, Command::Logs { submission: Some(s), .. } if s == id));
        assert!(Args::try_parse_from(["ml-exp", "logs", "parent", "--submission", id]).is_err());
        for prefix in [vec!["ml-exp", "logs"], vec!["ml-exp", "run", "logs"]] {
            let args = Args::try_parse_from(prefix.into_iter().chain([
                "--submission",
                id,
                "--all",
                "--stream",
                "stderr",
            ]))
            .unwrap();
            match args.command {
                Command::Logs {
                    submission,
                    all,
                    stream,
                    ..
                }
                | Command::Run {
                    command:
                        Run::Logs {
                            submission,
                            all,
                            stream,
                            ..
                        },
                } => {
                    assert_eq!(submission.as_deref(), Some(id));
                    assert!(all);
                    assert_eq!(stream, "stderr");
                }
                _ => panic!("expected submission logs"),
            }
        }
        let args = Args::try_parse_from([
            "ml-exp",
            "run",
            "logs",
            "--submission",
            id,
            "--stream",
            "stderr",
        ])
        .unwrap();
        let Command::Run { command } = args.command else {
            panic!()
        };
        assert!(command.target().is_none());
        let plan = command.submission_plan().unwrap().unwrap();
        assert!(!plan.is_mutation());
        let Run::Logs {
            mut target,
            stream,
            lines,
            head,
            ..
        } = command
        else {
            panic!()
        };
        let value = submissions::response(
            &plan,
            json!({
                "submission_id":id, "project":"demo", "run_id":"continue-synthetic",
                "attempt_id":"attempt-002", "operation":"SUBMIT_RUN",
                "confirmation":format!("EXECUTE {id}"), "status":"VERIFIED",
                "execution":{"status":"VERIFIED","revision":3,
                    "result":{"observation":{"status":{"state":"FAILED"}}}}
            }),
        )
        .unwrap();
        target.project = Some("other".into());
        assert!(target.bind_log_submission(&value).is_err());
        target.project = None;
        target.attempt = Some("attempt-001".into());
        assert!(target.bind_log_submission(&value).is_err());
        target.attempt = None;
        assert!(target.bind_log_submission(&json!({"status":"PREPARED", "project":"demo", "run_id":"continue-synthetic", "attempt_id":"attempt-002"})).is_err());
        target.bind_log_submission(&value).unwrap();
        assert_eq!(target.project.as_deref(), Some("demo"));
        assert_eq!(target.run.as_deref(), Some("continue-synthetic"));
        assert_eq!(target.attempt.as_deref(), Some("attempt-002"));
        let Step::Read(request) = read::begin(
            "",
            None,
            target.selection(),
            read::View::Logs {
                stream,
                lines,
                head,
            },
        )
        .unwrap() else {
            panic!()
        };
        assert!(
            request
                .path()
                .contains("continue-synthetic%3A%3Aattempt-002/logs?")
        );
        assert!(request.path().contains("stream=stderr"));
        let Step::Complete(logs) = request
            .accept(Ok(json!({
                "project":"demo","run_id":"continue-synthetic","attempt_id":"attempt-002",
                "streams":{"stderr":{"lines":["second stage failed"]}}
            })))
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(logs["streams"]["stderr"]["lines"][0], "second stage failed");
    }

    #[test]
    fn high_frequency_aliases_and_new_commands_parse_cleanly() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                // results --out
                let a =
                    Args::try_parse_from(["ml-exp", "results", "run-a", "--out", "/tmp/out"])
                        .unwrap();
                assert!(matches!(a.command, Command::Results { output: Some(p), .. } if p == PathBuf::from("/tmp/out")));

                // submit --run
                let b = Args::try_parse_from([
                    "ml-exp", "submit", "--run", "my-run", "--", "python", "train.py",
                ])
                .unwrap();
                assert!(
                    matches!(b.command, Command::Submit(s) if s.run.as_deref() == Some("my-run"))
                );

                // logs --head -n 15 AND logs --head 15 AND logs --head
                let c1 =
                    Args::try_parse_from(["ml-exp", "logs", "my-run", "--head", "-n", "15"])
                        .unwrap();
                assert!(matches!(c1.command, Command::Logs { head: Some(0), lines: 15, .. }));
                let c2 =
                    Args::try_parse_from(["ml-exp", "logs", "my-run", "--head", "15"]).unwrap();
                assert!(matches!(c2.command, Command::Logs { head: Some(15), .. }));
                let c3 = Args::try_parse_from(["ml-exp", "logs", "my-run", "--head"]).unwrap();
                assert!(matches!(c3.command, Command::Logs { head: Some(0), lines: 80, .. }));

                // exec --mount-run
                let d = Args::try_parse_from([
                    "ml-exp",
                    "exec",
                    "--mount-run",
                    "a=run-1",
                    "--mount-run",
                    "run-2",
                    "--",
                    "python3",
                    "-c",
                    "print(1)",
                ])
                .unwrap();
                assert!(
                    matches!(d.command, Command::Exec { mount_runs, .. } if mount_runs.len() == 2)
                );

                for option in ["--unpin", "--force", "--unfinished"] {
                    assert!(Args::try_parse_from(["ml-exp", "purge", "demo", option, "--dry-run"]).is_err());
                }
                assert!(Args::try_parse_from(["ml-exp", "purge", "demo", "--dry-run"]).is_err());
                assert!(Args::try_parse_from(["ml-exp", "purge", "--unpin", "--dry-run"]).is_ok());
                // purge --failed --older-than 1d --dry-run
                let e = Args::try_parse_from([
                    "ml-exp",
                    "purge",
                    "--failed",
                    "--older-than",
                    "1d",
                    "--dry-run",
                ])
                .unwrap();
                assert!(matches!(
                    e.command,
                    Command::Purge {
                        failed: true,
                        older_than: Some(86400),
                        dry_run: true,
                        ..
                    }
                ));

                // data sync
                let f = Args::try_parse_from([
                    "ml-exp",
                    "data",
                    "sync",
                    "fineweb_edu",
                    "--from",
                    "pai-h200",
                    "--to",
                    "wyd-l40s",
                ])
                .unwrap();
                assert!(matches!(
                    f.command,
                    Command::Data { command: Data::Sync { name: Some(n), .. } } if n == "fineweb_edu"
                ));

                // universal allocation tier aliases (dedicated -> guaranteed, spot -> allow_idle)
                let g1 = Args::try_parse_from([
                    "ml-exp",
                    "submit",
                    "run-ded",
                    "--allocation",
                    "dedicated",
                    "--",
                    "python",
                    "train.py",
                ])
                .unwrap();
                assert!(
                    matches!(g1.command, Command::Submit(s) if s.allocation.as_deref() == Some("guaranteed"))
                );
                let g2 = Args::try_parse_from([
                    "ml-exp",
                    "submit",
                    "run-spot",
                    "--allocation",
                    "spot",
                    "--",
                    "python",
                    "train.py",
                ])
                .unwrap();
                assert!(
                    matches!(g2.command, Command::Submit(s) if s.allocation.as_deref() == Some("allow_idle"))
                );

                // agent runpod & agent modal subcommands
                let rp = Args::try_parse_from([
                    "ml-exp", "agent", "runpod", "up", "--gpu", "H100", "--spot", "--once",
                ])
                .unwrap();
                assert!(matches!(
                    rp.command,
                    Command::Agent {
                        command: AgentCmd::Runpod {
                            command: AgentRunpodCmd::Up {
                                spot: true,
                                once: true,
                                ..
                            }
                        }
                    }
                ));
                let md = Args::try_parse_from([
                    "ml-exp",
                    "agent",
                    "modal",
                    "autoscale",
                    "--executors",
                    "modal-h100,modal-l40s",
                    "--volume",
                    "ml-exp-cache",
                ])
                .unwrap();
                assert!(matches!(
                    md.command,
                    Command::Agent {
                        command: AgentCmd::Modal {
                            command: AgentModalCmd::Autoscale { .. }
                        }
                    }
                ));

                // v0.32.0: compare --at-steps, list --wide / --no-truncate, results --glob,
                // attach-eval <run> -- ..., checkpoints <run> & run checkpoints <run>
                let cmp = Args::try_parse_from([
                    "ml-exp",
                    "compare",
                    "run-a,run-b",
                    "--at-steps",
                    "500,1000,2000",
                    "--metrics",
                    "val/loss",
                ])
                .unwrap();
                assert!(matches!(
                    cmp.command,
                    Command::Metrics { steps, keys, .. }
                        if steps == vec![500, 1000, 2000] && keys == vec!["val/loss"]
                ));

                let ls_wide =
                    Args::try_parse_from(["ml-exp", "list", "--no-truncate"]).unwrap();
                assert!(matches!(ls_wide.command, Command::List { wide: true, .. }));

                let res_glob = Args::try_parse_from([
                    "ml-exp",
                    "results",
                    "my-run",
                    "--glob",
                    "*eval_results.json",
                ])
                .unwrap();
                assert!(matches!(
                    res_glob.command,
                    Command::Results { globs, .. } if globs == vec!["*eval_results.json"]
                ));

                let ae = Args::try_parse_from([
                    "ml-exp",
                    "attach-eval",
                    "m8dec-s0",
                    "--gpus",
                    "1",
                    "--with-code",
                    "--",
                    "python",
                    "eval.py",
                ])
                .unwrap();
                assert!(matches!(
                    ae.command,
                    Command::AttachEval { run_pos: Some(r), gpus: 1, with_code: Some(_), .. }
                        if r == "m8dec-s0"
                ));

                let ck1 = Args::try_parse_from(["ml-exp", "checkpoints", "m8dec-s0"]).unwrap();
                assert!(matches!(
                    ck1.command,
                    Command::Checkpoints { run_pos: Some(r), .. } if r == "m8dec-s0"
                ));

                let ck2 =
                    Args::try_parse_from(["ml-exp", "run", "checkpoints", "m8dec-s0"]).unwrap();
                assert!(matches!(
                    ck2.command,
                    Command::Run {
                        command: Run::Checkpoints { run_pos: Some(r), .. }
                    } if r == "m8dec-s0"
                ));

                // v0.33.0 CLI simplification: clap invariant audit + unified flags & backwards-compatible legacy verbs
                Args::command().debug_assert();

                // 1. status --checkpoints & compare (primary) + metrics (alias) + eval (alias for attach-eval)
                let st_ck = Args::try_parse_from([
                    "ml-exp",
                    "status",
                    "m8dec-s0",
                    "--checkpoints",
                    "--checkpoint",
                    "checkpoint.0123",
                ])
                .unwrap();
                assert!(matches!(
                    st_ck.command,
                    Command::Status {
                        checkpoints: true,
                        checkpoint: Some(c),
                        ..
                    } if c == "checkpoint.0123"
                ));

                let met_alias =
                    Args::try_parse_from(["ml-exp", "metrics", "run-a,run-b", "-k", "val/loss"])
                        .unwrap();
                assert!(matches!(met_alias.command, Command::Metrics { .. }));

                let eval_alias = Args::try_parse_from([
                    "ml-exp",
                    "eval",
                    "m8dec-s0",
                    "--",
                    "python",
                    "eval.py",
                ])
                .unwrap();
                assert!(matches!(
                    eval_alias.command,
                    Command::AttachEval { run_pos: Some(r), .. } if r == "m8dec-s0"
                ));

                // 2. results --cat / --file / -l --collect
                let res_cat = Args::try_parse_from([
                    "ml-exp",
                    "results",
                    "my-run",
                    "--cat",
                    "eval_results.json",
                    "--no-limit",
                    "--collect",
                ])
                .unwrap();
                assert!(matches!(
                    res_cat.command,
                    Command::Results {
                        cat_file: Some(f),
                        no_limit: true,
                        collect: true,
                        ..
                    } if f == "eval_results.json"
                ));

                let res_ls =
                    Args::try_parse_from(["ml-exp", "results", "my-run", "-l", "--collect"])
                        .unwrap();
                assert!(matches!(
                    res_ls.command,
                    Command::Results {
                        list: true,
                        collect: true,
                        ..
                    }
                ));

                // 3. cancel --pause, purge --usage / --ls, resume --rescale / --reconcile / --checkpoint, update --changelog
                let can_pause = Args::try_parse_from([
                    "ml-exp",
                    "cancel",
                    "my-run",
                    "--pause",
                    "--timeout",
                    "3m",
                ])
                .unwrap();
                assert!(matches!(
                    can_pause.command,
                    Command::Cancel {
                        pause: true,
                        timeout: 180,
                        ..
                    }
                ));

                let purge_usage =
                    Args::try_parse_from(["ml-exp", "purge", "--usage", "-A", "--all"]).unwrap();
                assert!(matches!(
                    purge_usage.command,
                    Command::Purge {
                        usage: true,
                        all_projects: true,
                        all: true,
                        ..
                    }
                ));
                assert!(Args::try_parse_from(["ml-exp", "purge"]).is_err());
                let purge_unpin = Args::try_parse_from(["ml-exp", "purge", "--unpin"]).unwrap();
                assert!(matches!(
                    purge_unpin.command,
                    Command::Purge {
                        unpin: true,
                        ..
                    }
                ));
                let purge_inc_pin = Args::try_parse_from([
                    "ml-exp",
                    "purge",
                    "--terminal",
                    "--include-pinned",
                    "--force",
                ])
                .unwrap();
                assert!(matches!(
                    purge_inc_pin.command,
                    Command::Purge {
                        terminal: true,
                        include_pinned: true,
                        force: true,
                        ..
                    }
                ));

                let res_scale = Args::try_parse_from([
                    "ml-exp",
                    "resume",
                    "my-run",
                    "--gpus",
                    "4",
                    "--time",
                    "12h",
                    "--rescale",
                ])
                .unwrap();
                assert!(matches!(
                    res_scale.command,
                    Command::Resume {
                        gpus: Some(4),
                        rescale: true,
                        ..
                    }
                ));

                let res_rec =
                    Args::try_parse_from(["ml-exp", "resume", "my-run", "--reconcile"]).unwrap();
                assert!(matches!(
                    res_rec.command,
                    Command::Resume {
                        reconcile: true,
                        ..
                    }
                ));

                let upd_cl = Args::try_parse_from([
                    "ml-exp",
                    "update",
                    "--changelog",
                    "--since",
                    "0.30.0",
                ])
                .unwrap();
                assert!(matches!(
                    upd_cl.command,
                    Command::Update {
                        changelog: true,
                        since: Some(s),
                        ..
                    } if s == "0.30.0"
                ));

                // 4. Hidden legacy commands continue parsing 100% compatibly
                assert!(Args::try_parse_from(["ml-exp", "ps"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "active"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "show", "my-run"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "describe", "my-run"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "cat", "my-run", "out.json"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "state", "ls", "my-run"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "pause", "my-run"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "storage", "-A"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "retry", "my-run", "--gpus", "2"]).is_ok());
                assert!(
                    Args::try_parse_from(["ml-exp", "rescale", "my-run", "--gpus", "4"]).is_ok()
                );
                assert!(Args::try_parse_from(["ml-exp", "reconcile", "my-run"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "changelog", "-n", "2"]).is_ok());
                assert!(Args::try_parse_from(["ml-exp", "whatsnew"]).is_ok());

                // 5. v0.34.0: continuous W&B flags, tiered --wandb-mirror, hot --update-code & -o overrides,
                // --target-gpus / --auto-upscale, and logs --grep --all
                let res_hot = Args::try_parse_from([
                    "ml-exp",
                    "resume",
                    "350m-15b-s0",
                    "--gpus",
                    "4",
                    "--target-gpus",
                    "8",
                    "--auto-upscale",
                    "--update-code",
                    "-o",
                    "train.micro_batch_size=16",
                    "--env",
                    "TORCH_COMPILE=1",
                    "--new-wandb-run",
                    "--",
                    "python",
                    "train.py",
                ])
                .unwrap();
                assert!(matches!(
                    res_hot.command,
                    Command::Resume {
                        gpus: Some(4),
                        target_gpus: Some(8),
                        auto_upscale: true,
                        reupload_code: true,
                        new_wandb_run: true,
                        overrides,
                        env,
                        command,
                        ..
                    } if overrides == vec!["train.micro_batch_size=16"]
                        && env.len() == 1
                        && command == vec!["python", "train.py"]
                ));

                let resc_hot = Args::try_parse_from([
                    "ml-exp",
                    "rescale",
                    "350m-15b-s0",
                    "--update-code",
                    "--override",
                    "train.micro_batch_size=16",
                ])
                .unwrap();
                assert!(matches!(
                    resc_hot.command,
                    Command::Rescale {
                        reupload_code: true,
                        overrides,
                        ..
                    } if overrides == vec!["train.micro_batch_size=16"]
                ));

                let sub_v34 = Args::try_parse_from([
                    "ml-exp",
                    "submit",
                    "350m-15b-s0",
                    "--gpus",
                    "4",
                    "--target-gpus",
                    "8",
                    "--auto-upscale",
                    "--wandb-mirror",
                    "on-metric",
                    "--",
                    "python",
                    "train.py",
                ])
                .unwrap();
                assert!(matches!(
                    sub_v34.command,
                    Command::Submit(s)
                        if s.target_gpus == Some(8)
                            && s.auto_upscale
                            && s.wandb_mirror.as_deref() == Some("on_metric")
                ));

                let logs_all = Args::try_parse_from([
                    "ml-exp",
                    "logs",
                    "350m-15b-s0",
                    "--grep",
                    "val/loss",
                    "--all",
                ])
                .unwrap();
                assert!(matches!(
                    logs_all.command,
                    Command::Logs {
                        grep: Some(g),
                        all: true,
                        ..
                    } if g == "val/loss"
                ));
            })
            .unwrap()
            .join()
            .unwrap();
    }
}

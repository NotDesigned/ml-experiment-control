//! Arguments of commands that read Runs, and of purge and exec.
use super::*;

#[derive(clap::Args)]
pub(crate) struct ShowArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    #[command(flatten)]
    pub(crate) target: Target,
}

#[derive(clap::Args)]
pub(crate) struct LogsArgs {
    /// Read the exact Attempt bound to a verified Submission from run execute.
    #[arg(long, conflicts_with_all = ["state", "run", "run_pos"])]
    pub(crate) submission: Option<String>,
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    #[command(flatten)]
    pub(crate) target: Target,
    #[arg(long, default_value = "both", value_parser = ["both", "stdout", "stderr"])]
    pub(crate) stream: String,
    /// Omit stderr stream (shorthand for `--stream stdout`).
    #[arg(long)]
    pub(crate) no_stderr: bool,
    /// Read 1 to 10000 lines from the end or, with --head, the start. Use --all for the whole log.
    #[arg(long, short = 'n', visible_alias = "tail", default_value_t = 80)]
    pub(crate) lines: i64,
    /// Return the first N lines of the log buffer instead of tailing (`--head 15`, `--head -n 15`, or `--head`).
    #[arg(long, num_args = 0..=1, default_missing_value = "0")]
    pub(crate) head: Option<i64>,
    /// Emit a compact ~12-line digest (startup config + val milestones + recent perf + alerts).
    #[arg(long)]
    pub(crate) summary: bool,
    /// Disable automatic collapsing of repeated stderr / multi-rank warnings.
    #[arg(long)]
    pub(crate) raw: bool,
    /// Keep only lines containing this substring.
    #[arg(long)]
    pub(crate) grep: Option<String>,
    /// Scan the complete log across startup head, provider/archive logs, and live tail (returns all matches with `--grep`).
    #[arg(long, short = 'a', conflicts_with = "summary")]
    pub(crate) all: bool,
}

#[derive(clap::Args)]
pub(crate) struct MetricsArgs {
    /// Run name(s) (`RUN`, `A,B,C`, or `PROJECT/RUN`).
    #[arg(value_delimiter = ',')]
    pub(crate) runs_pos: Vec<String>,
    /// Optional `--run A,B,C` flag alias.
    #[arg(long = "run", value_delimiter = ',')]
    pub(crate) runs_flag: Vec<String>,
    /// Uses `ml-exp.toml` or saved project unless given.
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Metric key(s) to display, e.g. `--metrics val/loss,eval/passkey_acc_mean`.
    #[arg(long, short = 'k', visible_aliases = ["metric", "metrics"], value_delimiter = ',')]
    pub(crate) keys: Vec<String>,
    /// Milestone step(s) to align as a compact step-aligned comparison table, e.g. `--at-steps 500,1000,2000`.
    #[arg(
            long = "at-steps",
            visible_aliases = ["steps", "at-step"],
            value_delimiter = ','
        )]
    pub(crate) steps: Vec<i64>,
    /// Maximum step rows to print.
    #[arg(long, short = 'n', default_value_t = 40)]
    pub(crate) rows: usize,
    /// Maximum raw points fetched per Run.
    #[arg(long, default_value_t = 10000)]
    pub(crate) max_points: i64,
}

#[derive(clap::Args)]
pub(crate) struct ResultsArgs {
    /// Run name(s) (`RUN`, `A B`, `A,B`, or `PROJECT/RUN`).
    #[arg(value_delimiter = ',')]
    pub(crate) runs_pos: Vec<String>,
    /// Optional `--run` flag alias.
    #[arg(long, value_delimiter = ',')]
    pub(crate) run: Vec<String>,
    /// Optional Project override.
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Exact historical Attempt ID (e.g. attempt-001). Defaults to the current attempt.
    #[arg(long)]
    pub(crate) attempt: Option<String>,
    /// Destination directory (`./results/<run>` by default), `.tar` file if ending in `.tar`, or file path with `--cat`.
    #[arg(long, short = 'o', visible_aliases = ["out", "out-dir"])]
    pub(crate) output: Option<PathBuf>,
    /// Print compact one-line summary per Run (`<run>: N files OK`).
    #[arg(long, short = 'q')]
    pub(crate) quiet: bool,
    /// Accepted for backwards compatibility (server copy is now kept by default).
    #[arg(long, hide = true)]
    pub(crate) keep: bool,
    /// Explicitly release the server's archive copy after verification.
    #[arg(long)]
    pub(crate) purge_server: bool,
    /// Also pin backend `state/` indefinitely against TTL auto-purge.
    #[arg(long, conflicts_with = "collect")]
    pub(crate) keep_state: bool,
    /// Publish results/state an ended job could not upload, with a zero-GPU collector job.
    #[arg(long, conflicts_with = "purge_server")]
    pub(crate) collect: bool,
    /// Only download/extract result files matching glob pattern(s) (repeatable, e.g. `--glob '*eval_results.json'`).
    #[arg(long = "glob", visible_aliases = ["filter", "include"], conflicts_with = "purge_server")]
    pub(crate) globs: Vec<String>,
    /// List available files in `<RUN>`'s verified result archive without downloading or extracting.
    #[arg(long, short = 'l', visible_alias = "ls", conflicts_with_all = ["output", "purge_server"])]
    pub(crate) list: bool,
    /// Stream or save (`-o FILE`) a single file from `<RUN>`'s verified archive without unpacking.
    #[arg(
            long = "cat",
            visible_alias = "file",
            conflicts_with_all = ["purge_server", "globs", "list"]
        )]
    pub(crate) cat_file: Option<String>,
    /// Maximum bytes printed by `--cat` (`4194304` = 4 MiB by default; `0` = unlimited).
    #[arg(long, default_value_t = 4_194_304)]
    pub(crate) max_bytes: usize,
    /// Print complete `--cat` file with no byte limit (shorthand for `--max-bytes 0`).
    #[arg(long)]
    pub(crate) no_limit: bool,
    /// Maximum time to wait when `--collect` triggers zero-GPU collection before `--list`, `--cat`, or `--glob` (e.g. `3m`).
    #[arg(long, default_value = "3m", value_parser = ml_exp_client::submit::parse_timeout)]
    pub(crate) timeout: u64,
}

#[derive(clap::Args)]
pub(crate) struct CheckpointsArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    /// Optional `--run` flag alias.
    #[arg(long)]
    pub(crate) run: Option<String>,
    /// Uses `ml-exp.toml` or saved project unless given.
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Attempt identity (`attempt-001` or short numeric `1`; defaults to `<RUN>`'s current Attempt).
    #[arg(long, value_parser = parse_attempt_arg)]
    pub(crate) attempt: Option<String>,
    /// Inspect one exact checkpoint ID (`checkpoint.<sha256>`).
    #[arg(long)]
    pub(crate) checkpoint: Option<String>,
    /// Queue an OSS archive of the highest step on a terminal pre-scanner Slurm attempt.
    #[arg(long, requires = "attempt", conflicts_with = "checkpoint")]
    pub(crate) archive_final: bool,
}

#[derive(clap::Args)]
pub(crate) struct WaitArgs {
    /// Run(s) to wait on (`RUN`, `A,B`, or `PROJECT/RUN`).
    #[arg(required = true, value_delimiter = ',')]
    pub(crate) runs: Vec<String>,
    /// Uses `ml-exp.toml` or saved project unless given.
    #[arg(long)]
    pub(crate) project: Option<String>,
    #[arg(long, default_value = "terminal", help = ml_exp_client::wait::CONDITIONS)]
    pub(crate) until: String,
    /// Return as soon as ANY Run satisfies `--until` (default waits for all).
    #[arg(long)]
    pub(crate) any: bool,
    /// Maximum time to wait, e.g. `30m`, `2h`, `1800` (`0` waits indefinitely).
    #[arg(long, default_value = "30m", value_parser = ml_exp_client::submit::parse_timeout)]
    pub(crate) timeout: u64,
    /// Polling interval in seconds (minimum 2).
    #[arg(long, default_value_t = 10)]
    pub(crate) interval: u64,
    /// Tail log lines printed on early failure (`0` disables).
    #[arg(long, default_value_t = 40)]
    pub(crate) tail: i64,
}

#[derive(clap::Args)]
pub(crate) struct CatArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run: String,
    /// Relative file path inside results (omit to list available files).
    pub(crate) path: Option<String>,
    /// Uses `ml-exp.toml` or saved project unless given.
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Maximum bytes to print (`4194304` = 4 MiB by default; `0` = unlimited).
    #[arg(long, default_value_t = 4_194_304)]
    pub(crate) max_bytes: usize,
    /// Print the complete file with no byte limit (shorthand for `--max-bytes 0`).
    #[arg(long)]
    pub(crate) no_limit: bool,
    /// Stream the complete verified file directly to this local path without truncation.
    #[arg(long, short = 'o')]
    pub(crate) output: Option<PathBuf>,
    /// Expand collapsed cache directories (e.g. `cache/triton/*`) when listing files.
    #[arg(long)]
    pub(crate) all: bool,
}

#[derive(clap::Args)]
pub(crate) struct CancelArgs {
    /// Run(s) to cancel (`RUN`, `A,B`, or `PROJECT/RUN`). Required to prevent accidental kills.
    #[arg(value_delimiter = ',')]
    pub(crate) runs_pos: Vec<String>,
    /// Optional `--run` flag alias.
    #[arg(long, value_delimiter = ',')]
    pub(crate) run: Vec<String>,
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Pin `state/` (`keep_state = true`) and wait for clean stop so `<RUN>` can be resumed anytime with `ml-exp resume <RUN>`.
    #[arg(long, visible_alias = "keep-state")]
    pub(crate) pause: bool,
    /// Maximum time to wait for clean stop when `--pause` is set (e.g. `5m`, `300`).
    #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
    pub(crate) timeout: u64,
    /// Ask interactive confirmation before cancelling.
    #[arg(long)]
    pub(crate) confirm: bool,
    #[arg(long, hide = true)]
    pub(crate) yes: bool,
}

#[derive(clap::Args)]
pub(crate) struct PurgeArgs {
    /// Run(s) whose backend `state/` should be purged (`RUN` or `PROJECT/RUN`; optional when using `--usage` / `--failed` / `--cancelled` / `--terminal` / `--unpin`).
    #[arg(
            required_unless_present_any = ["failed", "cancelled", "terminal", "usage", "unpin"],
            value_delimiter = ','
        )]
    pub(crate) runs: Vec<String>,
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Scan across all Projects when batch-purging or inspecting `--usage`.
    #[arg(long, short = 'A')]
    pub(crate) all_projects: bool,
    #[arg(long)]
    pub(crate) attempt: Option<String>,
    /// Inspect backend workspace `state/` storage inventory across Runs and Attempts without deleting anything.
    #[arg(
            long,
            visible_aliases = ["list", "ls", "storage"],
            conflicts_with_all = ["failed", "cancelled", "terminal", "dry_run", "force", "runs", "unpin", "include_pinned"]
        )]
    pub(crate) usage: bool,
    /// Include already-`PURGED` Attempts when inspecting storage with `--usage`.
    #[arg(long, requires = "usage")]
    pub(crate) all: bool,
    /// Batch-select unpurged `FAILED` Runs (skips `keep_state` pinned checkpoints unless `--include-pinned`).
    #[arg(long, conflicts_with_all = ["runs", "attempt"])]
    pub(crate) failed: bool,
    /// Batch-select unpurged `CANCELLED` / `TIMEOUT` / `PREEMPTED` Runs (skips `keep_state` unless `--include-pinned`).
    #[arg(long, conflicts_with_all = ["runs", "attempt"])]
    pub(crate) cancelled: bool,
    /// Batch-select all unpurged terminal Runs (`FAILED`, `CANCELLED`, `TIMEOUT`, `PREEMPTED`, `SUCCEEDED`; skips `keep_state` unless `--include-pinned`).
    #[arg(long, conflicts_with_all = ["runs", "attempt"])]
    pub(crate) terminal: bool,
    /// Include `keep_state` pinned Runs in batch `--failed` / `--cancelled` / `--terminal` selection (still protects Runs mounted by an active Run).
    #[arg(long)]
    pub(crate) include_pinned: bool,
    /// Unpin `keep_state` (`keep_state = false`) on target `<RUN>...` or all pinned terminal Runs in scope so automatic archive-verified purge can reclaim them safely.
    #[arg(long)]
    pub(crate) unpin: bool,
    /// Only batch-select Runs ended at least this long ago (e.g. `1d`, `12h`, `30m`).
    #[arg(long, conflicts_with = "runs", value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) older_than: Option<u64>,
    /// Preview a batch without purging or unpinning. Explicit Run names are unsupported.
    #[arg(long, conflicts_with = "runs")]
    pub(crate) dry_run: bool,
    /// Allow purging an unfinished/preempted Attempt after its state has been synced.
    #[arg(long)]
    pub(crate) unfinished: bool,
    /// Force-discard unsynced/unarchived backend `state/` of an ended Run to urgently reclaim workspace storage (bypasses SYNC_REQUIRED / CHECKPOINT_NOT_ARCHIVED; still refuses running Runs and active mounts).
    #[arg(long, alias = "discard")]
    pub(crate) force: bool,
}

#[derive(clap::Args)]
pub(crate) struct ExecArgs {
    /// Target executor (defaults to `ml-exp.toml` or saved default executor).
    #[arg(long)]
    pub(crate) executor: Option<String>,
    /// Project used to resolve `--mount-run` names (defaults to `ml-exp.toml` or saved project).
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Mount existing Run(s)' `state/` read-only (`RUN`, `ALIAS=RUN`, or `PROJECT/RUN`; sets `./mounted_runs/<ALIAS>`, `/ml-exp/mounts/<ALIAS>`, `ML_EXP_MOUNT_<ALIAS>`, `MOUNTED_RUNS_JSON`).
    #[arg(
        long = "mount-run",
        visible_alias = "mount-state",
        value_delimiter = ','
    )]
    pub(crate) mount_runs: Vec<String>,
    /// Read-only dataset by name (repeatable): a shared dataset of the executor or, on PAI, a directory below `public/datasets/` in OSS, mounted at `/mnt/oss/<NAME>` (sets `ML_EXP_SHARED_<NAME>`, `SHARED_DATASETS_JSON`).
    #[arg(long = "shared-data", value_name = "NAME")]
    pub(crate) shared_data: Vec<String>,
    /// Optional local script file to upload inline (up to 512 KiB) and run (`$ML_EXP_SCRIPT`).
    /// For PAI DLC, ml-exp limits the full shell-quoted UserCommand to 32 KiB,
    /// including the launcher, compressed or plain script, environment and code delivery metadata.
    #[arg(long)]
    pub(crate) script: Option<PathBuf>,
    /// Incrementally bundle & deliver local workspace code (`--with-code` or `--with-code <DIR>`; sets `SOURCE_DIR` & `PYTHONPATH` so 0-GPU X-Ray scripts can `import src...` directly).
    #[arg(
            long = "with-code",
            visible_alias = "code",
            num_args = 0..=1,
            default_missing_value = "."
        )]
    pub(crate) with_code: Option<PathBuf>,
    /// Extra path/glob pattern(s) excluded when packing `--with-code` (also honors `.mlexpignore` and `exclude = [...]` in `ml-exp.toml`).
    #[arg(long = "exclude")]
    pub(crate) exclude: Vec<String>,
    /// Optional GPU count for ephemeral diagnostic execution (default 0; Slurm executors run on the login node and accept only 0).
    #[arg(long, default_value_t = 0)]
    pub(crate) gpus: u32,
    /// CPU count for the zero-GPU diagnostic container/task (default 4).
    #[arg(long, default_value_t = 4)]
    pub(crate) cpus: u32,
    /// Memory in GB for the zero-GPU diagnostic container/task (default 8).
    #[arg(long, default_value_t = 8)]
    pub(crate) memory: u32,
    /// Maximum runtime, e.g. `5m`, `15m` (default `10m`).
    #[arg(long, default_value = "10m", value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) time: u64,
    /// Optional pinned container image URI override (`repo@sha256:...`; defaults to mounted run's image).
    #[arg(long)]
    pub(crate) image: Option<String>,
    /// Environment variable (`KEY=VALUE`, repeatable).
    #[arg(long, value_parser = ml_exp_client::submit::parse_env)]
    pub(crate) env: Vec<(String, String)>,
    /// Return immediately with `exec_id` without waiting/streaming logs.
    #[arg(long)]
    pub(crate) detach: bool,
    /// Stop the PAI exec job with this `exec_id` instead of starting one.
    #[arg(long, value_name = "EXEC_ID", conflicts_with_all = ["script", "command", "detach"])]
    pub(crate) cancel: Option<String>,
    /// Command to run after `--`.
    #[arg(last = true)]
    pub(crate) command: Vec<String>,
}

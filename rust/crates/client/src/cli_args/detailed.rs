//! The detailed `run` subcommands.
use super::*;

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
    Status(RunStatusArgs),
    /// Read bounded logs from the bound Attempt.
    Logs(RunLogsArgs),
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
    Metrics(RunMetricsArgs),
}

#[derive(clap::Args)]
pub(crate) struct RunStatusArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    #[command(flatten)]
    pub(crate) target: Target,
    #[arg(long)]
    pub(crate) details: bool,
    /// Observe the same Attempt without submitting or restarting it.
    #[arg(long)]
    pub(crate) watch: bool,
    /// Observation budget; an in-flight HTTP read keeps its own timeout.
    #[arg(long, default_value_t = 1800.0)]
    pub(crate) seconds: f64,
    #[arg(skip)]
    pub(crate) concise: bool,
    #[arg(skip)]
    pub(crate) verbose_json: bool,
    #[arg(long)]
    pub(crate) spec: bool,
}

#[derive(clap::Args)]
pub(crate) struct RunLogsArgs {
    /// Read the exact Attempt bound to a verified Submission from run execute.
    #[arg(long, conflicts_with_all = ["state", "run", "run_pos"])]
    pub(crate) submission: Option<String>,
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    #[command(flatten)]
    pub(crate) target: Target,
    #[arg(long, default_value = "both", value_parser = ["both", "stdout", "stderr"])]
    pub(crate) stream: String,
    #[arg(long, short = 'n', visible_alias = "tail", default_value_t = 80)]
    pub(crate) lines: i64,
    /// Return the first N lines instead of tailing.
    #[arg(long)]
    pub(crate) head: bool,
    /// Compact ~12-line digest (startup + milestones + perf + alerts).
    #[arg(long)]
    pub(crate) summary: bool,
    /// Disable stderr duplicate warning collapsing.
    #[arg(long)]
    pub(crate) raw: bool,
    /// Keep only lines containing this substring.
    #[arg(long)]
    pub(crate) grep: Option<String>,
    /// Scan the complete log across startup head, provider/archive logs, and live tail.
    #[arg(long, short = 'a', conflicts_with = "summary")]
    pub(crate) all: bool,
}

#[derive(clap::Args)]
pub(crate) struct RunMetricsArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    #[command(flatten)]
    pub(crate) target: Target,
    /// Show grouped primary curves and scores, with latest, best and final by step.
    #[arg(long)]
    pub(crate) overview: bool,
    /// Include diagnostic and detail series in the overview.
    #[arg(long, requires = "overview")]
    pub(crate) details: bool,
    /// Exact final checkpoint, never inferred from the last received score.
    #[arg(long, requires = "overview")]
    pub(crate) final_step: Option<u64>,
    #[arg(long, default_value_t = 2000)]
    pub(crate) max_points: i64,
    #[arg(long = "name")]
    pub(crate) names: Vec<String>,
}

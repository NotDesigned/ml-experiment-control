//! Arguments of resume, backend, update and data.
use super::*;

#[derive(clap::Args)]
pub(crate) struct ResumeArgs {
    /// Run name (`RUN` or `PROJECT/RUN`).
    pub(crate) run_pos: Option<String>,
    /// Optional `--run` flag alias.
    #[arg(long)]
    pub(crate) run: Option<String>,
    #[arg(long)]
    pub(crate) project: Option<String>,
    /// Explicit checkpoint ID to resume from (`ml-exp status <RUN> --checkpoints`).
    #[arg(long)]
    pub(crate) checkpoint: Option<String>,
    /// Optional target executor for cross-executor checkpoint resume (e.g. `pai-h200` -> `runpod-h100` or `local-5090`).
    #[arg(long)]
    pub(crate) executor: Option<String>,
    /// Optional target runtime ID or prebuilt alias when switching executors.
    #[arg(long)]
    pub(crate) runtime: Option<String>,
    /// Optional new GPU/TPU/NPU count (live-rescales if `<RUN>` is currently active).
    #[arg(long, visible_aliases = ["npus", "tpus"])]
    pub(crate) gpus: Option<u32>,
    /// Optional new CPU count when continuing with new resources.
    #[arg(long)]
    pub(crate) cpus: Option<u32>,
    /// Optional new memory in GB when continuing with new resources.
    #[arg(long)]
    pub(crate) memory: Option<u32>,
    /// Optional new walltime (e.g. `12h`, `24h`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) time: Option<u64>,
    /// Optional new scheduling tier (`auto`, `dedicated`/`guaranteed`, `spot`/`preemptible`/`allow_idle`, `spot-only`/`idle_only`).
    #[arg(long, value_parser = parse_allocation_tier)]
    pub(crate) allocation: Option<String>,
    /// Optional queue priority (`1..=9`, default `5`; higher jumps ahead in queue).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=9))]
    pub(crate) priority: Option<u8>,
    /// Optional minimum GPU floor for elastic step-down.
    #[arg(long)]
    pub(crate) min_gpus: Option<u32>,
    /// Optional queue wait before stepping down toward `--min-gpus` (e.g. `5m`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) queue_timeout: Option<u64>,
    /// Optional automatic preemption retry count (`0..=20`).
    #[arg(long)]
    pub(crate) retry_on_preempt: Option<u32>,
    /// Optional automatic walltime/drain/stall continuation count under the same Run ID (`0..=50`).
    #[arg(long)]
    pub(crate) max_continuations: Option<u32>,
    /// Optional pre-expiry `SIGUSR1` drain lead time (e.g. `4m`, `10s..=1h`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) drain_grace: Option<u64>,
    /// Optional training stall watchdog timeout (e.g. `20m`, `1m..=24h`).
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
    /// Target whole-node GPU count for automatic cluster upscale once contiguous capacity opens (e.g. `--target-gpus 8`).
    #[arg(long)]
    pub(crate) target_gpus: Option<u32>,
    /// Auto-upscale to the executor's full-node GPU count once a whole node frees up and a fresh checkpoint lands.
    #[arg(long)]
    pub(crate) auto_upscale: bool,
    /// Explicitly fork a new W&B Run instead of continuing the parent Run's W&B curve.
    #[arg(long)]
    pub(crate) new_wandb_run: bool,
    /// Explicit Run name when overriding shape/priority/code.
    #[arg(long)]
    pub(crate) new_run: Option<String>,
    /// Explicitly cancel an active `<RUN>`, wait for stop, and dispatch continuation with overrides.
    #[arg(long, conflicts_with = "reconcile")]
    pub(crate) rescale: bool,
    /// Reconcile an uncertain (`RECONCILE_REQUIRED`) Run against its scheduler ledger instead of dispatching.
    #[arg(long, conflicts_with = "rescale")]
    pub(crate) reconcile: bool,
    /// Maximum time to wait for an active Run to stop when live-rescaling (e.g. `5m`, `300`).
    #[arg(long, default_value = "5m", value_parser = ml_exp_client::submit::parse_timeout)]
    pub(crate) timeout: u64,
    /// Follow the resumed job until completion (async return by default).
    #[arg(long, short = 'w')]
    pub(crate) wait: bool,
    /// Ask interactive confirmation before resuming or live-rescaling.
    #[arg(long)]
    pub(crate) confirm: bool,
    #[arg(long, hide = true)]
    pub(crate) yes: bool,
    #[arg(long, hide = true)]
    pub(crate) detach: bool,
    /// Optional complete command replacement after `--`.
    #[arg(last = true)]
    pub(crate) command: Vec<String>,
}

#[derive(clap::Args)]
pub(crate) struct BackendArgs {
    /// Zero, one, or multiple executor names (e.g. `ml-exp backend --refresh pai-h200 wyd-h200 wyd-h100 wyd-l40s`).
    pub(crate) executors: Vec<String>,
    #[arg(long)]
    pub(crate) refresh: bool,
    /// Per-backend query timeout (e.g. `3s`, `5s`; defaults to `backend_timeout` in `ml-exp.toml` or 30s for refresh and 5s for cached reads).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time)]
    pub(crate) timeout: Option<u64>,
    /// Include idle offline agents and executors hidden by the operator or ml-exp.toml.
    #[arg(long)]
    pub(crate) all: bool,
}

#[derive(clap::Args)]
pub(crate) struct UpdateArgs {
    /// Exact native version; omitted selects the latest stable native release.
    #[arg(long)]
    pub(crate) version: Option<String>,
    /// Check whether a newer release exists without replacing the binary.
    #[arg(long, conflicts_with = "changelog")]
    pub(crate) check: bool,
    /// Show offline release notes embedded in `ml-exp` instead of updating.
    #[arg(long, visible_alias = "whatsnew")]
    pub(crate) changelog: bool,
    /// Show embedded release notes strictly newer than this version (implies `--changelog`).
    #[arg(long, conflicts_with = "check")]
    pub(crate) since: Option<String>,
}

#[derive(clap::Args)]
pub(crate) struct ChangelogArgs {
    /// Show release notes for one exact version (e.g. `0.23.0` or `v0.23.0`).
    #[arg(long, conflicts_with_all = ["since", "all"])]
    pub(crate) version: Option<String>,
    /// Show all release notes strictly newer than this version (e.g. `0.22.0`).
    #[arg(long, conflicts_with = "all")]
    pub(crate) since: Option<String>,
    /// Number of most recent releases to show when neither `--version`, `--since`, nor `--all` is given.
    #[arg(short = 'n', long, default_value_t = 3)]
    pub(crate) limit: usize,
    /// Show the complete embedded changelog history.
    #[arg(long)]
    pub(crate) all: bool,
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

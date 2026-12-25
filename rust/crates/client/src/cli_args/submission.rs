//! Arguments of submit, and the plan of each `run` subcommand.
use super::*;

impl Run {
    pub(crate) fn target(&self) -> Option<&Target> {
        match self {
            Self::Status(RunStatusArgs { target, .. })
            | Self::Logs(RunLogsArgs {
                target,
                submission: None,
                ..
            })
            | Self::Diagnose { target, .. }
            | Self::AppendDerived { target, .. }
            | Self::RebuildWandb { target, .. }
            | Self::Metrics(RunMetricsArgs { target, .. }) => Some(target),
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
            | Self::Logs(RunLogsArgs {
                submission: Some(submission),
                ..
            }) => submissions::Command::Show { submission },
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
    /// PAI only: target whole-node GPU count for automatic cluster upscale once contiguous capacity opens (e.g. `--target-gpus 8`).
    #[arg(long)]
    pub(crate) target_gpus: Option<u32>,
    /// PAI only: auto-upscale to the executor's full-node GPU count (e.g. 8 GPUs) once a whole node frees up and a fresh checkpoint lands.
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
    /// Read-only shared dataset by name (repeatable, linked at `./data/NAME`): one that `ml-exp data ls --shared` lists for the executor. On PAI that includes the OSS directories below `public/datasets/`, mounted without a copy.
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
    /// Extra path/glob pattern(s) excluded when packing the local code archive. A name matches at every depth; `/data` matches only the top level (repeatable; also reads `.mlexpignore` and `exclude = [...]` in `ml-exp.toml`).
    #[arg(long = "exclude")]
    pub(crate) exclude: Vec<String>,
    /// Declare that this Run writes no checkpoints (e.g. eval/benchmark/diagnostic jobs) when server enforces checkpoint management.
    #[arg(long, conflicts_with_all = ["keep_state", "checkpoint_glob"])]
    pub(crate) no_checkpoints: bool,
    /// Authorize the bounded [periodic_eval] plan in ml-exp.toml for each submitted Run.
    #[arg(long, conflicts_with = "no_checkpoints")]
    pub(crate) periodic_eval: bool,
    /// PAI only: automatically retry in-place up to N times (`0..=20`) when preempted/evicted.
    #[arg(long)]
    pub(crate) retry_on_preempt: Option<u32>,
    /// PAI only: automatically continue under the SAME Run ID up to N times (`0..=50`) on walltime expiry, clean drain (`exit 99`/`SIGUSR1`), or stall watchdog.
    #[arg(long)]
    pub(crate) max_continuations: Option<u32>,
    /// PAI only: desired total training time across walltime continuations (e.g. `--total-time 72h --time 24h` auto-sets `--max-continuations 2`).
    #[arg(long, value_parser = ml_exp_client::submit::parse_time, conflicts_with = "max_continuations")]
    pub(crate) total_time: Option<u64>,
    /// Send `SIGUSR1` to the training processes that handle it this long before `--time` expiry for clean checkpoint + `exit 99` (e.g. `4m`, `10s..=1h`).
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
    /// Explicit Run name (compatible with `--run NAME` / `--name NAME`; positional `ml-exp submit NAME` also works).
    #[arg(long, visible_alias = "name")]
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
    /// Optional experiment JSON file. CLI options come before it, and it comes before `ml-exp.toml`.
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

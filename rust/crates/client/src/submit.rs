//! The common case in one command: pack the source, confirm once, prepare and submit.
//! Every step is an existing operation. The identity comes from the inputs, so the
//! same command finds the same Submission again and never sends a second job.
use crate::{
    Client, Error, dockerfile, observation, preparations, presentation, read, runtime, sources,
    submissions,
};
use ml_exp_core::{canonical, cloud::build, identity, preparation};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

mod archived;
mod capacity;
mod continuing;
mod delivery;
mod lookup;
mod naming;
mod option_checks;
mod options;
mod planning;
mod preflight;
mod resume_check;
mod retrying;
mod running;
mod saved;
mod sending;
use archived::run_with_archive;
use capacity::{
    evaluate_preflight_resume, preflight_capacity_warnings, run_executor_from_doc,
    shared_storage_warnings, validate_environment, validate_executor_inputs,
    validate_saved_executor_inputs, validate_saved_glob,
};
pub use continuing::{continue_with_overrides, pause, rescale, resume_with_overrides};
#[cfg(test)]
use delivery::format_archive_publish_progress;
use delivery::{
    Delivery, arm_auto_submit, deliver, prepared, publish, read_dockerfile, retried,
    saved_environment,
};
#[cfg(test)]
use lookup::cancellable_preparation;
use lookup::describe_dispatch;
pub use lookup::{
    cancel_named, failure, normalize_attempt_id, report_any, result_submission, split_project_run,
    sync_run_directory,
};
use naming::frozen;
pub use naming::{
    Identity, PATH_PREPEND_ENV, choose, identify, identify_prebuilt, resolve, resources,
    select_prebuilt_runtime,
};
use option_checks::{
    check_command, check_continued_options, check_shared_datasets, check_unattended_options,
    mounted_runs, resume_options,
};
pub use options::spec;
use planning::{
    BuildView, building, gpu_hours, latest_for, may_build_again, may_exist, request, show,
    show_build, slug, stage, stopped, unsent,
};
pub use planning::{apply_path_prepend, new_lines, plan, summary};
use preflight::login_shell_resets_path;
pub use preflight::{preflight_with_seeds, run_seeds};
#[cfg(test)]
use resume_check::check_mount_backend;
pub use resume_check::preflight;
use resume_check::{preflight_resume_check, resume_run};
pub use retrying::{RetryOverrides, cancel, retry};
use running::{backfill_hint, executor_offline_reason, gpu_limit, resolve_dynamic_spec};
pub use running::{periodic_plan, report, run};
#[cfg(test)]
use saved::RUNS;
pub(crate) use saved::instructions;
pub use saved::{
    Hooks, Latest, Plan, base_image, latest, parse_data, parse_env, parse_time, parse_timeout,
    parse_tracking, remembered_project, run_directory,
};
use saved::{LATEST, records_root, remember, run_records, sent};
#[cfg(test)]
use sending::idle_note;
pub use sending::{batch_outcomes, job_state};
use sending::{
    describe, dispatch, finished, observe, outcome, over, refreshed, reporting, send, unlearned,
    watch,
};

const DOCKERFILE_LIMIT: u64 = 256 * 1024;
const REASON: &str = "ml-exp submit";
/// Build progress is read on every poll, and the build is driven on every Nth.
const ADVANCE_EVERY: u32 = 6;
/// Failed reads in a row before watching stops. The job is not affected.
const READ_FAILURES: u32 = 10;

#[derive(Clone, Default)]
pub struct Spec {
    pub project: String,
    pub executor: String,
    pub directory: PathBuf,
    pub dockerfile: String,
    pub runtime: Option<String>,
    pub command: Vec<String>,
    pub gpus: u32,
    pub cpus: Option<u32>,
    pub memory_gb: Option<u32>,
    pub walltime_seconds: u64,
    pub seed: i64,
    pub run_id: Option<String>,
    pub data: Vec<(String, String)>,
    pub shared_datasets: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub path_prepend: Vec<String>,
    pub exclude: Vec<String>,
    /// Further Run fields from a configuration file, such as `metrics_schema`.
    pub extra: Map<String, Value>,
    pub max_gpu_hours: Option<f64>,
    pub reason: Option<String>,
    /// True when `scheduling.allocation` came only from `ml-exp.toml` rather than CLI/`--file`.
    pub allocation_from_config: bool,
    /// Further fields of `extra` that came only from `ml-exp.toml`.
    pub from_config: Vec<&'static str>,
}

/// Which tracking destinations `submit --tracking` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tracking {
    pub mlflow: bool,
    pub wandb: bool,
}

/// Checkpoint scanning and archiving come from the same configuration layer.
/// State retention stays independent so an opt-out cannot silently remove a pin.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointSettings {
    pub disabled: Option<bool>,
    pub glob: Option<String>,
    pub archive: Option<String>,
}

impl CheckpointSettings {
    pub fn overlay(self, higher: Self) -> Self {
        if higher.disabled == Some(true) {
            // Keep conflicting fields supplied together for spec validation.
            return higher;
        }
        Self {
            disabled: higher.disabled.or(self.disabled),
            glob: higher.glob.or(self.glob),
            archive: higher.archive.or(self.archive),
        }
    }
}

/// What the command line gave. Anything it leaves out can come from a file or the
/// saved settings, and the command line wins.
#[derive(Default)]
pub struct Options {
    pub project: Option<String>,
    pub executor: Option<String>,
    pub directory: PathBuf,
    pub dockerfile: Option<String>,
    pub runtime: Option<String>,
    pub command: Vec<String>,
    pub gpus: Option<u32>,
    pub cpus: Option<u32>,
    pub memory_gb: Option<u32>,
    pub walltime_seconds: Option<u64>,
    pub seed: Option<i64>,
    pub run_id: Option<String>,
    pub data: Vec<(String, String)>,
    pub shared_datasets: Vec<String>,
    pub env: Vec<(String, String)>,
    pub path_prepend: Vec<String>,
    /// `--allocation`, as a name clap has already checked.
    pub allocation: Option<String>,
    /// True when `allocation` was inherited from `ml-exp.toml` rather than explicit CLI `--allocation`.
    pub allocation_from_config: bool,
    /// The same for `max_continuations` and `target_gpus`, by name.
    pub from_config: Vec<&'static str>,
    /// Optional PAI job priority (`1..=9`, default `5`).
    pub priority: Option<u8>,
    pub tracking: Option<Tracking>,
    pub mlflow_experiment: Option<String>,
    pub wandb_project: Option<String>,
    pub wandb_mirror: Option<String>,
    pub wandb_resume_from: Option<String>,
    pub new_wandb_run: bool,
    pub keep_state: bool,
    pub auto_purge_state_on_success: bool,
    pub checkpoint_defaults: CheckpointSettings,
    pub checkpoints: CheckpointSettings,
    pub exclude: Vec<String>,
    pub retry_on_preempt: Option<u32>,
    pub max_continuations: Option<u32>,
    pub drain_grace_seconds: Option<u64>,
    pub stall_timeout_seconds: Option<u64>,
    pub resume_from: Option<String>,
    pub mount_runs: Vec<String>,
    pub torchrun: bool,
    pub min_gpus: Option<u32>,
    pub fallback_timeout_seconds: Option<u64>,
    pub target_gpus: Option<u32>,
    pub auto_upscale: bool,
    pub group: Option<String>,
}

/// The experiment file `run start` reads, with everything `submit` derives optional.
/// A fixed source or Runtime is refused: `submit` always packs the directory.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(default)]
    runtime: FileRuntime,
    #[serde(default)]
    run: FileRun,
    #[serde(default)]
    approval: FileApproval,
}
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileRuntime {
    dockerfile: Option<String>,
}
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileApproval {
    max_gpu_hours: Option<f64>,
    reason: Option<String>,
}
#[derive(Default, Deserialize)]
struct FileRun {
    checkpoint_glob: Option<String>,
    checkpoint_archive: Option<String>,
    no_checkpoints: Option<bool>,
    executor: Option<String>,
    command: Option<Vec<String>>,
    #[serde(default)]
    resources: FileResources,
    walltime_seconds: Option<u64>,
    seed: Option<i64>,
    run_id: Option<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    data: Vec<FileData>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileResources {
    gpus: Option<u32>,
    cpus: Option<u32>,
    memory_gb: Option<u32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileData {
    name: String,
    asset_id: String,
}

#[cfg(test)]
mod tests;

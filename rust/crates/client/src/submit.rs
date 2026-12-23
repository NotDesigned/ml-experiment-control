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

/// Merge the command line, an optional experiment file and the saved settings.
pub fn spec(
    options: Options,
    file: Option<&[u8]>,
    saved_project: Option<&str>,
    saved_executor: Option<&str>,
) -> Result<Spec, Error> {
    let file: File = match file {
        Some(bytes) => {
            let value = ml_exp_core::json::mapping(bytes)
                .map_err(|_| Error::Submit("the experiment file is not a JSON object".into()))?;
            serde_json::from_value(Value::Object(value)).map_err(|error| {
                Error::Submit(format!(
                    "the experiment file is not usable: {error}. \
                     `submit` derives the request ID, source and base image itself; \
                     use `ml-exp run start` to fix them"
                ))
            })?
        }
        None => File::default(),
    };
    if file.run.extra.contains_key("runtime_id") {
        return Err(Error::Submit(
            "run.runtime_id is not used by `submit`, which builds from the directory; \
             use `ml-exp run start` to reuse a Runtime"
                .into(),
        ));
    }
    if file.run.extra.contains_key("code_source_id") {
        return Err(Error::Submit(
            "run.code_source_id is not used by `submit`, which packs the directory; \
             use `ml-exp run start` to fix one"
                .into(),
        ));
    }
    let needed = |what: &str| Error::Submit(format!("nothing says {what}"));
    let mut data: Vec<(String, String)> = file
        .run
        .data
        .into_iter()
        .map(|input| (input.name, input.asset_id))
        .collect();
    data.retain(|(name, _)| !options.data.iter().any(|(given, _)| given == name));
    data.extend(options.data);
    let mut env = file.run.env;
    env.extend(options.env);
    let command = if options.command.is_empty() {
        file.run.command.unwrap_or_default()
    } else {
        options.command
    };
    if command.is_empty() {
        return Err(needed("what to run: put the command after `--`"));
    }
    // Into the Run fields the identity already covers, the same as the file's spelling.
    // Left out, the identity is what it always was, so a repeat still finds its old job.
    let file_has_scheduling = file.run.extra.contains_key("scheduling");
    let mut extra = file.run.extra;
    if let Some(allocation) = options.allocation {
        extra
            .entry("scheduling")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.scheduling in the file is not an object".into()))?
            .insert("allocation".into(), json!(allocation));
    }
    if let Some(priority) = options.priority {
        if !(1..=9).contains(&priority) {
            return Err(Error::Submit("--priority must be between 1 and 9".into()));
        }
        extra
            .entry("scheduling")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.scheduling in the file is not an object".into()))?
            .insert("priority".into(), json!(priority));
    }
    if options.mlflow_experiment.is_some() && options.tracking.is_some_and(|t| !t.mlflow) {
        return Err(Error::Submit(
            "--mlflow-experiment cannot be used when --tracking excludes mlflow".into(),
        ));
    }
    if options.wandb_project.is_some() && options.tracking.is_some_and(|t| !t.wandb) {
        return Err(Error::Submit(
            "--wandb-project cannot be used when --tracking excludes wandb".into(),
        ));
    }
    if options.wandb_resume_from.is_some() && options.tracking.is_some_and(|t| !t.wandb) {
        return Err(Error::Submit(
            "--wandb-resume-from / --lineage cannot be used when --tracking excludes wandb".into(),
        ));
    }
    if options.wandb_mirror.as_deref().is_some_and(|m| {
        !m.eq_ignore_ascii_case("off")
            && !m.eq_ignore_ascii_case("none")
            && !m.eq_ignore_ascii_case("false")
    }) && options.tracking.is_some_and(|t| !t.wandb)
    {
        return Err(Error::Submit(
            "--wandb-mirror cannot enable W&B mirroring when --tracking excludes wandb".into(),
        ));
    }
    if let Some(tracking) = options.tracking {
        extra
            .entry("mlflow")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.mlflow in the file is not an object".into()))?
            .insert("enabled".into(), json!(tracking.mlflow));
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("enabled".into(), json!(tracking.wandb));
    }
    if let Some(experiment) = options.mlflow_experiment {
        ml_exp_core::tracking::MlflowOptions::from_value(&json!({"experiment": &experiment}))
            .map_err(|_| {
                Error::Submit(
                    "--mlflow-experiment must be a non-empty name up to 250 characters without surrounding spaces or control characters".into(),
                )
            })?;
        extra
            .entry("mlflow")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.mlflow in the file is not an object".into()))?
            .insert("experiment".into(), json!(experiment));
    }
    if let Some(project) = options.wandb_project {
        ml_exp_core::tracking::WandbOptions::from_value(&json!({"project": &project})).map_err(
            |_| {
                Error::Submit(
                    "--wandb-project must start with a letter or digit and use only ASCII letters, digits, `_`, `.` or `-` (up to 128 characters)".into(),
                )
            },
        )?;
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("project".into(), json!(project));
    }
    if let Some(resume_run) = options.wandb_resume_from {
        if options.new_wandb_run {
            return Err(Error::Submit(
                "--new-wandb-run cannot be combined with --wandb-resume-from".into(),
            ));
        }
        ml_exp_core::tracking::WandbOptions::from_value(&json!({"resume_from": &resume_run}))
            .map_err(|_| {
                Error::Submit(
                    "--wandb-resume-from / --lineage must be a valid Run ID in the same Project"
                        .into(),
                )
            })?;
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("resume_from".into(), json!(resume_run));
    }
    if let Some(raw_mirror) = options.wandb_mirror {
        let norm = ml_exp_core::tracking::parse_wandb_mirror(&raw_mirror).ok_or_else(|| {
            Error::Submit("--wandb-mirror must be `off`, `on_metric`, or `always`".into())
        })?;
        let wb = extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?;
        if norm == "off" {
            wb.insert("enabled".into(), json!(false));
        }
        wb.insert("mirror".into(), json!(norm));
    }
    if options.new_wandb_run {
        extra
            .entry("wandb")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| Error::Submit("run.wandb in the file is not an object".into()))?
            .insert("new_run".into(), json!(true));
    }
    let checkpoints = options
        .checkpoint_defaults
        .overlay(CheckpointSettings {
            disabled: file.run.no_checkpoints,
            glob: file.run.checkpoint_glob,
            archive: file.run.checkpoint_archive,
        })
        .overlay(options.checkpoints);
    let disabled = checkpoints.disabled == Some(true);
    if disabled
        && (options.keep_state
            || extra.get("keep_state") == Some(&Value::Bool(true))
            || checkpoints.glob.is_some())
    {
        return Err(Error::Submit(
            "--no-checkpoints cannot be combined with --keep-state or --checkpoint-glob".into(),
        ));
    }
    if options.keep_state {
        if options.auto_purge_state_on_success {
            return Err(Error::Submit(
                "--keep-state cannot be combined with --auto-purge-state".into(),
            ));
        }
        extra.insert("keep_state".into(), json!(true));
    }
    if options.auto_purge_state_on_success {
        extra.insert("auto_purge_state_on_success".into(), json!(true));
    }
    if disabled || file.run.no_checkpoints.is_some() {
        extra.insert("no_checkpoints".into(), json!(disabled));
    }
    if let Some(mode_raw) = checkpoints.archive {
        let trimmed = mode_raw.trim();
        if !trimmed.is_empty() {
            let mode = ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::parse_flexible(trimmed)
                .ok_or_else(|| {
                    Error::Submit(
                        "--checkpoint-archive must be `all`, `final`, or `off`".into(),
                    )
                })?;
            if disabled
                && matches!(
                    mode,
                    ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::All
                        | ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::Final
                )
            {
                return Err(Error::Submit(
                    "--no-checkpoints cannot be combined with --checkpoint-archive all|final"
                        .into(),
                ));
            }
            extra.insert("checkpoint_archive".into(), json!(mode));
        }
    }
    if let Some(glob) = checkpoints.glob {
        let trimmed = glob.trim();
        if !trimmed.is_empty() {
            ml_exp_core::checkpoints::validate_glob(trimmed).map_err(|_| {
                Error::Submit(
                    "--checkpoint-glob must be a safe $STATE_DIR-relative pattern (e.g. work/train/checkpoints/step_*.pt)".into(),
                )
            })?;
            extra.insert("checkpoint_glob".into(), json!(trimmed));
        }
    }
    if let Some(retries) = options.retry_on_preempt {
        if retries > 20 {
            return Err(Error::Submit(
                "--retry-on-preempt must be between 0 and 20".into(),
            ));
        }
        if retries > 0 {
            extra.insert("retry_on_preempt".into(), json!(retries));
        }
    }
    if let Some(conts) = options.max_continuations {
        if conts > 50 {
            return Err(Error::Submit(
                "--max-continuations must be between 0 and 50".into(),
            ));
        }
        if conts > 0 {
            extra.insert("max_continuations".into(), json!(conts));
        }
    }
    if let Some(drain) = options.drain_grace_seconds {
        if !(10..=3600).contains(&drain) {
            return Err(Error::Submit(
                "--drain-grace must be between 10s and 1h (e.g. 4m)".into(),
            ));
        }
        extra.insert("drain_grace_seconds".into(), json!(drain));
    }
    if let Some(stall) = options.stall_timeout_seconds {
        if !(60..=86400).contains(&stall) {
            return Err(Error::Submit(
                "--stall-timeout must be between 1m and 24h (e.g. 20m)".into(),
            ));
        }
        extra.insert("stall_timeout_seconds".into(), json!(stall));
    }
    if let Some(resume_raw) = options.resume_from {
        let trimmed = resume_raw.trim();
        if trimmed.is_empty() {
            return Err(Error::Submit(
                "--resume-from requires RUN or RUN:CHECKPOINT".into(),
            ));
        }
        if let Some(fork_target) = trimmed.strip_prefix("state:") {
            let (run_part, maybe_att) = match fork_target.split_once(':') {
                Some((rp, att_part)) => (rp.trim(), Some(att_part.trim())),
                None => (fork_target.trim(), None),
            };
            let (fork_proj, r) = split_project_run(None, run_part)
                .map_err(|_| Error::Submit("--fork-state RUN is invalid".into()))?;
            if let Some(p) = fork_proj {
                identity::validate_id(p)
                    .map_err(|_| Error::Submit("--fork-state PROJECT is invalid".into()))?;
            }
            identity::validate_id(r)
                .map_err(|_| Error::Submit("--fork-state RUN is invalid".into()))?;
            if let Some(att) = maybe_att {
                let norm_att = normalize_attempt_id(att);
                identity::validate_attempt(&norm_att)
                    .map_err(|_| Error::Submit("--fork-state ATTEMPT is invalid".into()))?;
                let mut obj = serde_json::Map::new();
                if let Some(p) = fork_proj {
                    obj.insert("project".into(), json!(p));
                }
                obj.insert("run_id".into(), json!(r));
                obj.insert("attempt_id".into(), json!(norm_att));
                extra.insert("resume_state_from".into(), Value::Object(obj));
            } else {
                let mut obj = serde_json::Map::new();
                if let Some(p) = fork_proj {
                    obj.insert("project".into(), json!(p));
                }
                obj.insert("run_id".into(), json!(r));
                extra.insert("_unresolved_fork_state".into(), Value::Object(obj));
            }
        } else if let Some((r, c)) = trimmed.split_once(':') {
            identity::validate_id(r)
                .map_err(|_| Error::Submit("--resume-from RUN is invalid".into()))?;
            if c.is_empty() {
                return Err(Error::Submit(
                    "--resume-from RUN:CHECKPOINT cannot have an empty CHECKPOINT".into(),
                ));
            }
            extra.insert(
                "resume_from".into(),
                json!({"run_id": r, "checkpoint_id": c}),
            );
        } else {
            identity::validate_id(trimmed)
                .map_err(|_| Error::Submit("--resume-from RUN is invalid".into()))?;
            extra.insert("_unresolved_resume_run".into(), json!(trimmed));
        }
    }
    if !options.mount_runs.is_empty() {
        if options.mount_runs.len() > 16 {
            return Err(Error::Submit("--mount-run supports at most 16 Runs".into()));
        }
        let mut parsed_mounts = Vec::new();
        let mut seen_names = std::collections::BTreeSet::new();
        for item in &options.mount_runs {
            let (raw_alias, raw_target) = match item.split_once('=') {
                Some((a, r)) => (Some(a.trim()), r.trim()),
                None => (None, item.trim()),
            };
            let (mount_proj, src_run) = split_project_run(None, raw_target)
                .map_err(|_| Error::Submit(format!("invalid --mount-run Run `{raw_target}`")))?;
            if let Some(p) = mount_proj {
                identity::validate_id(p)
                    .map_err(|_| Error::Submit(format!("invalid --mount-run Project `{p}`")))?;
            }
            identity::validate_id(src_run)
                .map_err(|_| Error::Submit(format!("invalid --mount-run Run `{src_run}`")))?;
            let alias = raw_alias.unwrap_or(src_run);
            identity::validate_id(alias)
                .map_err(|_| Error::Submit(format!("invalid --mount-run name `{alias}`")))?;
            if !seen_names.insert(alias.to_owned()) {
                return Err(Error::Submit(format!(
                    "duplicate --mount-run alias `{alias}`"
                )));
            }
            let mut obj = serde_json::Map::new();
            obj.insert("name".into(), json!(alias));
            if let Some(p) = mount_proj {
                obj.insert("project".into(), json!(p));
            }
            obj.insert("run_id".into(), json!(src_run));
            parsed_mounts.push(Value::Object(obj));
        }
        extra.insert("_unresolved_mount_runs".into(), json!(parsed_mounts));
    }
    if options.torchrun {
        extra.insert("torchrun".into(), json!(true));
    }
    if let Some(group) = options.group {
        ml_exp_core::identity::validate_id(&group).map_err(|_| {
            Error::Submit(format!(
                "invalid --group `{group}` (use letters, digits, `_`, `.`, `-`)"
            ))
        })?;
        extra.insert("group".into(), json!(group));
    }
    let resolved_gpus = options
        .gpus
        .or(file.run.resources.gpus)
        .ok_or_else(|| needed("how many GPUs: pass --gpus"))?;
    if let Some(min_g) = options.min_gpus {
        if min_g == 0 || min_g >= resolved_gpus {
            return Err(Error::Submit(format!(
                "--min-gpus ({min_g}) must be between 1 and --gpus minus 1 ({})",
                resolved_gpus.saturating_sub(1)
            )));
        }
        extra.insert("min_gpus".into(), json!(min_g));
        if let Some(ft) = options.fallback_timeout_seconds {
            if !(15..=86400).contains(&ft) {
                return Err(Error::Submit(
                    "--queue-timeout must be between 15s and 24h".into(),
                ));
            }
            extra.insert("fallback_timeout_seconds".into(), json!(ft));
        }
    } else if options.fallback_timeout_seconds.is_some() {
        return Err(Error::Submit("--queue-timeout requires --min-gpus".into()));
    }
    if let Some(tg) = options.target_gpus {
        if tg == 0 || tg > 1024 || tg < resolved_gpus {
            return Err(Error::Submit(format!(
                "--target-gpus ({tg}) must be >= --gpus ({resolved_gpus}) and <= 1024"
            )));
        }
        extra.insert("target_gpus".into(), json!(tg));
    } else if options.auto_upscale {
        extra.insert("_unresolved_auto_upscale".into(), json!(true));
    }
    if command.len() > ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARGS {
        return Err(Error::Submit(format!(
            "command has {} arguments (limit is {}); put complex invocations in a script file inside your workspace instead",
            command.len(),
            ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARGS
        )));
    }
    let mut total_cmd_bytes: usize = 0;
    for (idx, arg) in command.iter().enumerate() {
        if arg.contains('\0') {
            return Err(Error::Submit(format!(
                "command argument #{idx} contains a NUL byte"
            )));
        }
        if arg.len() > ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARG_BYTES {
            return Err(Error::Submit(format!(
                "command argument #{idx} is {} bytes (limit is {} bytes per argument); put large inline scripts in a file inside your workspace and invoke it (e.g. `-- bash scripts/run.sh`) instead of inlining after `--`",
                arg.len(),
                ml_exp_core::first_submission::native::creation::MAX_COMMAND_ARG_BYTES
            )));
        }
        total_cmd_bytes = total_cmd_bytes.saturating_add(arg.len());
    }
    if total_cmd_bytes > 56 * 1024 {
        return Err(Error::Submit(format!(
            "total command length is {total_cmd_bytes} bytes (Run request JSON limit is 64 KiB); move inline scripts or long argument lists into a file in your workspace"
        )));
    }
    if options.shared_datasets.len() > 32 {
        return Err(Error::Submit(
            "--shared-data accepts at most 32 shared dataset names per Run".into(),
        ));
    }
    let mut seen_shared = std::collections::BTreeSet::new();
    for sd in &options.shared_datasets {
        identity::validate_id(sd).map_err(|_| {
            Error::Submit(format!("`{sd}` is not a valid --shared-data dataset name"))
        })?;
        if !seen_shared.insert(sd.as_str()) {
            return Err(Error::Submit(format!(
                "duplicate --shared-data name `{sd}`"
            )));
        }
        if data.iter().any(|(n, _)| n == sd) {
            return Err(Error::Submit(format!(
                "--shared-data `{sd}` conflicts with --data `{sd}`; use distinct input names"
            )));
        }
    }
    Ok(Spec {
        project: options
            .project
            .or_else(|| saved_project.map(str::to_owned))
            .ok_or_else(|| {
                needed("which Project: pass --project, or save one with `ml-exp config set --project P`")
            })?,
        executor: options
            .executor
            .or(file.run.executor)
            .or_else(|| saved_executor.map(str::to_owned))
            .ok_or_else(|| {
                needed(
                    "which executor: pass --executor, or save one with `ml-exp config set --executor E`; \
                     `ml-exp backend` lists them",
                )
            })?,
        directory: options.directory,
        dockerfile: options
            .dockerfile
            .or(file.runtime.dockerfile)
            .map(|path| path.trim_start_matches("./").to_owned())
            .unwrap_or_else(|| "Dockerfile".into()),
        runtime: options.runtime,
        command,
        gpus: resolved_gpus,
        cpus: options.cpus.or(file.run.resources.cpus),
        memory_gb: options.memory_gb.or(file.run.resources.memory_gb),
        walltime_seconds: options
            .walltime_seconds
            .or(file.run.walltime_seconds)
            .ok_or_else(|| needed("how long it may run: pass --time"))?,
        seed: options.seed.or(file.run.seed).unwrap_or(0),
        run_id: options.run_id.or(file.run.run_id),
        data,
        shared_datasets: options.shared_datasets,
        env,
        path_prepend: options.path_prepend,
        exclude: options.exclude,
        extra,
        max_gpu_hours: file.approval.max_gpu_hours,
        reason: file.approval.reason,
        allocation_from_config: options.allocation_from_config && !file_has_scheduling,
    })
}

/// Everything derived before anything is sent.
#[derive(Debug, PartialEq)]
pub struct Plan {
    pub request_id: String,
    pub preparation_id: String,
    pub run_id: String,
    pub base_image: String,
    pub executor: String,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub max_gpu_hours: f64,
    /// `None` where the executor has no such choice.
    pub allocation: Option<String>,
    /// Prebuilt runtime ID on a bare-metal executor (`None` when building from Dockerfile).
    pub prebuilt_runtime_id: Option<String>,
}

pub struct Hooks<'a> {
    /// Shown what will be spent. Returning false stops before anything is sent.
    pub confirm: &'a mut dyn FnMut(&str) -> Result<bool, Error>,
    pub progress: &'a mut dyn FnMut(&str),
    pub poll: Duration,
    pub deadline: Duration,
    /// How long to wait for a server that reports nothing about a job before saying so.
    pub silence: Duration,
    /// Keep showing the backend's status until the job ends.
    pub follow: bool,
    pub follow_poll: Duration,
}

/// The last submission from this machine, so short commands need no identifiers.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Latest {
    pub project: String,
    pub run_id: String,
    /// None while it is still being prepared: nothing can be running yet.
    pub submission_id: Option<String>,
    /// A send began and its outcome was never learned. Repeating `retry` must find
    /// out what happened to this one rather than start another.
    #[serde(default)]
    pub unsettled: bool,
}
const LATEST: &str = "latest.json";
const RUNS: &str = "runs";
/// Only a convenience: failing to save this must not disturb a submission.
fn remember(directory: &Path, latest: &Latest) {
    let Ok(bytes) = serde_json::to_vec(latest) else {
        return;
    };
    // Whatever this acted on is now the latest, even if it was named. Each Run also keeps
    // its own record, so it can still be named after a newer one.
    let root = records_root(directory);
    let _ = ml_exp_io::write_atomic(&root.join(LATEST), &bytes, false);
    let own = run_records(root, &latest.project, &latest.run_id);
    if std::fs::create_dir_all(&own).is_ok() {
        let _ = ml_exp_io::write_atomic(&own.join(LATEST), &bytes, false);
    }
}
fn run_records(root: &Path, project: &str, run: &str) -> PathBuf {
    root.join(RUNS).join(project).join(run)
}
/// The directory holding the latest record, given it or a named Run's records beneath it.
fn records_root(directory: &Path) -> &Path {
    let mut above = directory.ancestors();
    match (above.nth(2), above.next()) {
        (Some(runs), Some(root)) if runs.file_name() == Some(OsStr::new(RUNS)) => root,
        _ => directory,
    }
}
/// Where the record of a named Run is kept, for the commands that act on the latest
/// one by default. `--project` is only needed when two Projects used the same Run name.
pub fn run_directory(directory: &Path, project: Option<&str>, run: &str) -> Result<PathBuf, Error> {
    let runs = directory.join(RUNS);
    let valid = |id: &str| {
        ml_exp_core::identity::validate_id(id)
            .map(|_| ())
            .map_err(|_| Error::Submit(format!("{id} is not a valid name")))
    };
    valid(run)?;
    let unknown = || {
        Error::Submit(format!(
            "this machine has no record of submitting {run}; `ml-exp run --help` acts on a \
             Submission by its ID"
        ))
    };
    if let Some(project) = project {
        valid(project)?;
        let found = runs.join(project).join(run);
        return if found.join(LATEST).is_file() {
            Ok(found)
        } else {
            Err(unknown())
        };
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(&runs)
        .map_err(|_| unknown())?
        .flatten()
        .map(|entry| entry.path().join(run))
        .filter(|path| path.join(LATEST).is_file())
        .collect();
    match found.len() {
        0 => Err(unknown()),
        1 => Ok(found.remove(0)),
        _ => Err(Error::Submit(format!(
            "more than one Project has a Run named {run}; say which with --project"
        ))),
    }
}
pub fn latest(directory: &Path) -> Result<Latest, Error> {
    let none = || {
        Error::Observation(
            "no submission from this machine yet; use `ml-exp submit`, or name one with --project and --run",
        )
    };
    let bytes = ml_exp_io::read_private(&directory.join(LATEST), 4096, true).map_err(|_| none())?;
    serde_json::from_slice(&bytes).map_err(|_| none())
}
/// The latest Submission, for commands that need one to exist.
fn sent(latest: &Latest) -> Result<&str, Error> {
    latest.submission_id.as_deref().ok_or_else(|| {
        Error::Submit(format!(
            "the latest `ml-exp submit`, {}, has not sent a job. Any earlier job is unaffected; \
             `ml-exp run --help` acts on one by its ID",
            latest.run_id
        ))
    })
}

/// `0` (unlimited), `90`, `90s`, `30m`, `2h` or `1d`.
pub fn parse_timeout(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    if trimmed == "0" || trimmed == "0s" {
        return Ok(0);
    }
    parse_time(trimmed)
}

/// `90`, `90s`, `10m`, `2h`, `1d`, or units from large to small such as `3h30m`.
pub fn parse_time(value: &str) -> Result<u64, String> {
    let invalid = || "use a time such as 90s, 10m, 2h, 3h30m or 1d".to_owned();
    if let Ok(seconds) = value.parse::<u64>() {
        return if seconds > 0 {
            Ok(seconds)
        } else {
            Err(invalid())
        };
    }
    let (mut total, mut rest, mut previous) = (0u64, value, u64::MAX);
    while !rest.is_empty() {
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .ok_or_else(invalid)?;
        let factor = match rest.as_bytes()[end] {
            b's' => 1,
            b'm' => 60,
            b'h' => 3600,
            b'd' => 86400,
            _ => return Err(invalid()),
        };
        if factor >= previous {
            return Err(invalid());
        }
        total = rest[..end]
            .parse::<u64>()
            .ok()
            .and_then(|n| n.checked_mul(factor))
            .and_then(|n| n.checked_add(total))
            .ok_or_else(invalid)?;
        previous = factor;
        rest = &rest[end + 1..];
    }
    if total == 0 {
        return Err(invalid());
    }
    Ok(total)
}

/// `KEY=VALUE`.
pub fn parse_env(value: &str) -> Result<(String, String), String> {
    value
        .split_once('=')
        .filter(|(key, _)| !key.is_empty())
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .ok_or_else(|| "use KEY=VALUE".into())
}

/// `NAME=asset.HASH` or `NAME=@ALIAS`.
pub fn parse_data(value: &str) -> Result<(String, String), String> {
    let Some((name, target)) = value.split_once('=') else {
        return Err(
            "use NAME=asset.HASH or NAME=@ALIAS (for pre-staged shared datasets use `--shared-data NAME`; if passing `--dataset` to your training script, place it after `--`)"
                .into(),
        );
    };
    if name.is_empty() {
        return Err(
            "use NAME=asset.HASH or NAME=@ALIAS (for pre-staged shared datasets use `--shared-data NAME`)"
                .into(),
        );
    }
    if target.starts_with("asset.") {
        return Ok((name.to_owned(), target.to_owned()));
    }
    if let Some(alias) = target.strip_prefix('@') {
        if ml_exp_core::identity::validate_id(alias).is_ok() {
            return Ok((name.to_owned(), target.to_owned()));
        }
    }
    Err("use NAME=asset.HASH or NAME=@ALIAS; ml-exp data upload --alias sets an alias".into())
}

/// `mlflow,wandb`, `mlflow`, `wandb` or `none`.
pub fn parse_tracking(value: &str) -> Result<Tracking, String> {
    let usage = || "choose from `mlflow`, `wandb`, `mlflow,wandb` and `none`".to_owned();
    let parts: Vec<&str> = value.split(',').map(str::trim).collect();
    if parts.is_empty() || parts.contains(&"") {
        return Err(usage());
    }
    if parts.iter().any(|part| part.eq_ignore_ascii_case("none")) {
        return if parts.len() == 1 {
            Ok(Tracking {
                mlflow: false,
                wandb: false,
            })
        } else {
            Err("use `none` by itself, or choose from `mlflow` and `wandb`".into())
        };
    }
    let mut tracking = Tracking {
        mlflow: false,
        wandb: false,
    };
    for part in parts {
        if part.eq_ignore_ascii_case("mlflow") {
            tracking.mlflow = true;
        } else if part.eq_ignore_ascii_case("wandb") {
            tracking.wandb = true;
        } else {
            return Err(usage());
        }
    }
    Ok(tracking)
}

/// Return the Agent-only requirements file used by the delta virtual environment.
fn agent_requirements_path<'a>(spec: &'a Spec, executor: &Value) -> Option<&'a str> {
    if executor["kind"].as_str() != Some("agent") {
        return None;
    }
    spec.env
        .get(ml_exp_core::cloud::agent::AGENT_REQUIREMENTS_ENV)
        .map(String::as_str)
        .filter(|path| !path.eq_ignore_ascii_case("none"))
        .filter(|path| ml_exp_core::cloud::agent::validate_requirements_path(path).is_ok())
        .filter(|path| !Path::new(path).is_absolute())
}

fn pytest_preflight_error(
    command: &[String],
    dockerfile: &str,
    requirement_files: &[(&str, &str, bool)],
) -> Option<String> {
    let invokes_pytest = command
        .first()
        .is_some_and(|word| word.rsplit('/').next().is_some_and(|name| name == "pytest"))
        || command
            .windows(2)
            .any(|pair| pair[0] == "-m" && pair[1] == "pytest");
    if !invokes_pytest {
        return None;
    }
    let normalized_dockerfile = dockerfile.replace("\\\r\n", " ").replace("\\\n", " ");
    let installed_by_run = instructions(&normalized_dockerfile)
        .into_iter()
        .any(|line| {
            let mut words = line.split_whitespace();
            if !words
                .next()
                .is_some_and(|word| word.eq_ignore_ascii_case("RUN"))
            {
                return false;
            }
            let body = words.collect::<Vec<_>>().join(" ").to_ascii_lowercase();
            body.split([';', '&', '|']).any(|segment| {
                let tokens: Vec<&str> = segment.split_whitespace().collect();
                let executable = tokens.first().and_then(|word| word.rsplit('/').next());
                let pip_install = executable.is_some_and(|name| {
                    matches!(name, "pip" | "pip3") && tokens.get(1) == Some(&"install")
                }) || executable
                    .is_some_and(|name| matches!(name, "python" | "python3"))
                    && tokens.windows(3).any(|triple| {
                        triple[0]
                            .rsplit('/')
                            .next()
                            .is_some_and(|name| matches!(name, "python" | "python3"))
                            && triple[1] == "-m"
                            && triple[2] == "pip"
                    })
                    && tokens.iter().any(|word| *word == "install");
                let is_pytest_spec = |word: &&str| {
                    word.trim_matches(|c: char| {
                        !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '[' && c != ']'
                    })
                    .split(['=', '<', '>', '!', '~', '[', ','])
                    .next()
                    .is_some_and(|name| name.eq_ignore_ascii_case("pytest"))
                };
                pip_install && tokens.iter().any(is_pytest_spec)
            })
        });
    let referenced_requirements = instructions(&normalized_dockerfile)
        .into_iter()
        .filter_map(|line| {
            let mut words = line.splitn(2, char::is_whitespace);
            if !words
                .next()
                .is_some_and(|word| word.eq_ignore_ascii_case("RUN"))
            {
                return None;
            }
            let command = words.next().unwrap_or_default();
            command.split([';', '&', '|']).find_map(|segment| {
                let tokens: Vec<&str> = segment.split_whitespace().collect();
                let executable = tokens.first().and_then(|word| word.rsplit('/').next());
                let pip_install = executable.is_some_and(|name| {
                    matches!(name, "pip" | "pip3") && tokens.get(1) == Some(&"install")
                }) || executable
                    .is_some_and(|name| matches!(name, "python" | "python3"))
                    && tokens.windows(3).any(|triple| {
                        triple[0]
                            .rsplit('/')
                            .next()
                            .is_some_and(|name| matches!(name, "python" | "python3"))
                            && triple[1] == "-m"
                            && triple[2] == "pip"
                    })
                    && tokens.iter().any(|word| *word == "install");
                if !pip_install {
                    return None;
                }
                tokens.windows(2).find_map(|pair| {
                    (pair[0] == "-r" || pair[0] == "--requirement").then(|| pair[1].to_owned())
                })
            })
        })
        .collect::<std::collections::HashSet<_>>();
    let installed_by_requirements = requirement_files.iter().any(|(path, body, implicit)| {
        (*implicit || referenced_requirements.contains(path))
            && body.lines().any(|line| {
                let package = line.split(['#', ';']).next().unwrap_or_default().trim();
                package
                    .split(['=', '<', '>', '!', '~', '['])
                    .next()
                    .is_some_and(|name| name.trim().eq_ignore_ascii_case("pytest"))
            })
    });
    if installed_by_run || installed_by_requirements {
        None
    } else {
        Some("pytest is invoked, but no Dockerfile RUN pip install or requirements entry installs pytest".to_owned())
    }
}

/// One instruction per entry: continuations joined, comments gone, as the builder reads them.
pub(crate) fn instructions(dockerfile: &str) -> Vec<String> {
    let mut all = Vec::new();
    let mut current = String::new();
    for line in dockerfile.lines().map(str::trim) {
        if line.starts_with('#') {
            continue;
        }
        if let Some(head) = line.strip_suffix('\\') {
            current.push_str(head);
            current.push(' ');
        } else {
            current.push_str(line);
            all.push(std::mem::take(&mut current));
        }
    }
    all.push(current);
    all
}
/// The last external image, which the builder requires `base_image` to equal. The
/// builder's parser stays the authority: this saves writing the digest twice, and
/// refuses what the builder is known to refuse before anything is confirmed or sent.
pub fn base_image(dockerfile: &str) -> Result<String, Error> {
    let refused = Error::Submit;
    for line in dockerfile.lines() {
        if let Some(comment) = line.trim().strip_prefix('#') {
            let word = comment.trim_start().to_ascii_lowercase();
            if ["syntax", "escape"].iter().any(|directive| {
                word.strip_prefix(directive)
                    .is_some_and(|rest| rest.trim_start().starts_with('='))
            }) {
                return Err(refused(
                    "the builder does not support `# syntax=` or `# escape=`; remove that line"
                        .into(),
                ));
            }
        }
    }
    let mut stages = Vec::new();
    let mut last = None;
    for line in instructions(dockerfile) {
        let mut words = line.split_whitespace();
        if !words
            .next()
            .is_some_and(|word| word.eq_ignore_ascii_case("FROM"))
        {
            continue;
        }
        let mut parts: Vec<&str> = words.map(|word| word.trim_matches(['"', '\''])).collect();
        if let Some(flag) = parts.first().filter(|word| word.starts_with("--")) {
            if *flag != "--platform=linux/amd64" {
                return Err(refused(format!(
                    "the builder supports only linux/amd64 and no other FROM option, not {flag}"
                )));
            }
            parts.remove(0);
        }
        let named = parts.len() == 3 && parts[1].eq_ignore_ascii_case("AS");
        if parts.len() != 1 && !named {
            return Err(refused(format!(
                "this FROM is not one the builder accepts: {line}"
            )));
        }
        let image = parts[0];
        if image != "scratch" && !stages.contains(&image.to_ascii_lowercase()) {
            if !pinned(image) {
                return Err(refused(format!(
                    "FROM {image} must be pinned as IMAGE@sha256:DIGEST; \
                     `docker buildx imagetools inspect IMAGE` prints the digest"
                )));
            }
            last = Some(image.to_owned());
        }
        if named {
            stages.push(parts[2].to_ascii_lowercase());
        }
    }
    last.ok_or_else(|| {
        refused(
            "the Dockerfile needs a FROM pinned as IMAGE@sha256:DIGEST; \
             `docker buildx imagetools inspect IMAGE` prints the digest"
                .into(),
        )
    })
}
fn pinned(image: &str) -> bool {
    image.split_once("@sha256:").is_some_and(|(name, digest)| {
        !name.is_empty()
            && digest.len() == 64
            && digest
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    })
}

/// `--executor` names one executor, or a family of fixed shapes by its prefix. A family
/// takes the smallest shape that holds the request, and the question shows which.
pub fn choose<'a>(spec: &Spec, rows: &'a [Value]) -> Result<&'a Value, Error> {
    if let Some(row) = rows.iter().find(|row| row["executor_id"] == spec.executor) {
        return Ok(row);
    }
    let prefix = format!("{}-", spec.executor);
    let family: Vec<&Value> = rows
        .iter()
        .filter(|row| {
            row["limits"]["fixed_resources"] == true
                && row["enabled"] == true
                && row["run_creation"] == true
                && row["executor_id"]
                    .as_str()
                    .is_some_and(|id| id.starts_with(&prefix))
        })
        .collect();
    if family.is_empty() {
        return Err(Error::Submit(format!(
            "no executor named {}; `ml-exp backend` lists them",
            spec.executor
        )));
    }
    let size = |row: &Value, key: &str| row["limits"][key].as_u64().unwrap_or(0);
    family
        .into_iter()
        .filter(|row| {
            u64::from(spec.gpus) <= size(row, "gpus")
                && u64::from(spec.cpus.unwrap_or(0)) <= size(row, "cpus")
                && u64::from(spec.memory_gb.unwrap_or(0)) <= size(row, "memory_gb")
        })
        .min_by_key(|row| {
            (
                size(row, "gpus"),
                size(row, "cpus"),
                size(row, "memory_gb"),
                row["executor_id"].to_string(),
            )
        })
        .ok_or_else(|| {
            Error::Submit(format!(
                "no {} shape holds this request; `ml-exp backend` lists them",
                spec.executor
            ))
        })
}

/// GPUs, CPUs and memory for this executor. A fixed shape always runs whole, so the
/// request only has to fit. Otherwise they are sized from the GPU count unless given.
pub fn resources(spec: &Spec, executor: &str, limits: &Value) -> Result<(u32, u32, u32), Error> {
    let limit = |key: &str| limits[key].as_u64();
    let cap = |wanted: u32, key: &str| match limit(key) {
        Some(max) => wanted.min(u32::try_from(max).unwrap_or(u32::MAX)),
        None => wanted,
    };
    let exceeded = |what: &str, wanted: u64, max: u64| {
        Error::Submit(format!(
            "{what} {wanted} exceeds {max} on {executor} (hint: lower {what} to <= {max} or check `ml-exp backend {executor}`)"
        ))
    };
    if let Some(max) = limit("gpus").filter(|max| u64::from(spec.gpus) > *max) {
        return Err(exceeded("--gpus", spec.gpus.into(), max));
    }
    if let Some(max) = limit("walltime_seconds").filter(|max| spec.walltime_seconds > *max) {
        return Err(exceeded("--time in seconds", spec.walltime_seconds, max));
    }
    let scaled = |each: u32, minimum: u32| spec.gpus.saturating_mul(each).max(minimum);
    let fixed = limits["fixed_resources"] == true;
    let (gpus, default_cpus, default_memory) = if fixed {
        (
            cap(u32::MAX, "gpus"),
            cap(u32::MAX, "cpus"),
            cap(u32::MAX, "memory_gb"),
        )
    } else {
        (
            spec.gpus,
            cap(scaled(8, 2), "cpus"),
            cap(scaled(32, 4), "memory_gb"),
        )
    };
    if spec.gpus == 0 && gpus > 0 {
        return Err(Error::Submit(format!(
            "{executor} always has {gpus} GPUs; use a CPU executor for --gpus 0"
        )));
    }
    let cpus = spec.cpus.unwrap_or(default_cpus);
    let memory = spec.memory_gb.unwrap_or(default_memory);
    if let Some(max) = limit("cpus").filter(|max| u64::from(cpus) > *max) {
        return Err(exceeded("--cpus", cpus.into(), max));
    }
    if let Some(max) = limit("memory_gb").filter(|max| u64::from(memory) > *max) {
        return Err(exceeded("--memory", memory.into(), max));
    }
    Ok(if fixed {
        (gpus, default_cpus, default_memory)
    } else {
        (gpus, cpus, memory)
    })
}

/// Who this job is, known from the inputs alone and before asking the server anything.
pub struct Identity {
    pub request_id: String,
    pub preparation_id: String,
    pub run_id: String,
    pub base_image: String,
    pub prebuilt_runtime_id: Option<String>,
}
/// Select an operator-registered prebuilt runtime on a bare-metal executor, if applicable.
pub fn select_prebuilt_runtime(
    spec: &Spec,
    executor: &Value,
) -> Result<Option<(String, String)>, Error> {
    let prebuilt = executor
        .pointer("/capabilities/prebuilt_runtimes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if let Some(wanted) = spec.runtime.as_deref() {
        let found = prebuilt.iter().find(|rt| {
            rt["name"].as_str() == Some(wanted)
                || rt["runtime_id"].as_str() == Some(wanted)
                || rt["image"].as_str() == Some(wanted)
        });
        let Some(rt) = found else {
            let names: Vec<&str> = prebuilt
                .iter()
                .filter_map(|r| r["name"].as_str().or_else(|| r["runtime_id"].as_str()))
                .collect();
            let hint = if names.is_empty() {
                "this executor has no prebuilt runtimes".to_owned()
            } else {
                format!("available runtimes: {}", names.join(", "))
            };
            return Err(Error::Submit(format!(
                "unknown runtime '{wanted}' on {} ({hint})",
                executor["executor_id"].as_str().unwrap_or(&spec.executor)
            )));
        };
        let id = rt["runtime_id"].as_str().ok_or(Error::Response)?.to_owned();
        let image = rt["image"].as_str().ok_or(Error::Response)?.to_owned();
        return Ok(Some((id, image)));
    }
    let prebuilt_only = executor["capabilities"]["prebuilt_only"] == true;
    if (prebuilt_only || matches!(executor["kind"].as_str(), Some("baremetal" | "agent")))
        && !prebuilt.is_empty()
    {
        let picked = prebuilt
            .iter()
            .find(|rt| rt["default"] == true)
            .or_else(|| (prebuilt.len() == 1).then(|| &prebuilt[0]));
        if let Some(rt) = picked {
            let id = rt["runtime_id"].as_str().ok_or(Error::Response)?.to_owned();
            let image = rt["image"].as_str().ok_or(Error::Response)?.to_owned();
            return Ok(Some((id, image)));
        }
    }
    if prebuilt_only {
        return Err(Error::Submit(
            "select a registered runtime with --runtime".into(),
        ));
    }
    Ok(None)
}
pub fn identify_prebuilt(
    spec: &Spec,
    content_sha256: &str,
    runtime_id: &str,
    image: &str,
    directory_name: &str,
) -> Result<Identity, Error> {
    let mut fields = vec![
        json!("ml-exp-submit-prebuilt.v1"),
        json!(spec.project),
        json!(spec.executor),
        json!(directory_name),
        json!(content_sha256),
        json!(runtime_id),
        json!(image),
        json!(spec.command),
        json!(spec.gpus),
        json!(spec.cpus),
        json!(spec.memory_gb),
        json!(spec.walltime_seconds),
        json!(spec.seed),
        json!(spec.run_id),
        json!(spec.data),
        json!(spec.env),
        json!(spec.extra),
        json!(spec.max_gpu_hours.map(|hours| hours.to_string())),
        json!(spec.reason),
    ];
    if !spec.shared_datasets.is_empty() {
        fields.push(json!(spec.shared_datasets));
    }
    let identity = canonical::digest(&Value::Array(fields)).map_err(|_| Error::Response)?;
    let request_id = identity[..32].to_owned();
    let run_id = match &spec.run_id {
        Some(run) => run.clone(),
        None => format!("{}-{}", slug(directory_name), &identity[..8]),
    };
    identity::validate_id(&run_id)
        .map_err(|_| Error::Submit(format!("{run_id} is not a valid Run name")))?;
    let preparation_id = preparation::id(&spec.project, &request_id).map_err(Error::Observation)?;
    Ok(Identity {
        request_id,
        preparation_id,
        run_id,
        base_image: image.to_owned(),
        prebuilt_runtime_id: Some(runtime_id.to_owned()),
    })
}
pub fn identify(
    spec: &Spec,
    content_sha256: &str,
    dockerfile: &str,
    directory_name: &str,
) -> Result<Identity, Error> {
    let base_image = base_image(dockerfile)?;
    // What was asked for, not what today's limits and shapes resolve it to, so that a
    // repeat finds the same job even if the operator has changed them since. The server
    // is left out: preparations are already per server, and it can have many spellings.
    // The content, not the archive, so that a change of compression changes nothing.
    let mut fields = vec![
        json!("ml-exp-submit.v2"),
        json!(spec.project),
        json!(spec.executor),
        json!(directory_name),
        json!(content_sha256),
        json!(spec.dockerfile),
        json!(base_image),
        json!(spec.command),
        json!(spec.gpus),
        json!(spec.cpus),
        json!(spec.memory_gb),
        json!(spec.walltime_seconds),
        json!(spec.seed),
        json!(spec.run_id),
        json!(spec.data),
        json!(spec.env),
        json!(spec.extra),
        json!(spec.max_gpu_hours.map(|hours| hours.to_string())),
        json!(spec.reason),
    ];
    if !spec.shared_datasets.is_empty() {
        fields.push(json!(spec.shared_datasets));
    }
    let identity = canonical::digest(&Value::Array(fields)).map_err(|_| Error::Response)?;
    let request_id = identity[..32].to_owned();
    let run_id = match &spec.run_id {
        Some(run) => run.clone(),
        None => format!("{}-{}", slug(directory_name), &identity[..8]),
    };
    identity::validate_id(&run_id)
        .map_err(|_| Error::Submit(format!("{run_id} is not a valid Run name")))?;
    let preparation_id = preparation::id(&spec.project, &request_id).map_err(Error::Observation)?;
    Ok(Identity {
        request_id,
        preparation_id,
        run_id,
        base_image,
        prebuilt_runtime_id: None,
    })
}
/// What it will run on and spend, which depends on the executor as it is today.
pub fn resolve(spec: &Spec, identity: Identity, executor: &Value) -> Result<Plan, Error> {
    let chosen = executor["executor_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    let (gpus, cpus, memory_gb) = resources(spec, &chosen, &executor["limits"])?;
    if gpus == 0 && matches!(executor["kind"].as_str(), Some("slurm" | "baremetal")) {
        return Err(Error::Submit(format!(
            "{chosen} requires at least one accelerator; use --gpus 1 (or --npus 1) or a \
             CPU executor from `ml-exp backend`"
        )));
    }
    let allocation = allocation(spec, &chosen, executor, gpus)?;
    validate_environment(spec)?;
    Ok(Plan {
        request_id: identity.request_id,
        preparation_id: identity.preparation_id,
        run_id: identity.run_id,
        base_image: identity.base_image,
        executor: chosen,
        gpus,
        cpus,
        memory_gb,
        max_gpu_hours: spec
            .max_gpu_hours
            .unwrap_or((f64::from(gpus) * spec.walltime_seconds as f64 / 36.0).ceil() / 100.0),
        allocation,
        prebuilt_runtime_id: identity.prebuilt_runtime_id,
    })
}
/// What this new job will ask for. The default is decided here, and `request` freezes
/// it in the Run. Slurm has nothing to choose, so it asks what it did.
fn allocation(
    spec: &Spec,
    chosen: &str,
    executor: &Value,
    gpus: u32,
) -> Result<Option<String>, Error> {
    use ml_exp_core::cloud::pai::Allocation;
    let scheduling = spec.extra.get("scheduling");
    if scheduling.is_some_and(|value| !value.is_object()) {
        return Err(Error::Submit(
            "run.scheduling in the file is not an object".into(),
        ));
    }
    let asked = scheduling
        .and_then(|value| value.get("allocation"))
        .and_then(Value::as_str);
    match executor["kind"].as_str() {
        Some("pai-dlc") => Ok(Some(
            asked
                .unwrap_or(Allocation::for_new_run(gpus).name())
                .to_owned(),
        )),
        Some("slurm" | "baremetal" | "agent") if scheduling.is_some() => {
            let only_alloc = scheduling
                .and_then(Value::as_object)
                .is_some_and(|m| m.len() == 1 && m.contains_key("allocation"));
            if only_alloc {
                let alloc_name = asked.unwrap_or("allocation");
                let src = if spec.allocation_from_config {
                    " from ml-exp.toml"
                } else {
                    ""
                };
                let kind_label = match executor["kind"].as_str() {
                    Some("baremetal") => "baremetal",
                    Some("agent") => "agent",
                    _ => "Slurm",
                };
                eprintln!(
                    "note: ignoring PAI-only --allocation '{alloc_name}'{src} on {kind_label} executor {chosen}"
                );
                Ok(None)
            } else {
                Err(Error::Submit(format!(
                    "{chosen} is a {} executor, which has no priority choice (hint: remove run.scheduling.priority when targeting {chosen})",
                    executor["kind"].as_str().unwrap_or("Slurm")
                )))
            }
        }
        _ => Ok(None),
    }
}
/// What a saved preparation will run, whatever today's executors would resolve to. It
/// is frozen on the server, and it is what the user must be shown.
fn frozen(identity: Identity, view: &Value) -> Result<Plan, Error> {
    let frozen = &view["frozen"];
    let number = |key: &str| {
        frozen[key]
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or(Error::Response)
    };
    Ok(Plan {
        request_id: identity.request_id,
        preparation_id: identity.preparation_id,
        run_id: identity.run_id,
        base_image: identity.base_image,
        executor: frozen["executor"]
            .as_str()
            .ok_or(Error::Response)?
            .to_owned(),
        gpus: number("gpus")?,
        cpus: number("cpus")?,
        memory_gb: number("memory_gb")?,
        max_gpu_hours: frozen["max_gpu_hours"].as_f64().ok_or(Error::Response)?,
        allocation: frozen["allocation"].as_str().map(str::to_owned),
        prebuilt_runtime_id: identity.prebuilt_runtime_id,
    })
}
pub const PATH_PREPEND_ENV: &str = "ML_EXP_PATH_PREPEND";

/// Apply `ml-exp.toml` `path_prepend` according to target runtime kind:
/// - Container builds (`prebuilt_host == false`): synthesize `PATH = "<prepend>:<DEFAULT_CONTAINER_PATH>"`
///   when `PATH` is not explicitly set, preserving exact container behavior and hashes.
/// - Prebuilt host/Agent runtimes (`prebuilt_host == true`): never clobber `PATH` with a
///   container `PATH` (so `enable_host_runtime_env()` forwards the Agent's runtime `$VIRTUAL_ENV/bin`
///   and ambient host `PATH`), and pass `ML_EXP_PATH_PREPEND` for worker-side prepending.
pub fn apply_path_prepend(spec: &Spec, prebuilt_host: bool) -> Spec {
    if spec.path_prepend.is_empty() {
        return spec.clone();
    }
    let mut out = spec.clone();
    out.path_prepend.clear();
    if !out.env.contains_key("PATH") {
        if prebuilt_host {
            out.env
                .entry(PATH_PREPEND_ENV.into())
                .or_insert_with(|| spec.path_prepend.join(":"));
        } else {
            let mut parts: Vec<&str> = spec.path_prepend.iter().map(String::as_str).collect();
            parts.push(crate::repo_config::DEFAULT_CONTAINER_PATH);
            out.env.insert("PATH".into(), parts.join(":"));
        }
    }
    out
}

pub fn plan(
    spec: &Spec,
    content_sha256: &str,
    dockerfile: &str,
    executor: &Value,
    directory_name: &str,
) -> Result<Plan, Error> {
    let spec = apply_path_prepend(spec, false);
    resolve(
        &spec,
        identify(&spec, content_sha256, dockerfile, directory_name)?,
        executor,
    )
}
fn latest_for(spec: &Spec, run_id: &str, submission: Option<&str>, unsettled: bool) -> Latest {
    Latest {
        project: spec.project.clone(),
        run_id: run_id.to_owned(),
        submission_id: submission.map(str::to_owned),
        unsettled,
    }
}
fn slug(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(40)
        .collect();
    let cleaned = cleaned.trim_start_matches(['-', '_']);
    if cleaned.is_empty() {
        "run".into()
    } else {
        cleaned.into()
    }
}

/// What the user agrees to. It must show everything that decides the spend.
pub fn summary(spec: &Spec, plan: &Plan, files: usize, environment: &str) -> String {
    let mut lines = vec![
        format!("Run {}", plan.run_id),
        format!("  executor  {}", plan.executor),
        format!("  command   {}", spec.command.join(" ")),
        format!("  image     {}", plan.base_image),
        format!(
            "  source    {files} files from {}",
            spec.directory.display()
        ),
        format!("  environment {environment}"),
        format!(
            "  resources {} GPU, {} CPU, {} GB",
            plan.gpus, plan.cpus, plan.memory_gb
        ),
        format!("  time      up to {} seconds", spec.walltime_seconds),
        format!("  spend     up to {} GPU hours", plan.max_gpu_hours),
    ];
    match plan.allocation.as_deref() {
        Some("guaranteed") => lines.push("  allocation guaranteed: only the quota".into()),
        Some(name) => {
            let may = if name == "idle_only" { "only" } else { "also" };
            lines.push(format!(
                "  allocation {name}: uses {may} idle resources, so THIS JOB MAY BE PREEMPTED and \
                 end early. Write checkpoints; --allocation guaranteed avoids this"
            ));
        }
        None => {}
    }
    if !spec.data.is_empty() {
        let names: Vec<&str> = spec.data.iter().map(|(name, _)| name.as_str()).collect();
        lines.push(format!("  data      {}", names.join(", ")));
    }
    if !spec.shared_datasets.is_empty() {
        lines.push(format!("  shared    {}", spec.shared_datasets.join(", ")));
    }
    if !spec.env.is_empty() {
        let names: Vec<&str> = spec.env.keys().map(String::as_str).collect();
        lines.push(format!("  env       {}", names.join(", ")));
    }
    if let Some(p) = spec.extra.get("periodic_eval") {
        lines.push(format!(
            "  periodic  {} on {} every {} steps, at most {} evaluations × {} GPU × {} seconds per Run",
            p["label"].as_str().unwrap_or("-"),p["executor"].as_str().unwrap_or(&spec.executor),p["every_steps"], p["max_jobs"], p["gpus"], p["walltime_seconds"]
        ));
    }
    if !spec.extra.is_empty() {
        let names: Vec<&str> = spec.extra.keys().map(String::as_str).collect();
        lines.push(format!("  also      {}", names.join(", ")));
    }
    lines.join("\n")
}

fn request(
    spec: &Spec,
    plan: &Plan,
    source_id: &str,
    code_source_id: Option<&str>,
) -> Result<preparation::Request, Error> {
    let mut run = json!({
        "run_id": plan.run_id,
        "executor": plan.executor,
        "command": spec.command,
        "resources": {"gpus": plan.gpus, "cpus": plan.cpus, "memory_gb": plan.memory_gb},
        "walltime_seconds": spec.walltime_seconds,
        "seed": spec.seed,
    });
    if !spec.env.is_empty() {
        run["env"] = json!(spec.env);
    }
    if !spec.data.is_empty() {
        run["data"] = spec
            .data
            .iter()
            .map(|(name, asset)| json!({"name": name, "asset_id": asset}))
            .collect();
    }
    if !spec.shared_datasets.is_empty() {
        run["shared_data"] = json!(spec.shared_datasets);
    }
    if let Value::Object(run) = &mut run {
        run.extend(spec.extra.clone());
        let only_alloc = run
            .get("scheduling")
            .and_then(Value::as_object)
            .is_some_and(|m| m.len() == 1 && m.contains_key("allocation"));
        if plan.allocation.is_none() && only_alloc && (plan.gpus > 0 || spec.allocation_from_config)
        {
            run.remove("scheduling");
        }
    }
    if let Some(code) = code_source_id {
        run["code_source_id"] = json!(code);
    }
    // A chosen allocation is already here. This freezes a defaulted one in the new Run,
    // since a Run with no `scheduling` means guaranteed. A guaranteed job stays absent,
    // and its Run is what it was before there was any choice.
    if let Some(name) = plan
        .allocation
        .as_deref()
        .filter(|name| *name != "guaranteed")
    {
        run["scheduling"]["allocation"] = json!(name);
    }
    let runtime_field = if let Some(runtime_id) = &plan.prebuilt_runtime_id {
        run["runtime_id"] = json!(runtime_id);
        Value::Null
    } else {
        json!({
            "source_id": source_id,
            "executor": plan.executor,
            "base_image": plan.base_image,
            "dockerfile": spec.dockerfile,
        })
    };
    let request: preparation::Request = serde_json::from_value(json!({
        "request_id": plan.request_id,
        "runtime": runtime_field,
        "run": run,
        "approval": {
            "max_gpu_hours": plan.max_gpu_hours,
            "reason": spec.reason.as_deref().unwrap_or(REASON),
        },
    }))
    .map_err(|_| Error::Response)?;
    request
        .validate(&spec.project)
        .map_err(Error::Observation)?;
    Ok(request)
}

/// Why waiting longer cannot help. Stopping the wait never stops anything on the server.
///
/// A missing receipt alone proves nothing: after an API restart the build may still be
/// running, and it reports just that. Only the builder saying it is idle ends that wait.
fn stopped(view: &Value, builder_idle: bool) -> Option<String> {
    if view["abandoned"] == true || view["status"] == "ABANDONED" {
        return Some(ml_exp_core::preparation::classify_pending(view, None).note);
    }
    if let Some(code) = view["error_code"].as_str() {
        return Some(format!("data preparation failed with {code}"));
    }
    let runtime = &view["runtime"];
    let error = &runtime["build_error"];
    let idle = matches!(
        runtime["status"].as_str(),
        Some("PREPARED" | "RECONCILE_REQUIRED")
    );
    if idle
        && !error.is_null()
        && !matches!(
            error["code"].as_str(),
            Some("BUILD_EXECUTING" | "OCI_TO_SIF_EXECUTING")
        )
    {
        let id = runtime["runtime_id"].as_str().unwrap_or("RUNTIME");
        let project = view["project"].as_str().unwrap_or("PROJECT");
        let logs = format!("`ml-exp env logs {id} --project {project}`");
        // The original cause is kept beside a later "receipt missing".
        let cause = if error["build_failure"].is_null() {
            error
        } else {
            &error["build_failure"]
        };
        let code = cause["code"].as_str().unwrap_or("UNKNOWN");
        let step = runtime["operator_step"]
            .as_str()
            .map(|step| format!(". {step}"))
            .unwrap_or_default();
        if matches!(code, "BUILD_RECEIPT_MISSING" | "NATIVE_BUILD_RPC_UNCERTAIN") {
            // Proof that nothing was left means it is not running, whatever was last seen.
            return (builder_idle || runtime["retry_safe"] == true).then(|| {
                format!(
                    "the image build is not running and left no result ({code}), so its outcome \
                     is unresolved. See {logs}. Running this command again checks once more \
                     and builds again if nothing was left behind; changing the code or the \
                     Dockerfile starts a new build{step}"
                )
            });
        }
        let reason = cause["stderr"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or(cause["details"]["reason"].as_str())
            .or(cause["details"]["error_class"].as_str())
            .map(|reason| format!(" ({reason})"))
            .unwrap_or_default();
        return Some(format!(
            "the image build failed with {code}{reason}. See {logs}. Running this command \
             again builds again if nothing was left behind; changing the code or the \
             Dockerfile starts a new build{step}"
        ));
    }
    if view["data"]["new_request_allowed"] == true {
        return Some(
            "the dataset copy failed; see `ml-exp data diagnose`, then run this command again"
                .into(),
        );
    }
    None
}
/// What an earlier command's build left behind is proven safe to start over. One
/// command does this once: a build that fails while it watches is reported, not repeated.
fn may_build_again(view: &Value) -> bool {
    let runtime = &view["runtime"];
    runtime["retry_safe"] == true && !runtime["build_error"].is_null()
}
/// The Runtime still being built, if any. Progress is read for this one.
fn building(view: &Value) -> Option<&str> {
    let runtime = &view["runtime"];
    matches!(
        runtime["status"].as_str(),
        Some("PREPARED" | "EXECUTING" | "RECONCILE_REQUIRED")
    )
    .then(|| runtime["runtime_id"].as_str())
    .flatten()
}
fn stage(view: &Value) -> &'static str {
    if building(view).is_some() {
        let rt = &view["runtime"];
        let err = &rt["build_error"];
        if rt["phase"] == "OCI_TO_SIF"
            || rt["progress"]["phase"] == "OCI_TO_SIF"
            || err["phase"] == "OCI_TO_SIF"
            || err["code"] == "OCI_TO_SIF_EXECUTING"
        {
            "converting OCI -> SIF on Slurm gateway"
        } else {
            "building the image"
        }
    } else if view["phase"] == "DATA_PREPARATION" {
        "preparing data"
    } else {
        "preparing"
    }
}
/// Only the lines not shown yet. Each read returns the end of the log, so the two
/// reads overlap wherever the end of the old one is the start of the new one.
pub fn new_lines<'a>(shown: &[String], current: &'a [String]) -> &'a [String] {
    let overlap = (0..=shown.len().min(current.len()))
        .rev()
        .find(|size| shown[shown.len() - size..] == current[..*size])
        .unwrap_or(0);
    &current[overlap..]
}
#[derive(Default)]
struct BuildView {
    phase: String,
    lines: Vec<String>,
    warned: bool,
}
/// Best effort: a failed read only means less to show, and never affects the build.
fn show_build(
    client: &Client,
    spec: &Spec,
    runtime: &str,
    health: &Value,
    view: &mut BuildView,
    progress: &mut dyn FnMut(&str),
) -> Option<bool> {
    let command = runtime::Command::Progress {
        project: Some(spec.project.clone()),
        runtime: runtime.to_owned(),
    };
    let value = command
        .plan()
        .and_then(|plan| runtime::execute(client, plan, health))
        .ok()?;
    let state = &value["progress"];
    if let Some(phase) = state["phase"].as_str().filter(|phase| *phase != view.phase) {
        progress(&match state["message"].as_str() {
            Some(message) => format!("[build] {phase}: {message}"),
            None => format!("[build] {phase}"),
        });
        view.phase = phase.to_owned();
    }
    let lines: Vec<String> = value["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|line| line.as_str().map(str::to_owned))
        .collect();
    for line in new_lines(&view.lines, &lines) {
        progress(&format!("  {line}"));
    }
    view.lines = lines;
    if state["no_progress_warning"] == true && !view.warned {
        progress("[build] no new output for two minutes; it may still be working");
    }
    view.warned = state["no_progress_warning"] == true;
    state["status"].as_str().map(|status| status != "EXECUTING")
}

fn show(client: &Client, id: &str, health: &Value) -> Result<Value, Error> {
    submissions::execute(
        client,
        &submissions::plan(submissions::Command::Show { submission: id })?,
        health,
    )
}

/// Only this can be sent. Anything else may already have a job, or can never have
/// one until it is prepared again, so sending is out of the question.
fn unsent(status: &Value) -> bool {
    status.as_str() == Some("PREPARED")
}
/// Prepared again or never: BLOCKED and an expired gate have no job.
fn may_exist(status: &Value) -> bool {
    !unsent(status) && status != "BLOCKED"
}

/// The one request that can start a job. Repeating it is safe: the server claims an
/// Action once, and refuses or answers from the record after that.
fn dispatch(client: &Client, id: &str, health: &Value) -> Result<Value, Error> {
    for attempt in 0..4u64 {
        let current = show(client, id, health)?;
        if current["next_action"] == "REPREPARE" {
            return Err(Error::Submit(format!(
                "the prepared Submission {id} expired or was blocked, and nothing was submitted; \
                 see `ml-exp run renew --help`"
            )));
        }
        if !unsent(&current["status"]) || submissions::dispatch_phase(&current).is_some() {
            return Ok(current);
        }
        let confirmation = current["confirmation"]
            .as_str()
            .ok_or(Error::Response)?
            .to_owned();
        match submissions::observe_operation(
            client,
            submissions::Command::Execute {
                submission: id,
                confirmation: &confirmation,
                reason: REASON,
            },
            &current,
            health,
        ) {
            Ok(done) => return Ok(done),
            Err(Error::Http(ref failure))
                if failure.status == 503
                    && failure.error_code == "SUBMISSION_BUSY"
                    && attempt < 3 =>
            {
                std::thread::sleep(std::time::Duration::from_secs((attempt + 1) * 3));
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    show(client, id, health)
}

/// A reply was lost after the claim: find out what happened to the original job.
fn observe(client: &Client, id: &str, current: Value, health: &Value) -> Result<Value, Error> {
    if submissions::dispatch_phase(&current).is_some() {
        return Ok(current);
    }
    if matches!(
        current["status"].as_str(),
        Some("EXECUTING" | "RECONCILE_REQUIRED")
    ) {
        submissions::observe_operation(
            client,
            submissions::Command::Reconcile { submission: id },
            &current,
            health,
        )
    } else {
        Ok(current)
    }
}

/// Stop before dispatching another Run when the previous submission cannot be confirmed.
pub fn batch_outcomes<T>(
    items: &[T],
    mut dispatch: impl FnMut(&T) -> Result<Value, Error>,
) -> impl Iterator<Item = (&T, Result<Value, Error>)> {
    items.iter().scan(false, move |stopped, item| {
        if *stopped {
            return None;
        }
        let outcome = dispatch(item);
        *stopped = matches!(outcome, Err(Error::SubmissionUnconfirmed { .. }));
        Some((item, outcome))
    })
}

/// Send once and say truthfully what is known afterwards. A lost reply says nothing about
/// whether the claim happened, so the server's record decides: EXECUTING or later goes on
/// to reconcile. PREPARED may still be delivering files before the claim.
fn send(client: &Client, id: &str, health: &Value) -> Result<Value, Error> {
    let current = match dispatch(client, id, health) {
        Ok(current) => current,
        Err(Error::SubmissionOutcomeUnknown(_)) => show(client, id, health)?,
        Err(error) => return Err(error),
    };
    if unsent(&current["status"]) && submissions::dispatch_phase(&current).is_none() {
        return Err(Error::Submit(format!(
            "The server record shows no job has been sent yet. {id} is still {}. \
             Delivery may still be in progress. Recheck this run before resubmitting.",
            current["status"].as_str().unwrap_or("unsent")
        )));
    }
    observe(client, id, current, health)
}

/// The scheduler's state, normalized, from either kind of backend.
pub fn job_state(submission: &Value) -> Option<&str> {
    submission
        .pointer("/cloud_observation/observation/state")
        .or_else(|| submission.pointer("/execution/result/observation/status/state"))
        .and_then(Value::as_str)
}
fn finished(state: &str) -> bool {
    matches!(
        state,
        "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
    )
}
fn over(submission: &Value) -> bool {
    job_state(submission).is_some_and(finished)
}
/// The backend's own words when it gives them, such as PAI's `EnvPreparing`.
fn describe(submission: &Value) -> Option<String> {
    let state = job_state(submission)?;
    let cloud_obs = &submission["cloud_observation"]["observation"];
    let slurm_obs = submission
        .pointer("/execution/result/observation/status")
        .unwrap_or(&Value::Null);
    let own = cloud_obs["provider_state"]
        .as_str()
        .or_else(|| slurm_obs["raw_state"].as_str())
        .filter(|own| !own.eq_ignore_ascii_case(state));
    let pos_tag = cloud_obs
        .pointer("/queue/position")
        .and_then(Value::as_u64)
        .map(|p| format!("pos {p}"))
        .or_else(|| {
            let p = slurm_obs
                .pointer("/queue/position")
                .and_then(Value::as_u64)?;
            match slurm_obs
                .pointer("/queue/pending_total")
                .and_then(Value::as_u64)
            {
                Some(t) => Some(format!("pos {p}/{t}")),
                None => Some(format!("pos {p}")),
            }
        });
    let mut line = match (own, pos_tag) {
        (Some(own), Some(pt)) => format!("[job] {state} ({own}, {pt})"),
        (Some(own), None) => format!("[job] {state} ({own})"),
        (None, Some(pt)) => format!("[job] {state} ({pt})"),
        (None, None) => format!("[job] {state}"),
    };
    let reason = cloud_obs["queue"]["reason"]
        .as_str()
        .or_else(|| slurm_obs.pointer("/queue/reason").and_then(Value::as_str))
        .or_else(|| slurm_obs["reason"].as_str());
    if let Some(reason) = reason {
        line.push_str(&format!(": {reason}"));
    }
    Some(line)
}
/// A provider read for a cloud job, which is what brings its view up to date. Slurm's
/// view comes from background polling, and only `GET` overlays it.
fn refreshed(client: &Client, id: &str, current: Value, health: &Value) -> Result<Value, Error> {
    if current.get("cloud_observation").is_none() {
        return show(client, id, health);
    }
    submissions::plan(submissions::Command::Refresh { submission: id })
        .and_then(|plan| submissions::execute(client, &plan, health))?;
    show(client, id, health)
}
/// Whether the view carries state newer than the moment of submission.
fn reporting(submission: &Value) -> bool {
    submission.get("cloud_observation").is_some()
        || submission.get("native_scheduler_observation").is_some()
}
/// Read-only. Stopping here, for any reason, leaves the job running. A long job is only
/// ever watched longer: time alone is not a reason to stop, only having nothing to read.
fn follow(
    client: &Client,
    id: &str,
    current: Value,
    health: &Value,
    hooks: &mut Hooks<'_>,
) -> Value {
    (hooks.progress)("Ctrl-C stops watching; the job keeps running");
    let mut latest = current;
    let mut last = String::new();
    let mut failures = 0;
    let started = Instant::now();
    let mut changed = Instant::now();
    loop {
        // A cloud read that failed keeps the old state beside a diagnostic.
        let read = refreshed(client, id, latest.clone(), health).and_then(|value| {
            if value["cloud_observation"]["diagnostic"].is_null() {
                Ok(value)
            } else {
                Err(Error::Observation("the provider read failed"))
            }
        });
        match read {
            Ok(value) => {
                failures = 0;
                latest = value;
                if let Some(line) = describe(&latest).filter(|line| *line != last) {
                    (hooks.progress)(&line);
                    last = line;
                    changed = Instant::now();
                }
                if over(&latest) {
                    return latest;
                }
                if changed.elapsed() >= hooks.silence {
                    let why = if !reporting(&latest) {
                        Some(
                            "this server is not reporting the job's state, so it may have \
                             ended. Its background polling may be off",
                        )
                    } else {
                        None
                    };
                    if let Some(why) = why {
                        (hooks.progress)(&format!("stopped watching: {why}"));
                        latest["watching_stopped"] = json!(true);
                        return latest;
                    }
                }
            }
            Err(_) if failures < READ_FAILURES => failures += 1,
            Err(_) => {
                (hooks.progress)(
                    "stopped watching: the status cannot be read. The job keeps running",
                );
                latest["watching_stopped"] = json!(true);
                return latest;
            }
        }
        let is_agent = latest
            .pointer("/cloud_observation/observation/job_id")
            .or_else(|| latest.pointer("/cloud_observation/handle/job_id"))
            .and_then(Value::as_str)
            .is_some_and(|j| j.starts_with(ml_exp_core::cloud::agent::AGENT_JOB_ID_PREFIX));
        let elapsed = started.elapsed();
        let step = if is_agent {
            if elapsed < Duration::from_secs(60) {
                Duration::from_secs(2)
            } else {
                Duration::from_secs(5)
            }
        } else if elapsed < Duration::from_secs(30) {
            Duration::from_secs(3)
        } else if elapsed < Duration::from_secs(180) {
            Duration::from_secs(5)
        } else {
            hooks.follow_poll
        };
        std::thread::sleep(step.min(hooks.follow_poll));
    }
}
/// PAI names no preempted state: a reclaimed job reads as FAILED or CANCELLED. So say
/// so only where it can be true: not a job stopped by request, nor one the provider says
/// had no idle resources. `UseOversoldResource` decides when the provider reports it.
fn idle_note(allocation: Option<&str>, provider: &Value) -> Option<&'static str> {
    if provider["provider_state"] == "Stopped" {
        return None;
    }
    match provider["used_idle"].as_bool() {
        Some(false) => None,
        Some(true) => Some(
            "This job ran on idle resources. PAI does not report a preemption as such, so it \
             may have been reclaimed rather than have failed: see the reason below",
        ),
        None => allocation.filter(|name| *name != "guaranteed").map(|_| {
            "This job could use idle resources. PAI does not report a preemption as such, so \
             it may have been reclaimed rather than have failed: see the reason below"
        }),
    }
}
/// What the backend says went wrong, when a job ended without success.
fn explain_failure(
    client: &Client,
    project: &str,
    run: &str,
    allocation: Option<&str>,
    hooks: &mut Hooks<'_>,
) {
    let selection = observation::Selection {
        project: Some(project),
        run: Some(run),
        attempt: None,
    };
    if let Ok(value) = read::provider_diagnostics(client, None, selection, 40) {
        if let Some(note) = idle_note(allocation, &value["provider"]) {
            (hooks.progress)(note);
        }
        (hooks.progress)(&presentation::provider_diagnostics(&value));
    }
}
#[allow(clippy::too_many_arguments)]
fn watch(
    client: &Client,
    project: &str,
    run: &str,
    id: &str,
    allocation: Option<&str>,
    current: Value,
    health: &Value,
    hooks: &mut Hooks<'_>,
) -> Value {
    let mut current = current;
    let mut previous = None;
    let start = Instant::now();
    let mut failures = 0;
    while let Some(phase) = submissions::dispatch_phase(&current) {
        if previous != Some(phase) {
            (hooks.progress)(phase.label());
            previous = Some(phase);
        }
        if !hooks.follow {
            return current;
        }
        if start.elapsed() >= hooks.deadline || failures >= READ_FAILURES {
            current["watching_stopped"] = json!(true);
            return current;
        }
        std::thread::sleep(hooks.poll);
        match show(client, id, health) {
            Ok(next)
                if next["project"] == project
                    && next["run_id"] == run
                    && next["attempt_id"] == current["attempt_id"] =>
            {
                current = next;
                failures = 0;
            }
            _ => failures += 1,
        }
    }
    if !hooks.follow || current["status"] != "VERIFIED" {
        return current;
    }
    let latest = follow(client, id, current, health, hooks);
    if over(&latest) && job_state(&latest) != Some("SUCCEEDED") {
        explain_failure(client, project, run, allocation, hooks);
    }
    latest
}

fn outcome(
    spec: &Spec,
    identity: (&str, &str),
    state: &Path,
    submission: &Value,
    existing: bool,
) -> Value {
    let (run_id, preparation_id) = identity;
    let id = submission["submission_id"].as_str().unwrap_or_default();
    let state = state.display();
    let mut result = json!({
        "project": spec.project,
        "run_id": run_id,
        "preparation_id": preparation_id,
        "submission_id": id,
        "status": submission["status"],
        "job_state": job_state(submission),
        "job_over": over(submission),
        "watching_stopped": submission["watching_stopped"] == true,
        "already_submitted": existing,
        "state_file": state.to_string(),
        "next": ["ml-exp status", "ml-exp logs", "ml-exp results"],
    });
    describe_dispatch(submission, &mut result);
    result
}

fn describe_dispatch(submission: &Value, result: &mut Value) {
    if let Some(phase) = submissions::dispatch_phase(submission) {
        result["status"] = json!("SUBMITTING");
        result["dispatch_phase"] = json!(phase);
        result["next"] = json!([format!(
            "ml-exp status {}/{}",
            result["project"].as_str().unwrap_or_default(),
            result["run_id"].as_str().unwrap_or_default()
        )]);
    }
    if let Some(failure) = submission.get("delivery_failure") {
        result["delivery_failure"] = failure.clone();
    }
}

/// Why this command should not read as a success, even though its output is complete.
pub fn failure(value: &Value) -> Option<String> {
    if let Some(runs) = value["runs"].as_array() {
        return runs.iter().find_map(failure);
    }
    if let Ok(reason) = serde_json::from_value::<ml_exp_core::slurm::delivery::DeliveryFailure>(
        value["delivery_failure"].clone(),
    ) {
        return Some(reason.detail().into());
    }
    if value["status"] == "SUBMITTING"
        && value["watching_stopped"] != true
        && value["dispatch_phase"].is_string()
    {
        return None;
    }
    if value["job_over"] == true {
        return value["job_state"]
            .as_str()
            .filter(|state| *state != "SUCCEEDED")
            .map(|state| format!("the job ended {state}"));
    }
    if value["status"] != "VERIFIED" {
        return Some("the job is not confirmed yet; `ml-exp status` shows it".into());
    }
    (value["watching_stopped"] == true)
        .then(|| "stopped watching before the job ended; `ml-exp status` shows it".into())
}

/// Parse `[project/]run` and validate against any explicit `--project` flag.
pub fn split_project_run<'a>(
    explicit_project: Option<&'a str>,
    raw_run: &'a str,
) -> Result<(Option<&'a str>, &'a str), Error> {
    if let Some((proj, run)) = raw_run.split_once('/') {
        if proj.is_empty() || run.is_empty() || run.contains('/') {
            return Err(Error::Submit(format!(
                "invalid Run reference `{raw_run}`; use RUN or PROJECT/RUN"
            )));
        }
        if let Some(exp) = explicit_project {
            if exp != proj {
                return Err(Error::Submit(format!(
                    "--project `{exp}` conflicts with `{proj}/{run}`"
                )));
            }
        }
        Ok((Some(proj), run))
    } else {
        Ok((explicit_project, raw_run))
    }
}

/// Historical results must never overwrite the current submission pointer.
pub fn result_submission(
    client: &Client,
    directory: &Path,
    project: Option<&str>,
    default_project: Option<&str>,
    raw: &str,
    attempt: Option<&str>,
) -> Result<Latest, Error> {
    let Some(id) = attempt else {
        return latest(&sync_run_directory(
            client,
            directory,
            project,
            default_project,
            raw,
        )?);
    };
    identity::validate_attempt(id).map_err(|_| {
        Error::Submit("use --attempt attempt-001 (or another exact Attempt ID)".into())
    })?;
    let (inline, run) = split_project_run(project, raw)?;
    let project = inline
        .or(default_project)
        .map(str::to_owned)
        .or_else(|| {
            run_directory(directory, None, run)
                .ok()
                .and_then(|p| latest(&p).ok())
                .map(|l| l.project)
        })
        .ok_or_else(|| Error::Submit("specify PROJECT/RUN with --attempt".into()))?;
    let doc = client.get(&format!(
        "/api/experiments/{}/{}/submissions?attempt={id}",
        observation::segment(&project)?,
        observation::segment(run)?
    ))?;
    let action = doc["submissions"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|r| r["attempt_id"] == id && r["project"] == project && r["run_id"] == run)
        })
        .and_then(|r| r["submission_id"].as_str())
        .ok_or_else(|| Error::Submit(format!("no submission for {project}/{run}/{id}")))?;
    Ok(Latest {
        project,
        run_id: run.into(),
        submission_id: Some(action.into()),
        unsettled: false,
    })
}

/// Resolve a named Run (`RUN` or `PROJECT/RUN`) to its local record directory,
/// refreshing or populating from the server (`/api/experiments/{project}/{run}/submissions`)
/// so Runs created in another session or via auto-retry/continuation always work.
pub fn sync_run_directory(
    client: &Client,
    directory: &Path,
    explicit_project: Option<&str>,
    default_project: Option<&str>,
    raw_run: &str,
) -> Result<PathBuf, Error> {
    match lookup_named(
        client,
        directory,
        explicit_project,
        default_project,
        raw_run,
    )? {
        NamedRun::Record(dir) => Ok(dir),
        NamedRun::Unsubmitted {
            project,
            run,
            local_dir,
        } => local_dir.ok_or_else(|| {
            Error::Submit(format!(
                "Run `{project}/{run}` has no submission yet and no local record"
            ))
        }),
    }
}

enum NamedRun {
    Record(PathBuf),
    Unsubmitted {
        project: String,
        run: String,
        local_dir: Option<PathBuf>,
    },
}
fn lookup_named(
    client: &Client,
    directory: &Path,
    explicit_project: Option<&str>,
    default_project: Option<&str>,
    raw_run: &str,
) -> Result<NamedRun, Error> {
    let (inline_proj, run) = split_project_run(explicit_project, raw_run)?;
    identity::validate_id(run)
        .map_err(|_| Error::Submit(format!("{run} is not a valid Run name")))?;
    let local_dir = run_directory(directory, inline_proj.or(default_project), run).ok();
    let project = inline_proj
        .map(str::to_owned)
        .or_else(|| {
            local_dir
                .as_deref()
                .and_then(|d| latest(d).ok().map(|l| l.project))
        })
        .or_else(|| default_project.map(str::to_owned))
        .or_else(|| latest(directory).ok().map(|l| l.project))
        .ok_or_else(|| {
            Error::Submit(format!(
                "which Project holds `{run}`? Pass `{raw_run}` as PROJECT/RUN, set `project` in ml-exp.toml, or run `ml-exp config set --project P`"
            ))
        })?;
    identity::validate_id(&project)
        .map_err(|_| Error::Submit(format!("{project} is not a valid Project name")))?;

    let response = client.get(&format!(
        "/api/experiments/{}/{}/submissions",
        observation::segment(&project)?,
        observation::segment(run)?
    ));
    let resp = match response {
        Ok(doc) => doc,
        Err(err) => match local_dir {
            Some(dir) => {
                eprintln!("warning: submission lookup failed ({err}), using cached record");
                return Ok(NamedRun::Record(dir));
            }
            None => return Err(err),
        },
    };
    {
        if let Some(sub_id) = resp["submissions"]
            .as_array()
            .and_then(|arr| arr.last())
            .and_then(|row| row["submission_id"].as_str())
        {
            let rec = Latest {
                project: project.clone(),
                run_id: run.to_owned(),
                submission_id: Some(sub_id.to_owned()),
                unsettled: false,
            };
            let _ = ml_exp_io::create_private_dir(directory);
            let own = run_records(records_root(directory), &project, run);
            if let Ok(bytes) = serde_json::to_vec(&rec) {
                if std::fs::create_dir_all(&own).is_ok() {
                    let _ = ml_exp_io::write_atomic(&own.join(LATEST), &bytes, false);
                }
            }
            return Ok(NamedRun::Record(own));
        }
    }

    if resp["project"] != project
        || resp["run_id"] != run
        || !resp["submissions"].as_array().is_some_and(Vec::is_empty)
    {
        return Err(Error::Response);
    }
    Ok(NamedRun::Unsubmitted {
        project,
        run: run.to_owned(),
        local_dir,
    })
}

pub fn cancel_named(
    client: &Client,
    directory: &Path,
    explicit_project: Option<&str>,
    default_project: Option<&str>,
    raw_run: &str,
    hooks: Hooks<'_>,
) -> Result<(String, Value), Error> {
    let (project, run) = match lookup_named(
        client,
        directory,
        explicit_project,
        default_project,
        raw_run,
    )? {
        NamedRun::Record(dir) => {
            let record = latest(&dir)?;
            return Ok((record.run_id, cancel(client, &dir, hooks)?));
        }
        NamedRun::Unsubmitted { project, run, .. } => (project, run),
    };
    let health = client.health()?;
    if !health["capabilities"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "native-preparation-cancel.v1"))
    {
        return Err(Error::Submit(
            "server does not support cancelling a preparation before submission".into(),
        ));
    }
    let view = client.get(&format!(
        "/api/runs/{}/{}/preparation",
        observation::segment(&project)?,
        observation::segment(&run)?
    ))?;
    let id = cancellable_preparation(&view, &project, &run)?;
    if !(hooks.confirm)(&format!(
        "Cancel preparation for {project}/{run} before submission"
    ))? {
        return Err(Error::Observation("not cancelled; nothing was sent"));
    }
    let value = client.post(
        &format!(
            "/api/projects/{}/experiment-preparations/{id}/cancel",
            observation::segment(&project)?
        ),
        &json!({"confirmation":format!("CANCEL {id}"), "run_id":run}),
    )?;
    if value["project"] != project
        || value["run_id"] != run
        || value["preparation_id"] != id
        || value["status"] != "CANCELLED"
        || value["scheduler_submitted"] != false
    {
        return Err(Error::Response);
    }
    Ok((run, value))
}

fn cancellable_preparation<'a>(
    view: &'a Value,
    project: &str,
    run: &str,
) -> Result<&'a str, Error> {
    if view["project"] != project
        || view["run_id"] != run
        || view.get("submission") != Some(&Value::Null)
        || !view["attempt_id"].is_null()
        || view["scheduler_submitted"] != false
        || !(matches!(view["status"].as_str(), Some("PREPARED" | "PREPARING"))
            || view["status"] == "ABANDONED" && view["cancelled"] == true)
    {
        return Err(Error::Submit(
            "no pending preparation for this Run, check ml-exp status".into(),
        ));
    }
    view["preparation_id"]
        .as_str()
        .filter(|id| observation::named_hex(id, "preparation-", 32))
        .ok_or(Error::Response)
}

/// The default output for multi-seed batch submissions too.
pub fn report_any(value: &Value) -> String {
    if let Some(runs) = value.get("runs").and_then(Value::as_array) {
        let mut lines = vec![format!(
            "{} {} Runs in project {}:",
            if value["status"] == "SUBMITTING" {
                "Accepted"
            } else {
                "Submitted"
            },
            runs.len(),
            value["project"].as_str().unwrap_or("unknown")
        )];
        for r in runs {
            lines.push(format!(
                "  {} -> {} ({})",
                r["run_id"].as_str().unwrap_or("?"),
                r["job_state"]
                    .as_str()
                    .or_else(|| r["status"].as_str())
                    .unwrap_or("VERIFIED"),
                r["submission_id"].as_str().unwrap_or("-")
            ));
        }
        return lines.join("\n");
    }
    report(value)
}
/// Normalize short numeric attempt shorthands (`1` -> `attempt-001`, `02` -> `attempt-002`).
pub fn normalize_attempt_id(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(n) = trimmed.parse::<u32>() {
            if n > 0 {
                return format!("attempt-{n:03}");
            }
        }
    }
    trimmed.to_owned()
}

pub fn report(value: &Value) -> String {
    let text = |key: &str| value[key].as_str().unwrap_or_default();
    let confirmed = value["status"] == "VERIFIED";
    let run_id = text("run_id");
    let state = value["job_state"].as_str().unwrap_or(text("status"));
    if let Some(phase) = serde_json::from_value::<ml_exp_core::slurm::delivery::DispatchPhase>(
        value["dispatch_phase"].clone(),
    )
    .ok()
    .filter(|_| value["status"] == "SUBMITTING")
    {
        return format!(
            "Accepted {run_id} for background submission. {}.\n  ml-exp status {}/{run_id}",
            phase.label(),
            text("project")
        );
    }
    if confirmed && value["already_submitted"] == true && value["job_over"] == true {
        return format!(
            "Run '{run_id}' already ended ({state}); nothing new was sent.\n  hint: run `ml-exp retry {run_id}` to launch a new attempt, or pick a new Run name."
        );
    }
    let mut lines = vec![format!(
        "{} {}: {}",
        if !confirmed {
            "Sent, but not confirmed yet;"
        } else if value["already_submitted"] == true {
            "Already submitted"
        } else {
            "Submitted"
        },
        run_id,
        state
    )];
    lines.extend(
        value["next"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|next| format!("  {next}")),
    );
    lines.join("\n")
}

/// Freeze the evaluator runtime while resolving the training spec. A queue
/// entry must never follow an alias that changed after the user authorized it.
pub fn periodic_plan(
    spec: &Spec,
    config: &Map<String, Value>,
    catalog: &Value,
) -> Result<ml_exp_core::periodic::Plan, Error> {
    let rows = catalog["executors"].as_array().ok_or(Error::Response)?;
    let parent = choose(spec, rows)?;
    if parent["kind"] == "baremetal"
        || (parent["kind"] == "slurm"
            && (parent["capabilities"]["checkpoint_glob"] != true
                || parent["capabilities"]["oss_checkpoint_archive"] != true))
    {
        return Err(Error::Submit("periodic evaluation needs a trainer with checkpoint scanning and object-store archives".into()));
    }
    let mut raw = config.clone();
    let mut child = spec.clone();
    let target = if let Some(executor) = raw.get("executor").and_then(Value::as_str) {
        child.executor = executor.to_owned();
        let target = rows
            .iter()
            .find(|row| row["executor_id"] == executor)
            .ok_or_else(|| Error::Submit(format!("unknown evaluation executor {executor}")))?;
        if raw.contains_key("runtime") && raw.contains_key("runtime_id") {
            return Err(Error::Submit("specify only one evaluation runtime".into()));
        }
        child.runtime = Some(
            raw.remove("runtime")
                .or_else(|| raw.remove("runtime_id"))
                .and_then(|v| v.as_str().map(str::to_owned))
                .ok_or_else(|| {
                    Error::Submit("evaluation executor needs a prebuilt runtime".into())
                })?,
        );
        let (id, _) = select_prebuilt_runtime(&child, target)?.ok_or(Error::Response)?;
        raw.insert("runtime_id".into(), json!(id));
        target
    } else {
        parent
    };
    let plan: ml_exp_core::periodic::Plan = serde_json::from_value(Value::Object(raw))
        .map_err(|e| Error::Submit(format!("invalid [periodic_eval] ({e})")))?;
    if !plan.validate()
        || target["enabled"] == false
        || target["run_creation"] == false
        || (plan.gpus == 0 && matches!(target["kind"].as_str(), Some("slurm" | "baremetal")))
    {
        return Err(Error::Submit(
            "invalid periodic evaluation plan or unsupported evaluator".into(),
        ));
    }
    child.gpus = plan.gpus;
    child.cpus = Some(plan.cpus);
    child.memory_gb = Some(plan.memory_gb);
    child.walltime_seconds = plan.walltime_seconds;
    let actual = resources(
        &child,
        target["executor_id"].as_str().ok_or(Error::Response)?,
        &target["limits"],
    )?;
    if actual != (plan.gpus, plan.cpus, plan.memory_gb) {
        return Err(Error::Submit(format!(
            "periodic_eval must match the fixed executor size of {} GPUs, {} CPUs and {} GiB",
            actual.0, actual.1, actual.2
        )));
    }
    Ok(plan)
}

fn resolve_dynamic_spec(client: &Client, spec: &Spec) -> Result<Spec, Error> {
    if !spec.data.iter().any(|(_, v)| v.starts_with('@'))
        && !spec.extra.contains_key("_unresolved_resume_run")
        && !spec.extra.contains_key("_unresolved_fork_state")
        && !spec.extra.contains_key("_unresolved_mount_runs")
        && !spec.extra.contains_key("_unresolved_auto_upscale")
    {
        return Ok(spec.clone());
    }
    let mut next = spec.clone();
    next.data.clear();
    if spec.data.iter().any(|(_, v)| v.starts_with('@')) {
        let doc = client.get(&format!(
            "/api/projects/{}/dataset-aliases",
            observation::segment(&spec.project)?
        ))?;
        let aliases = doc["aliases"].as_object().ok_or(Error::Response)?;
        for (input_name, value) in &spec.data {
            if let Some(alias) = value.strip_prefix('@') {
                let asset = aliases.get(alias).and_then(Value::as_str).ok_or_else(|| {
                    Error::Submit(format!(
                        "dataset alias @{alias} does not exist in project {}; \
                         set one with `ml-exp data alias {alias} asset.HASH`",
                        spec.project
                    ))
                })?;
                next.data.push((input_name.clone(), asset.to_owned()));
            } else {
                next.data.push((input_name.clone(), value.clone()));
            }
        }
    } else {
        next.data = spec.data.clone();
    }
    if let Some(src_val) = next.extra.remove("_unresolved_resume_run") {
        let src_run = src_val.as_str().ok_or(Error::Response)?;
        let run_doc = client.get(&format!(
            "/api/runs/{}/{}",
            observation::segment(&spec.project)?,
            observation::segment(src_run)?
        ))?;
        let src_att = run_doc["current_attempt_id"]
            .as_str()
            .ok_or_else(|| Error::Submit(format!("Run {src_run} has no Attempt to resume from")))?;
        let ckpts_doc = client
            .get(&format!(
                "/api/runs/{}/{}/checkpoints",
                observation::segment(&spec.project)?,
                observation::segment(src_run)?
            ))
            .ok();
        if let Some(ckpt) = ckpts_doc
            .as_ref()
            .and_then(|d| d["checkpoints"].as_array())
            .and_then(|arr| arr.last())
        {
            if let Some(cid) = ckpt["checkpoint_id"].as_str() {
                let att = ckpt["attempt_id"].as_str().unwrap_or(src_att);
                next.extra.insert(
                    "resume_from".into(),
                    json!({"run_id": src_run, "attempt_id": att, "checkpoint_id": cid}),
                );
            }
        }
        next.extra.insert(
            "resume_state_from".into(),
            json!({"run_id": src_run, "attempt_id": src_att}),
        );
    }
    if next.extra.remove("_unresolved_auto_upscale").is_some() {
        let exec_max = client
            .get("/api/executors")
            .ok()
            .and_then(|doc| {
                let list = doc
                    .get("executors")
                    .and_then(Value::as_array)
                    .or_else(|| doc.as_array())?;
                list.iter()
                    .find(|e| {
                        e.get("executor").and_then(Value::as_str) == Some(spec.executor.as_str())
                            || e.get("id").and_then(Value::as_str) == Some(spec.executor.as_str())
                    })
                    .and_then(|e| {
                        e.pointer("/max_resources/gpus")
                            .or_else(|| e.get("max_gpus"))
                            .and_then(Value::as_u64)
                    })
            })
            .map(|g| g as u32)
            .unwrap_or_else(|| spec.gpus.max(8));
        if exec_max >= spec.gpus && exec_max > 0 {
            next.extra.insert("target_gpus".into(), json!(exec_max));
        }
    }
    if let Some(fork_val) = next.extra.remove("_unresolved_fork_state") {
        let (src_proj_opt, src_run) = if let Some(s) = fork_val.as_str() {
            (None, s.to_owned())
        } else {
            let p = fork_val
                .get("project")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let r = fork_val
                .get("run_id")
                .and_then(Value::as_str)
                .ok_or(Error::Response)?
                .to_owned();
            (p, r)
        };
        let lookup_proj = src_proj_opt.as_deref().unwrap_or(spec.project.as_str());
        let run_doc = client.get(&format!(
            "/api/runs/{}/{}",
            observation::segment(lookup_proj)?,
            observation::segment(&src_run)?
        ))?;
        let src_att = run_doc["current_attempt_id"].as_str().ok_or_else(|| {
            Error::Submit(format!(
                "Run {lookup_proj}/{src_run} has no Attempt to fork state from"
            ))
        })?;
        let mut obj = serde_json::Map::new();
        if let Some(p) = src_proj_opt.filter(|p| p != &spec.project) {
            obj.insert("project".into(), json!(p));
        }
        obj.insert("run_id".into(), json!(src_run));
        obj.insert("attempt_id".into(), json!(src_att));
        next.extra
            .insert("resume_state_from".into(), Value::Object(obj));
    }
    if let Some(mounts_val) = next.extra.remove("_unresolved_mount_runs") {
        let items = mounts_val.as_array().ok_or(Error::Response)?;
        let mut resolved = Vec::with_capacity(items.len());
        for item in items {
            let name = item["name"].as_str().ok_or(Error::Response)?;
            let src_proj_opt = item
                .get("project")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let src_run = item["run_id"].as_str().ok_or(Error::Response)?;
            let lookup_proj = src_proj_opt.as_deref().unwrap_or(spec.project.as_str());
            let run_doc = client.get(&format!(
                "/api/runs/{}/{}",
                observation::segment(lookup_proj)?,
                observation::segment(src_run)?
            ))?;
            let src_att = run_doc["current_attempt_id"].as_str().ok_or_else(|| {
                Error::Submit(format!(
                    "mounted Run {lookup_proj}/{src_run} has no Attempt"
                ))
            })?;
            let mut obj = serde_json::Map::new();
            obj.insert("name".into(), json!(name));
            if let Some(p) = src_proj_opt.filter(|p| p != &spec.project) {
                obj.insert("project".into(), json!(p));
            }
            obj.insert("run_id".into(), json!(src_run));
            obj.insert("attempt_id".into(), json!(src_att));
            resolved.push(Value::Object(obj));
        }
        next.extra.insert("mount_runs".into(), json!(resolved));
    }
    Ok(next)
}

pub fn run(
    client: &Client,
    spec: &Spec,
    state_directory: &Path,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.submission_health()?;
    let resolved = resolve_dynamic_spec(client, spec)?;
    let catalog = client.get("/api/executors").ok();
    let rows = catalog
        .as_ref()
        .and_then(|v| v["executors"].as_array())
        .map(Vec::as_slice);
    let prebuilt = match rows.and_then(|rows| choose(&resolved, rows).ok()) {
        Some(chosen) => select_prebuilt_runtime(&resolved, chosen)?,
        None => None,
    };
    let resolved = apply_path_prepend(&resolved, prebuilt.is_some());
    let dockerfile = if prebuilt.is_some() {
        None
    } else {
        Some(read_dockerfile(&resolved.directory, &resolved.dockerfile)?)
    };
    let archive = sources::pack_directory_with_excludes(&resolved.directory, &resolved.exclude)?;
    if let Some(warn) = archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES) {
        (hooks.progress)(&format!("WARNING: {warn}"));
    }
    run_with_archive(
        client,
        &resolved,
        dockerfile,
        prebuilt,
        rows,
        archive,
        &health,
        state_directory,
        hooks,
    )
}

fn executor_offline_reason(executor_id: &str, executor: &Value) -> Option<String> {
    if executor
        .pointer("/health/autoscale_ready")
        .and_then(Value::as_bool)
        == Some(true)
        || executor.pointer("/health/status").and_then(Value::as_str) == Some("STANDBY")
    {
        return None;
    }
    let is_offline = executor.get("online").and_then(Value::as_bool) == Some(false)
        || executor.pointer("/health/status").and_then(Value::as_str) == Some("OFFLINE");
    if !is_offline {
        return None;
    }
    if executor["kind"].as_str() == Some("agent") {
        return Some(format!(
            "agent executor '{executor_id}' is currently OFFLINE (no active agent session connected) — start your Colab/workstation agent (`ml-exp agent colab up` or `autoscale`), or set ML_EXP_ALLOW_OFFLINE=1 to pre-queue"
        ));
    }
    let since = executor
        .pointer("/health/offline_since")
        .and_then(Value::as_str)
        .map(|s| format!(" since {s}"))
        .unwrap_or_default();
    let err = executor
        .pointer("/health/last_error")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|e| format!(" ({e})"))
        .unwrap_or_default();
    Some(format!(
        "executor '{executor_id}' is currently OFFLINE (gateway unreachable{since}{err}) — choose an online executor via `--executor` or check `ml-exp backend --refresh {executor_id}` (set ML_EXP_ALLOW_OFFLINE=1 to override)"
    ))
}

fn backfill_hint(seconds: u64, executor: &Value) -> Option<String> {
    if executor["kind"] != "slurm"
        || executor["capabilities"]["backfill"]["scheduler_type"] != "sched/backfill"
    {
        return None;
    }
    let limit = format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    );
    let at_max = if executor["limits"]["walltime_seconds"] == seconds {
        " (executor maximum)"
    } else {
        ""
    };
    Some(format!(
        "Slurm backfill enabled. Requested time limit {limit}{at_max}. Shorter jobs using fewer GPUs may start sooner. Set --time to a realistic upper bound including setup, checkpointing and a safety margin. Slurm stops the job at the limit."
    ))
}

fn shared_storage_warnings(doc: &Value) -> Vec<String> {
    let s = &doc["shared_storage"];
    let mut warnings = Vec::new();
    for key in ["bytes", "inodes"] {
        let Some(free) = s[format!("fs_avail_{key}")].as_u64() else {
            continue;
        };
        let Some(total) = s[format!("fs_total_{key}")].as_u64() else {
            continue;
        };
        if total > 0
            && free <= total
            && (u128::from(free) * 10 < u128::from(total)
                || (key == "bytes" && free < 200 * 1024 * 1024 * 1024))
        {
            warnings.push(format!(
                "shared storage low ({free}/{total} {key} free in recent worker sample)"
            ));
        }
    }
    warnings
}

#[test]
fn shared_storage_warns_independently_at_three_percent_free() {
    let mut doc = json!({"shared_storage":{"fs_avail_bytes":300_u64<<30,"fs_total_bytes":10000_u64<<30,"fs_avail_inodes":3,"fs_total_inodes":100}});
    let warnings = preflight_capacity_warnings("cluster", None, 2, &doc);
    assert_eq!(warnings.len(), 2);
    assert!(warnings[1].contains("inodes"));
    doc["shared_storage"]["fs_avail_inodes"] = Value::Null;
    assert_eq!(shared_storage_warnings(&doc).len(), 1);
    assert!(shared_storage_warnings(&json!({})).is_empty());
}

fn preflight_capacity_warnings(
    chosen_id: &str,
    allocation: Option<&str>,
    gpus: u32,
    cap_doc: &Value,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let qs = cap_doc
        .pointer("/data/queue_summary")
        .or_else(|| cap_doc.get("queue_summary"));
    if allocation == Some("guaranteed") {
        let self_quota = qs.and_then(|q| q.get("self_quota").or_else(|| q.get("self")));
        if let Some(self_cap) = self_quota
            .and_then(|sq| sq.get("guaranteed_cap_gpus"))
            .and_then(Value::as_u64)
        {
            if u64::from(gpus) > self_cap {
                warnings.push(format!(
                    "requested {gpus} GPUs with --allocation guaranteed exceeds your personal guaranteed cap ({self_cap} GPUs) — this Run cannot start in guaranteed mode; use --allocation auto, --allocation allow_idle, or --gpus <= {self_cap}"
                ));
            } else {
                let self_free = self_quota
                    .and_then(|sq| sq.get("free_gpus"))
                    .and_then(Value::as_u64)
                    .or_else(|| {
                        self_quota
                            .and_then(|sq| sq.get("guaranteed_running_gpus"))
                            .and_then(Value::as_u64)
                            .map(|running| self_cap.saturating_sub(running))
                    });
                if let Some(free) = self_free.filter(|&free| u64::from(gpus) > free) {
                    warnings.push(format!(
                        "requested {gpus} guaranteed GPUs but only {free}/{self_cap} personal guaranteed GPU(s) free right now — will queue unless using --allocation auto or allow_idle"
                    ));
                }
            }
        }
        if let (Some(pool_free), Some(pool_total), Some(pool_used)) = (
            qs.and_then(|q| q.get("workspace_guaranteed_free_gpus"))
                .and_then(Value::as_u64)
                .filter(|&pf| u64::from(gpus) > pf),
            qs.and_then(|q| q.get("workspace_guaranteed_total_gpus"))
                .and_then(Value::as_u64),
            qs.and_then(|q| q.get("workspace_guaranteed_gpus"))
                .and_then(Value::as_u64),
        ) {
            warnings.push(format!(
                "requested {gpus} guaranteed GPUs but shared sub-quota pool only has {pool_free}/{pool_total} guaranteed GPU(s) remaining ({pool_used}/{pool_total} in use across team) — will queue on GuaranteedCheckSelfFail unless using --allocation auto or allow_idle"
            ));
        }
    }
    if gpus > 0 {
        let slot_key = match gpus {
            1 => Some("1"),
            2 => Some("2"),
            3..=4 => Some("4"),
            5..=8 => Some("8"),
            _ => None,
        };
        if let Some(sk) = slot_key {
            let slot_count = qs
                .and_then(|q| {
                    q.pointer(&format!("/slots_by_gpus/{sk}"))
                        .or_else(|| q.pointer(&format!("/slots_now/{sk}")))
                })
                .and_then(Value::as_u64);
            if slot_count == Some(0) {
                warnings.push(format!(
                    "{chosen_id} currently has 0 immediate {sk}-GPU slot(s) free (job will queue)"
                ));
            }
        }
    }
    if let Some(avail) = cap_doc
        .pointer("/data/storage/fs_avail_bytes")
        .or_else(|| cap_doc.pointer("/storage/fs_avail_bytes"))
        .and_then(Value::as_u64)
    {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        const TIB: f64 = 1024.0 * GIB;
        let total = cap_doc
            .pointer("/data/storage/fs_total_bytes")
            .or_else(|| cap_doc.pointer("/storage/fs_total_bytes"))
            .and_then(Value::as_u64);
        let is_agent = cap_doc.pointer("/data/kind").and_then(Value::as_str) == Some("agent")
            || cap_doc.pointer("/data/agent").is_some();
        let warn_bytes: u64 = if is_agent {
            20 * 1024 * 1024 * 1024
        } else {
            200 * 1024 * 1024 * 1024
        };
        let pct_low = !is_agent && total.is_some_and(|t| t > 0 && (avail as f64 / t as f64) < 0.10);
        if avail < warn_bytes || pct_low {
            let total_str = total
                .map(|t| format!(" / {:.2} TiB", t as f64 / TIB))
                .unwrap_or_default();
            warnings.push(format!(
                "{chosen_id} storage low ({:.1} GiB free{total_str}) — package_publication may hit ENOSPC; run `ml-exp purge --failed --older-than 1d` or `ml-exp storage`",
                avail as f64 / GIB
            ));
        }
    }
    warnings.extend(shared_storage_warnings(cap_doc));
    warnings
}

fn agent_version_supports_shared_mounts(ver: &str) -> bool {
    let mut parts = ver.trim().trim_start_matches('v').split('.');
    let major = parts.next().and_then(|s| s.parse::<u32>().ok());
    let minor = parts.next().and_then(|s| s.parse::<u32>().ok());
    match (major, minor) {
        (Some(maj), Some(min)) => (maj, min) >= (0, 29),
        _ => false,
    }
}

fn pre_029_agent_session_version(cap_doc: &Value) -> Option<String> {
    if cap_doc.pointer("/data/kind").and_then(Value::as_str) != Some("agent") {
        return None;
    }
    let sessions = cap_doc
        .pointer("/data/agent/sessions")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())?;
    if sessions.iter().any(|s| {
        s["agent_version"]
            .as_str()
            .is_some_and(agent_version_supports_shared_mounts)
    }) {
        return None;
    }
    sessions
        .iter()
        .find_map(|s| s["agent_version"].as_str().map(str::to_owned))
}

fn validate_environment(spec: &Spec) -> Result<(), Error> {
    if let Some(key) = ml_exp_core::environment::invalid_key(&spec.env) {
        let key = if key.len() <= 128 && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            key
        } else {
            "<invalid name>"
        };
        return Err(Error::Submit(format!(
            "invalid or reserved environment variable `{key}`; remove this --env entry. The worker sets platform variables automatically"
        )));
    }
    Ok(())
}
fn validate_glob_executor(spec: &Spec, executor_id: &str, executor: &Value) -> Result<(), Error> {
    if executor["kind"] == "slurm"
        && spec.extra.contains_key("checkpoint_glob")
        && (executor["capabilities"]["checkpoint_glob"] != true
            || (spec.extra.get("checkpoint_archive").and_then(Value::as_str) != Some("off")
                && executor["capabilities"]["oss_checkpoint_archive"] != true))
    {
        return Err(Error::Submit(format!(
            "{executor_id} (Slurm) does not support --checkpoint-glob with the requested archive policy. Check executor capabilities or choose a scanning executor."
        )));
    }
    Ok(())
}

// Only consult the already fetched catalog for a frozen, unsent preparation.
// A family prefix may now resolve to a different executor.
fn validate_saved_glob(spec: &Spec, id: &str, catalog: Option<&[Value]>) -> Result<(), Error> {
    if !spec.extra.contains_key("checkpoint_glob") {
        return Ok(());
    }
    let executor = catalog
        .and_then(|rows| rows.iter().find(|row| row["executor_id"] == id))
        .filter(|row| row["kind"].as_str().is_some_and(|kind| !kind.is_empty()))
        .ok_or_else(|| {
            Error::Submit(format!(
                "cannot verify --checkpoint-glob support for saved executor {id}; nothing was sent"
            ))
        })?;
    validate_glob_executor(spec, id, executor)
}

fn validate_executor_inputs(spec: &Spec, executor_id: &str, executor: &Value) -> Result<(), Error> {
    validate_environment(spec)?;
    if executor.pointer("/capabilities/agent/sdk_ready") == Some(&Value::Bool(false)) {
        return Err(Error::Submit(format!(
            "{executor_id} has no available agent with metrics SDK support (>= 0.39.0); run `ml-exp agent upgrade {executor_id}` and wait for reconnection"
        )));
    }
    let ht_run = executor
        .pointer("/capabilities/launcher")
        .and_then(Value::as_str)
        == Some("ht-run");
    if ht_run || matches!(executor["kind"].as_str(), Some("slurm" | "baremetal")) {
        ml_exp_core::slurm::managed::resolve_argv(
            &spec.command,
            spec.extra.get("torchrun").and_then(Value::as_bool) == Some(true),
            spec.gpus,
            ht_run,
            &spec.env,
        )
        .map_err(|reason| Error::Submit(reason.into()))?;
    }
    if ht_run
        && (!spec.shared_datasets.is_empty()
            || (!spec.data.is_empty()
                && executor["capabilities"]["dataset_access"] != "sealed-files"))
    {
        return Err(Error::Submit(format!(
            "{executor_id} uses ht-run, which cannot bind --shared-data read-only. Use --data on an executor with managed dataset support"
        )));
    }
    validate_glob_executor(spec, executor_id, executor)?;
    if spec.shared_datasets.is_empty() {
        return Ok(());
    }
    let available_shared = executor
        .pointer("/capabilities/shared_datasets")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    for wanted in &spec.shared_datasets {
        if !available_shared
            .iter()
            .any(|d| d["name"].as_str().is_some_and(|n| n == wanted))
        {
            let names: Vec<&str> = available_shared
                .iter()
                .filter_map(|d| d["name"].as_str())
                .collect();
            let avail_note = if names.is_empty() {
                "none registered on this executor".to_owned()
            } else {
                format!("available: {}", names.join(", "))
            };
            return Err(Error::Submit(format!(
                "shared dataset `{wanted}` is not registered on {executor_id} ({avail_note}; run `ml-exp data ls --shared`)"
            )));
        }
    }
    Ok(())
}

fn run_executor_from_doc(run_doc: &Value) -> Option<&str> {
    run_doc
        .pointer("/evidence/scheduler/detail/backend")
        .or_else(|| run_doc.pointer("/native_submission/preflight_summary/backend"))
        .or_else(|| run_doc.pointer("/manifest/metadata/backend/executor"))
        .or_else(|| run_doc.pointer("/backend/executor"))
        .or_else(|| run_doc.pointer("/scheduler/backend"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_preflight_resume(
    project: &str,
    src_run: &str,
    resolved_attempt: &str,
    checkpoint_id: &str,
    source_executor: Option<&str>,
    target_executor: &str,
    target_exec_doc: &Value,
    attempt_ckpts_doc: &Value,
    warnings: &mut Vec<String>,
) -> Result<Value, Error> {
    let ckpt_entry = attempt_ckpts_doc
        .get("checkpoints")
        .and_then(Value::as_array)
        .and_then(|rows| {
            rows.iter()
                .find(|row| row["checkpoint_id"].as_str() == Some(checkpoint_id))
        })
        .ok_or_else(|| {
            Error::Submit(format!(
                "--resume-from checkpoint `{checkpoint_id}` was not found in `{project}/{src_run}/{resolved_attempt}`"
            ))
        })?;
    let step = ckpt_entry["step"].as_u64();
    let oss_archived = attempt_ckpts_doc
        .get("archives")
        .and_then(|m| m.get(checkpoint_id))
        .is_some_and(|v| !v.is_null());
    let state_purged = attempt_ckpts_doc
        .pointer("/state_purge/status")
        .and_then(Value::as_str)
        == Some("PURGED");
    let cross_executor = source_executor.is_some_and(|src| src != target_executor);
    let target_kind = target_exec_doc["kind"].as_str().unwrap_or("cloud");
    let slurm_restore =
        target_kind == "slurm" && target_exec_doc["capabilities"]["oss_checkpoint_restore"] == true;
    let target_has_oss = slurm_restore
        || target_exec_doc.pointer("/capabilities/result_objects") == Some(&json!(true));

    if cross_executor {
        let src = source_executor.unwrap_or("unknown");
        if target_kind == "baremetal" || target_kind == "slurm" && !slurm_restore {
            return Err(Error::Submit(format!(
                "cross-executor --resume-from ({src} -> {target_executor}) is not supported on `{target_kind}` executors; target a cloud or agent executor with OSS checkpoint restore"
            )));
        }
        if !target_has_oss {
            return Err(Error::Submit(format!(
                "cross-executor --resume-from ({src} -> {target_executor}) requires OSS artifacts/checkpoint archiving enabled on the server"
            )));
        }
        if !oss_archived {
            return Err(Error::Submit(format!(
                "checkpoint `{checkpoint_id}` on `{src}` ({project}/{src_run}/{resolved_attempt}) is NOT archived in OSS; cross-executor --resume-from to `{target_executor}` requires a verified OSS archive receipt (would fail with CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED)"
            )));
        }
    } else if state_purged && !oss_archived {
        return Err(Error::Submit(format!(
            "checkpoint `{checkpoint_id}` ({project}/{src_run}/{resolved_attempt}) has its backend state/ purged and no verified OSS archive copy"
        )));
    } else if state_purged && oss_archived && !target_has_oss {
        warnings.push(format!(
            "checkpoint `{checkpoint_id}` backend state/ is purged; restore requires OSS artifacts enabled on the server"
        ));
    }

    let delivery = if cross_executor || state_purged || (slurm_restore && oss_archived) {
        "oss_archive"
    } else if oss_archived {
        "local_or_oss"
    } else {
        "local_storage"
    };
    Ok(json!({
        "run_id": src_run,
        "attempt_id": resolved_attempt,
        "checkpoint_id": checkpoint_id,
        "step": step,
        "source_executor": source_executor,
        "target_executor": target_executor,
        "cross_executor": cross_executor,
        "oss_archived": oss_archived,
        "state_purged": state_purged,
        "delivery": delivery,
    }))
}

fn check_mount_backend(source: &str, target: &str, catalog: &[Value]) -> Result<(), Error> {
    let storage_family = |id: &str| {
        catalog
            .iter()
            .find(|row| row["executor_id"] == id)
            .and_then(|row| row["kind"].as_str())
            .map(|kind| matches!(kind, "slurm" | "baremetal"))
    };
    if matches!((storage_family(source),storage_family(target)),(Some(a),Some(b)) if a!=b) {
        return Err(Error::Submit(format!(
            "--mount-run and --fork-state cannot share state between {source} and {target}. Use --resume-from RUN:CHECKPOINT with a verified OSS archive and read RESUME_DIR"
        )));
    }
    Ok(())
}

fn preflight_resume_check(
    client: &Client,
    spec: &Spec,
    target_executor: &str,
    target_exec_doc: &Value,
    catalog: &[Value],
    warnings: &mut Vec<String>,
) -> Result<Option<Value>, Error> {
    if let Some(mounts) = spec.extra.get("mount_runs").and_then(Value::as_array) {
        for mount in mounts {
            let project = mount["project"].as_str().unwrap_or(&spec.project);
            let run = mount["run_id"].as_str().ok_or(Error::Response)?;
            let doc = client.get(&format!(
                "/api/runs/{}/{}",
                observation::segment(project)?,
                observation::segment(run)?
            ))?;
            if let Some(source) = run_executor_from_doc(&doc).filter(|id| *id != target_executor) {
                check_mount_backend(source, target_executor, catalog)?;
            }
        }
    }
    if let Some(rf) = spec.extra.get("resume_from") {
        let src_run = rf
            .get("run_id")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Submit("--resume-from is missing run_id".into()))?;
        let ckpt_id = rf
            .get("checkpoint_id")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Submit("--resume-from is missing checkpoint_id".into()))?;
        ml_exp_core::checkpoints::validate_checkpoint_id(ckpt_id).map_err(|_| {
            Error::Submit(format!(
                "--resume-from checkpoint `{ckpt_id}` is not a valid checkpoint.<sha256> identity"
            ))
        })?;
        let run_doc = client
            .get(&format!(
                "/api/runs/{}/{}",
                observation::segment(&spec.project)?,
                observation::segment(src_run)?
            ))
            .map_err(|err| match err {
                Error::Http(f) if f.status == 404 => Error::Submit(format!(
                    "--resume-from source Run `{}/{src_run}` was not found",
                    spec.project
                )),
                other => other,
            })?;
        let source_executor = run_executor_from_doc(&run_doc);
        let resolved_attempt = match rf
            .get("attempt_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            Some(att) => att.to_owned(),
            None => {
                let ckpt_doc = client
                    .get(&format!(
                        "/api/runs/{}/{}/checkpoints/{}",
                        observation::segment(&spec.project)?,
                        observation::segment(src_run)?,
                        observation::segment(ckpt_id)?
                    ))
                    .map_err(|err| match err {
                        Error::Http(f) if f.status == 404 => Error::Submit(format!(
                            "--resume-from checkpoint `{ckpt_id}` was not found on Run `{}/{src_run}`",
                            spec.project
                        )),
                        other => other,
                    })?;
                ckpt_doc["attempt_id"]
                    .as_str()
                    .ok_or(Error::Response)?
                    .to_owned()
            }
        };
        let attempt_ckpts_doc = client.get(&format!(
            "/api/runs/{}/{}/attempts/{}/checkpoints",
            observation::segment(&spec.project)?,
            observation::segment(src_run)?,
            observation::segment(&resolved_attempt)?
        ))?;
        let info = evaluate_preflight_resume(
            &spec.project,
            src_run,
            &resolved_attempt,
            ckpt_id,
            source_executor,
            target_executor,
            target_exec_doc,
            &attempt_ckpts_doc,
            warnings,
        )?;
        return Ok(Some(info));
    }
    let Some(fork) = spec.extra.get("resume_state_from") else {
        return Ok(None);
    };
    let Some(src_run) = fork.get("run_id").and_then(Value::as_str) else {
        return Ok(None);
    };
    let src_proj = fork
        .get("project")
        .and_then(Value::as_str)
        .unwrap_or(&spec.project);
    let Ok(run_doc) = client.get(&format!(
        "/api/runs/{}/{}",
        observation::segment(src_proj)?,
        observation::segment(src_run)?
    )) else {
        return Ok(None);
    };
    if let Some(src_exec) = run_executor_from_doc(&run_doc).filter(|&src| src != target_executor) {
        check_mount_backend(src_exec, target_executor, catalog)?;
        warnings.push(format!(
            "cross-executor --fork-state ({src_exec} -> {target_executor}): RESUME_STATE_DIR only reads local shared storage on `{src_exec}` and will not copy files to `{target_executor}`; use --resume-from <run>:<checkpoint_id> for cross-executor OSS restore"
        ));
    }
    Ok(None)
}

/// Submit multiple seeds from a single local directory scan/pack (`--seeds 0,1,2`).
/// Validate configuration, Dockerfile, executor limits, datasets and live backend
/// capacity without uploading source, creating a preparation, or submitting a job.
pub fn preflight(client: &Client, base_spec: &Spec) -> Result<Value, Error> {
    preflight_with_seeds(client, base_spec, &[])
}

pub fn preflight_with_seeds(
    client: &Client,
    base_spec: &Spec,
    seeds: &[i64],
) -> Result<Value, Error> {
    let _health = client.submission_health()?;
    let spec = resolve_dynamic_spec(client, base_spec)?;
    let executors = client.get("/api/executors")?;
    let rows = executors["executors"].as_array().ok_or(Error::Response)?;
    let chosen = choose(&spec, rows)?;
    let chosen_id = chosen["executor_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    if std::env::var("ML_EXP_ALLOW_OFFLINE").as_deref() != Ok("1") {
        if let Some(msg) = executor_offline_reason(&chosen_id, chosen) {
            return Err(Error::Submit(msg));
        }
    }
    validate_executor_inputs(&spec, &chosen_id, chosen)?;
    let prebuilt = select_prebuilt_runtime(&spec, chosen)?;
    let spec = apply_path_prepend(&spec, prebuilt.is_some());
    let (base, prebuilt_runtime_id) = match prebuilt {
        Some((rt_id, image)) => (image, Some(rt_id)),
        None => {
            let dockerfile = read_dockerfile(&spec.directory, &spec.dockerfile)?;
            let mut requirement_files = Vec::new();
            for line in instructions(&dockerfile) {
                let mut words = line.splitn(2, char::is_whitespace);
                if !words
                    .next()
                    .is_some_and(|word| word.eq_ignore_ascii_case("RUN"))
                {
                    continue;
                }
                let command = words.next().unwrap_or_default();
                for segment in command.split([';', '&', '|']) {
                    let tokens: Vec<&str> = segment.split_whitespace().collect();
                    let executable = tokens.first().and_then(|word| word.rsplit('/').next());
                    let pip_install = executable.is_some_and(|name| {
                        (name.eq_ignore_ascii_case("pip") || name.eq_ignore_ascii_case("pip3"))
                            && tokens
                                .get(1)
                                .is_some_and(|word| word.eq_ignore_ascii_case("install"))
                    }) || executable.is_some_and(|name| {
                        name.eq_ignore_ascii_case("python") || name.eq_ignore_ascii_case("python3")
                    }) && tokens.windows(3).any(|triple| {
                        triple[0].rsplit('/').next().is_some_and(|name| {
                            name.eq_ignore_ascii_case("python")
                                || name.eq_ignore_ascii_case("python3")
                        }) && triple[1] == "-m"
                            && triple[2].eq_ignore_ascii_case("pip")
                    }) && tokens
                        .iter()
                        .any(|word| word.eq_ignore_ascii_case("install"));
                    if !pip_install {
                        continue;
                    }
                    for pair in tokens.windows(2) {
                        if (pair[0] == "-r" || pair[0] == "--requirement")
                            && !pair[1].is_empty()
                            && !std::path::Path::new(pair[1]).is_absolute()
                            && !pair[1]
                                .split('/')
                                .any(|part| part == ".." || part.is_empty())
                        {
                            let path = spec.directory.join(pair[1]);
                            if let Ok(body) = std::fs::read_to_string(path) {
                                requirement_files.push((pair[1].to_owned(), body, false));
                            }
                        }
                    }
                }
            }
            if let Some(path) = agent_requirements_path(&spec, chosen) {
                if let Ok(body) = std::fs::read_to_string(spec.directory.join(path)) {
                    requirement_files.push((path.to_owned(), body, true));
                }
            }
            let requirement_refs: Vec<(&str, &str, bool)> = requirement_files
                .iter()
                .map(|(path, body, implicit)| (path.as_str(), body.as_str(), *implicit))
                .collect();
            if let Some(message) =
                pytest_preflight_error(&spec.command, &dockerfile, &requirement_refs)
            {
                return Err(Error::Submit(message));
            }
            (base_image(&dockerfile)?, None)
        }
    };
    let (gpus, cpus, memory_gb) = resources(&spec, &chosen_id, &chosen["limits"])?;
    if gpus == 0 && matches!(chosen["kind"].as_str(), Some("slurm" | "baremetal")) {
        return Err(Error::Submit(format!(
            "{chosen_id} requires --gpus >= 1 (or --npus >= 1); this executor does not run CPU-only jobs"
        )));
    }
    let allocation = if matches!(
        chosen["kind"].as_str(),
        Some("slurm" | "baremetal" | "agent")
    ) {
        if let Some(sched) = spec.extra.get("scheduling") {
            let only_alloc = sched
                .as_object()
                .is_some_and(|m| m.len() == 1 && m.contains_key("allocation"));
            if only_alloc {
                let alloc_name = sched["allocation"].as_str().unwrap_or("allocation");
                eprintln!(
                    "note: ignoring PAI-only --allocation '{alloc_name}' on {} executor {chosen_id}",
                    chosen["kind"].as_str().unwrap_or("Slurm")
                );
            } else {
                return Err(Error::Submit(format!(
                    "{chosen_id} is a {} executor, which has no priority choice (hint: remove run.scheduling.priority when targeting {chosen_id})",
                    chosen["kind"].as_str().unwrap_or("Slurm")
                )));
            }
        }
        None
    } else {
        spec.extra
            .get("scheduling")
            .and_then(|s| s.get("allocation"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| chosen["default_allocation"].as_str().map(str::to_owned))
    };
    let backend = client
        .get(&format!("/api/backends/{chosen_id}/capacity"))
        .ok();
    let mut warnings = backend
        .as_ref()
        .map(|cap_doc| {
            preflight_capacity_warnings(&chosen_id, allocation.as_deref(), gpus, cap_doc)
        })
        .unwrap_or_default();
    let resume_from_info =
        preflight_resume_check(client, &spec, &chosen_id, chosen, rows, &mut warnings)?;
    let available_shared = chosen
        .pointer("/capabilities/shared_datasets")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut resolved_shared = Vec::new();
    for wanted in &spec.shared_datasets {
        if let Some(found) = available_shared
            .iter()
            .find(|d| d["name"].as_str().is_some_and(|n| n == wanted))
        {
            resolved_shared.push(json!({
                "name": wanted,
                "path": found["path"],
                "workspace_link": format!("./data/{wanted}"),
                "env_var": ml_exp_core::environment::shared_dataset_env_key(wanted),
                "available": true,
            }));
        }
    }
    if !spec.shared_datasets.is_empty() {
        if let Some(old_ver) = backend.as_ref().and_then(pre_029_agent_session_version) {
            warnings.push(format!(
                "shared dataset mount on {chosen_id} requires ml-exp-worker-rs >= 0.29.0, but online agent session reports {old_ver}; upgrade ml-exp-worker-rs on {chosen_id} before submitting"
            ));
        }
    }
    if let Ok(preflight_archive) =
        sources::pack_directory_with_excludes(&spec.directory, &spec.exclude)
    {
        if let Some(warn) = preflight_archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES)
        {
            warnings.push(warn);
        }
    }
    let is_torchrun = spec.extra.get("torchrun") == Some(&json!(true));
    let resolved_command = if is_torchrun {
        ml_exp_core::cloud::run::wrap_torchrun(&spec.command, gpus.max(1))
    } else {
        spec.command.clone()
    };
    let base_run_name = spec.run_id.clone().unwrap_or_else(|| "<auto>".into());
    let expanded_runs: Vec<String> = if seeds.is_empty() {
        Vec::new()
    } else if seeds.len() == 1 {
        vec![base_run_name.clone()]
    } else {
        seeds
            .iter()
            .map(|s| format!("{base_run_name}-s{s}"))
            .collect()
    };
    let candidate_names: Vec<&str> = if !expanded_runs.is_empty() {
        expanded_runs
            .iter()
            .map(String::as_str)
            .filter(|s| *s != "<auto>")
            .collect()
    } else if let Some(ref r) = spec.run_id {
        vec![r.as_str()]
    } else {
        Vec::new()
    };
    if let Ok(proj_seg) = observation::segment(&spec.project) {
        for rname in candidate_names {
            if let Ok(run_seg) = observation::segment(rname) {
                if let Ok(existing_run) = client.get(&format!("/api/runs/{proj_seg}/{run_seg}")) {
                    let st = existing_run["state"].as_str().unwrap_or("existing");
                    warnings.push(format!(
                        "Run '{rname}' already exists in project '{}' (state: {st}); submitting modified code or flags under the same name will fail with HTTP 409 RUN_ALREADY_EXISTS — use a new name (e.g. '{rname}-v2') or `ml-exp resume {rname} --update-code`",
                        spec.project
                    ));
                }
            }
        }
    }
    let data_rows: Vec<Value> = spec
        .data
        .iter()
        .map(|(name, asset_id)| json!({"name": name, "asset_id": asset_id}))
        .collect();
    let status_label = if warnings.iter().any(|w| {
        w.contains("exceeds your personal guaranteed cap")
            || w.contains("shared dataset")
            || w.contains("cross-executor")
            || w.contains("RUN_ALREADY_EXISTS")
    }) {
        "WARNING"
    } else {
        "OK"
    };
    let mut doc = json!({
        "preflight": status_label,
        "project": spec.project,
        "run_id": base_run_name,
        "executor": chosen_id,
        "kind": chosen["kind"],
        "gpus": gpus,
        "cpus": cpus,
        "memory_gb": memory_gb,
        "walltime_seconds": spec.walltime_seconds,
        "allocation": allocation,
        "torchrun": is_torchrun,
        "resolved_command": resolved_command,
        "dockerfile": if prebuilt_runtime_id.is_some() { Value::Null } else { json!(spec.dockerfile) },
        "runtime_id": prebuilt_runtime_id,
        "base_image": base,
        "data": data_rows,
        "warnings": warnings,
        "backend": backend,
    });
    if let Some(hint) = backfill_hint(spec.walltime_seconds, chosen) {
        doc["backfill_hint"] = json!(hint);
    }
    if chosen["capabilities"]["checkpoint_retention"] == true
        && spec.extra.contains_key("checkpoint_glob")
        && spec.extra.get("keep_state") != Some(&Value::Bool(true))
        && spec
            .extra
            .get("checkpoint_archive")
            .and_then(Value::as_str)
            .unwrap_or("all")
            == "all"
    {
        let seconds = if spec.extra.get("auto_purge_state_on_success") == Some(&Value::Bool(true)) {
            0
        } else {
            86400
        };
        doc["state_retention"] = json!({"keep_latest":2,"delay_seconds":seconds});
        warnings.push(format!("Managed Slurm keeps the latest two checkpoints locally after OSS verification. Eligible state is reclaimed {seconds}s after success and collection. Use --keep-state to retain it."));
        doc["warnings"] = json!(warnings);
    }
    doc["metrics_hint"] = if let Some(workspace) = spec.extra.get("workspace") {
        doc["workspace"] = workspace.clone();
        let filters = spec
            .extra
            .get("display")
            .and_then(Value::as_object)
            .into_iter()
            .flat_map(|m| m.values())
            .filter(|r| r["publish"] == false)
            .count();
        json!(format!(
            "log_train / log_val / log_eval with absolute steps. {} private scalar rules. W&B auto workspace {}. Compare related Runs with --group.",
            filters, workspace["auto_create"]
        ))
    } else {
        json!(
            "Use absolute steps and log_eval(tables=...) for detailed results. Try ml-exp init --template llm-training or ml-exp tracking suggest PROJECT/RUN."
        )
    };
    if !expanded_runs.is_empty() {
        doc["expanded_runs"] = json!(expanded_runs);
        doc["seeds"] = json!(seeds);
        doc["seed_delivery"] = json!(
            "frozen in request.seed metadata & run_id suffix `-s<SEED>` (pass explicit CLI arg if your script reads a flag)"
        );
    }
    if let Some(p) = spec.extra.get("periodic_eval") {
        doc["periodic_eval"] = p.clone();
    }
    if let Some(rf) = resume_from_info {
        doc["resume_from"] = rf;
    }
    if let Some(fork) = spec.extra.get("resume_state_from") {
        doc["fork_state"] = fork.clone();
    }
    if let Some(mounts) = spec.extra.get("mount_runs") {
        doc["mount_runs"] = mounts.clone();
    }
    if !resolved_shared.is_empty() {
        doc["shared_datasets"] = json!(resolved_shared);
    }
    Ok(doc)
}

pub fn run_seeds(
    client: &Client,
    base_spec: &Spec,
    seeds: &[i64],
    state_directory: &Path,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    if seeds.is_empty() || seeds.len() > 64 {
        return Err(Error::Submit("--seeds requires 1..=64 seeds".into()));
    }
    let health = client.submission_health()?;
    let resolved_base = resolve_dynamic_spec(client, base_spec)?;
    let catalog = client.get("/api/executors").ok();
    let rows = catalog
        .as_ref()
        .and_then(|v| v["executors"].as_array())
        .map(Vec::as_slice);
    let prebuilt = match rows.and_then(|rows| choose(&resolved_base, rows).ok()) {
        Some(chosen) => select_prebuilt_runtime(&resolved_base, chosen)?,
        None => None,
    };
    let resolved_base = apply_path_prepend(&resolved_base, prebuilt.is_some());
    let dockerfile = if prebuilt.is_some() {
        None
    } else {
        Some(read_dockerfile(
            &resolved_base.directory,
            &resolved_base.dockerfile,
        )?)
    };
    let first_archive =
        sources::pack_directory_with_excludes(&resolved_base.directory, &resolved_base.exclude)?;
    if let Some(warn) = first_archive.large_bundle_warning(sources::LARGE_BUNDLE_WARN_BYTES) {
        (hooks.progress)(&format!("WARNING: {warn}"));
    }
    let mut results = Vec::with_capacity(seeds.len());

    for &seed in seeds {
        let mut s = resolved_base.clone();
        s.seed = seed;
        if let Some(base_run) = &resolved_base.run_id {
            s.run_id = Some(if seeds.len() == 1 {
                base_run.clone()
            } else {
                format!("{base_run}-s{seed}")
            });
        }
        let archive = first_archive.try_clone()?;
        let sub_hooks = Hooks {
            confirm: hooks.confirm,
            progress: hooks.progress,
            poll: hooks.poll,
            deadline: hooks.deadline,
            silence: hooks.silence,
            follow: hooks.follow && seeds.len() == 1,
            follow_poll: hooks.follow_poll,
        };
        let out = run_with_archive(
            client,
            &s,
            dockerfile.clone(),
            prebuilt.clone(),
            rows,
            archive,
            &health,
            state_directory,
            sub_hooks,
        )?;
        results.push(out);
    }
    if results.len() == 1 {
        Ok(results.remove(0))
    } else {
        Ok(json!({
            "project": resolved_base.project,
            "submitted_count": results.iter().filter(|row|row["status"]=="VERIFIED").count(),
            "status": if results.iter().any(|row|row["status"]=="SUBMITTING"){"SUBMITTING"}else if results.iter().all(|row|row["status"]=="VERIFIED"){"VERIFIED"}else{"UNCONFIRMED"},
            "runs": results,
        }))
    }
}

fn login_shell_resets_path(spec: &Spec) -> bool {
    let sets_path = ["PATH", PATH_PREPEND_ENV]
        .iter()
        .any(|key| spec.env.contains_key(*key));
    let mut words = spec.command.iter().map(String::as_str);
    let shell = words
        .next()
        .and_then(|program| program.rsplit('/').next())
        .is_some_and(|name| matches!(name, "bash" | "sh" | "zsh" | "dash"));
    sets_path
        && shell
        && words
            .take_while(|word| word.starts_with('-'))
            .any(|word| word == "--login" || (!word.starts_with("--") && word[1..].contains('l')))
}

#[allow(clippy::too_many_arguments)]
fn run_with_archive(
    client: &Client,
    spec: &Spec,
    dockerfile: Option<String>,
    prebuilt: Option<(String, String)>,
    catalog: Option<&[Value]>,
    archive: sources::PreparedArchive,
    health: &Value,
    state_directory: &Path,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    if prebuilt.is_none() && !archive.paths.iter().any(|path| *path == spec.dockerfile) {
        return Err(Error::Submit(format!(
            "{} is not among the files to upload; it must be inside the directory, \
             and not ignored by .gitignore",
            spec.dockerfile
        )));
    }
    if login_shell_resets_path(spec) {
        (hooks.progress)(
            "WARNING: a login shell (`-l`) reads /etc/profile, which can replace the PATH from `path_prepend` or `--env PATH`. Use `bash -c` to keep it.",
        );
    }
    if spec.gpus > 1 && !spec.extra.contains_key("stall_timeout_seconds") {
        (hooks.progress)(
            "Tip: consider --stall-timeout for multi-GPU training if one rank stops making progress.",
        );
    }
    // Pre-submit storage & gateway health check (fast cached capacity read; 0 provider calls).
    let has_capacity = health["capabilities"]
        .as_array()
        .is_some_and(|values| values.iter().any(|v| v == "backend-capacity.v1"));
    if has_capacity {
        if let Ok(cap_doc) = client.get(&format!("/api/backends/{}/capacity", spec.executor)) {
            if std::env::var("ML_EXP_ALLOW_OFFLINE").as_deref() != Ok("1")
                && cap_doc.pointer("/data/agent/autoscale_ready") != Some(&json!(true))
                && (cap_doc["status"].as_str() == Some("OFFLINE")
                    || cap_doc["diagnostic"].as_str() == Some("BACKEND_OFFLINE"))
            {
                let err = cap_doc
                    .pointer("/gateway_health/last_error")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|e| format!(" ({e})"))
                    .unwrap_or_default();
                return Err(Error::Submit(format!(
                    "executor '{}' is currently OFFLINE (gateway unreachable{err}) — pick an online executor via `--executor` or check `ml-exp backend --refresh {}` (set ML_EXP_ALLOW_OFFLINE=1 to override)",
                    spec.executor, spec.executor
                )));
            }
            if std::env::var("ML_EXP_ALLOW_LOW_STORAGE").as_deref() != Ok("1") {
                for warning in shared_storage_warnings(&cap_doc) {
                    (hooks.progress)(&format!("WARNING: {} {warning}", spec.executor));
                }
                if let Some(avail) = cap_doc
                    .pointer("/data/storage/fs_avail_bytes")
                    .and_then(Value::as_u64)
                {
                    const GIB: u64 = 1024 * 1024 * 1024;
                    let is_agent =
                        cap_doc.pointer("/data/kind").and_then(Value::as_str) == Some("agent");
                    let (fail_gib, warn_gib) = if is_agent { (5, 20) } else { (50, 200) };
                    let avail_gib = avail as f64 / GIB as f64;
                    if avail < fail_gib * GIB {
                        return Err(Error::Submit(format!(
                            "storage critically low on {} ({avail_gib:.1} GiB free) — package_publication is likely to fail with ENOSPC; run `ml-exp purge --failed --older-than 1d` or `ml-exp storage` first (set ML_EXP_ALLOW_LOW_STORAGE=1 to override)",
                            spec.executor
                        )));
                    } else if avail < warn_gib * GIB {
                        (hooks.progress)(&format!(
                            "WARNING: {} storage low ({avail_gib:.1} GiB free); consider `ml-exp purge --failed --older-than 1d`",
                            spec.executor
                        ));
                    }
                }
            }
            if !spec.shared_datasets.is_empty() {
                if let Some(old_ver) = pre_029_agent_session_version(&cap_doc) {
                    return Err(Error::Submit(format!(
                        "executor '{}' is currently running ml-exp-worker-rs {old_ver} (< 0.29.0), which predates --shared-data mounting (DATASETS_JSON & ./data/<name>); upgrade ml-exp-worker-rs to >= 0.29.0 on that host and retry",
                        spec.executor
                    )));
                }
            }
        }
    }
    let name = spec
        .directory
        .canonicalize()
        .ok()
        .and_then(|path| path.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let identity = match (&prebuilt, &dockerfile) {
        (Some((runtime_id, image)), _) => {
            identify_prebuilt(spec, &archive.content_sha256, runtime_id, image, &name)?
        }
        (None, Some(df)) => identify(spec, &archive.content_sha256, df, &name)?,
        (None, None) => return Err(Error::Response),
    };
    ml_exp_io::create_private_dir(state_directory).map_err(|_| Error::Config)?;
    // The identity leaves the server out, and this state file belongs to one server.
    let server = canonical::digest(&json!(client.base_url())).map_err(|_| Error::Response)?;
    let state = state_directory.join(format!("{}-{}.json", identity.preparation_id, &server[..8]));
    let can_create_project = health["capabilities"]
        .as_array()
        .is_some_and(|values| values.iter().any(|v| v == "project-creation.v1"));
    let new_project = if can_create_project {
        let listed = client.get("/api/projects")?;
        !listed
            .as_array()
            .ok_or(Error::Response)?
            .iter()
            .any(|row| row["project"].as_str() == Some(spec.project.as_str()))
    } else {
        false
    };
    let saved = if new_project {
        None
    } else {
        let path = format!(
            "/api/projects/{}/experiment-preparations/{}",
            spec.project, identity.preparation_id
        );
        match client.get(&path) {
            Ok(view) => Some(view),
            Err(Error::Http(failure)) if failure.status == 404 => None,
            Err(error) => return Err(error),
        }
    };
    if let Some(view) = saved.as_ref().filter(|v| v["status"] == "ABANDONED") {
        return Err(Error::Submit(
            ml_exp_core::preparation::classify_pending(view, None).note,
        ));
    }
    // Before anything about today's executors can refuse: a job that exists stays reachable.
    if let Some(id) = saved
        .as_ref()
        .and_then(|view| view["submission"]["submission_id"].as_str())
    {
        let current = show(client, id, health)?;
        if may_exist(&current["status"]) || submissions::dispatch_phase(&current).is_some() {
            // A later `retry` of this Run stays its record; this must not move it back.
            let known = latest(&run_records(
                state_directory,
                &spec.project,
                &identity.run_id,
            ))
            .ok()
            .or_else(|| {
                latest(state_directory)
                    .ok()
                    .filter(|newest| newest.run_id == identity.run_id)
            })
            .filter(|record| record.submission_id.is_some());
            remember(
                state_directory,
                &known.unwrap_or_else(|| latest_for(spec, &identity.run_id, Some(id), false)),
            );
            let current = observe(client, id, current, health)?;
            let current = watch(
                client,
                &spec.project,
                &identity.run_id,
                id,
                saved
                    .as_ref()
                    .and_then(|view| view["frozen"]["allocation"].as_str()),
                current,
                health,
                &mut hooks,
            );
            return Ok(outcome(
                spec,
                (&identity.run_id, &identity.preparation_id),
                &state,
                &current,
                true,
            ));
        }
    }
    let (plan, delivery) = match &saved {
        Some(view) => {
            let plan = frozen(identity, view)?;
            validate_saved_glob(spec, &plan.executor, catalog)?;
            (
                plan,
                Delivery {
                    environment: None,
                    line: saved_environment(view, archive.paths.len()),
                },
            )
        }
        None => {
            let executors = client.get("/api/executors")?;
            let rows = executors["executors"]
                .as_array()
                .ok_or(Error::Response)?
                .as_slice();
            let executor = choose(spec, rows)?;
            validate_executor_inputs(
                spec,
                executor["executor_id"].as_str().unwrap_or(&spec.executor),
                executor,
            )?;
            let plan = resolve(spec, identity, executor)?;
            preflight_resume_check(
                client,
                spec,
                &plan.executor,
                executor,
                rows,
                &mut Vec::new(),
            )?;
            if executor["enabled"] != true || executor["run_creation"] != true {
                return Err(Error::Submit(format!(
                    "{} is not accepting new Runs",
                    plan.executor
                )));
            }
            if std::env::var("ML_EXP_ALLOW_OFFLINE").as_deref() != Ok("1") {
                if let Some(msg) = executor_offline_reason(&plan.executor, executor) {
                    return Err(Error::Submit(msg));
                }
            }
            let delivery = if plan.prebuilt_runtime_id.is_some() {
                Delivery {
                    environment: None,
                    line: format!(
                        "prebuilt image; {} code files delivered directly",
                        archive.paths.len()
                    ),
                }
            } else {
                deliver(
                    client,
                    spec,
                    &plan,
                    dockerfile.as_deref().unwrap_or_default(),
                    &archive,
                    executor,
                    !new_project,
                )?
            };
            (plan, delivery)
        }
    };
    if health["scheduler_mutations"] != true {
        return Err(Error::Observation(
            "the server does not allow submissions right now; nothing was sent",
        ));
    }
    let hint = catalog
        .and_then(|rows| rows.iter().find(|e| e["executor_id"] == plan.executor))
        .and_then(|e| backfill_hint(spec.walltime_seconds, e));
    if let Some(message) = &hint {
        (hooks.progress)(message);
    }
    let mut question = summary(spec, &plan, archive.paths.len(), &delivery.line);
    if new_project {
        if let Some((first, rest)) = question.split_once('\n') {
            question = format!(
                "{first}\n  project   {} (new project)\n{rest}",
                spec.project
            );
        }
    }
    if !(hooks.confirm)(&question)? {
        return Err(Error::Observation("not submitted; nothing was sent"));
    }
    if new_project {
        (hooks.progress)(&format!("creating project {}", spec.project));
        let create = crate::projects::plan(crate::projects::Command::Create {
            project: &spec.project,
            title: None,
        })?;
        crate::projects::execute(client, &create, health)?;
    }
    // Already prepared means already frozen. Otherwise the server has none, so a local
    // record from a request that never arrived must not stop this one.
    if saved.is_none() {
        let _ = std::fs::remove_file(&state);
        let (source_id, code_source_id) = if plan.prebuilt_runtime_id.is_some() {
            let code = publish(
                client,
                spec,
                archive,
                "Code",
                "uploading code",
                health,
                hooks.progress,
            )?;
            (code.clone(), Some(code))
        } else {
            match delivery.environment {
                Some(environment) => {
                    let code = publish(
                        client,
                        spec,
                        archive,
                        "Code",
                        "uploading code",
                        health,
                        hooks.progress,
                    )?;
                    let source = publish(
                        client,
                        spec,
                        environment,
                        "Dockerfile context",
                        "uploading what the Dockerfile uses",
                        health,
                        hooks.progress,
                    )?;
                    (source, Some(code))
                }
                None => {
                    let source = publish(
                        client,
                        spec,
                        archive,
                        "Source",
                        "uploading source",
                        health,
                        hooks.progress,
                    )?;
                    (source, None)
                }
            }
        };
        let request = request(spec, &plan, &source_id, code_source_id.as_deref())?;
        remember(
            state_directory,
            &latest_for(spec, &plan.run_id, None, false),
        );
        preparations::prepare(client, &spec.project, &request, &state, health)?;
    } else {
        remember(
            state_directory,
            &latest_for(spec, &plan.run_id, None, false),
        );
    }
    let auto_submit_armed = arm_auto_submit(client, &spec.project, &plan.preparation_id, health);
    let id = prepared(client, spec, &plan, health, auto_submit_armed, &mut hooks)?;
    remember(
        state_directory,
        &latest_for(spec, &plan.run_id, Some(&id), true),
    );
    (hooks.progress)("Requesting submission. If interrupted, check this run before resubmitting.");
    let current = send(client, &id, health)?;
    let was_already_submitted = current.get("scheduler_mutation_performed") == Some(&json!(false))
        || (saved.is_some() && over(&current));
    remember(
        state_directory,
        &latest_for(
            spec,
            &plan.run_id,
            Some(&id),
            current["status"] != "VERIFIED",
        ),
    );
    let current = watch(
        client,
        &spec.project,
        &plan.run_id,
        &id,
        plan.allocation.as_deref(),
        current,
        health,
        &mut hooks,
    );
    let mut report = outcome(
        spec,
        (&plan.run_id, &plan.preparation_id),
        &state,
        &current,
        was_already_submitted,
    );
    if let Some(message) = hint {
        report["backfill_hint"] = json!(message);
    }
    Ok(report)
}

/// Stop the latest job, after saying which one.
pub fn cancel(client: &Client, directory: &Path, hooks: Hooks<'_>) -> Result<Value, Error> {
    let health = client.health()?;
    let latest = latest(directory)?;
    let id = sent(&latest)?;
    let current = show(client, id, &health)?;
    let question = format!(
        "Cancel {} ({}), now {}",
        latest.run_id,
        current["attempt_id"].as_str().unwrap_or("unknown attempt"),
        describe(&current).unwrap_or_else(|| current["status"].to_string())
    );
    if !(hooks.confirm)(&question)? {
        return Err(Error::Observation("not cancelled; nothing was sent"));
    }
    submissions::execute(
        client,
        &submissions::plan(submissions::Command::Cancel {
            submission: id,
            confirmation: &format!("CANCEL {id}"),
        })?,
        &health,
    )
}

/// Run the latest Run again as a new Attempt, from a checkpoint or the start.
///
/// Repeating this must never start a further job by accident. A prepared Attempt that was
/// not sent is finished rather than replaced. If a send's outcome was never learned, the
/// repeat only finds out what happened. The server decides whether the last job has ended;
/// the client only refuses early where its own view is fresh.
pub fn retry(
    client: &Client,
    directory: &Path,
    checkpoint: Option<String>,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    use ml_exp_core::{
        checkpoints::Reference,
        first_submission::native::retry::{Request, StartFrom},
    };
    let health = client.health()?;
    let latest = latest(directory)?;
    let parent = sent(&latest)?.to_owned();
    let current = show(client, &parent, &health)?;
    let attempt = current["attempt_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    if current["status"] == "BLOCKED" {
        dispatch(client, &parent, &health)?;
        return Err(Error::Submit(format!(
            "{parent} is blocked; nothing was sent"
        )));
    }
    let existing_attempt = unsent(&current["status"]) || latest.unsettled;
    if checkpoint.is_some() && existing_attempt {
        return Err(Error::Submit(format!(
            "{attempt} of {} already exists and --checkpoint would not apply to it; \
             run `ml-exp retry` to finish it first",
            latest.run_id
        )));
    }
    let settled = |id: &str, unsettled: bool| Latest {
        project: latest.project.clone(),
        run_id: latest.run_id.clone(),
        submission_id: Some(id.to_owned()),
        unsettled,
    };
    let spend_of = |view: &Value| {
        view["preflight_summary"]["max_gpu_hours"]
            .as_f64()
            .unwrap_or(0.0)
    };
    let spend = spend_of(&current);
    let resources = current["preflight_summary"]["resources"].clone();
    if submissions::dispatch_phase(&current).is_some() {
        let current = watch(
            client,
            &latest.project,
            &latest.run_id,
            &parent,
            None,
            current,
            &health,
            &mut hooks,
        );
        return Ok(retried(&latest, &parent, &current, true));
    }
    let id = if unsent(&current["status"]) {
        let question = format!(
            "Send {} {attempt}, prepared but not sent yet\n  resources {resources}\n  spend     up to {spend} more GPU hours",
            latest.run_id,
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not submitted; nothing was sent"));
        }
        parent.clone()
    } else {
        // Anything unresolved is resolved first, and only what is confirmed can be followed.
        let current = observe(client, &parent, current, &health)?;
        if current["status"] != "VERIFIED" {
            remember(directory, &settled(&parent, true));
            return Err(Error::Submit(format!(
                "{attempt} of {} is {}: a job may exist and its outcome is unresolved. \
                 Nothing new was sent; try again later, or see `ml-exp run reconcile --help`",
                latest.run_id,
                current["status"].as_str().unwrap_or("unknown"),
            )));
        }
        if latest.unsettled {
            remember(directory, &settled(&parent, false));
            let current = watch(
                client,
                &latest.project,
                &latest.run_id,
                &parent,
                None,
                current,
                &health,
                &mut hooks,
            );
            return Ok(retried(&latest, &parent, &current, true));
        }
        let current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);
        if reporting(&current) && current.get("cloud_observation").is_some() && !over(&current) {
            return Err(Error::Submit(format!(
                "{attempt} of {} has not ended ({}); `ml-exp cancel` stops it",
                latest.run_id,
                job_state(&current).unwrap_or("unknown"),
            )));
        }
        let question = format!(
            "Run {} again after {attempt}, from {}\n  resources {resources}\n  spend     up to {spend} more GPU hours",
            latest.run_id,
            checkpoint
                .as_deref()
                .unwrap_or("the start it was frozen with"),
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not submitted; nothing was sent"));
        }
        let start = StartFrom {
            run_id: latest.run_id.clone(),
            attempt_id: attempt.clone(),
        };
        let request = Request {
            confirmation: String::new(),
            restart_from: checkpoint.is_none().then_some(start),
            // A checkpoint names its Attempt, and a server that can say which one
            // refuses a checkpoint of another Attempt by saying so.
            resume_from: checkpoint.map(|checkpoint_id| Reference {
                run_id: latest.run_id.clone(),
                attempt_id: if health["capabilities"]
                    .as_array()
                    .is_some_and(|caps| caps.iter().any(|v| v == submissions::RUN_CENTRIC))
                {
                    String::new()
                } else {
                    attempt.clone()
                },
                checkpoint_id,
            }),
            max_gpu_hours: spend,
            reason: REASON.into(),
        };
        submissions::execute(
            client,
            &submissions::plan(submissions::Command::Retry {
                submission: &parent,
                request: &request,
            })?,
            &health,
        )?;
        let prepared = submissions::execute(
            client,
            &submissions::plan(submissions::Command::Prepare {
                project: &latest.project,
                run: &latest.run_id,
                max_gpu_hours: spend,
                reason: REASON,
            })?,
            &health,
        )?;
        prepared["submission_id"]
            .as_str()
            .ok_or(Error::Response)?
            .to_owned()
    };
    remember(directory, &settled(&id, true));
    let current = send(client, &id, &health)?;
    remember(directory, &settled(&id, current["status"] != "VERIFIED"));
    let current = watch(
        client,
        &latest.project,
        &latest.run_id,
        &id,
        None,
        current,
        &health,
        &mut hooks,
    );
    Ok(retried(&latest, &id, &current, false))
}
#[derive(Default)]
pub struct RetryOverrides {
    pub new_run_id: Option<String>,
    pub gpus: Option<u32>,
    pub cpus: Option<u32>,
    pub memory_gb: Option<u32>,
    pub walltime_seconds: Option<u64>,
    pub allocation: Option<String>,
    pub priority: Option<u8>,
    pub retry_on_preempt: Option<u32>,
    pub max_continuations: Option<u32>,
    pub drain_grace_seconds: Option<u64>,
    pub stall_timeout_seconds: Option<u64>,
    pub min_gpus: Option<u32>,
    pub fallback_timeout_seconds: Option<u64>,
    pub target_gpus: Option<u32>,
    pub auto_upscale: bool,
    pub checkpoint: Option<String>,
    /// Optional local directory to pack and upload as a fresh code snapshot (`--update-code` / `--reupload-code`).
    pub reupload_code_dir: Option<PathBuf>,
    /// Extra path/glob exclusions when packing `reupload_code_dir`.
    pub exclude: Vec<String>,
    /// Optional target executor for cross-executor OSS checkpoint resume (e.g. `colab-a100` -> `pai-h200`).
    pub executor: Option<String>,
    /// Optional target runtime ID or prebuilt runtime alias when switching executors.
    pub runtime_id: Option<String>,
    /// Optional complete command replacement (`-- <CMD...>`).
    pub command: Option<Vec<String>>,
    /// Optional `KEY=VALUE` training hyperparameter overrides (`--override train.micro_batch_size=16`).
    pub overrides: Vec<String>,
    /// Optional environment variable overrides (`--env KEY=VALUE`).
    pub env: BTreeMap<String, String>,
    /// Explicitly start a fresh W&B Run instead of continuing the parent Run's W&B curve.
    pub new_wandb_run: bool,
}

impl RetryOverrides {
    pub fn has_shape_changes(&self) -> bool {
        self.new_run_id.is_some()
            || self.gpus.is_some()
            || self.cpus.is_some()
            || self.memory_gb.is_some()
            || self.walltime_seconds.is_some()
            || self.allocation.is_some()
            || self.priority.is_some()
            || self.retry_on_preempt.is_some()
            || self.max_continuations.is_some()
            || self.drain_grace_seconds.is_some()
            || self.stall_timeout_seconds.is_some()
            || self.min_gpus.is_some()
            || self.fallback_timeout_seconds.is_some()
            || self.target_gpus.is_some()
            || self.auto_upscale
            || self.reupload_code_dir.is_some()
            || self.executor.is_some()
            || self.runtime_id.is_some()
            || self.command.is_some()
            || !self.overrides.is_empty()
            || !self.env.is_empty()
            || self.new_wandb_run
    }
}

/// Continue an ended Run under a new immutable Run identity with updated resource or
/// scheduling overrides, reusing its built Runtime and inheriting `state/` on CPFS.
pub fn continue_with_overrides(
    client: &Client,
    state_directory: &Path,
    chosen_directory: &Path,
    overrides: RetryOverrides,
    mut hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest = latest(chosen_directory)?;
    let parent = sent(&latest)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);
    if reporting(&current) && current.get("cloud_observation").is_some() && !over(&current) {
        return Err(Error::Submit(format!(
            "{} has not ended ({}); `ml-exp cancel` stops it",
            latest.run_id,
            job_state(&current).unwrap_or("unknown"),
        )));
    }
    let code_source_id = match &overrides.reupload_code_dir {
        Some(dir) => {
            let mut merged_ex = crate::repo_config::RepoConfig::discover(dir)
                .map(|c| c.exclude)
                .unwrap_or_default();
            for pat in &overrides.exclude {
                if !merged_ex.contains(pat) {
                    merged_ex.push(pat.clone());
                }
            }
            let (sid, reused, archive) = crate::sources::ensure_published_directory(
                client,
                &latest.project,
                dir,
                &merged_ex,
                &health,
            )?;
            if let Some(warn) =
                archive.large_bundle_warning(crate::sources::LARGE_BUNDLE_WARN_BYTES)
            {
                (hooks.progress)(&format!("WARNING: {warn}"));
            }
            if reused {
                (hooks.progress)(&format!(
                    "Code: reused existing {} (0 B uploaded, {} files)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len()
                ));
            } else {
                (hooks.progress)(&format!(
                    "Code: uploaded {} ({} files, {:.2} MiB)",
                    &sid[..sid.len().min(20)],
                    archive.paths.len(),
                    archive.bytes as f64 / (1024.0 * 1024.0)
                ));
            }
            Some(sid)
        }
        None => None,
    };
    let effective_target_gpus = match overrides.target_gpus {
        Some(tg) => Some(tg),
        None if overrides.auto_upscale => Some(overrides.gpus.unwrap_or(8).max(8)),
        None => None,
    };
    let mut body = json!({
        "new_run_id": overrides.new_run_id,
        "gpus": overrides.gpus,
        "cpus": overrides.cpus,
        "memory_gb": overrides.memory_gb,
        "walltime_seconds": overrides.walltime_seconds,
        "allocation": overrides.allocation,
        "priority": overrides.priority,
        "retry_on_preempt": overrides.retry_on_preempt,
        "max_continuations": overrides.max_continuations,
        "drain_grace_seconds": overrides.drain_grace_seconds,
        "stall_timeout_seconds": overrides.stall_timeout_seconds,
        "min_gpus": overrides.min_gpus,
        "fallback_timeout_seconds": overrides.fallback_timeout_seconds,
        "checkpoint_id": overrides.checkpoint,
        "code_source_id": code_source_id,
        "executor": overrides.executor,
        "runtime_id": overrides.runtime_id,
    });
    if let Some(obj) = body.as_object_mut() {
        if current.get("cloud_observation").is_none() {
            obj.insert("parent_submission_id".into(), json!(parent));
        }
        if let Some(tg) = effective_target_gpus {
            obj.insert("target_gpus".into(), json!(tg));
        }
        if let Some(ref cmd) = overrides.command {
            obj.insert("command".into(), json!(cmd));
        }
        if !overrides.overrides.is_empty() {
            obj.insert("overrides".into(), json!(overrides.overrides));
        }
        if !overrides.env.is_empty() {
            obj.insert("env".into(), json!(overrides.env));
        }
        if overrides.new_wandb_run {
            obj.insert("new_wandb_run".into(), json!(true));
        }
    }
    let created = client.post(
        &format!(
            "/api/runs/{}/{}/continue-run",
            observation::segment(&latest.project)?,
            observation::segment(&latest.run_id)?
        ),
        &body,
    )?;
    let new_run = created["run_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    (hooks.progress)(&format!(
        "{} continues as new Run {new_run}. Changed resources or settings need a new Run; choose its name with --new-run.",
        latest.run_id
    ));
    let prepared = submissions::execute(
        client,
        &submissions::plan(submissions::Command::Prepare {
            project: &latest.project,
            run: &new_run,
            max_gpu_hours: match created.get("max_gpu_hours") {
                Some(hours) => hours
                    .as_f64()
                    .filter(|v| *v >= 0.0)
                    .ok_or(Error::Response)?,
                None => 0.0,
            },
            reason: "ml-exp retry continuation",
        })?,
        &health,
    )?;
    let id = prepared["submission_id"]
        .as_str()
        .ok_or(Error::Response)?
        .to_owned();
    let resources = &prepared["preflight_summary"]["resources"];
    let spend = prepared["preflight_summary"]["max_gpu_hours"]
        .as_f64()
        .unwrap_or(0.0);
    if prepared["status"] == "PREPARED" {
        let question = format!(
            "Continue {} as new Run {}\n  resources {resources}\n  spend     up to {spend} GPU hours",
            latest.run_id, new_run
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not submitted; nothing was sent"));
        }
    }
    let make_rec = |unsettled: bool| Latest {
        project: latest.project.clone(),
        run_id: new_run.clone(),
        submission_id: Some(id.clone()),
        unsettled,
    };
    remember(state_directory, &make_rec(true));
    let dispatched = if prepared["status"] == "PREPARED" {
        send(client, &id, &health)?
    } else {
        prepared
    };
    let final_rec = make_rec(dispatched["status"] != "VERIFIED");
    remember(state_directory, &final_rec);
    let watched = watch(
        client,
        &latest.project,
        &new_run,
        &id,
        overrides.allocation.as_deref(),
        dispatched,
        &health,
        &mut hooks,
    );
    Ok(retried(&final_rec, &id, &watched, false))
}

/// Pause an active Run by pinning `keep_state = true` (so backend `state/` is never
/// auto-purged while paused), cancelling the active Attempt, and waiting until stopped.
/// Resume anytime with `ml-exp resume <RUN>`.
pub fn pause(
    client: &Client,
    chosen_directory: &Path,
    cancel_timeout: Duration,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest_rec = latest(chosen_directory)?;
    let parent = sent(&latest_rec)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let mut current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);

    let keep_state_pinned =
        crate::purge_state::set_keep_state_for_submission(client, &parent, true).is_ok();

    let prev_state = job_state(&current).unwrap_or("UNKNOWN").to_owned();
    if !over(&current) {
        let question = format!(
            "Pause {} (currently {prev_state}): pin state/ and cancel active job",
            latest_rec.run_id
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not paused; nothing was changed"));
        }
        (hooks.progress)(&format!(
            "Pausing {} ({prev_state}) — pinning state/ and stopping job...",
            latest_rec.run_id
        ));
        let cancel_plan = submissions::plan(submissions::Command::Cancel {
            submission: &parent,
            confirmation: &format!("CANCEL {parent}"),
        })?;
        submissions::execute(client, &cancel_plan, &health)?;

        let deadline = Instant::now() + cancel_timeout;
        let poll_interval = Duration::from_secs(3);
        loop {
            let shown = show(client, &parent, &health)?;
            let shown = observe(client, &parent, shown, &health)?;
            current = refreshed(client, &parent, shown.clone(), &health).unwrap_or(shown);
            if over(&current) {
                break;
            }
            if Instant::now() >= deadline {
                return Err(Error::Submit(format!(
                    "timed out waiting for {} to stop after cancel (last state: {})",
                    latest_rec.run_id,
                    job_state(&current).unwrap_or("unknown")
                )));
            }
            std::thread::sleep(poll_interval);
        }
    }
    Ok(json!({
        "paused": true,
        "project": latest_rec.project,
        "run_id": latest_rec.run_id,
        "submission_id": parent,
        "previous_state": prev_state,
        "state": job_state(&current).unwrap_or("CANCELLED"),
        "keep_state_pinned": keep_state_pinned,
    }))
}

/// Gracefully cancel an active Run (if still running/queued), wait until it reaches a
/// terminal state, and automatically dispatch a continuation Run with updated shape/walltime
/// inheriting `STATE_DIR` -> `$RESUME_STATE_DIR`.
pub fn rescale(
    client: &Client,
    state_directory: &Path,
    chosen_directory: &Path,
    overrides: RetryOverrides,
    cancel_timeout: Duration,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest_rec = latest(chosen_directory)?;
    let parent = sent(&latest_rec)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let mut current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);

    let mut cancelled_active = false;
    if !over(&current) {
        let state_label = job_state(&current).unwrap_or("ACTIVE");
        let question = format!(
            "Rescale {} (currently {state_label}): cancel active job, wait for stop, and continue as a new Run",
            latest_rec.run_id
        );
        if !(hooks.confirm)(&question)? {
            return Err(Error::Observation("not rescaled; nothing was changed"));
        }
        (hooks.progress)(&format!(
            "Cancelling {} ({state_label}) before rescaling...",
            latest_rec.run_id
        ));
        let cancel_plan = submissions::plan(submissions::Command::Cancel {
            submission: &parent,
            confirmation: &format!("CANCEL {parent}"),
        })?;
        submissions::execute(client, &cancel_plan, &health)?;
        cancelled_active = true;

        let deadline = Instant::now() + cancel_timeout;
        let poll_interval = Duration::from_secs(3);
        loop {
            let shown = show(client, &parent, &health)?;
            let observed = observe(client, &parent, shown, &health)?;
            current = refreshed(client, &parent, observed.clone(), &health).unwrap_or(observed);
            if over(&current) {
                (hooks.progress)(&format!(
                    "{} stopped ({}); dispatching continuation...",
                    latest_rec.run_id,
                    job_state(&current).unwrap_or("TERMINAL")
                ));
                break;
            }
            if Instant::now() >= deadline {
                return Err(Error::Submit(format!(
                    "timed out waiting for {} to stop after cancel (last state: {}); \
                     re-run `ml-exp retry {}` once it reaches CANCELLED",
                    latest_rec.run_id,
                    job_state(&current).unwrap_or("unknown"),
                    latest_rec.run_id
                )));
            }
            std::thread::sleep(poll_interval);
        }
    }

    // If user already confirmed the rescale cancel step, don't prompt a second time.
    let mut result = if cancelled_active {
        let mut auto_confirm = |_: &str| Ok(true);
        let continue_hooks = Hooks {
            confirm: &mut auto_confirm,
            progress: hooks.progress,
            poll: hooks.poll,
            deadline: hooks.deadline,
            silence: hooks.silence,
            follow: hooks.follow,
            follow_poll: hooks.follow_poll,
        };
        continue_with_overrides(
            client,
            state_directory,
            chosen_directory,
            overrides,
            continue_hooks,
        )?
    } else {
        continue_with_overrides(client, state_directory, chosen_directory, overrides, hooks)?
    };
    if let Some(obj) = result.as_object_mut() {
        obj.insert("rescaled_from".into(), json!(latest_rec.run_id));
        obj.insert("cancelled_active".into(), json!(cancelled_active));
    }
    Ok(result)
}

/// Continue an ended or paused Run with updated resource/scheduling overrides, or automatically
/// perform a live graceful `rescale` if the Run is currently active on its scheduler.
pub fn resume_with_overrides(
    client: &Client,
    state_directory: &Path,
    chosen_directory: &Path,
    overrides: RetryOverrides,
    cancel_timeout: Duration,
    hooks: Hooks<'_>,
) -> Result<Value, Error> {
    let health = client.health()?;
    let latest_rec = latest(chosen_directory)?;
    let parent = sent(&latest_rec)?.to_owned();
    let current = show(client, &parent, &health)?;
    let current = observe(client, &parent, current, &health)?;
    let current = refreshed(client, &parent, current.clone(), &health).unwrap_or(current);
    let is_active = reporting(&current) && job_state(&current).is_some_and(|s| !finished(s));
    if is_active {
        rescale(
            client,
            state_directory,
            chosen_directory,
            overrides,
            cancel_timeout,
            hooks,
        )
    } else {
        continue_with_overrides(client, state_directory, chosen_directory, overrides, hooks)
    }
}

fn retried(latest: &Latest, id: &str, current: &Value, existing: bool) -> Value {
    let mut result = json!({
        "project": latest.project,
        "run_id": latest.run_id,
        "attempt_id": current["attempt_id"],
        "submission_id": id,
        "status": current["status"],
        "job_state": job_state(current),
        "job_over": over(current),
        "watching_stopped": current["watching_stopped"] == true,
        "already_submitted": existing,
        "next": ["ml-exp status", "ml-exp logs", "ml-exp results"],
    });
    describe_dispatch(current, &mut result);
    result
}

fn read_dockerfile(directory: &Path, name: &str) -> Result<String, Error> {
    let path = directory.join(name);
    let missing = || {
        Error::Submit(format!(
            "{} needs a Dockerfile starting with FROM IMAGE@sha256:DIGEST; \
             `docker buildx imagetools inspect IMAGE` prints the digest",
            directory.display()
        ))
    };
    if std::fs::metadata(&path).map_err(|_| missing())?.len() > DOCKERFILE_LIMIT {
        return Err(Error::Submit("the Dockerfile exceeds 256 KiB".into()));
    }
    std::fs::read_to_string(&path).map_err(|_| missing())
}

/// Whether the code leaves the image, and how the question puts it. `environment` is the
/// archive to build from when it does, and the whole directory is the code either way.
struct Delivery {
    environment: Option<sources::PreparedArchive>,
    line: String,
}
/// Decided only by the directory and the executor, so a repeat decides the same.
#[allow(clippy::too_many_arguments)]
fn deliver(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    dockerfile: &str,
    archive: &sources::PreparedArchive,
    executor: &Value,
    project_exists: bool,
) -> Result<Delivery, Error> {
    use dockerfile::Split;
    let files = archive.paths.len();
    let delivery = &executor["capabilities"]["code_delivery"];
    // An earlier server names only the worker, and its Runtimes are named by that.
    let worker = delivery["runtime_identity"]
        .as_str()
        .or(delivery["worker_sha256"].as_str());
    let mib = |bytes: u64| bytes / (1024 * 1024);
    let split = match worker {
        None => Split::Whole("this executor keeps code in the image".into()),
        // Too large to go with a job is no reason to stop one that works from the image.
        Some(_) if archive.expanded_bytes > ml_exp_core::sources::MAX_CODE_BYTES => {
            Split::Whole(format!(
                "the code is {} MiB and only {} MiB can go with a job; move large files to data \
                 with `ml-exp data upload` to stop rebuilding on every change",
                mib(archive.expanded_bytes),
                mib(ml_exp_core::sources::MAX_CODE_BYTES),
            ))
        }
        Some(_) if !sources::listing_fits(&archive.paths) => {
            Split::Whole("the list of files is too long to go with a job".into())
        }
        Some(_) if spec.extra.contains_key("data_preparation") => {
            Split::Whole("data_preparation needs its code in the image".into())
        }
        Some(_) => dockerfile::split(dockerfile, &spec.dockerfile, &archive.paths),
    };
    let built_from = match &split {
        Split::Files(paths) => paths.as_slice(),
        Split::Whole(_) => archive.paths.as_slice(),
    };
    let reused = project_exists
        && worker.is_some_and(|worker| environment_ready(client, spec, plan, built_from, worker));
    Ok(match split {
        Split::Files(paths) => {
            let line = if reused {
                format!("reused; {files} code files go with the job")
            } else {
                format!(
                    "will be built if needed from {} files; {files} code files go with the job",
                    paths.len()
                )
            };
            Delivery {
                environment: Some(sources::pack_subset(
                    archive,
                    &paths,
                    (spec.dockerfile.as_str(), dockerfile),
                )?),
                line,
            }
        }
        Split::Whole(why) => Delivery {
            environment: None,
            line: if reused {
                format!("reused; its {files} files hold the code, because {why}")
            } else if worker.is_none() {
                format!("built with the code, {files} files, because {why}")
            } else {
                format!("will be built if needed with the code, {files} files, because {why}")
            },
        },
    })
}
/// Only for the question, so anything it cannot learn reads as a build to come.
fn environment_ready(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    files: &[String],
    worker: &str,
) -> bool {
    let id = sources::local_source_id(&spec.directory, files)
        .ok()
        .and_then(|source_id| {
            build::Definition {
                source_id,
                executor: plan.executor.clone(),
                base_image: plan.base_image.clone(),
                dockerfile: spec.dockerfile.clone(),
            }
            .offered_id(&spec.project, worker)
            .ok()
        });
    id.is_some_and(|id| {
        client
            .get(&format!("/api/projects/{}/runtimes/{id}", spec.project))
            .is_ok_and(|view| view["status"] == "READY")
    })
}
/// A saved preparation already decided, and the server has what it decided.
fn saved_environment(view: &Value, files: usize) -> String {
    let state = if view["runtime"]["status"] == "READY" {
        "reused"
    } else {
        "is being built"
    };
    if view["frozen"]["code_source_id"].is_string() {
        format!("{state}; {files} code files go with the job")
    } else {
        format!("{state}; its {files} files hold the code")
    }
}

fn format_upload_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * KIB;
    if (bytes as f64) >= MIB {
        format!("{:.2} MiB", bytes as f64 / MIB)
    } else if (bytes as f64) >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_archive_publish_progress(
    label: &str,
    source_id: &str,
    files: usize,
    bytes: u64,
    reused: bool,
) -> String {
    let short = &source_id[..source_id.len().min(20)];
    let file_noun = if files == 1 { "file" } else { "files" };
    if reused {
        format!("{label}: reused existing {short} ({files} {file_noun} unchanged, 0 B uploaded)")
    } else {
        let sz = format_upload_bytes(bytes);
        format!("{label}: uploaded new {short} ({files} {file_noun}, {sz} uploaded)")
    }
}

/// Identical bytes have one receipt, so a previous upload is simply reused.
fn publish(
    client: &Client,
    spec: &Spec,
    archive: sources::PreparedArchive,
    label: &str,
    what: &str,
    health: &Value,
    progress: &mut dyn FnMut(&str),
) -> Result<String, Error> {
    let files = archive.paths.len();
    let bytes = archive.bytes;
    let receipt = match sources::lookup_archive(client, &spec.project, &archive.sha256, health) {
        Ok(receipt) => {
            if let Some(sid) = receipt["source_id"].as_str() {
                progress(&format_archive_publish_progress(
                    label, sid, files, bytes, true,
                ));
            }
            receipt
        }
        Err(Error::Http(failure)) if failure.status == 404 => {
            progress(what);
            let plan = sources::plan_archive(&spec.project, &archive.sha256, bytes)?;
            let uploaded = sources::upload(client, &plan, archive.file, health)?;
            if let Some(sid) = uploaded["source_id"].as_str() {
                progress(&format_archive_publish_progress(
                    label, sid, files, bytes, false,
                ));
            }
            uploaded
        }
        Err(error) => return Err(error),
    };
    receipt["source_id"]
        .as_str()
        .map(str::to_owned)
        .ok_or(Error::Response)
}

/// Repeat the same safe continue until a Submission exists. A failure that happens
/// here stops here rather than being retried: continue would start it again. Only what
/// an earlier command left is started over, once, by the next continue.
fn arm_auto_submit(client: &Client, project: &str, preparation_id: &str, health: &Value) -> bool {
    if !health["capabilities"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "native-preparation-auto-submit.v1"))
    {
        return false;
    }
    let path =
        format!("/api/projects/{project}/experiment-preparations/{preparation_id}/auto-submit");
    let body = json!({"confirmation": format!("AUTO_SUBMIT {preparation_id}")});
    client
        .post(&path, &body)
        .is_ok_and(|view| view["auto_submit"] == true && view["abandoned"] != true)
}

fn prepared(
    client: &Client,
    spec: &Spec,
    plan: &Plan,
    health: &Value,
    auto_submit_armed: bool,
    hooks: &mut Hooks<'_>,
) -> Result<String, Error> {
    let id = &plan.preparation_id;
    let confirmation = format!("PREPARE {id}");
    let started = Instant::now();
    let mut lost_replies = 0;
    let mut last = "";
    let mut runtime: Option<String> = None;
    let mut build = BuildView::default();
    let mut builder_idle = false;
    let mut tick = 0;
    let mut first_view = true;
    let mut announced_auto_submit = false;
    loop {
        if tick % ADVANCE_EVERY == 0 {
            match preparations::advance(client, &spec.project, id, &confirmation) {
                Ok(view) => {
                    lost_replies = 0;
                    if first_view && view["runtime"]["image_reused"] == true {
                        (hooks.progress)(
                            "Reused a verified PAI image from an identical build in this workspace.",
                        );
                    }
                    if let Some(submission) = view["submission"]["submission_id"].as_str() {
                        // The automatic worker already owns delivery. Poll its ledger
                        // instead of starting a competing long-running execute request.
                        if auto_submit_armed
                            && view["auto_submit"] == true
                            && view["auto_submitted"] != true
                            && view["submission"]["oss_checkpoint_restore"] == true
                        {
                            (hooks.progress)(
                                "Restoring the verified OSS checkpoint on the Slurm gateway before scheduling",
                            );
                            loop {
                                let current = show(client, submission, health)?;
                                if current["project"] != spec.project
                                    || current["run_id"] != plan.run_id
                                {
                                    return Err(Error::Response);
                                }
                                if !unsent(&current["status"])
                                    || submissions::dispatch_phase(&current).is_some()
                                    || current["next_action"] == "REPREPARE"
                                {
                                    break;
                                }
                                if let Ok(reason) = serde_json::from_value::<
                                    ml_exp_core::slurm::delivery::DeliveryFailure,
                                >(
                                    current["delivery_failure"].clone()
                                ) {
                                    return Err(Error::Submit(format!(
                                        "{}: {}. Check ml-exp status before retrying",
                                        reason.code(),
                                        reason.detail()
                                    )));
                                }
                                if started.elapsed() >= hooks.deadline {
                                    return Err(Error::Submit(format!(
                                        "Slurm checkpoint delivery still pending for {}/{}. Check ml-exp status before retrying",
                                        spec.project, plan.run_id
                                    )));
                                }
                                std::thread::sleep(hooks.poll.max(Duration::from_secs(3)));
                            }
                        }
                        return Ok(submission.to_owned());
                    }
                    if std::mem::take(&mut first_view) && may_build_again(&view) {
                        (hooks.progress)("the last build left nothing behind; building again");
                    } else if let Some(reason) = stopped(&view, builder_idle) {
                        return Err(Error::Submit(format!(
                            "{reason}. No training job was submitted"
                        )));
                    }
                    let now = stage(&view);
                    if now != last {
                        (hooks.progress)(now);
                        last = now;
                    }
                    runtime = building(&view).map(str::to_owned);
                    if auto_submit_armed && !announced_auto_submit && runtime.is_some() {
                        announced_auto_submit = true;
                        (hooks.progress)(
                            "server auto-submit armed: job will enter scheduler automatically when image is READY (safe to detach)",
                        );
                    }
                }
                Err(Error::Transport) if lost_replies < 3 => lost_replies += 1,
                Err(error) => return Err(error),
            }
        }
        tick += 1;
        if let Some(runtime) = &runtime {
            if let Some(idle) =
                show_build(client, spec, runtime, health, &mut build, hooks.progress)
            {
                builder_idle = idle;
            }
        }
        if started.elapsed() >= hooks.deadline {
            return Err(Error::Submit(
                "still preparing, and no training job was submitted. \
                 Run this command again to keep waiting"
                    .into(),
            ));
        }
        std::thread::sleep(hooks.poll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const PINNED: &str = "docker.io/library/python@sha256:0000000000000000000000000000000000000000000000000000000000000000";
    #[test]
    fn evaluator_alias_resolves_once_and_rejects_over_budget_resources() {
        let id = format!("runtime.{}", "a".repeat(64));
        let catalog = json!({"executors":[{"executor_id":"pai-h200","kind":"pai"},{"executor_id":"polaris","kind":"slurm","limits":{"gpus":1},"capabilities":{"prebuilt_runtimes":[{"name":"host","runtime_id":id,"image":"host"}]}}]});
        let mut config = json!({"label":"quick","command":["eval"],"executor":"polaris","runtime":"host","every_steps":2000,"max_jobs":3,"walltime_seconds":900,"gpus":1,"cpus":4,"memory_gb":16});
        let make = |cfg: &Value| periodic_plan(&spec(), cfg.as_object().unwrap(), &catalog);
        assert_eq!(make(&config).unwrap().runtime_id, Some(id));
        config["gpus"] = json!(2);
        assert!(make(&config).is_err());
        config["gpus"] = json!(0);
        assert!(make(&config).is_err());
    }

    fn spec() -> Spec {
        Spec {
            project: "demo".into(),
            executor: "pai-h200".into(),
            directory: "source".into(),
            dockerfile: "Dockerfile".into(),
            command: vec!["python3".into(), "train.py".into()],
            gpus: 1,
            cpus: None,
            memory_gb: None,
            walltime_seconds: 600,
            seed: 0,
            ..Spec::default()
        }
    }
    fn planned(spec: &Spec) -> Plan {
        plan(
            spec,
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            &json!({"executor_id":spec.executor,"limits":{}}),
            "source",
        )
        .unwrap()
    }
    fn row(executor: &str, kind: &str) -> Value {
        json!({"executor_id":executor,"kind":kind,"limits":{}})
    }
    fn on(spec: &Spec, executor: &Value) -> Result<Plan, Error> {
        plan(
            spec,
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            executor,
            "source",
        )
    }
    fn frozen_run(spec: &Spec, plan: &Plan) -> Map<String, Value> {
        let source = format!("source.{}", "b".repeat(64));
        request(spec, plan, &source, None).unwrap().run
    }
    fn choosing(allocation: &str) -> Spec {
        let mut chosen = spec();
        chosen
            .extra
            .insert("scheduling".into(), json!({"allocation": allocation}));
        chosen
    }
    /// Computed separately from the array `identify` hashes, as it stood before this
    /// option existed. A repeat of an old command must still find its old job.
    #[test]
    fn with_no_choice_the_identity_is_the_one_saved_jobs_have() {
        let plan = on(&spec(), &row("pai-h200", "pai-dlc")).unwrap();
        assert_eq!(plan.request_id, "d15e3a7b64b5196d01b80a6cb8d74587");
        assert_eq!(plan.run_id, "source-d15e3a7b");
    }
    #[test]
    fn the_preemption_note_appears_only_where_a_preemption_is_possible() {
        let note = |allocation, provider: Value| idle_note(allocation, &provider);
        let failed = |used: Value| json!({"provider_state":"Failed","used_idle":used});
        assert!(
            note(None, failed(json!(true)))
                .unwrap()
                .contains("ran on idle")
        );
        assert_eq!(note(Some("allow_idle"), failed(json!(false))), None);
        assert!(
            note(Some("allow_idle"), failed(Value::Null))
                .unwrap()
                .contains("could use")
        );
        assert_eq!(note(Some("guaranteed"), failed(Value::Null)), None);
        assert_eq!(note(None, failed(Value::Null)), None);
        let stopped = json!({"provider_state":"Stopped","used_idle":true});
        assert_eq!(note(Some("allow_idle"), stopped), None);
    }

    #[test]
    fn a_new_pai_job_with_gpus_freezes_the_default_and_the_question_says_it_may_be_preempted() {
        let spec = spec();
        let plan = on(&spec, &row("pai-h200", "pai-dlc")).unwrap();
        assert_eq!(plan.allocation.as_deref(), Some("allow_idle"));
        assert_eq!(
            frozen_run(&spec, &plan)["scheduling"],
            json!({"allocation":"allow_idle"})
        );
        let question = summary(&spec, &plan, 1, "built");
        assert!(question.contains("allocation allow_idle"), "{question}");
        assert!(question.contains("MAY BE PREEMPTED"), "{question}");
    }
    #[test]
    fn each_allocation_is_its_own_identity_and_the_flag_is_the_file_spelling() {
        let from_flag = |allocation: &str| {
            spec_of(
                Options {
                    project: Some("demo".into()),
                    executor: Some("pai-h200".into()),
                    directory: "source".into(),
                    command: vec!["python3".into(), "train.py".into()],
                    gpus: Some(1),
                    walltime_seconds: Some(600),
                    allocation: Some(allocation.into()),
                    ..Options::default()
                },
                None,
            )
            .unwrap()
        };
        let pai = row("pai-h200", "pai-dlc");
        let none = on(&spec(), &pai).unwrap();
        let mut ids = vec![none.request_id];
        for name in ["guaranteed", "allow_idle", "idle_only"] {
            let plan = on(&from_flag(name), &pai).unwrap();
            assert_eq!(plan.allocation.as_deref(), Some(name));
            assert_ne!(plan.run_id, none.run_id, "{name}");
            let file = on(&choosing(name), &pai).unwrap();
            assert_eq!(file.request_id, plan.request_id, "{name}");
            ids.push(plan.request_id);
        }
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 4);
        // The flag wins over the file, and keeps what else the file said.
        let file = br#"{"run":{"scheduling":{"allocation":"idle_only","priority":7}}}"#;
        let merged = spec_of(
            Options {
                project: Some("demo".into()),
                executor: Some("pai-h200".into()),
                command: vec!["x".into()],
                gpus: Some(1),
                walltime_seconds: Some(600),
                allocation: Some("guaranteed".into()),
                ..Options::default()
            },
            Some(file),
        )
        .unwrap();
        assert_eq!(
            merged.extra["scheduling"],
            json!({"allocation":"guaranteed","priority":7})
        );
    }
    #[test]
    fn a_guaranteed_choice_says_so_and_a_priority_alone_gets_the_default() {
        let chosen = choosing("guaranteed");
        let plan = on(&chosen, &row("pai-h200", "pai-dlc")).unwrap();
        let question = summary(&chosen, &plan, 1, "built");
        assert!(question.contains("allocation guaranteed"), "{question}");
        assert!(!question.contains("PREEMPTED"), "{question}");
        assert_eq!(
            frozen_run(&chosen, &plan)["scheduling"]["allocation"],
            "guaranteed"
        );

        let mut priority = spec();
        priority
            .extra
            .insert("scheduling".into(), json!({"priority":7}));
        let plan = on(&priority, &row("pai-h200", "pai-dlc")).unwrap();
        assert_eq!(
            frozen_run(&priority, &plan)["scheduling"],
            json!({"allocation":"allow_idle","priority":7})
        );
    }
    #[test]
    fn a_pai_job_with_no_gpus_stays_as_it_was() {
        let mut cpu = spec();
        cpu.gpus = 0;
        let plan = on(&cpu, &row("pai-native-cpu", "pai-dlc")).unwrap();
        assert_eq!(plan.allocation.as_deref(), Some("guaranteed"));
        assert!(!frozen_run(&cpu, &plan).contains_key("scheduling"));
    }
    #[test]
    fn slurm_is_asked_nothing_new() {
        let spec = spec();
        let plan = on(&spec, &row("slurm-h100", "slurm")).unwrap();
        assert_eq!(plan.allocation, None);
        assert!(!frozen_run(&spec, &plan).contains_key("scheduling"));
        assert!(!summary(&spec, &plan, 1, "built").contains("allocation"));
        // Both CLI `--allocation` and `ml-exp.toml` `allocation` are gracefully ignored on Slurm.
        let cli_alloc = choosing("guaranteed");
        let plan_cli = on(&cli_alloc, &row("slurm-h100", "slurm")).unwrap();
        assert_eq!(plan_cli.allocation, None);
        assert!(!frozen_run(&cli_alloc, &plan_cli).contains_key("scheduling"));

        let mut from_cfg = choosing("auto");
        from_cfg.allocation_from_config = true;
        let plan_cfg = on(&from_cfg, &row("slurm-h100", "slurm")).unwrap();
        assert_eq!(plan_cfg.allocation, None);
        assert!(!frozen_run(&from_cfg, &plan_cfg).contains_key("scheduling"));

        // Non-allocation PAI scheduling fields (e.g. priority) are still refused on Slurm.
        let mut with_prio = spec;
        with_prio
            .extra
            .insert("scheduling".into(), json!({"priority": 7}));
        assert!(matches!(
            on(&with_prio, &row("slurm-h100", "slurm")),
            Err(Error::Submit(_))
        ));
    }
    #[test]
    fn preparation_cancel_is_bound_to_one_unsubmitted_run() {
        let id = format!("preparation-{}", "1".repeat(32));
        let view = json!({"project":"demo","run_id":"training","preparation_id":id,"status":"PREPARING",
            "submission":null,"scheduler_submitted":false,"attempt_id":null});
        assert_eq!(
            cancellable_preparation(&view, "demo", "training").unwrap(),
            id
        );
        for (key, value) in [
            ("project", json!("other")),
            ("run_id", json!("other")),
            ("preparation_id", json!("../other")),
            ("submission", json!({})),
            ("attempt_id", json!("attempt-001")),
            ("scheduler_submitted", json!(true)),
            ("status", json!("ABANDONED")),
        ] {
            let mut changed = view.clone();
            changed[key] = value;
            assert!(cancellable_preparation(&changed, "demo", "training").is_err());
        }
    }

    #[test]
    fn a_saved_preparation_is_shown_as_it_was_frozen() {
        let identity = identify(
            &spec(),
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            "source",
        )
        .unwrap();
        let view = json!({"frozen":{"executor":"pai-h200","gpus":1,"cpus":8,"memory_gb":32,
            "max_gpu_hours":1.0,"allocation":"guaranteed"}});
        let plan = frozen(identity, &view).unwrap();
        assert_eq!(plan.allocation.as_deref(), Some("guaranteed"));
        // An older server does not say.
        let identity = identify(
            &spec(),
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            "source",
        )
        .unwrap();
        let view = json!({"frozen":{"executor":"pai-h200","gpus":1,"cpus":8,"memory_gb":32,
            "max_gpu_hours":1.0}});
        assert_eq!(frozen(identity, &view).unwrap().allocation, None);
    }
    #[test]
    fn backfill_guidance_requires_a_positive_scheduler_probe() {
        let mut executor = json!({"kind":"slurm","limits":{"walltime_seconds":259200}});
        assert!(backfill_hint(12000, &executor).is_none());
        executor["capabilities"] = json!({"backfill":{"scheduler_type":"sched/backfill"}});
        let hint = backfill_hint(12000, &executor).unwrap();
        assert!(hint.contains("03:20:00") && hint.contains("--time") && !hint.contains("maximum"));
        assert!(
            backfill_hint(259200, &executor)
                .unwrap()
                .contains("72:00:00 (executor maximum)")
        );
        executor["kind"] = json!("pai");
        assert!(backfill_hint(12000, &executor).is_none());
    }

    #[test]
    fn accepted_delivery_is_not_a_scheduler_confirmation() {
        let current = json!({"status":"PREPARED","execution":{"status":"PREPARED"},"ready":false,"next_action":"WAIT","dispatch_phase":"DELIVERING_CODE"});
        let mut result = json!({"status":"PREPARED","project":"demo","run_id":"first"});
        assert!(failure(&result).is_some());
        describe_dispatch(&current, &mut result);
        assert_eq!(result["status"], "SUBMITTING");
        assert_eq!(failure(&result), None);
        assert!(report(&result).contains("ml-exp status demo/first"));
        result["watching_stopped"] = json!(true);
        assert!(failure(&result).is_some());
    }

    #[test]
    fn times_read_as_a_person_writes_them() {
        for (text, seconds) in [
            ("90", 90),
            ("90s", 90),
            ("10m", 600),
            ("2h", 7200),
            ("1d", 86400),
            ("3h30m", 12600),
            ("1d2h3m4s", 93784),
        ] {
            assert_eq!(parse_time(text), Ok(seconds), "{text}");
        }
        for text in [
            "",
            "0",
            "0h0m",
            "m",
            "10x",
            "10µ",
            "-5m",
            "1.5h",
            "3h30",
            "30m3h",
            "1h1h",
            "99999999999999999999d",
            "213503982334601d1d",
        ] {
            assert!(parse_time(text).is_err(), "{text}");
        }
    }
    #[test]
    fn the_command_line_wins_over_the_file_and_the_file_over_the_saved_settings() {
        let file = br#"{"runtime":{"dockerfile":"docker/Dockerfile"},
            "run":{"executor":"from-file","command":["from-file"],
                "resources":{"gpus":2,"cpus":3,"memory_gb":4},"walltime_seconds":60,"seed":7,
                "run_id":"file-run","env":{"A":"file","B":"file"},
                "data":[{"name":"x","asset_id":"asset.x"}],
                "metrics_schema":{"definitions":{}}},
            "approval":{"max_gpu_hours":9.0,"reason":"because"}}"#;
        let merged = spec_of(
            Options {
                project: Some("p".into()),
                gpus: Some(1),
                env: vec![("A".into(), "line".into())],
                ..Options::default()
            },
            Some(file),
        )
        .unwrap();
        assert_eq!(merged.gpus, 1);
        assert_eq!(merged.cpus, Some(3));
        assert_eq!(merged.executor, "from-file");
        assert_eq!(merged.command, ["from-file"]);
        assert_eq!(merged.dockerfile, "docker/Dockerfile");
        assert_eq!(merged.walltime_seconds, 60);
        assert_eq!(merged.seed, 7);
        assert_eq!(merged.run_id.as_deref(), Some("file-run"));
        assert_eq!(merged.env["A"], "line");
        assert_eq!(merged.env["B"], "file");
        assert_eq!(merged.data, [("x".to_owned(), "asset.x".to_owned())]);
        assert!(merged.extra.contains_key("metrics_schema"));
        assert_eq!(merged.max_gpu_hours, Some(9.0));
        assert_eq!(merged.reason.as_deref(), Some("because"));
    }
    fn spec_of(options: Options, file: Option<&[u8]>) -> Result<Spec, Error> {
        super::spec(options, file, Some("saved-project"), Some("saved-executor"))
    }
    fn complete() -> Options {
        Options {
            gpus: Some(1),
            walltime_seconds: Some(60),
            command: vec!["run".into()],
            ..Options::default()
        }
    }

    #[test]
    fn explicit_checkpoint_opt_out_does_not_send_inherited_scan_settings() {
        let file =
            br#"{"run":{"checkpoint_glob":"weights/step-*.pt","checkpoint_archive":"final"}}"#;
        let merged = spec_of(
            Options {
                checkpoints: CheckpointSettings {
                    disabled: Some(true),
                    ..Default::default()
                },
                ..complete()
            },
            Some(file),
        )
        .unwrap();
        assert_eq!(merged.extra["no_checkpoints"], true);
        assert!(!merged.extra.contains_key("checkpoint_glob"));
        assert!(!merged.extra.contains_key("checkpoint_archive"));
    }

    #[test]
    fn disabling_scans_clears_inherited_settings_but_preserves_validation_and_pins() {
        let submit = |pin, glob, archive| {
            spec_of(
                Options {
                    checkpoint_defaults: CheckpointSettings {
                        glob: Some("steps/*.pt".into()),
                        archive: Some("all".into()),
                        ..Default::default()
                    },
                    checkpoints: CheckpointSettings {
                        disabled: Some(true),
                        glob,
                        archive,
                    },
                    keep_state: pin,
                    ..complete()
                },
                None,
            )
        };
        let eval = submit(false, None, None).unwrap();
        assert_eq!(eval.extra["no_checkpoints"], true);
        assert!(!eval.extra.contains_key("checkpoint_glob"));
        assert!(!eval.extra.contains_key("checkpoint_archive"));
        assert!(submit(true, None, None).is_err());
        assert!(submit(false, Some("steps/*.pt".into()), None).is_err());
        assert!(submit(false, None, Some("all".into())).is_err());
        assert!(submit(false, None, Some("off".into())).is_ok());
    }

    #[test]
    fn saved_settings_fill_what_is_left_and_defaults_are_stated() {
        let merged = spec_of(complete(), None).unwrap();
        assert_eq!(merged.project, "saved-project");
        assert_eq!(merged.executor, "saved-executor");
        assert_eq!(merged.dockerfile, "Dockerfile");
        assert_eq!(merged.seed, 0);
    }
    #[test]
    fn whatever_is_missing_is_named() {
        let cases: [(Options, &str); 3] = [
            (
                Options {
                    gpus: None,
                    ..complete()
                },
                "--gpus",
            ),
            (
                Options {
                    walltime_seconds: None,
                    ..complete()
                },
                "--time",
            ),
            (
                Options {
                    command: vec![],
                    ..complete()
                },
                "--",
            ),
        ];
        for (options, word) in cases {
            let text = spec_of(options, None).err().unwrap().to_string();
            assert!(text.contains(word), "{text}");
        }
        let text = super::spec(complete(), None, None, Some("e"))
            .err()
            .unwrap()
            .to_string();
        assert!(text.contains("--project"), "{text}");
        let text = super::spec(complete(), None, Some("p"), None)
            .err()
            .unwrap()
            .to_string();
        assert!(text.contains("--executor"), "{text}");
    }
    #[test]
    fn a_file_cannot_fix_what_submit_derives() {
        for file in [
            &br#"{"runtime":{"source_id":"source.x"}}"#[..],
            br#"{"runtime":{"base_image":"x"}}"#,
            br#"{"run":{"runtime_id":"runtime.x"}}"#,
            br#"{"run":{"resources":{"nodes":2}}}"#,
            br#"{"unknown":true}"#,
            br#"{"request_id":"11111111111111111111111111111111"}"#,
            b"[]",
        ] {
            assert!(spec_of(complete(), Some(file)).is_err());
        }
    }
    #[test]
    fn extra_fields_and_environment_change_the_job_and_reach_the_request() {
        let base = planned(&spec());
        let mut with_env = spec();
        with_env.env.insert("KEY".into(), "value".into());
        assert_ne!(planned(&with_env).request_id, base.request_id);
        let mut with_extra = spec();
        with_extra
            .extra
            .insert("metrics_schema".into(), json!({"definitions":{}}));
        assert_ne!(planned(&with_extra).request_id, base.request_id);
        let request = request(
            &with_env,
            &planned(&with_env),
            &format!("source.{}", "2".repeat(64)),
            None,
        )
        .unwrap();
        assert!(!request.run.contains_key("code_source_id"));
        assert_eq!(request.run["env"]["KEY"], "value");
        let mut reserved = spec();
        reserved.env.insert("OUTPUT_DIR".into(), "x".into());
        assert!(
            plan(
                &reserved,
                &"a".repeat(64),
                &format!("FROM {PINNED}\n"),
                &json!({"executor_id":"pai-h200","limits":{}}),
                "source"
            )
            .is_err()
        );
    }
    #[test]
    fn host_torchrun_checks_the_executable_and_reserved_environment_before_upload() {
        let mut s = spec();
        s.gpus = 8;
        s.command = vec!["src/train.py".into()];
        let ex = json!({"kind":"slurm","capabilities":{"launcher":"ht-run"}});
        assert!(validate_executor_inputs(&s, "test", &ex).is_err());
        s.extra.insert("torchrun".into(), json!(true));
        validate_executor_inputs(&s, "test", &ex).unwrap();
        for key in ["TMPDIR", "TMP", "TEMP", "CUDA_VISIBLE_DEVICES", "PATH"] {
            s.env.insert(key.into(), "private-value".into());
            let error = validate_executor_inputs(&s, "test", &ex)
                .unwrap_err()
                .to_string();
            assert!(error.contains(key) && !error.contains("private-value"));
            s.env.clear();
        }
    }

    #[test]
    fn checkpoint_glob_requires_scanning_even_without_shared_datasets() {
        let mut s = spec();
        let slurm = row("compute", "slurm");
        assert!(s.shared_datasets.is_empty());
        validate_executor_inputs(&s, "compute", &slurm).unwrap();

        let glob = "work/model/checkpoints/step_*.pt";
        ml_exp_core::checkpoints::validate_glob(glob).unwrap();
        s.extra.insert("checkpoint_glob".into(), json!(glob));
        validate_executor_inputs(&s, "compute", &row("compute", "pai-dlc")).unwrap();
        let err = validate_executor_inputs(&s, "compute", &slurm)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Slurm") && err.contains("--checkpoint-glob"));
        let mut supported = slurm.clone();
        supported["capabilities"] = json!({"checkpoint_glob":true,"oss_checkpoint_archive":true});
        validate_executor_inputs(&s, "compute", &supported).unwrap();
        supported["capabilities"]["oss_checkpoint_archive"] = json!(false);
        assert!(validate_executor_inputs(&s, "compute", &supported).is_err());
        s.extra.insert("checkpoint_archive".into(), json!("off"));
        validate_executor_inputs(&s, "compute", &supported).unwrap();
        assert!(!err.contains(glob));
    }

    #[test]
    fn saved_glob_uses_only_the_frozen_executor_in_the_existing_catalog() {
        let mut s = spec();
        validate_saved_glob(&s, "missing", None).unwrap();
        s.extra.insert("checkpoint_glob".into(), json!("step_*.pt"));
        let rows = [row("pool-small", "pai-dlc"), row("pool-large", "slurm")];
        validate_saved_glob(&s, "pool-small", Some(&rows)).unwrap();
        assert!(validate_saved_glob(&s, "pool-large", Some(&rows)).is_err());
        assert!(validate_saved_glob(&s, "pool", Some(&rows)).is_err());
        assert!(validate_saved_glob(&s, "pool-small", None).is_err());
    }

    #[test]
    fn reject_only_known_cross_family_mounts_before_upload() {
        let catalog = [
            json!({"executor_id":"shared","kind":"slurm"}),
            json!({"executor_id":"pai","kind":"cloud"}),
            json!({"executor_id":"other","kind":"slurm"}),
        ];
        assert!(check_mount_backend("shared", "pai", &catalog).is_err());
        assert!(check_mount_backend("pai", "shared", &catalog).is_err());
        assert!(check_mount_backend("shared", "other", &catalog).is_ok());
        assert!(check_mount_backend("missing", "pai", &catalog).is_ok());
    }
    #[test]
    fn preflight_and_submit_input_guards() {
        let mut s = spec();
        s.env.insert("DATASETS_JSON".into(), "secret-value".into());
        let err = validate_executor_inputs(&s, "a", &json!({}))
            .unwrap_err()
            .to_string();
        assert!(err.contains("DATASETS_JSON") && !err.contains("secret-value"));
        s.env.clear();
        assert!(
            validate_executor_inputs(
                &s,
                "a",
                &json!({"capabilities":{"agent":{"sdk_ready":false}}})
            )
            .is_err()
        );
        s.shared_datasets.push("ds".into());
        let mut ex =
            json!({"capabilities":{"launcher":"ht-run","shared_datasets":[{"name":"ds"}]}});
        assert!(
            validate_executor_inputs(&s, "a", &ex)
                .unwrap_err()
                .to_string()
                .contains("read-only")
        );
        ex["capabilities"]["dataset_access"] = json!("sealed-files");
        assert!(validate_executor_inputs(&s, "a", &ex).is_err());
        s.shared_datasets.clear();
        s.data.push(("train".into(), "asset.abc".into()));
        validate_executor_inputs(&s, "a", &ex).unwrap();
        ex["capabilities"]["dataset_access"] = Value::Null;
        assert!(validate_executor_inputs(&s, "a", &ex).is_err());
        s.shared_datasets.push("ds".into());
        ex["capabilities"]["launcher"] = json!("apptainer");
        validate_executor_inputs(&s, "a", &ex).unwrap();
    }

    #[test]
    fn environment_reads_key_equals_value() {
        assert_eq!(parse_env("A=b=c"), Ok(("A".to_owned(), "b=c".to_owned())));
        assert!(parse_env("A").is_err());
        assert!(parse_env("=b").is_err());
    }
    #[test]
    fn oversized_inline_command_fails_fast_with_clear_length_message() {
        let huge = "x".repeat(35_000);
        let err = match spec_of(
            Options {
                command: vec!["bash".into(), "-c".into(), huge],
                ..complete()
            },
            None,
        ) {
            Ok(_) => panic!("expected command length error"),
            Err(err) => err.to_string(),
        };
        assert!(err.contains("35000 bytes"), "{err}");
        assert!(err.contains("8192 bytes"), "{err}");
    }
    #[test]
    fn data_names_an_uploaded_asset() {
        assert_eq!(
            parse_data("train=asset.abc"),
            Ok(("train".to_owned(), "asset.abc".to_owned()))
        );
        for text in ["train", "=asset.abc", "train=./data"] {
            assert!(parse_data(text).is_err(), "{text}");
        }
    }
    #[test]
    fn an_experiment_file_cannot_fix_the_code_source() {
        let file = br#"{"run":{"executor":"pai","command":["train"],"code_source_id":"source.x"}}"#;
        let refused = spec_of(
            Options {
                project: Some("p".into()),
                gpus: Some(1),
                walltime_seconds: Some(60),
                ..Options::default()
            },
            Some(file),
        )
        .err()
        .unwrap();
        assert!(refused.to_string().contains("code_source_id"), "{refused}");
    }
    #[test]
    fn agent_requirements_only_apply_to_agent_executors() {
        let mut spec = Spec::default();
        spec.env.insert(
            ml_exp_core::cloud::agent::AGENT_REQUIREMENTS_ENV.to_owned(),
            "requirements-agent.txt".to_owned(),
        );
        assert_eq!(
            agent_requirements_path(&spec, &json!({"kind": "agent"})),
            Some("requirements-agent.txt")
        );
        assert_eq!(
            agent_requirements_path(&spec, &json!({"kind": "slurm"})),
            None
        );
        assert_eq!(
            agent_requirements_path(&spec, &json!({"kind": "baremetal"})),
            None
        );
    }

    #[test]
    fn pytest_preflight_requires_a_real_install_source() {
        let missing = pytest_preflight_error(
            &["python".into(), "-m".into(), "pytest".into()],
            "FROM python@sha256:0000\nRUN echo pytest\n",
            &[],
        );
        assert!(missing.is_some(), "echo must not count as installation");

        let multiline = "FROM python@sha256:0000\nRUN python -m \\\n pip install pytest\n";
        assert!(
            pytest_preflight_error(
                &["python".into(), "-m".into(), "pytest".into()],
                multiline,
                &[]
            )
            .is_none()
        );

        for package in ["pytest==8.0", "pytest[extra]"] {
            let dockerfile = format!("FROM python@sha256:0000\nRUN pip install {package}\n");
            assert!(
                pytest_preflight_error(&["pytest".into()], &dockerfile, &[]).is_none(),
                "{package} should count as an installed pytest package"
            );
        }

        assert!(
            pytest_preflight_error(
                &["pytest".into()],
                "FROM python@sha256:0000\nRUN /usr/bin/python -m pip install pytest==8.0\n",
                &[]
            )
            .is_none()
        );

        assert!(
            pytest_preflight_error(
                &["pytest".into()],
                "FROM python@sha256:0000\nRUN python -m pip install -r requirements.txt\n",
                &[("requirements.txt", "pytest==8.0\n", false)]
            )
            .is_none()
        );
        assert!(
            pytest_preflight_error(
                &["pytest".into()],
                "FROM python@sha256:0000\nRUN echo ok && pip install -r requirements.txt\n",
                &[("requirements.txt", "pytest==8.0\n", false)]
            )
            .is_none()
        );

        assert!(
            pytest_preflight_error(
                &["pytest".into()],
                "FROM python@sha256:0000\nRUN echo -r requirements.txt\n",
                &[("requirements.txt", "pytest==8.0\n", false)]
            )
            .is_some()
        );
    }
    #[test]
    fn the_base_image_is_the_last_external_from() {
        let other = PINNED.replace("python", "ubuntu");
        for (text, expected) in [
            (format!("FROM {PINNED}\nRUN true\n"), PINNED),
            (format!("from {PINNED} as build\nFROM build\n"), PINNED),
            (format!("FROM --platform=linux/amd64 {PINNED}\n"), PINNED),
            (
                format!("FROM {PINNED} AS a\nFROM {other}\n"),
                other.as_str(),
            ),
            (
                format!("FROM {other} AS a\nFROM {PINNED}\nFROM a\n"),
                PINNED,
            ),
            (format!("FROM \\\n  {PINNED}\n"), PINNED),
            (format!("# FROM {other}\nFROM {PINNED}\n"), PINNED),
            (format!("FROM {PINNED} AS a\nFROM scratch\n"), PINNED),
        ] {
            assert_eq!(base_image(&text).unwrap(), expected, "{text}");
        }
        for text in [
            "",
            "FROM\n",
            "FROM python:3.12\n",
            "FROM scratch\n",
            "RUN true\n",
        ] {
            assert!(base_image(text).is_err(), "{text}");
        }
    }
    #[test]
    fn the_same_inputs_are_the_same_job_and_anything_that_changes_the_job_is_not() {
        let base = planned(&spec());
        assert_eq!(base, planned(&spec()));
        assert!(base.run_id.starts_with("source-"));
        let changes: [fn(&mut Spec); 8] = [
            |s| s.seed = 1,
            |s| s.gpus = 2,
            |s| s.walltime_seconds = 601,
            |s| s.command.push("--flag".into()),
            |s| s.executor = "other".into(),
            |s| s.project = "other".into(),
            |s| s.run_id = Some("named".into()),
            |s| s.data.push(("train".into(), "asset.abc".into())),
        ];
        for change in changes {
            let mut changed = spec();
            change(&mut changed);
            assert_ne!(planned(&changed).request_id, base.request_id);
        }
        let other_source = plan(
            &spec(),
            &"b".repeat(64),
            &format!("FROM {PINNED}\n"),
            &json!({"executor_id":"pai-h200","limits":{}}),
            "source",
        )
        .unwrap();
        assert_ne!(other_source.request_id, base.request_id);
        assert_ne!(other_source.run_id, base.run_id);
    }
    #[test]
    fn resources_follow_the_gpus_and_stay_within_the_executor() {
        let mut one = spec();
        assert_eq!(resources(&one, "pai", &json!({})).unwrap(), (1, 8, 32));
        assert_eq!(
            resources(&one, "pai", &json!({"cpus":4,"memory_gb":8})).unwrap(),
            (1, 4, 8)
        );
        one.gpus = 0;
        assert_eq!(resources(&one, "pai", &json!({})).unwrap(), (0, 2, 4));
        one.gpus = 2;
        assert!(resources(&one, "pai", &json!({"gpus":1})).is_err());
        one.gpus = 1;
        one.cpus = Some(9);
        assert!(resources(&one, "pai", &json!({"cpus":8})).is_err());
        one.cpus = None;
        one.memory_gb = Some(9);
        assert!(resources(&one, "pai", &json!({"memory_gb":8})).is_err());
        one.memory_gb = None;
        assert!(resources(&one, "pai", &json!({"walltime_seconds":599})).is_err());
    }
    fn shape(id: &str, gpus: u32, cpus: u32, memory_gb: u32) -> Value {
        json!({"executor_id":id,"enabled":true,"run_creation":true,
            "limits":{"gpus":gpus,"cpus":cpus,"memory_gb":memory_gb,"fixed_resources":true}})
    }
    #[test]
    fn a_fixed_shape_runs_whole_and_the_request_only_has_to_fit() {
        let limits = shape("x", 2, 28, 396)["limits"].clone();
        let mut one = spec();
        assert_eq!(resources(&one, "x", &limits).unwrap(), (2, 28, 396));
        one.cpus = Some(20);
        one.memory_gb = Some(300);
        assert_eq!(resources(&one, "x", &limits).unwrap(), (2, 28, 396));
        one.cpus = Some(29);
        assert!(resources(&one, "x", &limits).is_err());
        one.cpus = None;
        one.memory_gb = Some(397);
        assert!(resources(&one, "x", &limits).is_err());
        one.memory_gb = None;
        one.gpus = 3;
        assert!(resources(&one, "x", &limits).is_err());
        one.gpus = 0;
        assert!(resources(&one, "x", &limits).is_err());
        let mut planned_shape = spec();
        planned_shape.executor = "x".into();
        let plan = plan(
            &planned_shape,
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            &shape("x", 2, 28, 396),
            "source",
        )
        .unwrap();
        assert_eq!((plan.gpus, plan.cpus, plan.memory_gb), (2, 28, 396));
        assert_eq!(plan.max_gpu_hours, 0.34, "the spend covers the whole shape");
    }
    #[test]
    fn a_family_takes_the_smallest_shape_that_holds_the_request() {
        let rows = [
            shape("sc-8gpu-a", 8, 64, 1024),
            shape("sc-2gpu-a", 2, 44, 460),
            shape("sc-2gpu-b", 2, 28, 396),
            shape("sc-1gpu-a", 1, 22, 230),
            shape("sc-1gpu-b", 1, 14, 198),
        ];
        let chosen = |gpus, cpus, memory_gb| {
            let mut request = spec();
            request.executor = "sc".into();
            request.gpus = gpus;
            request.cpus = cpus;
            request.memory_gb = memory_gb;
            choose(&request, &rows)
                .ok()
                .map(|row| row["executor_id"].as_str().unwrap().to_owned())
        };
        assert_eq!(chosen(1, None, None).as_deref(), Some("sc-1gpu-b"));
        assert_eq!(chosen(1, Some(20), None).as_deref(), Some("sc-1gpu-a"));
        assert_eq!(chosen(1, None, Some(300)).as_deref(), Some("sc-2gpu-b"));
        assert_eq!(chosen(3, None, None).as_deref(), Some("sc-8gpu-a"));
        assert_eq!(chosen(9, None, None), None);
        assert_eq!(chosen(1, Some(65), None), None);
    }
    #[test]
    fn a_family_is_only_fixed_shapes_that_accept_runs_and_an_exact_name_wins() {
        let mut closed = shape("sc-a", 1, 8, 32);
        closed["run_creation"] = json!(false);
        let plain =
            json!({"executor_id":"sc-b","enabled":true,"run_creation":true,"limits":{"gpus":1}});
        let mut request = spec();
        request.executor = "sc".into();
        assert!(choose(&request, &[closed, plain]).is_err());
        let rows = [shape("sc-a", 1, 8, 32), shape("sc", 8, 8, 8)];
        assert_eq!(choose(&request, &rows).unwrap()["executor_id"], "sc");
    }
    #[test]
    fn spend_is_rounded_up_so_the_budget_covers_the_time() {
        assert_eq!(planned(&spec()).max_gpu_hours, 0.17);
        let mut zero = spec();
        zero.gpus = 0;
        assert_eq!(planned(&zero).max_gpu_hours, 0.0);
        let mut slug_only = spec();
        slug_only.run_id = Some("bad name".into());
        assert!(
            plan(
                &slug_only,
                &"a".repeat(64),
                &format!("FROM {PINNED}\n"),
                &json!({"executor_id":"pai-h200","limits":{}}),
                "source"
            )
            .is_err()
        );
        assert_eq!(slug("--My project!"), "Myproject");
        assert_eq!(slug("..."), "run");
    }
    #[test]
    fn only_failures_that_waiting_cannot_fix_stop_the_wait() {
        assert!(stopped_now(&json!({"runtime":{"status":"EXECUTING"}})).is_none());
        assert!(stopped_now(&json!({"runtime":{"status":"PREPARED"}})).is_none());
        assert!(
            stopped_now(
                &json!({"runtime":{"status":"EXECUTING","build_error":{"code":"BUILD_EXECUTING"}}})
            )
            .is_none()
        );
        for view in [
            json!({"runtime":{"status":"PREPARED","build_error":{"code":"BAD"}}}),
            json!({"runtime":{"status":"RECONCILE_REQUIRED","build_error":{"code":"BAD"}}}),
            json!({"error_code":"SCRIPT_FAILED"}),
            json!({"data":{"new_request_allowed":true}}),
        ] {
            assert!(stopped_now(&view).is_some(), "{view}");
        }
    }
    #[test]
    fn only_new_log_lines_are_shown() {
        let lines = |text: &[&str]| -> Vec<String> { text.iter().map(|s| s.to_string()).collect() };
        let shown = lines(&["a", "b", "c"]);
        assert!(new_lines(&shown, &lines(&["a", "b", "c"])).is_empty());
        assert_eq!(new_lines(&shown, &lines(&["b", "c", "d"])), lines(&["d"]));
        assert_eq!(new_lines(&shown, &lines(&["x", "y"])), lines(&["x", "y"]));
        assert_eq!(new_lines(&[], &lines(&["a"])), lines(&["a"]));
        assert!(new_lines(&shown, &[]).is_empty());
        let repeated = lines(&["a", "a"]);
        assert_eq!(
            new_lines(&repeated, &lines(&["a", "a", "a"])),
            lines(&["a"])
        );
    }
    #[test]
    fn the_job_line_uses_the_backends_own_words() {
        let job = |state: &str, own: &str, queue: Value| {
            json!({"cloud_observation":{"observation":
                {"state":state,"provider_state":own,"queue":queue}}})
        };
        assert_eq!(
            describe(&job("QUEUED", "EnvPreparing", Value::Null)).unwrap(),
            "[job] QUEUED (EnvPreparing)"
        );
        assert_eq!(
            describe(&job("RUNNING", "Running", Value::Null)).unwrap(),
            "[job] RUNNING"
        );
        assert_eq!(
            describe(&job("QUEUED", "Queuing", json!({"reason":"no quota"}))).unwrap(),
            "[job] QUEUED (Queuing): no quota"
        );
        let slurm = json!({"execution":{"result":{"observation":{"status":{"state":"RUNNING"}}}}});
        assert_eq!(job_state(&slurm), Some("RUNNING"));
        assert_eq!(describe(&slurm).unwrap(), "[job] RUNNING");
        assert!(describe(&json!({})).is_none());
    }
    #[test]
    fn only_a_prepared_submission_can_be_sent_and_only_a_sent_one_may_have_a_job() {
        assert!(unsent(&json!("PREPARED")));
        assert!(!may_exist(&json!("PREPARED")));
        assert!(!unsent(&json!("BLOCKED")));
        assert!(!may_exist(&json!("BLOCKED")));
        for status in ["EXECUTING", "RECONCILE_REQUIRED", "VERIFIED"] {
            assert!(!unsent(&json!(status)));
            assert!(may_exist(&json!(status)));
        }
        assert!(may_exist(&Value::Null), "unknown is treated as maybe sent");
    }
    #[test]
    fn only_a_finished_job_is_over() {
        let job = |state: &str, own: &str| json!({"cloud_observation":{"observation":{"state":state,"provider_state":own}}});
        assert!(over(&job("FAILED", "Failed")));
        assert!(over(&job("CANCELLED", "STOPPED")));
        assert!(!over(&job("RUNNING", "Running")));
    }
    #[test]
    fn what_the_builder_refuses_is_refused_before_anything_is_confirmed() {
        for text in [
            format!("# syntax=docker/dockerfile:1\nFROM {PINNED}\n"),
            format!("# escape = `\nFROM {PINNED}\n"),
            format!("FROM --platform=linux/arm64 {PINNED}\n"),
            format!("FROM {PINNED} foo\n"),
            format!("FROM {PINNED} AS\n"),
        ] {
            assert!(base_image(&text).is_err(), "{text}");
        }
        for text in [
            format!("# a comment\nFROM \"{PINNED}\"\n"),
            format!("FROM \\\n  # note\n  {PINNED}\n"),
        ] {
            assert_eq!(base_image(&text).unwrap(), PINNED, "{text}");
        }
    }
    #[test]
    fn an_unconfirmed_send_says_so_and_a_failed_job_is_named() {
        let reported = report(&json!({"status":"RECONCILE_REQUIRED","run_id":"r","next":[]}));
        assert!(reported.contains("not confirmed"), "{reported}");
        let reported = report(&json!({"status":"VERIFIED","run_id":"r","next":[]}));
        assert!(reported.starts_with("Submitted"), "{reported}");
        assert_eq!(
            failure(&json!({"status":"VERIFIED","job_state":"FAILED","job_over":true})).as_deref(),
            Some("the job ended FAILED")
        );
        assert!(
            failure(&json!({"status":"VERIFIED","job_state":"SUCCEEDED","job_over":true}))
                .is_none()
        );
        assert!(failure(&json!({"status":"VERIFIED","job_state":"RUNNING"})).is_none());
        assert!(
            failure(&json!({"status":"VERIFIED","job_state":"CANCELLED"})).is_none(),
            "may still run"
        );
        assert!(failure(&json!({"status":"RECONCILE_REQUIRED"})).is_some());
        assert!(failure(&json!({"status":"VERIFIED","watching_stopped":true})).is_some());
    }
    fn stopped_now(view: &Value) -> Option<String> {
        stopped(view, false)
    }
    #[test]
    fn an_earlier_run_can_still_be_named() {
        let root = tempfile::tempdir().unwrap();
        let record = |project: &str, run: &str| Latest {
            project: project.into(),
            run_id: run.into(),
            submission_id: Some(format!("action-{run}")),
            unsettled: false,
        };
        remember(root.path(), &record("demo", "first"));
        remember(root.path(), &record("demo", "second"));
        remember(root.path(), &record("other", "second"));
        assert_eq!(latest(root.path()).unwrap().project, "other");
        let first = run_directory(root.path(), None, "first").unwrap();
        assert_eq!(latest(&first).unwrap().run_id, "first");
        assert!(
            run_directory(root.path(), None, "second").is_err(),
            "ambiguous"
        );
        let second = run_directory(root.path(), Some("demo"), "second").unwrap();
        assert_eq!(latest(&second).unwrap().project, "demo");
        assert!(run_directory(root.path(), Some("demo"), "absent").is_err());
        assert!(run_directory(root.path(), Some(".."), "first").is_err());
        // Acting on a named Run makes it the latest, without another copy beneath it.
        let mut newer = record("demo", "first");
        newer.submission_id = Some("action-retry".into());
        remember(&first, &newer);
        assert!(!first.join(RUNS).exists());
        assert_eq!(latest(root.path()).unwrap(), newer);
        assert_eq!(latest(&first).unwrap(), newer);
    }
    #[test]
    fn proof_that_nothing_was_left_ends_the_wait_within_one_command() {
        let view = json!({"project":"demo","runtime":{"status":"PREPARED","retry_safe":true,
            "runtime_id":"runtime.x","build_error":{"code":"BUILD_RECEIPT_MISSING"}}});
        assert!(
            stopped(&view, false).is_some(),
            "the next continue would build again"
        );
    }
    #[test]
    fn only_a_proven_failure_may_build_again() {
        let view = |safe| json!({"runtime":{"retry_safe":safe,"build_error":{"code":"X"}}});
        assert!(may_build_again(&view(true)));
        assert!(!may_build_again(&view(false)));
        assert!(
            !may_build_again(&json!({"runtime":{"retry_safe":true,"build_error":null}})),
            "a fresh Runtime has nothing to recover from"
        );
    }
    #[test]
    fn a_failure_with_no_reason_shows_its_error_class() {
        let view = json!({"runtime":{"status":"RECONCILE_REQUIRED","runtime_id":"runtime.x",
            "build_error":{"code":"BUILD_REQUEST_FAILED","details":{"error_class":"KeyError"}}}});
        let text = stopped_now(&view).unwrap();
        assert!(text.contains("BUILD_REQUEST_FAILED (KeyError)"), "{text}");
    }
    #[test]
    fn a_missing_receipt_waits_until_the_builder_says_it_is_idle() {
        for code in ["BUILD_RECEIPT_MISSING", "NATIVE_BUILD_RPC_UNCERTAIN"] {
            let view = json!({"project":"demo","runtime":{"status":"RECONCILE_REQUIRED",
                "runtime_id":"runtime.x","build_error":{"code":code}}});
            assert!(
                stopped(&view, false).is_none(),
                "the build may still be running"
            );
            let text = stopped(&view, true).unwrap();
            assert!(
                text.contains("unresolved") && !text.contains("failed"),
                "{text}"
            );
            assert!(text.contains("--project demo"), "{text}");
        }
    }
    #[test]
    fn an_uncertain_cause_waits_too_even_beside_a_later_missing_receipt() {
        let view = json!({"runtime":{"status":"RECONCILE_REQUIRED","runtime_id":"runtime.x",
            "build_error":{"code":"BUILD_RECEIPT_MISSING",
                "build_failure":{"code":"NATIVE_BUILD_RPC_UNCERTAIN"}}}});
        assert!(
            stopped(&view, false).is_none(),
            "the build may still be running"
        );
        assert!(stopped(&view, true).unwrap().contains("unresolved"));
    }
    #[test]
    fn a_saved_preparation_shows_what_was_frozen_not_what_today_would_choose() {
        let identity = identify(
            &spec(),
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            "source",
        )
        .unwrap();
        let view = json!({"frozen":{"executor":"sc-2gpu","gpus":2,"cpus":28,"memory_gb":396,"max_gpu_hours":0.34}});
        let plan = frozen(identity, &view).unwrap();
        assert_eq!(plan.executor, "sc-2gpu");
        assert_eq!((plan.gpus, plan.cpus, plan.memory_gb), (2, 28, 396));
        assert_eq!(plan.max_gpu_hours, 0.34);
        let identity = identify(
            &spec(),
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            "source",
        )
        .unwrap();
        assert!(
            frozen(identity, &json!({})).is_err(),
            "unknown is refused, not guessed"
        );
    }
    #[test]
    fn a_build_that_failed_stops_the_wait_with_its_original_cause() {
        let view = json!({"runtime":{"status":"RECONCILE_REQUIRED","runtime_id":"runtime.x",
            "build_error":{"code":"BUILD_RECEIPT_MISSING",
                "build_failure":{"code":"BAD_DOCKERFILE","details":{"reason":"no_digest"}}}}});
        let text = stopped_now(&view).unwrap();
        assert!(
            text.contains("BAD_DOCKERFILE") && text.contains("no_digest"),
            "{text}"
        );
    }
    #[test]
    fn a_family_choice_or_a_changed_limit_is_still_the_same_job() {
        let mut family = spec();
        family.executor = "sc".into();
        let at = |row: Value| {
            plan(
                &family,
                &"a".repeat(64),
                &format!("FROM {PINNED}\n"),
                &row,
                "source",
            )
            .unwrap()
        };
        let small = at(shape("sc-1gpu-a", 1, 14, 198));
        let large = at(shape("sc-2gpu-a", 2, 28, 396));
        assert_eq!(small.request_id, large.request_id);
        assert_eq!(small.run_id, large.run_id);
        assert_ne!(small.executor, large.executor);
    }
    #[test]
    fn the_directory_name_is_part_of_the_job_and_of_its_name() {
        let named = |name: &str| {
            plan(
                &spec(),
                &"a".repeat(64),
                &format!("FROM {PINNED}\n"),
                &json!({"executor_id":"pai-h200","limits":{}}),
                name,
            )
            .unwrap()
        };
        assert_ne!(named("exp").request_id, named("exp2").request_id);
        assert!(named("exp").run_id.starts_with("exp-"));
    }

    #[test]
    fn prebuilt_only_is_independent_of_scheduler_kind() {
        let mut executor = json!({"kind":"slurm","capabilities":{"prebuilt_only":true,
            "prebuilt_runtimes":[{"name":"host","runtime_id":"rt1","image":"host"}]}});
        assert_eq!(
            select_prebuilt_runtime(&spec(), &executor)
                .unwrap()
                .unwrap()
                .0,
            "rt1"
        );
        executor["capabilities"]["prebuilt_only"] = json!(false);
        assert!(
            select_prebuilt_runtime(&spec(), &executor)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn baremetal_executor_selects_prebuilt_runtime_without_dockerfile() {
        let rt_id = format!("runtime.{}", "e".repeat(64));
        let executor = json!({
            "executor_id": "ascend-950dt",
            "kind": "baremetal",
            "limits": {"gpus": 8, "cpus": 192, "memory_gb": 2048, "walltime_seconds": 86400},
            "capabilities": {
                "prebuilt_runtimes": [{
                    "runtime_id": rt_id,
                    "name": "mindspeed-mm",
                    "image": "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-mm:v26.2.0",
                    "default": true
                }]
            }
        });
        let mut s = spec();
        s.executor = "ascend-950dt".into();
        let (picked_id, picked_img) = select_prebuilt_runtime(&s, &executor)
            .unwrap()
            .expect("default prebuilt runtime");
        assert_eq!(picked_id, rt_id);
        assert!(picked_img.contains("mindspeed-mm"));

        // Explicit --runtime alias match works too.
        s.runtime = Some("mindspeed-mm".into());
        assert_eq!(
            select_prebuilt_runtime(&s, &executor).unwrap().unwrap().0,
            rt_id
        );

        // Unknown --runtime alias fails with available runtimes hint.
        s.runtime = Some("nonexistent".into());
        let err = select_prebuilt_runtime(&s, &executor)
            .unwrap_err()
            .to_string();
        assert!(err.contains("mindspeed-mm"), "{err}");

        // Preparation request sets runtime=null and run.runtime_id + code_source_id.
        s.runtime = Some("mindspeed-mm".into());
        let id = identify_prebuilt(&s, &"a".repeat(64), &picked_id, &picked_img, "demo").unwrap();
        let plan = resolve(&s, id, &executor).unwrap();
        let code_src = format!("source.{}", "b".repeat(64));
        let req = request(&s, &plan, &code_src, Some(&code_src)).unwrap();
        assert!(req.runtime.is_none());
        assert_eq!(req.run["runtime_id"], rt_id);
        assert_eq!(req.run["code_source_id"], code_src);
    }

    #[test]
    fn agent_executor_auto_selects_host_prebuilt_runtime_and_allows_zero_gpus() {
        let rt_id = format!("runtime.{}", "f".repeat(64));
        let executor = json!({
            "executor_id": "colab-a100",
            "kind": "agent",
            "online": true,
            "limits": {"gpus": 1, "cpus": 16, "memory_gb": 128, "walltime_seconds": 86400},
            "capabilities": {
                "oci_images": false,
                "prebuilt_runtimes": [{
                    "runtime_id": rt_id,
                    "name": "host",
                    "image": format!("agent/host@sha256:{}", "1".repeat(64)),
                    "default": true
                }]
            }
        });
        let mut s = spec();
        s.executor = "colab-a100".into();
        s.gpus = 0;
        s.extra
            .insert("scheduling".into(), json!({"allocation": "auto"}));
        let (picked_id, picked_img) = select_prebuilt_runtime(&s, &executor)
            .unwrap()
            .expect("agent host prebuilt runtime");
        assert_eq!(picked_id, rt_id);
        let id = identify_prebuilt(&s, &"a".repeat(64), &picked_id, &picked_img, "demo").unwrap();
        let plan = resolve(&s, id, &executor).unwrap();
        assert_eq!(plan.gpus, 0);
        assert!(plan.allocation.is_none());
    }

    #[test]
    fn preflight_capacity_warnings_checks_self_quota_and_slots_by_gpus() {
        let cap = json!({
            "executor_id": "pai-h200",
            "status": "FRESH",
            "data": {
                "queue_summary": {
                    "self_quota": {
                        "guaranteed_cap_gpus": 4,
                        "guaranteed_running_gpus": 4,
                        "free_gpus": 0,
                        "self_quota_blocked": true
                    },
                    "slots_by_gpus": { "1": 4, "2": 2, "4": 1, "8": 0 }
                }
            }
        });
        let w8 = preflight_capacity_warnings("pai-h200", Some("guaranteed"), 8, &cap);
        assert!(
            w8.iter()
                .any(|w| w.contains("exceeds your personal guaranteed cap (4 GPUs)")),
            "{w8:?}"
        );
        assert!(
            w8.iter()
                .any(|w| w.contains("0 immediate 8-GPU slot(s) free")),
            "{w8:?}"
        );
        let w2 = preflight_capacity_warnings("pai-h200", Some("guaranteed"), 2, &cap);
        assert!(
            w2.iter()
                .any(|w| w.contains("only 0/4 personal guaranteed GPU(s) free")),
            "{w2:?}"
        );
        let w_idle = preflight_capacity_warnings("pai-h200", Some("allow_idle"), 2, &cap);
        assert!(w_idle.is_empty(), "{w_idle:?}");

        // Gate 2 warning: personal guaranteed has 3/8 free, but shared 64g pool only has 1/64 free.
        let shared_pool_tight = json!({
            "executor_id": "pai-h200",
            "status": "FRESH",
            "data": {
                "queue_summary": {
                    "workspace_guaranteed_gpus": 63,
                    "workspace_guaranteed_total_gpus": 64,
                    "workspace_guaranteed_free_gpus": 1,
                    "self_quota": {
                        "guaranteed_cap_gpus": 8,
                        "guaranteed_running_gpus": 5,
                        "free_gpus": 3,
                        "self_quota_blocked": true,
                        "personal_gpu_quota_blocked": false,
                        "subquota_guaranteed_blocked": true
                    },
                    "slots_by_gpus": { "1": 4, "2": 2, "4": 1, "8": 0 }
                }
            }
        });
        let w_pool =
            preflight_capacity_warnings("pai-h200", Some("guaranteed"), 2, &shared_pool_tight);
        assert!(
            w_pool
                .iter()
                .any(|w| w.contains("shared sub-quota pool only has 1/64 guaranteed")),
            "{w_pool:?}"
        );
        assert!(
            !w_pool
                .iter()
                .any(|w| w.contains("personal guaranteed GPU(s) free")),
            "{w_pool:?}"
        );
    }

    #[test]
    fn preflight_resume_validates_cross_executor_oss_archive_requirements() {
        let cid = format!("checkpoint.{}", "a".repeat(64));
        let agent_exec = json!({
            "executor_id": "local-5090",
            "kind": "agent",
            "capabilities": {"result_objects": true}
        });
        let agent_no_oss = json!({
            "executor_id": "local-5090",
            "kind": "agent",
            "capabilities": {"result_objects": false}
        });
        let slurm_exec = json!({
            "executor_id": "wyd-h200",
            "kind": "slurm",
            "capabilities": {"result_objects": false}
        });
        let archived_ckpts = json!({
            "checkpoints": [{"checkpoint_id": cid, "step": 9537}],
            "archives": {cid.clone(): {"bytes": 1024}},
            "state_purge": {"status": "LIVE"}
        });
        let unarchived_ckpts = json!({
            "checkpoints": [{"checkpoint_id": cid, "step": 9537}],
            "archives": {},
            "state_purge": {"status": "LIVE"}
        });

        // 1. Cross-executor pai-h200 -> local-5090 with OSS archive succeeds.
        let mut warnings = Vec::new();
        let ok = evaluate_preflight_resume(
            "demo",
            "src-run",
            "attempt-001",
            &cid,
            Some("pai-h200"),
            "local-5090",
            &agent_exec,
            &archived_ckpts,
            &mut warnings,
        )
        .unwrap();
        assert_eq!(ok["cross_executor"], true);
        assert_eq!(ok["oss_archived"], true);
        assert_eq!(ok["delivery"], "oss_archive");
        assert!(warnings.is_empty());

        // 2. Cross-executor without OSS archive fails fast in preflight.
        let err_unarchived = evaluate_preflight_resume(
            "demo",
            "src-run",
            "attempt-001",
            &cid,
            Some("pai-h200"),
            "local-5090",
            &agent_exec,
            &unarchived_ckpts,
            &mut warnings,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            err_unarchived.contains("CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED"),
            "{err_unarchived}"
        );

        // 3. Cross-executor when server has no OSS artifacts fails fast.
        let err_no_oss = evaluate_preflight_resume(
            "demo",
            "src-run",
            "attempt-001",
            &cid,
            Some("pai-h200"),
            "local-5090",
            &agent_no_oss,
            &archived_ckpts,
            &mut warnings,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err_no_oss.contains("OSS artifacts"), "{err_no_oss}");

        // Slurm must explicitly advertise the restore channel.
        let err_slurm = evaluate_preflight_resume(
            "demo",
            "src-run",
            "attempt-001",
            &cid,
            Some("pai-h200"),
            "wyd-h200",
            &slurm_exec,
            &archived_ckpts,
            &mut warnings,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            err_slurm.contains("not supported on `slurm`"),
            "{err_slurm}"
        );
        let mut enabled = slurm_exec;
        enabled["capabilities"]["oss_checkpoint_restore"] = json!(true);
        for (doc, ok) in [(&archived_ckpts, true), (&unarchived_ckpts, false)] {
            let result = evaluate_preflight_resume(
                "demo",
                "src-run",
                "attempt-001",
                &cid,
                Some("pai-h200"),
                "wyd-h200",
                &enabled,
                doc,
                &mut warnings,
            );
            assert_eq!(result.is_ok(), ok);
            if ok {
                assert_eq!(result.unwrap()["delivery"], "oss_archive");
            }
        }
    }

    #[test]
    fn upload_progress_separates_code_archive_from_dockerfile_context_and_agent_disk_threshold() {
        let code_msg = format_archive_publish_progress(
            "Code",
            "source.9a4f1c8e2b70d111222333",
            148,
            319_898,
            false,
        );
        assert_eq!(
            code_msg,
            "Code: uploaded new source.9a4f1c8e2b70d (148 files, 312.4 KiB uploaded)"
        );
        let env_msg = format_archive_publish_progress(
            "Dockerfile context",
            "source.2ecf8df35ba8a999888777",
            2,
            1024,
            true,
        );
        assert_eq!(
            env_msg,
            "Dockerfile context: reused existing source.2ecf8df35ba8a (2 files unchanged, 0 B uploaded)"
        );

        // Agent host with 88 GiB free on a 1.8 TiB SSD (< 10% free, > 20 GiB) must NOT trigger CPFS 200 GiB warning.
        let agent_88g = json!({
            "executor_id": "local-5090",
            "status": "ONLINE",
            "data": {
                "kind": "agent",
                "agent": {"session_count": 1},
                "storage": {
                    "fs_avail_bytes": 88_u64 * 1024 * 1024 * 1024,
                    "fs_total_bytes": 1800_u64 * 1024 * 1024 * 1024
                }
            }
        });
        let w_ok = preflight_capacity_warnings("local-5090", None, 1, &agent_88g);
        assert!(w_ok.is_empty(), "{w_ok:?}");

        let agent_12g = json!({
            "executor_id": "local-5090",
            "status": "ONLINE",
            "data": {
                "kind": "agent",
                "agent": {"session_count": 1},
                "storage": {
                    "fs_avail_bytes": 12_u64 * 1024 * 1024 * 1024,
                    "fs_total_bytes": 1800_u64 * 1024 * 1024 * 1024
                }
            }
        });
        let w_low = preflight_capacity_warnings("local-5090", None, 1, &agent_12g);
        assert!(w_low.iter().any(|w| w.contains("storage low")), "{w_low:?}");
    }

    #[test]
    fn apply_path_prepend_preserves_host_path_for_prebuilt_agent_runtimes() {
        let mut s = spec();
        s.path_prepend = vec!["/opt/venv/bin".into()];

        let container = apply_path_prepend(&s, false);
        assert_eq!(
            container.env.get("PATH").map(String::as_str),
            Some("/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        );
        assert!(!container.env.contains_key(PATH_PREPEND_ENV));

        let agent = apply_path_prepend(&s, true);
        assert!(!agent.env.contains_key("PATH"));
        assert_eq!(
            agent.env.get(PATH_PREPEND_ENV).map(String::as_str),
            Some("/opt/venv/bin")
        );
    }

    #[test]
    fn login_shell_is_flagged_only_when_the_run_sets_a_path() {
        let mut s = spec();
        s.path_prepend = vec!["/opt/venv/bin".into()];
        for (command, expected) in [
            (vec!["bash", "-lc", "python train.py"], true),
            (vec!["/bin/bash", "--login", "-c", "python train.py"], true),
            (vec!["bash", "-c", "ls -l"], false),
            (vec!["python", "-l"], false),
        ] {
            s.command = command.into_iter().map(str::to_owned).collect();
            assert!(!login_shell_resets_path(&s));
            for prebuilt in [false, true] {
                let applied = apply_path_prepend(&s, prebuilt);
                assert_eq!(login_shell_resets_path(&applied), expected);
            }
        }
    }

    #[test]
    fn shared_datasets_populate_request_shared_data_and_check_agent_version() {
        let mut s = spec();
        let baseline_plan = planned(&s);
        let baseline_req = request(
            &s,
            &baseline_plan,
            "source.1111111111111111111111111111111111111111111111111111111111111111",
            None,
        )
        .unwrap();
        assert!(baseline_req.run.get("shared_data").is_none());

        s.shared_datasets = vec!["fineweb_500m".into()];
        let sd_plan = planned(&s);
        assert_ne!(sd_plan.request_id, baseline_plan.request_id);
        let sd_req = request(
            &s,
            &sd_plan,
            "source.1111111111111111111111111111111111111111111111111111111111111111",
            None,
        )
        .unwrap();
        assert_eq!(
            sd_req.run.get("shared_data"),
            Some(&json!(["fineweb_500m"]))
        );

        let old_cap = json!({
            "data": {
                "kind": "agent",
                "agent": { "sessions": [{"agent_version": "0.28.0"}] }
            }
        });
        assert_eq!(
            pre_029_agent_session_version(&old_cap).as_deref(),
            Some("0.28.0")
        );
        let new_cap = json!({
            "data": {
                "kind": "agent",
                "agent": { "sessions": [{"agent_version": "0.29.0"}] }
            }
        });
        assert_eq!(pre_029_agent_session_version(&new_cap), None);
    }
}

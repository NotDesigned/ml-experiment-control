//! Handler for `ml-exp submit` (single-run, multi-seed, and `--batch` matrix submissions).
use crate::cli_args::SubmitArgs;
use crate::commands::active::env_group;
use crate::{
    Output, Reported, confirm, hooks, printed, report, submissions_directory, write_stdout_line,
};
use ml_exp_client::{
    Client, config, presentation,
    repo_config::RepoConfig,
    submit::{self, CheckpointSettings},
};
use std::path::{Path, PathBuf};

mod batch;
mod resolving;
mod single;
mod views;
use views::Views;

/// What both forms of `submit` read besides the arguments.
struct Inputs<'a> {
    client: &'a Client,
    settings: &'a config::Settings,
    config: &'a Path,
    json_output: bool,
    directory: PathBuf,
    resolved_run: Option<String>,
    repo: RepoConfig,
    file_bytes: Option<Vec<u8>>,
    file_disables_wandb: bool,
    checkpoints: CheckpointSettings,
    views: Views,
}

pub(crate) fn handle(
    mut args: SubmitArgs,
    client: &Client,
    settings: &config::Settings,
    config: &Path,
    json_output: bool,
) -> Result<Output, Box<dyn std::error::Error>> {
    if args.no_wandb {
        args.wandb_mirror = Some("off".into());
    }
    let checkpoints = CheckpointSettings {
        disabled: args.no_checkpoints.then_some(true),
        glob: args.checkpoint_glob.take(),
        archive: args.checkpoint_archive.take(),
    };
    if let Some(raw) = args.requirements.take() {
        ml_exp_core::cloud::agent::validate_requirements_path(&raw).map_err(|e| {
            ml_exp_client::Error::Submit(format!("invalid --requirements '{raw}': {}", e.0))
        })?;
        args.requirements = Some(raw.trim().to_owned());
    }
    let (directory, resolved_run) = match (args.dir.take(), args.target.take(), args.run.take()) {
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
    let raw_repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(&directory)?;
    let views = Views::new(&raw_repo_cfg, args.periodic_eval, client)?;
    let file_bytes = args
        .file
        .take()
        .map(|path| {
            std::fs::read(&path)
                .map_err(|_| format!("cannot read the experiment file {}", path.display()))
        })
        .transpose()?;
    let file_disables_wandb = file_bytes
        .as_deref()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok())
        .is_some_and(|v| v["run"]["wandb"]["enabled"] == false);
    let inputs = Inputs {
        client,
        settings,
        config,
        json_output,
        directory,
        resolved_run,
        repo: raw_repo_cfg,
        file_bytes,
        file_disables_wandb,
        checkpoints,
        views,
    };
    match args.batch.take() {
        Some(path) => batch::handle(&args, &inputs, &path),
        None => single::handle(&args, &inputs),
    }
}

fn resolve_drain_grace(
    explicit_drain: Option<u64>,
    repo_drain: Option<u64>,
    walltime_seconds: Option<u64>,
) -> Option<u64> {
    if explicit_drain.is_some() {
        return explicit_drain;
    }
    match (repo_drain, walltime_seconds) {
        (Some(cfg_d), Some(w)) if cfg_d >= w => {
            eprintln!(
                "note: omitting ml-exp.toml drain_grace ({cfg_d}s) because --time ({w}s) <= drain_grace"
            );
            None
        }
        (cfg_opt, _) => cfg_opt,
    }
}

fn resolve_max_continuations(
    explicit: Option<u32>,
    total_time: Option<u64>,
    per_attempt_walltime: Option<u64>,
    repo_default: Option<u32>,
) -> Result<Option<u32>, Box<dyn std::error::Error>> {
    if let Some(n) = explicit {
        return Ok(Some(n));
    }
    if let Some(total) = total_time {
        if total == 0 {
            return Err("--total-time must be greater than 0".into());
        }
        let Some(per) = per_attempt_walltime.filter(|&w| w > 0) else {
            return Err(
                "--total-time requires per-attempt --time (e.g. `--time 24h --total-time 72h`)"
                    .into(),
            );
        };
        let needed = (total.saturating_sub(1)) / per;
        if needed > 50 {
            return Err(format!(
                "--total-time requires {needed} continuations (maximum 50); increase per-attempt --time"
            )
            .into());
        }
        return Ok(Some(needed as u32));
    }
    Ok(repo_default)
}

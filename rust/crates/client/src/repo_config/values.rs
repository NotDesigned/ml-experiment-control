//! Parse root keys and scalar values of ml-exp.toml.
use super::*;

pub(super) fn apply_root_key(
    cfg: &mut RepoConfig,
    key: &str,
    rhs: &str,
    line: usize,
) -> Result<(), Error> {
    let norm = key.replace('-', "_");
    match norm.as_str() {
        "project" => {
            cfg.project =
                Some(parse_string(rhs).ok_or_else(|| parse_err(line, "project must be string"))?);
        }
        "group" | "campaign" => {
            cfg.group =
                Some(parse_string(rhs).ok_or_else(|| parse_err(line, "group must be string"))?);
        }
        "executor" => {
            cfg.executor =
                Some(parse_string(rhs).ok_or_else(|| parse_err(line, "executor must be string"))?);
        }
        "dockerfile" => {
            cfg.dockerfile = Some(
                parse_string(rhs).ok_or_else(|| parse_err(line, "dockerfile must be string"))?,
            );
        }
        "runtime" => {
            cfg.runtime =
                Some(parse_string(rhs).ok_or_else(|| parse_err(line, "runtime must be string"))?);
        }
        "wandb_project" => {
            cfg.wandb_project = Some(
                parse_string(rhs).ok_or_else(|| parse_err(line, "wandb_project must be string"))?,
            );
        }
        "mlflow_experiment" => {
            cfg.mlflow_experiment = Some(
                parse_string(rhs)
                    .ok_or_else(|| parse_err(line, "mlflow_experiment must be string"))?,
            );
        }
        "tracking" => {
            let s = parse_string(rhs).ok_or_else(|| parse_err(line, "tracking must be string"))?;
            cfg.tracking = Some(submit::parse_tracking(&s).map_err(|e| parse_err(line, &e))?);
        }
        "allocation" => {
            let s =
                parse_string(rhs).ok_or_else(|| parse_err(line, "allocation must be string"))?;
            let Some(parsed) = ml_exp_core::cloud::pai::Allocation::parse_flexible(&s) else {
                return Err(parse_err(
                    line,
                    "allocation must be auto, dedicated (or guaranteed), spot/preemptible (or allow_idle), or spot-only (or idle_only)",
                ));
            };
            cfg.allocation = Some(parsed.name().to_owned());
        }
        "retry_on_preempt" => {
            cfg.retry_on_preempt = Some(
                rhs.parse::<u32>()
                    .map_err(|_| parse_err(line, "retry_on_preempt must be integer 0..=20"))?,
            );
        }
        "max_continuations" => {
            cfg.max_continuations = Some(
                rhs.parse::<u32>()
                    .map_err(|_| parse_err(line, "max_continuations must be integer 0..=50"))?,
            );
        }
        "drain_grace" | "drain_grace_seconds" => {
            let secs = if let Some(s) = parse_string(rhs) {
                crate::submit::parse_time(&s).map_err(|e| parse_err(line, &e))?
            } else {
                rhs.parse::<u64>().map_err(|_| {
                    parse_err(
                        line,
                        "drain_grace must be duration string (e.g. \"4m\") or seconds",
                    )
                })?
            };
            cfg.drain_grace_seconds = Some(secs);
        }
        "stall_timeout" | "stall_timeout_seconds" => {
            let secs = if let Some(s) = parse_string(rhs) {
                crate::submit::parse_time(&s).map_err(|e| parse_err(line, &e))?
            } else {
                rhs.parse::<u64>().map_err(|_| {
                    parse_err(
                        line,
                        "stall_timeout must be duration string (e.g. \"20m\") or seconds",
                    )
                })?
            };
            cfg.stall_timeout_seconds = Some(secs);
        }
        "keep_state" => {
            cfg.keep_state =
                Some(parse_bool(rhs).ok_or_else(|| parse_err(line, "keep_state must be boolean"))?);
        }
        "auto_purge_state_on_success" => {
            cfg.auto_purge_state_on_success =
                Some(parse_bool(rhs).ok_or_else(|| {
                    parse_err(line, "auto_purge_state_on_success must be boolean")
                })?);
        }
        "priority" => {
            let p = rhs
                .parse::<u8>()
                .map_err(|_| parse_err(line, "priority must be integer 1..=9"))?;
            if !(1..=9).contains(&p) {
                return Err(parse_err(line, "priority must be integer 1..=9"));
            }
            cfg.priority = Some(p);
        }
        "checkpoint_glob" => {
            let s = parse_string(rhs)
                .ok_or_else(|| parse_err(line, "checkpoint_glob must be string"))?;
            ml_exp_core::checkpoints::validate_glob(&s).map_err(|_| {
                parse_err(
                    line,
                    "checkpoint_glob must be a safe $STATE_DIR-relative pattern",
                )
            })?;
            cfg.checkpoints.glob = Some(s);
        }
        "checkpoint_archive" => {
            let raw = if let Some(s) = parse_string(rhs) {
                s
            } else if let Some(b) = parse_bool(rhs) {
                if b { "all".into() } else { "off".into() }
            } else {
                return Err(parse_err(
                    line,
                    "checkpoint_archive must be \"all\", \"final\", or \"off\"",
                ));
            };
            let mode = ml_exp_core::first_submission::native::creation::CheckpointArchiveMode::parse_flexible(&raw)
                .ok_or_else(|| {
                    parse_err(
                        line,
                        "checkpoint_archive must be \"all\", \"final\", or \"off\"",
                    )
                })?;
            cfg.checkpoints.archive = Some(mode.as_str().to_owned());
        }
        "exclude" => {
            cfg.exclude = parse_string_array(rhs)
                .ok_or_else(|| parse_err(line, "exclude must be array of strings"))?;
        }
        "active_executors" => {
            cfg.active_executors = parse_string_array(rhs)
                .ok_or_else(|| parse_err(line, "active_executors must be array of strings"))?;
        }
        "ignore_executors" | "ignored_executors" => {
            cfg.ignore_executors = parse_string_array(rhs)
                .ok_or_else(|| parse_err(line, "ignore_executors must be array of strings"))?;
        }
        "backend_timeout" | "backend_timeout_seconds" => {
            let secs = if let Ok(n) = rhs.trim().parse::<u64>() {
                n
            } else if let Some(s) = parse_string(rhs) {
                submit::parse_time(&s)
                    .map_err(|e| parse_err(line, &format!("invalid backend_timeout: {e}")))?
            } else {
                return Err(parse_err(
                    line,
                    "backend_timeout must be duration string (e.g. \"3s\") or integer seconds",
                ));
            };
            if secs == 0 || secs > 120 {
                return Err(parse_err(line, "backend_timeout must be 1s..=120s"));
            }
            cfg.backend_timeout_seconds = Some(secs);
        }
        "no_checkpoints" => {
            cfg.checkpoints.disabled = Some(
                parse_bool(rhs).ok_or_else(|| parse_err(line, "no_checkpoints must be boolean"))?,
            );
        }
        "torchrun" => {
            cfg.torchrun =
                Some(parse_bool(rhs).ok_or_else(|| parse_err(line, "torchrun must be boolean"))?);
        }
        "auto_update" => {
            cfg.auto_update = Some(
                parse_bool(rhs).ok_or_else(|| parse_err(line, "auto_update must be boolean"))?,
            );
        }
        "shared_datasets" => {
            cfg.shared_datasets = parse_string_array(rhs)
                .ok_or_else(|| parse_err(line, "shared_datasets must be array of strings"))?;
        }
        "gpus" => {
            cfg.gpus = Some(
                rhs.parse::<u32>()
                    .map_err(|_| parse_err(line, "gpus must be integer"))?,
            );
        }
        "cpus" => {
            cfg.cpus = Some(
                rhs.parse::<u32>()
                    .map_err(|_| parse_err(line, "cpus must be integer"))?,
            );
        }
        "memory" | "memory_gb" => {
            cfg.memory = Some(
                rhs.parse::<u32>()
                    .map_err(|_| parse_err(line, "memory must be integer GB"))?,
            );
        }
        "time" | "walltime" | "walltime_seconds" => {
            let secs = if let Some(s) = parse_string(rhs) {
                submit::parse_time(&s).map_err(|e| parse_err(line, &e))?
            } else {
                rhs.parse::<u64>().ok().filter(|v| *v > 0).ok_or_else(|| {
                    parse_err(line, "time must be e.g. \"2h\" or positive seconds")
                })?
            };
            cfg.walltime_seconds = Some(secs);
        }
        "min_gpus" => {
            cfg.min_gpus = Some(
                rhs.parse::<u32>()
                    .map_err(|_| parse_err(line, "min_gpus must be integer"))?,
            );
        }
        "queue_timeout" | "fallback_timeout_seconds" => {
            let secs = if let Some(s) = parse_string(rhs) {
                submit::parse_time(&s).map_err(|e| parse_err(line, &e))?
            } else {
                rhs.parse::<u64>()
                    .map_err(|_| parse_err(line, "queue_timeout must be e.g. \"2m\" or seconds"))?
            };
            cfg.fallback_timeout_seconds = Some(secs);
        }
        "target_gpus" => {
            let tg = rhs
                .parse::<u32>()
                .map_err(|_| parse_err(line, "target_gpus must be positive integer"))?;
            if tg == 0 || tg > 1024 {
                return Err(parse_err(line, "target_gpus must be 1..=1024"));
            }
            cfg.target_gpus = Some(tg);
        }
        "auto_upscale" => {
            cfg.auto_upscale = Some(
                parse_bool(rhs).ok_or_else(|| parse_err(line, "auto_upscale must be boolean"))?,
            );
        }
        "wandb_mirror" => {
            let raw = if let Some(s) = parse_string(rhs) {
                s
            } else if let Some(b) = parse_bool(rhs) {
                if b { "always".into() } else { "off".into() }
            } else {
                return Err(parse_err(
                    line,
                    "wandb_mirror must be \"off\", \"on_metric\", or \"always\"",
                ));
            };
            let norm = ml_exp_core::tracking::parse_wandb_mirror(&raw).ok_or_else(|| {
                parse_err(
                    line,
                    "wandb_mirror must be \"off\", \"on_metric\", or \"always\"",
                )
            })?;
            cfg.wandb_mirror = Some(norm.to_owned());
        }
        "path_prepend" => {
            let dirs = parse_string_array(rhs).ok_or_else(|| {
                parse_err(line, "path_prepend must be string or array of strings")
            })?;
            for d in &dirs {
                if !d.starts_with('/') || d.contains(':') {
                    return Err(parse_err(
                        line,
                        "path_prepend entries must be absolute container paths without ':'",
                    ));
                }
            }
            cfg.path_prepend = dirs;
        }
        "metric" | "metrics" => {
            cfg.metrics = parse_string_array(rhs)
                .ok_or_else(|| parse_err(line, "metrics must be string or array of strings"))?;
        }
        "command" => {
            cfg.command = parse_string_array(rhs)
                .ok_or_else(|| parse_err(line, "command must be array of strings"))?;
        }
        "args" => {
            cfg.args = parse_string_array(rhs)
                .ok_or_else(|| parse_err(line, "args must be array of strings"))?;
        }
        "launcher" => {
            let s = parse_string(rhs).ok_or_else(|| parse_err(line, "launcher must be string"))?;
            match s.as_str() {
                "torchrun" => cfg.torchrun = Some(true),
                "direct" | "none" => cfg.torchrun = Some(false),
                _ => {
                    return Err(parse_err(
                        line,
                        "launcher must be torchrun, direct, or none",
                    ));
                }
            }
        }
        "env" => {
            for (k, v) in parse_inline_table(rhs)
                .ok_or_else(|| parse_err(line, "invalid inline env table"))?
            {
                cfg.env.insert(k, v);
            }
        }
        "data" => {
            for (k, v) in parse_inline_table(rhs)
                .ok_or_else(|| parse_err(line, "invalid inline data table"))?
            {
                let parsed =
                    submit::parse_data(&format!("{k}={v}")).map_err(|e| parse_err(line, &e))?;
                cfg.data.retain(|(n, _)| n != &parsed.0);
                cfg.data.push(parsed);
            }
        }
        other => {
            return Err(parse_err(
                line,
                &format!("unknown ml-exp.toml key `{other}`"),
            ));
        }
    }
    Ok(())
}

pub(super) fn parse_err(line: usize, msg: &str) -> Error {
    Error::Submit(format!("ml-exp repo config line {line}: {msg}"))
}

pub(super) fn strip_toml_comment(line: &str) -> &str {
    crate::toml_lite::strip_comment(line)
}

pub(super) fn unquote_key(raw: &str) -> String {
    crate::toml_lite::unquote_key(raw)
}

pub(super) fn parse_bool(raw: &str) -> Option<bool> {
    crate::toml_lite::parse_bool(raw)
}

pub(super) fn parse_string(raw: &str) -> Option<String> {
    crate::toml_lite::parse_string(raw)
}

pub(super) fn parse_scalar_as_string(raw: &str) -> Option<String> {
    crate::toml_lite::parse_scalar_as_string(raw)
}

pub(super) fn parse_string_array(raw: &str) -> Option<Vec<String>> {
    if let Some(single) = parse_string(raw) {
        return Some(
            single
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
        );
    }
    crate::toml_lite::parse_string_list(raw)
}

pub(super) fn parse_inline_table(raw: &str) -> Option<Vec<(String, String)>> {
    crate::toml_lite::parse_inline_table(raw, true)
}

//! Client-side batch experiment matrix parser (`ml-exp submit --batch <spec.toml|spec.json>`).
//!
//! Supports a concise TOML or JSON matrix file with shared top-level / `[defaults]`
//! settings and `[[runs]]` entries so an agent or researcher can launch an ablation
//! sweep in a single command without shell loops or per-run boilerplate.

use crate::{Error, submit::CheckpointSettings};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchDefaults {
    pub project: Option<String>,
    #[serde(default, alias = "campaign")]
    pub group: Option<String>,
    pub executor: Option<String>,
    pub profile: Option<String>,
    pub dockerfile: Option<String>,
    pub gpus: Option<u32>,
    pub min_gpus: Option<u32>,
    pub queue_timeout: Option<String>,
    pub target_gpus: Option<u32>,
    pub auto_upscale: Option<bool>,
    pub cpus: Option<u32>,
    pub memory: Option<u32>,
    pub time: Option<String>,
    pub allocation: Option<String>,
    pub priority: Option<u8>,
    pub keep_state: Option<bool>,
    pub auto_purge_state_on_success: Option<bool>,
    pub checkpoint_glob: Option<String>,
    pub checkpoint_archive: Option<String>,
    pub no_checkpoints: Option<bool>,
    pub retry_on_preempt: Option<u32>,
    pub max_continuations: Option<u32>,
    pub drain_grace: Option<String>,
    pub stall_timeout: Option<String>,
    pub torchrun: Option<bool>,
    pub launcher: Option<String>,
    pub tracking: Option<String>,
    pub wandb_project: Option<String>,
    pub wandb_mirror: Option<String>,
    pub mlflow_experiment: Option<String>,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub data: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchRun {
    pub name: String,
    pub project: Option<String>,
    #[serde(default, alias = "campaign")]
    pub group: Option<String>,
    pub executor: Option<String>,
    pub profile: Option<String>,
    pub dockerfile: Option<String>,
    pub gpus: Option<u32>,
    pub min_gpus: Option<u32>,
    pub queue_timeout: Option<String>,
    pub target_gpus: Option<u32>,
    pub auto_upscale: Option<bool>,
    pub cpus: Option<u32>,
    pub memory: Option<u32>,
    pub time: Option<String>,
    pub allocation: Option<String>,
    pub priority: Option<u8>,
    pub keep_state: Option<bool>,
    pub auto_purge_state_on_success: Option<bool>,
    pub checkpoint_glob: Option<String>,
    pub checkpoint_archive: Option<String>,
    pub no_checkpoints: Option<bool>,
    pub retry_on_preempt: Option<u32>,
    pub max_continuations: Option<u32>,
    pub drain_grace: Option<String>,
    pub stall_timeout: Option<String>,
    pub torchrun: Option<bool>,
    pub launcher: Option<String>,
    pub fork_state: Option<String>,
    pub resume_from: Option<String>,
    #[serde(default, alias = "lineage")]
    pub wandb_resume_from: Option<String>,
    pub wandb_mirror: Option<String>,
    pub new_wandb_run: Option<bool>,
    pub seed: Option<i64>,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub data: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchSpec {
    #[serde(default)]
    pub defaults: BatchDefaults,
    #[serde(default)]
    pub runs: Vec<BatchRun>,
}

impl BatchRun {
    pub fn checkpoints(
        &self,
        defaults: &BatchDefaults,
        cli: &CheckpointSettings,
    ) -> CheckpointSettings {
        cli.clone()
            .overlay(CheckpointSettings {
                disabled: defaults.no_checkpoints,
                glob: defaults.checkpoint_glob.clone(),
                archive: defaults.checkpoint_archive.clone(),
            })
            .overlay(CheckpointSettings {
                disabled: self.no_checkpoints,
                glob: self.checkpoint_glob.clone(),
                archive: self.checkpoint_archive.clone(),
            })
    }
}

impl BatchSpec {
    pub fn parse(text: &str) -> Result<Self, Error> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(Error::Submit("batch spec file is empty".into()));
        }
        let spec = if trimmed.starts_with('{') {
            serde_json::from_str::<BatchSpec>(trimmed)
                .map_err(|e| Error::Submit(format!("invalid batch JSON spec: {e}")))?
        } else {
            parse_toml(trimmed)?
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.runs.is_empty() {
            return Err(Error::Submit(
                "batch spec must contain at least one `[[runs]]` entry".into(),
            ));
        }
        if self.runs.len() > 64 {
            return Err(Error::Submit(
                "batch spec supports at most 64 runs per submission".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for (idx, r) in self.runs.iter().enumerate() {
            if r.name.trim().is_empty() {
                return Err(Error::Submit(format!(
                    "batch run #{} is missing a `name`",
                    idx + 1
                )));
            }
            if r.fork_state.is_some() && r.resume_from.is_some() {
                return Err(Error::Submit(format!(
                    "batch run `{}` cannot set both `fork_state` and `resume_from`",
                    r.name
                )));
            }
            let (_, bare) = ml_exp_core::identity::validate_id(&r.name)
                .map(|_| (None, r.name.as_str()))
                .or_else(|_| {
                    crate::submit::split_project_run(None, &r.name)
                        .map_err(|_| Error::Submit(format!("invalid batch run name `{}`", r.name)))
                })?;
            ml_exp_core::identity::validate_id(bare)
                .map_err(|_| Error::Submit(format!("invalid batch run name `{}`", r.name)))?;
            if !seen.insert(r.name.clone()) {
                return Err(Error::Submit(format!(
                    "duplicate run name `{}` in batch spec",
                    r.name
                )));
            }
        }
        Ok(())
    }
}

fn strip_comment(line: &str) -> &str {
    crate::toml_lite::strip_comment(line)
}

fn parse_string(raw: &str) -> Result<String, Error> {
    crate::toml_lite::parse_string(raw)
        .ok_or_else(|| Error::Submit(format!("expected quoted string, got `{}`", raw.trim())))
}

fn parse_string_list(raw: &str) -> Result<Vec<String>, Error> {
    crate::toml_lite::parse_string_list(raw)
        .ok_or_else(|| Error::Submit(format!("expected `[...]` string array, got `{raw}`")))
}

fn parse_inline_table(raw: &str) -> Result<BTreeMap<String, String>, Error> {
    crate::toml_lite::parse_inline_table(raw, false)
        .map(|entries| entries.into_iter().collect())
        .ok_or_else(|| Error::Submit(format!("expected `{{ ... }}` table, got `{raw}`")))
}

fn parse_bool(raw: &str) -> Result<bool, Error> {
    crate::toml_lite::parse_bool(raw)
        .ok_or_else(|| Error::Submit(format!("expected boolean, got `{}`", raw.trim())))
}

fn parse_u32(raw: &str, key: &str) -> Result<u32, Error> {
    raw.trim()
        .parse::<u32>()
        .map_err(|_| Error::Submit(format!("invalid integer for `{key}`: `{raw}`")))
}

fn parse_i64(raw: &str, key: &str) -> Result<i64, Error> {
    raw.trim()
        .parse::<i64>()
        .map_err(|_| Error::Submit(format!("invalid integer for `{key}`: `{raw}`")))
}

fn apply_default_kv(d: &mut BatchDefaults, key: &str, val: &str) -> Result<(), Error> {
    match key {
        "project" => d.project = Some(parse_string(val)?),
        "executor" => d.executor = Some(parse_string(val)?),
        "profile" => d.profile = Some(parse_string(val)?),
        "dockerfile" => d.dockerfile = Some(parse_string(val)?),
        "gpus" => d.gpus = Some(parse_u32(val, key)?),
        "min_gpus" => d.min_gpus = Some(parse_u32(val, key)?),
        "queue_timeout" => d.queue_timeout = Some(parse_string(val)?),
        "target_gpus" => d.target_gpus = Some(parse_u32(val, key)?),
        "auto_upscale" => d.auto_upscale = Some(parse_bool(val)?),
        "cpus" => d.cpus = Some(parse_u32(val, key)?),
        "memory" => d.memory = Some(parse_u32(val, key)?),
        "time" => d.time = Some(parse_string(val)?),
        "allocation" => {
            let raw = parse_string(val)?;
            let norm = ml_exp_core::cloud::pai::Allocation::parse_flexible(&raw)
                .map(|a| a.name().to_owned())
                .unwrap_or(raw);
            d.allocation = Some(norm);
        }
        "priority" => d.priority = Some(parse_u32(val, key)? as u8),
        "keep_state" => d.keep_state = Some(parse_bool(val)?),
        "auto_purge_state_on_success" => d.auto_purge_state_on_success = Some(parse_bool(val)?),
        "checkpoint_glob" => d.checkpoint_glob = Some(parse_string(val)?),
        "checkpoint_archive" => d.checkpoint_archive = Some(parse_string(val)?),
        "no_checkpoints" => d.no_checkpoints = Some(parse_bool(val)?),
        "retry_on_preempt" => d.retry_on_preempt = Some(parse_u32(val, key)?),
        "max_continuations" => d.max_continuations = Some(parse_u32(val, key)?),
        "drain_grace" => d.drain_grace = Some(parse_string(val)?),
        "stall_timeout" => d.stall_timeout = Some(parse_string(val)?),
        "torchrun" => d.torchrun = Some(parse_bool(val)?),
        "launcher" => d.launcher = Some(parse_string(val)?),
        "tracking" => d.tracking = Some(parse_string(val)?),
        "wandb_project" => d.wandb_project = Some(parse_string(val)?),
        "wandb_mirror" => {
            let raw = parse_string(val)?;
            let norm = ml_exp_core::tracking::parse_wandb_mirror(&raw).ok_or_else(|| {
                Error::Submit(format!(
                    "invalid `wandb_mirror` `{raw}` in batch defaults (expected `off`, `on_metric`, or `always`)"
                ))
            })?;
            d.wandb_mirror = Some(norm.to_owned());
        }
        "mlflow_experiment" => d.mlflow_experiment = Some(parse_string(val)?),
        "command" => d.command = parse_string_list(val)?,
        "env" => d.env.extend(parse_inline_table(val)?),
        "data" => {
            for (k, v) in parse_inline_table(val)? {
                d.data.retain(|(ek, _)| ek != &k);
                d.data.push((k, v));
            }
        }
        other => {
            return Err(Error::Submit(format!(
                "unknown key `{other}` in batch defaults"
            )));
        }
    }
    Ok(())
}

fn apply_run_kv(r: &mut BatchRun, key: &str, val: &str) -> Result<(), Error> {
    match key {
        "name" => r.name = parse_string(val)?,
        "project" => r.project = Some(parse_string(val)?),
        "executor" => r.executor = Some(parse_string(val)?),
        "profile" => r.profile = Some(parse_string(val)?),
        "dockerfile" => r.dockerfile = Some(parse_string(val)?),
        "gpus" => r.gpus = Some(parse_u32(val, key)?),
        "min_gpus" => r.min_gpus = Some(parse_u32(val, key)?),
        "queue_timeout" => r.queue_timeout = Some(parse_string(val)?),
        "target_gpus" => r.target_gpus = Some(parse_u32(val, key)?),
        "auto_upscale" => r.auto_upscale = Some(parse_bool(val)?),
        "cpus" => r.cpus = Some(parse_u32(val, key)?),
        "memory" => r.memory = Some(parse_u32(val, key)?),
        "time" => r.time = Some(parse_string(val)?),
        "allocation" => {
            let raw = parse_string(val)?;
            let norm = ml_exp_core::cloud::pai::Allocation::parse_flexible(&raw)
                .map(|a| a.name().to_owned())
                .unwrap_or(raw);
            r.allocation = Some(norm);
        }
        "priority" => r.priority = Some(parse_u32(val, key)? as u8),
        "keep_state" => r.keep_state = Some(parse_bool(val)?),
        "auto_purge_state_on_success" => r.auto_purge_state_on_success = Some(parse_bool(val)?),
        "checkpoint_glob" => r.checkpoint_glob = Some(parse_string(val)?),
        "checkpoint_archive" => r.checkpoint_archive = Some(parse_string(val)?),
        "no_checkpoints" => r.no_checkpoints = Some(parse_bool(val)?),
        "retry_on_preempt" => r.retry_on_preempt = Some(parse_u32(val, key)?),
        "max_continuations" => r.max_continuations = Some(parse_u32(val, key)?),
        "drain_grace" => r.drain_grace = Some(parse_string(val)?),
        "stall_timeout" => r.stall_timeout = Some(parse_string(val)?),
        "torchrun" => r.torchrun = Some(parse_bool(val)?),
        "launcher" => r.launcher = Some(parse_string(val)?),
        "fork_state" => r.fork_state = Some(parse_string(val)?),
        "resume_from" => r.resume_from = Some(parse_string(val)?),
        "wandb_resume_from" | "lineage" => r.wandb_resume_from = Some(parse_string(val)?),
        "wandb_mirror" => {
            let raw = parse_string(val)?;
            let norm = ml_exp_core::tracking::parse_wandb_mirror(&raw).ok_or_else(|| {
                Error::Submit(format!(
                    "invalid `wandb_mirror` `{raw}` in `[[runs]]` entry (expected `off`, `on_metric`, or `always`)"
                ))
            })?;
            r.wandb_mirror = Some(norm.to_owned());
        }
        "new_wandb_run" => r.new_wandb_run = Some(parse_bool(val)?),
        "seed" => r.seed = Some(parse_i64(val, key)?),
        "command" => r.command = parse_string_list(val)?,
        "args" => r.args = parse_string_list(val)?,
        "env" => r.env.extend(parse_inline_table(val)?),
        "data" => {
            for (k, v) in parse_inline_table(val)? {
                r.data.retain(|(ek, _)| ek != &k);
                r.data.push((k, v));
            }
        }
        other => {
            return Err(Error::Submit(format!(
                "unknown key `{other}` in `[[runs]]` entry"
            )));
        }
    }
    Ok(())
}

fn parse_toml(text: &str) -> Result<BatchSpec, Error> {
    enum Section {
        Defaults,
        DefaultsEnv,
        DefaultsData,
        Run,
        RunEnv,
        RunData,
    }
    let mut spec = BatchSpec::default();
    let mut section = Section::Defaults;

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(arr_hdr) = line.strip_prefix("[[").and_then(|s| s.strip_suffix("]]")) {
            match arr_hdr.trim() {
                "runs" => {
                    spec.runs.push(BatchRun::default());
                    section = Section::Run;
                }
                other => {
                    return Err(Error::Submit(format!(
                        "line {}: unsupported array table `[[{other}]]` (expected `[[runs]]`)",
                        line_no + 1
                    )));
                }
            }
            continue;
        }
        if let Some(tbl_hdr) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            match tbl_hdr.trim() {
                "defaults" => section = Section::Defaults,
                "defaults.env" | "env" => section = Section::DefaultsEnv,
                "defaults.data" | "data" => section = Section::DefaultsData,
                "runs.env" => {
                    if spec.runs.is_empty() {
                        return Err(Error::Submit(format!(
                            "line {}: `[runs.env]` must follow a `[[runs]]` header",
                            line_no + 1
                        )));
                    }
                    section = Section::RunEnv;
                }
                "runs.data" => {
                    if spec.runs.is_empty() {
                        return Err(Error::Submit(format!(
                            "line {}: `[runs.data]` must follow a `[[runs]]` header",
                            line_no + 1
                        )));
                    }
                    section = Section::RunData;
                }
                other => {
                    return Err(Error::Submit(format!(
                        "line {}: unsupported table `[{other}]` in batch spec",
                        line_no + 1
                    )));
                }
            }
            continue;
        }
        let Some((raw_k, raw_v)) = line.split_once('=') else {
            return Err(Error::Submit(format!(
                "line {}: expected `key = value`",
                line_no + 1
            )));
        };
        let key = raw_k.trim().trim_matches('"').trim_matches('\'');
        let val = raw_v.trim();
        match section {
            Section::Defaults => apply_default_kv(&mut spec.defaults, key, val)?,
            Section::DefaultsEnv => {
                spec.defaults.env.insert(key.to_owned(), parse_string(val)?);
            }
            Section::DefaultsData => {
                let v = parse_string(val)?;
                spec.defaults.data.retain(|(ek, _)| ek != key);
                spec.defaults.data.push((key.to_owned(), v));
            }
            Section::Run => {
                let run = spec.runs.last_mut().expect("active run");
                apply_run_kv(run, key, val)?;
            }
            Section::RunEnv => {
                let run = spec.runs.last_mut().expect("active run");
                run.env.insert(key.to_owned(), parse_string(val)?);
            }
            Section::RunData => {
                let run = spec.runs.last_mut().expect("active run");
                let v = parse_string(val)?;
                run.data.retain(|(ek, _)| ek != key);
                run.data.push((key.to_owned(), v));
            }
        }
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_toml_batch_spec_with_defaults_and_runs() {
        let toml = r#"
project = "rgdn"
executor = "pai-h200"
profile = "train"
gpus = 2
time = "4h"

[env]
WANDB_MODE = "online"

[[runs]]
name = "ablation-lr1"
args = ["--lr", "1e-4"]
env = { TAG = "lr1" }

[[runs]]
name = "ablation-lr3"
gpus = 4
executor = "wyd-h200"
fork_state = "base-run"
args = ["--lr", "3e-4"]

[runs.env]
TAG = "lr3"
"#;
        let spec = BatchSpec::parse(toml).unwrap();
        assert_eq!(spec.defaults.project.as_deref(), Some("rgdn"));
        assert_eq!(spec.defaults.gpus, Some(2));
        assert_eq!(
            spec.defaults.env.get("WANDB_MODE").map(String::as_str),
            Some("online")
        );
        assert_eq!(spec.runs.len(), 2);
        assert_eq!(spec.runs[0].name, "ablation-lr1");
        assert_eq!(spec.runs[0].args, vec!["--lr", "1e-4"]);
        assert_eq!(spec.runs[0].env.get("TAG").map(String::as_str), Some("lr1"));
        assert_eq!(spec.runs[1].name, "ablation-lr3");
        assert_eq!(spec.runs[1].gpus, Some(4));
        assert_eq!(spec.runs[1].fork_state.as_deref(), Some("base-run"));
        assert_eq!(spec.runs[1].env.get("TAG").map(String::as_str), Some("lr3"));
    }

    #[test]
    fn one_evaluation_can_opt_out_without_changing_the_training_runs() {
        for raw in [
            r#"
[defaults]
checkpoint_glob = "steps/*.pt"
checkpoint_archive = "all"
[[runs]]
name = "eval"
no_checkpoints = true
[[runs]]
name = "train"
checkpoint_archive = "final"
"#,
            r#"{"defaults":{"checkpoint_glob":"steps/*.pt","checkpoint_archive":"all"},
"runs":[{"name":"eval","no_checkpoints":true},{"name":"train","checkpoint_archive":"final"}]}"#,
        ] {
            let batch = BatchSpec::parse(raw).unwrap();
            let cli = CheckpointSettings::default();
            let eval = batch.runs[0].checkpoints(&batch.defaults, &cli);
            let train = batch.runs[1].checkpoints(&batch.defaults, &cli);
            assert_eq!(
                eval,
                CheckpointSettings {
                    disabled: Some(true),
                    ..Default::default()
                }
            );
            assert_eq!(train.glob.as_deref(), Some("steps/*.pt"));
            assert_eq!(train.archive.as_deref(), Some("final"));
        }
    }

    #[test]
    fn rejects_empty_or_duplicate_batch_specs() {
        assert!(BatchSpec::parse("project = \"demo\"").is_err());
        let dup = r#"
[[runs]]
name = "same-run"
[[runs]]
name = "same-run"
"#;
        assert!(BatchSpec::parse(dup).is_err());
    }
}

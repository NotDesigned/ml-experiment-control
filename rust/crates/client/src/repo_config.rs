//! Repository-level defaults from `ml-exp.toml` or `pyproject.toml` (`[tool.ml-exp]`).
//! Eliminates repetitive CLI flags while letting explicit CLI flags always win.
use crate::{Error, submit};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const MAX_CONFIG_BYTES: u64 = 256 * 1024;
pub const DEFAULT_CONTAINER_PATH: &str =
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RepoConfig {
    pub root: Option<PathBuf>,
    pub project: Option<String>,
    pub group: Option<String>,
    pub executor: Option<String>,
    pub dockerfile: Option<String>,
    pub runtime: Option<String>,
    pub wandb_project: Option<String>,
    pub wandb_mirror: Option<String>,
    pub mlflow_experiment: Option<String>,
    pub tracking: Option<submit::Tracking>,
    pub allocation: Option<String>,
    pub priority: Option<u8>,
    pub retry_on_preempt: Option<u32>,
    pub max_continuations: Option<u32>,
    pub drain_grace_seconds: Option<u64>,
    pub stall_timeout_seconds: Option<u64>,
    pub keep_state: Option<bool>,
    pub auto_purge_state_on_success: Option<bool>,
    pub checkpoint_glob: Option<String>,
    pub checkpoint_archive: Option<String>,
    pub no_checkpoints: Option<bool>,
    pub torchrun: Option<bool>,
    pub auto_update: Option<bool>,
    pub gpus: Option<u32>,
    pub cpus: Option<u32>,
    pub memory: Option<u32>,
    pub walltime_seconds: Option<u64>,
    pub min_gpus: Option<u32>,
    pub fallback_timeout_seconds: Option<u64>,
    pub target_gpus: Option<u32>,
    pub auto_upscale: Option<bool>,
    pub path_prepend: Vec<String>,
    pub metrics: Vec<String>,
    pub display: ml_exp_core::metric_view::Rules,
    pub workspace: Option<ml_exp_core::metric_view::Workspace>,
    pub periodic_eval: serde_json::Map<String, serde_json::Value>,
    pub command: Vec<String>,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub data: Vec<(String, String)>,
    pub shared_datasets: Vec<String>,
    pub exclude: Vec<String>,
    pub active_executors: Vec<String>,
    pub ignore_executors: Vec<String>,
    pub backend_timeout_seconds: Option<u64>,
    /// Per-executor override sections (`[executors.<name>]` in `ml-exp.toml` or
    /// `[tool.ml-exp.executors.<name>]` in `pyproject.toml`).
    pub executors: BTreeMap<String, RepoConfig>,
    /// Reusable task profile templates (`[profiles.<name>]` in `ml-exp.toml` or
    /// `[tool.ml-exp.profiles.<name>]` in `pyproject.toml`).
    pub profiles: BTreeMap<String, RepoConfig>,
}

impl RepoConfig {
    fn merge_from(&mut self, ov: &RepoConfig) {
        if ov.project.is_some() {
            self.project = ov.project.clone();
        }
        if ov.group.is_some() {
            self.group = ov.group.clone();
        }
        if ov.executor.is_some() {
            self.executor = ov.executor.clone();
        }
        if ov.dockerfile.is_some() {
            self.dockerfile = ov.dockerfile.clone();
        }
        if ov.runtime.is_some() {
            self.runtime = ov.runtime.clone();
        }
        if ov.wandb_project.is_some() {
            self.wandb_project = ov.wandb_project.clone();
        }
        if ov.wandb_mirror.is_some() {
            self.wandb_mirror = ov.wandb_mirror.clone();
        }
        if ov.mlflow_experiment.is_some() {
            self.mlflow_experiment = ov.mlflow_experiment.clone();
        }
        if ov.tracking.is_some() {
            self.tracking = ov.tracking;
        }
        if ov.allocation.is_some() {
            self.allocation = ov.allocation.clone();
        }
        if ov.priority.is_some() {
            self.priority = ov.priority;
        }
        if ov.retry_on_preempt.is_some() {
            self.retry_on_preempt = ov.retry_on_preempt;
        }
        if ov.max_continuations.is_some() {
            self.max_continuations = ov.max_continuations;
        }
        if ov.drain_grace_seconds.is_some() {
            self.drain_grace_seconds = ov.drain_grace_seconds;
        }
        if ov.stall_timeout_seconds.is_some() {
            self.stall_timeout_seconds = ov.stall_timeout_seconds;
        }
        if ov.keep_state.is_some() {
            self.keep_state = ov.keep_state;
        }
        if ov.auto_purge_state_on_success.is_some() {
            self.auto_purge_state_on_success = ov.auto_purge_state_on_success;
        }
        if ov.checkpoint_glob.is_some() {
            self.checkpoint_glob = ov.checkpoint_glob.clone();
        }
        if ov.checkpoint_archive.is_some() {
            self.checkpoint_archive = ov.checkpoint_archive.clone();
        }
        if ov.no_checkpoints.is_some() {
            self.no_checkpoints = ov.no_checkpoints;
        }
        if ov.torchrun.is_some() {
            self.torchrun = ov.torchrun;
        }
        if ov.auto_update.is_some() {
            self.auto_update = ov.auto_update;
        }
        if ov.gpus.is_some() {
            self.gpus = ov.gpus;
        }
        if ov.cpus.is_some() {
            self.cpus = ov.cpus;
        }
        if ov.memory.is_some() {
            self.memory = ov.memory;
        }
        if ov.walltime_seconds.is_some() {
            self.walltime_seconds = ov.walltime_seconds;
        }
        if ov.min_gpus.is_some() {
            self.min_gpus = ov.min_gpus;
        }
        if ov.fallback_timeout_seconds.is_some() {
            self.fallback_timeout_seconds = ov.fallback_timeout_seconds;
        }
        if ov.target_gpus.is_some() {
            self.target_gpus = ov.target_gpus;
        }
        if ov.auto_upscale.is_some() {
            self.auto_upscale = ov.auto_upscale;
        }
        if !ov.path_prepend.is_empty() {
            self.path_prepend = ov.path_prepend.clone();
        }
        if !ov.metrics.is_empty() {
            self.metrics = ov.metrics.clone();
        }
        if !ov.command.is_empty() {
            self.command = ov.command.clone();
        }
        if !ov.args.is_empty() {
            self.args = ov.args.clone();
        }
        for (k, v) in &ov.env {
            self.env.insert(k.clone(), v.clone());
        }
        for (k, v) in &ov.data {
            self.data.retain(|(existing, _)| existing != k);
            self.data.push((k.clone(), v.clone()));
        }
        for name in &ov.shared_datasets {
            if !self.shared_datasets.iter().any(|n| n == name) {
                self.shared_datasets.push(name.clone());
            }
        }
        for pat in &ov.exclude {
            if !self.exclude.iter().any(|p| p == pat) {
                self.exclude.push(pat.clone());
            }
        }
        if !ov.active_executors.is_empty() {
            self.active_executors = ov.active_executors.clone();
        }
        for pat in &ov.ignore_executors {
            if !self.ignore_executors.iter().any(|p| p == pat) {
                self.ignore_executors.push(pat.clone());
            }
        }
        if ov.backend_timeout_seconds.is_some() {
            self.backend_timeout_seconds = ov.backend_timeout_seconds;
        }
    }

    /// Whether `executor_id` should be shown/probed by default in `ml-exp backend`
    /// given `active_executors` and `ignore_executors` in `ml-exp.toml`.
    pub fn allows_executor_in_listing(&self, executor_id: &str) -> bool {
        if !self.active_executors.is_empty()
            && !self
                .active_executors
                .iter()
                .any(|pat| crate::presentation::glob_match(pat, executor_id))
        {
            return false;
        }
        if self
            .ignore_executors
            .iter()
            .any(|pat| crate::presentation::glob_match(pat, executor_id))
        {
            return false;
        }
        true
    }

    /// Merge `[executors.<chosen>]` overrides on top of top-level defaults.
    pub fn for_executor(&self, executor: Option<&str>) -> Self {
        let mut merged = self.clone();
        if let Some(ov) = executor.and_then(|name| self.executors.get(name)) {
            merged.merge_from(ov);
        }
        merged
    }

    /// Apply `[profiles.<name>]` task template overrides on top of this config.
    pub fn with_profile(&self, profile: &str) -> Result<Self, Error> {
        let Some(ov) = self.profiles.get(profile) else {
            let known: Vec<&str> = self.profiles.keys().map(String::as_str).collect();
            let hint = if known.is_empty() {
                "no [profiles.<name>] sections defined in ml-exp.toml".into()
            } else {
                format!("available profiles: {}", known.join(", "))
            };
            return Err(Error::Submit(format!(
                "unknown profile '{profile}' ({hint})"
            )));
        };
        let mut merged = self.clone();
        merged.merge_from(ov);
        Ok(merged)
    }
    /// Discover `ml-exp.toml` or `pyproject.toml` (`[tool.ml-exp]`) walking upward from `start`.
    pub fn discover(start: &Path) -> Result<Self, Error> {
        let base = if start.is_absolute() {
            start.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(start))
                .unwrap_or_else(|_| start.to_path_buf())
        };
        let dir = if base.is_file() {
            base.parent().unwrap_or(start).to_path_buf()
        } else {
            base
        };
        for ancestor in dir.ancestors() {
            let ml_toml = ancestor.join("ml-exp.toml");
            if ml_toml.is_file() {
                let text = read_bounded(&ml_toml)?;
                let mut cfg = Self::parse_ml_exp_toml(&text)?;
                cfg.root = Some(ancestor.to_path_buf());
                return Ok(cfg);
            }
            let pyproject = ancestor.join("pyproject.toml");
            if pyproject.is_file() {
                let text = read_bounded(&pyproject)?;
                if let Some(mut cfg) = Self::parse_pyproject_toml(&text)? {
                    cfg.root = Some(ancestor.to_path_buf());
                    return Ok(cfg);
                }
            }
        }
        Ok(Self::default())
    }

    pub fn effective_env(&self) -> BTreeMap<String, String> {
        let mut out = self.env.clone();
        if !self.path_prepend.is_empty() && !out.contains_key("PATH") {
            let mut parts: Vec<&str> = self.path_prepend.iter().map(String::as_str).collect();
            parts.push(DEFAULT_CONTAINER_PATH);
            out.insert("PATH".into(), parts.join(":"));
        }
        out
    }

    pub fn parse_ml_exp_toml(text: &str) -> Result<Self, Error> {
        parse_sections(text, false).map(|(_, cfg)| cfg)
    }

    pub fn parse_pyproject_toml(text: &str) -> Result<Option<Self>, Error> {
        let (found, cfg) = parse_sections(text, true)?;
        Ok(found.then_some(cfg))
    }
}

fn read_bounded(path: &Path) -> Result<String, Error> {
    let meta = std::fs::metadata(path)
        .map_err(|e| Error::Submit(format!("cannot read {}: {e}", path.display())))?;
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(Error::Submit(format!("{} exceeds 256 KiB", path.display())));
    }
    std::fs::read_to_string(path)
        .map_err(|e| Error::Submit(format!("cannot read {}: {e}", path.display())))
}

#[derive(Clone, PartialEq, Eq)]
enum Section {
    Workspace,
    Display(String),
    Periodic,
    Root,
    Env,
    Data,
    ExecutorRoot(String),
    ExecutorEnv(String),
    ExecutorData(String),
    ProfileRoot(String),
    ProfileEnv(String),
    ProfileData(String),
    Ignored,
}

fn parse_named_section(rest: &str, is_profile: bool) -> Section {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Section::Ignored;
    }
    if let Some(sub) = trimmed.strip_suffix(".env") {
        let name = unquote_key(sub.trim());
        return if name.is_empty() {
            Section::Ignored
        } else if is_profile {
            Section::ProfileEnv(name)
        } else {
            Section::ExecutorEnv(name)
        };
    }
    if let Some(sub) = trimmed.strip_suffix(".data") {
        let name = unquote_key(sub.trim());
        return if name.is_empty() {
            Section::Ignored
        } else if is_profile {
            Section::ProfileData(name)
        } else {
            Section::ExecutorData(name)
        };
    }
    let name = unquote_key(trimmed);
    if name.is_empty() || name.contains('.') {
        Section::Ignored
    } else if is_profile {
        Section::ProfileRoot(name)
    } else {
        Section::ExecutorRoot(name)
    }
}

fn parse_sections(text: &str, pyproject: bool) -> Result<(bool, RepoConfig), Error> {
    let mut cfg = RepoConfig::default();
    let mut section = if pyproject {
        Section::Ignored
    } else {
        Section::Root
    };
    let mut found_tool = !pyproject;
    let mut workspace = None;

    let mut lines = text.lines().enumerate().peekable();
    while let Some((lineno, raw_line)) = lines.next() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if line.starts_with("[[") {
                section = Section::Ignored;
                continue;
            }
            let header = line[1..line.len() - 1].trim();
            let norm: String = header.chars().filter(|c| !c.is_whitespace()).collect();
            let ext = if pyproject {
                norm.strip_prefix("tool.ml-exp.")
                    .or_else(|| norm.strip_prefix("tool.ml_exp."))
            } else {
                Some(norm.as_str())
            };
            if ext == Some("workspace") {
                if workspace.replace(serde_json::Map::new()).is_some() {
                    return Err(parse_err(lineno + 1, "duplicate workspace"));
                }
                found_tool = true;
                section = Section::Workspace;
                continue;
            }
            if ext == Some("periodic_eval") {
                found_tool = true;
                section = Section::Periodic;
                continue;
            }
            if let Some(pat) = ext.and_then(|s| s.strip_prefix("display.")) {
                let name = unquote_key(pat);
                if name.is_empty()
                    || cfg
                        .display
                        .insert(name.clone(), Default::default())
                        .is_some()
                {
                    return Err(parse_err(
                        lineno + 1,
                        "empty or duplicate metric display pattern",
                    ));
                }
                found_tool = true;
                section = Section::Display(name);
                continue;
            }
            section = if pyproject {
                match norm.as_str() {
                    "tool.ml-exp" | "tool.ml_exp" => {
                        found_tool = true;
                        Section::Root
                    }
                    "tool.ml-exp.env" | "tool.ml_exp.env" => {
                        found_tool = true;
                        Section::Env
                    }
                    "tool.ml-exp.data" | "tool.ml_exp.data" => {
                        found_tool = true;
                        Section::Data
                    }
                    other => {
                        if let Some(rest) = other
                            .strip_prefix("tool.ml-exp.executors.")
                            .or_else(|| other.strip_prefix("tool.ml_exp.executors."))
                            .or_else(|| other.strip_prefix("tool.ml-exp.executor."))
                            .or_else(|| other.strip_prefix("tool.ml_exp.executor."))
                        {
                            let s = parse_named_section(rest, false);
                            if s != Section::Ignored {
                                found_tool = true;
                            }
                            s
                        } else if let Some(rest) = other
                            .strip_prefix("tool.ml-exp.profiles.")
                            .or_else(|| other.strip_prefix("tool.ml_exp.profiles."))
                            .or_else(|| other.strip_prefix("tool.ml-exp.profile."))
                            .or_else(|| other.strip_prefix("tool.ml_exp.profile."))
                        {
                            let s = parse_named_section(rest, true);
                            if s != Section::Ignored {
                                found_tool = true;
                            }
                            s
                        } else {
                            Section::Ignored
                        }
                    }
                }
            } else {
                match norm.as_str() {
                    "ml-exp" | "ml_exp" => Section::Root,
                    "env" | "ml-exp.env" | "ml_exp.env" => Section::Env,
                    "data" | "ml-exp.data" | "ml_exp.data" => Section::Data,
                    other => {
                        if let Some(rest) = other
                            .strip_prefix("executors.")
                            .or_else(|| other.strip_prefix("executor."))
                            .or_else(|| other.strip_prefix("ml-exp.executors."))
                            .or_else(|| other.strip_prefix("ml_exp.executors."))
                            .or_else(|| other.strip_prefix("ml-exp.executor."))
                            .or_else(|| other.strip_prefix("ml_exp.executor."))
                        {
                            parse_named_section(rest, false)
                        } else if let Some(rest) = other
                            .strip_prefix("profiles.")
                            .or_else(|| other.strip_prefix("profile."))
                            .or_else(|| other.strip_prefix("ml-exp.profiles."))
                            .or_else(|| other.strip_prefix("ml_exp.profiles."))
                            .or_else(|| other.strip_prefix("ml-exp.profile."))
                            .or_else(|| other.strip_prefix("ml_exp.profile."))
                        {
                            parse_named_section(rest, true)
                        } else {
                            Section::Ignored
                        }
                    }
                }
            };
            continue;
        }
        if section == Section::Ignored {
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(parse_err(lineno + 1, "expected KEY = VALUE"));
        };
        let key = unquote_key(k_raw.trim());
        let mut rhs = v_raw.trim().to_owned();
        while (rhs.starts_with('[') && !rhs.ends_with(']'))
            || (rhs.starts_with('{') && !rhs.ends_with('}'))
        {
            let Some((_, next_raw)) = lines.next() else {
                return Err(parse_err(lineno + 1, "unclosed array or inline table"));
            };
            let piece = strip_toml_comment(next_raw).trim();
            if !piece.is_empty() {
                rhs.push(' ');
                rhs.push_str(piece);
            }
        }
        match &section {
            Section::Workspace => {
                let bad = || parse_err(lineno + 1, "invalid workspace option");
                let value = match key.as_str() {
                    "template" | "group_by" => {
                        serde_json::json!(parse_string(&rhs).ok_or_else(bad)?)
                    }
                    "auto_create" => serde_json::json!(parse_bool(&rhs).ok_or_else(bad)?),
                    _ => return Err(bad()),
                };
                if workspace
                    .as_mut()
                    .ok_or_else(bad)?
                    .insert(key, value)
                    .is_some()
                {
                    return Err(bad());
                }
            }
            Section::Periodic => {
                let bad = || parse_err(lineno + 1, "invalid periodic_eval option");
                let value = match key.as_str() {
                    "command" => serde_json::json!(
                        crate::toml_lite::parse_string_list(&rhs).ok_or_else(bad)?
                    ),
                    "executor" | "runtime" | "runtime_id" | "label" => {
                        serde_json::json!(parse_string(&rhs).ok_or_else(bad)?)
                    }
                    "every_steps" | "max_jobs" | "gpus" | "cpus" | "memory_gb"
                    | "walltime_seconds" => {
                        serde_json::json!(rhs.parse::<u64>().map_err(|_| bad())?)
                    }
                    _ => return Err(bad()),
                };
                if cfg.periodic_eval.insert(key, value).is_some() {
                    return Err(bad());
                }
            }
            Section::Display(pat) => {
                let rule = cfg.display.entry(pat.clone()).or_default();
                let bad = || parse_err(lineno + 1, "invalid metric display option");
                match key.as_str() {
                    "kind" => rule.kind = Some(parse_string(&rhs).ok_or_else(bad)?),
                    "group" => rule.group = Some(parse_string(&rhs).ok_or_else(bad)?),
                    "goal" => rule.goal = Some(parse_string(&rhs).ok_or_else(bad)?),
                    "primary" => rule.primary = Some(parse_bool(&rhs).ok_or_else(bad)?),
                    "publish" => rule.publish = Some(parse_bool(&rhs).ok_or_else(bad)?),
                    "visible" => rule.visible = Some(parse_bool(&rhs).ok_or_else(bad)?),
                    _ => return Err(bad()),
                }
            }
            Section::Env => {
                let val = parse_scalar_as_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "invalid env string"))?;
                cfg.env.insert(key, val);
            }
            Section::Data => {
                let val = parse_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "data target must be a string"))?;
                let parsed = submit::parse_data(&format!("{key}={val}"))
                    .map_err(|e| parse_err(lineno + 1, &e))?;
                cfg.data.retain(|(n, _)| n != &parsed.0);
                cfg.data.push(parsed);
            }
            Section::Root => apply_root_key(&mut cfg, &key, &rhs, lineno + 1)?,
            Section::ExecutorRoot(name) => {
                let entry = cfg.executors.entry(name.clone()).or_default();
                apply_root_key(entry, &key, &rhs, lineno + 1)?;
            }
            Section::ExecutorEnv(name) => {
                let val = parse_scalar_as_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "invalid env string"))?;
                cfg.executors
                    .entry(name.clone())
                    .or_default()
                    .env
                    .insert(key, val);
            }
            Section::ExecutorData(name) => {
                let val = parse_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "data target must be a string"))?;
                let parsed = submit::parse_data(&format!("{key}={val}"))
                    .map_err(|e| parse_err(lineno + 1, &e))?;
                let entry = cfg.executors.entry(name.clone()).or_default();
                entry.data.retain(|(n, _)| n != &parsed.0);
                entry.data.push(parsed);
            }
            Section::ProfileRoot(name) => {
                let entry = cfg.profiles.entry(name.clone()).or_default();
                apply_root_key(entry, &key, &rhs, lineno + 1)?;
            }
            Section::ProfileEnv(name) => {
                let val = parse_scalar_as_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "invalid env string"))?;
                cfg.profiles
                    .entry(name.clone())
                    .or_default()
                    .env
                    .insert(key, val);
            }
            Section::ProfileData(name) => {
                let val = parse_string(&rhs)
                    .ok_or_else(|| parse_err(lineno + 1, "data target must be a string"))?;
                let parsed = submit::parse_data(&format!("{key}={val}"))
                    .map_err(|e| parse_err(lineno + 1, &e))?;
                let entry = cfg.profiles.entry(name.clone()).or_default();
                entry.data.retain(|(n, _)| n != &parsed.0);
                entry.data.push(parsed);
            }
            Section::Ignored => {}
        }
    }
    cfg.workspace = workspace
        .map(|map| serde_json::from_value(serde_json::Value::Object(map)))
        .transpose()
        .map_err(|_| {
            parse_err(
                1,
                "workspace requires template llm-training and group_by group",
            )
        })?;
    if !ml_exp_core::metric_view::validate(&cfg.display) {
        return Err(parse_err(1, "invalid metric display rules"));
    }
    Ok((found_tool, cfg))
}

fn apply_root_key(cfg: &mut RepoConfig, key: &str, rhs: &str, line: usize) -> Result<(), Error> {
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
            cfg.checkpoint_glob = Some(s);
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
            cfg.checkpoint_archive = Some(mode.as_str().to_owned());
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
            cfg.no_checkpoints = Some(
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

fn parse_err(line: usize, msg: &str) -> Error {
    Error::Submit(format!("ml-exp repo config line {line}: {msg}"))
}

fn strip_toml_comment(line: &str) -> &str {
    crate::toml_lite::strip_comment(line)
}

fn unquote_key(raw: &str) -> String {
    crate::toml_lite::unquote_key(raw)
}

fn parse_bool(raw: &str) -> Option<bool> {
    crate::toml_lite::parse_bool(raw)
}

fn parse_string(raw: &str) -> Option<String> {
    crate::toml_lite::parse_string(raw)
}

fn parse_scalar_as_string(raw: &str) -> Option<String> {
    crate::toml_lite::parse_scalar_as_string(raw)
}

fn parse_string_array(raw: &str) -> Option<Vec<String>> {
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

fn parse_inline_table(raw: &str) -> Option<Vec<(String, String)>> {
    crate::toml_lite::parse_inline_table(raw, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_profile_overrides_inherited_checkpoint_management() {
        let cfg = RepoConfig::parse_ml_exp_toml(
            r#"
checkpoint_glob = "weights/step-*.pt"
checkpoint_archive = "all"
[profiles.eval]
no_checkpoints = true
"#,
        )
        .unwrap();
        let eval = cfg.with_profile("eval").unwrap();
        assert_eq!(eval.no_checkpoints, Some(true));
        assert_eq!(eval.checkpoint_glob, None);
        assert_eq!(eval.checkpoint_archive, None);
        assert_eq!(cfg.checkpoint_glob.as_deref(), Some("weights/step-*.pt"));
    }

    #[test]
    fn parses_ml_exp_toml_and_pyproject_tool_section() {
        let toml_src = r#"
# R-GDN repo defaults
project = "slowrun-restart-20261016"
wandb_project = "r-gdn"
executor = "pai-h200"
dockerfile = "Docker/Dockerfile.pai"
allocation = "allow_idle"
retry_on_preempt = 5
keep_state = true
checkpoint_glob = "work/train/checkpoints/step_*.pt"
torchrun = true
time = "2h"
path_prepend = ["/opt/venv/bin"]
metrics = ["val/loss", "eval/recall6_f1_mean"]

[env]
OMP_NUM_THREADS = 4
PYTHONUNBUFFERED = "1"

[data]
eval_benchmarks = "@eval_v2"
"#;
        let cfg = RepoConfig::parse_ml_exp_toml(toml_src).unwrap();
        assert_eq!(cfg.project.as_deref(), Some("slowrun-restart-20261016"));
        assert_eq!(cfg.wandb_project.as_deref(), Some("r-gdn"));
        assert_eq!(cfg.executor.as_deref(), Some("pai-h200"));
        assert_eq!(cfg.dockerfile.as_deref(), Some("Docker/Dockerfile.pai"));
        assert_eq!(cfg.retry_on_preempt, Some(5));
        assert_eq!(cfg.keep_state, Some(true));
        assert_eq!(
            cfg.checkpoint_glob.as_deref(),
            Some("work/train/checkpoints/step_*.pt")
        );
        assert_eq!(cfg.torchrun, Some(true));
        assert_eq!(cfg.walltime_seconds, Some(7200));
        assert_eq!(cfg.metrics, vec!["val/loss", "eval/recall6_f1_mean"]);
        let env = cfg.effective_env();
        assert_eq!(env["OMP_NUM_THREADS"], "4");
        assert!(env["PATH"].starts_with("/opt/venv/bin:/usr/local/sbin:"));
        assert_eq!(
            cfg.data,
            vec![("eval_benchmarks".to_owned(), "@eval_v2".to_owned())]
        );

        let multi = r#"
project = "demo"
executor = "pai-h200"
allocation = "auto"
gpus = 2
time = "2h"

[executors.pai-h200]
allocation = "guaranteed"
gpus = 1

[executors.wyd-h200]
gpus = 4
time = "6h"
dockerfile = "Docker/Dockerfile.slurm"

[executors.wyd-h200.env]
NCCL_DEBUG = "INFO"
"#;
        let parsed = RepoConfig::parse_ml_exp_toml(multi).unwrap();
        let pai = parsed.for_executor(Some("pai-h200"));
        assert_eq!(pai.allocation.as_deref(), Some("guaranteed"));
        assert_eq!(pai.gpus, Some(1));
        assert_eq!(pai.walltime_seconds, Some(7200));
        let slurm = parsed.for_executor(Some("wyd-h200"));
        assert_eq!(slurm.gpus, Some(4));
        assert_eq!(slurm.walltime_seconds, Some(21600));
        assert_eq!(slurm.dockerfile.as_deref(), Some("Docker/Dockerfile.slurm"));
        assert_eq!(
            slurm.env.get("NCCL_DEBUG").map(String::as_str),
            Some("INFO")
        );

        let pyproj = r#"
[project]
name = "r-gdn"

[tool.ml-exp]
project = "r-gdn"
executor = "pai-h200"
gpus = 4

[tool.ml-exp.env]
TOKENIZERS_PARALLELISM = "false"
"#;
        let py_cfg = RepoConfig::parse_pyproject_toml(pyproj).unwrap().unwrap();
        assert_eq!(py_cfg.project.as_deref(), Some("r-gdn"));
        assert_eq!(py_cfg.gpus, Some(4));
        assert_eq!(py_cfg.env["TOKENIZERS_PARALLELISM"], "false");

        let profiled = r#"
project = "demo"
gpus = 1

[profiles.lm500m]
gpus = 2
time = "6h"
keep_state = true
launcher = "torchrun"
command = ["python3", "train.py", "--batch-size", "32"]

[profiles.lm500m.env]
HF_HUB_OFFLINE = "1"
"#;
        let base = RepoConfig::parse_ml_exp_toml(profiled).unwrap();
        let prof = base.with_profile("lm500m").unwrap();
        assert_eq!(prof.gpus, Some(2));
        assert_eq!(prof.walltime_seconds, Some(21600));
        assert_eq!(prof.keep_state, Some(true));
        assert_eq!(prof.torchrun, Some(true));
        assert_eq!(
            prof.command,
            vec!["python3", "train.py", "--batch-size", "32"]
        );
        assert_eq!(prof.env["HF_HUB_OFFLINE"], "1");
        assert!(base.with_profile("missing").is_err());

        // Singular `[executor.<name>]` alias works identically to `[executors.<name>]`.
        let singular = r#"
project = "demo"
gpus = 2

[executor.pai-h200]
allocation = "guaranteed"

[executor.pai-h200.env]
PAI_FLAG = "1"

[executor.wyd-h200]
gpus = 4
"#;
        let s_cfg = RepoConfig::parse_ml_exp_toml(singular).unwrap();
        let s_pai = s_cfg.for_executor(Some("pai-h200"));
        assert_eq!(s_pai.allocation.as_deref(), Some("guaranteed"));
        assert_eq!(s_pai.env.get("PAI_FLAG").map(String::as_str), Some("1"));
        let s_wyd = s_cfg.for_executor(Some("wyd-h200"));
        assert_eq!(s_wyd.allocation, None);
        assert_eq!(s_wyd.gpus, Some(4));

        let backend_filter_toml = r#"
project = "demo"
ignore_executors = ["wyd-*"]
active_executors = ["pai-*", "local-5090", "wyd-l40s"]
backend_timeout = "3s"
"#;
        let b_cfg = RepoConfig::parse_ml_exp_toml(backend_filter_toml).unwrap();
        assert_eq!(b_cfg.backend_timeout_seconds, Some(3));
        assert!(b_cfg.allows_executor_in_listing("pai-h200"));
        assert!(b_cfg.allows_executor_in_listing("local-5090"));
        // `wyd-l40s` matches `active_executors`, but `ignore_executors` still wins.
        assert!(!b_cfg.allows_executor_in_listing("wyd-l40s"));
        assert!(!b_cfg.allows_executor_in_listing("wyd-h100"));
        assert!(!b_cfg.allows_executor_in_listing("colab-a100"));
    }
}

#[test]
fn periodic_plan_and_display_are_independent_of_the_metric_schema() {
    let (_, cfg) = parse_sections(
        r#"
[display."eval/*"]
kind = "detail"
visible = false
[display."eval/quick/recall"]
group = "quick"
goal = "maximize"
primary = true
[periodic_eval]
command = ["python", "eval.py", "task=a,b"]
every_steps = 2000
label = "quick"
max_jobs = 4
cpus = 4
memory_gb = 16
gpus = 1
walltime_seconds = 1200
"#,
        false,
    )
    .unwrap();
    let plan: ml_exp_core::periodic::Plan =
        serde_json::from_value(serde_json::Value::Object(cfg.periodic_eval)).unwrap();
    assert!(plan.validate());
    assert_eq!(plan.command[2], "task=a,b");
    assert_eq!(cfg.display["eval/*"].visible, Some(false));
    assert_eq!(cfg.display["eval/quick/recall"].primary, Some(true));
}

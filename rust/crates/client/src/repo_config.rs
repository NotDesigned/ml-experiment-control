//! Repository-level defaults from `ml-exp.toml` or `pyproject.toml` (`[tool.ml-exp]`).
//! Eliminates repetitive CLI flags while letting explicit CLI flags always win.
use crate::{Error, submit};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[cfg(test)]
mod periodic_tests;
mod sections;
mod values;
use sections::parse_sections;
use values::{
    apply_root_key, parse_bool, parse_err, parse_scalar_as_string, parse_string,
    strip_toml_comment, unquote_key,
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
    pub checkpoints: submit::CheckpointSettings,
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
        self.checkpoints = self.checkpoints.clone().overlay(ov.checkpoints.clone());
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

#[cfg(test)]
mod tests;

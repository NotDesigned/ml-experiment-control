//! What is left of ml-exp.toml beside an experiment file, which comes before it.
use super::*;
use crate::note_once;
use serde_json::{Value, json};

/// What an experiment file says at this path. A `null` says nothing.
pub fn said<'a>(file: &'a Value, path: &str) -> Option<&'a Value> {
    file.pointer(path).filter(|value| !value.is_null())
}

struct Beside<'a> {
    file: &'a Value,
    /// Settings that both give, with different values.
    unused: Vec<&'static str>,
}

impl Beside<'_> {
    fn setting<T: serde::Serialize>(
        &mut self,
        name: &'static str,
        path: &str,
        own: &mut Option<T>,
    ) {
        let Some(value) = said(self.file, path) else {
            return;
        };
        if own.take().is_some_and(|own| json!(own) != *value) {
            self.unused.push(name);
        }
    }
}

impl RepoConfig {
    /// Leave out every setting that the experiment file gives as well. Returns the names of
    /// those that had another value. `keep_state = true` stays, so that a file never lifts a
    /// pin without anybody noticing. `asked` is what `--tracking` or a batch says.
    pub fn beside_file(
        &mut self,
        file: &Value,
        asked: Option<submit::Tracking>,
    ) -> Vec<&'static str> {
        let mut both = Beside {
            file,
            unused: Vec::new(),
        };
        both.setting("executor", "/run/executor", &mut self.executor);
        both.setting("dockerfile", "/runtime/dockerfile", &mut self.dockerfile);
        both.setting("gpus", "/run/resources/gpus", &mut self.gpus);
        both.setting("cpus", "/run/resources/cpus", &mut self.cpus);
        both.setting("memory", "/run/resources/memory_gb", &mut self.memory);
        both.setting("time", "/run/walltime_seconds", &mut self.walltime_seconds);
        both.setting("group", "/run/group", &mut self.group);
        let allocation = "/run/scheduling/allocation";
        both.setting("allocation", allocation, &mut self.allocation);
        both.setting("priority", "/run/scheduling/priority", &mut self.priority);
        both.setting("torchrun", "/run/torchrun", &mut self.torchrun);
        both.setting("min_gpus", "/run/min_gpus", &mut self.min_gpus);
        let queued = "/run/fallback_timeout_seconds";
        both.setting("queue_timeout", queued, &mut self.fallback_timeout_seconds);
        both.setting("target_gpus", "/run/target_gpus", &mut self.target_gpus);
        let retries = "/run/retry_on_preempt";
        both.setting("retry_on_preempt", retries, &mut self.retry_on_preempt);
        let continuations = "/run/max_continuations";
        both.setting(
            "max_continuations",
            continuations,
            &mut self.max_continuations,
        );
        let drain = "/run/drain_grace_seconds";
        both.setting("drain_grace", drain, &mut self.drain_grace_seconds);
        let stall = "/run/stall_timeout_seconds";
        both.setting("stall_timeout", stall, &mut self.stall_timeout_seconds);
        both.setting(
            "auto_purge_state_on_success",
            "/run/auto_purge_state_on_success",
            &mut self.auto_purge_state_on_success,
        );
        let experiment = "/run/mlflow/experiment";
        both.setting("mlflow_experiment", experiment, &mut self.mlflow_experiment);
        both.setting(
            "wandb_project",
            "/run/wandb/project",
            &mut self.wandb_project,
        );
        both.setting("wandb_mirror", "/run/wandb/mirror", &mut self.wandb_mirror);
        both.setting("workspace", "/run/workspace", &mut self.workspace);
        let mut unused = both.unused;

        let mut unlike = |name, other: bool| {
            if other && !unused.contains(&name) {
                unused.push(name);
            }
        };
        let command: Vec<String> = said(file, "/run/command")
            .and_then(|command| serde_json::from_value(command.clone()).ok())
            .unwrap_or_default();
        if !command.is_empty() {
            unlike(
                "command",
                !self.command.is_empty() && self.command != command,
            );
            self.command = command;
        }
        let env = said(file, "/run/env").and_then(Value::as_object);
        for (name, value) in env.into_iter().flatten() {
            unlike(
                "env",
                self.env.remove(name).is_some_and(|own| own != *value),
            );
        }
        let display = said(file, "/run/display").and_then(Value::as_object);
        for (name, value) in display.into_iter().flatten() {
            let own = self.display.remove(name);
            let given = serde_json::from_value(value.clone()).ok();
            unlike("display", own.is_some() && own != given);
        }
        let data = said(file, "/run/data").and_then(Value::as_array);
        for input in data.into_iter().flatten() {
            self.data.retain(|(name, asset)| {
                let given = input["name"] == name.as_str();
                unlike("data", given && input["asset_id"] != asset.as_str());
                !given
            });
        }
        // Each of these also decides about another setting of ml-exp.toml.
        let is = |path: &str, value: bool| file.pointer(path) == Some(&Value::Bool(value));
        if is("/run/keep_state", true) {
            self.auto_purge_state_on_success = None;
        }
        if said(file, "/run/target_gpus").is_some() {
            self.auto_upscale = None;
        }
        if is("/run/wandb/enabled", true) && self.wandb_mirror.as_deref() == Some("off") {
            unlike("wandb_mirror", true);
            self.wandb_mirror = None;
        }
        if let Some(tracking) = &mut self.tracking {
            for (path, on) in [
                ("/run/mlflow/enabled", &mut tracking.mlflow),
                ("/run/wandb/enabled", &mut tracking.wandb),
            ] {
                if let Some(value) = file.pointer(path).and_then(Value::as_bool) {
                    unlike("tracking", *on != value);
                    *on = value;
                }
            }
            if is("/run/mlflow/enabled", false) && !asked.is_some_and(|t| t.mlflow) {
                self.mlflow_experiment = None;
            }
            if is("/run/wandb/enabled", false) && !asked.is_some_and(|t| t.wandb) {
                self.wandb_project = None;
                self.wandb_mirror = None;
            }
        }
        unused
    }

    /// Leave out what has no room in the number of GPUs that the experiment file asks for.
    pub fn fit_gpus(&mut self, gpus: u64) {
        let omit = |name: &str, value: u32| {
            note_once(format!(
                "note: omitting ml-exp.toml {name} ({value}) because the experiment file asks for {gpus} GPUs"
            ));
        };
        if let Some(least) = self.min_gpus.filter(|least| u64::from(*least) >= gpus) {
            omit("min_gpus", least);
            self.min_gpus = None;
            self.fallback_timeout_seconds = None;
        }
        if let Some(most) = self.target_gpus.filter(|most| u64::from(*most) < gpus) {
            omit("target_gpus", most);
            self.target_gpus = None;
        }
    }
}

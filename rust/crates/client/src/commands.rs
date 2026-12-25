//! One handler for each command, and what a handler may use.
use crate::cli_args::*;
use crate::{config_path, submissions_directory};
use ml_exp_client::{
    Client, artifacts, config, credentials, datasets, observation, presentation, read, submissions,
    watch,
};
use std::path::{Path, PathBuf};

pub(crate) mod active;
pub(crate) mod agent;
pub(crate) mod attach_eval;
pub(crate) mod backend;
pub(crate) mod cancel;
pub(crate) mod cat;
pub(crate) mod data;
pub(crate) mod data_checks;
pub(crate) mod environment;
pub(crate) mod exec;
pub(crate) mod expand;
pub(crate) mod feedback;
pub(crate) mod full_logs;
pub(crate) mod help;
pub(crate) mod list;
pub(crate) mod metrics;
pub(crate) mod offline;
pub(crate) mod output;
pub(crate) mod pause;
pub(crate) mod ps;
pub(crate) mod purge;
pub(crate) mod reconcile;
pub(crate) mod rescale;
pub(crate) mod results;
pub(crate) mod resume;
pub(crate) mod retry;
pub(crate) mod run_group;
pub(crate) mod run_plan;
pub(crate) mod settings;
pub(crate) mod state;
pub(crate) mod status;
pub(crate) mod storage;
pub(crate) mod wait;

use active::{env_group, fetch_active_runs};
use full_logs::{LogScan, enrich_full_logs};
use output::{Output, confirm, finish, hooks, printed, report, write_stdout_line};

pub(crate) type CommandResult = Result<Output, Box<dyn std::error::Error>>;

/// Everything settled before a handler starts.
pub(crate) struct Context<'a> {
    pub(crate) client: &'a Client,
    pub(crate) config: &'a Path,
    pub(crate) settings: &'a config::Settings,
    /// The nearest `ml-exp.toml`, read only for commands that use it.
    pub(crate) repo: &'a ml_exp_client::repo_config::RepoConfig,
    pub(crate) default_project: Option<&'a str>,
    pub(crate) default_executor: Option<&'a str>,
    pub(crate) json: bool,
}

impl Context<'_> {
    /// The project of `ml-exp.toml`, or the saved one where that names none.
    pub(crate) fn project(&self) -> Option<String> {
        ml_exp_client::repo_config::RepoConfig::discover(Path::new("."))
            .unwrap_or_default()
            .project
            .or_else(|| self.settings.project.clone())
    }
    /// Where this machine keeps the record of a Run, fetched first if it has none.
    pub(crate) fn run_directory(
        &self,
        project: Option<&str>,
        run: &str,
    ) -> Result<PathBuf, ml_exp_client::Error> {
        ml_exp_client::submit::sync_run_directory(
            self.client,
            &submissions_directory(self.config),
            project,
            self.project().as_deref(),
            run,
        )
    }
    /// The value itself with `--json`, otherwise its text.
    pub(crate) fn show(
        &self,
        value: serde_json::Value,
        text: impl FnOnce(&serde_json::Value) -> String,
    ) -> Output {
        if self.json {
            Output::Json(value)
        } else {
            Output::Text(text(&value))
        }
    }
}

/// The one Run that a command names, positionally or with `--run`.
pub(crate) fn one_run(
    positional: Option<String>,
    flag: Option<String>,
    missing: &'static str,
) -> Result<String, Box<dyn std::error::Error>> {
    if positional.is_some() && flag.is_some() {
        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
    }
    Ok(positional.or(flag).ok_or(missing)?)
}

/// Files and plans that a `run` command validated before the connection.
pub(crate) struct RunInputs {
    pub(crate) batch: Option<ml_exp_core::preparation::Batch>,
    pub(crate) experiment: Option<ml_exp_core::preparation::Request>,
    pub(crate) saved: Option<serde_json::Value>,
    pub(crate) submission_plan: Option<submissions::Plan>,
    pub(crate) watch_duration: Option<std::time::Duration>,
}

//! Optional MLflow publication over REST, beside and independent of W&B. Each
//! Attempt becomes one MLflow run in its project's experiment. A point's
//! timestamp is the run's start time plus its journal sequence, so every batch
//! is deterministic: a 200 from `runs/log-batch` advances the cursor, and after
//! an uncertain outcome the same batch is simply sent again. MLflow's SQL store
//! keeps one row per identical point, so a replay adds nothing.
#[cfg(test)]
pub(crate) mod fake;
mod mapping;
mod rest;
#[cfg(test)]
mod tests;

use super::Source;
use crate::background::Worker;
use crate::records::{RecordGuard, Store};
use ml_exp_core::{records::Scope, tracking::MlflowRouting};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

mod publishing;
mod stopping;
#[cfg(test)]
pub(crate) use publishing::publish_ended;
pub(crate) use publishing::{candidate_scopes, record_failure};
use publishing::{leader, publish_scope, save};
use stopping::{delivery_error, stop_if_missing};

/// Batches one scope sends before the publisher turns to the next Run.
const CHUNKS_PER_VISIT: usize = 8;
/// Journal events read for one batch; MLflow takes at most 1000 points.
const EVENTS_PER_BATCH: i64 = 1000;
const WINDOW_BYTES: usize = 4 * 1024 * 1024;
const ACK_PENDING: &str = "MLFLOW_ACK_PENDING";
const SYNCED: &str = "MLFLOW_SYNCED";
const FINISHED: &str = "MLFLOW_FINISHED";
const RETRY_PENDING: &str = "MLFLOW_RETRY_PENDING";
const STOPPED: &str = "MLFLOW_STOPPED";

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid MLflow publisher configuration")]
    Configuration,
    #[error("MLflow journal or private publication store unavailable")]
    Storage,
    #[error("MLflow publication identity is invalid")]
    Identity,
    #[error("MLflow publication cannot prove the Run's journal authority")]
    Journal,
    #[error("MLflow server unreachable; journal and cursor retained")]
    Unreachable,
    #[error("MLflow refused the configured credentials")]
    AuthFailed,
    #[error("MLflow has no such resource")]
    NotFound,
    #[error("MLflow resource already exists")]
    AlreadyExists,
    #[error("MLflow rejected a publication request")]
    Rejected,
    #[error("MLflow server error")]
    ServerError,
    #[error("MLflow response is invalid")]
    ResponseInvalid,
    #[error("the MLflow run of this Attempt was deleted")]
    RunMissing,
    #[error("the MLflow experiment of this project is deleted")]
    ExperimentDeleted,
}
impl Error {
    /// The fixed diagnostic shown in tracking status.
    pub fn code(self) -> &'static str {
        match self {
            Self::Configuration => "MLFLOW_CONFIGURATION_INVALID",
            Self::Storage => "PUBLISHER_UNAVAILABLE",
            Self::Identity => "MLFLOW_RECONCILE_REQUIRED",
            Self::Journal => "JOURNAL_AUTHORITY_UNAVAILABLE",
            Self::Unreachable => "MLFLOW_UNREACHABLE",
            Self::AuthFailed => "MLFLOW_AUTH_FAILED",
            Self::NotFound | Self::AlreadyExists | Self::Rejected => "MLFLOW_REQUEST_REJECTED",
            Self::ServerError => "MLFLOW_SERVER_ERROR",
            Self::ResponseInvalid => "MLFLOW_RESPONSE_INVALID",
            Self::RunMissing => "MLFLOW_RUN_MISSING",
            Self::ExperimentDeleted => "MLFLOW_EXPERIMENT_DELETED",
        }
    }
}
type Result<T> = std::result::Result<T, Error>;

/// The optional `mlflow` block of `tracking_config`.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "enabled")]
    pub enabled: bool,
    pub url: String,
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default)]
    pub password_file: Option<PathBuf>,
    #[serde(default)]
    pub token_file: Option<PathBuf>,
    #[serde(default)]
    pub ca_file: Option<PathBuf>,
    #[serde(default)]
    pub experiment_prefix: Option<String>,
    #[serde(default)]
    pub projects: Option<BTreeSet<String>>,
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
}
fn enabled() -> bool {
    true
}
impl Config {
    pub fn from_value(value: Value) -> Result<Self> {
        let config: Self = serde_json::from_value(value).map_err(why!(Error::Configuration))?;
        config.base()?;
        let printable = |text: &str, limit: usize| {
            !text.is_empty() && text.chars().count() <= limit && !text.chars().any(char::is_control)
        };
        match (&config.username, &config.password_file, &config.token_file) {
            (None, None, None) => {}
            (Some(username), Some(path), None)
                if printable(username, 256) && !username.contains(':') && path.is_absolute() => {}
            (None, None, Some(path)) if path.is_absolute() => {}
            _ => return Err(Error::Configuration),
        }
        if config
            .ca_file
            .as_ref()
            .is_some_and(|path| !path.is_absolute())
            || config
                .experiment_prefix
                .as_deref()
                .is_some_and(|prefix| !printable(prefix, 128))
            || config.projects.as_ref().is_some_and(|projects| {
                projects
                    .iter()
                    .any(|p| ml_exp_core::identity::validate_id(p).is_err())
            })
            || config
                .timeout_seconds
                .is_some_and(|seconds| !(1..=300).contains(&seconds))
        {
            return Err(Error::Configuration);
        }
        Ok(config)
    }
    /// The server address without a trailing slash. Credentials never travel
    /// in clear text: plain HTTP is accepted only for a loopback server.
    fn base(&self) -> Result<String> {
        let url = url::Url::parse(&self.url).map_err(why!(Error::Configuration))?;
        let loopback = match url.host() {
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            Some(url::Host::Domain(name)) => name == "localhost",
            None => return Err(Error::Configuration),
        };
        if !matches!(url.scheme(), "https" | "http")
            || url.scheme() == "http"
                && (self.username.is_some() || self.token_file.is_some())
                && !loopback
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(Error::Configuration);
        }
        Ok(url.as_str().trim_end_matches('/').to_owned())
    }
    fn read_secret(path: &std::path::Path, label: &'static str) -> Result<String> {
        let bytes = ml_exp_io::read_private(path, 4096, true).map_err(|_| Error::Configuration)?;
        let secret = std::str::from_utf8(&bytes)
            .map_err(|_| Error::Configuration)?
            .trim_end_matches(['\r', '\n']);
        if secret.is_empty() || secret.chars().any(char::is_control) {
            let _ = label;
            return Err(Error::Configuration);
        }
        Ok(secret.to_owned())
    }
    fn password(&self) -> Result<Option<String>> {
        self.password_file
            .as_deref()
            .map(|p| Self::read_secret(p, "MLflow password"))
            .transpose()
    }
    fn token(&self) -> Result<Option<String>> {
        self.token_file
            .as_deref()
            .map(|p| Self::read_secret(p, "MLflow token"))
            .transpose()
    }
    /// A CA certificate is public, so it may be readable by anyone.
    fn ca(&self) -> Result<Option<Vec<u8>>> {
        use std::io::Read;
        const LIMIT: u64 = 1024 * 1024;
        let Some(path) = &self.ca_file else {
            return Ok(None);
        };
        let mut pem = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| file.take(LIMIT + 1).read_to_end(&mut pem))
            .map_err(why!(Error::Configuration, "MLflow CA file unreadable"))?;
        if pem.len() as u64 > LIMIT {
            return Err(Error::Configuration);
        }
        Ok(Some(pem))
    }
    /// Local validation only: no MLflow request.
    pub fn check_references(&self) -> Result<()> {
        self.password()?;
        self.token()?;
        if let Some(pem) = self.ca()? {
            reqwest::Certificate::from_pem(&pem).map_err(why!(Error::Configuration))?;
        }
        Ok(())
    }
    pub fn routing(&self) -> MlflowRouting {
        MlflowRouting {
            enabled: self.enabled,
            experiment_prefix: self.experiment_prefix.clone().unwrap_or_default(),
            projects: self.projects.clone(),
        }
    }
}

pub struct Runtime {
    config: Config,
    base: String,
    client: rest::Client,
}
impl Runtime {
    pub fn open(config: Config) -> Result<Self> {
        let base = config.base()?;
        let auth = match (&config.username, config.password()?, config.token()?) {
            (Some(username), Some(password), None) => {
                Some(rest::Auth::Basic(username.clone(), password))
            }
            (None, None, Some(token)) => Some(rest::Auth::Bearer(token)),
            _ => None,
        };
        let client = rest::Client::new(
            &base,
            auth,
            config.ca()?.as_deref(),
            Duration::from_secs(config.timeout_seconds.unwrap_or(60)),
        )?;
        Ok(Self {
            config,
            base,
            client,
        })
    }
    pub fn enabled(&self) -> bool {
        self.config.enabled
    }
    pub fn routing(&self) -> MlflowRouting {
        self.config.routing()
    }
}

/// Private publication state of one scope, saved in `tracking/outbox.sqlite`.
/// Every field may be absent, so a later field never breaks an earlier state.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    #[serde(default)]
    status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// Every journal sequence up to this one is committed on MLflow.
    #[serde(default)]
    confirmed: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    experiment_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    run_id: Option<String>,
    /// The MLflow run's start time (ms): a point's timestamp is this plus its sequence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    timestamp_base: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    params_logged: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    skipped_params: Vec<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    skipped_points: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    skipped_tables: u64,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    skipped_names: BTreeSet<String>,
    /// The MLflow run carries its terminal status for every record up to `confirmed`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    finished: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    terminal_status: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    failures: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_attempt_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_confirmed_at: Option<String>,
}
fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// What the publisher thread remembers between visits: nothing it cannot read again.
#[derive(Default)]
pub(crate) struct Session {
    experiments: BTreeMap<String, String>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Next {
    /// More records are waiting: come back as soon as the other Runs had a turn.
    Backlog,
    Idle,
}

pub struct Publisher {
    _worker: Worker,
}
impl Publisher {
    /// One thread of its own, so a slow or failing MLflow server never delays
    /// W&B publication, and a W&B failure never delays MLflow.
    pub fn start(service: Arc<crate::api::Api>, runtime: Runtime) -> Result<Self> {
        if !runtime.enabled() {
            return Err(Error::Configuration);
        }
        let store = service.publisher_store().map_err(why!(Error::Storage))?;
        let leader = leader(&store)?;
        let worker = Worker::spawn("native-mlflow", move |stop| {
            let _leader = leader;
            let flag = stop.flag();
            let start = Instant::now();
            let clock = || start.elapsed().as_secs();
            let mut queue = super::queue::Queue::default();
            let mut session = Session::default();
            while !stop.requested() {
                let Some(scope) = queue.next(&store, &clock, || candidate_scopes(&store).ok())
                else {
                    if !stop.pause() {
                        break;
                    }
                    continue;
                };
                if queue.can_defer(&scope, &*service) {
                    queue.idle(&scope, clock());
                    continue;
                }
                let outcome =
                    publish_scope(&*service, &store, &runtime, &mut session, &scope, flag);
                let now = clock();
                match &outcome {
                    Ok(Next::Backlog) => queue.backlog(&scope, now),
                    Ok(Next::Idle) => queue.idle(&scope, now),
                    Err(_) => queue.failed(&scope, now),
                }
                if let Err(error) = outcome {
                    if !stop.requested() {
                        record_failure(&store, &scope, error);
                    }
                }
            }
        })
        .map_err(why!(Error::Storage))?;
        Ok(Self { _worker: worker })
    }
}

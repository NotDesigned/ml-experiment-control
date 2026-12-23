//! Ephemeral 0-GPU diagnostic execution HTTP routes (`POST /api/exec`, `GET /api/exec/{id}`).
use crate::{
    AppState,
    backends::cloud::service::EphemeralExecRequest,
    backends::slurm::service::SlurmExecRequest,
    error::{Error, error},
    http_effect::{self, OnTimeout},
};
use axum::{
    Router,
    body::Bytes,
    extract::{
        DefaultBodyLimit, Path, RawQuery, State,
        rejection::{BytesRejection, PathRejection},
    },
    response::Response,
    routing::{get, post},
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecBody {
    #[serde(default)]
    executor: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    mount_runs: Vec<MountEntry>,
    #[serde(default)]
    command: Vec<String>,
    #[serde(default)]
    script: Option<String>,
    #[serde(default)]
    gpus: u32,
    #[serde(default)]
    allocation: Option<String>,
    #[serde(default = "default_cpus")]
    cpus: u32,
    #[serde(default = "default_memory_gb")]
    memory_gb: u32,
    #[serde(default = "default_timeout_secs")]
    max_time_seconds: u64,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    code_source_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MountEntry {
    Pair([String; 2]),
    Run(String),
}

fn default_cpus() -> u32 {
    4
}
fn default_memory_gb() -> u32 {
    8
}
fn default_timeout_secs() -> u64 {
    600
}

const RECOVERY_HEADER: &str = "x-ml-exp-exec-request";

fn recovery_key(headers: &axum::http::HeaderMap) -> Result<Option<String>, Error> {
    let all = headers.get_all(RECOVERY_HEADER);
    let mut values = all.iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    let key = first.to_str().unwrap_or_default();
    if values.next().is_some() || key.len() != 32 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid("invalid exec request identifier"));
    }
    Ok(Some(key.to_owned()))
}

// Scoped to one authenticated router. Never keep the command or environment.
// Retain claims even when a result cannot be exposed or exceeds the cache budget.
enum Receipt {
    Running,
    Finished(std::time::Instant, Option<Bytes>),
}

#[derive(Default)]
struct Receipts(BTreeMap<String, Receipt>);

type SharedReceipts = Arc<std::sync::Mutex<Receipts>>;

impl Receipts {
    fn prune(&mut self) {
        self.0.retain(|_, entry| match entry {
            Receipt::Running => true,
            Receipt::Finished(at, _) => at.elapsed() < Duration::from_secs(300),
        });
    }

    fn claim(&mut self, key: &str) -> Result<(), Error> {
        self.prune();
        if self.0.contains_key(key) {
            return Err(error(
                409,
                "EXEC_ALREADY_STARTED",
                "exec request already claimed",
            ));
        }
        if self.0.len() >= 1024 {
            return Err(error(
                429,
                "EXEC_RECEIPTS_FULL",
                "exec recovery capacity reached",
            ));
        }
        self.0.insert(key.to_owned(), Receipt::Running);
        Ok(())
    }

    fn finish(&mut self, key: &str, result: Option<Bytes>) {
        self.prune();
        let used: usize = self
            .0
            .values()
            .map(|entry| match entry {
                Receipt::Finished(_, Some(bytes)) => bytes.len(),
                _ => 0,
            })
            .sum();
        let result =
            result.filter(|bytes| bytes.len() <= (32 * 1024 * 1024usize).saturating_sub(used));
        if let Some(entry @ Receipt::Running) = self.0.get_mut(key) {
            *entry = Receipt::Finished(std::time::Instant::now(), result);
        }
    }

    fn lookup(&mut self, key: &str) -> Result<Option<Bytes>, Error> {
        self.prune();
        match self.0.get(key) {
            Some(Receipt::Running) => Ok(None),
            Some(Receipt::Finished(_, Some(bytes))) => Ok(Some(bytes.clone())),
            _ => Err(error(
                404,
                "EXEC_RESULT_UNAVAILABLE",
                "exec result unavailable",
            )),
        }
    }
}

fn locked(receipts: &SharedReceipts) -> Result<std::sync::MutexGuard<'_, Receipts>, Error> {
    receipts.lock().map_err(|_| {
        error(
            500,
            "EXEC_RECOVERY_UNAVAILABLE",
            "exec recovery unavailable",
        )
    })
}

// Owned by the blocking worker, independent of the HTTP future. Unwinding
// leaves an expiring claim without a result, never a permanent Running entry.
struct ExecClaim<'a> {
    receipts: &'a SharedReceipts,
    key: &'a str,
    result: Option<Bytes>,
}

impl<'a> ExecClaim<'a> {
    fn acquire(receipts: &'a SharedReceipts, key: &'a str) -> Result<Self, Error> {
        locked(receipts)?.claim(key)?;
        Ok(Self {
            receipts,
            key,
            result: None,
        })
    }
}

impl Drop for ExecClaim<'_> {
    fn drop(&mut self) {
        if let Ok(mut cache) = locked(self.receipts) {
            cache.finish(self.key, self.result.take());
        }
    }
}

async fn recover_exec(
    State(state): State<Arc<AppState>>,
    axum::Extension(receipts): axum::Extension<SharedReceipts>,
    headers: axum::http::HeaderMap,
) -> Response {
    let Ok(Some(key)) = recovery_key(&headers) else {
        return http_effect::failure(invalid("missing or invalid exec request identifier"));
    };
    let mut response = http_effect::execute(state, OnTimeout::NoEffect, move |_, _| {
        let bytes = locked(&receipts)?.lookup(&key)?;
        let result = bytes
            .map(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes))
            .transpose()
            .map_err(|_| error(500, "EXEC_RESULT_INVALID", "invalid exec result"))?;
        Ok(serde_json::json!({"request_id":key, "result":result}))
    })
    .await;
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    response
}

pub(crate) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/exec", post(start_exec).get(recover_exec))
        .route("/api/exec/{exec_id}", get(poll_exec))
        .layer(axum::Extension(SharedReceipts::default()))
        .layer(DefaultBodyLimit::max(768 * 1024))
}

fn invalid(msg: &'static str) -> Error {
    error(422, "INVALID_EXEC_REQUEST", msg)
}

async fn start_exec(
    State(state): State<Arc<AppState>>,
    axum::Extension(receipts): axum::Extension<SharedReceipts>,
    headers: axum::http::HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let recovery = match recovery_key(&headers) {
        Ok(key) => key,
        Err(err) => return http_effect::failure(err),
    };
    let auth = state.clone();
    let bytes = match body {
        Ok(b) => b,
        Err(_) => return http_effect::failure(invalid("invalid or oversized exec request body")),
    };
    let req: ExecBody = match serde_json::from_slice(&bytes) {
        Ok(r) => r,
        Err(_) => return http_effect::failure(invalid("invalid JSON body for /api/exec")),
    };
    if req.command.is_empty() && req.script.is_none() {
        return http_effect::failure(invalid(
            "exec requires a command (`-- <cmd>`) or `--script`",
        ));
    }
    let mount_runs: Vec<(String, String)> = req
        .mount_runs
        .into_iter()
        .map(|m| match m {
            MountEntry::Pair([a, r]) => (a, r),
            MountEntry::Run(s) => match s.split_once('=') {
                Some((a, r)) => (a.to_owned(), r.to_owned()),
                None => {
                    let alias = s.rsplit('/').next().unwrap_or(&s).to_owned();
                    (alias, s)
                }
            },
        })
        .collect();

    let timeout = Duration::from_secs(req.max_time_seconds.clamp(30, 300) + 20);
    http_effect::execute_timeout(state, OnTimeout::Effect, timeout, move |api_svc, now_f| {
        let chosen_exec = req
            .executor
            .clone()
            .or_else(|| api_svc.cloud().and_then(|c| c.default_executor_id()));
        let Some(executor) = chosen_exec else {
            return Err(invalid("specify `--executor <name>`"));
        };
        let cancelled = AtomicBool::new(false);
        if let Some(cloud) = api_svc.cloud().filter(|c| c.has_executor(&executor)) {
            let now = time::OffsetDateTime::from_unix_timestamp(now_f as i64)
                .map_err(|_| error(500, "CLOCK_ERROR", "invalid clock timestamp"))?
                .format(&time::format_description::well_known::Rfc3339)
                .map_err(|_| error(500, "CLOCK_ERROR", "failed to format UTC clock"))?;
            let creq = EphemeralExecRequest {
                executor,
                project: req.project,
                mount_runs,
                command: req.command,
                script: req.script,
                gpus: req.gpus,
                allocation: req.allocation,
                cpus: req.cpus,
                memory_gb: req.memory_gb,
                max_time_seconds: req.max_time_seconds,
                image: req.image,
                env: req.env,
                code_source_id: req.code_source_id,
            };
            return cloud
                .start_ephemeral_exec(creq, &now, &cancelled)
                .map_err(Error::from);
        }
        if let Some(slurm) = api_svc.submissions().filter(|s| s.has_executor(&executor)) {
            // This path runs over SSH on the login node, outside any allocation.
            if req.gpus > 0 && !slurm.is_baremetal(&executor) {
                return Err(error(
                    422,
                    "EXEC_GPUS_UNSUPPORTED",
                    "exec and attach-eval run on the Slurm login node, which has no GPU. Use `ml-exp submit --gpus N` for GPU work, or pass `--gpus 0` to run on CPU",
                ));
            }
            let sreq = SlurmExecRequest {
                executor,
                project: req.project,
                mount_runs,
                command: req.command,
                script: req.script,
                max_time_seconds: req.max_time_seconds,
                env: req.env,
                code_source_id: req.code_source_id,
            };
            let claim = recovery
                .as_deref()
                .map(|key| ExecClaim::acquire(&receipts, key))
                .transpose()?;
            // The blocking task outlives a dropped HTTP connection or effect timeout.
            let result = slurm
                .run_ephemeral_exec(sreq, &cancelled)
                .map_err(Error::from);
            if let Some(mut claim) = claim {
                claim.result = result
                    .as_ref()
                    .ok()
                    .filter(|value| {
                        crate::read_model::encoded_size(value).is_ok()
                            && !crate::api::contains_secret(value, &auth.auth.token)
                    })
                    .and_then(|value| serde_json::to_vec(value).ok())
                    .map(Bytes::from);
            }
            return result;
        }
        Err(error(
            404,
            "EXECUTOR_NOT_FOUND",
            "executor is not configured for ephemeral exec",
        ))
    })
    .await
}

async fn poll_exec(
    State(state): State<Arc<AppState>>,
    path: Result<Path<String>, PathRejection>,
    RawQuery(raw_query): RawQuery,
) -> Response {
    let Ok(Path(exec_id)) = path else {
        return http_effect::failure(invalid("invalid exec_id"));
    };
    let lines: u32 = raw_query
        .as_deref()
        .and_then(|q| {
            q.split('&')
                .find_map(|kv| kv.strip_prefix("lines="))
                .and_then(|v| v.parse::<u32>().ok())
        })
        .unwrap_or(2000);
    http_effect::execute_timeout(
        state,
        OnTimeout::NoEffect,
        Duration::from_secs(45),
        move |api_svc, _| {
            let Some(cloud) = api_svc.cloud() else {
                return Err(error(
                    501,
                    "EXEC_UNAVAILABLE",
                    "cloud backend not configured",
                ));
            };
            let cancelled = AtomicBool::new(false);
            cloud
                .poll_ephemeral_exec(&exec_id, lines, &cancelled)
                .map_err(Error::from)
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slurm_worker_unwind_preserves_claim_only_until_expiry() {
        let receipts = SharedReceipts::default();
        let key = "a".repeat(32);
        let failure = std::panic::catch_unwind(|| {
            let _claim = ExecClaim::acquire(&receipts, &key).unwrap();
            panic!("synthetic worker failure");
        });
        assert!(failure.is_err());
        let mut cache = locked(&receipts).unwrap();
        assert_eq!(
            cache.lookup(&key).unwrap_err().code,
            "EXEC_RESULT_UNAVAILABLE"
        );
        assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
        let Some(Receipt::Finished(at, None)) = cache.0.get_mut(&key) else {
            panic!("missing failed claim")
        };
        *at -= Duration::from_secs(301);
        cache.claim(&key).unwrap();
    }

    #[test]
    fn completed_worker_releases_the_lock_and_publishes_its_result() {
        let receipts = SharedReceipts::default();
        let key = "c".repeat(32);
        let bytes = Bytes::from_static(br#"{"state":"SUCCEEDED","exit_code":0}"#);
        {
            let mut claim = ExecClaim::acquire(&receipts, &key).unwrap();
            let mut cache = receipts.try_lock().unwrap();
            assert!(cache.lookup(&key).unwrap().is_none());
            assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
            claim.result = Some(bytes.clone());
        }
        let mut cache = locked(&receipts).unwrap();
        assert_eq!(cache.lookup(&key).unwrap(), Some(bytes));
        assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
    }

    #[test]
    fn slurm_receipts_are_single_claim_scoped_and_expire() {
        let mut cache = Receipts::default();
        let key = "a".repeat(32);
        cache.claim(&key).unwrap();
        assert!(cache.lookup(&key).unwrap().is_none());
        assert_eq!(cache.claim(&key).unwrap_err().code, "EXEC_ALREADY_STARTED");
        let bytes = Bytes::from_static(br#"{"state":"FAILED","exit_code":7}"#);
        cache.finish(&key, Some(bytes.clone()));
        assert!(cache.lookup(&"b".repeat(32)).is_err());
        assert_eq!(cache.lookup(&key).unwrap(), Some(bytes));
        assert!(cache.claim(&key).is_err());
        let Some(Receipt::Finished(at, _)) = cache.0.get_mut(&key) else {
            panic!("missing receipt")
        };
        *at -= Duration::from_secs(301);
        assert!(cache.lookup(&key).is_err());
        cache.claim(&key).unwrap();
        cache.finish(&key, None);
        assert!(cache.lookup(&key).is_err());
        assert!(cache.claim(&key).is_err());
    }
}

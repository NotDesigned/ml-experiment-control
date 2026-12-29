//! The HTTP boundary: authenticated, bounded, no redirects or automatic replay.
//! Mutations are available only through the typed project lifecycle planner.

use std::io::Read;
use std::time::Duration;

use crate::Error;
use crate::config::{ProxyPolicy, api_url, normalize_url, validate_token};

mod errors;
mod parts;
mod requests;
#[cfg(test)]
use errors::version_warning;
use errors::{http_error, incompatible_version};
pub(crate) use parts::{fetch_part, rewind_to};

const RESPONSE_LIMIT: u64 = 8 * 1024 * 1024;
/// Maximum automatic retries for idempotent read-only GET requests on transient
/// transport failures or 502/503/504 responses (total attempts = 1 + READ_GET_RETRIES).
const READ_GET_RETRIES: usize = 2;

fn valid_exec_response(body: &serde_json::Value, result: &serde_json::Value) -> bool {
    let (Some(executor), Some(id), Some(logs), Some(state), Some(exit)) = (
        result["executor"].as_str(),
        result["exec_id"].as_str(),
        result["logs"].as_array(),
        result["state"].as_str(),
        result.get("exit_code"),
    ) else {
        return false;
    };
    if executor.trim().is_empty()
        || (!body["executor"].is_null() && body["executor"] != executor)
        || id.len() != 32
        || !id.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return false;
    }
    if result["kind"] == "slurm-ssh" {
        let code = exit.as_i64().and_then(|n| i32::try_from(n).ok());
        return body["executor"] == executor
            && logs.iter().all(serde_json::Value::is_string)
            && match state {
                "SUCCEEDED" => code == Some(0),
                "FAILED" | "TIMEOUT" => code.is_some_and(|n| n != 0),
                _ => false,
            };
    }
    // Cloud starts return a handle before any command output is available.
    let Some(job) = result.get("job_id") else {
        return false;
    };
    if !exit.is_null() || !logs.is_empty() {
        return false;
    }
    match result["kind"].as_str() {
        Some("agent") => state == "QUEUED" && job.is_null(),
        Some("pai-dlc") => {
            let known = matches!(
                state,
                "QUEUED"
                    | "STARTING"
                    | "RUNNING"
                    | "SUCCEEDED"
                    | "FAILED"
                    | "PREEMPTED"
                    | "CANCELLED"
                    | "UNKNOWN"
            );
            known && (job.is_null() || job.as_str().is_some_and(|id| !id.trim().is_empty()))
        }
        _ => false,
    }
}

fn start_exec_once(
    body: &serde_json::Value,
    send: impl FnOnce(Vec<u8>, Duration) -> Result<serde_json::Value, Error>,
) -> Result<serde_json::Value, Error> {
    // Slurm returns the final result in the POST. Match exec_http::start_exec's
    // wait budget plus ten seconds for transport, even at the server cap.
    let seconds = body["max_time_seconds"].as_u64().ok_or(Error::Response)?;
    let timeout = Duration::from_secs(seconds.clamp(30, 300) + 20 + 10);
    let bytes = serde_json::to_vec(body).map_err(|_| Error::Response)?;
    if bytes.len() > 768 * 1024 {
        return Err(Error::Response);
    }
    send(bytes, timeout)
        .and_then(|result| {
            valid_exec_response(body, &result)
                .then_some(result)
                .ok_or(Error::Response)
        })
        .map_err(|err| {
            let uncertain = match &err {
                Error::Transport | Error::Response => true,
                Error::Http(failure) => {
                    matches!(
                        failure.error_code.as_str(),
                        "OPERATION_UNCERTAIN" | "EXEC_ALREADY_STARTED"
                    ) || matches!(failure.status, 502 | 504)
                        || (failure.status == 503
                            && matches!(
                                failure.error_code.as_str(),
                                "API_ERROR" | "SERVICE_UNAVAILABLE" | "GATEWAY_UNAVAILABLE" | ""
                            ))
                }
                _ => false,
            };
            if uncertain {
                Error::ExecOutcomeUnknown(Box::new(err))
            } else {
                err
            }
        })
}

const RECOVERY_HEADER: &str = "x-ml-exp-exec-request";

fn recover_exec(
    initial: Result<serde_json::Value, Error>,
    body: &serde_json::Value,
    key: &str,
    mut read: impl FnMut() -> Result<serde_json::Value, Error>,
    mut sleep: impl FnMut(Duration),
) -> Result<serde_json::Value, Error> {
    let Err(Error::ExecOutcomeUnknown(_)) = &initial else {
        return initial;
    };
    // A pending receipt is positive evidence the blocking Slurm task started.
    // Only that evidence permits polling beyond the transient GET retry budget.
    let seconds = body["max_time_seconds"]
        .as_u64()
        .unwrap_or_default()
        .clamp(10, 1800);
    let deadline = std::time::Instant::now() + Duration::from_secs(seconds + 20);
    let mut failures = 0;
    while std::time::Instant::now() < deadline {
        match read() {
            Ok(mut doc) if doc["request_id"].as_str() == Some(key) => {
                if doc.get("result").is_some_and(serde_json::Value::is_null) {
                    failures = 0;
                    sleep(Duration::from_secs(2));
                    continue;
                }
                let result = doc["result"].take();
                if result["kind"] == "slurm-ssh" && valid_exec_response(body, &result) {
                    return Ok(result);
                }
                break;
            }
            Err(err) if failures < READ_GET_RETRIES && is_retryable_exec_read_error(&err) => {
                sleep(read_retry_backoff(failures));
                failures += 1;
            }
            _ => break,
        }
    }
    initial
}

fn is_retryable_exec_read_error(err: &Error) -> bool {
    is_retryable_read_error(err)
        || matches!(err, Error::Http(failure)
            if failure.status == 503 && failure.error_code == "GATEWAY_UNAVAILABLE")
}

fn read_retry_backoff(attempt: usize) -> Duration {
    match attempt {
        0 => Duration::from_millis(250),
        _ => Duration::from_millis(750),
    }
}

// Retry only the immutable archive GET before handing any bytes to the caller.
fn open_archive_with_retry<T>(
    mut open: impl FnMut() -> Result<T, Error>,
    mut sleep: impl FnMut(Duration),
) -> Result<T, Error> {
    for attempt in 0..READ_GET_RETRIES {
        match open() {
            Err(Error::Http(failure))
                if failure.status == 503
                    && matches!(
                        failure.error_code.as_str(),
                        "ARTIFACT_CONTROL_TIMEOUT"
                            | "ARTIFACT_CONTROL_INCOMPLETE"
                            | "ARTIFACTS_UNAVAILABLE"
                    ) =>
            {
                sleep(read_retry_backoff(attempt));
            }
            outcome => return outcome,
        }
    }
    open()
}

fn is_retryable_read_error(err: &Error) -> bool {
    match err {
        Error::Transport => true,
        Error::Http(failure) => {
            matches!(failure.status, 408 | 429 | 502 | 504)
                || (failure.status == 503
                    && matches!(
                        failure.error_code.as_str(),
                        "API_ERROR" | "CLOCK_UNAVAILABLE" | "SERVICE_UNAVAILABLE" | ""
                    ))
        }
        _ => false,
    }
}

/// Whether an observation error during a long-running `ml-exp wait` or
/// `ml-exp status --watch` polling loop is a transient gateway/network/server
/// hiccup (e.g. `HTTP 502/503/504`, `429`, `408`, or connection reset) that
/// should be retried with exponential backoff rather than aborting the wait.
pub fn is_transient_poll_error(err: &Error) -> bool {
    match err {
        Error::Transport => true,
        Error::Http(failure) => {
            matches!(failure.status, 408 | 429 | 500 | 502 | 504)
                || (failure.status == 503
                    && !matches!(
                        failure.error_code.as_str(),
                        "AGENT_OFFLINE" | "SUBMISSION_STORAGE_NOT_CONFIGURED"
                    ))
        }
        _ => false,
    }
}

pub(crate) fn apply_proxy(
    builder: reqwest::blocking::ClientBuilder,
    policy: &ProxyPolicy,
) -> Result<reqwest::blocking::ClientBuilder, Error> {
    match policy {
        ProxyPolicy::Direct => Ok(builder.no_proxy()),
        ProxyPolicy::System => Ok(builder),
        ProxyPolicy::Explicit(url) => {
            let proxy = reqwest::Proxy::all(url).map_err(|_| Error::Proxy)?;
            Ok(builder.no_proxy().proxy(proxy))
        }
    }
}

// No Debug implementation: the bearer token must never be formatted.
#[derive(Clone)]
pub struct Client {
    pub(crate) signals: std::sync::Arc<crate::feedback::Signals>,
    base: String,
    pub(crate) token: String,
    http: reqwest::blocking::Client,
    object_http: reqwest::blocking::Client,
    pub(crate) result_wait: Duration,
}

/// Whether a downloaded part has the CRC-64 its ticket names. A ticket from an older
/// server, or for a part recorded before CRCs were kept, names none.
pub(crate) fn crc64_matches(ticket: &serde_json::Value, crc64: u64) -> bool {
    ticket
        .get("crc64")
        .is_none_or(|expected| expected.as_u64() == Some(crc64))
}

fn archive_unavailable(error: &Error) -> bool {
    matches!(error, Error::Http(failure)
        if failure.status == 503 && failure.error_code == "ARTIFACTS_UNAVAILABLE")
}

// Only results opts into longer waits. Probe with GET only, before streaming.
fn open_result_archive<T>(
    budget: Duration,
    elapsed: impl FnMut() -> Duration,
    mut sleep: impl FnMut(Duration),
    mut open: impl FnMut() -> Result<T, Error>,
) -> Result<T, Error> {
    let initial = open_archive_with_retry(&mut open, &mut sleep);
    poll_archive(initial, budget, elapsed, sleep, || open().map(Some))
}

pub(crate) fn poll_archive<T>(
    initial: Result<T, Error>,
    budget: Duration,
    mut elapsed: impl FnMut() -> Duration,
    mut sleep: impl FnMut(Duration),
    mut read: impl FnMut() -> Result<Option<T>, Error>,
) -> Result<T, Error> {
    let Err(ref error) = initial else {
        return initial;
    };
    if !archive_unavailable(error) {
        return initial;
    }
    let mut delay = Duration::from_secs(5);
    loop {
        let remaining = budget.saturating_sub(elapsed());
        if remaining.is_zero() {
            return initial;
        }
        sleep(delay.min(remaining));
        match read() {
            Ok(Some(value)) => return Ok(value),
            Ok(None) => {}
            Err(e) if archive_unavailable(&e) => {}
            Err(e) => return Err(e),
        }
        delay = (delay * 2).min(Duration::from_secs(30));
    }
}

impl Client {
    pub fn with_result_wait(&self, seconds: u64) -> Self {
        Self {
            result_wait: Duration::from_secs(seconds),
            ..self.clone()
        }
    }

    /// A signed object URL gets no API bearer, cookies, proxy credentials or
    /// redirect following. Returns the CRC-64/XZ of the bytes written, for the
    /// caller to compare with the ticket's; it still verifies the archive SHA.
    pub(crate) fn download_object(
        &self,
        url: &str,
        expected: u64,
        output: &mut impl std::io::Write,
    ) -> Result<u64, Error> {
        let mut response = self.object_reader(url, expected)?;
        let mut total = 0u64;
        let mut crc = ml_exp_core::checkpoints::archive::Crc64::default();
        let mut buffer = [0u8; 65536];
        loop {
            let n = response.read(&mut buffer).map_err(|_| Error::Transport)?;
            if n == 0 {
                break;
            }
            total = total.checked_add(n as u64).ok_or(Error::Response)?;
            if total > expected {
                return Err(Error::Response);
            }
            crc.update(&buffer[..n]);
            output
                .write_all(&buffer[..n])
                .map_err(|_| Error::Response)?;
        }
        if total != expected {
            return Err(Error::Transport);
        }
        Ok(crc.finish())
    }
    pub(crate) fn object_reader(
        &self,
        url: &str,
        expected: u64,
    ) -> Result<reqwest::blocking::Response, Error> {
        let uri = url::Url::parse(url).map_err(|_| Error::Response)?;
        if expected > ml_exp_core::multipart::PART_BYTES
            || ml_exp_core::multipart::classify_presigned_object_url(
                uri.scheme(),
                uri.port_or_known_default(),
                !uri.username().is_empty() || uri.password().is_some(),
                uri.fragment().is_some(),
                uri.host_str(),
                uri.query(),
                None,
            )
            .is_none()
        {
            return Err(Error::Response);
        }
        let response = self
            .object_http
            .get(uri)
            .timeout(Duration::from_secs(300))
            .send()
            .map_err(|_| Error::Transport)?;
        if ml_exp_core::retry::may_pass(response.status().as_u16()) {
            return Err(Error::Transport);
        }
        if response.status() != 200 || response.content_length() != Some(expected) {
            return Err(Error::Response);
        }
        Ok(response)
    }
    /// One attempt at a signed PUT. Like a download it gets no API bearer and follows no
    /// redirect. The failure text comes from `without_url`, because a ticket must never
    /// be printed. Answers with the status, which the caller judges.
    pub(crate) fn put_object(
        &self,
        uri: &url::Url,
        part: &crate::datasets::Part,
    ) -> Result<u16, String> {
        let is_sigv4 = uri
            .query()
            .is_some_and(|q| q.contains("X-Amz-Algorithm=AWS4-HMAC-SHA256"));
        let mut req = self.object_http.put(uri.clone());
        if is_sigv4 {
            let crc = ml_exp_core::checkpoints::archive::crc64(part.as_ref());
            req = req.header("x-amz-meta-crc64ecma", crc.to_string());
        } else {
            req = req.header("x-oss-forbid-overwrite", "true");
        }
        req.timeout(Duration::from_secs(600))
            .body(reqwest::blocking::Body::sized(part.reader(), part.len()))
            .send()
            .map(|response| response.status().as_u16())
            .map_err(|error| error.without_url().to_string())
    }
    pub(crate) fn send_dataset(
        &self,
        plan: &crate::datasets::Plan,
    ) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, &plan.path)?;
        let response = self
            .http
            .request(plan.method.clone(), endpoint)
            .bearer_auth(&self.token)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .timeout(plan.timeout)
            .body(plan.body.clone())
            .send()
            .map_err(|_| Error::Transport)?;
        self.decode(response)
    }
    pub fn health(&self) -> Result<serde_json::Value, Error> {
        let health = self.get("/api/health")?;
        crate::session::validate_health(&health)?;
        crate::update::observe_server_version(&health, None);
        Ok(health)
    }

    /// The health answer, once this client is known not to be too old for the server. A newer
    /// client goes on: the server refuses what it does not know, and an update at session
    /// start can come before the server's own.
    pub(crate) fn submission_health(&self) -> Result<serde_json::Value, Error> {
        let health = self.health()?;
        if let (Some(version), Some(min), Some(max)) = (
            crate::update::current_version(),
            health
                .pointer("/client_versions/min")
                .and_then(|v| v.as_str()),
            health
                .pointer("/client_versions/max")
                .and_then(|v| v.as_str()),
        ) {
            let message = incompatible_version(version, min, max)
                .filter(|_| crate::update::is_newer(min, version));
            if let Some(message) = message {
                let message = if !self.token.is_empty() && message.contains(&self.token) {
                    "Client outside server range. Update ml-exp before submitting.".to_owned()
                } else {
                    message
                };
                return Err(Error::IncompatibleClient(message));
            }
        }
        Ok(health)
    }

    pub fn base_url(&self) -> &str {
        &self.base
    }
}

#[cfg(test)]
mod tests;

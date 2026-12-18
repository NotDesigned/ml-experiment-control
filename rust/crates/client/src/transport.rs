//! The HTTP boundary: authenticated, bounded, no redirects or automatic replay.
//! Mutations are available only through the typed project lifecycle planner.

use std::io::Read;
use std::time::Duration;

use crate::Error;
use crate::config::{ProxyPolicy, api_url, normalize_url, validate_token};

const RESPONSE_LIMIT: u64 = 8 * 1024 * 1024;
/// Maximum automatic retries for idempotent read-only GET requests on transient
/// transport failures or 502/503/504 responses (total attempts = 1 + READ_GET_RETRIES).
const READ_GET_RETRIES: usize = 2;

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
                if failure.status == 503 && failure.error_code == "ARTIFACT_CONTROL_TIMEOUT" =>
            {
                sleep(read_retry_backoff(attempt));
            }
            outcome => return outcome,
        }
    }
    open()
}

#[derive(Clone, Copy)]
enum GetPolicy {
    Standard(Option<Duration>),
    Submission,
}

impl GetPolicy {
    fn for_submission(plan: &crate::submissions::Plan) -> Self {
        if plan.is_ledger_read() {
            Self::Submission
        } else {
            Self::Standard(Some(Duration::from_secs(150)))
        }
    }

    fn timeout(self) -> Option<Duration> {
        match self {
            Self::Standard(timeout) => timeout,
            Self::Submission => Some(Duration::from_secs(150)),
        }
    }

    fn get_with_retry<T>(
        self,
        mut get: impl FnMut() -> Result<T, Error>,
        mut sleep: impl FnMut(Duration),
    ) -> Result<T, Error> {
        if self.timeout().is_some_and(|t| t <= Duration::from_secs(5)) {
            return get();
        }
        for attempt in 0..READ_GET_RETRIES {
            match get() {
                Err(err) if is_retryable_read_error(&err) => {
                    // Let the ledger poller enforce Retry-After within its own budget.
                    // Another GET here could hide the header behind a different error.
                    if matches!(self, Self::Submission)
                        && err
                            .http()
                            .is_some_and(|failure| failure.retry_after.is_some())
                    {
                        return Err(err);
                    }
                    sleep(read_retry_backoff(attempt));
                }
                outcome => return outcome,
            }
        }
        get()
    }
}

pub(crate) fn is_retryable_read_error(err: &Error) -> bool {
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
}

/// Whether a downloaded part has the CRC-64 its ticket names. A ticket from an older
/// server, or for a part recorded before CRCs were kept, names none.
pub(crate) fn crc64_matches(ticket: &serde_json::Value, crc64: u64) -> bool {
    ticket
        .get("crc64")
        .is_none_or(|expected| expected.as_u64() == Some(crc64))
}

impl Client {
    /// A signed object URL gets no API bearer, cookies, proxy credentials or
    /// redirect following. Returns the CRC-64/XZ of the bytes written, for the
    /// caller to compare with the ticket's; it still verifies the archive SHA.
    pub(crate) fn download_object(
        &self,
        url: &str,
        expected: u64,
        file: &mut std::fs::File,
    ) -> Result<u64, Error> {
        use std::io::Write;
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
            file.write_all(&buffer[..n]).map_err(|_| Error::Response)?;
        }
        if total != expected {
            return Err(Error::Response);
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
            if let Some(message) = incompatible_version(version, min, max) {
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
    pub fn new(base: &str, token: String) -> Result<Self, Error> {
        Self::new_with_proxy(base, token, &ProxyPolicy::Direct)
    }

    pub fn new_with_proxy(base: &str, token: String, proxy: &ProxyPolicy) -> Result<Self, Error> {
        let base = normalize_url(base)?;
        validate_token(&token)?;
        let http = apply_proxy(
            reqwest::blocking::Client::builder()
                .retry(reqwest::retry::never())
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(60)),
            proxy,
        )?
        .build()
        .map_err(|_| Error::Transport)?;
        let object_http = reqwest::blocking::Client::builder()
            .no_proxy()
            .retry(reqwest::retry::never())
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|_| Error::Transport)?;
        Ok(Self {
            signals: Default::default(),
            base,
            token,
            http,
            object_http,
        })
    }

    fn get_with_retry(
        &self,
        endpoint: reqwest::Url,
        timeout: Option<Duration>,
    ) -> Result<serde_json::Value, Error> {
        self.get_with_policy(endpoint, GetPolicy::Standard(timeout))
    }

    fn get_with_policy(
        &self,
        endpoint: reqwest::Url,
        policy: GetPolicy,
    ) -> Result<serde_json::Value, Error> {
        policy.get_with_retry(
            || {
                let mut req = self.http.get(endpoint.clone()).bearer_auth(&self.token);
                if let Some(t) = policy.timeout() {
                    req = req.timeout(t);
                }
                req.send()
                    .map_err(|_| Error::Transport)
                    .and_then(|response| self.decode(response))
            },
            std::thread::sleep,
        )
    }

    pub fn get(&self, path: &str) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, path)?;
        self.get_with_retry(endpoint, None)
    }

    pub fn get_timeout(&self, path: &str, timeout: Duration) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, path)?;
        self.get_with_retry(endpoint, Some(timeout))
    }

    pub fn post(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value, Error> {
        self.post_inner(path, body, None)
    }

    pub fn post_timeout(
        &self,
        path: &str,
        body: &serde_json::Value,
        timeout: Duration,
    ) -> Result<serde_json::Value, Error> {
        self.post_inner(path, body, Some(timeout))
    }

    fn post_inner(
        &self,
        path: &str,
        body: &serde_json::Value,
        timeout: Option<Duration>,
    ) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, path)?;
        let bytes = serde_json::to_vec(body).map_err(|_| Error::Response)?;
        if bytes.len() > 8 * 1024 * 1024 {
            return Err(Error::Response);
        }
        let mut req = self
            .http
            .post(endpoint)
            .bearer_auth(&self.token)
            .header("content-type", "application/json")
            .body(bytes);
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        let response = req.send().map_err(|_| Error::Transport)?;
        self.decode(response)
    }

    pub fn delete(&self, path: &str) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, path)?;
        let response = self
            .http
            .delete(endpoint)
            .bearer_auth(&self.token)
            .send()
            .map_err(|_| Error::Transport)?;
        self.decode(response)
    }

    pub(crate) fn send_project(
        &self,
        plan: &crate::projects::Plan,
    ) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, plan.path())?;
        if let Some(body) = plan.body() {
            if body.len() > crate::projects::MAX_REQUEST_BYTES {
                return Err(Error::Response);
            }
            let response = self
                .http
                .post(endpoint)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.to_vec())
                .bearer_auth(&self.token)
                .send()
                .map_err(|_| Error::Transport)?;
            self.decode(response)
        } else {
            self.get_with_retry(endpoint, None)
        }
    }

    pub(crate) fn send_submission(
        &self,
        plan: &crate::submissions::Plan,
    ) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, plan.path())?;
        if let Some(body) = plan.body() {
            let response = self
                .http
                .post(endpoint)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.to_vec())
                .bearer_auth(&self.token)
                .timeout(Duration::from_secs(150))
                .send()
                .map_err(|_| Error::Transport)?;
            self.decode(response)
        } else {
            self.get_with_policy(endpoint, GetPolicy::for_submission(plan))
        }
    }

    /// Consume one finite source archive; only a validated typed plan can pick
    /// the endpoint. The caller retains the local SHA for explicit lookup.
    pub(crate) fn upload_source(
        &self,
        plan: &crate::sources::ArchivePlan,
        file: std::fs::File,
    ) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, plan.path())?;
        let response = self
            .http
            .post(endpoint)
            .bearer_auth(&self.token)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .timeout(Duration::from_secs(600))
            .body(reqwest::blocking::Body::sized(file, plan.bytes()))
            .send()
            .map_err(|_| Error::Transport)?;
        self.decode(response)
    }

    pub(crate) fn send_artifact(
        &self,
        plan: &crate::artifacts::Plan,
    ) -> Result<serde_json::Value, Error> {
        let endpoint = api_url(&self.base, plan.path())?;
        if let Some(body) = plan.body() {
            let response = self
                .http
                .post(endpoint)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.to_vec())
                .bearer_auth(&self.token)
                .timeout(Duration::from_secs(330))
                .send()
                .map_err(|_| Error::Transport)?;
            self.decode(response)
        } else {
            self.get_with_retry(endpoint, Some(Duration::from_secs(330)))
        }
    }
    pub(crate) fn download_artifact(
        &self,
        plan: &crate::artifacts::DownloadPlan,
        file: &mut std::fs::File,
    ) -> Result<(), Error> {
        use std::io::Write;
        let mut response = self.artifact_reader(plan)?;
        let mut bytes = 0u64;
        let mut buffer = [0u8; 65536];
        loop {
            let n = response.read(&mut buffer).map_err(|_| Error::Transport)?;
            if n == 0 {
                break;
            }
            bytes = bytes.checked_add(n as u64).ok_or(Error::Response)?;
            if bytes > plan.bytes() {
                return Err(Error::Response);
            }
            file.write_all(&buffer[..n]).map_err(|_| Error::Transport)?;
        }
        if bytes != plan.bytes() {
            return Err(Error::Response);
        }
        Ok(())
    }
    pub(crate) fn artifact_reader(
        &self,
        plan: &crate::artifacts::DownloadPlan,
    ) -> Result<reqwest::blocking::Response, Error> {
        let endpoint = api_url(&self.base, plan.path())?;
        let response = open_archive_with_retry(
            || {
                let response = self
                    .http
                    .get(endpoint.clone())
                    .bearer_auth(&self.token)
                    .timeout(Duration::from_secs(3600))
                    .send()
                    .map_err(|_| Error::Transport)?;
                if !response.status().is_success() {
                    self.decode(response)?;
                    return Err(Error::Response);
                }
                Ok(response)
            },
            std::thread::sleep,
        )?;
        if response.content_length() != Some(plan.bytes())
            || response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                != Some("application/x-tar")
        {
            return Err(Error::Response);
        }
        Ok(response)
    }

    fn decode(
        &self,
        mut response: reqwest::blocking::Response,
    ) -> Result<serde_json::Value, Error> {
        self.signals.headers(&response);
        if !response.status().is_success() {
            let mut body = Vec::new();
            if response
                .by_ref()
                .take(ml_exp_core::diagnostic::ERROR_BODY_BYTES as u64 + 1)
                .read_to_end(&mut body)
                .is_err()
            {
                body.clear();
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()
                .and_then(|value| value.as_secs().try_into().ok())
                .unwrap_or(0);
            return Err(http_error(
                response.status().as_u16(),
                response.headers(),
                &body,
                &self.token,
                now,
                crate::update::current_version(),
            ));
        }
        let mut bytes = Vec::new();
        response
            .take(RESPONSE_LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::Response)?;
        if bytes.len() as u64 > RESPONSE_LIMIT {
            return Err(Error::Response);
        }
        let value = serde_json::from_slice(&bytes).map_err(|_| Error::Response)?;
        self.signals.observe(&value);
        Ok(value)
    }
}

fn http_error(
    status: u16,
    headers: &reqwest::header::HeaderMap,
    body: &[u8],
    token: &str,
    now: i64,
    version: Option<&str>,
) -> Error {
    let get = |key: &str| headers.get(key).and_then(|value| value.to_str().ok());
    let mut failure = ml_exp_core::diagnostic::HttpFailure::from_response(
        status,
        get("X-ML-Expd-Error-Code"),
        get("Retry-After"),
        body,
        token,
        now,
    );
    // The guard attaches compatibility metadata independently of the HTTP cause.
    failure.version_warning = version.and_then(|v| version_warning(headers, v, token));
    Error::Http(Box::new(failure))
}

fn version_warning(
    headers: &reqwest::header::HeaderMap,
    version: &str,
    token: &str,
) -> Option<String> {
    let single = |key: &str| {
        let mut values = headers.get_all(key).into_iter();
        let value = values.next()?.to_str().ok()?;
        values.next().is_none().then_some(value)
    };
    let min = single("x-ml-exp-client-min")?;
    let max = single("x-ml-exp-client-max")?;
    let warning = incompatible_version(version, min, max)?;
    (token.is_empty() || !warning.contains(token)).then_some(warning)
}

fn incompatible_version(version: &str, min: &str, max: &str) -> Option<String> {
    use crate::update::parse_semver;
    let low = parse_semver(min)?;
    let high = parse_semver(max)?;
    if low > high || (low..=high).contains(&parse_semver(version)?) {
        return None;
    }
    Some(format!(
        "Client {version} outside server range {min}..={max}. Run ml-exp update --version {max} before continuing."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn submission_get_returns_retry_after_before_another_attempt() {
        use crate::submissions::{Command, plan};

        let ledger = plan(Command::Show {
            submission: "action-0123456789abcdef",
        })
        .unwrap();
        let discovery = plan(Command::Existing {
            project: "demo",
            run: "train",
        })
        .unwrap();
        assert!(matches!(
            GetPolicy::for_submission(&discovery),
            GetPolicy::Standard(Some(timeout)) if timeout == Duration::from_secs(150)
        ));
        for (status, code, seconds) in [
            (429, "RATE_LIMITED", "20"),
            (503, "SERVICE_UNAVAILABLE", "3"),
        ] {
            for first_transient in [false, true] {
                let mut headers = reqwest::header::HeaderMap::new();
                headers.insert("retry-after", seconds.parse().unwrap());
                headers.insert("x-ml-expd-error-code", code.parse().unwrap());
                let mut calls = 0;
                let mut delays = Vec::new();
                let error = GetPolicy::for_submission(&ledger)
                    .get_with_retry(
                        || {
                            calls += 1;
                            if first_transient && calls == 1 {
                                return Err(Error::Transport);
                            }
                            if calls == 1 + usize::from(first_transient) {
                                return Err(http_error(status, &headers, b"{}", "", 0, None));
                            }
                            Ok(())
                        },
                        |delay| delays.push(delay.as_millis()),
                    )
                    .unwrap_err();
                assert_eq!(calls, 1 + usize::from(first_transient));
                assert_eq!(delays, if first_transient { vec![250] } else { vec![] });
                let failure = error.http().unwrap();
                assert_eq!(failure.status, status);
                assert_eq!(failure.error_code, code);
                assert_eq!(failure.retry_after, Some(seconds.parse::<u32>().unwrap()));
            }
        }
    }

    #[test]
    fn submission_get_without_retry_after_keeps_short_backoffs() {
        let mut responses = [
            Err(http_error(
                429,
                &reqwest::header::HeaderMap::new(),
                b"{}",
                "",
                0,
                None,
            )),
            Err(Error::Transport),
            Ok(()),
        ]
        .into_iter();
        let mut delays = Vec::new();
        GetPolicy::Submission
            .get_with_retry(
                || responses.next().unwrap(),
                |delay| delays.push(delay.as_millis()),
            )
            .unwrap();
        assert_eq!(delays, [250, 750]);
    }

    fn archive_error(status: u16, code: &str) -> Error {
        Error::Http(Box::new(
            ml_exp_core::diagnostic::HttpFailure::from_response(
                status,
                Some(code),
                None,
                b"{}",
                "",
                0,
            ),
        ))
    }

    #[test]
    fn archive_open_recovers_from_control_timeout_before_streaming() {
        let mut responses = [
            Err(archive_error(503, "ARTIFACT_CONTROL_TIMEOUT")),
            Ok(b"archive"),
        ]
        .into_iter();
        let mut delays = Vec::new();
        let stream =
            open_archive_with_retry(|| responses.next().unwrap(), |delay| delays.push(delay))
                .unwrap();
        assert_eq!(stream, b"archive");
        assert_eq!(delays, [Duration::from_millis(250)]);
    }

    #[test]
    fn archive_open_limits_retries_and_preserves_the_failure() {
        let mut attempts = 0;
        let mut delays = Vec::new();
        let result = open_archive_with_retry(
            || {
                attempts += 1;
                assert!(attempts <= 3);
                Err::<(), _>(archive_error(503, "ARTIFACT_CONTROL_TIMEOUT"))
            },
            |delay| delays.push(delay),
        );
        assert_eq!(attempts, 3);
        assert_eq!(
            delays,
            [Duration::from_millis(250), Duration::from_millis(750)]
        );
        assert!(matches!(result, Err(Error::Http(f))
            if f.status == 503 && f.error_code == "ARTIFACT_CONTROL_TIMEOUT"));

        for error in [
            archive_error(503, "ARTIFACT_STREAM_UNAVAILABLE"),
            archive_error(409, "ARTIFACT_CONTROL_TIMEOUT"),
            Error::Response,
            Error::Transport,
        ] {
            let mut once = Some(error);
            let result = open_archive_with_retry(
                || Err::<(), _>(once.take().unwrap()),
                |_| panic!("unexpected archive retry"),
            );
            assert!(result.is_err());
        }
    }

    #[test]
    fn submit_failure_keeps_compatibility_advice_on_each_response() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-ml-exp-client-min", "0.39.0".parse().unwrap());
        headers.insert("x-ml-exp-client-max", "0.39.0".parse().unwrap());
        for _ in 0..2 {
            let error = http_error(503, &headers, b"", "", 0, Some("0.38.0"));
            let message = error.to_string();
            assert!(message.contains("Client 0.38.0 outside server range 0.39.0..=0.39.0"));
            assert!(message.contains("ml-exp update --version 0.39.0"));
            assert!(message.contains("HTTP 503 API_ERROR"));
            let doc = crate::error_document(&error);
            assert_eq!(doc["error"]["message"], message);
            assert_eq!(doc["error"]["http_status"], 503);
            assert_eq!(doc["error"]["code"], "API_ERROR");
            let wrapped = Error::SubmissionOutcomeUnknown(Box::new(error));
            let doc = crate::error_document(&wrapped);
            assert_eq!(doc["error"]["http_code"], "API_ERROR");
            assert!(wrapped.to_string().contains(&message));
        }
    }

    #[test]
    fn range_requires_unique_valid_bounds_and_hides_credentials() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-ml-exp-client-min", "1.0.0".parse().unwrap());
        assert!(version_warning(&headers, "3.0.0", "").is_none());
        for invalid in ["0.9.0", "2.0.0 extra"] {
            headers.insert("x-ml-exp-client-max", invalid.parse().unwrap());
            assert!(version_warning(&headers, "3.0.0", "").is_none());
        }
        headers.insert("x-ml-exp-client-max", "2.0.0".parse().unwrap());
        for version in ["1.0.0", "2.0.0"] {
            assert!(version_warning(&headers, version, "").is_none());
        }
        assert!(version_warning(&headers, "3.0.0", "2.0.0").is_none());
        assert!(version_warning(&headers, "3.0.0", "").is_some());
        headers.append("x-ml-exp-client-max", "2.0.0".parse().unwrap());
        assert!(version_warning(&headers, "3.0.0", "").is_none());
    }

    #[test]
    fn a_part_is_checked_against_the_crc_its_ticket_names() {
        let crc = ml_exp_core::checkpoints::archive::crc64(b"part");
        assert!(crc64_matches(&serde_json::json!({"crc64": crc}), crc));
        // A corrupted part, or a ticket naming a value that is not a CRC.
        assert!(!crc64_matches(&serde_json::json!({"crc64": crc}), crc ^ 1));
        assert!(!crc64_matches(&serde_json::json!({"crc64": "x"}), crc));
        // An older server, or a part recorded before CRCs were kept.
        assert!(crc64_matches(&serde_json::json!({}), crc));
    }
    fn read_request(socket: &mut std::net::TcpStream) -> String {
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut request = Vec::new();
        while !request.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            socket.read_exact(&mut byte).unwrap();
            request.extend_from_slice(&byte);
            assert!(request.len() < 8192);
        }
        String::from_utf8(request).unwrap().to_lowercase()
    }

    #[test]
    fn blocked_report_is_bounded_and_a_failed_feedback_post_is_not_replayed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            read_request(&mut socket);
            let body = r#"{"status":"BLOCKED","blocked_by":["SYNC_REQUIRED"],"detail":"do-not-copy","run_id":"r","project":"p","executor":"cpu"}"#;
            write!(socket,"HTTP/1.1 200 OK\r\nX-ML-Exp-Feedback: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            drop(socket);
            listener.set_nonblocking(true).unwrap();
            for _ in 0..500 {
                if let Ok((mut socket, _)) = listener.accept() {
                    socket.set_nonblocking(false).unwrap();
                    let headers = read_request(&mut socket);
                    assert!(headers.starts_with("post /api/feedback "));
                    let length = headers
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length: "))
                        .unwrap()
                        .parse::<usize>()
                        .unwrap();
                    let mut data = vec![0; length];
                    socket.read_exact(&mut data).unwrap();
                    let text = String::from_utf8(data).unwrap();
                    assert!(text.contains("BLOCKED SYNC_REQUIRED") && text.contains("p/r"));
                    assert!(!text.contains("do-not-copy") && !text.contains("native-test"));
                    socket.write_all(b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("no feedback received");
        });
        let client = Client::new(&base, "native-test".into()).unwrap();
        let result = client.get("/api/test").unwrap();
        client.report_exit("purge", None, None, None);
        assert_eq!(result["status"], "BLOCKED");
        thread.join().unwrap();
    }

    #[test]
    fn a_signed_put_carries_its_bytes_and_no_override_but_not_the_api_token() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let thread = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let request = read_request(&mut socket);
            assert!(request.starts_with("put /key?signature=secret http/1.1"));
            assert!(request.contains("x-oss-forbid-overwrite: true\r\n"));
            assert!(request.contains("content-length: 5\r\n"));
            assert!(!request.contains("authorization"));
            assert!(!request.contains("native-test"));
            let mut body = [0; 5];
            socket.read_exact(&mut body).unwrap();
            assert_eq!(&body, b"bytes");
            socket
                .write_all(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/leak\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
        });
        let client = Client::new("http://127.0.0.1:9", "native-test".into()).unwrap();
        let uri = url::Url::parse(&format!("http://{address}/key?signature=secret")).unwrap();
        let part = crate::datasets::Part::new(b"bytes".to_vec());
        assert_eq!(client.put_object(&uri, &part), Ok(302));
        thread.join().unwrap();
        // Nothing listens now, and the failure does not repeat the signed URL.
        let failure = client.put_object(&uri, &part).unwrap_err();
        assert!(!failure.contains("secret"), "{failure}");
    }

    #[test]
    fn sends_exact_prefix_and_auth_once_and_refuses_redirect() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/ml-expd", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let request = read_request(&mut socket);
            assert!(request.starts_with("get /ml-expd/api/health http/1.1"));
            assert_eq!(
                request
                    .matches("authorization: bearer native-test\r\n")
                    .count(),
                1
            );
            socket.write_all(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/leak\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
        });
        let client = Client::new(&base, "native-test".into()).unwrap();
        assert!(
            matches!(client.get("/api/health"), Err(Error::Http(value)) if value.status == 302)
        );
        assert!(matches!(client.get("/api/../../outside"), Err(Error::Path)));
        thread.join().unwrap();
    }

    #[test]
    fn successful_json_is_returned_and_invalid_json_is_suppressed() {
        for (body, valid) in [
            (br#"{"value":42}"#.as_slice(), true),
            (b"secret-error-body", false),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let thread = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                let request = read_request(&mut socket);
                assert!(request.starts_with("get /api/metrics?limit=1 http/1.1"));
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                socket.write_all(body).unwrap();
            });
            let result = Client::new(&base, "native-test".into())
                .unwrap()
                .get("/api/metrics?limit=1");
            if valid {
                assert_eq!(result.unwrap(), serde_json::json!({"value":42}));
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::Response));
                assert!(!error.to_string().contains("secret-error-body"));
            }
            thread.join().unwrap();
        }
    }

    #[test]
    fn response_body_is_bounded_even_when_the_server_sends_valid_json() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            read_request(&mut socket);
            let mut body = vec![b' '; RESPONSE_LIMIT as usize];
            body.extend_from_slice(b"{}");
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            // The client may close after reading the bound plus one byte.
            let _ = socket.write_all(&body);
        });
        let client = Client::new(&base, "native-test".into()).unwrap();
        assert!(matches!(client.get("/api/health"), Err(Error::Response)));
        thread.join().unwrap();
    }

    #[test]
    fn explicit_proxy_routes_api_traffic_while_object_transfers_stay_direct() {
        let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let proxy_thread = std::thread::spawn(move || {
            let (mut socket, _) = proxy_listener.accept().unwrap();
            let request = read_request(&mut socket);
            assert!(
                request.starts_with("get http://127.0.0.1:9/api/health http/1.1"),
                "expected proxied absolute-form request, got: {request}"
            );
            let body = br#"{"capabilities":[]}"#;
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(body).unwrap();
        });

        let direct_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let direct_addr = direct_listener.local_addr().unwrap();
        let direct_thread = std::thread::spawn(move || {
            let (mut socket, _) = direct_listener.accept().unwrap();
            let request = read_request(&mut socket);
            assert!(
                request.starts_with("put /signed-part http/1.1"),
                "expected direct origin-form PUT, got: {request}"
            );
            let mut body = [0u8; 9];
            socket.read_exact(&mut body).unwrap();
            assert_eq!(&body, b"hello-oss");
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
        });

        let client = Client::new_with_proxy(
            "http://127.0.0.1:9",
            "native-test".into(),
            &ProxyPolicy::Explicit(format!("http://{proxy_addr}")),
        )
        .unwrap();
        let health = client.health().unwrap();
        assert_eq!(health, serde_json::json!({"capabilities": []}));
        proxy_thread.join().unwrap();

        let part = crate::datasets::Part::new(b"hello-oss".to_vec());
        let uri = url::Url::parse(&format!("http://{direct_addr}/signed-part")).unwrap();
        let status = client.put_object(&uri, &part).unwrap();
        assert_eq!(status, 200);
        direct_thread.join().unwrap();
    }

    #[test]
    fn read_only_get_retries_transient_transport_and_503_but_post_never_retries() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            // Attempt 1: abrupt connection drop (transport error)
            let (socket1, _) = listener.accept().unwrap();
            drop(socket1);
            // Attempt 2: 503 Service Unavailable
            let (mut socket2, _) = listener.accept().unwrap();
            let _ = read_request(&mut socket2);
            socket2
                .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
            // Attempt 3: 200 OK
            let (mut socket3, _) = listener.accept().unwrap();
            let req = read_request(&mut socket3);
            assert!(req.starts_with("get /api/metrics?limit=5 http/1.1"));
            let body = br#"{"ok":true}"#;
            write!(
                socket3,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket3.write_all(body).unwrap();
            // POST must NOT retry even on 503
            let (mut socket4, _) = listener.accept().unwrap();
            let req4 = read_request(&mut socket4);
            assert!(req4.starts_with("post /api/test-mut http/1.1"));
            let mut body_buf = [0u8; 16];
            let _ = socket4.read(&mut body_buf);
            socket4
                .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
            let _ = socket4.flush();
            let _ = socket4.shutdown(std::net::Shutdown::Write);
        });
        let client = Client::new(&base, "native-test".into()).unwrap();
        let val = client.get("/api/metrics?limit=5").unwrap();
        assert_eq!(val, serde_json::json!({"ok": true}));
        let post_err = client
            .post("/api/test-mut", &serde_json::json!({}))
            .unwrap_err();
        assert!(matches!(post_err, Error::Http(f) if f.status == 503));
        thread.join().unwrap();
    }
}

//! Authenticated requests, uploads and downloads.
use super::*;

impl Client {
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

    pub(super) fn get_with_retry(
        &self,
        endpoint: reqwest::Url,
        timeout: Option<Duration>,
    ) -> Result<serde_json::Value, Error> {
        let max_retries = if timeout.is_some_and(|t| t <= Duration::from_secs(5)) {
            0
        } else {
            READ_GET_RETRIES
        };
        let mut last_err = Error::Transport;
        for attempt in 0..=max_retries {
            let mut req = self.http.get(endpoint.clone()).bearer_auth(&self.token);
            if let Some(t) = timeout {
                req = req.timeout(t);
            }
            let outcome = req
                .send()
                .map_err(|_| Error::Transport)
                .and_then(|response| self.decode(response));
            match outcome {
                Ok(val) => return Ok(val),
                Err(err) => {
                    if attempt < max_retries && is_retryable_read_error(&err) {
                        last_err = err;
                        std::thread::sleep(read_retry_backoff(attempt));
                        continue;
                    }
                    return Err(err);
                }
            }
        }
        Err(last_err)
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

    pub fn start_exec(&self, body: &serde_json::Value) -> Result<serde_json::Value, Error> {
        self.start_exec_with_sleep(body, std::thread::sleep)
    }

    pub(super) fn start_exec_with_sleep(
        &self,
        body: &serde_json::Value,
        mut sleep: impl FnMut(Duration),
    ) -> Result<serde_json::Value, Error> {
        const CONNECT_RETRIES: usize = 2;
        let endpoint = api_url(&self.base, "/api/exec")?;
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|_| Error::Config)?;
        let key = format!("{:032x}", u128::from_be_bytes(random));
        let initial = start_exec_once(body, |payload, timeout| {
            let request = self
                .http
                .post(endpoint.clone())
                .bearer_auth(&self.token)
                .header(RECOVERY_HEADER, key.as_str())
                .header("content-type", "application/json")
                .body(payload)
                .timeout(timeout)
                .build()
                .map_err(|_| Error::Config)?;
            // Redirects and automatic HTTP retries are disabled. Only a connector
            // failure proves the POST has not reached the gateway.
            let mut retries = 0;
            loop {
                let attempt = request.try_clone().ok_or(Error::Config)?;
                match self.http.execute(attempt) {
                    Err(err) if err.is_connect() && !err.is_builder() => {
                        if retries == CONNECT_RETRIES {
                            return Err(Error::ExecConnectExhausted);
                        }
                        sleep(read_retry_backoff(retries));
                        retries += 1;
                    }
                    Err(_) => return Err(Error::Transport),
                    Ok(response) => return self.decode(response),
                }
            }
        });
        recover_exec(
            initial,
            body,
            &key,
            || {
                let response = self
                    .http
                    .get(endpoint.clone())
                    .bearer_auth(&self.token)
                    .header(RECOVERY_HEADER, key.as_str())
                    .timeout(Duration::from_secs(5))
                    .send()
                    .map_err(|_| Error::Transport)?;
                self.decode(response)
            },
            sleep,
        )
    }

    pub fn post_timeout(
        &self,
        path: &str,
        body: &serde_json::Value,
        timeout: Duration,
    ) -> Result<serde_json::Value, Error> {
        self.post_inner(path, body, Some(timeout))
    }

    pub(super) fn post_inner(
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
            self.get_with_retry(endpoint, Some(Duration::from_secs(150)))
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

    pub(super) fn decode(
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

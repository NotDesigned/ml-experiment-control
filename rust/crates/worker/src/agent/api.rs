//! Credentials, errors and requests of the agent API.
use super::*;

/// Best-effort discovery of `(server_url, token_file, binary_path)` from installed
/// `ml-exp-agent-*.service` systemd units and `~/.config/ml-exp-agent/*.token` so
/// `ml-exp-worker-rs update --graceful` works with zero arguments on persistent hosts.
pub fn auto_discover_agent_credentials() -> (Option<String>, Option<PathBuf>, Option<PathBuf>) {
    let mut unit_dirs = Vec::new();
    let mut token_dirs = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        unit_dirs.push(h.join(".config/systemd/user"));
        token_dirs.push(h.join(".config/ml-exp-agent"));
    }
    unit_dirs.push(PathBuf::from("/etc/systemd/system"));
    token_dirs.push(PathBuf::from("/etc/ml-exp-agent"));

    let mut server = None;
    let mut token_file = None;
    let mut binary = None;

    for dir in unit_dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let fname_str = fname.to_string_lossy();
            if !fname_str.starts_with("ml-exp-agent-") || !fname_str.ends_with(".service") {
                continue;
            }
            let Ok(text) = fs::read_to_string(entry.path()) else {
                continue;
            };
            for line in text.lines() {
                if let Some(exec) = line.trim().strip_prefix("ExecStart=") {
                    let parts: Vec<&str> = exec.split_whitespace().collect();
                    if binary.is_none() {
                        if let Some(first) = parts.first() {
                            let p = PathBuf::from(first.trim_matches('"'));
                            if p.is_absolute() {
                                binary = Some(p);
                            }
                        }
                    }
                    for win in parts.windows(2) {
                        match win[0] {
                            "--server" if server.is_none() => {
                                server = Some(win[1].trim_matches('"').to_owned());
                            }
                            "--token-file" if token_file.is_none() => {
                                token_file = Some(PathBuf::from(win[1].trim_matches('"')));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    if token_file.is_none() {
        for dir in token_dirs {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("token") && p.is_file() {
                    token_file = Some(p);
                    break;
                }
            }
            if token_file.is_some() {
                break;
            }
        }
    }
    (server, token_file, binary)
}

/// Signal live local `ml-exp-worker-rs agent` daemons owned by the current UID with
/// `SIGUSR2` so they drain active jobs and `execv()` into the newly installed binary.
pub fn signal_running_agents_graceful_reexec() -> Vec<u32> {
    let self_pid = std::process::id();
    let my_uid = unsafe { libc::geteuid() };
    let mut signaled = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return signaled;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid == self_pid || pid == 0 {
            continue;
        }
        let proc_dir = entry.path();
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let Ok(meta) = fs::metadata(&proc_dir) else {
                continue;
            };
            if meta.uid() != my_uid {
                continue;
            }
        }
        let Ok(cmdline) = fs::read(proc_dir.join("cmdline")) else {
            continue;
        };
        let args: Vec<String> = cmdline
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        if args.len() < 2 {
            continue;
        }
        let is_worker = args[0].ends_with("ml-exp-worker-rs");
        let is_agent_daemon = args[1] == "agent"
            && args
                .get(2)
                .is_none_or(|sub| sub != "install-systemd" && sub != "update");
        if is_worker && is_agent_daemon {
            let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGUSR2) };
            if rc == 0 {
                signaled.push(pid);
            }
        }
    }
    signaled
}

#[derive(Debug)]
pub(super) enum ApiError {
    Unauthorized(String),
    NotFound(String),
    Conflict(String),
    Rejected(u16, String),
    Transport(String),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unauthorized(m) => write!(f, "unauthorized: {m}"),
            Self::NotFound(m) => write!(f, "not found: {m}"),
            Self::Conflict(m) => write!(f, "conflict: {m}"),
            Self::Rejected(code, m) => write!(f, "HTTP {code}: {m}"),
            Self::Transport(m) => write!(f, "transport error: {m}"),
        }
    }
}

pub(super) fn validate_server_url(raw: &str, allow_insecure_http: bool) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let url = reqwest::Url::parse(trimmed).map_err(|e| format!("invalid --server URL: {e}"))?;
    let host = url.host_str().unwrap_or("");
    let is_loopback = matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]");
    match url.scheme() {
        "https" => {}
        "http" if is_loopback || allow_insecure_http => {}
        _ => {
            return Err(
                "agent --server must use https:// (or loopback http:// for local testing)".into(),
            );
        }
    }
    Ok(trimmed.to_owned())
}

pub(super) fn build_http_client(
    timeout: Duration,
    use_proxy: bool,
) -> Result<reqwest::blocking::Client, String> {
    let mut b = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(timeout);
    if !use_proxy {
        b = b.no_proxy();
    }
    b.build()
        .map_err(|e| format!("http client init failed: {e}"))
}

pub(super) fn post_json<Req: serde::Serialize, Resp: serde::de::DeserializeOwned>(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    body: &Req,
) -> Result<Option<Resp>, ApiError> {
    let payload = serde_json::to_vec(body).map_err(|e| ApiError::Transport(e.to_string()))?;
    let resp = client
        .post(url)
        .bearer_auth(token)
        .header("content-type", "application/json")
        .header("x-ml-exp-agent-protocol", PROTOCOL_VERSION.to_string())
        .body(payload)
        .send()
        .map_err(|e| ApiError::Transport(e.to_string()))?;
    let status = resp.status().as_u16();
    if status == 204 {
        return Ok(None);
    }
    let text = resp.text().unwrap_or_default();
    match status {
        200 | 201 => {
            let parsed: Resp =
                serde_json::from_str(&text).map_err(|e| ApiError::Transport(e.to_string()))?;
            Ok(Some(parsed))
        }
        401 | 403 => Err(ApiError::Unauthorized(text)),
        404 => Err(ApiError::NotFound(text)),
        409 => Err(ApiError::Conflict(text)),
        _ => Err(ApiError::Rejected(status, text)),
    }
}

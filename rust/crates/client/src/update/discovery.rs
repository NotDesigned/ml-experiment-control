//! Verify a downloaded client and find the latest release.
use super::*;

/// Only executes an already hash-verified release. Capture and total time are
/// bounded on all client platforms, without shell commands or API credentials.
pub fn verify_executable(path: &std::path::Path, version: &str) -> Result<(), Error> {
    use std::{
        process::{Command, Stdio},
        sync::mpsc,
        time::Instant,
    };
    let mut command = Command::new(path);
    command
        .arg("--version")
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    if let Some(root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", root);
    }
    let mut child = command.spawn().map_err(|_| fail())?;
    let stdout = child.stdout.take().ok_or_else(fail)?;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout.take(4097).read_to_end(&mut bytes).map(|_| bytes);
        let _ = tx.send(result);
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(fail());
            }
        }
    };
    let bytes = rx
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .map_err(|_| fail())?
        .map_err(|_| fail())?;
    if !status.success()
        || bytes.len() > 4096
        || String::from_utf8_lossy(&bytes).trim() != format!("ml-exp {version}")
    {
        return Err(fail());
    }
    Ok(())
}

pub(super) fn discover(http: &reqwest::blocking::Client) -> Result<String, Error> {
    let Some(mut releases) = complete_listing(|page| release_page(http, page))? else {
        return discover_web(http);
    };
    if releases.len() < 1000 {
        if let Some(latest_obj) = fetch_latest_rest_release(http) {
            releases.push(latest_obj);
        }
    }
    let from_rest = distribution::latest_native(&releases).map_err(Error::Observation)?;
    if let Ok(from_web) = discover_web(http) {
        if is_newer(&from_web, &from_rest) {
            return Ok(from_web);
        }
    }
    Ok(from_rest)
}

/// Every release, or `None` where only the website can name the latest one: the listing
/// is unavailable, or has more pages than are read here.
pub(super) fn complete_listing(
    mut page: impl FnMut(u32) -> Result<Option<Vec<serde_json::Value>>, Error>,
) -> Result<Option<Vec<serde_json::Value>>, Error> {
    let mut releases = Vec::new();
    for number in 1..=10 {
        let Some(page) = page(number)? else {
            return Ok(None);
        };
        if page.len() > 100 {
            return Err(fail());
        }
        let complete = page.len() < 100;
        releases.extend(page);
        if complete {
            return Ok(Some(releases));
        }
    }
    Ok(None)
}

fn release_page(
    http: &reqwest::blocking::Client,
    page: u32,
) -> Result<Option<Vec<serde_json::Value>>, Error> {
    let response = match http
        .get(format!("https://api.github.com/repos/NotDesigned/ml-experiment-control/releases?per_page=100&page={page}"))
        .header(reqwest::header::USER_AGENT, concat!("ml-exp/", env!("CARGO_PKG_VERSION")))
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
    {
        Ok(response) if response.status() == 200 => response,
        _ => return Ok(None),
    };
    let mut bytes = Vec::new();
    response
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| fail())?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err(fail());
    }
    serde_json::from_slice(&bytes).map(Some).map_err(|_| fail())
}

pub(super) fn fetch_latest_rest_release(
    http: &reqwest::blocking::Client,
) -> Option<serde_json::Value> {
    let response = http
        .get("https://api.github.com/repos/NotDesigned/ml-experiment-control/releases/latest")
        .header(
            reqwest::header::USER_AGENT,
            concat!("ml-exp/", env!("CARGO_PKG_VERSION")),
        )
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .ok()?;
    if response.status() != 200 {
        return None;
    }
    let mut bytes = Vec::new();
    response.take(256 * 1024 + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 256 * 1024 {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

// Public website discovery remains usable when the unauthenticated REST quota
// is exhausted. Selection still requires a stable native tag and the normal
// manifest/SHA/platform checks; API credentials never go to GitHub.
pub(super) fn discover_web(http: &reqwest::blocking::Client) -> Result<String, Error> {
    let response = http.get("https://github.com/NotDesigned/ml-experiment-control/releases/latest")
        .send().map_err(|_| Error::Observation("latest-release discovery failed on both GitHub REST and website; use update --version VERSION"))?;
    if response.status() != 200 {
        return Err(Error::Observation(
            "latest-release website is unavailable; use update --version VERSION",
        ));
    }
    web_version(response.url().as_str())
}

pub(super) fn web_version(url: &str) -> Result<String, Error> {
    let value = url
        .strip_prefix("https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v")
        .filter(|v| distribution::version(v))
        .ok_or(Error::Observation(
            "latest public release is not a stable native tag; use update --version VERSION",
        ))?;
    Ok(value.into())
}

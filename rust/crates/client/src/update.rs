//! Standalone update; API credentials never reach the release service. The old
//! executable is replaced only after byte/SHA and version-command validation.
use crate::Error;
use ml_exp_core::distribution::{self, Manifest};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

static UPDATE_BANNER_SHOWN: AtomicBool = AtomicBool::new(false);
static UPDATE_BANNER_SUPPRESSED: AtomicBool = AtomicBool::new(false);
static DEFAULT_CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn set_banner_suppressed(suppressed: bool) {
    UPDATE_BANNER_SUPPRESSED.store(suppressed, Ordering::Relaxed);
}

pub fn set_cache_dir(dir: PathBuf) {
    let _ = DEFAULT_CACHE_DIR.set(dir);
}

pub fn parse_semver(v: &str) -> Option<(u64, u64, u64)> {
    if !distribution::version(v) {
        return None;
    }
    let mut parts = v.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (parse_semver(candidate), parse_semver(current)) {
        (Some(cand), Some(cur)) => cand > cur,
        _ => false,
    }
}

fn checks_disabled() -> bool {
    std::env::var_os("ML_EXPD_NO_UPDATE_CHECK")
        .is_some_and(|v| !v.is_empty() && v != "0" && v != "false")
}

fn emit_banner_once(latest: &str, source_label: &str) {
    if checks_disabled() || UPDATE_BANNER_SUPPRESSED.load(Ordering::Relaxed) {
        return;
    }
    if let Some(current) = current_version() {
        announce_update(latest, source_label, current);
    }
}

pub(crate) fn current_version() -> Option<&'static str> {
    let current = env!("CARGO_PKG_VERSION");
    distribution::version(current).then_some(current)
}

fn announce_update(latest: &str, source_label: &str, current: &str) {
    if !is_newer(latest, current) {
        return;
    }
    if !UPDATE_BANNER_SHOWN.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[ml-exp] Update available: v{latest} ({source_label}; local: v{current}) — run `ml-exp update` to upgrade."
        );
    }
}

/// Zero-latency check from `/api/health`'s `server_version`. Never fails a command.
pub fn observe_server_version(health: &serde_json::Value, cache_dir: Option<&Path>) {
    let Some(server_ver) = health.get("server_version").and_then(|v| v.as_str()) else {
        return;
    };
    if !is_newer(server_ver, env!("CARGO_PKG_VERSION")) {
        return;
    }
    if let Some(dir) = cache_dir.or_else(|| DEFAULT_CACHE_DIR.get().map(PathBuf::as_path)) {
        write_update_cache(dir, server_ver);
    }
    emit_banner_once(server_ver, &format!("server is running v{server_ver}"));
}

fn write_update_cache(dir: &Path, latest_version: &str) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let doc = serde_json::json!({
        "checked_at": now,
        "latest_version": latest_version,
    });
    if let Ok(bytes) = serde_json::to_vec(&doc) {
        let _ = std::fs::create_dir_all(dir);
        let _ = ml_exp_io::write_atomic(&dir.join("update-check.json"), &bytes, false);
    }
}

/// Only SessionStart may install automatically. Ordinary commands can only
/// observe the authenticated server version.
pub fn pinned() -> bool {
    std::env::var_os("ML_EXPD_PIN_VERSION")
        .is_some_and(|v| !v.is_empty() && v != "0" && v != "false")
}
fn known_update(dir: &Path, current: &str) -> Option<String> {
    let bytes = ml_exp_io::read_private(&dir.join("update-check.json"), 65536, true).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let latest = v["latest_version"].as_str()?;
    is_newer(latest, current).then(|| latest.to_owned())
}

pub fn session_start(
    dir: &Path,
    enabled: bool,
    proxy: &crate::ProxyPolicy,
) -> Result<serde_json::Value, Error> {
    use ml_exp_io::directory::{Directory, LockOptions};
    use serde_json::json;
    let current = env!("CARGO_PKG_VERSION");
    let mut result = json!({"version":current,"installed":false,"context":""});
    let known = known_update(dir, current);
    if pinned() || checks_disabled() || !enabled {
        if pinned() && enabled && !checks_disabled() {
            if let Some(latest) = known {
                result["context"] = json!(format!(
                    "ml-exp {current} is pinned. Server version {latest} is newer. No update installed."
                ));
            }
        }
        result["status"] = json!("disabled");
        return Ok(result);
    }
    ml_exp_io::create_private_dir(dir).map_err(|_| Error::Config)?;
    let absolute = std::path::absolute(dir).map_err(|_| Error::Config)?;
    let directory = Directory::open(&absolute, false).map_err(|_| Error::Config)?;
    let _guard = match directory.lock(
        "session-update.lock".as_ref(),
        LockOptions {
            create: true,
            ..Default::default()
        },
    ) {
        Ok(g) => g,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
            result["status"] = json!("busy");
            return Ok(result);
        }
        Err(_) => return Err(Error::Config),
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| Error::Config)?
        .as_secs();
    let path = dir.join("session-update.json");
    let previous = ml_exp_io::read_private(&path, 65536, true)
        .ok()
        .and_then(|v| serde_json::from_slice::<serde_json::Value>(&v).ok())
        .unwrap_or_default();
    if known.is_none()
        && previous["version"] == current
        && previous["checked_at"]
            .as_u64()
            .is_some_and(|t| t <= now && now - t < 86400)
    {
        result["status"] = json!("cached");
        return Ok(result);
    }
    let exe = std::env::current_exe().map_err(|_| fail())?;
    let mut last = previous["version"]
        .as_str()
        .filter(|s| is_newer(current, s))
        .unwrap_or(current);
    let check = run_with_proxy(None, true, proxy)?;
    let latest = check["version"].as_str().ok_or_else(fail)?;
    let mut installed = current;
    if is_newer(latest, current) {
        run_with_proxy(Some(latest), false, proxy)?;
        installed = latest;
        result["installed"] = json!(true);
    }
    if installed != last {
        // Capture the path before replacing the executable. /proc/self/exe can
        // refer to an unlinked inode after an atomic rename.
        let output = std::process::Command::new(exe)
            .args(["changelog", "--since", last])
            .output();
        let notes = output
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("Run ml-exp changelog --since {last} to review changes."));
        result["context"] = json!(format!("ml-exp {last} → {installed}\n{}", notes.trim()));
        last = installed;
    }
    result["status"] = json!("checked");
    result["version"] = json!(installed);
    let stamp = json!({"version":last,"checked_at":now});
    ml_exp_io::write_atomic(&path, stamp.to_string().as_bytes(), false)
        .map_err(|_| Error::Config)?;
    Ok(result)
}

fn fail() -> Error {
    Error::Observation(
        "native release verification or replacement failed; installed executable was not intentionally changed",
    )
}
pub fn run(requested: Option<&str>, check: bool) -> Result<serde_json::Value, Error> {
    run_with_proxy(requested, check, &crate::ProxyPolicy::Direct)
}

pub fn run_with_proxy(
    requested: Option<&str>,
    check: bool,
    proxy: &crate::ProxyPolicy,
) -> Result<serde_json::Value, Error> {
    if !check && pinned() {
        return Err(Error::Observation(
            "client version pinned by ML_EXPD_PIN_VERSION",
        ));
    }
    if requested.is_some_and(|value| !distribution::version(value)) {
        return Err(fail());
    }
    let target = distribution::client_target(std::env::consts::OS, std::env::consts::ARCH)
        .map_err(Error::Observation)?;
    let http = crate::transport::apply_proxy(
        reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::custom(|attempt| {
                let url = attempt.url();
                if attempt.previous().len() < 3
                    && url.scheme() == "https"
                    && url.host_str().is_some_and(|h| {
                        h == "github.com"
                            || h == "release-assets.githubusercontent.com"
                            || h == "objects.githubusercontent.com"
                    })
                {
                    attempt.follow()
                } else {
                    attempt.stop()
                }
            }))
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(180)),
        proxy,
    )?
    .build()
    .map_err(|_| fail())?;
    let version = match requested {
        Some(value) => value.to_owned(),
        None => {
            let value = discover(&http)?;
            distribution::prevent_default_downgrade(env!("CARGO_PKG_VERSION"), &value)
                .map_err(Error::Observation)?;
            value
        }
    };
    let version = version.as_str();
    let base = format!(
        "https://github.com/NotDesigned/ml-experiment-control/releases/download/native-v{version}"
    );
    let response = http
        .get(format!("{base}/native-release.json"))
        .send()
        .map_err(|_| fail())?;
    if response.status() != 200 {
        return Err(fail());
    }
    let mut bytes = Vec::new();
    response
        .take(65537)
        .read_to_end(&mut bytes)
        .map_err(|_| fail())?;
    if bytes.len() > 65536 {
        return Err(fail());
    }
    let manifest: Manifest = serde_json::from_value(serde_json::Value::Object(
        ml_exp_core::json::mapping(&bytes).map_err(|_| fail())?,
    ))
    .map_err(|_| fail())?;
    let asset = manifest
        .select(version, target, "ml-exp")
        .map_err(Error::Observation)?;
    if check {
        let current = env!("CARGO_PKG_VERSION");
        let up_to_date = !is_newer(version, current);
        return Ok(serde_json::json!({
            "version": version,
            "current": current,
            "up_to_date": up_to_date,
            "target": target,
            "asset": asset.name,
            "sha256": asset.sha256,
            "installed": false
        }));
    }
    let path = std::env::current_exe().map_err(|_| fail())?;
    let original = ml_exp_io::sha256_file(&path).map_err(|_| fail())?;
    let parent = path.parent().ok_or_else(fail)?;
    let mut temporary = tempfile::Builder::new()
        .prefix(".ml-exp-update-")
        .suffix(if cfg!(windows) { ".exe" } else { "" })
        .tempfile_in(parent)
        .map_err(|_| fail())?;
    let response = http
        .get(format!("{base}/{}", asset.name))
        .send()
        .map_err(|_| fail())?;
    if response.status() != 200 || response.content_length().is_some_and(|n| n != asset.bytes) {
        return Err(fail());
    }
    let mut reader = response.take(asset.bytes + 1);
    let mut hash = Sha256::new();
    let mut total = 0u64;
    let mut buf = [0u8; 65536];
    loop {
        let n = reader.read(&mut buf).map_err(|_| fail())?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > asset.bytes {
            return Err(fail());
        }
        hash.update(&buf[..n]);
        temporary.write_all(&buf[..n]).map_err(|_| fail())?;
    }
    if total != asset.bytes || format!("{:x}", hash.finalize()) != asset.sha256 {
        return Err(fail());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temporary
            .as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o755))
            .map_err(|_| fail())?;
    }
    temporary.as_file().sync_all().map_err(|_| fail())?;
    let temporary = temporary.into_temp_path();
    verify_executable(&temporary, version)?;
    if ml_exp_io::sha256_file(&path).map_err(|_| fail())? != original {
        return Err(fail());
    }
    #[cfg(unix)]
    temporary.persist(&path).map_err(|_| fail())?;
    #[cfg(windows)]
    self_replace::self_replace(&temporary).map_err(|_| fail())?;
    ml_exp_io::sync_directory(parent).map_err(|_| {
        Error::Observation(
            "binary replaced but directory sync failed; check installed --version before retrying",
        )
    })?;
    Ok(
        serde_json::json!({"version":version,"target":target,"sha256":asset.sha256,"installed":true}),
    )
}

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

fn discover(http: &reqwest::blocking::Client) -> Result<String, Error> {
    let mut releases = Vec::new();
    for page in 1..=10 {
        let response = match http
            .get(format!("https://api.github.com/repos/NotDesigned/ml-experiment-control/releases?per_page=100&page={page}"))
            .header(reqwest::header::USER_AGENT, concat!("ml-exp/", env!("CARGO_PKG_VERSION")))
            .header(reqwest::header::ACCEPT, "application/vnd.github+json")
            .send() { Ok(r) => r, Err(_) => return discover_web(http) };
        if response.status() != 200 {
            return discover_web(http);
        }
        let mut bytes = Vec::new();
        response
            .take(4 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| fail())?;
        if bytes.len() > 4 * 1024 * 1024 {
            return Err(fail());
        }
        let page: Vec<serde_json::Value> = serde_json::from_slice(&bytes).map_err(|_| fail())?;
        if page.len() > 100 {
            return Err(fail());
        }
        let complete = page.len() < 100;
        releases.extend(page);
        if complete {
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
            return Ok(from_rest);
        }
    }
    Err(Error::Observation(
        "native release listing exceeds discovery limit; select --version explicitly",
    ))
}

fn fetch_latest_rest_release(http: &reqwest::blocking::Client) -> Option<serde_json::Value> {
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
fn discover_web(http: &reqwest::blocking::Client) -> Result<String, Error> {
    let response = http.get("https://github.com/NotDesigned/ml-experiment-control/releases/latest")
        .send().map_err(|_| Error::Observation("latest-release discovery failed on both GitHub REST and website; use update --version VERSION"))?;
    if response.status() != 200 {
        return Err(Error::Observation(
            "latest-release website is unavailable; use update --version VERSION",
        ));
    }
    web_version(response.url().as_str())
}
fn web_version(url: &str) -> Result<String, Error> {
    let value = url
        .strip_prefix("https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v")
        .filter(|v| distribution::version(v))
        .ok_or(Error::Observation(
            "latest public release is not a stable native tag; use update --version VERSION",
        ))?;
    Ok(value.into())
}
#[cfg(test)]
mod discovery_tests {
    use super::*;
    #[test]
    fn website_fallback_requires_exact_repository_and_stable_native_tag() {
        assert_eq!(
            web_version(
                "https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v0.1.24"
            )
            .unwrap(),
            "0.1.24"
        );
        for url in [
            "https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v0.1.24-rc1",
            "https://github.com/NotDesigned/ml-experiment-control/releases/tag/v1.5.1",
            "https://github.com/other/repository/releases/tag/native-v0.1.24",
            "https://github.com/NotDesigned/ml-experiment-control/releases/tag/native-v0.1.24?unexpected=1",
        ] {
            assert!(web_version(url).is_err());
        }
    }

    #[test]
    fn server_hint_supersedes_session_cache_only_until_installed() {
        let dir = tempfile::tempdir().unwrap();
        write_update_cache(dir.path(), "0.41.0");
        assert_eq!(
            known_update(dir.path(), "0.40.0").as_deref(),
            Some("0.41.0")
        );
        assert_eq!(known_update(dir.path(), "0.41.0"), None);
    }
    #[test]
    fn semver_comparison_detects_strictly_newer_versions() {
        assert!(is_newer("0.16.1", "0.16.0"));
        assert!(is_newer("0.17.0", "0.16.9"));
        assert!(is_newer("1.0.0", "0.99.99"));
        assert!(!is_newer("0.16.0", "0.16.0"));
        assert!(!is_newer("0.15.9", "0.16.0"));
        assert!(!is_newer("invalid", "0.16.0"));
    }
}

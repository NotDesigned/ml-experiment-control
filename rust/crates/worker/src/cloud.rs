//! Cloud bootstrap around the existing sealed worker. It never installs packages,
//! picks a checkpoint or replays an uncertain process. The only code it fetches is the
//! source frozen in its package, which `cloud_code` verifies before anything starts.
use crate::managed;
use ml_exp_core::{
    cloud::launch::{MAX_PACKAGE_BYTES, Package},
    managed::evidence::Observation,
    slurm::helper,
};
use ml_exp_io::directory::Directory;
use std::{collections::BTreeMap, ffi::OsStr, sync::atomic::AtomicBool};

mod package;
mod running;
pub use package::package_sha;
pub use running::{
    collect_lightweight_results, collect_lightweight_state_dir, prune_transient_state_dirs,
    prune_transient_state_path, run_with_options,
};

pub fn decode(bytes: &[u8]) -> managed::Result<Package> {
    if bytes.len() > MAX_PACKAGE_BYTES {
        return Err(managed::Error::Configuration);
    }
    let value = ml_exp_core::json::mapping(bytes).map_err(|_| managed::Error::Configuration)?;
    let package: Package = serde_json::from_value(serde_json::Value::Object(value))
        .map_err(|_| managed::Error::Configuration)?;
    package
        .validate()
        .map_err(|_| managed::Error::Configuration)?;
    Ok(package)
}
fn download_error(operation: &'static str, http_status: Option<u16>) -> managed::Error {
    managed::Error::PackageDownload {
        operation,
        http_status,
    }
}
fn download_bytes(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    expected: &str,
    timeout: std::time::Duration,
) -> managed::Result<Vec<u8>> {
    use std::io::Read;
    let response = client
        .get(url)
        .bearer_auth(token)
        .timeout(timeout)
        .send()
        .map_err(|_| download_error("request", None))?;
    let status = response.status().as_u16();
    if status != 200 {
        return Err(download_error("request", Some(status)));
    }
    if response
        .content_length()
        .is_some_and(|n| n > MAX_PACKAGE_BYTES as u64)
    {
        return Err(download_error("size", Some(status)));
    }
    let mut bytes = Vec::new();
    response
        .take(MAX_PACKAGE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| download_error("response_body", Some(status)))?;
    if bytes.len() > MAX_PACKAGE_BYTES {
        return Err(download_error("size", Some(status)));
    }
    if helper::sha256_bytes(&bytes) != expected {
        return Err(download_error("sha256", Some(status)));
    }
    Ok(bytes)
}
fn download_with_retries(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    expected: &str,
) -> managed::Result<Vec<u8>> {
    let started = std::time::Instant::now();
    let budget = std::time::Duration::from_secs(60);
    for attempt in 0..3 {
        let result = download_bytes(
            client,
            url,
            token,
            expected,
            budget.saturating_sub(started.elapsed()),
        );
        let retryable = matches!(
            &result,
            Err(managed::Error::PackageDownload {
                operation: "request" | "response_body",
                http_status: None | Some(200 | 429 | 502 | 503 | 504)
            })
        );
        if !retryable || attempt == 2 || started.elapsed() >= budget {
            return result;
        }
        if let Err(error) = &result {
            eprintln!("ML_EXPD_PACKAGE_DOWNLOAD=RETRY {error}");
        }
        std::thread::sleep(
            std::time::Duration::from_secs(attempt + 1)
                .min(budget.saturating_sub(started.elapsed())),
        );
    }
    unreachable!("bounded package download attempts")
}
/// Download metadata only through the existing exact Attempt capability.
/// Redirects are disabled so its token never follows a different origin.
pub fn download(url: &str, token: &str, expected: &str) -> managed::Result<Package> {
    let bytes = download_raw(url, token, expected)?;
    scoped(url, token, &bytes)
}
/// The exact bytes of a package this worker may not be new enough to read.
pub fn download_raw(url: &str, token: &str, expected: &str) -> managed::Result<Vec<u8>> {
    let uri = reqwest::Url::parse(url).map_err(|_| download_error("url", None))?;
    if uri.scheme() != "https"
        || uri.host_str().is_none()
        || !uri.username().is_empty()
        || uri.password().is_some()
        || uri.query().is_some()
        || uri.fragment().is_some()
        || !helper::valid_digest(expected)
        || !helper::valid_digest(&format!("sha256:{token}"))
    {
        return Err(download_error("url", None));
    }
    if !url.ends_with("/package") {
        return Err(download_error("url", None));
    }
    let client = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(10))
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|_| download_error("client", None))?;
    eprintln!("ML_EXPD_PACKAGE_DOWNLOAD=START");
    download_with_retries(&client, url, token, expected)
}
/// A package for this worker, of exactly the Attempt it was asked for.
pub fn scoped(url: &str, token: &str, bytes: &[u8]) -> managed::Result<Package> {
    let channel = ml_exp_core::cloud::exchange::Channel {
        url: url
            .strip_suffix("/package")
            .ok_or_else(|| download_error("url", None))?
            .into(),
        token: token.into(),
    };
    let package = decode(bytes).map_err(|_| download_error("decode", Some(200)))?;
    if package.channel != channel {
        return Err(download_error("scope", Some(200)));
    }
    eprintln!("ML_EXPD_PACKAGE_DOWNLOAD=READY bytes={}", bytes.len());
    Ok(package)
}
fn format_fs_diag(directory: &Directory, leaf: &OsStr, errno: Option<i32>) -> String {
    let target_path = directory.path().join(leaf);
    let mut parts = vec![format!("path={}", target_path.display())];
    if let Ok(cap) = directory.capacity() {
        let gib = cap.available_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        parts.push(format!("fs_avail={gib:.2}GiB"));
        match cap.available_inodes {
            Some(inodes) => parts.push(format!("inodes_avail={inodes}")),
            None => parts.push("inodes_avail=n/a".into()),
        }
        if matches!(errno, Some(28 | 122)) {
            if cap.available_inodes == Some(0) {
                parts.push(
                    "cause=INODE_EXHAUSTED (reclaim runs with `ml-exp purge --usage` or `ml-exp purge --failed --force`)"
                        .into(),
                );
            } else if cap.available_bytes > 1024 * 1024 * 1024 {
                parts.push(format!(
                    "cause=DIRECTORY_OR_USER_QUOTA_EXCEEDED (mount reports {gib:.1}GiB free, but sub-directory/user quota on {} is full; run `ml-exp purge --usage` or `ml-exp purge --failed --force`)",
                    directory.path().display()
                ));
            } else {
                parts.push(
                    "cause=FILESYSTEM_FULL (reclaim state/ with `ml-exp purge --usage` or `ml-exp purge --failed --force`)"
                        .into(),
                );
            }
        }
    }
    format!(", {}", parts.join(", "))
}

fn startup(
    stage: &'static str,
    directory: &Directory,
    name: &OsStr,
    error: std::io::Error,
) -> managed::Error {
    let errno = error.raw_os_error();
    let detail = format_fs_diag(directory, name, errno);
    managed::Error::Startup {
        stage,
        errno,
        detail,
    }
}
fn same_or_new(
    directory: &Directory,
    name: &OsStr,
    bytes: &[u8],
    stage: &'static str,
) -> managed::Result<()> {
    if directory
        .entry_exists(name)
        .map_err(crate::managed::storage_failure!())?
    {
        let original = directory
            .read_regular(name, MAX_PACKAGE_BYTES as u64)
            .map_err(crate::managed::storage_failure!())?;
        if original != bytes {
            return Err(managed::Error::Binding);
        }
    } else {
        directory
            .publish_new(name, bytes)
            .map_err(|error| startup(stage, directory, name, error))?;
    }
    directory
        .require_private()
        .map_err(crate::managed::storage_failure!())
}
fn child(directory: &Directory, name: &str) -> managed::Result<Directory> {
    let os_name = OsStr::new(name);
    let result = if directory
        .entry_exists(os_name)
        .map_err(crate::managed::storage_failure!())?
    {
        directory
            .child(os_name, false)
            .map_err(crate::managed::storage_failure!())?
    } else {
        directory.create_new_child(os_name).map_err(|err| {
            if matches!(err.raw_os_error(), Some(28 | 122)) {
                startup("directory_creation", directory, os_name, err)
            } else {
                crate::managed::Error::storage(concat!(file!(), ":", line!()), &err)
            }
        })?
    };
    result
        .require_private()
        .map_err(crate::managed::storage_failure!())?;
    Ok(result)
}
pub fn prepare(package: &Package, runtime: &BTreeMap<String, String>) -> managed::Result<()> {
    package
        .validate()
        .map_err(|_| managed::Error::Configuration)?;
    crate::cloud_storage::prepare(package)?;
    let binding = package.config.binding()?;
    let root = Directory::open(&package.root, false).map_err(crate::managed::storage_failure!())?;
    root.require_private()
        .map_err(crate::managed::storage_failure!())?;
    let project = child(&root, &binding.identity.project)?;
    let run = child(&project, &binding.identity.run_id)?;
    let package_name = format!("{}.package.json", binding.identity.attempt_id);
    same_or_new(
        &run,
        OsStr::new(&package_name),
        &serde_json::to_vec(package).map_err(|_| managed::Error::Configuration)?,
        "package_publication",
    )?;
    same_or_new(
        &run,
        package
            .config
            .manifest_path
            .file_name()
            .ok_or(managed::Error::Configuration)?,
        &package
            .manifest
            .encode()
            .map_err(|_| managed::Error::Manifest)?,
        "manifest_publication",
    )?;
    if run
        .entry_exists(OsStr::new(&binding.identity.attempt_id))
        .map_err(crate::managed::storage_failure!())?
    {
        // Existing-but-incomplete initialization stays uncertain. No repair or
        // overwrite of the original environment, phase or launch identity.
        managed::inspect(&package.config)?;
    } else {
        managed::initialize_with_environment(&package.config, runtime)?;
    }
    let attempt = run
        .child(OsStr::new(&binding.identity.attempt_id), false)
        .map_err(crate::managed::storage_failure!())?;
    child(&attempt, "state")?;
    if let Some(cache_dir) = package.manifest.environment.get("PROJECT_CACHE_DIR") {
        let cache_path = std::path::Path::new(cache_dir);
        if !cache_path.starts_with(&package.storage.mount) {
            return Err(managed::Error::Configuration);
        }
        std::fs::create_dir_all(cache_path).map_err(crate::managed::storage_failure!())?;
    }
    Ok(())
}
pub fn run(
    package: &Package,
    runtime: &BTreeMap<String, String>,
    cancelled: &AtomicBool,
) -> managed::Result<Observation> {
    run_with_options(package, runtime, cancelled, None)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod download_tests;

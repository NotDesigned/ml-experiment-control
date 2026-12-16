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
pub fn run_with_options(
    package: &Package,
    runtime: &BTreeMap<String, String>,
    cancelled: &AtomicBool,
    detach_checkpoint_archive: Option<&dyn Fn() -> bool>,
) -> managed::Result<Observation> {
    prepare(package, runtime)?;
    let original = managed::inspect(&package.config)?;
    if original.phase == managed::Phase::Finished {
        if package.checkpoint_archive {
            crate::checkpoint_scanner::scan_final(package);
        }
        if package.result_upload {
            collect_lightweight_results(package);
        }
        prune_transient_state_dirs(package);
        let _ = crate::cloud_exchange::drain(package, cancelled);
        if package.result_upload {
            report_deferred(crate::cloud_artifacts::publish(package));
        }
        report_archive(crate::cloud_checkpoints::archive(package, cancelled));
        return Ok(original);
    }
    let stop = std::sync::atomic::AtomicBool::new(false);
    let wake = (std::sync::Mutex::new(()), std::sync::Condvar::new());
    let result = std::thread::scope(|scope| {
        let stop_ref = &stop;
        let wake_ref = &wake;
        let sender = scope.spawn(move || {
            let Ok(transport) = crate::cloud_exchange::Https::new() else {
                return;
            };
            while !stop_ref.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = crate::cloud_exchange::once(package, &transport);
                let Ok(guard) = wake_ref.0.lock() else {
                    break;
                };
                if stop_ref.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let _ = wake_ref
                    .1
                    .wait_timeout(guard, std::time::Duration::from_secs(5));
            }
        });
        // Registered checkpoints go to the object store beside training, never in its way.
        // Even when `checkpoint_archive` is disabled (`"off"`) or `"final"`, keep scanning
        // `checkpoint_glob` so local step/checkpoint registrations stay live.
        let run_checkpoint_sidecar =
            package.checkpoint_archive || package.checkpoint_glob.is_some();
        let archiver = run_checkpoint_sidecar.then(|| {
            scope.spawn(move || {
                crate::cloud_checkpoints::beside_training(package, stop_ref, cancelled, wake_ref)
            })
        });
        // STARTED cannot run again, so it has no use for code and `managed::run` says so.
        let prepared = original.phase == managed::Phase::Prepared;
        let delivered = if prepared {
            crate::cloud_code::deliver(package, cancelled)
        } else {
            Ok(())
        };
        let result = delivered
            .and_then(|_| crate::cloud_data::materialize(package, cancelled))
            .and_then(|_| {
                if prepared {
                    crate::cloud_checkpoints::restore(package, cancelled)
                        .and_then(|_| seed_resume_state(package, cancelled))
                } else {
                    Ok(())
                }
            })
            .and_then(|_| managed::run(&package.config, cancelled));
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Ok(_guard) = wake.0.lock() {
            wake.1.notify_all();
        }
        // A copy that failed never changes what training did.
        if archiver.is_some_and(|archiver| archiver.join().is_err()) {
            eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED; the copy beside training stopped");
        }
        if sender.join().is_err() {
            return Err(managed::Error::Uncertain);
        }
        result
    });
    // Final off-thread scan after training exits (whether normally or via SIGTERM)
    // so the latest checkpoint written right before exit is registered and flushed.
    if (package.checkpoint_archive || package.checkpoint_glob.is_some())
        && !matches!(result, Err(managed::Error::Cancelled))
    {
        crate::checkpoint_scanner::scan_final(package);
    }
    if result.is_ok() && package.result_upload {
        collect_lightweight_results(package);
    }
    if managed::inspect(&package.config).is_ok_and(|obs| obs.phase == managed::Phase::Finished) {
        prune_transient_state_dirs(package);
    }
    let should_flush_checkpoints =
        package.checkpoint_archive && !matches!(result, Err(managed::Error::Cancelled));
    // Always use an uncancelled flush flag for the bounded final exchange drain so a
    // cancellation or preemption SIGTERM still delivers the final `Phase::Finished`
    // (`Training::Cancelled`) receipt and registers/uploads any final checkpoint.
    let flush_cancel = AtomicBool::new(false);
    // Upload failure never rewrites the training exit status or relaunches it.
    // A later CPU-only sync drains this same durable stream on shared storage.
    let delivered = if result.is_ok() {
        crate::cloud_exchange::drain(package, &flush_cancel).unwrap_or(false)
    } else {
        crate::cloud_exchange::Https::new()
            .and_then(|transport| crate::cloud_exchange::once(package, &transport))
            .is_ok()
    };
    if !delivered {
        eprintln!("ML_EXPD_EXCHANGE=DEFERRED; retained on backend storage");
    }
    if result.is_ok() && package.result_upload {
        report_deferred(crate::cloud_artifacts::publish(package));
    }
    // At the latest when the Attempt ends: on ephemeral containers/VMs, block until the
    // latest registered checkpoint finishes uploading to OSS and becomes VERIFIED. On
    // persistent Agent hosts (`detach_checkpoint_archive`), hand off pending OSS part
    // uploads to a detached background process so the GPU slot and terminal status release
    // immediately; fall back to synchronous upload if spawning the background worker fails.
    if should_flush_checkpoints {
        let detached = match detach_checkpoint_archive {
            Some(spawn_detached)
                if crate::cloud_checkpoints::has_pending(package).unwrap_or(true) =>
            {
                spawn_detached()
            }
            Some(_) => true,
            None => false,
        };
        if !detached {
            report_archive(crate::cloud_checkpoints::archive(package, &flush_cancel));
        }
    }
    result
}
fn seed_resume_state(package: &Package, cancelled: &AtomicBool) -> managed::Result<()> {
    let Some(src_raw) = package.manifest.environment.get("RESUME_STATE_DIR") else {
        return Ok(());
    };
    let src_path = std::path::Path::new(src_raw);
    let dst_path = package.config.attempt_root.join("state");
    if src_path == dst_path
        || !src_path.starts_with(&package.root)
        || src_path.file_name().and_then(|s| s.to_str()) != Some("state")
    {
        return Err(managed::Error::Configuration);
    }
    if !src_path.is_dir() {
        return Ok(());
    }
    fn copy_tree(
        src: &std::path::Path,
        dst: &std::path::Path,
        cancelled: &AtomicBool,
        depth: usize,
    ) -> managed::Result<()> {
        if depth > 32 {
            return Ok(());
        }
        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(managed::Error::Cancelled);
        }
        std::fs::create_dir_all(dst).map_err(crate::managed::storage_failure!())?;
        let entries = std::fs::read_dir(src).map_err(crate::managed::storage_failure!())?;
        for entry in entries {
            let entry = entry.map_err(crate::managed::storage_failure!())?;
            let name = entry.file_name();
            if name == ".storage-maintenance"
                || name == ".restore"
                || name == "cache"
                || name == ".cache"
            {
                continue;
            }
            let ty = entry
                .file_type()
                .map_err(crate::managed::storage_failure!())?;
            if ty.is_symlink() {
                continue;
            }
            let s_child = entry.path();
            let d_child = dst.join(&name);
            if ty.is_dir() {
                copy_tree(&s_child, &d_child, cancelled, depth + 1)?;
            } else if ty.is_file() && !d_child.exists() {
                let tmp = dst.join(format!(".seed-{}.tmp", name.to_string_lossy()));
                std::fs::copy(&s_child, &tmp).map_err(crate::managed::storage_failure!())?;
                std::fs::rename(&tmp, &d_child).map_err(crate::managed::storage_failure!())?;
            }
        }
        Ok(())
    }
    copy_tree(src_path, &dst_path, cancelled, 0)
}

fn remove_transient_tree(
    root: &ml_exp_io::directory::Directory,
    depth: usize,
    budget: &mut usize,
) -> std::io::Result<()> {
    use ml_exp_io::directory::EntryType;
    if depth > 64 || *budget > 500_000 {
        return Ok(());
    }
    root.source_mode(false)?;
    for name in root.entry_names_limited(500_000)? {
        *budget += 1;
        if root.entry_type(&name)? == Some(EntryType::Directory) {
            let child_dir = root.child(&name, false)?;
            remove_transient_tree(&child_dir, depth + 1, budget)?;
            root.remove_staged_empty_child(&child_dir)?;
        } else {
            root.remove_non_directory(&name)?;
        }
    }
    Ok(())
}

/// Remove transient per-Attempt staging/cache subdirectories (`state/.restore`,
/// `state/cache`, `state/.cache`) once training has permanently finished (`Phase::Finished`),
/// freeing multi-GB restored parent checkpoints and JIT/HF caches while preserving real
/// checkpoints and results in `state/`.
pub fn prune_transient_state_dirs(package: &Package) {
    prune_transient_state_path(
        &package.config.attempt_root.join("state"),
        package.checkpoint_glob.as_deref(),
    );
}

pub fn prune_transient_state_path(state_path: &std::path::Path, checkpoint_glob: Option<&str>) {
    use ml_exp_io::directory::{Directory, EntryType};
    let Ok(state_dir) = Directory::open(state_path, false) else {
        return;
    };
    let glob_uses_cache = checkpoint_glob.is_some_and(|g| {
        let trimmed = g.trim_start_matches("./");
        trimmed.starts_with("cache/")
            || trimmed.starts_with(".cache/")
            || trimmed == "cache"
            || trimmed == ".cache"
    });
    for candidate in [".restore", "cache", ".cache"] {
        if candidate != ".restore" && glob_uses_cache {
            continue;
        }
        let name = OsStr::new(candidate);
        if state_dir.entry_exists(name).ok() != Some(true) {
            continue;
        }
        if state_dir.entry_type(name).ok().flatten() == Some(EntryType::Directory) {
            if let Ok(sub) = state_dir.child(name, false) {
                let mut budget = 0usize;
                if remove_transient_tree(&sub, 0, &mut budget).is_ok() {
                    let _ = state_dir.remove_staged_empty_child(&sub);
                }
            }
        }
    }
}

/// Best-effort collection of small structured/text summaries written to `STATE_DIR`
/// (`*.json`, `*.yaml`, `*.yml`, `*.jsonl`, `*.csv`, `*.tsv`, `*.txt`, `*.md`) into
/// `OUTPUT_DIR` before artifact archiving, skipping multi-GB checkpoints (`.pt`, `.bin`, etc.).
pub fn collect_lightweight_results(package: &Package) {
    let state_dir = package.config.attempt_root.join("state");
    let out_dir = package.config.output_path();
    collect_lightweight_state_dir(&state_dir, &out_dir);
}

/// Copy small structured/text summaries (`<= 16 MiB` each, `<= 64 MiB` total) from
/// `state_dir` into `out_dir`, skipping multi-GB model weights and symlinks.
pub fn collect_lightweight_state_dir(state_dir: &std::path::Path, out_dir: &std::path::Path) {
    const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
    const MAX_TOTAL_BYTES: u64 = 64 * 1024 * 1024;
    if !state_dir.is_dir() || !out_dir.is_dir() {
        return;
    }
    fn allowed_ext(path: &std::path::Path) -> bool {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return false;
        };
        matches!(
            ext.to_ascii_lowercase().as_str(),
            "json" | "jsonl" | "yaml" | "yml" | "csv" | "tsv" | "txt" | "md"
        )
    }
    fn walk(
        base: &std::path::Path,
        cur: &std::path::Path,
        out_dir: &std::path::Path,
        total: &mut u64,
        depth: usize,
    ) {
        if depth > 3 || *total >= MAX_TOTAL_BYTES {
            return;
        }
        let Ok(entries) = std::fs::read_dir(cur) else {
            return;
        };
        for entry in entries.flatten() {
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if name.starts_with('.')
                || name == "checkpoints"
                || name.starts_with("checkpoint.")
                || name == "cache"
                || name == "triton"
                || name == "__pycache__"
                || name == "wandb"
                || name == "tmp"
                || name == "node_modules"
                || name == "torch_extensions"
                || name == "stdout.log"
                || name == "stderr.log"
                || name == "metrics.jsonl"
            {
                continue;
            }
            let Ok(ty) = entry.file_type() else {
                continue;
            };
            if ty.is_symlink() {
                continue;
            }
            let p = entry.path();
            if ty.is_dir() {
                walk(base, &p, out_dir, total, depth + 1);
            } else if ty.is_file() && allowed_ext(&p) {
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                if meta.len() > MAX_FILE_BYTES || total.saturating_add(meta.len()) > MAX_TOTAL_BYTES
                {
                    continue;
                }
                let Ok(rel) = p.strip_prefix(base) else {
                    continue;
                };
                let dst = out_dir.join(rel);
                if dst.exists() {
                    continue;
                }
                if let Some(parent) = dst.parent() {
                    if std::fs::create_dir_all(parent).is_err() {
                        continue;
                    }
                }
                if std::fs::copy(&p, &dst).is_ok() {
                    *total = total.saturating_add(meta.len());
                }
            }
        }
    }
    let mut total = 0u64;
    walk(state_dir, state_dir, out_dir, &mut total, 0);
}

/// Copies that could not be made stay on backend storage, and the purge waits for them.
fn report_archive(archived: managed::Result<bool>) {
    match archived {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=INCOMPLETE; retained on backend storage")
        }
        Err(error) => {
            eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED; retained on backend storage: {error}")
        }
    }
}
/// The job's outcome does not depend on this, and the reason is all anyone will have.
fn report_deferred(published: managed::Result<()>) {
    if let Err(error) = published {
        eprintln!("ML_EXPD_RESULTS=DEFERRED; retained on backend storage: {error}");
    }
}
pub fn package_sha(package: &Package) -> managed::Result<String> {
    package
        .validate()
        .map_err(|_| managed::Error::Configuration)?;
    Ok(helper::sha256_bytes(
        &serde_json::to_vec(package).map_err(|_| managed::Error::Configuration)?,
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bootstrap_executes_once_and_preserves_complete_state_across_restarts() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("runs");
        let workdir = temp.path().join("code");
        std::fs::create_dir(&root).unwrap();
        std::fs::create_dir(&workdir).unwrap();
        let storage = ml_exp_core::cloud::launch::StorageLayout {
            mount: temp.path().into(),
            runs: root.clone(),
            datasets: temp.path().join("datasets"),
        };
        let argv=vec!["/bin/sh".into(),"-c".into(),r#"test -z "$METRICS_PATH" && test -f "$PYTHONPATH/ml_exp.py" && printf once >> "$STATE_DIR/count" && printf '{"ml_exp":1,"name":"loss","value":1,"unit":"nats/token","step":1}\n' > "$ML_EXP_METRICS_FILE""#.into()];
        let package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
            root: root.to_str().unwrap(),
            project: "demo",
            run: "train",
            attempt: "attempt-001",
            workdir: workdir.to_str().unwrap(),
            argv: &argv,
            timeout_seconds: 3,
            worker_sha256: &format!("sha256:{}", "a".repeat(64)),
            storage,
            // Nothing listens here, so delivery defers without leaving this host.
            channel: ml_exp_core::cloud::exchange::Channel {
                url: "https://127.0.0.1:1/api/worker-exchange/demo/train/attempt-001".into(),
                token: "b".repeat(64),
            },
        })
        .unwrap();
        let receipt = run(&package, &BTreeMap::new(), &AtomicBool::new(false)).unwrap();
        assert_eq!(
            receipt.receipt.as_ref().unwrap().training,
            ml_exp_core::managed::evidence::Training::Completed
        );
        assert_eq!(
            run(&package, &BTreeMap::new(), &AtomicBool::new(false)).unwrap(),
            receipt
        );
        assert_eq!(
            std::fs::read(package.config.attempt_root.join("state/count")).unwrap(),
            b"once"
        );
        assert!(package.config.output_path().join("metrics.jsonl").is_file());
        let mut changed = package.clone();
        changed.manifest.argv = vec!["/bin/false".into()];
        assert!(prepare(&changed, &BTreeMap::new()).is_err());
        let ledger = package.config.attempt_root.join(".managed-launch.lock");
        let original = std::fs::read(&ledger).unwrap();
        let first_end = original.iter().position(|b| *b == b'\n').unwrap();
        let rest = &original[first_end + 1..];
        let second_end = rest.iter().position(|b| *b == b'\n').unwrap() + first_end + 2;
        std::fs::write(&ledger, &original[..second_end]).unwrap();
        assert!(run(&package, &BTreeMap::new(), &AtomicBool::new(false)).is_err());
        assert_eq!(
            std::fs::read(package.config.attempt_root.join("state/count")).unwrap(),
            b"once"
        );
    }
}

#[cfg(test)]
mod download_tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::TcpListener,
        time::Duration,
    };

    fn server(responses: Vec<(u16, Vec<u8>)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/package", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for (status, body) in responses {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut request = Vec::new();
                while !request.windows(4).any(|v| v == b"\r\n\r\n") {
                    let mut chunk = [0u8; 1024];
                    let read = socket.read(&mut chunk).unwrap();
                    assert!(read > 0);
                    request.extend_from_slice(&chunk[..read]);
                }
                requests.push(String::from_utf8(request).unwrap());
                write!(
                    socket,
                    "HTTP/1.1 {status} fixture\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                socket.write_all(&body).unwrap();
            }
            requests
        });
        (url, thread)
    }
    fn client() -> reqwest::blocking::Client {
        reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap()
    }
    fn large_package() -> Package {
        use ml_exp_core::{
            artifacts::FileReceipt,
            datasets::{self, Definition, Mount, Receipt},
        };
        let channel = ml_exp_core::cloud::exchange::Channel {
            url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
            token: "b".repeat(64),
        };
        let mut package = ml_exp_core::cloud::launch::compile(ml_exp_core::cloud::launch::Input {
            root: "/mnt/runs",
            project: "demo",
            run: "train",
            attempt: "attempt-001",
            workdir: "/workspace",
            argv: &["/bin/true".into()],
            timeout_seconds: 60,
            worker_sha256: &format!("sha256:{}", "a".repeat(64)),
            storage: ml_exp_core::cloud::launch::StorageLayout {
                mount: "/mnt".into(),
                runs: "/mnt/runs".into(),
                datasets: "/mnt/data".into(),
            },
            channel: channel.clone(),
        })
        .unwrap();
        let target = helper::Target {
            backend_id: "pai".into(),
            profile_sha256: format!("sha256:{}", "c".repeat(64)),
            storage_scope: format!("sha256:{}", "d".repeat(64)),
        };
        let definition = Definition {
            sha256: "e".repeat(64),
            archive_bytes: 1024 * 1024,
            files: (0..304)
                .map(|i| FileReceipt {
                    path: format!("dataset/full-inventory/part-{i:04}.bin"),
                    bytes: 128,
                    sha256: "f".repeat(64),
                })
                .collect(),
        };
        package
            .attach(
                "/mnt/data",
                vec![Mount {
                    name: "data".into(),
                    receipt: Receipt {
                        contract: datasets::CONTRACT.into(),
                        project: "demo".into(),
                        target: target.clone(),
                        asset_id: definition.asset_id(),
                        root: format!("/mnt/data/demo/{}/tree", definition.asset_id()),
                        definition: definition.clone(),
                    },
                }],
                None,
            )
            .unwrap();
        package.imports.push(datasets::import::Config {
            root: "/mnt/data".into(),
            project: "demo".into(),
            target,
            definition,
            source: datasets::import::Source::ExchangeParts { channel },
            timeout_seconds: 3600,
        });
        package.validate().unwrap();
        package
    }
    #[test]
    fn full_304_file_package_downloads_and_decodes_without_entering_argv_or_starting_training() {
        let package = large_package();
        let bytes = serde_json::to_vec(&serde_json::to_value(&package).unwrap()).unwrap();
        assert!(bytes.len() > 64 * 1024);
        let command = package.download_command("/worker").unwrap();
        assert!(command.join(" ").len() < 1024);
        let expected = helper::sha256_bytes(&bytes);
        assert_eq!(command[7], expected);
        let (url, server) = server(vec![(200, bytes.clone())]);
        let got = download_bytes(
            &client(),
            &url,
            &package.channel.token,
            &expected,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(got, bytes);
        let decoded = decode(&got).unwrap();
        assert_eq!(
            decoded.config.datasets[0].receipt.definition.files.len(),
            304
        );
        assert_eq!(decoded.imports.len(), 1);
        assert!(decoded == package);
        assert_eq!(server.join().unwrap().len(), 1);
    }
    #[test]
    fn request_status_and_checksum_failures_are_actionable_without_exposing_credentials() {
        for (status, expected, operation, http_status) in [
            (503, helper::sha256_bytes(b"body"), "request", Some(503)),
            (200, helper::sha256_bytes(b"different"), "sha256", Some(200)),
        ] {
            let (url, server) = server(vec![(status, b"body".to_vec())]);
            let error = download_bytes(
                &client(),
                &url,
                "fixture-private-token",
                &expected,
                Duration::from_secs(5),
            )
            .unwrap_err();
            assert!(
                matches!(&error, managed::Error::PackageDownload { operation: op, http_status: code } if *op == operation && *code == http_status)
            );
            assert!(!error.to_string().contains("fixture-private-token"));
            assert!(!error.to_string().contains(&url));
            assert_eq!(server.join().unwrap().len(), 1);
        }
    }
    #[test]
    fn transient_503_retries_only_the_same_metadata_get() {
        let body = b"same frozen metadata".to_vec();
        let (url, server) = server(vec![(503, Vec::new()), (200, body.clone())]);
        assert_eq!(
            download_with_retries(
                &client(),
                &url,
                "fixture-token",
                &helper::sha256_bytes(&body)
            )
            .unwrap(),
            body
        );
        let requests = server.join().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .iter()
                .all(|r| r.starts_with("GET /package HTTP/1.1\r\n"))
        );
        assert_eq!(requests[0], requests[1]);
    }

    #[test]
    fn prune_transient_state_path_unseals_restore_and_removes_cache_while_keeping_checkpoints() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        std::fs::set_permissions(temp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let state = temp.path().join("state");
        let restore_sub = state.join(".restore/abc123/work/train");
        let cache_sub = state.join("cache/inductor");
        let dot_cache = state.join(".cache/triton");
        let ckpt_sub = state.join("work/train/checkpoints");
        std::fs::create_dir_all(&restore_sub).unwrap();
        std::fs::create_dir_all(&cache_sub).unwrap();
        std::fs::create_dir_all(&dot_cache).unwrap();
        std::fs::create_dir_all(&ckpt_sub).unwrap();
        let sealed_file = restore_sub.join("step_0001000.pt");
        std::fs::write(&sealed_file, b"restored-weights").unwrap();
        std::fs::set_permissions(&sealed_file, std::fs::Permissions::from_mode(0o444)).unwrap();
        std::fs::set_permissions(&restore_sub, std::fs::Permissions::from_mode(0o555)).unwrap();
        std::fs::set_permissions(
            state.join(".restore/abc123/work"),
            std::fs::Permissions::from_mode(0o555),
        )
        .unwrap();
        std::fs::set_permissions(
            state.join(".restore/abc123"),
            std::fs::Permissions::from_mode(0o555),
        )
        .unwrap();
        std::fs::write(cache_sub.join("kernel.so"), b"jit").unwrap();
        std::fs::write(dot_cache.join("kernel.cubin"), b"cubin").unwrap();
        std::fs::write(ckpt_sub.join("step_0002000.pt"), b"live-weights").unwrap();

        // If checkpoint_glob explicitly points under `cache/`, `cache/` is preserved while `.restore` is removed.
        prune_transient_state_path(&state, Some("cache/*.so"));
        assert!(!state.join(".restore").exists());
        assert!(cache_sub.join("kernel.so").exists());

        // Under standard checkpoint_glob, `cache/` and `.cache/` are also removed, leaving live checkpoints intact.
        prune_transient_state_path(&state, Some("work/train/checkpoints/step_*.pt"));
        assert!(!state.join("cache").exists());
        assert!(!state.join(".cache").exists());
        assert_eq!(
            std::fs::read(ckpt_sub.join("step_0002000.pt")).unwrap(),
            b"live-weights"
        );
    }
}

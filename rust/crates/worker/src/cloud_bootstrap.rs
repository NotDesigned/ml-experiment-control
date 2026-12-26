//! The worker in an image is only a bootstrap. A package names the worker its Run froze,
//! and when that is another one, this fetches it, proves it and becomes it, with the same
//! arguments, before anything else happens. This relies on nothing in a package except
//! `worker_sha256`, because the package may come from a server far newer than this image.
//! Where the package also names the storage of the Runs, jobs keep a copy of the worker there
//! for each other, so not every job downloads it.
//!
//! The worker runs from a sealed memory file, which needs no writable or executable
//! directory and leaves nothing behind. Where that is not possible, it goes in a local
//! temporary directory. It never runs from shared storage, which may be mounted noexec, and
//! never goes in the Attempt's directory, since `cloud::prepare` reads an existing one as a
//! launch that began.
use crate::managed::{Error, Result};
use ml_exp_core::{cloud::launch::MAX_WORKER_BYTES, slurm::helper};
use ml_exp_io::directory::Directory;
use std::{
    ffi::{OsStr, OsString},
    fs,
    io::{Read, Write},
    os::unix::{
        fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

/// Set only by this module on the worker it starts, naming the hash that worker must have.
const STARTED_AS: &str = "ML_EXPD_WORKER_BOOTSTRAPPED";
const PROGRAM: &str = "ml-exp-worker-rs";
/// Below the directory of all Runs, beside `.code-cache`. A worker is named by its hash.
const SHARED: &str = ".worker-cache";
/// Far longer than about 8 MiB takes, and a GPU waits for this. A stalled read tries again.
const ONE_READ: Duration = Duration::from_secs(120);
const ALL_READS: Duration = Duration::from_secs(600);

fn refused(why: impl std::fmt::Display) -> Error {
    Error::Bootstrap(experiment_redact::redact_line(&why.to_string()))
}

#[derive(Debug, PartialEq, Eq)]
pub enum Step {
    Run,
    Fetch,
}
/// A worker started by a bootstrap never fetches again, so a bad hash cannot become a loop.
pub fn next(running: &str, required: &str, started_as: Option<&str>) -> Result<Step> {
    if running == required {
        Ok(Step::Run)
    } else if let Some(started_as) = started_as {
        Err(refused(format!(
            "a bootstrap started this worker as {started_as}, the Attempt requires {required}, \
             and this worker is {running}"
        )))
    } else {
        Ok(Step::Fetch)
    }
}
/// The one field of a package this worker relies on. Its other fields are not its business.
pub fn required(package: &[u8]) -> Result<String> {
    let value = ml_exp_core::json::mapping(package)
        .map_err(|_| refused("the launch package cannot be read"))?;
    value
        .get("worker_sha256")
        .and_then(|worker| worker.as_str())
        .filter(|worker| helper::valid_digest(worker))
        .map(str::to_owned)
        .ok_or_else(|| refused("the launch package names no valid worker"))
}

enum Failure {
    /// May pass by itself, and repeating the read has no effect on the server.
    Again(String),
    Final(Error),
}
/// How long the next read may take, or `None` if the whole allowance has gone.
fn next_read(elapsed: Duration) -> Option<Duration> {
    let left = ALL_READS.checked_sub(elapsed)?;
    (!left.is_zero()).then(|| left.min(ONE_READ))
}
fn read_once(
    client: &reqwest::blocking::Client,
    url: &str,
    token: &str,
    expected: &str,
    limit: Duration,
) -> std::result::Result<Vec<u8>, Failure> {
    let response = client
        .get(url)
        .bearer_auth(token)
        .timeout(limit)
        .send()
        .map_err(|error| Failure::Again(error.without_url().to_string()))?;
    let status = response.status().as_u16();
    if status != 200 {
        return Err(if crate::retry::may_pass(status) {
            Failure::Again(format!("HTTP {status}"))
        } else if status == 409 {
            Failure::Final(refused(format!(
                "the server does not hold worker {expected}, or its copy differs (HTTP 409)"
            )))
        } else {
            Failure::Final(refused(format!(
                "the server refused the worker download with HTTP {status}"
            )))
        });
    }
    let mut bytes = Vec::new();
    response
        .take(MAX_WORKER_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| Failure::Again(format!("the worker's content: {error}")))?;
    if bytes.len() as u64 > MAX_WORKER_BYTES {
        return Err(Failure::Final(refused("the worker is too large")));
    }
    let actual = helper::sha256_bytes(&bytes);
    if actual != expected {
        return Err(Failure::Final(refused(format!(
            "the worker downloaded is {actual}, not {expected}"
        ))));
    }
    Ok(bytes)
}
/// Only the worker this Attempt froze: the request names nothing, and the token is its own.
pub fn fetch(url: &str, token: &str, expected: &str) -> Result<Vec<u8>> {
    let client = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .build()
        .map_err(refused)?;
    let started = std::time::Instant::now();
    let mut count = 0;
    loop {
        count += 1;
        let limit = next_read(started.elapsed())
            .ok_or_else(|| refused("the worker download ran out of time"))?;
        match read_once(&client, url, token, expected, limit) {
            Ok(bytes) => return Ok(bytes),
            Err(Failure::Final(error)) => return Err(error),
            Err(Failure::Again(why)) => {
                if count >= crate::retry::ATTEMPTS {
                    return Err(refused(format!("the worker download gave up: {why}")));
                }
                let why = experiment_redact::redact_line(&why);
                eprintln!("ML_EXPD_WORKER_BOOTSTRAP=RETRY {count}: {why}");
                std::thread::sleep(crate::retry::delay(count));
            }
        }
    }
}

/// `None` if the package names no storage, or this job cannot use it.
fn shared(package: &[u8]) -> Option<Directory> {
    let package = ml_exp_core::json::mapping(package).ok()?;
    let runs = Path::new(package.get("storage")?.get("runs")?.as_str()?);
    let runs = Directory::open(runs, false).ok()?;
    runs.child(OsStr::new(SHARED), true).ok()
}
/// The bytes of the required worker. Whoever can write to the storage cannot choose another
/// program, because a copy with another hash is downloaded again and replaced.
fn obtain(package: &[u8], url: &str, token: &str, required: &str) -> Result<Vec<u8>> {
    let shared = shared(package);
    let name = OsStr::new(&required["sha256:".len()..]);
    let kept = shared
        .as_ref()
        .and_then(|shared| shared.read_regular(name, MAX_WORKER_BYTES).ok())
        .filter(|bytes| helper::sha256_bytes(bytes) == required);
    if let Some(bytes) = kept {
        eprintln!("ML_EXPD_WORKER_BOOTSTRAP=SHARED {required}");
        return Ok(bytes);
    }
    let bytes = fetch(url, token, required)?;
    if let Some(Err(error)) = shared.map(|shared| shared.replace_regular(name, &bytes)) {
        eprintln!("ML_EXPD_WORKER_BOOTSTRAP=NOT_SHARED {error}");
    }
    Ok(bytes)
}

fn install(directory: &Path, bytes: &[u8]) -> std::io::Result<PathBuf> {
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|error| std::io::Error::other(error.to_string()))?;
    let name = &helper::sha256_bytes(&random)[7..39];
    let private = directory.join(format!("ml-expd-worker-{name}"));
    fs::DirBuilder::new().mode(0o700).create(&private)?;
    let path = private.join(PROGRAM);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o700)
        .open(&path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file); // Executing a file still open for writing fails with ETXTBSY.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o500))?;
    Ok(path)
}
/// Returns why, if the next worker could not be started from memory.
#[cfg(target_os = "linux")]
fn in_memory(bytes: &[u8], required: &str, arguments: &[OsString]) -> String {
    use std::os::fd::AsRawFd;
    let mut file = match ml_exp_io::sealed_memory_file(PROGRAM, bytes) {
        Ok(file) => file,
        Err(error) => return format!("memory: {error}"),
    };
    let mut held = Vec::new();
    if let Err(error) = file.read_to_end(&mut held) {
        return format!("memory: cannot be read back: {error}");
    }
    let actual = helper::sha256_bytes(&held);
    if actual != required {
        return format!("memory: reads back as {actual}, not {required}");
    }
    drop(held);
    eprintln!("ML_EXPD_WORKER_BOOTSTRAP=START {required}");
    let error = Command::new(format!("/proc/self/fd/{}", file.as_raw_fd()))
        .arg0(PROGRAM)
        .args(arguments)
        .env(STARTED_AS, required)
        .exec();
    format!("memory: cannot be executed: {error}")
}
#[cfg(not(target_os = "linux"))]
fn in_memory(_: &[u8], _: &str, _: &[OsString]) -> String {
    "memory: this platform has no sealed memory file".into()
}
/// Returns only if the next worker could not be started anywhere.
pub fn become_worker(
    directories: &[PathBuf],
    bytes: &[u8],
    required: &str,
    arguments: &[OsString],
) -> Error {
    let memory = in_memory(bytes, required, arguments);
    eprintln!("ML_EXPD_WORKER_BOOTSTRAP=FALLBACK {memory}");
    let directories = in_directories(directories, bytes, required, arguments);
    refused(format!(
        "no way to run the worker ({memory}; {directories})"
    ))
}
/// The hash of the program this process is running, wherever it was started from. A worker
/// started from memory has no path, so `current_exe` would name nothing that can be read.
pub fn running() -> Result<String> {
    let mut program = fs::File::open("/proc/self/exe")
        .or_else(|_| fs::File::open(std::env::current_exe()?))
        .map_err(refused)?;
    let mut bytes = Vec::new();
    program.read_to_end(&mut bytes).map_err(refused)?;
    Ok(helper::sha256_bytes(&bytes))
}
fn in_directories(
    directories: &[PathBuf],
    bytes: &[u8],
    required: &str,
    arguments: &[OsString],
) -> String {
    let mut reasons = Vec::new();
    for directory in directories {
        let shown = directory.display();
        let path = match install(directory, bytes) {
            Ok(path) => path,
            Err(error) => {
                reasons.push(format!("{shown}: {error}"));
                continue;
            }
        };
        // The file on disk is what runs, not the bytes that were checked.
        let actual = ml_exp_io::sha256_file(&path).map(|sha| format!("sha256:{sha}"));
        let reason = match actual {
            Ok(actual) if actual == required => {
                eprintln!("ML_EXPD_WORKER_BOOTSTRAP=START {required}");
                let error = Command::new(&path)
                    .args(arguments)
                    .env(STARTED_AS, required)
                    .exec();
                format!("{shown}: cannot be executed: {error}")
            }
            Ok(actual) => format!("{shown}: reads back as {actual}, not {required}"),
            Err(error) => format!("{shown}: cannot be read back: {error}"),
        };
        reasons.push(reason);
        if let Some(parent) = path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }
    reasons.join("; ")
}
fn local_directories() -> Vec<PathBuf> {
    let mut directories = vec![std::env::temp_dir()];
    for directory in ["/tmp", "/var/tmp"] {
        let directory = PathBuf::from(directory);
        if !directories.contains(&directory) {
            directories.push(directory);
        }
    }
    directories
}
/// Returns when this worker is the required one. Otherwise it is replaced, or this fails.
pub fn enter(package: &[u8], package_url: &str, token: &str) -> Result<()> {
    let running = running()?;
    let started_as = std::env::var(STARTED_AS).ok();
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    enter_as(
        &running,
        started_as.as_deref(),
        package,
        package_url,
        token,
        &local_directories(),
        &arguments,
    )
}
fn enter_as(
    running: &str,
    started_as: Option<&str>,
    package: &[u8],
    package_url: &str,
    token: &str,
    directories: &[PathBuf],
    arguments: &[OsString],
) -> Result<()> {
    let required = required(package)?;
    if next(running, &required, started_as)? == Step::Run {
        return Ok(());
    }
    let base = package_url
        .strip_suffix("/package")
        .ok_or_else(|| refused("the package address"))?;
    eprintln!("ML_EXPD_WORKER_BOOTSTRAP=FETCH {running} -> {required}");
    let bytes = obtain(package, &format!("{base}/worker"), token, &required)?;
    Err(become_worker(directories, &bytes, &required, arguments))
}

#[cfg(test)]
mod tests;

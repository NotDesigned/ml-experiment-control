//! Content-addressed `uv` / `pip` delta virtual environments for Agent hosts.
//!
//! When a Run submitted to an Agent executor includes `requirements-agent.txt`
//! (or sets `ML_EXP_AGENT_REQUIREMENTS=<rel_path>`), the worker builds a
//! `--system-site-packages` venv under `<work_root>/.venvs/<sha256[:16]>` that
//! inherits the host's preinstalled PyTorch/CUDA stack (e.g. Google Colab) and
//! installs only the delta requirements via `uv` (falling back to `pip`).
use crate::managed::{Error, Result};
use ml_exp_core::cloud::{
    agent::{AGENT_REQUIREMENTS_ENV, DEFAULT_AGENT_REQUIREMENTS_FILE, validate_requirements_path},
    launch::Package,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    os::unix::{fs::PermissionsExt, io::AsRawFd},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

const MAX_REQUIREMENTS_BYTES: u64 = 256 * 1024;
const READY_MARKER: &str = ".ready";

fn has_meaningful_requirements(bytes: &[u8]) -> bool {
    std::str::from_utf8(bytes).ok().is_some_and(|text| {
        text.lines().any(|line| {
            let trimmed = line.trim();
            !trimmed.is_empty() && !trimmed.starts_with('#')
        })
    })
}

fn find_in_path(program: &str, path_env: &str) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_env) {
        let candidate = dir.join(program);
        if let Ok(meta) = fs::metadata(&candidate) {
            if meta.is_file() && (meta.permissions().mode() & 0o111 != 0) {
                return Some(candidate);
            }
        }
    }
    None
}

fn probe_python_version(python: &Path) -> String {
    Command::new(python)
        .args([
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

pub fn venv_cache_key(base_python_real: &str, py_version: &str, req_bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ml-exp-agent-venv.v1\0");
    hasher.update(base_python_real.as_bytes());
    hasher.update(b"\0");
    hasher.update(py_version.as_bytes());
    hasher.update(b"\0");
    hasher.update(req_bytes);
    let hex = format!("{:x}", hasher.finalize());
    hex[..16].to_owned()
}

struct AdvisoryLock {
    _file: fs::File,
}

impl AdvisoryLock {
    fn acquire(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { _file: file })
    }
}

/// Resolve and materialize an optional content-addressed delta venv for an Agent job,
/// updating `runtime["PATH"]` and `runtime["VIRTUAL_ENV"]` before `cloud::run()` seals
/// `runtime-environment.json`.
pub fn prepare_delta_venv(
    package: &Package,
    runtime: &mut BTreeMap<String, String>,
    cancelled: &AtomicBool,
) -> Result<()> {
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    let (explicit, rel_path) = match package.manifest.environment.get(AGENT_REQUIREMENTS_ENV) {
        Some(raw) => {
            let trimmed = raw.trim();
            validate_requirements_path(trimmed).map_err(|e| Error::Bootstrap(e.0.to_owned()))?;
            if trimmed.eq_ignore_ascii_case("none") {
                return Ok(());
            }
            (true, trimmed.to_owned())
        }
        None => (false, DEFAULT_AGENT_REQUIREMENTS_FILE.to_owned()),
    };

    let req_bytes = {
        let local_path = package.config.workdir.join(&rel_path);
        if local_path.is_file() {
            let meta = fs::symlink_metadata(&local_path)
                .map_err(|e| Error::Bootstrap(format!("failed to stat '{rel_path}': {e}")))?;
            if !meta.file_type().is_file() || meta.len() > MAX_REQUIREMENTS_BYTES {
                return Err(Error::Bootstrap(format!(
                    "agent requirements file '{rel_path}' is invalid or exceeds 256 KiB"
                )));
            }
            Some(
                fs::read(&local_path)
                    .map_err(|e| Error::Bootstrap(format!("failed to read '{rel_path}': {e}")))?,
            )
        } else {
            crate::cloud_code::read_package_code_file(
                package,
                &rel_path,
                MAX_REQUIREMENTS_BYTES,
                cancelled,
            )?
        }
    };

    let Some(req_bytes) = req_bytes else {
        if explicit {
            return Err(Error::Bootstrap(format!(
                "agent requirements file '{rel_path}' was not found in submitted code"
            )));
        }
        return Ok(());
    };
    if !has_meaningful_requirements(&req_bytes) {
        return Ok(());
    }

    let current_path = runtime
        .get("PATH")
        .cloned()
        .or_else(|| std::env::var("PATH").ok())
        .unwrap_or_else(|| "/usr/local/bin:/usr/bin:/bin".into());
    let base_python = find_in_path("python3", &current_path)
        .or_else(|| find_in_path("python", &current_path))
        .ok_or_else(|| {
            Error::Bootstrap("cannot build agent delta venv: no python3 found in PATH".into())
        })?;
    let base_real = fs::canonicalize(&base_python).unwrap_or_else(|_| base_python.clone());
    let py_ver = probe_python_version(&base_python);
    let key = venv_cache_key(&base_real.to_string_lossy(), &py_ver, &req_bytes);

    let venvs_root = package.storage.mount.join(".venvs");
    fs::create_dir_all(&venvs_root).map_err(|e| {
        Error::Bootstrap(format!(
            "failed to create .venvs dir {}: {e}",
            venvs_root.display()
        ))
    })?;
    let _ = fs::set_permissions(&venvs_root, fs::Permissions::from_mode(0o700));

    let lock_path = venvs_root.join(format!("{key}.lock"));
    let _lock = AdvisoryLock::acquire(&lock_path)
        .map_err(|e| Error::Bootstrap(format!("failed to lock agent venv cache: {e}")))?;

    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }

    let venv_dir = venvs_root.join(&key);
    let venv_python = venv_dir.join("bin/python");
    let ready_file = venv_dir.join(READY_MARKER);
    if ready_file.is_file() && venv_python.is_file() {
        eprintln!(
            "ML_EXPD_AGENT_VENV=CACHE_HIT key={key} file={rel_path} path={}",
            venv_dir.display()
        );
    } else {
        let started = Instant::now();
        let pid = std::process::id();
        let staging_dir = venvs_root.join(format!(".tmp-{key}-{pid}"));
        let staging_req = venvs_root.join(format!(".req-{key}-{pid}.txt"));
        let _ = fs::remove_dir_all(&staging_dir);
        fs::write(&staging_req, &req_bytes).map_err(|e| {
            Error::Bootstrap(format!(
                "failed to stage requirements file '{rel_path}': {e}"
            ))
        })?;

        let uv_bin = find_in_path("uv", &current_path);
        let tool = if uv_bin.is_some() { "uv" } else { "pip" };
        eprintln!(
            "ML_EXPD_AGENT_VENV=BUILDING key={key} tool={tool} python={py_ver} file={rel_path}"
        );

        let build_res: std::result::Result<(), String> = (|| {
            if let Some(uv) = &uv_bin {
                let st_create = Command::new(uv)
                    .args(["venv", "--system-site-packages", "--python"])
                    .arg(&base_python)
                    .arg(&staging_dir)
                    .env("PATH", &current_path)
                    .output()
                    .map_err(|e| format!("failed to spawn uv venv: {e}"))?;
                if !st_create.status.success() {
                    return Err(format!(
                        "uv venv failed: {}",
                        summarize_output(&st_create.stderr, &st_create.stdout)
                    ));
                }
                let st_install = Command::new(uv)
                    .args(["pip", "install", "--python"])
                    .arg(staging_dir.join("bin/python"))
                    .arg("-r")
                    .arg(&staging_req)
                    .env("PATH", &current_path)
                    .output()
                    .map_err(|e| format!("failed to spawn uv pip install: {e}"))?;
                if !st_install.status.success() {
                    return Err(format!(
                        "uv pip install -r {rel_path} failed: {}",
                        summarize_output(&st_install.stderr, &st_install.stdout)
                    ));
                }
            } else {
                let st_create = Command::new(&base_python)
                    .args(["-m", "venv", "--system-site-packages"])
                    .arg(&staging_dir)
                    .env("PATH", &current_path)
                    .output()
                    .map_err(|e| format!("failed to spawn python -m venv: {e}"))?;
                if !st_create.status.success() {
                    return Err(format!(
                        "python -m venv --system-site-packages failed: {}",
                        summarize_output(&st_create.stderr, &st_create.stdout)
                    ));
                }
                let st_install = Command::new(staging_dir.join("bin/python"))
                    .args([
                        "-m",
                        "pip",
                        "install",
                        "--disable-pip-version-check",
                        "--no-input",
                        "-r",
                    ])
                    .arg(&staging_req)
                    .env("PATH", &current_path)
                    .output()
                    .map_err(|e| format!("failed to spawn pip install: {e}"))?;
                if !st_install.status.success() {
                    return Err(format!(
                        "pip install -r {rel_path} failed: {}",
                        summarize_output(&st_install.stderr, &st_install.stdout)
                    ));
                }
            }
            if venv_dir.exists() {
                let _ = fs::remove_dir_all(&venv_dir);
            }
            fs::rename(&staging_dir, &venv_dir)
                .map_err(|e| format!("failed to publish agent venv: {e}"))?;
            fs::write(&ready_file, format!("{key}\n{py_ver}\n{tool}\n"))
                .map_err(|e| format!("failed to write venv ready marker: {e}"))?;
            Ok(())
        })();

        let _ = fs::remove_file(&staging_req);
        if let Err(msg) = build_res {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(Error::Bootstrap(msg));
        }
        eprintln!(
            "ML_EXPD_AGENT_VENV=READY key={key} tool={tool} elapsed_ms={}",
            started.elapsed().as_millis()
        );
    }

    let venv_bin = venv_dir.join("bin");
    if package
        .config
        .runtime_environment
        .iter()
        .any(|k| k == "PATH")
    {
        let new_path = format!("{}:{current_path}", venv_bin.display());
        runtime.insert("PATH".into(), new_path);
    }
    if package
        .config
        .runtime_environment
        .iter()
        .any(|k| k == "VIRTUAL_ENV")
    {
        runtime.insert(
            "VIRTUAL_ENV".into(),
            venv_dir.to_string_lossy().into_owned(),
        );
    }
    Ok(())
}

fn summarize_output(stderr: &[u8], stdout: &[u8]) -> String {
    let raw = if !stderr.is_empty() { stderr } else { stdout };
    let text = String::from_utf8_lossy(raw);
    let tail: Vec<&str> = text.lines().rev().take(8).collect();
    let joined: String = tail.into_iter().rev().collect::<Vec<_>>().join(" | ");
    let clean = experiment_redact::redact_line(&joined);
    clean.chars().take(400).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_changes_with_python_or_requirements() {
        let k1 = venv_cache_key("/usr/bin/python3.11", "3.11", b"einops==0.8.0\n");
        let k2 = venv_cache_key("/usr/bin/python3.11", "3.11", b"einops==0.8.0\n");
        let k3 = venv_cache_key("/usr/bin/python3.11", "3.12", b"einops==0.8.0\n");
        let k4 = venv_cache_key("/usr/bin/python3.11", "3.11", b"einops==0.8.1\n");
        assert_eq!(k1.len(), 16);
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
        assert!(!has_meaningful_requirements(b"# just a comment\n   \n"));
        assert!(has_meaningful_requirements(b"# comment\neinops\n"));
    }
}

//! Content-addressed `uv` / `pip` delta virtual environments for Agent hosts.
//!
//! When a Run submitted to an Agent executor includes `requirements-agent.txt`
//! (or sets `ML_EXP_AGENT_REQUIREMENTS=<rel_path>`), the worker builds a
//! `--system-site-packages` venv under `<work_root>/.venvs/<sha256[:16]>` that
//! inherits the host's preinstalled PyTorch/CUDA stack (e.g. Google Colab) and
//! installs only the delta requirements. `pip` does that, because `uv` does not count
//! inherited packages and would install PyTorch again.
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
/// A venv made from another venv inherits only from the interpreter behind both. This adds
/// the packages of the one that runs it.
const INHERIT: &str = r#"
import pathlib, sys, sysconfig
own = sysconfig.get_path("purelib", vars={"base": sys.argv[1]})
paths = dict.fromkeys(sysconfig.get_path(name) for name in ("purelib", "platlib"))
lines = [f"import site; site.addsitedir({path!r})\n" for path in paths]
pathlib.Path(own, "ml-exp-base.pth").write_text("".join(lines))
"#;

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

pub fn venv_cache_key(base_python: &str, py_version: &str, req_bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ml-exp-agent-venv.v2\0");
    hasher.update(base_python.as_bytes());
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
    let py_ver = probe_python_version(&base_python);
    let key = venv_cache_key(&base_python.to_string_lossy(), &py_ver, &req_bytes);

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
        let requirements = venvs_root.join(format!(".req-{key}-{}.txt", std::process::id()));
        fs::write(&requirements, &req_bytes).map_err(|e| {
            Error::Bootstrap(format!(
                "failed to stage requirements file '{rel_path}': {e}"
            ))
        })?;
        eprintln!("ML_EXPD_AGENT_VENV=BUILDING key={key} python={py_ver} file={rel_path}");
        let built =
            build_venv(&base_python, &current_path, &venv_dir, &requirements).and_then(|()| {
                fs::write(&ready_file, format!("{key}\n{py_ver}\n"))
                    .map_err(|e| format!("failed to write venv ready marker: {e}"))
            });
        let _ = fs::remove_file(&requirements);
        if let Err(msg) = built {
            let _ = fs::remove_dir_all(&venv_dir);
            return Err(Error::Bootstrap(msg));
        }
        eprintln!(
            "ML_EXPD_AGENT_VENV=READY key={key} elapsed_ms={}",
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

/// Build the environment at its final path, which the installer writes into every command.
/// The caller holds its lock, and nobody uses it without the ready marker.
fn build_venv(
    base_python: &Path,
    path_env: &str,
    venv: &Path,
    requirements: &Path,
) -> std::result::Result<(), String> {
    let _ = fs::remove_dir_all(venv);
    let run = |step: &str, command: &mut Command| -> std::result::Result<(), String> {
        let output = command
            .env("PATH", path_env)
            .output()
            .map_err(|e| format!("failed to spawn {step}: {e}"))?;
        if output.status.success() {
            return Ok(());
        }
        let said = summarize_output(&output.stderr, &output.stdout);
        Err(format!("{step} failed: {said}"))
    };
    if let Some(uv) = find_in_path("uv", path_env) {
        let options = ["venv", "--seed", "--system-site-packages", "--python"];
        let mut create = Command::new(uv);
        run("uv venv", create.args(options).arg(base_python).arg(venv))?;
    } else {
        let mut create = Command::new(base_python);
        run(
            "python -m venv",
            create
                .args(["-m", "venv", "--system-site-packages"])
                .arg(venv),
        )?;
    }
    let base = base_python.parent().and_then(Path::parent);
    if base.is_some_and(|base| base.join("pyvenv.cfg").is_file()) {
        let mut inherit = Command::new(base_python);
        run(
            "adding the packages of the runtime",
            inherit.args(["-c", INHERIT]).arg(venv),
        )?;
    }
    let mut install = Command::new(venv.join("bin/python"));
    run(
        "pip install",
        install
            .args(["-m", "pip", "install", "--disable-pip-version-check"])
            .args(["--no-input", "-r"])
            .arg(requirements),
    )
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

    fn python(program: &Path, arguments: &[&std::ffi::OsStr]) -> String {
        let output = Command::new(program).args(arguments).output().unwrap();
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{}: {said}", program.display());
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    #[test]
    fn an_installed_command_starts_and_sees_the_packages_of_a_venv_runtime() {
        let root = tempfile::tempdir().unwrap();
        // The runtime of the agent is a venv with a package that its interpreter lacks.
        let runtime = root.path().join("runtime");
        python(
            Path::new("/usr/bin/python3"),
            &["-m".as_ref(), "venv".as_ref(), runtime.as_ref()],
        );
        let base_python = runtime.join("bin/python3");
        let site = "import sysconfig; print(sysconfig.get_path('purelib'))";
        let site = python(&base_python, &["-c".as_ref(), site.as_ref()]);
        fs::write(
            Path::new(&site).join("only_here.py"),
            "VALUE = 'inherited'\n",
        )
        .unwrap();
        // The requirements add a package with a command.
        let wheel = root.path().join("tool-1.0-py3-none-any.whl");
        let pack = r#"
import sys, zipfile
files = {
    "tool.py": "import only_here\ndef main(): print(only_here.VALUE)\n",
    "tool-1.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: tool\nVersion: 1.0\n",
    "tool-1.0.dist-info/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    "tool-1.0.dist-info/entry_points.txt": "[console_scripts]\nrun-tool = tool:main\n",
}
with zipfile.ZipFile(sys.argv[1], "w") as wheel:
    record = "".join(f"{name},,\n" for name in files) + "tool-1.0.dist-info/RECORD,,\n"
    for name, text in [*files.items(), ("tool-1.0.dist-info/RECORD", record)]:
        wheel.writestr(name, text)
"#;
        python(
            &base_python,
            &["-c".as_ref(), pack.as_ref(), wheel.as_ref()],
        );
        let requirements = root.path().join("requirements.txt");
        fs::write(&requirements, format!("--no-index\n{}\n", wheel.display())).unwrap();
        let venv = root.path().join("venv");
        build_venv(&base_python, "/usr/bin:/bin", &venv, &requirements).unwrap();
        assert_eq!(python(&venv.join("bin/run-tool"), &[]), "inherited");
    }
}

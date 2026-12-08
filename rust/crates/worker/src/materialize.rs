//! Gateway-only OCI conversion. No API-host image layers, no scheduler calls.
use ml_exp_core::{cloud::materialize::Request, first_submission::native::Runtime, slurm::managed};
use ml_exp_io::{
    directory::{Directory, LockOptions},
    process::{self, Capture, Environment, Input},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    path::PathBuf,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub executor: String,
    pub apptainer: PathBuf,
    pub registry_auth_file: Option<PathBuf>,
    /// Optional local scratch directory for `APPTAINER_TMPDIR` (e.g. local ext4 `/tmp/ml-expd-apptainer`
    /// instead of a network/cluster filesystem holding final `.sif` images).
    #[serde(default)]
    pub tmpdir: Option<PathBuf>,
    /// Optional persistent directory for `APPTAINER_CACHEDIR` (content-addressed OCI blob cache;
    /// defaults to `<root>/.apptainer-cache` so base CUDA/PyTorch layers are never re-downloaded).
    #[serde(default)]
    pub cachedir: Option<PathBuf>,
    /// Optional extra arguments passed via `apptainer build --mksquashfs-args <value>`
    /// (e.g. `"-comp zstd -Xcompression-level 3"` for fast squashfs compression).
    #[serde(default)]
    pub mksquashfs_args: Option<String>,
    pub timeout_seconds: u64,
    pub min_free_bytes: u64,
}
struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    request: Request,
    runtime: Runtime,
}
fn invalid() -> std::io::Error {
    std::io::Error::other("native OCI conversion configuration, receipt or filesystem is invalid")
}
fn not_ready() -> std::io::Error {
    std::io::Error::other(
        "OCI_TO_SIF_NOT_READY: SIF receipt does not exist yet; run `ml-exp env materialize`",
    )
}
impl Config {
    fn validate(&self) -> std::io::Result<()> {
        if !ml_exp_core::managed::absolute(&self.root)
            || !ml_exp_core::managed::absolute(&self.apptainer)
            || self
                .tmpdir
                .as_ref()
                .is_some_and(|dir| !ml_exp_core::managed::absolute(dir))
            || self
                .cachedir
                .as_ref()
                .is_some_and(|dir| !ml_exp_core::managed::absolute(dir))
            || self.mksquashfs_args.as_deref().is_some_and(|s| {
                s.trim().is_empty() || s.len() > 256 || s.chars().any(char::is_control)
            })
            || !(60..=7200).contains(&self.timeout_seconds)
            || self.min_free_bytes == 0
        {
            return Err(invalid());
        }
        ml_exp_core::identity::validate_id(&self.executor)
            .map(|_| ())
            .map_err(|_| invalid())
    }
}
pub fn run(config: Config, mut request: Request) -> std::io::Result<serde_json::Value> {
    config.validate()?;
    request.validate().map_err(|_| invalid())?;
    if config.executor != request.executor {
        return Err(invalid());
    }
    let root = Directory::open(&config.root, false)?;
    if request.operation == "logs" {
        return read_logs(&root, &config, &request.runtime.runtime_id);
    }
    let _lock = root
        .lock(
            OsStr::new(".materializer.lock"),
            LockOptions {
                create: true,
                ..Default::default()
            },
        )
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::WouldBlock {
                std::io::Error::other(
                    "OCI_TO_SIF_IN_PROGRESS: another OCI-to-SIF conversion holds the gateway lock",
                )
            } else {
                err
            }
        })?;
    let name = OsStr::new(&request.runtime.runtime_id);
    let directory = if root.entry_exists(name)? {
        root.child(name, false)?
    } else {
        if request.operation == "get" {
            return Err(not_ready());
        }
        root.create_new_child(name)?
    };
    let build = request.operation == "build";
    request.operation = "get".into();
    let encoded = serde_json::to_vec(&request)?;
    if directory.entry_exists(OsStr::new("intent.json"))? {
        if directory.read_regular(OsStr::new("intent.json"), 65536)? != encoded {
            return Err(invalid());
        }
    } else {
        if !build || !directory.entry_names_limited(1)?.is_empty() {
            return Err(invalid());
        }
        directory.publish_new(OsStr::new("intent.json"), &encoded)?;
    }
    let image = directory.path().join("image.sif");
    if directory.entry_exists(OsStr::new("receipt.json"))? {
        let receipt: Receipt =
            serde_json::from_slice(&directory.read_regular(OsStr::new("receipt.json"), 65536)?)?;
        let mut file = directory.open_regular_read(OsStr::new("image.sif"))?;
        let (sha, _) = ml_exp_io::artifacts::hash(&mut file)?;
        if receipt.request != request
            || receipt.runtime.sif_sha256 != format!("sha256:{sha}")
            || receipt.runtime.sif_path != image.to_str().ok_or_else(invalid)?
        {
            return Err(invalid());
        }
        return Ok(serde_json::json!({"runtime":receipt.runtime}));
    }
    if !build {
        return Err(not_ready());
    }
    // Only this operation's unpublished temporary files can be replaced.
    if directory.entry_exists(OsStr::new("image.partial.sif"))? {
        directory.remove_staged_regular(OsStr::new("image.partial.sif"))?;
    }
    if let Ok(entries) = std::fs::read_dir(directory.path()) {
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if (name_str.starts_with("build-temp-") || name_str.starts_with("bundle-temp-"))
                && entry.file_type().is_ok_and(|ft| ft.is_dir())
            {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
    if directory.entry_exists(OsStr::new("image.sif"))? {
        return Err(invalid());
    }
    let capacity = directory.capacity()?;
    if capacity.insufficient(config.min_free_bytes, 1024) {
        return Err(std::io::Error::other("BUILD_STORAGE_INSUFFICIENT"));
    }
    let (_tmp_guard, apptainer_tmpdir) = if let Some(base) = &config.tmpdir {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(base)?;
        let _ = std::fs::set_permissions(base, std::fs::Permissions::from_mode(0o700));
        let scratch = base.join(format!(
            "{}-{}",
            request.runtime.runtime_id,
            std::process::id()
        ));
        if scratch.exists() {
            let _ = std::fs::remove_dir_all(&scratch);
        }
        std::fs::create_dir(&scratch)?;
        std::fs::set_permissions(&scratch, std::fs::Permissions::from_mode(0o700))?;
        let rendered = scratch.to_string_lossy().into_owned();
        (Some(TempDirGuard(scratch)), rendered)
    } else {
        (None, directory.path().to_string_lossy().into_owned())
    };
    let cache_path = config
        .cachedir
        .clone()
        .unwrap_or_else(|| config.root.join(".apptainer-cache"));
    std::fs::create_dir_all(&cache_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&cache_path, std::fs::Permissions::from_mode(0o700));
    }
    let environment = BTreeMap::from([
        ("PATH".into(), "/usr/bin:/bin".into()),
        (
            "HOME".into(),
            directory.path().to_string_lossy().into_owned(),
        ),
        ("APPTAINER_TMPDIR".into(), apptainer_tmpdir),
        (
            "APPTAINER_CACHEDIR".into(),
            cache_path.to_string_lossy().into_owned(),
        ),
        ("APPTAINER_VERBOSE".into(), "true".into()),
    ]);
    let mut argv = vec![
        config.apptainer.to_str().ok_or_else(invalid)?.to_owned(),
        "build".into(),
    ];
    if let Some(ref mksq) = config.mksquashfs_args {
        argv.extend(["--mksquashfs-args".into(), mksq.clone()]);
    }
    if let Some(path) = config.registry_auth_file {
        let value = ml_exp_io::read_private(&path, 1024 * 1024, true)?;
        let _: serde_json::Value = serde_json::from_slice(&value)?;
        argv.extend([
            "--authfile".into(),
            path.to_str().ok_or_else(invalid)?.into(),
        ]);
    }
    argv.extend([
        directory
            .path()
            .join("image.partial.sif")
            .to_str()
            .ok_or_else(invalid)?
            .to_owned(),
        format!("docker://{}", request.runtime.image),
    ]);
    let log_path = directory.path().join("materialize.log");
    std::fs::write(&log_path, b"")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&log_path, std::fs::Permissions::from_mode(0o600));
    }
    let mut stdout_file = std::fs::OpenOptions::new().append(true).open(&log_path)?;
    let mut stderr_file = std::fs::OpenOptions::new().append(true).open(&log_path)?;
    let result = process::execute(process::Request {
        argv: &argv,
        cwd: &directory.path(),
        environment: Environment::Replace(&environment),
        stdin: Input::Null,
        stdout: Capture::File {
            file: &mut stdout_file,
            limit: 2 * 1024 * 1024,
        },
        stderr: Capture::File {
            file: &mut stderr_file,
            limit: 2 * 1024 * 1024,
        },
        deadline: Instant::now() + Duration::from_secs(config.timeout_seconds),
        termination_grace: Duration::from_secs(3),
        drain_grace: Duration::from_secs(3),
        cancelled: &AtomicBool::new(false),
    })?;
    drop(stdout_file);
    drop(stderr_file);
    if result.exit_code != Some(0)
        || result.timed_out
        || result.cancelled
        || result.failure.is_some()
    {
        let log_tail = tail_log_lines(&log_path, 4096, 20).join(" | ");
        return Err(std::io::Error::other(if log_tail.is_empty() {
            format!("OCI_TO_SIF_FAILED {}", result.diagnostic())
        } else {
            format!("OCI_TO_SIF_FAILED {} {}", result.diagnostic(), log_tail)
        }));
    }
    let file = directory.open_regular_read(OsStr::new("image.partial.sif"))?;
    let (sha, _) = ml_exp_io::artifacts::hash(&mut &file)?;
    // The destination is new, operation-owned and held under the exclusive
    // gateway lock. Atomic publication keeps unfinished SIFs out of receipts.
    directory.publish_regular_as(OsStr::new("image.partial.sif"), OsStr::new("image.sif"))?;
    let runtime = Runtime {
        runtime_id: request.runtime.runtime_id.clone(),
        source_id: request.runtime.source_id.clone(),
        image_id: request
            .runtime
            .image
            .rsplit_once('@')
            .ok_or_else(invalid)?
            .1
            .into(),
        sif_path: image.to_str().ok_or_else(invalid)?.into(),
        sif_sha256: format!("sha256:{sha}"),
        oci_image: request.runtime.image.clone(),
        source_dir: request.runtime.source_dir.clone(),
        worker: managed::Runtime {
            program: request.runtime.worker_path.clone(),
            // As on cloud backends: a bare command like `python3` needs a PATH to resolve.
            base_environment: BTreeMap::from([(
                "PATH".into(),
                "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into(),
            )]),
            runtime_environment: vec!["CUDA_VISIBLE_DEVICES".into(), "LD_LIBRARY_PATH".into()],
        },
        prebuilt: false,
        name: None,
    };
    runtime.worker.validate().map_err(|_| invalid())?;
    ml_exp_io::directory::seal_regular(&file, false)?;
    let receipt = Receipt { request, runtime };
    directory.publish_new(OsStr::new("receipt.json"), &serde_json::to_vec(&receipt)?)?;
    Ok(serde_json::json!({"runtime":receipt.runtime}))
}

fn tail_log_lines(path: &std::path::Path, max_bytes: usize, max_lines: usize) -> Vec<String> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        return Vec::new();
    };
    let start = len.saturating_sub(max_bytes as u64);
    if start > 0 && file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<String> = text
        .lines()
        .skip(usize::from(start > 0))
        .map(|line| experiment_redact::redact_line(line.trim_end_matches('\r')))
        .filter(|line| !line.trim().is_empty())
        .collect();
    if lines.len() > max_lines {
        lines.drain(..lines.len() - max_lines);
    }
    lines
}

fn bounded_dir_bytes(path: &std::path::Path, max_entries: usize) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    let mut seen = 0usize;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            seen += 1;
            if seen > max_entries {
                return total;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                total = total.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
            }
        }
    }
    total
}

fn read_logs(
    root: &Directory,
    config: &Config,
    runtime_id: &str,
) -> std::io::Result<serde_json::Value> {
    let lock_held = root
        .lock(
            OsStr::new(".materializer.lock"),
            LockOptions {
                create: false,
                ..Default::default()
            },
        )
        .err()
        .is_some_and(|e| e.kind() == std::io::ErrorKind::WouldBlock);
    let name = OsStr::new(runtime_id);
    if !root.entry_exists(name)? {
        return Ok(serde_json::json!({
            "runtime_id": runtime_id,
            "status": "NOT_STARTED",
            "ready": false,
            "lock_held": lock_held,
            "partial_bytes": 0,
            "lines": [],
        }));
    }
    let directory = root.child(name, false)?;
    let ready = directory.entry_exists(OsStr::new("receipt.json"))?;
    let partial_bytes = std::fs::metadata(directory.path().join("image.partial.sif"))
        .map(|m| m.len())
        .unwrap_or(0);
    let sif_bytes = std::fs::metadata(directory.path().join("image.sif"))
        .map(|m| m.len())
        .unwrap_or(0);
    let cache_path = config
        .cachedir
        .clone()
        .unwrap_or_else(|| config.root.join(".apptainer-cache"));
    let cache_bytes = if !ready && lock_held {
        bounded_dir_bytes(&cache_path, 4096)
    } else {
        0
    };
    let tmpdir_bytes = if !ready && lock_held {
        config
            .tmpdir
            .as_deref()
            .map(|base| bounded_dir_bytes(base, 4096))
            .unwrap_or(0)
    } else {
        0
    };
    let lines = tail_log_lines(&directory.path().join("materialize.log"), 65536, 200);
    let status = if ready {
        "READY"
    } else if lock_held {
        "EXECUTING"
    } else {
        "IDLE"
    };
    Ok(serde_json::json!({
        "runtime_id": runtime_id,
        "status": status,
        "ready": ready,
        "lock_held": lock_held,
        "partial_bytes": partial_bytes,
        "sif_bytes": sif_bytes,
        "cache_bytes": cache_bytes,
        "tmpdir_bytes": tmpdir_bytes,
        "lines": lines,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::PermissionsExt};
    #[test]
    fn conversion_reuses_exact_receipt_and_rejects_tampering_or_low_capacity() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("images");
        fs::create_dir(&root).unwrap();
        let binary = temp.path().join("apptainer");
        fs::write(
            &binary,
            b"#!/bin/sh\nif [ \"$2\" = --mksquashfs-args ]; then printf '%s' \"$3\" > mksq-argument; shift 2; fi\nif [ \"$2\" = --authfile ]; then printf '%s' \"$3\" > auth-argument; shift 2; fi\nprintf '%s' \"$APPTAINER_CACHEDIR\" > used-cachedir\nprintf 'native fake SIF' > \"$2\"\nprintf x >> calls\n",
        )
        .unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
        let config = |min_free_bytes| Config {
            root: root.clone(),
            executor: "slurm-test".into(),
            apptainer: binary.clone(),
            registry_auth_file: None,
            tmpdir: None,
            cachedir: None,
            mksquashfs_args: None,
            timeout_seconds: 60,
            min_free_bytes,
        };
        let request = |operation: &str, digit: &str| Request {
            operation: operation.into(),
            executor: "slurm-test".into(),
            runtime: ml_exp_core::cloud::run::Runtime {
                runtime_id: format!("runtime.{}", digit.repeat(64)),
                source_id: format!("source.{}", "a".repeat(64)),
                image: format!("registry.example/code@sha256:{}", "b".repeat(64)),
                source_dir: "/code".into(),
                worker_path: "/bin/ml-exp-worker-rs".into(),
                worker_sha256: format!("sha256:{}", "c".repeat(64)),
                prebuilt: false,
                name: None,
                default: false,
            },
        };
        assert!(run(config(1), request("get", "1")).is_err());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1); // exclusive lock only
        let first = run(config(1), request("build", "1")).unwrap();
        assert_eq!(first["runtime"]["source_dir"], "/code");
        assert_eq!(run(config(1), request("get", "1")).unwrap(), first);
        assert_eq!(run(config(1), request("build", "1")).unwrap(), first);
        let directory = root.join(format!("runtime.{}", "1".repeat(64)));
        assert_eq!(fs::read(directory.join("calls")).unwrap(), b"x");
        let image = directory.join("image.sif");
        fs::set_permissions(&image, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&image, b"corrupt").unwrap();
        assert!(run(config(1), request("get", "1")).is_err());
        assert!(run(config(1), request("build", "1")).is_err());
        assert_eq!(fs::read(&image).unwrap(), b"corrupt"); // no destructive repair
        let error = run(config(u64::MAX), request("build", "2")).unwrap_err();
        assert!(error.to_string().contains("BUILD_STORAGE_INSUFFICIENT"));
        assert!(
            !root
                .join(format!("runtime.{}/calls", "2".repeat(64)))
                .exists()
        );
        assert!(run(config(1), request("get", "2")).is_err());

        let auth = temp.path().join("private auth.json");
        fs::write(&auth, br#"{"auths":{}}"#).unwrap();
        fs::set_permissions(&auth, fs::Permissions::from_mode(0o600)).unwrap();
        let authenticated = Config {
            registry_auth_file: Some(auth.clone()),
            ..config(1)
        };
        run(authenticated, request("build", "3")).unwrap();
        assert_eq!(
            fs::read_to_string(root.join(format!("runtime.{}/auth-argument", "3".repeat(64))))
                .unwrap(),
            auth.to_str().unwrap()
        );

        fs::write(
            &binary,
            b"#!/bin/sh\nprintf 'denied password=private-canary' >&2\nexit 255\n",
        )
        .unwrap();
        let error = run(config(1), request("build", "4"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("OCI_TO_SIF_FAILED"));
        assert!(error.contains("255") && error.contains("denied"));
        assert!(!error.contains("private-canary"));
        assert!(
            !root
                .join(format!("runtime.{}/receipt.json", "4".repeat(64)))
                .exists()
        );
        let get_missing = run(config(1), request("get", "4")).unwrap_err().to_string();
        assert!(
            get_missing.contains("OCI_TO_SIF_NOT_READY"),
            "{get_missing}"
        );

        // Verify optional `tmpdir` routes APPTAINER_TMPDIR off the image root and cleans up scratch.
        let scratch_base = temp.path().join("local-scratch");
        let cache_base = temp.path().join("oci-cache");
        fs::write(
            &binary,
            b"#!/bin/sh\nif [ \"$2\" = --mksquashfs-args ]; then printf '%s' \"$3\" > used-mksq; shift 2; fi\nprintf '%s' \"$APPTAINER_TMPDIR\" > used-tmpdir\nprintf '%s' \"$APPTAINER_CACHEDIR\" > used-cachedir\nprintf 'native fake SIF' > \"$2\"\n",
        )
        .unwrap();
        let with_tmpdir = Config {
            tmpdir: Some(scratch_base.clone()),
            cachedir: Some(cache_base.clone()),
            mksquashfs_args: Some("-comp zstd -Xcompression-level 3".into()),
            ..config(1)
        };
        run(with_tmpdir, request("build", "5")).unwrap();
        let used = fs::read_to_string(root.join(format!("runtime.{}/used-tmpdir", "5".repeat(64))))
            .unwrap();
        assert!(used.starts_with(scratch_base.to_str().unwrap()), "{used}");
        assert!(
            !std::path::Path::new(&used).exists(),
            "per-runtime scratch dir must be cleaned up after build"
        );
        assert_eq!(
            fs::read_to_string(root.join(format!("runtime.{}/used-cachedir", "5".repeat(64))))
                .unwrap(),
            cache_base.to_str().unwrap()
        );
        assert_eq!(
            fs::read_to_string(root.join(format!("runtime.{}/used-mksq", "5".repeat(64)))).unwrap(),
            "-comp zstd -Xcompression-level 3"
        );

        // Verify lock-free `logs` operation returns redacted Apptainer output & status.
        fs::write(
            &binary,
            b"#!/bin/sh\necho 'INFO: Copying blob sha256:abc'\necho 'INFO: Creating SIF file...' >&2\nprintf 'native fake SIF' > \"$2\"\n",
        )
        .unwrap();
        let before = run(config(1), request("logs", "6")).unwrap();
        assert_eq!(before["status"], "NOT_STARTED");
        assert_eq!(before["ready"], false);
        run(config(1), request("build", "6")).unwrap();
        let after = run(config(1), request("logs", "6")).unwrap();
        assert_eq!(after["status"], "READY");
        assert_eq!(after["ready"], true);
        let lines = after["lines"].as_array().unwrap();
        assert!(
            lines
                .iter()
                .any(|l| l.as_str().is_some_and(|s| s.contains("Copying blob"))),
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|l| l.as_str().is_some_and(|s| s.contains("Creating SIF file"))),
            "{lines:?}"
        );
    }
}

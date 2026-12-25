//! Run the job, then deliver its evidence.
use super::*;
use crate::checkpoint_scanner::Scanner;

pub fn run_with_options(
    package: &Package,
    runtime: &BTreeMap<String, String>,
    cancelled: &AtomicBool,
    supervision: &managed::Supervision,
    detach_checkpoint_archive: Option<&dyn Fn() -> bool>,
) -> managed::Result<Observation> {
    prepare(package, runtime)?;
    let original = managed::inspect(&package.config)?;
    if original.phase == managed::Phase::Finished {
        let mut scanner = Scanner::after_restart(package.checkpoint_archive_final_only);
        if package.checkpoint_archive {
            crate::checkpoint_scanner::scan_final(package, &mut scanner);
        }
        if package.result_upload {
            collect_lightweight_results(package);
        }
        prune_transient_state_dirs(package);
        let delivered = crate::cloud_exchange::drain(package, cancelled).unwrap_or(false);
        if package.result_upload {
            report_deferred(crate::cloud_artifacts::publish(package));
        }
        if delivered && package.checkpoint_archive {
            crate::cloud_checkpoints::register_rest(package, &mut scanner, cancelled);
        }
        report_archive(crate::cloud_checkpoints::archive(package, cancelled));
        return Ok(original);
    }
    let stop = std::sync::atomic::AtomicBool::new(false);
    let wake = (std::sync::Mutex::new(()), std::sync::Condvar::new());
    let (result, scanner) = std::thread::scope(|scope| {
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
            .and_then(|_| managed::run_supervised(&package.config, cancelled, supervision));
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Ok(_guard) = wake.0.lock() {
            wake.1.notify_all();
        }
        // A copy that failed never changes what training did.
        let scanner = archiver.and_then(|archiver| {
            let scanner = archiver.join().ok();
            if scanner.is_none() {
                eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED; the copy beside training stopped");
            }
            scanner
        });
        if sender.join().is_err() {
            return (Err(managed::Error::Uncertain), scanner);
        }
        (result, scanner)
    });
    let mut scanner =
        scanner.unwrap_or_else(|| Scanner::after_restart(package.checkpoint_archive_final_only));
    // Final off-thread scan after training exits (whether normally or via SIGTERM)
    // so the latest checkpoint written right before exit is registered and flushed.
    if (package.checkpoint_archive || package.checkpoint_glob.is_some())
        && !matches!(result, Err(managed::Error::Cancelled))
    {
        crate::checkpoint_scanner::scan_final(package, &mut scanner);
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
    // The latest checkpoint went out with the end of the Run. Copy it before the others are
    // hashed: a preempted machine can go away meanwhile.
    if should_flush_checkpoints
        && delivered
        && detach_checkpoint_archive.is_none()
        && !scanner.is_complete()
    {
        report_archive(crate::cloud_checkpoints::archive(package, &flush_cancel));
    }
    if result.is_ok()
        && delivered
        && (package.checkpoint_archive || package.checkpoint_glob.is_some())
    {
        crate::cloud_checkpoints::register_rest(package, &mut scanner, &flush_cancel);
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

pub(super) fn seed_resume_state(package: &Package, cancelled: &AtomicBool) -> managed::Result<()> {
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
                || name == crate::checkpoint_scanner::UNREGISTERED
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

pub(super) fn remove_transient_tree(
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
pub(super) fn report_archive(archived: managed::Result<bool>) {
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
pub(super) fn report_deferred(published: managed::Result<()>) {
    if let Err(error) = published {
        eprintln!("ML_EXPD_RESULTS=DEFERRED; retained on backend storage: {error}");
    }
}

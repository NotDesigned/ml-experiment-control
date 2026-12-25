use clap::Parser;
use std::{
    ffi::OsString,
    process::ExitCode,
    sync::{Arc, atomic::AtomicBool},
};
#[derive(Parser)]
#[command(
    name = "ml-exp-worker-rs cloud-launch",
    about = "Start or inspect one cloud Attempt from its saved launch file"
)]
struct Args {
    /// Read launch metadata through the existing Attempt exchange.
    #[arg(long)]
    package_url: String,
    #[arg(long, hide = true)]
    package_token: Option<String>,
    /// Read the Attempt exchange token from this environment variable (never exposed in argv).
    #[arg(long, hide = true)]
    package_token_env: Option<String>,
    #[arg(long)]
    package_sha256: String,
    #[arg(long)]
    inspect: bool,
    /// Retry only retained metadata delivery; never start or initialize training.
    #[arg(long, conflicts_with = "inspect")]
    sync: bool,
    /// Detached background checkpoint archiver spawned after persistent Agent teardown.
    #[arg(long, hide = true, conflicts_with_all = ["inspect", "sync"])]
    archive_checkpoints_only: bool,
    /// Reverse-pull agent mode: skip rigid worker_sha256 self-bootstrap check and
    /// preserve SIGUSR1 graceful drain window while keeping full package SHA256 verification.
    #[arg(long, hide = true)]
    agent_mode: bool,
}
pub(crate) fn main_from(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    let args = match Args::try_parse_from(args) {
        Ok(a) => a,
        Err(e)
            if matches!(
                e.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            let _ = e.print();
            return ExitCode::SUCCESS;
        }
        Err(_) => {
            eprintln!("invalid cloud worker arguments");
            return ExitCode::from(2);
        }
    };
    let package_token = match (&args.package_token, &args.package_token_env) {
        (Some(t), _) => t.clone(),
        (None, Some(var)) => {
            let Ok(val) = std::env::var(var) else {
                eprintln!("missing package token environment variable: {var}");
                return ExitCode::from(2);
            };
            // SAFETY: single-threaded startup before spawning any worker threads.
            unsafe {
                std::env::remove_var(var);
            }
            val
        }
        (None, None) => {
            eprintln!("either --package-token or --package-token-env is required");
            return ExitCode::from(2);
        }
    };
    let work = || -> ml_exp_worker::managed::Result<_> {
        let bytes = ml_exp_worker::cloud::download_raw(
            &args.package_url,
            &package_token,
            &args.package_sha256,
        )?;
        if !args.agent_mode {
            // Before the package is decoded: a later server's may not decode in this worker.
            ml_exp_worker::cloud_bootstrap::enter(&bytes, &args.package_url, &package_token)?;
        }
        let package = ml_exp_worker::cloud::scoped(&args.package_url, &package_token, &bytes)?;
        if !args.agent_mode && ml_exp_worker::cloud_bootstrap::running()? != package.worker_sha256 {
            return Err(ml_exp_worker::managed::Error::Binding);
        }
        if args.inspect {
            return ml_exp_worker::managed::inspect(&package.config);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
            signal_hook::flag::register(signal, Arc::clone(&cancelled))
                .map_err(|_| ml_exp_worker::managed::Error::Configuration)?;
        }
        let supervision = if args.agent_mode {
            // The agent sends SIGUSR1 before its machine goes. Training runs in a group of
            // its own, so its supervisor passes the request on. No scheduler counts here.
            let drain = Arc::new(AtomicBool::new(false));
            signal_hook::flag::register(signal_hook::consts::SIGUSR1, Arc::clone(&drain))
                .map_err(|_| ml_exp_worker::managed::Error::Configuration)?;
            ml_exp_worker::managed::Supervision {
                drain: Some(drain),
                job_started: None,
            }
        } else {
            ml_exp_worker::managed::Supervision::scheduled()
        };
        if args.archive_checkpoints_only {
            if package.checkpoint_archive {
                match ml_exp_worker::cloud_checkpoints::archive_serialized(&package, &cancelled) {
                    Ok(true) => {}
                    Ok(false) => eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=INCOMPLETE"),
                    Err(error) => eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED {error}"),
                }
            }
            return ml_exp_worker::managed::inspect(&package.config);
        }
        if args.sync {
            if !package.config.attempt_root.exists() {
                if package.checkpoint_archive {
                    let _ = ml_exp_worker::cloud_checkpoints::report_synced(&package);
                }
                eprintln!("ML_EXPD_SYNC=NO_ATTEMPT_DIRECTORY");
                return Ok(ml_exp_core::managed::evidence::Observation {
                    contract: ml_exp_core::managed::evidence::CONTRACT.into(),
                    identity: package.manifest.identity.clone(),
                    manifest_sha256: package
                        .config
                        .binding()
                        .map_err(|_| ml_exp_worker::managed::Error::Binding)?
                        .sha256,
                    phase: ml_exp_worker::managed::Phase::Prepared,
                    safe_to_retry: false,
                    receipt: None,
                    runtime_environment_sha256: None,
                    state_bytes: Some(0),
                    state_files: Some(0),
                    fs_avail_bytes: None,
                    fs_total_bytes: None,
                });
            }
            let mut scanner = ml_exp_worker::checkpoint_scanner::Scanner::after_restart(
                package.checkpoint_archive_final_only,
            );
            if package.checkpoint_archive {
                ml_exp_worker::checkpoint_scanner::scan_final(&package, &mut scanner);
            }
            let drained = ml_exp_worker::cloud_exchange::drain(&package, &cancelled)?;
            // A preempted worker's registered checkpoints are copied here too: the drain
            // above has registered its last ready generation, if it had one.
            if package.checkpoint_archive {
                ml_exp_worker::cloud_checkpoints::register_rest(&package, &mut scanner, &cancelled);
                match ml_exp_worker::cloud_checkpoints::archive(&package, &cancelled) {
                    Ok(true) => {}
                    Ok(false) => eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=INCOMPLETE"),
                    Err(error) => eprintln!("ML_EXPD_CHECKPOINT_ARCHIVE=DEFERRED {error}"),
                }
            }
            if !drained {
                // A worker that never reported its end, as after a preemption, sends no
                // more. This sync succeeds only when a packet built from storage as it
                // is now was acknowledged and every registered checkpoint has a verified
                // copy; a purge of an unfinished Attempt requires such a sync.
                let observed = ml_exp_worker::managed::sample(&package.config)?;
                if package.checkpoint_archive
                    && observed.phase != ml_exp_worker::managed::Phase::Finished
                    && ml_exp_worker::cloud_exchange::deliver_current(&package, &cancelled)?
                    && ml_exp_worker::cloud_checkpoints::archive(&package, &cancelled)?
                    && ml_exp_worker::cloud_checkpoints::report_synced(&package)?
                {
                    ml_exp_worker::cloud::collect_lightweight_results(&package);
                    if let Err(err) = ml_exp_worker::cloud_artifacts::publish_for_sync(&package) {
                        eprintln!("ML_EXPD_RESULTS=DEFERRED; retained on backend storage: {err}");
                    }
                    ml_exp_worker::cloud::prune_transient_state_dirs(&package);
                    eprintln!("ML_EXPD_SYNC=UNFINISHED_WORKER_DELIVERED");
                    return Ok(observed);
                }
                return Err(ml_exp_worker::managed::Error::Uncertain);
            }
            ml_exp_worker::cloud::collect_lightweight_results(&package);
            ml_exp_worker::cloud_artifacts::publish(&package)?;
            ml_exp_worker::cloud::prune_transient_state_dirs(&package);
            return ml_exp_worker::managed::sample(&package.config);
        }
        let mut runtime: std::collections::BTreeMap<String, String> = package
            .config
            .runtime_environment
            .iter()
            .filter_map(|name| std::env::var(name).ok().map(|v| (name.clone(), v)))
            .collect();
        if args.agent_mode {
            ml_exp_worker::agent_venv::prepare_delta_venv(&package, &mut runtime, &cancelled)?;
        }
        let persistent_agent = args.agent_mode
            && std::env::var_os("ML_EXP_AGENT_EPHEMERAL").as_deref()
                != Some(std::ffi::OsStr::new("1"));
        let detach_archiver = || -> bool {
            spawn_detached_checkpoint_archiver(
                &package.config.attempt_root,
                &args.package_url,
                &package_token,
                &args.package_sha256,
            )
        };
        ml_exp_worker::cloud::run_with_options(
            &package,
            &runtime,
            &cancelled,
            &supervision,
            persistent_agent.then_some(&detach_archiver as &dyn Fn() -> bool),
        )
    };
    match work() {
        Ok(receipt) => {
            println!(
                "ML_EXPD_CLOUD_WORKER={}",
                serde_json::to_string(&receipt).expect("worker receipt")
            );
            if args.sync || args.archive_checkpoints_only || receipt.succeeded() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        // An inspection or a collector is not the launch, so neither reports one.
        Err(error) if args.inspect || args.sync || args.archive_checkpoints_only => {
            failed(&error, |_| None)
        }
        Err(error) => failed(&error, |text| {
            ml_exp_worker::cloud_startup::report(&args.package_url, &package_token, text)
        }),
    }
}
/// The exit status is the launch's own, whatever became of its report.
fn failed(
    error: &ml_exp_worker::managed::Error,
    report: impl FnOnce(&str) -> Option<ml_exp_worker::cloud_startup::Delivery>,
) -> ExitCode {
    eprintln!("cloud launch failed: {error}");
    if let Some(delivery) = report(&error.to_string()) {
        eprintln!("ML_EXPD_STARTUP_FAILURE_REPORT={delivery}");
    }
    ExitCode::FAILURE
}

fn spawn_detached_checkpoint_archiver(
    attempt_root: &std::path::Path,
    package_url: &str,
    package_token: &str,
    package_sha256: &str,
) -> bool {
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};
    const TOKEN_ENV: &str = "ML_EXP_PACKAGE_TOKEN";
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    let log_path = attempt_root.join("checkpoint-archive.log");
    let Ok(out_file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    else {
        return false;
    };
    let Ok(err_file) = out_file.try_clone() else {
        return false;
    };
    let mut cmd = Command::new(exe);
    cmd.args([
        "cloud-launch",
        "--agent-mode",
        "--archive-checkpoints-only",
        "--package-url",
        package_url,
        "--package-token-env",
        TOKEN_ENV,
        "--package-sha256",
        package_sha256,
    ]);
    cmd.env(TOKEN_ENV, package_token);
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::from(out_file));
    cmd.stderr(Stdio::from(err_file));
    // SAFETY: `setsid()` is async-signal-safe and detaches the background archiver
    // from `cloud-launch`'s process group so GPU lease teardown completes immediately.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    match cmd.spawn() {
        Ok(child) => {
            eprintln!(
                "ML_EXPD_CHECKPOINT_ARCHIVE=DETACHED pid={} log={}",
                child.id(),
                log_path.display()
            );
            true
        }
        Err(err) => {
            eprintln!(
                "ML_EXPD_CHECKPOINT_ARCHIVE=DETACH_FAILED ({err}); falling back to inline upload"
            );
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_exp_worker::{cloud_startup::Delivery, managed::Error};

    #[test]
    fn a_failed_launch_reports_its_error_and_still_fails() {
        for delivery in [Some(Delivery::Recorded), Some(Delivery::Failed(None)), None] {
            let mut sent = Vec::new();
            let status = failed(
                &Error::Storage {
                    at: "crates/worker/src/cloud.rs:123",
                    cause: "PermissionDenied".into(),
                },
                |text| {
                    sent.push(text.to_owned());
                    delivery
                },
            );
            assert_eq!(status, ExitCode::FAILURE);
            assert_eq!(
                sent,
                [
                    "managed launch storage failed at crates/worker/src/cloud.rs:123: PermissionDenied"
                ]
            );
        }
    }
}

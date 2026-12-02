//! Scheduler CLI shim built into `ml-exp-worker-rs` for bare-metal Docker+Ascend hosts.
//!
//! When `slurm-helper` runs with a `"baremetal"` driver block in its private config,
//! it sets `ML_EXPD_BAREMETAL_CONFIG` in the clean child environment and points
//! `sbatch_program`, `sacct_program`, `squeue_program`, and `scancel_program` at
//! `ml-exp-worker-rs` itself. This avoids external shell shims and preserves the
//! sealed no-replay `ledger.rs` untouched.
#![forbid(unsafe_code)]

use ml_exp_worker::baremetal::{self, DriverConfig};
use serde::Deserialize;
use std::{
    ffi::OsString,
    io::{self, Read},
    path::Path,
    process::ExitCode,
    sync::{Arc, atomic::AtomicBool},
};

#[derive(Deserialize)]
struct HelperWrapper {
    baremetal: Option<DriverConfig>,
}

fn load_driver(path: &Path) -> io::Result<DriverConfig> {
    if !path.is_absolute() {
        return Err(io::Error::other("baremetal config path must be absolute"));
    }
    let bytes = ml_exp_io::read_private(path, 128 * 1024, true)?;
    let wrapper: HelperWrapper =
        serde_json::from_slice(&bytes).map_err(|_| io::Error::other("invalid baremetal config"))?;
    let cfg = wrapper
        .baremetal
        .ok_or_else(|| io::Error::other("missing baremetal section"))?;
    cfg.validate()?;
    Ok(cfg)
}

fn cancelled() -> io::Result<Arc<AtomicBool>> {
    let flag = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        signal_hook::flag::register(signal, Arc::clone(&flag))?;
    }
    Ok(flag)
}

/// If `ML_EXPD_BAREMETAL_CONFIG` is set and argv matches one of the four fixed
/// scheduler invocations issued by `slurm::Helper`, handle it and return `Some(ExitCode)`.
pub(crate) fn maybe_dispatch(args: &[OsString]) -> Option<ExitCode> {
    let config_path = std::env::var_os(baremetal::ENV_CONFIG_PATH)?;
    let str_args: Vec<&str> = args.iter().filter_map(|a| a.to_str()).collect();
    if str_args.len() != args.len() || str_args.is_empty() {
        return Some(ExitCode::FAILURE);
    }
    let result = (|| -> io::Result<()> {
        let cfg = load_driver(Path::new(&config_path))?;
        let flag = cancelled()?;
        // 1. sbatch: --parsable --job-name=... --comment=... (plan JSON on stdin)
        if str_args.first() == Some(&"--parsable") {
            let mut job_name = None;
            let mut comment = None;
            for arg in &str_args[1..] {
                if let Some(v) = arg.strip_prefix("--job-name=") {
                    job_name = Some(v);
                } else if let Some(v) = arg.strip_prefix("--comment=") {
                    comment = Some(v);
                }
            }
            let job_name =
                job_name.ok_or_else(|| io::Error::other("missing --job-name for baremetal"))?;
            let comment =
                comment.ok_or_else(|| io::Error::other("missing --comment for baremetal"))?;
            let mut plan_bytes = Vec::new();
            io::stdin()
                .take(ml_exp_core::slurm::helper::MAX_METADATA_BYTES as u64 + 1)
                .read_to_end(&mut plan_bytes)?;
            let job_id = baremetal::submit(&cfg, job_name, comment, &plan_bytes, &flag)?;
            println!("{job_id}");
            return Ok(());
        }
        // 2. sacct: -j <id> -X -n -P -o ...
        if str_args.first() == Some(&"-j") && str_args.len() >= 3 && str_args.contains(&"-X") {
            let out = baremetal::observe_sacct(&cfg, str_args[1], &flag)?;
            print!("{out}");
            return Ok(());
        }
        // 3. squeue: -j <id> -h -o ...
        if str_args.first() == Some(&"-j") && str_args.len() >= 3 && str_args.contains(&"-h") {
            let out = baremetal::observe_squeue(&cfg, str_args[1], &flag)?;
            print!("{out}");
            return Ok(());
        }
        // 4. scancel: <job_id>
        if str_args.len() == 1 && str_args[0].bytes().all(|b| b.is_ascii_digit()) {
            baremetal::cancel(&cfg, str_args[0], &flag)?;
            return Ok(());
        }
        Err(io::Error::other("unrecognized baremetal scheduler argv"))
    })();

    Some(match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("baremetal scheduler error: {err}");
            ExitCode::FAILURE
        }
    })
}

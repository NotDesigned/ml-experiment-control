//! Trusted local shell for the native Slurm helper, separate from RPC data.
#![forbid(unsafe_code)]
use clap::{ArgGroup, Parser, error::ErrorKind};
use ml_exp_core::slurm::helper::{self, Target};
use ml_exp_io::framing;
use ml_exp_worker::slurm::{Helper, HelperConfig, SchedulerTools};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    io,
    path::PathBuf,
    process::ExitCode,
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, Instant},
};

#[derive(Parser)]
#[command(name="ml-exp-worker-rs slurm-helper",about="Scoped native Slurm/baremetal metadata helper; explicit initialization is separate from RPC",group(ArgGroup::new("mode").required(true).args(["stdio","artifact_stream","initialize","capacity"]).multiple(false)))]
struct Args {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    stdio: bool,
    #[arg(long)]
    artifact_stream: bool,
    #[arg(long)]
    initialize: bool,
    #[arg(long)]
    capacity: bool,
}
// Deliberately no Debug: environment can contain operator credentials. This
// document is never deserialized from a request frame and never printed.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    root: PathBuf,
    #[serde(default)]
    shared_run_root: Option<PathBuf>,
    target: Target,
    sbatch_program: PathBuf,
    environment: BTreeMap<String, String>,
    lock_timeout_seconds: u64,
    execution_timeout_seconds: u64,
    stdio_timeout_seconds: u64,
    #[serde(default)]
    scheduler: Option<SchedulerTools>,
    #[serde(default)]
    data_preparer: Option<PathBuf>,
    #[serde(default)]
    baremetal: Option<ml_exp_worker::baremetal::DriverConfig>,
}
impl Config {
    fn load(path: &std::path::Path) -> io::Result<Self> {
        if !path.is_absolute() {
            return Err(io::Error::other("invalid helper configuration"));
        }
        let bytes = ml_exp_io::read_private(path, 128 * 1024, true)?;
        let value: Self = serde_json::from_slice(&bytes)
            .map_err(|_| io::Error::other("invalid helper configuration"))?;
        if !(1..=30).contains(&value.stdio_timeout_seconds) {
            return Err(io::Error::other("invalid helper stdio deadline"));
        }
        Ok(value)
    }
    fn helper(
        mut self,
        config_path: &std::path::Path,
    ) -> (
        HelperConfig,
        Duration,
        Option<ml_exp_worker::baremetal::DriverConfig>,
    ) {
        if self.baremetal.is_some() {
            self.environment.insert(
                ml_exp_worker::baremetal::ENV_CONFIG_PATH.into(),
                config_path.display().to_string(),
            );
        }
        (
            HelperConfig {
                root: self.root,
                shared_run_root: self.shared_run_root,
                target: self.target,
                sbatch_program: self.sbatch_program,
                environment: self.environment,
                lock_timeout: Duration::from_secs(self.lock_timeout_seconds),
                execution_timeout: Duration::from_secs(self.execution_timeout_seconds),
                scheduler: self.scheduler,
                data_preparer: self.data_preparer,
            },
            Duration::from_secs(self.stdio_timeout_seconds),
            self.baremetal,
        )
    }
}
fn cancelled() -> io::Result<Arc<AtomicBool>> {
    let flag = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        signal_hook::flag::register(signal, Arc::clone(&flag))?;
    }
    Ok(flag)
}
fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let (config, timeout, baremetal) = Config::load(&args.config)?.helper(&args.config);
    config.validate()?;
    if let Some(driver) = &baremetal {
        driver.validate()?;
    }
    if args.initialize {
        Helper::initialize(config)?;
        if let Some(driver) = &baremetal {
            ml_exp_worker::baremetal::initialize(driver)?;
        }
        return Ok(());
    }
    let cancelled = cancelled()?;
    if args.capacity {
        let driver = baremetal
            .as_ref()
            .ok_or_else(|| io::Error::other("capacity requires baremetal driver configuration"))?;
        let doc = ml_exp_worker::baremetal::capacity(driver, &cancelled)?;
        println!("{}", serde_json::to_string(&doc)?);
        return Ok(());
    }
    let frame = framing::read_frame(
        std::io::stdin(),
        helper::MAX_METADATA_BYTES,
        Instant::now() + timeout,
        &cancelled,
    )?;
    let request = helper::decode_request(&frame)?;
    let helper_root = config.root.clone();
    let helper = Helper::open(config)?;
    if args.artifact_stream {
        let (reply, file) = helper.artifact_download(&request, &cancelled)?;
        let helper::ReplyOutcome::Artifacts { publication: state } = &reply.outcome else {
            return Err(io::Error::other("invalid artifact stream").into());
        };
        let frame = helper::encode_reply(&reply)?;
        framing::write_frame(
            std::io::stdout(),
            &frame,
            helper::MAX_METADATA_BYTES,
            Instant::now() + timeout,
            &cancelled,
        )?;
        framing::copy_payload(
            file,
            std::io::stdout(),
            state.bundle.archive.bytes,
            Instant::now() + Duration::from_secs(3600),
            &cancelled,
        )?;
        return Ok(());
    }
    let reply = if request.operation() == helper::OperationTag::Submit {
        if let Some(driver) = &baremetal {
            if let Err(code) = ml_exp_worker::baremetal::preflight_submit(
                driver,
                &helper_root,
                &request,
                &cancelled,
            ) {
                helper::Reply::for_request(&request, helper::ReplyOutcome::Rejected { code })?
            } else {
                helper.handle(&request, &cancelled)?
            }
        } else {
            helper.handle(&request, &cancelled)?
        }
    } else {
        helper.handle(&request, &cancelled)?
    };
    let frame = helper::encode_reply(&reply)?;
    framing::write_frame(
        std::io::stdout(),
        &frame,
        helper::MAX_METADATA_BYTES,
        Instant::now() + timeout,
        &cancelled,
    )?;
    Ok(())
}
pub(crate) fn main_from(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    let args = match Args::try_parse_from(args) {
        Ok(args) => args,
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) =>
        {
            let _ = error.print();
            return ExitCode::SUCCESS;
        }
        Err(_) => {
            eprintln!("invalid native Slurm helper arguments");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => {
            eprintln!("native Slurm helper failed; state may be uncertain; no retry attempted");
            ExitCode::FAILURE
        }
    }
}

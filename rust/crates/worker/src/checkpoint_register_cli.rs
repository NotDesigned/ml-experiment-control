//! `ml-exp-worker-rs checkpoint-register` — synchronous or non-blocking (`--async`)
//! checkpoint registration under `$STATE_DIR`.
use clap::Parser;
use ml_exp_worker::checkpoint_scanner::{self, RegisterRequest};
use std::{ffi::OsString, path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    name = "ml-exp-worker-rs checkpoint-register",
    about = "Register a checkpoint under $STATE_DIR (use --async to hash and archive off the training thread)"
)]
struct Args {
    /// Training step number associated with this checkpoint.
    #[arg(long)]
    step: u64,
    /// Relative path(s) under $STATE_DIR (file or directory), e.g. work/train/checkpoints/step_0010000.pt.
    #[arg(long = "path", required = true)]
    paths: Vec<String>,
    /// Override $STATE_DIR (defaults to the STATE_DIR environment variable).
    #[arg(long)]
    state_dir: Option<PathBuf>,
    /// Queue registration for the worker sidecar thread and exit immediately (< 1 ms, no main-thread hashing).
    #[arg(long = "async")]
    async_mode: bool,
    /// Skip automatic inclusion of sibling small metadata files (latest.txt, config.yaml, metrics.jsonl).
    #[arg(long)]
    no_companions: bool,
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
        Err(e) => {
            let _ = e.print();
            return ExitCode::from(2);
        }
    };
    let state_dir = match args.state_dir {
        Some(dir) => dir,
        None => match std::env::var_os("STATE_DIR") {
            Some(val) if !val.is_empty() => PathBuf::from(val),
            _ => {
                eprintln!("checkpoint-register requires --state-dir or STATE_DIR");
                return ExitCode::from(2);
            }
        },
    };
    let request = RegisterRequest {
        step: args.step,
        paths: args.paths,
        include_companions: !args.no_companions,
    };
    if args.async_mode {
        match checkpoint_scanner::enqueue_async(&state_dir, &request) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("checkpoint-register --async failed: {err}");
                ExitCode::FAILURE
            }
        }
    } else {
        let mut scanner = checkpoint_scanner::Scanner::new(std::time::Duration::ZERO);
        if let Err(err) = checkpoint_scanner::enqueue_async(&state_dir, &request) {
            eprintln!("checkpoint-register failed: {err}");
            return ExitCode::FAILURE;
        }
        if scanner.poll(&state_dir, None, false) {
            // The marker stands for the request from here on.
            scanner.free(|| ml_exp_worker::cloud_exchange::Marker::Sent);
            ExitCode::SUCCESS
        } else {
            eprintln!("checkpoint-register could not verify the specified checkpoint files");
            ExitCode::FAILURE
        }
    }
}

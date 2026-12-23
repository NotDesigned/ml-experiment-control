use clap::Parser;
use std::{path::PathBuf, process::ExitCode, sync::Arc, time::Duration};
#[cfg(unix)]
mod agent_cli;
#[cfg(unix)]
mod baremetal_cli;
#[cfg(unix)]
mod checkpoint_register_cli;
#[cfg(unix)]
mod cli;
#[cfg(unix)]
mod cloud_cli;
#[cfg(unix)]
mod code_cli;
#[cfg(unix)]
mod data_cli;
#[cfg(unix)]
mod data_copy_cli;
#[cfg(unix)]
mod import_cli;
#[cfg(unix)]
mod maintenance_cli;
#[cfg(unix)]
mod managed_cli;
#[cfg(unix)]
mod materialize_cli;
#[cfg(unix)]
mod preparation_cli;

#[derive(Parser)]
#[command(
    name = "ml-exp-worker-rs",
    version,
    about = "ML-Expd worker: runs one local process, or a managed, Slurm or cloud subcommand",
    after_help = "Slurm metadata: ml-exp-worker-rs slurm-helper --config /absolute/private.json --stdio\nExplicit bootstrap: replace --stdio with --initialize. See slurm-helper --help.\nSealed local worker: ml-exp-worker-rs managed-launch --config /absolute/private.json [--initialize|--inspect]"
)]
struct Args {
    #[arg(long)]
    workdir: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
    #[arg(last = true, required = true)]
    command: Vec<String>,
}

fn run(args: Args) -> std::io::Result<ml_exp_worker::Execution> {
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    #[cfg(unix)]
    {
        for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
            signal_hook::flag::register(signal, Arc::clone(&cancelled))?;
        }
    }
    ml_exp_worker::execute_with_cancel(
        &args.workdir,
        &args.output,
        &args.command,
        Duration::from_secs(args.timeout_seconds),
        &cancelled,
    )
}

// SSH closes stdin after sending the request. Flush a single JSON whitespace
// byte on stdout so a lost reader is detected even during a blocking PUT.
#[cfg(unix)]
fn check_reply(output: &mut impl std::io::Write) -> std::io::Result<()> {
    output.write_all(b" ")?;
    output.flush()
}

#[cfg(unix)]
fn monitor_upload(
    mut output: impl std::io::Write,
    done: std::sync::mpsc::Receiver<()>,
    interval: Duration,
) -> std::io::Result<()> {
    while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = done.recv_timeout(interval) {
        check_reply(&mut output)?;
    }
    Ok(())
}

#[cfg(unix)]
fn watch_upload() -> std::io::Result<std::sync::mpsc::Sender<()>> {
    let mut output = std::io::stdout();
    check_reply(&mut output)?;
    let (guard, done) = std::sync::mpsc::channel();
    std::thread::Builder::new().spawn(move || {
        // Hold the lock until the upload guard drops. The reply writer then
        // acquires it without any heartbeat interleaving with the JSON.
        let result = monitor_upload(output.lock(), done, Duration::from_secs(1));
        if result.is_err() {
            // This binary invocation owns just one upload. Exit releases its
            // open checkpoint even if the file has already been unlinked.
            std::process::exit(1);
        }
    })?;
    Ok(guard)
}

#[cfg(all(test, unix))]
#[test]
fn upload_watch_accepts_request_eof_but_rejects_a_lost_reply_peer() {
    use std::{net::Shutdown, os::unix::net::UnixStream, sync::mpsc};
    let (mut output, mut peer) = UnixStream::pair().unwrap();
    peer.shutdown(Shutdown::Write).unwrap();
    check_reply(&mut output).unwrap();
    let (guard, done) = mpsc::channel();
    drop(guard);
    monitor_upload(&output, done, Duration::ZERO).unwrap();

    use std::io::{Read, Write};
    let reply = ml_exp_core::slurm::staging::SyncResult::Uploaded {
        part_crc64: vec![42],
        file_sha256: vec!["a".repeat(64)],
    };
    let json = serde_json::to_vec(&reply).unwrap();
    output.write_all(&json).unwrap();
    let mut received = vec![0; json.len() + 1];
    peer.set_nonblocking(true).unwrap();
    peer.read_exact(&mut received).unwrap();
    assert!(matches!(
        serde_json::from_slice(&received),
        Ok(ml_exp_core::slurm::staging::SyncResult::Uploaded { .. })
    ));

    drop(peer);
    assert_eq!(
        check_reply(&mut output).unwrap_err().kind(),
        std::io::ErrorKind::BrokenPipe
    );
    let (_active, done) = mpsc::channel();
    assert_eq!(
        monitor_upload(output, done, Duration::ZERO)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::BrokenPipe
    );
}

fn main() -> ExitCode {
    #[cfg(unix)]
    {
        let mut arguments = std::env::args_os();
        let binary = arguments.next().expect("binary argv");
        let rest: Vec<std::ffi::OsString> = arguments.collect();
        if let Some(code) = baremetal_cli::maybe_dispatch(&rest) {
            return code;
        }
        let mut arguments = rest.into_iter();
        match arguments
            .next()
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
        {
            Some(ml_exp_core::slurm::staging::CHECKPOINT_SYNC) => {
                if arguments.next().is_none()
                    && ml_exp_worker::cloud_checkpoints::sync_slurm_guarded(
                        std::io::stdin().lock(),
                        std::io::stdout(),
                        watch_upload,
                    )
                    .is_ok()
                {
                    return ExitCode::SUCCESS;
                }
                eprintln!("Slurm checkpoint scan or upload failed");
                return ExitCode::FAILURE;
            }
            Some(ml_exp_core::slurm::staging::RECEIVE) => {
                if arguments.next().is_none()
                    && ml_exp_worker::cloud_checkpoints::receive_slurm(std::io::stdin().lock())
                        .is_ok()
                {
                    println!("{}", ml_exp_core::slurm::staging::RESTORED);
                    return ExitCode::SUCCESS;
                }
                eprintln!("Slurm checkpoint download or verification failed");
                return ExitCode::FAILURE;
            }
            Some("agent") => {
                return agent_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("update" | "upgrade") => {
                return agent_cli::run_update_from(std::iter::once(binary).chain(arguments));
            }
            Some("data-copy") => {
                return data_copy_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("script-prepare") => {
                return preparation_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            // What this build can do, as the exact bytes a server finds in its file.
            Some("capabilities") => {
                println!("{}", ml_exp_core::checkpoints::archive::WORKER_CAPABILITY);
                return ExitCode::SUCCESS;
            }
            Some("storage-maintain") => {
                return maintenance_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("image-materialize") => {
                return materialize_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("cloud-launch") => {
                return cloud_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("checkpoint-register") => {
                return checkpoint_register_cli::main_from(
                    std::iter::once(binary).chain(arguments),
                );
            }
            Some("data-import") => {
                return import_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            // Code delivered to a Slurm cluster's shared storage, by the server.
            Some("code-receive") => {
                return code_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("data-helper") => {
                return data_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("slurm-helper") => {
                return cli::main_from(std::iter::once(binary).chain(arguments));
            }
            Some("managed-launch") => {
                return managed_cli::main_from(std::iter::once(binary).chain(arguments));
            }
            _ => {}
        }
    }
    match run(Args::parse()) {
        Ok(result) => {
            println!(
                "{}",
                serde_json::to_string(&result).expect("execution is JSON")
            );
            if result.succeeded() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(_) => {
            eprintln!("native execution setup or receipt publication failed; no retry attempted");
            ExitCode::FAILURE
        }
    }
}

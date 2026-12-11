use clap::Parser;
use ml_exp_core::datasets::SharedDataset;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    path::PathBuf,
    process::ExitCode,
};

#[derive(Parser)]
#[command(
    name = "ml-exp-worker-rs agent",
    about = "Connect this GPU host (Google Colab, local multi-GPU box, or spot VM) to ml-exp over outbound HTTPS"
)]
struct Args {
    /// Control-plane HTTPS URL (or ML_EXP_SERVER env var).
    #[arg(long, env = "ML_EXP_SERVER")]
    server: String,
    /// Executor ID to join, or `auto` for exact/prefix token resolution.
    #[arg(long, default_value = "auto")]
    executor: String,
    /// Environment variable holding the scoped `ml_exp_agt_...` token.
    #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
    token_env: String,
    /// Optional private file (0600) holding the scoped `ml_exp_agt_...` token.
    #[arg(long)]
    token_file: Option<PathBuf>,
    /// Canonical local workspace root (created 0700; defaults to /content/ml-exp on Colab).
    #[arg(long)]
    work_root: Option<PathBuf>,
    /// Mark this host as ephemeral (enables OSS checkpoint archiving & local disk GC).
    #[arg(long, conflicts_with = "persistent")]
    ephemeral: bool,
    /// Mark this host as persistent (disables ephemeral attempt GC).
    #[arg(long, conflicts_with = "ephemeral")]
    persistent: bool,
    /// Max concurrent jobs on this agent (defaults to detected GPU count, min 1).
    #[arg(long)]
    max_concurrent_jobs: Option<u32>,
    /// Comma-separated GPU indices this agent is permitted to lease (e.g. `0,1`).
    #[arg(long)]
    allow_gpus: Option<String>,
    /// Refuse to connect unless detected GPU/TPU name matches this case-insensitive substring (e.g. `A100` or `v5e1`).
    #[arg(long)]
    require_gpu_model: Option<String>,
    /// Explicit TPU model hint (e.g. `v5e1`, `v6e1`) when auto-provisioned on a Google Colab TPU VM.
    #[arg(long, env = "ML_EXP_AGENT_TPU_MODEL")]
    tpu_model: Option<String>,
    /// Treat any non-leased GPU using more than this MiB of VRAM as externally busy.
    #[arg(long, default_value_t = 1024)]
    external_vram_threshold_mb: u64,
    /// Require at least this many GiB of real-time free VRAM via NVML/nvidia-smi before claiming/spawning on a GPU (e.g. `16`).
    #[arg(long)]
    min_free_vram_gb: Option<f64>,
    /// Named host Python runtime (`name=/path/to/python`), repeatable.
    #[arg(long = "runtime")]
    runtimes: Vec<String>,
    /// Local pre-staged dataset alias (`name=/path/to/data`), repeatable.
    #[arg(long = "shared-data")]
    shared_data: Vec<String>,
    /// Proactive session walltime guard in hours (e.g. `11.0` on Colab Pro); sends SIGUSR1 drain before cutoff.
    #[arg(long)]
    max_session_hours: Option<f64>,
    /// Cleanly exit after this many idle minutes with no running jobs (ideal with Colab `runtime.unassign()`).
    #[arg(long)]
    idle_shutdown_minutes: Option<u64>,
    /// Minimum free GiB to maintain on work_root via completed-attempt GC.
    #[arg(long, default_value_t = 25)]
    min_free_disk_gb: u64,
    /// Cap total disk usage of `<work_root>/runs/` at this many GiB by auto-pruning oldest completed attempts (works on persistent hosts too).
    #[arg(long)]
    max_work_gb: Option<u64>,
    /// Auto-prune completed attempt directories older than this duration (e.g. `48h`, `7d`; works on persistent hosts too).
    #[arg(long)]
    gc_older_than: Option<String>,
    /// Long-poll claim timeout in seconds (1..=25).
    #[arg(long, default_value_t = 25)]
    claim_wait_secs: u64,
    /// Respect HTTPS_PROXY / HTTP_PROXY environment variables.
    #[arg(long)]
    use_proxy: bool,
    /// Allow plain http:// to non-loopback servers (development only).
    #[arg(long, hide = true)]
    allow_insecure_http: bool,
    /// Exit after completing a single claimed job (useful for smoke tests).
    #[arg(long, hide = true)]
    once: bool,
    /// Optional metadata label (`key=value`), repeatable.
    #[arg(long = "label")]
    labels: Vec<String>,
}

fn parse_kv(raw: &str, flag: &str) -> Result<(String, String), String> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(format!("invalid {flag} '{raw}': expected NAME=VALUE"));
    };
    let (k, v) = (k.trim(), v.trim());
    if k.is_empty() || v.is_empty() {
        return Err(format!("invalid {flag} '{raw}': empty name or value"));
    }
    Ok((k.to_owned(), v.to_owned()))
}

#[derive(Parser)]
#[command(
    name = "ml-exp-worker-rs agent install-systemd",
    about = "Generate and install a hardened systemd service for a persistent GPU Agent host"
)]
struct InstallSystemdArgs {
    /// Control-plane HTTPS URL (or ML_EXP_SERVER env var).
    #[arg(long, env = "ML_EXP_SERVER")]
    server: String,
    /// Executor ID (e.g. `local-5090`).
    #[arg(long)]
    executor: String,
    /// Canonical local workspace root (created 0700).
    #[arg(long, default_value = "/var/lib/ml-exp-agent")]
    work_root: PathBuf,
    /// Path to the `0600` private token file (auto-populated from ML_EXP_AGENT_TOKEN if absent).
    #[arg(long)]
    token_file: Option<PathBuf>,
    /// Environment variable holding the scoped `ml_exp_agt_...` token when creating `--token-file`.
    #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
    token_env: String,
    /// Explicit path to `ml-exp-worker-rs` binary (defaults to current executable).
    #[arg(long)]
    binary: Option<PathBuf>,
    /// Install as a user-level systemd unit (`~/.config/systemd/user`) instead of `/etc/systemd/system`.
    #[arg(long)]
    user_service: bool,
    /// Unix account (`User=...`) for system-wide systemd service.
    #[arg(long)]
    user: Option<String>,
    /// Max concurrent jobs on this agent.
    #[arg(long)]
    max_concurrent_jobs: Option<u32>,
    /// Comma-separated GPU indices this agent is permitted to lease (e.g. `0,1`).
    #[arg(long)]
    allow_gpus: Option<String>,
    /// Refuse to connect unless detected GPU name matches this substring.
    #[arg(long)]
    require_gpu_model: Option<String>,
    /// External VRAM threshold in MiB.
    #[arg(long, default_value_t = 1024)]
    external_vram_threshold_mb: u64,
    /// Minimum required free VRAM in GiB per GPU (e.g. `16`).
    #[arg(long)]
    min_free_vram_gb: Option<f64>,
    /// Cap total `<work_root>/runs/` disk usage in GiB via LRU attempt GC.
    #[arg(long)]
    max_work_gb: Option<u64>,
    /// Auto-prune completed attempts older than this duration (e.g. `48h`, `7d`).
    #[arg(long)]
    gc_older_than: Option<String>,
    /// Named host Python runtime (`name=/path/to/python`), repeatable.
    #[arg(long = "runtime")]
    runtimes: Vec<String>,
    /// Local pre-staged dataset alias (`name=/path/to/data`), repeatable.
    #[arg(long = "shared-data")]
    shared_data: Vec<String>,
    /// Optional metadata label (`key=value`), repeatable.
    #[arg(long = "label")]
    labels: Vec<String>,
    /// Respect HTTPS_PROXY / HTTP_PROXY environment variables.
    #[arg(long)]
    use_proxy: bool,
    /// Print the rendered systemd unit file to stdout without writing files or calling systemctl.
    #[arg(long)]
    print_only: bool,
}

fn run_install_systemd(args: Vec<OsString>) -> ExitCode {
    let parsed = match InstallSystemdArgs::try_parse_from(args) {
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
    let user_service = parsed.user_service || unsafe { libc::geteuid() != 0 };
    let binary_path = match parsed.binary {
        Some(p) => p,
        None => std::env::current_exe()
            .and_then(fs::canonicalize)
            .unwrap_or_else(|_| PathBuf::from("/usr/local/bin/ml-exp-worker-rs")),
    };
    let token_file = parsed.token_file.unwrap_or_else(|| {
        if user_service {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
            PathBuf::from(home)
                .join(".config/ml-exp-agent")
                .join(format!("{}.token", parsed.executor))
        } else {
            PathBuf::from("/etc/ml-exp-agent").join(format!("{}.token", parsed.executor))
        }
    });
    let token_to_write = std::env::var(&parsed.token_env)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    if let Some(raw) = &parsed.gc_older_than {
        if let Err(e) = ml_exp_worker::agent::parse_human_duration_secs(raw) {
            eprintln!("ml-exp-agent install-systemd: {e}");
            return ExitCode::from(2);
        }
    }
    let cfg = ml_exp_worker::agent_systemd::SystemdInstallConfig {
        server_url: parsed.server,
        executor: parsed.executor,
        work_root: parsed.work_root,
        binary_path,
        token_file,
        token_to_write,
        user_service,
        run_as_user: parsed.user,
        max_concurrent_jobs: parsed.max_concurrent_jobs,
        allow_gpus: parsed.allow_gpus,
        require_gpu_model: parsed.require_gpu_model,
        external_vram_threshold_mb: parsed.external_vram_threshold_mb,
        min_free_vram_gb: parsed.min_free_vram_gb,
        max_work_gb: parsed.max_work_gb,
        gc_older_than: parsed.gc_older_than,
        runtimes: parsed.runtimes,
        shared_data: parsed.shared_data,
        labels: parsed.labels,
        use_proxy: parsed.use_proxy,
        print_only: parsed.print_only,
    };
    match ml_exp_worker::agent_systemd::install(&cfg) {
        Ok(msg) => {
            print!("{msg}");
            if !msg.ends_with('\n') {
                println!();
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("ml-exp-agent install-systemd: {err}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Parser)]
#[command(
    name = "ml-exp-worker-rs update",
    about = "Atomically self-update ml-exp-worker-rs from /api/agent/v1/worker-binary (with optional --graceful drain & in-place exec)"
)]
struct UpdateArgs {
    /// Control-plane HTTPS URL (auto-discovered from installed systemd unit if omitted).
    #[arg(long, env = "ML_EXP_SERVER")]
    server: Option<String>,
    /// Path to private agent token file (auto-discovered from systemd unit or ~/.config/ml-exp-agent/*.token if omitted).
    #[arg(long)]
    token_file: Option<PathBuf>,
    /// Environment variable holding the scoped `ml_exp_agt_...` token.
    #[arg(long, default_value = "ML_EXP_AGENT_TOKEN")]
    token_env: String,
    /// Target worker binary path to replace (defaults to installed systemd binary or current executable).
    #[arg(long)]
    binary: Option<PathBuf>,
    /// Signal running local `ml-exp-worker-rs agent` daemons (SIGUSR2) to drain active jobs and `exec()` into the new binary automatically.
    #[arg(long)]
    graceful: bool,
    /// Re-download and replace binary even if local SHA-256 already matches server ETag.
    #[arg(long)]
    force: bool,
    /// Respect HTTPS_PROXY / HTTP_PROXY environment variables.
    #[arg(long)]
    use_proxy: bool,
    /// Allow plain http:// to non-loopback servers (development only).
    #[arg(long, hide = true)]
    allow_insecure_http: bool,
}

pub(crate) fn run_update_from(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    let parsed = match UpdateArgs::try_parse_from(args) {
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
    let (disc_server, disc_token_file, disc_binary) =
        ml_exp_worker::agent::auto_discover_agent_credentials();
    let Some(server) = parsed.server.or(disc_server) else {
        eprintln!(
            "ml-exp-worker-rs update: missing --server (pass --server <URL>, set ML_EXP_SERVER, or install systemd service first)"
        );
        return ExitCode::from(2);
    };
    let token = if let Some(tf) = parsed.token_file.or(disc_token_file) {
        match fs::read_to_string(&tf) {
            Ok(s) if !s.trim().is_empty() => s.trim().to_owned(),
            Ok(_) => {
                eprintln!(
                    "ml-exp-worker-rs update: token file {} is empty",
                    tf.display()
                );
                return ExitCode::from(2);
            }
            Err(err) => {
                eprintln!(
                    "ml-exp-worker-rs update: failed to read token file {}: {err}",
                    tf.display()
                );
                return ExitCode::from(2);
            }
        }
    } else if let Ok(s) = std::env::var(&parsed.token_env) {
        let t = s.trim().to_owned();
        if t.is_empty() {
            eprintln!("ml-exp-worker-rs update: {} is empty", parsed.token_env);
            return ExitCode::from(2);
        }
        t
    } else {
        eprintln!(
            "ml-exp-worker-rs update: no agent token found (pass --token-file, set {}, or place token in ~/.config/ml-exp-agent/*.token)",
            parsed.token_env
        );
        return ExitCode::from(2);
    };
    let target_binary = parsed
        .binary
        .or(disc_binary)
        .or_else(|| std::env::current_exe().ok())
        .unwrap_or_else(|| PathBuf::from("/usr/local/bin/ml-exp-worker-rs"));

    match ml_exp_worker::agent::update_worker_binary(
        &server,
        &token,
        &target_binary,
        parsed.use_proxy,
        parsed.allow_insecure_http,
        parsed.force,
    ) {
        Ok(ml_exp_worker::agent::WorkerUpdateOutcome::AlreadyUpToDate { sha256 }) => {
            println!(
                "ml-exp-worker-rs at {} is already up to date ({sha256}).",
                target_binary.display()
            );
            if parsed.graceful {
                let pids = ml_exp_worker::agent::signal_running_agents_graceful_reexec();
                if !pids.is_empty() {
                    println!(
                        "Signaled running agent PID(s) {:?} (SIGUSR2) to drain active jobs and exec() into current binary on disk.",
                        pids
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Ok(ml_exp_worker::agent::WorkerUpdateOutcome::Updated {
            previous_sha256,
            new_sha256,
            bytes,
        }) => {
            println!(
                "Updated {} ({} bytes: {} -> {}).",
                target_binary.display(),
                bytes,
                if previous_sha256.is_empty() {
                    "none"
                } else {
                    &previous_sha256
                },
                new_sha256
            );
            if parsed.graceful {
                let pids = ml_exp_worker::agent::signal_running_agents_graceful_reexec();
                if pids.is_empty() {
                    println!("No running local agent daemon found; binary updated on disk.");
                } else {
                    println!(
                        "Signaled running agent PID(s) {:?} (SIGUSR2): draining active jobs and will exec() into new version automatically.",
                        pids
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("ml-exp-worker-rs update: {err}");
            ExitCode::FAILURE
        }
    }
}

pub(crate) fn main_from(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    let args_vec: Vec<OsString> = args.into_iter().collect();
    if args_vec
        .get(1)
        .and_then(|s| s.to_str())
        .is_some_and(|s| s == "install-systemd")
    {
        let mut sub_args = Vec::with_capacity(args_vec.len().saturating_sub(1));
        sub_args.push(OsString::from("ml-exp-worker-rs agent install-systemd"));
        sub_args.extend(args_vec.into_iter().skip(2));
        return run_install_systemd(sub_args);
    }
    if args_vec
        .get(1)
        .and_then(|s| s.to_str())
        .is_some_and(|s| s == "update" || s == "upgrade")
    {
        let mut sub_args = Vec::with_capacity(args_vec.len().saturating_sub(1));
        sub_args.push(OsString::from("ml-exp-worker-rs agent update"));
        sub_args.extend(args_vec.into_iter().skip(2));
        return run_update_from(sub_args);
    }
    let args = match Args::try_parse_from(args_vec) {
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

    let token = if let Some(path) = &args.token_file {
        match fs::read_to_string(path) {
            Ok(s) => s.trim().to_owned(),
            Err(err) => {
                eprintln!(
                    "ml-exp-agent: failed to read token file {}: {err}",
                    path.display()
                );
                return ExitCode::from(2);
            }
        }
    } else {
        match std::env::var(&args.token_env) {
            Ok(s) if !s.trim().is_empty() => s.trim().to_owned(),
            _ => {
                eprintln!(
                    "ml-exp-agent: missing agent token (set {} or pass --token-file)",
                    args.token_env
                );
                return ExitCode::from(2);
            }
        }
    };

    let on_colab = std::path::Path::new("/content").is_dir();
    let ephemeral = if args.ephemeral {
        true
    } else if args.persistent {
        false
    } else {
        on_colab
    };
    let work_root = args.work_root.unwrap_or_else(|| {
        if on_colab {
            PathBuf::from("/content/ml-exp")
        } else if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home).join(".local/share/ml-exp-agent")
        } else {
            PathBuf::from("/var/tmp/ml-exp-agent")
        }
    });

    let allow_gpus = match &args.allow_gpus {
        Some(raw) => {
            let mut set = BTreeSet::new();
            for part in raw.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                match p.parse::<u32>() {
                    Ok(idx) => {
                        set.insert(idx);
                    }
                    Err(_) => {
                        eprintln!("ml-exp-agent: invalid GPU index '{p}' in --allow-gpus");
                        return ExitCode::from(2);
                    }
                }
            }
            Some(set)
        }
        None => None,
    };

    let mut runtimes = Vec::new();
    for raw in &args.runtimes {
        match parse_kv(raw, "--runtime") {
            Ok((name, path)) => runtimes.push((name, PathBuf::from(path))),
            Err(e) => {
                eprintln!("ml-exp-agent: {e}");
                return ExitCode::from(2);
            }
        }
    }

    let mut shared_datasets = Vec::new();
    for raw in &args.shared_data {
        match parse_kv(raw, "--shared-data") {
            Ok((name, path)) => shared_datasets.push(SharedDataset {
                name,
                path,
                description: None,
            }),
            Err(e) => {
                eprintln!("ml-exp-agent: {e}");
                return ExitCode::from(2);
            }
        }
    }

    let mut labels = BTreeMap::new();
    if on_colab {
        labels.insert("provider".into(), "google-colab".into());
    }
    for raw in &args.labels {
        match parse_kv(raw, "--label") {
            Ok((k, v)) => {
                labels.insert(k, v);
            }
            Err(e) => {
                eprintln!("ml-exp-agent: {e}");
                return ExitCode::from(2);
            }
        }
    }

    let min_free_vram_mb = match args.min_free_vram_gb {
        Some(gb) if gb.is_finite() && gb > 0.0 => Some((gb * 1024.0).round() as u64),
        Some(_) => {
            eprintln!("ml-exp-agent: --min-free-vram-gb must be positive");
            return ExitCode::from(2);
        }
        None => None,
    };
    let gc_older_than_secs = match &args.gc_older_than {
        Some(raw) => match ml_exp_worker::agent::parse_human_duration_secs(raw) {
            Ok(secs) => Some(secs),
            Err(e) => {
                eprintln!("ml-exp-agent: {e}");
                return ExitCode::from(2);
            }
        },
        None => None,
    };

    let cfg = ml_exp_worker::agent::AgentConfig {
        server_url: args.server,
        executor: args.executor,
        token,
        work_root,
        ephemeral,
        max_concurrent_jobs: args.max_concurrent_jobs,
        allow_gpus,
        require_gpu_model: args.require_gpu_model,
        tpu_model: args.tpu_model,
        external_vram_threshold_mb: args.external_vram_threshold_mb,
        min_free_vram_mb,
        runtimes,
        shared_datasets,
        max_session_hours: args.max_session_hours,
        idle_shutdown_minutes: args.idle_shutdown_minutes,
        min_free_disk_gb: args.min_free_disk_gb,
        max_work_gb: args.max_work_gb,
        gc_older_than_secs,
        claim_wait_secs: args.claim_wait_secs,
        use_proxy: args.use_proxy,
        allow_insecure_http: args.allow_insecure_http,
        once: args.once,
        labels,
    };

    match ml_exp_worker::agent::run(cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ml-exp-agent: {err}");
            ExitCode::FAILURE
        }
    }
}

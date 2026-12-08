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
    /// Refuse to connect unless detected GPU name matches this case-insensitive substring (e.g. `A100`).
    #[arg(long)]
    require_gpu_model: Option<String>,
    /// Treat any non-leased GPU using more than this MiB of VRAM as externally busy.
    #[arg(long, default_value_t = 1024)]
    external_vram_threshold_mb: u64,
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
    /// Minimum free GiB to maintain on ephemeral work_root via completed-attempt GC.
    #[arg(long, default_value_t = 25)]
    min_free_disk_gb: u64,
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

    let cfg = ml_exp_worker::agent::AgentConfig {
        server_url: args.server,
        executor: args.executor,
        token,
        work_root,
        ephemeral,
        max_concurrent_jobs: args.max_concurrent_jobs,
        allow_gpus,
        require_gpu_model: args.require_gpu_model,
        external_vram_threshold_mb: args.external_vram_threshold_mb,
        runtimes,
        shared_datasets,
        max_session_hours: args.max_session_hours,
        idle_shutdown_minutes: args.idle_shutdown_minutes,
        min_free_disk_gb: args.min_free_disk_gb,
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

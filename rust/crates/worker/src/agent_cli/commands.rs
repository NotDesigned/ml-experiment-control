//! Start or update the agent.
use super::*;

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

//! Register, claim work and supervise it until a stop.
use super::*;

pub fn run(config: AgentConfig) -> Result<(), String> {
    let server = validate_server_url(&config.server_url, config.allow_insecure_http)?;
    if config.use_proxy {
        // SAFETY: called once during single-threaded agent startup before spawning threads.
        unsafe {
            std::env::set_var("ML_EXP_USE_PROXY", "1");
        }
    }
    let work_root = prepare_work_root(&config.work_root)?;
    let hostname = probe_hostname();
    let cpu_count = thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(2);
    let worker_sha256 =
        crate::cloud_bootstrap::running().unwrap_or_else(|_| format!("sha256:{}", "0".repeat(64)));
    let self_exe = std::env::current_exe()
        .map_err(|e| format!("failed to locate current worker binary: {e}"))?;
    let saved_argv: Vec<OsString> = std::env::args_os().collect();
    let gc_policy = GcPolicy::of(&config);
    if gc_policy.is_enabled() {
        gc_completed_runs(&work_root, &gc_policy, &BTreeSet::new());
    }

    // Probe accelerators (NVIDIA GPUs or Google Cloud/Colab TPUs) & enforce local guard.
    let initial_gpus = probe_accelerators(config.allow_gpus.as_ref(), config.tpu_model.as_deref());
    let is_tpu_host = initial_gpus
        .first()
        .is_some_and(|g| agent::is_tpu_model(&g.name));
    let tpu_chip_count = if is_tpu_host { initial_gpus.len() } else { 0 };
    let mut labels = config.labels.clone();
    if is_tpu_host {
        labels
            .entry("accelerator".into())
            .or_insert_with(|| "tpu".into());
    }
    if let Some(req_model) = &config.require_gpu_model {
        if initial_gpus.is_empty()
            || !initial_gpus
                .iter()
                .any(|g| agent::gpu_matches_requirement(&g.name, req_model))
        {
            let found: Vec<String> = initial_gpus.iter().map(|g| g.name.clone()).collect();
            return Err(format!(
                "GPU model guard failed: required '{req_model}', found {:?}",
                found
            ));
        }
    }

    // Build runtime table (always includes default "host").
    let mut runtime_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    for (name, py) in &config.runtimes {
        runtime_map.insert(name.clone(), py.clone());
    }
    runtime_map
        .entry("host".into())
        .or_insert_with(which_python);
    let runtime_specs: Vec<AgentRuntimeSpec> = runtime_map
        .iter()
        .map(|(name, py)| probe_runtime(name, py, name == "host"))
        .collect();
    let supported_runtime_names: Vec<String> =
        runtime_specs.iter().map(|r| r.name.clone()).collect();

    let max_concurrent = config
        .max_concurrent_jobs
        .unwrap_or_else(|| (initial_gpus.len() as u32).max(1));

    let started_at = Instant::now();
    let started_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let session_deadline_unix = config
        .max_session_hours
        .filter(|h| *h > 0.0 && h.is_finite())
        .map(|h| started_unix + (h * 3600.0) as i64);

    let api_client = build_http_client(Duration::from_secs(20), config.use_proxy)?;
    let claim_client = build_http_client(
        Duration::from_secs(config.claim_wait_secs.clamp(5, 25) + 15),
        config.use_proxy,
    )?;

    let stop_flag = Arc::new(AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        let _ = signal_hook::flag::register(sig, Arc::clone(&stop_flag));
    }
    let reexec_flag = Arc::new(AtomicBool::new(false));
    let _ = signal_hook::flag::register(signal_hook::consts::SIGUSR2, Arc::clone(&reexec_flag));

    let register_once = |client: &reqwest::blocking::Client,
                         active_leases: Vec<ActiveLeaseReport>|
     -> Result<RegisterResponse, ApiError> {
        let gpus_now = probe_accelerators(config.allow_gpus.as_ref(), config.tpu_model.as_deref());
        let (mem_total_mb, _) = probe_meminfo_mb();
        let (disk_total_bytes, disk_avail_bytes) = probe_disk_bytes(&work_root);
        let req = RegisterRequest {
            executor_id: config.executor.clone(),
            hostname: hostname.clone(),
            agent_version: env!("CARGO_PKG_VERSION").into(),
            worker_sha256: worker_sha256.clone(),
            work_root: work_root.to_string_lossy().into_owned(),
            ephemeral: config.ephemeral,
            max_concurrent_jobs: max_concurrent,
            gpus: gpus_now
                .into_iter()
                .map(|g| GpuInventory {
                    index: g.index,
                    uuid: g.uuid,
                    name: g.name,
                    memory_total_mb: g.memory_total_mb,
                    memory_free_mb: g.memory_free_mb,
                })
                .collect(),
            cpu_count,
            memory_total_mb: mem_total_mb,
            disk_total_bytes,
            disk_avail_bytes,
            runtimes: runtime_specs.clone(),
            shared_datasets: config.shared_datasets.clone(),
            session_deadline_unix,
            labels: labels.clone(),
            active_leases,
        };
        let url = format!("{server}/api/agent/v1/register");
        post_json::<_, RegisterResponse>(client, &url, &config.token, &req)?
            .ok_or_else(|| ApiError::Transport("empty register response".into()))
    };

    let reg = register_once(&api_client, Vec::new())
        .map_err(|e| format!("agent registration failed: {e}"))?;
    eprintln!(
        "ml-exp-agent: ONLINE executor={} session={} gpus={} slots={} work_root={} ephemeral={}",
        reg.executor_id,
        reg.session_id,
        initial_gpus.len(),
        max_concurrent,
        reg.work_root,
        config.ephemeral
    );

    let shared = Arc::new(Mutex::new(SharedState {
        session_id: reg.session_id,
        executor_id: reg.executor_id,
        heartbeat_interval_secs: reg.heartbeat_interval_secs.clamp(5, 60),
        running: BTreeMap::new(),
        local_draining: false,
        server_draining: reg.draining,
        reexec_on_drain: false,
        upgrade_pending: false,
        need_reregister: false,
        fatal_disconnect: false,
        last_activity: Instant::now(),
        completed_jobs: 0,
    }));

    let hb_thread = thread::spawn({
        let heartbeat = Heartbeat {
            stop: Arc::clone(&stop_flag),
            reexec: Arc::clone(&reexec_flag),
            shared: Arc::clone(&shared),
            client: api_client.clone(),
            server: server.clone(),
            token: config.token.clone(),
            work_root: work_root.clone(),
            allow_gpus: config.allow_gpus.clone(),
            tpu_model: config.tpu_model.clone(),
            vram_threshold_mb: config
                .external_vram_threshold_mb
                .max(EXTERNAL_VRAM_DEFAULT_MB / 4),
            min_free_vram_mb: config.min_free_vram_mb,
            gc_policy,
            session_deadline_unix,
            started_at,
        };
        move || heartbeat.run()
    });

    // ---- Main Claim & Supervision Loop ----
    let mut backoff_secs = 2u64;
    let ambient_path = std::env::var("PATH").unwrap_or_default();
    let mut do_reexec = false;
    while !stop_flag.load(Ordering::Relaxed) {
        if reexec_flag.swap(false, Ordering::Relaxed) {
            if let Ok(mut st) = shared.lock() {
                if !st.reexec_on_drain {
                    eprintln!(
                        "ml-exp-agent: received SIGUSR2 graceful upgrade signal; draining active jobs before in-place exec()"
                    );
                }
                st.local_draining = true;
                st.reexec_on_drain = true;
            }
        }
        let (need_rereg, fatal, draining, running_count, completed, last_activity, session_id) = {
            let Ok(st) = shared.lock() else {
                break;
            };
            (
                st.need_reregister,
                st.fatal_disconnect,
                st.local_draining || st.server_draining || st.upgrade_pending,
                st.running.len(),
                st.completed_jobs,
                st.last_activity,
                st.session_id.clone(),
            )
        };

        if fatal {
            break;
        }
        if config.once && completed > 0 && running_count == 0 {
            eprintln!("ml-exp-agent: --once job finished; exiting cleanly");
            break;
        }
        if need_rereg {
            let active_leases: Vec<ActiveLeaseReport> = shared
                .lock()
                .map(|st| {
                    st.running
                        .values()
                        .map(|job| ActiveLeaseReport {
                            job_id: job.job_id.clone(),
                            lease_id: job.lease_id.clone(),
                            state: job.state,
                            pid_alive: pid_is_alive(job.pid),
                        })
                        .collect()
                })
                .unwrap_or_default();
            match register_once(&api_client, active_leases) {
                Ok(new_reg) => {
                    eprintln!(
                        "ml-exp-agent: re-registered executor={} session={}",
                        new_reg.executor_id, new_reg.session_id
                    );
                    if let Ok(mut st) = shared.lock() {
                        st.session_id = new_reg.session_id;
                        st.executor_id = new_reg.executor_id;
                        st.heartbeat_interval_secs = new_reg.heartbeat_interval_secs.clamp(5, 60);
                        st.server_draining = new_reg.draining;
                        st.need_reregister = false;
                    }
                    backoff_secs = 2;
                    continue;
                }
                Err(ApiError::Unauthorized(msg)) => {
                    eprintln!("ml-exp-agent: token rejected during re-register ({msg}); exiting");
                    break;
                }
                Err(err) => {
                    eprintln!(
                        "ml-exp-agent: re-register failed ({err}); retrying in {backoff_secs}s"
                    );
                    thread::sleep(Duration::from_secs(backoff_secs));
                    backoff_secs = (backoff_secs * 2).min(30);
                    continue;
                }
            }
        }

        if draining {
            // Only the claim loop can start work. Wait for it to be idle and release
            // the shared lock before doing any network or filesystem I/O.
            let action = match shared.lock() {
                Ok(st) => drain_action(
                    st.running.len(),
                    st.local_draining,
                    st.reexec_on_drain,
                    st.upgrade_pending,
                ),
                Err(_) => break,
            };
            match action {
                DrainAction::Reexec => {
                    do_reexec = true;
                    break;
                }
                DrainAction::Exit => {
                    eprintln!("ml-exp-agent: local drain complete; exiting cleanly");
                    break;
                }
                DrainAction::Upgrade => {
                    eprintln!("ml-exp-agent: idle, downloading and verifying requested upgrade");
                    match update_worker_binary(
                        &server,
                        &config.token,
                        &self_exe,
                        config.use_proxy,
                        config.allow_insecure_http,
                        false,
                    ) {
                        Ok(_) => {
                            do_reexec = !stop_flag.load(Ordering::Relaxed);
                            break;
                        }
                        Err(err) => {
                            eprintln!(
                                "ml-exp-agent: remote binary upgrade failed: {err}; retrying in {backoff_secs}s"
                            );
                            thread::sleep(Duration::from_secs(backoff_secs));
                            backoff_secs = (backoff_secs * 2).min(30);
                            continue;
                        }
                    }
                }
                DrainAction::Wait => {}
            }
            thread::sleep(Duration::from_secs(2));
            continue;
        }

        // Idle shutdown check (saves Colab Compute Units!).
        if let Some(idle_mins) = config.idle_shutdown_minutes {
            if running_count == 0
                && last_activity.elapsed() >= Duration::from_secs(idle_mins.saturating_mul(60))
            {
                eprintln!(
                    "ml-exp-agent: idle for {idle_mins} minute(s) with no running jobs; shutting down cleanly"
                );
                let _ = post_json::<_, HeartbeatResponse>(
                    &api_client,
                    &format!("{server}/api/agent/v1/heartbeat"),
                    &config.token,
                    &HeartbeatRequest {
                        session_id: session_id.clone(),
                        draining: true,
                        uptime_secs: started_at.elapsed().as_secs(),
                        seconds_until_deadline: None,
                        gpus: Vec::new(),
                        disk_avail_bytes: probe_disk_bytes(&work_root).1,
                        active_leases: Vec::new(),
                    },
                );
                break;
            }
        }

        let at_job_capacity = running_count >= max_concurrent as usize;

        // Compute currently free GPUs / TPUs / CPUs / RAM.
        let gpu_samples =
            probe_accelerators(config.allow_gpus.as_ref(), config.tpu_model.as_deref());
        let (leased_gpus, leased_cpus, leased_mem_mb) = {
            let Ok(st) = shared.lock() else {
                break;
            };
            let mut lg = BTreeSet::new();
            let mut lc = 0u32;
            let mut lm = 0u64;
            for r in st.running.values() {
                for &idx in &r.assigned_gpus {
                    lg.insert(idx);
                }
                lc = lc.saturating_add(r.cpus);
                lm = lm.saturating_add(u64::from(r.memory_gb).saturating_mul(1024));
            }
            (lg, lc, lm)
        };
        let free_gpu_indices: Vec<u32> = if at_job_capacity {
            Vec::new()
        } else {
            gpu_samples
                .iter()
                .filter(|g| {
                    !leased_gpus.contains(&g.index)
                        && !gpu_is_externally_busy(
                            g,
                            config.external_vram_threshold_mb,
                            config.min_free_vram_mb,
                        )
                })
                .map(|g| g.index)
                .collect()
        };
        let (mem_total_mb, _) = probe_meminfo_mb();
        let free_cpus = if at_job_capacity {
            0
        } else {
            cpu_count.saturating_sub(leased_cpus)
        };
        let free_memory_mb = if at_job_capacity {
            0
        } else {
            mem_total_mb.saturating_sub(leased_mem_mb)
        };
        let (_, disk_avail_bytes) = probe_disk_bytes(&work_root);

        let mut wait_seconds = config.claim_wait_secs.clamp(1, 25);
        if at_job_capacity {
            wait_seconds = wait_seconds.min(5);
        }
        if let Some(idle_mins) = config.idle_shutdown_minutes {
            if running_count == 0 {
                let budget = Duration::from_secs(idle_mins.saturating_mul(60))
                    .saturating_sub(last_activity.elapsed());
                wait_seconds = wait_seconds.min(budget.as_secs().max(1));
            }
        }

        let claim_req = ClaimRequest {
            session_id: session_id.clone(),
            free_gpu_indices,
            free_cpus,
            free_memory_mb,
            disk_avail_bytes,
            supported_runtimes: supported_runtime_names.clone(),
            wait_seconds,
            supports_exec: true,
        };
        let claim_url = format!("{server}/api/agent/v1/claim");
        match post_json::<_, ClaimResponse>(&claim_client, &claim_url, &config.token, &claim_req) {
            Ok(Some(ClaimResponse { exec: Some(ex), .. })) => {
                backoff_secs = 2;
                if let Ok(mut st) = shared.lock() {
                    st.last_activity = Instant::now();
                }
                spawn_claimed_exec(
                    ex,
                    &session_id,
                    &runtime_map,
                    &ambient_path,
                    &server,
                    &config.token,
                    &work_root,
                    &api_client,
                );
            }
            Ok(Some(ClaimResponse { job: Some(job), .. })) => {
                backoff_secs = 2;
                spawn_claimed_job(
                    job,
                    &self_exe,
                    &runtime_map,
                    &ambient_path,
                    &server,
                    &config.token,
                    &work_root,
                    config.ephemeral,
                    gc_policy,
                    config.allow_gpus.as_ref(),
                    config.tpu_model.as_deref(),
                    config.external_vram_threshold_mb,
                    config.min_free_vram_mb,
                    config.use_proxy,
                    is_tpu_host,
                    tpu_chip_count,
                    &api_client,
                    &shared,
                );
            }
            Ok(_) => {
                backoff_secs = 2;
            }
            Err(ApiError::Unauthorized(msg)) => {
                eprintln!("ml-exp-agent: token rejected during claim ({msg}); exiting");
                break;
            }
            Err(ApiError::NotFound(_)) | Err(ApiError::Conflict(_)) => {
                eprintln!("ml-exp-agent: session expired on server; re-registering");
                if let Ok(mut st) = shared.lock() {
                    st.need_reregister = true;
                }
                thread::sleep(Duration::from_secs(1));
            }
            Err(err) => {
                eprintln!("ml-exp-agent: claim failed ({err}); backing off {backoff_secs}s");
                thread::sleep(Duration::from_secs(backoff_secs));
                backoff_secs = (backoff_secs * 2).min(20);
            }
        }
    }

    // Graceful shutdown: signal any remaining active children and wait briefly.
    stop_flag.store(true, Ordering::Relaxed);
    stop_children(&shared);
    let _ = hb_thread.join();
    if do_reexec {
        eprintln!(
            "ml-exp-agent: drain complete; exec() in-place into upgraded binary {}",
            self_exe.display()
        );
        return Err(exec_in_place(&self_exe, &saved_argv));
    }
    Ok(())
}

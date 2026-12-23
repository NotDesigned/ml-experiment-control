//! Start Colab sessions while queued work needs them.
use super::*;

pub fn autoscale(client: &Client, opts: ColabAutoscaleOptions) -> Result<(), String> {
    if opts.executors.is_empty() {
        return Err("specify at least one executor in `--executors` (e.g. colab-t4,colab-a100,colab-tpu-v5e1)".into());
    }
    let mut hw_map: BTreeMap<String, ColabHardware> = BTreeMap::new();
    for ex in &opts.executors {
        let hw = ColabHardware::from_executor_id(ex)?;
        hw_map.insert(ex.clone(), hw);
    }
    // Verify `colab` CLI is installed and authorized up front.
    let initial_usage = fetch_usage(&opts.colab_bin)?;
    eprintln!(
        "[ml-exp colab autoscale] {} · watching {} executor(s): {}",
        format_usage(&json!({
            "balance_cu": initial_usage.balance_cu,
            "usage_rate_hr": initial_usage.usage_rate_hr,
            "active_assignments": initial_usage.active_assignments,
        })),
        hw_map.len(),
        opts.executors.join(", ")
    );

    let (token, _tok_guard) = resolve_or_mint_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        opts.max_vms.max(4),
        "ml-exp agent colab autoscale",
    )?;

    let stop = Arc::new(AtomicBool::new(false));
    let active_vms = Arc::new(AtomicU32::new(0));
    let launching: Arc<Mutex<BTreeMap<String, u32>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));
    let mut cached_usage = initial_usage;
    let mut last_usage_check = Instant::now();
    let mut seq = 0u64;

    eprintln!(
        "[ml-exp colab autoscale] STANDBY active (max_vms={}, idle_shutdown={}m). Press Ctrl-C to stop.",
        opts.max_vms, opts.idle_shutdown_minutes
    );

    while !stop.load(Ordering::Relaxed) {
        if last_usage_check.elapsed() >= Duration::from_secs(60) {
            if let Ok(u) = fetch_usage(&opts.colab_bin) {
                cached_usage = u;
            }
            last_usage_check = Instant::now();
        }
        let current_active = active_vms.load(Ordering::Relaxed);
        let hb = ProvisionerHeartbeatRequest {
            provider: "google-colab-cli".into(),
            executors: opts.executors.clone(),
            balance_cu: cached_usage.balance_cu,
            usage_rate_hr: cached_usage.usage_rate_hr,
            balance_usd: None,
            price_per_hr_usd: None,
            active_vms: current_active,
            max_vms: opts.max_vms.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            eprintln!("[ml-exp colab autoscale] warning: provisioner heartbeat failed: {err}");
        }

        if let Ok(agents_doc) = client.get("/api/agents") {
            if let Some(arr) = agents_doc["agents"].as_array() {
                for row in arr {
                    let Some(ex_id) = row["executor_id"].as_str() else {
                        continue;
                    };
                    let Some(hw) = hw_map.get(ex_id) else {
                        continue;
                    };
                    let queued = row["queued_jobs"].as_u64().unwrap_or(0);
                    let sessions = row["session_count"].as_u64().unwrap_or(0) as u32;
                    let max_sess = row["max_sessions"].as_u64().unwrap_or(4) as u32;
                    let draining = row["draining"].as_bool().unwrap_or(false);
                    if queued == 0 || draining {
                        continue;
                    }
                    let cur_total = active_vms.load(Ordering::Relaxed);
                    if cur_total >= opts.max_vms {
                        continue;
                    }
                    if let (Some(floor), Some(bal)) = (opts.min_balance_cu, cached_usage.balance_cu)
                    {
                        if bal < floor {
                            eprintln!(
                                "[ml-exp colab autoscale] budget guard: balance {bal:.2} CU < floor {floor:.2} CU; skipping scale-up for {ex_id}"
                            );
                            continue;
                        }
                    }
                    let in_flight = launching
                        .lock()
                        .ok()
                        .and_then(|m| m.get(ex_id).copied())
                        .unwrap_or(0);
                    if sessions + in_flight >= max_sess || in_flight as u64 >= queued {
                        continue;
                    }
                    // Scale up 1 VM for this queued executor!
                    seq += 1;
                    let sess_name = format!(
                        "ml-exp-{}-{}",
                        hw.slug(),
                        (SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs()
                            % 10_000)
                            + seq
                    );
                    active_vms.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut m) = launching.lock() {
                        *m.entry(ex_id.to_owned()).or_insert(0) += 1;
                    }
                    let colab_bin = opts.colab_bin.clone();
                    let server_url = opts.server_url.clone();
                    let hw_cloned = hw.clone();
                    let ex_owned = ex_id.to_owned();
                    let work_root = opts.work_root.clone();
                    let tok = token.clone();
                    let high_mem = opts.high_mem;
                    let max_hours = opts.max_session_hours;
                    let idle_mins = opts.idle_shutdown_minutes;
                    let active_ref = Arc::clone(&active_vms);
                    let launch_ref = Arc::clone(&launching);
                    eprintln!(
                        "[ml-exp colab autoscale] {ex_owned} has {queued} queued job(s) -> scaling up '{sess_name}'"
                    );
                    thread::spawn(move || {
                        let res = run_one_colab_vm(
                            &colab_bin,
                            &server_url,
                            &sess_name,
                            &hw_cloned,
                            high_mem,
                            &ex_owned,
                            &work_root,
                            &tok,
                            max_hours,
                            idle_mins,
                            false,
                        );
                        if let Err(err) = res {
                            eprintln!(
                                "[ml-exp colab autoscale] VM '{sess_name}' ended with error: {err}"
                            );
                        }
                        active_ref.fetch_sub(1, Ordering::Relaxed);
                        if let Ok(mut m) = launch_ref.lock() {
                            if let Some(cnt) = m.get_mut(&ex_owned) {
                                *cnt = cnt.saturating_sub(1);
                            }
                        }
                    });
                }
            }
        }

        thread::sleep(poll);
    }
    Ok(())
}

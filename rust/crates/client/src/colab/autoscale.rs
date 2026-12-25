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
    rented::note(format_args!(
        "[ml-exp colab autoscale] {} · watching {} executor(s): {}",
        format_usage(&json!({
            "balance_cu": initial_usage.balance_cu,
            "usage_rate_hr": initial_usage.usage_rate_hr,
            "active_assignments": initial_usage.active_assignments,
        })),
        hw_map.len(),
        opts.executors.join(", ")
    ));
    let stop = rented::stop_on_signals("colab")?;

    let (token, _tok_guard) = scoped_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        opts.max_vms.max(4),
        "ml-exp agent colab autoscale",
    )?;

    let mut fleet = Fleet::new(
        "colab",
        &opts.executors,
        opts.max_vms,
        opts.idle_shutdown_minutes,
        &stop,
    );
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));
    let mut cached_usage = initial_usage;
    let mut last_usage_check = Instant::now();
    let mut seq = 0u64;

    rented::note(format_args!(
        "[ml-exp colab autoscale] STANDBY active (max_vms={}, idle_shutdown={}m). Press Ctrl-C to stop.",
        opts.max_vms, opts.idle_shutdown_minutes
    ));

    while !stop.load(Ordering::Relaxed) {
        if last_usage_check.elapsed() >= Duration::from_secs(60) {
            if let Ok(u) = fetch_usage(&opts.colab_bin) {
                cached_usage = u;
            }
            last_usage_check = Instant::now();
        }
        let hb = ProvisionerHeartbeatRequest {
            provider: "google-colab-cli".into(),
            executors: opts.executors.clone(),
            balance_cu: cached_usage.balance_cu,
            usage_rate_hr: cached_usage.usage_rate_hr,
            balance_usd: None,
            price_per_hr_usd: None,
            active_vms: fleet.active(),
            max_vms: opts.max_vms.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            rented::note(format_args!(
                "[ml-exp colab autoscale] warning: provisioner heartbeat failed: {err}"
            ));
        }

        let agents = client.get("/api/agents").unwrap_or_default();
        for executor in fleet.wanted(&agents) {
            let Some(hw) = hw_map.get(&executor).cloned() else {
                continue;
            };
            if fleet.full() {
                break;
            }
            if let (Some(floor), Some(bal)) = (opts.min_balance_cu, cached_usage.balance_cu) {
                if bal < floor {
                    rented::note(format_args!(
                        "[ml-exp colab autoscale] budget guard: balance {bal:.2} CU < floor {floor:.2} CU; skipping scale-up for {executor}"
                    ));
                    continue;
                }
            }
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
            rented::note(format_args!(
                "[ml-exp colab autoscale] {executor} has a queued job for one more machine -> scaling up '{sess_name}'"
            ));
            let (opts, token, stop) = (opts.clone(), token.clone(), Arc::clone(&stop));
            fleet.start(sess_name, executor, move |name, executor| {
                run_one_colab_vm(
                    &opts.colab_bin,
                    &opts.server_url,
                    name,
                    &hw,
                    opts.high_mem,
                    executor,
                    &opts.work_root,
                    &token,
                    opts.max_session_hours,
                    opts.idle_shutdown_minutes,
                    false,
                    &stop,
                )
            });
        }
        rented::pause(&stop, poll);
    }
    Ok(())
}

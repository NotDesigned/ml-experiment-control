//! Start Pods while queued work needs them.
use super::*;

pub fn autoscale(client: &Client, opts: RunPodAutoscaleOptions) -> Result<(), String> {
    if opts.executors.is_empty() {
        return Err("at least one `runpod-*` executor is required for autoscale".into());
    }
    for ex in &opts.executors {
        ml_exp_core::identity::validate_id(ex)
            .map_err(|_| format!("invalid executor ID '{ex}'"))?;
    }
    let stop = rented::stop_on_signals("runpod")?;
    let (agent_token, _tok_guard) = agent_token::resolve(
        client,
        opts.token_file.as_deref(),
        &opts.token_env,
        "runpod",
        json!({"work_root":opts.work_root,"max_gpus":8,"max_cpus":128,"max_memory_gb":1024,
            "max_sessions":opts.max_pods.max(4),"note":"ml-exp agent runpod autoscale"}),
        false,
    )?;

    let mut fleet = Fleet::new(
        "runpod",
        &opts.executors,
        opts.max_pods.max(1),
        opts.idle_shutdown_minutes,
        &stop,
    );
    let mut cached_account = fetch_account(&opts.api_key).unwrap_or_default();
    let mut cached_quotes = fetch_quotes(&opts.api_key, 1, opts.cloud).unwrap_or_default();
    let mut last_refresh = Instant::now();
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));

    rented::note(format_args!(
        "[ml-exp runpod autoscale] STANDBY for [{}] (mode={}, max_pods={}, balance=${:.2})",
        opts.executors.join(", "),
        if opts.spot { "spot" } else { "on-demand" },
        opts.max_pods,
        cached_account.balance_usd.unwrap_or(0.0)
    ));

    while !stop.load(Ordering::Relaxed) {
        if last_refresh.elapsed() >= Duration::from_secs(60) {
            if let Ok(acc) = fetch_account(&opts.api_key) {
                cached_account = acc;
            }
            if let Ok(qs) = fetch_quotes(&opts.api_key, 1, opts.cloud) {
                cached_quotes = qs;
            }
            last_refresh = Instant::now();
        }
        let min_price = opts
            .executors
            .iter()
            .filter_map(|ex| select_best_gpu_quote(&cached_quotes, ex, opts.spot, opts.cloud))
            .filter_map(|q| {
                if opts.spot {
                    q.spot_usd_hr.or(q.on_demand_usd_hr)
                } else {
                    q.on_demand_usd_hr
                }
            })
            .fold(None::<f64>, |acc, p| Some(acc.map_or(p, |a| a.min(p))));
        let hb = ProvisionerHeartbeatRequest {
            provider: if opts.spot {
                "runpod-spot".into()
            } else {
                "runpod".into()
            },
            executors: opts.executors.clone(),
            balance_cu: None,
            usage_rate_hr: cached_account.spend_per_hr_usd,
            balance_usd: cached_account.balance_usd,
            price_per_hr_usd: min_price,
            active_vms: fleet.active(),
            max_vms: opts.max_pods.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            rented::note(format_args!(
                "[ml-exp runpod autoscale] heartbeat warning: {err}"
            ));
        }

        let balance_ok = cached_account
            .balance_usd
            .is_none_or(|b| b >= opts.min_balance_usd);
        let agents = client.get("/api/agents").unwrap_or_default();
        for executor in fleet.wanted(&agents) {
            if !balance_ok || fleet.full() {
                break;
            }
            let quote = select_best_gpu_quote(&cached_quotes, &executor, opts.spot, opts.cloud);
            let Some(chosen) = quote.cloned() else {
                continue;
            };
            let spot_bid = chosen
                .spot_usd_hr
                .map(|p| (p * 1.05 * 100.0).ceil() / 100.0);
            let bid = opts.max_bid.or(spot_bid).filter(|_| opts.spot);
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let name = format!("ml-exp-{executor}-{ts}");
            let (client, opts, token) = (client.clone(), opts.clone(), agent_token.clone());
            let stop = Arc::clone(&stop);
            fleet.start(name, executor, move |name, executor| {
                let pod = deploy_pod(
                    &opts.api_key,
                    name,
                    &chosen.gpu_type_id,
                    1,
                    opts.spot,
                    bid,
                    opts.cloud,
                    &opts.image,
                    opts.container_disk_gb,
                    0,
                    &opts.server_url,
                    executor,
                    &opts.work_root,
                    &token,
                    opts.idle_shutdown_minutes,
                    false,
                    false,
                )?;
                let pod_id = pod["id"]
                    .as_str()
                    .ok_or("RunPod deploy response missing pod id; see `ml-exp agent runpod ls`")?;
                let _guard = PodGuard {
                    api_key: opts.api_key.clone(),
                    pod_id: pod_id.to_owned(),
                    keep: false,
                };
                let connect = Some(CONNECT_LIMIT);
                wait_until_pod_exits(&client, &opts.api_key, pod_id, name, connect, &stop)
            });
        }
        rented::pause(&stop, poll);
    }
    Ok(())
}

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
    let (agent_token, _tok_guard) = agent_token::resolve(
        client,
        opts.token_file.as_deref(),
        &opts.token_env,
        "runpod",
        json!({"work_root":opts.work_root,"max_gpus":8,"max_cpus":128,"max_memory_gb":1024,
            "max_sessions":opts.max_pods.max(4),"note":"ml-exp agent runpod autoscale"}),
        false,
    )?;

    let stop = Arc::new(AtomicBool::new(false));
    let active_pods = Arc::new(AtomicU32::new(0));
    let mut cached_account = fetch_account(&opts.api_key).unwrap_or_default();
    let mut cached_quotes = fetch_quotes(&opts.api_key, 1, opts.cloud).unwrap_or_default();
    let mut last_refresh = Instant::now();
    let mut last_spawn_by_exec: BTreeMap<String, Instant> = BTreeMap::new();
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));

    eprintln!(
        "[ml-exp runpod autoscale] STANDBY for [{}] (mode={}, max_pods={}, balance=${:.2})",
        opts.executors.join(", "),
        if opts.spot { "spot" } else { "on-demand" },
        opts.max_pods,
        cached_account.balance_usd.unwrap_or(0.0)
    );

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
        let current_active = active_pods.load(Ordering::Relaxed);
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
            active_vms: current_active,
            max_vms: opts.max_pods.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            eprintln!("[ml-exp runpod autoscale] heartbeat warning: {err}");
        }

        let balance_ok = cached_account
            .balance_usd
            .is_none_or(|b| b >= opts.min_balance_usd);
        if balance_ok {
            if let Ok(agents_doc) = client.get("/api/agents") {
                if let Some(arr) = agents_doc["agents"].as_array() {
                    for row in arr {
                        let Some(ex_id) = row["executor_id"].as_str() else {
                            continue;
                        };
                        if !opts.executors.iter().any(|w| w == ex_id) {
                            continue;
                        }
                        let queued = row["queued_jobs"].as_u64().unwrap_or(0);
                        let sessions = row["session_count"].as_u64().unwrap_or(0);
                        if queued == 0 || sessions > 0 {
                            continue;
                        }
                        if active_pods.load(Ordering::Relaxed) >= opts.max_pods.max(1) {
                            break;
                        }
                        if last_spawn_by_exec
                            .get(ex_id)
                            .is_some_and(|t| t.elapsed() < Duration::from_secs(45))
                        {
                            continue;
                        }
                        let Some(chosen) =
                            select_best_gpu_quote(&cached_quotes, ex_id, opts.spot, opts.cloud)
                                .cloned()
                        else {
                            continue;
                        };
                        let bid = if opts.spot {
                            opts.max_bid.or_else(|| {
                                chosen
                                    .spot_usd_hr
                                    .map(|p| (p * 1.05 * 100.0).ceil() / 100.0)
                            })
                        } else {
                            None
                        };
                        last_spawn_by_exec.insert(ex_id.to_owned(), Instant::now());
                        active_pods.fetch_add(1, Ordering::Relaxed);

                        let api_key = opts.api_key.clone();
                        let server_url = opts.server_url.clone();
                        let work_root = opts.work_root.clone();
                        let image = opts.image.clone();
                        let disk_gb = opts.container_disk_gb;
                        let spot = opts.spot;
                        let cloud = opts.cloud;
                        let token = agent_token.clone();
                        let idle_mins = opts.idle_shutdown_minutes;
                        let ex_owned = ex_id.to_owned();
                        let active_ref = Arc::clone(&active_pods);
                        let stop_ref = Arc::clone(&stop);
                        thread::spawn(move || {
                            let ts = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .unwrap_or_default()
                                .as_secs();
                            let name = format!("ml-exp-{ex_owned}-{ts}");
                            match deploy_pod(
                                &api_key,
                                &name,
                                &chosen.gpu_type_id,
                                1,
                                spot,
                                bid,
                                cloud,
                                &image,
                                disk_gb,
                                0,
                                &server_url,
                                &ex_owned,
                                &work_root,
                                &token,
                                idle_mins,
                                false,
                            ) {
                                Ok(pod) => {
                                    if let Some(pid) = pod["id"].as_str().map(str::to_owned) {
                                        let _guard = PodGuard {
                                            api_key: api_key.clone(),
                                            pod_id: pid.clone(),
                                            keep: false,
                                        };
                                        let _ = wait_until_pod_exits(&api_key, &pid, &stop_ref);
                                    }
                                }
                                Err(err) => {
                                    eprintln!(
                                        "[ml-exp runpod autoscale] spawn for {ex_owned} failed: {err}"
                                    );
                                }
                            }
                            active_ref.fetch_sub(1, Ordering::Relaxed);
                        });
                    }
                }
            }
        }
        thread::sleep(poll);
    }
    Ok(())
}

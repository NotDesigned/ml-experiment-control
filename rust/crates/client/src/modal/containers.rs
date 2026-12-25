//! Run supervised Modal containers and scale them with the queue.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_one_modal_container(
    modal_bin: &str,
    server_url: &str,
    gpu_spec: &ModalGpuSpec,
    gpus: u32,
    cpus: u32,
    memory_gb: u32,
    timeout_secs: u64,
    executor: &str,
    work_root: &str,
    agent_token: &str,
    idle_shutdown_minutes: u64,
    once: bool,
    detach: bool,
    image: Option<&str>,
    volume: Option<&str>,
    app_name: &str,
    stop: &AtomicBool,
) -> Result<(), String> {
    if stop.load(Ordering::Relaxed) {
        return Err("interrupted before a container was started".into());
    }
    let modal_gpu_arg = gpu_spec.modal_gpu_arg(gpus);
    let script = render_modal_runner_python(
        app_name,
        server_url,
        executor,
        work_root,
        &modal_gpu_arg,
        f64::from(cpus.max(2)),
        memory_gb.max(8).saturating_mul(1024),
        timeout_secs.clamp(300, 86_400),
        idle_shutdown_minutes,
        once,
        image,
        volume,
    );
    let script = rented::script("ml-exp-modal-", &script)?;

    let mut args = vec!["run".to_owned()];
    if detach {
        args.push("--detach".into());
    }
    args.push(script.to_string_lossy().into_owned());

    rented::note(format_args!(
        "[ml-exp modal] launching serverless container '{app_name}' (gpu={modal_gpu_arg}, executor={executor})..."
    ));
    // Modal stops the app when this command ends, unless it runs with `--detach`.
    let status = Command::new(modal_bin)
        .args(&args)
        .env("ML_EXP_AGENT_TOKEN", agent_token)
        .stdin(Stdio::null())
        .spawn()
        .and_then(|child| rented::wait(child, stop))
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                MODAL_INSTALL_HINT.to_owned()
            } else {
                format!("failed to invoke `{modal_bin} run`: {e}")
            }
        })?;
    if !status.success() {
        return Err(format!(
            "`{modal_bin} run` for '{app_name}' exited with status {:?}",
            status.code()
        ));
    }
    Ok(())
}

fn app_name(executor: &str) -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!("ml-exp-{executor}-{ts}")
}

#[derive(Clone, Debug)]
pub struct ModalUpOptions {
    pub modal_bin: String,
    pub server_url: String,
    pub gpu: String,
    pub gpus: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub timeout_secs: u64,
    pub executor: String,
    pub work_root: String,
    pub image: Option<String>,
    pub volume: Option<String>,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub idle_shutdown_minutes: u64,
    pub once: bool,
    pub detach: bool,
}

pub fn up(client: &Client, opts: ModalUpOptions) -> Result<Value, String> {
    let spec = ModalGpuSpec::parse(&opts.gpu)?;
    let resolved_executor = if opts.executor == "auto" {
        spec.executor_slug.clone()
    } else {
        opts.executor.clone()
    };
    let stop = rented::stop_on_signals("modal")?;
    let (agent_token, _tok_guard) = agent_token::resolve(
        client,
        opts.token_file.as_deref(),
        &opts.token_env,
        "modal",
        json!({"work_root":opts.work_root,"max_gpus":opts.gpus.clamp(1, 8),"max_cpus":128,"max_memory_gb":1024,
            "max_sessions":8,"note":format!("ml-exp agent modal up ({resolved_executor})")}),
        opts.detach,
    )?;
    let app_name = app_name(&resolved_executor);
    run_one_modal_container(
        &opts.modal_bin,
        &opts.server_url,
        &spec,
        opts.gpus,
        opts.cpus,
        opts.memory_gb,
        opts.timeout_secs,
        &resolved_executor,
        &opts.work_root,
        &agent_token,
        opts.idle_shutdown_minutes,
        opts.once,
        opts.detach,
        opts.image.as_deref(),
        opts.volume.as_deref(),
        &app_name,
        &stop,
    )?;
    Ok(json!({
        "app_name": app_name,
        "executor": resolved_executor,
        "gpu": spec.modal_gpu_arg(opts.gpus),
        "reference_price_per_hr_usd": spec.reference_price_per_hr_usd() * f64::from(opts.gpus.max(1)),
        "detached": opts.detach,
    }))
}

#[derive(Clone, Debug)]
pub struct ModalAutoscaleOptions {
    pub modal_bin: String,
    pub server_url: String,
    pub executors: Vec<String>,
    pub max_containers: u32,
    pub cpus: u32,
    pub memory_gb: u32,
    pub timeout_secs: u64,
    pub work_root: String,
    pub image: Option<String>,
    pub volume: Option<String>,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub idle_shutdown_minutes: u64,
    pub poll_secs: u64,
}

pub fn autoscale(client: &Client, opts: ModalAutoscaleOptions) -> Result<(), String> {
    if opts.executors.is_empty() {
        return Err("at least one `modal-*` executor is required for autoscale".into());
    }
    let mut gpu_map: BTreeMap<String, ModalGpuSpec> = BTreeMap::new();
    for ex in &opts.executors {
        ml_exp_core::identity::validate_id(ex)
            .map_err(|_| format!("invalid executor ID '{ex}'"))?;
        gpu_map.insert(ex.clone(), ModalGpuSpec::parse(ex)?);
    }
    // Verify `modal` binary is installed upfront.
    let _ = run_modal_capture(&opts.modal_bin, &["--version".into()])?;

    let stop = rented::stop_on_signals("modal")?;
    let (agent_token, _tok_guard) = agent_token::resolve(
        client,
        opts.token_file.as_deref(),
        &opts.token_env,
        "modal",
        json!({"work_root":opts.work_root,"max_gpus":8,"max_cpus":128,"max_memory_gb":1024,
            "max_sessions":opts.max_containers.max(8),"note":"ml-exp agent modal autoscale"}),
        false,
    )?;

    let mut fleet = Fleet::new(
        "modal",
        &opts.executors,
        opts.max_containers.max(1),
        opts.idle_shutdown_minutes,
        &stop,
    );
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));
    let min_price = gpu_map
        .values()
        .map(ModalGpuSpec::reference_price_per_hr_usd)
        .fold(None::<f64>, |acc, p| Some(acc.map_or(p, |a| a.min(p))));

    rented::note(format_args!(
        "[ml-exp modal autoscale] STANDBY for [{}] (max_containers={}, per-second serverless billing)",
        opts.executors.join(", "),
        opts.max_containers
    ));

    while !stop.load(Ordering::Relaxed) {
        let hb = ProvisionerHeartbeatRequest {
            provider: "modal-serverless".into(),
            executors: opts.executors.clone(),
            balance_cu: None,
            usage_rate_hr: None,
            balance_usd: None,
            price_per_hr_usd: min_price,
            active_vms: fleet.active(),
            max_vms: opts.max_containers.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            rented::note(format_args!(
                "[ml-exp modal autoscale] heartbeat warning: {err}"
            ));
        }

        let agents = client.get("/api/agents").unwrap_or_default();
        for executor in fleet.wanted(&agents) {
            if fleet.full() {
                break;
            }
            let Some(spec) = gpu_map.get(&executor).cloned() else {
                continue;
            };
            let (opts, token, stop) = (opts.clone(), agent_token.clone(), Arc::clone(&stop));
            fleet.start(app_name(&executor), executor, move |name, executor| {
                run_one_modal_container(
                    &opts.modal_bin,
                    &opts.server_url,
                    &spec,
                    1,
                    opts.cpus,
                    opts.memory_gb,
                    opts.timeout_secs,
                    executor,
                    &opts.work_root,
                    &token,
                    opts.idle_shutdown_minutes,
                    true,
                    false,
                    opts.image.as_deref(),
                    opts.volume.as_deref(),
                    name,
                    &stop,
                )
            });
        }
        rented::pause(&stop, poll);
    }
    Ok(())
}

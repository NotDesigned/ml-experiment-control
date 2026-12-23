//! Run supervised Modal containers and scale them with the queue.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_or_mint_modal_token<'a>(
    client: &'a Client,
    token_file: Option<&PathBuf>,
    token_env: &str,
    work_root: &str,
    max_gpus: u32,
    max_sessions: u32,
    keep_token: bool,
    note: &str,
) -> Result<(String, EphemeralTokenGuard<'a>), String> {
    if let Some(path) = token_file {
        let tok = fs::read_to_string(path)
            .map_err(|e| format!("failed to read token file {}: {e}", path.display()))?
            .trim()
            .to_owned();
        if tok.is_empty() {
            return Err(format!("token file {} is empty", path.display()));
        }
        return Ok((
            tok,
            EphemeralTokenGuard {
                client,
                token_id: None,
            },
        ));
    }
    if let Ok(tok) = std::env::var(token_env) {
        let trimmed = tok.trim().to_owned();
        if !trimmed.is_empty() {
            return Ok((
                trimmed,
                EphemeralTokenGuard {
                    client,
                    token_id: None,
                },
            ));
        }
    }
    let resp = client
        .post(
            "/api/agents/tokens",
            &json!({
                "executor_prefix": "modal-",
                "work_root": work_root,
                "max_gpus": max_gpus.clamp(1, 8),
                "max_cpus": 128,
                "max_memory_gb": 1024,
                "max_sessions": max_sessions.max(8),
                "ephemeral": true,
                "note": note,
            }),
        )
        .map_err(|e| format!("failed to auto-mint scoped modal-* agent token: {e}"))?;
    let tok = resp["token"]
        .as_str()
        .ok_or_else(|| "server response missing agent token".to_owned())?
        .to_owned();
    let tid = if keep_token {
        None
    } else {
        resp["token_id"].as_str().map(str::to_owned)
    };
    Ok((
        tok,
        EphemeralTokenGuard {
            client,
            token_id: tid,
        },
    ))
}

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
) -> Result<String, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let app_name = format!("ml-exp-{executor}-{ts}");
    let modal_gpu_arg = gpu_spec.modal_gpu_arg(gpus);
    let script = render_modal_runner_python(
        &app_name,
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
    let tmp_path =
        std::env::temp_dir().join(format!("ml-exp-modal-{}-{ts}.py", std::process::id()));
    fs::write(&tmp_path, script)
        .map_err(|e| format!("failed to write temporary Modal runner: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    let _tmp_guard = TempScript(tmp_path.clone());

    let mut args = vec!["run".to_owned()];
    if detach {
        args.push("--detach".into());
    }
    args.push(tmp_path.to_string_lossy().into_owned());

    eprintln!(
        "[ml-exp modal] launching serverless container '{app_name}' (gpu={modal_gpu_arg}, executor={executor})..."
    );
    let status = Command::new(modal_bin)
        .args(&args)
        .env("ML_EXP_AGENT_TOKEN", agent_token)
        .stdin(Stdio::null())
        .status()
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
    Ok(app_name)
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
    let (agent_token, _tok_guard) = resolve_or_mint_modal_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        opts.gpus,
        8,
        opts.detach,
        &format!("ml-exp agent modal up ({resolved_executor})"),
    )?;
    let app_name = run_one_modal_container(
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

    let (agent_token, _tok_guard) = resolve_or_mint_modal_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        8,
        opts.max_containers.max(8),
        false,
        "ml-exp agent modal autoscale",
    )?;

    let active_containers = Arc::new(AtomicU32::new(0));
    let mut last_spawn_by_exec: BTreeMap<String, Instant> = BTreeMap::new();
    let poll = Duration::from_secs(opts.poll_secs.clamp(5, 60));
    let min_price = gpu_map
        .values()
        .map(ModalGpuSpec::reference_price_per_hr_usd)
        .fold(None::<f64>, |acc, p| Some(acc.map_or(p, |a| a.min(p))));

    eprintln!(
        "[ml-exp modal autoscale] STANDBY for [{}] (max_containers={}, per-second serverless billing)",
        opts.executors.join(", "),
        opts.max_containers
    );

    loop {
        let current_active = active_containers.load(Ordering::Relaxed);
        let hb = ProvisionerHeartbeatRequest {
            provider: "modal-serverless".into(),
            executors: opts.executors.clone(),
            balance_cu: None,
            usage_rate_hr: None,
            balance_usd: None,
            price_per_hr_usd: min_price,
            active_vms: current_active,
            max_vms: opts.max_containers.max(1),
            ttl_secs: (opts.poll_secs.clamp(5, 60) * 3).max(45),
            work_root: Some(opts.work_root.clone()),
        };
        if let Err(err) = client.post(
            "/api/agents/provisioner/heartbeat",
            &serde_json::to_value(&hb).unwrap_or(Value::Null),
        ) {
            eprintln!("[ml-exp modal autoscale] heartbeat warning: {err}");
        }

        if let Ok(agents_doc) = client.get("/api/agents") {
            if let Some(arr) = agents_doc["agents"].as_array() {
                for row in arr {
                    let Some(ex_id) = row["executor_id"].as_str() else {
                        continue;
                    };
                    let Some(spec) = gpu_map.get(ex_id).cloned() else {
                        continue;
                    };
                    let queued = row["queued_jobs"].as_u64().unwrap_or(0);
                    let sessions = row["session_count"].as_u64().unwrap_or(0);
                    if queued == 0 || sessions >= queued {
                        continue;
                    }
                    if active_containers.load(Ordering::Relaxed) >= opts.max_containers.max(1) {
                        break;
                    }
                    if last_spawn_by_exec
                        .get(ex_id)
                        .is_some_and(|t| t.elapsed() < Duration::from_secs(20))
                    {
                        continue;
                    }
                    last_spawn_by_exec.insert(ex_id.to_owned(), Instant::now());
                    active_containers.fetch_add(1, Ordering::Relaxed);

                    let modal_bin = opts.modal_bin.clone();
                    let server_url = opts.server_url.clone();
                    let work_root = opts.work_root.clone();
                    let image = opts.image.clone();
                    let volume = opts.volume.clone();
                    let cpus = opts.cpus;
                    let memory_gb = opts.memory_gb;
                    let timeout_secs = opts.timeout_secs;
                    let idle_mins = opts.idle_shutdown_minutes;
                    let token = agent_token.clone();
                    let ex_owned = ex_id.to_owned();
                    let active_ref = Arc::clone(&active_containers);
                    thread::spawn(move || {
                        if let Err(err) = run_one_modal_container(
                            &modal_bin,
                            &server_url,
                            &spec,
                            1,
                            cpus,
                            memory_gb,
                            timeout_secs,
                            &ex_owned,
                            &work_root,
                            &token,
                            idle_mins,
                            true,
                            false,
                            image.as_deref(),
                            volume.as_deref(),
                        ) {
                            eprintln!(
                                "[ml-exp modal autoscale] container for {ex_owned} failed: {err}"
                            );
                        }
                        active_ref.fetch_sub(1, Ordering::Relaxed);
                    });
                }
            }
        }
        thread::sleep(poll);
    }
}

//! Deploy one Pod and wait for it.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn deploy_pod(
    api_key: &str,
    pod_name: &str,
    gpu_type_id: &str,
    gpu_count: u32,
    spot: bool,
    bid_per_gpu: Option<f64>,
    cloud: RunPodCloudKind,
    image: &str,
    container_disk_gb: u32,
    volume_gb: u32,
    server_url: &str,
    executor: &str,
    work_root: &str,
    agent_token: &str,
    idle_shutdown_minutes: u64,
    once: bool,
    keep: bool,
) -> Result<Value, String> {
    let http = http_client()?;
    let script = render_pod_bootstrap_shell(
        server_url,
        executor,
        work_root,
        idle_shutdown_minutes,
        once,
        pod_name,
        keep,
    );
    // RunPod GraphQL `dockerArgs` executes via container entrypoint or `bash -lc "..."`.
    let docker_args = format!("bash -lc {}", serde_json::to_string(&script).unwrap());
    let env_list = json!([
        { "key": "ML_EXP_AGENT_TOKEN", "value": agent_token },
        { "key": "PYTHONUNBUFFERED", "value": "1" },
    ]);

    if spot {
        let bid = bid_per_gpu.ok_or_else(|| {
            format!("no Spot bid price available for '{gpu_type_id}'; pass `--max-bid <USD>`")
        })?;
        let mutation = r#"
            mutation MlExpDeploySpot($input: PodRentInterruptableInput!) {
                podRentInterruptable(input: $input) {
                    id
                    desiredStatus
                    costPerHr
                    machine { gpuDisplayName }
                }
            }
        "#;
        let data = graphql_call(
            &http,
            RUNPOD_GRAPHQL_URL,
            api_key,
            mutation,
            json!({
                "input": {
                    "name": pod_name,
                    "gpuTypeId": gpu_type_id,
                    "gpuCount": gpu_count.max(1),
                    "bidPerGpu": bid,
                    "cloudType": cloud.graphql_enum(),
                    "imageName": image,
                    "containerDiskInGb": container_disk_gb.max(20),
                    "volumeInGb": volume_gb,
                    "volumeMountPath": "/workspace",
                    "dockerArgs": docker_args,
                    "env": env_list,
                }
            }),
        )?;
        Ok(data["podRentInterruptable"].clone())
    } else {
        let mutation = r#"
            mutation MlExpDeployOnDemand($input: PodFindAndDeployOnDemandInput!) {
                podFindAndDeployOnDemand(input: $input) {
                    id
                    desiredStatus
                    costPerHr
                    machine { gpuDisplayName }
                }
            }
        "#;
        let data = graphql_call(
            &http,
            RUNPOD_GRAPHQL_URL,
            api_key,
            mutation,
            json!({
                "input": {
                    "name": pod_name,
                    "gpuTypeId": gpu_type_id,
                    "gpuCount": gpu_count.max(1),
                    "cloudType": cloud.graphql_enum(),
                    "imageName": image,
                    "containerDiskInGb": container_disk_gb.max(20),
                    "volumeInGb": volume_gb,
                    "volumeMountPath": "/workspace",
                    "dockerArgs": docker_args,
                    "env": env_list,
                }
            }),
        )?;
        Ok(data["podFindAndDeployOnDemand"].clone())
    }
}

/// How long a Pod may take to load its image and connect.
pub(super) const CONNECT_LIMIT: Duration = Duration::from_secs(3600);

/// Wait until the Pod is gone, its agent is gone, or an interrupt. `connect` limits the wait
/// for an agent that never appears.
pub(super) fn wait_until_pod_exits(
    client: &Client,
    api_key: &str,
    pod_id: &str,
    pod_name: &str,
    connect: Option<Duration>,
    stop: &AtomicBool,
) -> Result<(), String> {
    let http = http_client()?;
    let started = Instant::now();
    let mut contact = Contact::new(connect);
    while rented::pause(stop, Duration::from_secs(10)) {
        match pod_status(&http, api_key, pod_id) {
            Ok(None) => return Ok(()),
            Ok(Some(status))
                if matches!(status.as_str(), "EXITED" | "TERMINATED" | "STOPPED")
                    && started.elapsed() >= Duration::from_secs(20) =>
            {
                return Ok(());
            }
            _ => {}
        }
        let agents = client.get("/api/agents").ok();
        let listed = agents.map(|agents| rented::listed(&agents, pod_name));
        if contact.lost(listed, Instant::now()) {
            return Ok(());
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct RunPodUpOptions {
    pub api_key: String,
    pub server_url: String,
    pub gpu: String,
    pub gpus: u32,
    pub spot: bool,
    pub max_bid: Option<f64>,
    pub cloud: RunPodCloudKind,
    pub image: String,
    pub container_disk_gb: u32,
    pub volume_gb: u32,
    pub executor: String,
    pub work_root: String,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub idle_shutdown_minutes: u64,
    pub once: bool,
    pub detach: bool,
    pub keep: bool,
}

pub fn up(client: &Client, opts: RunPodUpOptions) -> Result<Value, String> {
    let quotes = fetch_quotes(&opts.api_key, opts.gpus, opts.cloud)?;
    let chosen = select_best_gpu_quote(&quotes, &opts.gpu, opts.spot, opts.cloud).ok_or_else(
        || {
            format!(
                "no in-stock RunPod GPU matched '{}' (run `ml-exp agent runpod quote` to inspect live stock)",
                opts.gpu
            )
        },
    )?;
    let bid_price = if opts.spot {
        match (opts.max_bid, chosen.spot_usd_hr) {
            (Some(cap), Some(min_bid)) if min_bid > cap => {
                return Err(format!(
                    "current minimum Spot bid for '{}' is ${min_bid:.2}/hr, exceeding `--max-bid {cap:.2}`",
                    chosen.gpu_type_id
                ));
            }
            (Some(cap), _) => Some(cap),
            (None, Some(min_bid)) => Some((min_bid * 1.05 * 100.0).ceil() / 100.0),
            (None, None) => None,
        }
    } else {
        None
    };

    let resolved_executor = if opts.executor == "auto" {
        chosen.executor_slug.clone()
    } else {
        opts.executor.clone()
    };
    let keep_pod = opts.keep || opts.detach;
    let stop = rented::stop_on_signals("runpod")?;
    let (agent_token, mut tok_guard) = agent_token::resolve(
        client,
        opts.token_file.as_deref(),
        &opts.token_env,
        "runpod",
        json!({"work_root":opts.work_root,"max_gpus":opts.gpus.clamp(1, 8),"max_cpus":128,"max_memory_gb":1024,
            "max_sessions":4,"note":format!("ml-exp agent runpod up ({resolved_executor})")}),
        false,
    )?;
    if stop.load(Ordering::Relaxed) {
        return Err("interrupted before a Pod was rented".into());
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let pod_name = format!("ml-exp-{resolved_executor}-{ts}");
    rented::note(format_args!(
        "[ml-exp runpod] launching {}x {} ({}, executor={})...",
        opts.gpus.max(1),
        chosen.gpu_type_id,
        if opts.spot {
            format!("Spot bid ${:.2}/GPU-hr", bid_price.unwrap_or(0.0))
        } else {
            format!(
                "On-Demand ${:.2}/GPU-hr",
                chosen.on_demand_usd_hr.unwrap_or(0.0)
            )
        },
        resolved_executor
    ));
    let pod = deploy_pod(
        &opts.api_key,
        &pod_name,
        &chosen.gpu_type_id,
        opts.gpus,
        opts.spot,
        bid_price,
        opts.cloud,
        &opts.image,
        opts.container_disk_gb,
        opts.volume_gb,
        &opts.server_url,
        &resolved_executor,
        &opts.work_root,
        &agent_token,
        opts.idle_shutdown_minutes,
        opts.once,
        opts.keep,
    )?;
    let pod_id = pod["id"]
        .as_str()
        .ok_or_else(|| format!("RunPod deploy response missing pod id: {pod}"))?
        .to_owned();
    let _pod_guard = PodGuard {
        api_key: opts.api_key.clone(),
        pod_id: pod_id.clone(),
        keep: keep_pod,
    };
    if keep_pod {
        // The Pod outlives this command, and its agent needs the token.
        tok_guard.minted = None;
    }
    rented::note(format_args!(
        "[ml-exp runpod] Pod '{}' deployed -> executor '{}' (cost=${:.2}/hr)",
        pod_id,
        resolved_executor,
        pod["costPerHr"].as_f64().unwrap_or(0.0)
    ));
    if !opts.detach {
        // The server that this client asks lists the agent only if the agent reports there.
        let connect = (opts.server_url == client.base_url()).then_some(CONNECT_LIMIT);
        wait_until_pod_exits(client, &opts.api_key, &pod_id, &pod_name, connect, &stop)?;
        if stop.load(Ordering::Relaxed) {
            return Err("interrupted".into());
        }
    }
    Ok(json!({
        "pod_id": pod_id,
        "name": pod_name,
        "executor": resolved_executor,
        "gpu_type_id": chosen.gpu_type_id,
        "gpus": opts.gpus.max(1),
        "spot": opts.spot,
        "cost_per_hr_usd": pod["costPerHr"],
        "detached": opts.detach,
    }))
}

#[derive(Clone, Debug)]
pub struct RunPodAutoscaleOptions {
    pub api_key: String,
    pub server_url: String,
    pub executors: Vec<String>,
    pub spot: bool,
    pub max_bid: Option<f64>,
    pub cloud: RunPodCloudKind,
    pub image: String,
    pub container_disk_gb: u32,
    pub max_pods: u32,
    pub min_balance_usd: f64,
    pub work_root: String,
    pub token_env: String,
    pub token_file: Option<PathBuf>,
    pub idle_shutdown_minutes: u64,
    pub poll_secs: u64,
}

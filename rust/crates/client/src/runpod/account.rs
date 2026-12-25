//! Quotes, account usage, Pod lists and guards.
use super::*;

pub fn quote_view(
    api_key: &str,
    filter: Option<&str>,
    gpu_count: u32,
    cloud: RunPodCloudKind,
) -> Result<Value, String> {
    let mut quotes = fetch_quotes(api_key, gpu_count, cloud)?;
    if let Some(f) = filter.map(str::trim).filter(|s| !s.is_empty()) {
        let lower = f.to_ascii_lowercase();
        let slug = format!("runpod-{}", normalize_gpu_query_slug(f));
        quotes.retain(|q| {
            q.executor_slug == slug
                || q.gpu_type_id.to_ascii_lowercase().contains(&lower)
                || q.display_name.to_ascii_lowercase().contains(&lower)
        });
    }
    let items: Vec<Value> = quotes
        .iter()
        .map(|q| {
            json!({
                "gpu_type_id": q.gpu_type_id,
                "display_name": q.display_name,
                "memory_gb": q.memory_gb,
                "executor": q.executor_slug,
                "stock_status": q.stock_status,
                "on_demand_usd_hr": q.on_demand_usd_hr,
                "spot_usd_hr": q.spot_usd_hr,
                "secure_cloud": q.secure_available,
                "community_cloud": q.community_available,
            })
        })
        .collect();
    Ok(json!({
        "provider": "runpod",
        "gpu_count": gpu_count.max(1),
        "quotes": items,
    }))
}

pub fn format_quotes(v: &Value) -> String {
    let items = v["quotes"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    if items.is_empty() {
        return "No matching RunPod GPUs currently in stock.".into();
    }
    let headers = vec![
        "EXECUTOR".into(),
        "RUNPOD_GPU_ID".into(),
        "VRAM".into(),
        "STOCK".into(),
        "ON_DEMAND".into(),
        "SPOT".into(),
    ];
    let mut rows = Vec::with_capacity(items.len());
    for q in items {
        let od = q["on_demand_usd_hr"]
            .as_f64()
            .map(|p| format!("${p:.2}/hr"))
            .unwrap_or_else(|| "-".into());
        let sp = q["spot_usd_hr"]
            .as_f64()
            .map(|p| format!("${p:.2}/hr"))
            .unwrap_or_else(|| "-".into());
        rows.push(vec![
            q["executor"].as_str().unwrap_or("-").to_owned(),
            q["gpu_type_id"].as_str().unwrap_or("-").to_owned(),
            format!("{} GB", q["memory_gb"].as_u64().unwrap_or(0)),
            q["stock_status"].as_str().unwrap_or("-").to_owned(),
            od,
            sp,
        ]);
    }
    fmt_table(&headers, &rows)
}

#[derive(Clone, Debug, Default)]
pub struct RunPodAccountSnapshot {
    pub balance_usd: Option<f64>,
    pub spend_per_hr_usd: Option<f64>,
    pub pods: Vec<Value>,
}

pub fn fetch_account(api_key: &str) -> Result<RunPodAccountSnapshot, String> {
    let http = http_client()?;
    let query = r#"
        query MlExpMyself {
            myself {
                clientBalance
                currentSpendPerHr
                pods {
                    id
                    name
                    desiredStatus
                    gpuCount
                    costPerHr
                    podType
                    machine {
                        gpuDisplayName
                    }
                }
            }
        }
    "#;
    let data = graphql_call(&http, RUNPOD_GRAPHQL_URL, api_key, query, json!({}))?;
    let me = &data["myself"];
    Ok(RunPodAccountSnapshot {
        balance_usd: me.get("clientBalance").and_then(Value::as_f64),
        spend_per_hr_usd: me.get("currentSpendPerHr").and_then(Value::as_f64),
        pods: me
            .get("pods")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
    })
}

pub fn usage_view(api_key: &str) -> Result<Value, String> {
    let snap = fetch_account(api_key)?;
    Ok(json!({
        "provider": "runpod",
        "balance_usd": snap.balance_usd,
        "spend_per_hr_usd": snap.spend_per_hr_usd,
        "active_pods": snap.pods.len(),
        "pods": snap.pods,
    }))
}

pub fn format_usage(v: &Value) -> String {
    let bal = v["balance_usd"]
        .as_f64()
        .map(|b| format!("${b:.2}"))
        .unwrap_or_else(|| "-".into());
    let burn = v["spend_per_hr_usd"]
        .as_f64()
        .map(|r| format!("${r:.2}/hr"))
        .unwrap_or_else(|| "-".into());
    let pods = v["active_pods"].as_u64().unwrap_or(0);
    format!("RunPod Balance: {bal} · Burn Rate: {burn} · Active Pods: {pods}")
}

pub fn list_pods_view(client: &Client, api_key: &str) -> Result<Value, String> {
    let snap = fetch_account(api_key)?;
    let agents = client
        .get("/api/agents")
        .map_err(|e| format!("failed to query ml-exp agents: {e}"))?;
    Ok(json!({
        "balance_usd": snap.balance_usd,
        "spend_per_hr_usd": snap.spend_per_hr_usd,
        "runpod_pods": snap.pods,
        "agents": agents["agents"],
    }))
}

pub fn format_pods_view(v: &Value) -> String {
    let mut out = format!(
        "{}\n\n",
        format_usage(&json!({
            "balance_usd": v["balance_usd"],
            "spend_per_hr_usd": v["spend_per_hr_usd"],
            "active_pods": v["runpod_pods"].as_array().map_or(0, Vec::len),
        }))
    );
    let pods = v["runpod_pods"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if pods.is_empty() {
        out.push_str("No active RunPod instances.\n");
    } else {
        let headers = vec![
            "POD_ID".into(),
            "NAME".into(),
            "GPU".into(),
            "COUNT".into(),
            "TYPE".into(),
            "COST".into(),
            "STATUS".into(),
        ];
        let mut rows = Vec::with_capacity(pods.len());
        for p in pods {
            rows.push(vec![
                p["id"].as_str().unwrap_or("-").to_owned(),
                p["name"].as_str().unwrap_or("-").to_owned(),
                p.pointer("/machine/gpuDisplayName")
                    .and_then(Value::as_str)
                    .unwrap_or("-")
                    .to_owned(),
                p["gpuCount"].as_u64().unwrap_or(1).to_string(),
                p["podType"].as_str().unwrap_or("-").to_owned(),
                p["costPerHr"]
                    .as_f64()
                    .map(|c| format!("${c:.2}/hr"))
                    .unwrap_or_else(|| "-".into()),
                p["desiredStatus"].as_str().unwrap_or("-").to_owned(),
            ]);
        }
        out.push_str(&fmt_table(&headers, &rows));
        out.push('\n');
    }
    out.push('\n');
    out.push_str(&crate::agent::format_agent_list(v));
    out
}

pub fn terminate_pod(api_key: &str, pod_id: &str) -> Result<(), String> {
    let http = http_client()?;
    let mutation = r#"
        mutation MlExpTerminatePod($input: PodTerminateInput!) {
            podTerminate(input: $input)
        }
    "#;
    graphql_call(
        &http,
        RUNPOD_GRAPHQL_URL,
        api_key,
        mutation,
        json!({ "input": { "podId": pod_id } }),
    )?;
    Ok(())
}

pub fn stop_pods(api_key: &str, pod_ids: &[String], stop_all: bool) -> Result<Value, String> {
    let targets: Vec<String> = if stop_all {
        fetch_account(api_key)?
            .pods
            .into_iter()
            .filter(|p| p["name"].as_str().is_some_and(|n| n.starts_with("ml-exp-")))
            .filter_map(|p| p["id"].as_str().map(str::to_owned))
            .collect()
    } else {
        pod_ids.to_vec()
    };
    let mut terminated = Vec::new();
    let mut errors = Vec::new();
    for id in targets {
        match terminate_pod(api_key, &id) {
            Ok(()) => terminated.push(id),
            Err(err) => errors.push(json!({"pod_id": id, "error": err})),
        }
    }
    Ok(json!({
        "terminated": terminated,
        "errors": errors,
    }))
}

/// Build the secret-free container bootstrap bash command for a RunPod GPU Pod.
/// `ML_EXP_AGENT_TOKEN` is injected via RunPod's private `env` array, never in argv/dockerArgs.
pub fn render_pod_bootstrap_shell(
    server_url: &str,
    executor: &str,
    work_root: &str,
    idle_shutdown_minutes: u64,
    once: bool,
    pod_name: &str,
    keep: bool,
) -> String {
    let server = server_url.trim_end_matches('/');
    let once_flag = if once { " --once" } else { "" };
    // RunPod starts an ended container again and bills it, so the Pod has to delete itself.
    // Both spellings of `runpodctl` are in use. If neither works the agent stays gone, and
    // the client that watches this Pod terminates it.
    let end = if keep {
        ""
    } else {
        "trap 'set +eu; runpodctl pod delete $RUNPOD_POD_ID || runpodctl remove pod $RUNPOD_POD_ID; sleep infinity' EXIT; "
    };
    format!(
        "set -euo pipefail; {end}\
         mkdir -p '{work_root}' && chmod 700 '{work_root}'; \
         curl -fsSL -H \"Authorization: Bearer $ML_EXP_AGENT_TOKEN\" '{server}/api/agent/v1/worker-binary' -o /tmp/ml-exp-worker-rs; \
         chmod +x /tmp/ml-exp-worker-rs; \
         /tmp/ml-exp-worker-rs agent --server '{server}' --executor '{executor}' --work-root '{work_root}' --ephemeral --idle-shutdown-minutes {idle_shutdown_minutes}{once_flag} --label provisioner=runpod --label machine={pod_name}"
    )
}

/// What RunPod wants the Pod to be, or `None` when the Pod is gone.
pub(super) fn pod_status(
    http: &reqwest::blocking::Client,
    api_key: &str,
    pod_id: &str,
) -> Result<Option<String>, String> {
    let query = r#"
        query MlExpPodStatus($podId: String!) {
            pod(input: { podId: $podId }) {
                id
                desiredStatus
            }
        }
    "#;
    let variables = json!({ "podId": pod_id });
    let data = graphql_call(http, RUNPOD_GRAPHQL_URL, api_key, query, variables)?;
    match data.get("pod") {
        Some(Value::Null) => Ok(None),
        Some(pod) => Ok(Some(pod["desiredStatus"].as_str().unwrap_or("").to_owned())),
        None => Err("RunPod API gave no Pod status".into()),
    }
}

pub(super) struct PodGuard {
    pub(super) api_key: String,
    pub(super) pod_id: String,
    pub(super) keep: bool,
}

impl Drop for PodGuard {
    fn drop(&mut self) {
        let Self {
            api_key,
            pod_id,
            keep,
        } = &*self;
        if *keep {
            return;
        }
        rented::note(format_args!(
            "[ml-exp runpod] terminating RunPod instance '{pod_id}' so billing stops immediately..."
        ));
        rented::release(
            &format!("RunPod instance '{pod_id}'"),
            &format!("ml-exp agent runpod down {pod_id}"),
            || {
                terminate_pod(api_key, pod_id).or_else(|error| {
                    // It may have deleted itself already.
                    match http_client().and_then(|http| pod_status(&http, api_key, pod_id)) {
                        Ok(None) => Ok(()),
                        _ => Err(error),
                    }
                })
            },
        );
    }
}

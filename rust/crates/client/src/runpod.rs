//! Native RunPod GPU Cloud provisioner, live marketplace quote client, and queue-driven
//! auto-scaler (`ml-exp agent runpod quote | usage | ls | up | down | autoscale`).
//!
//! Talks directly to RunPod's official GraphQL API (`https://api.runpod.io/graphql`) over
//! pure Rust HTTPS — zero external CLI required — supporting both On-Demand (`dedicated`)
//! and Spot / Interruptible (`--spot`) multi-GPU Pods (`H100`, `H200`, `B200`, `A100`,
//! `L40S`, `L4`, `RTX 5090`, `RTX 4090`, etc.) paired with the `ml-exp` Reverse-Pull Agent
//! protocol and automatic `podTerminate` teardown on completion so zero idle cents leak.
use crate::Client;
use crate::presentation::fmt_table;
use ml_exp_core::cloud::agent::{ProvisionerHeartbeatRequest, gpu_model_slug};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const RUNPOD_GRAPHQL_URL: &str = "https://api.runpod.io/graphql";
pub const DEFAULT_RUNPOD_WORK_ROOT: &str = "/workspace/ml-exp";
pub const DEFAULT_RUNPOD_IMAGE: &str = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04";
pub const RUNPOD_KEY_HINT: &str = "RunPod API key not found.\nExport `RUNPOD_API_KEY=<your_key>` (from https://www.runpod.io/console/user/settings), pass `--api-key`, or configure `~/.runpod/config.toml`.";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunPodCloudKind {
    #[default]
    All,
    Secure,
    Community,
}

impl RunPodCloudKind {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" | "any" => Ok(Self::All),
            "secure" => Ok(Self::Secure),
            "community" => Ok(Self::Community),
            other => Err(format!(
                "unsupported RunPod cloud type '{other}' (expected `secure`, `community`, or `all`)"
            )),
        }
    }

    pub fn graphql_enum(self) -> &'static str {
        match self {
            Self::All => "ALL",
            Self::Secure => "SECURE",
            Self::Community => "COMMUNITY",
        }
    }
}

/// Resolve a RunPod API key from an explicit flag, `RUNPOD_API_KEY`, or `~/.runpod/config.toml`.
pub fn resolve_api_key(explicit: Option<&str>) -> Result<String, String> {
    if let Some(k) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(k.to_owned());
    }
    if let Ok(env_k) = std::env::var("RUNPOD_API_KEY") {
        let trimmed = env_k.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from);
    if let Some(home_dir) = home {
        let cfg_path = home_dir.join(".runpod").join("config.toml");
        if let Ok(text) = fs::read_to_string(cfg_path) {
            if let Some(parsed) = parse_runpod_config_apikey(&text) {
                return Ok(parsed);
            }
        }
    }
    Err(RUNPOD_KEY_HINT.into())
}

pub fn parse_runpod_config_apikey(toml_text: &str) -> Option<String> {
    for line in toml_text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') || trimmed.is_empty() {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        if matches!(k.trim().to_ascii_lowercase().as_str(), "apikey" | "api_key") {
            let unquoted = v.trim().trim_matches('"').trim_matches('\'').trim();
            if !unquoted.is_empty() {
                return Some(unquoted.to_owned());
            }
        }
    }
    None
}

fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| format!("failed to build RunPod HTTP client: {e}"))
}

fn graphql_call(
    http: &reqwest::blocking::Client,
    endpoint: &str,
    api_key: &str,
    query: &str,
    variables: Value,
) -> Result<Value, String> {
    use std::io::Read;
    let payload = serde_json::to_vec(&json!({
        "query": query,
        "variables": variables,
    }))
    .map_err(|e| format!("failed to encode RunPod GraphQL payload: {e}"))?;
    let resp = http
        .post(endpoint)
        .bearer_auth(api_key)
        .header("content-type", "application/json")
        .header("user-agent", concat!("ml-exp/", env!("CARGO_PKG_VERSION")))
        .body(payload)
        .send()
        .map_err(|e| format!("RunPod API request failed: {}", e.without_url()))?;
    let status = resp.status();
    let mut raw = Vec::new();
    resp.take(8 * 1024 * 1024)
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed reading RunPod API response (HTTP {status}): {e}"))?;
    let body: Value = serde_json::from_slice(&raw)
        .map_err(|e| format!("invalid JSON from RunPod API (HTTP {status}): {e}"))?;
    if let Some(errs) = body.get("errors").and_then(Value::as_array) {
        if !errs.is_empty() {
            let msg = errs
                .iter()
                .filter_map(|e| e.get("message").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!("RunPod API error: {msg}"));
        }
    }
    if !status.is_success() {
        return Err(format!("RunPod API returned HTTP {status}"));
    }
    Ok(body["data"].clone())
}

#[derive(Clone, Debug, PartialEq)]
pub struct RunPodGpuQuote {
    pub gpu_type_id: String,
    pub display_name: String,
    pub memory_gb: u64,
    pub executor_slug: String,
    pub stock_status: String,
    pub on_demand_usd_hr: Option<f64>,
    pub spot_usd_hr: Option<f64>,
    pub secure_available: bool,
    pub community_available: bool,
}

/// Normalize a user GPU query (`H100`, `4090`, `rtx5090`, `runpod-a100`) to a canonical slug.
pub fn normalize_gpu_query_slug(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("runpod-")
        .or_else(|| trimmed.strip_prefix("RUNPOD-"))
        .unwrap_or(trimmed);
    gpu_model_slug(stripped)
}

/// Match a user GPU selector (exact RunPod `gpuTypeId`, slug like `h100`/`rtx4090`, or substring)
/// against available RunPod GPU quotes, preferring in-stock lowest On-Demand/Spot price.
pub fn select_best_gpu_quote<'a>(
    quotes: &'a [RunPodGpuQuote],
    query: &str,
    spot: bool,
    cloud: RunPodCloudKind,
) -> Option<&'a RunPodGpuQuote> {
    let q_trim = query.trim();
    let q_lower = q_trim.to_ascii_lowercase();
    let wanted_slug = normalize_gpu_query_slug(q_trim);

    let cloud_ok = |g: &RunPodGpuQuote| match cloud {
        RunPodCloudKind::All => g.secure_available || g.community_available,
        RunPodCloudKind::Secure => g.secure_available,
        RunPodCloudKind::Community => g.community_available,
    };
    let price_of = |g: &RunPodGpuQuote| {
        if spot {
            g.spot_usd_hr.or(g.on_demand_usd_hr)
        } else {
            g.on_demand_usd_hr
        }
    };

    let mut candidates: Vec<&RunPodGpuQuote> = quotes
        .iter()
        .filter(|g| cloud_ok(g) && price_of(g).is_some_and(|p| p > 0.0))
        .filter(|g| {
            g.gpu_type_id.eq_ignore_ascii_case(q_trim)
                || g.display_name.eq_ignore_ascii_case(q_trim)
                || g.executor_slug == format!("runpod-{wanted_slug}")
                || g.gpu_type_id.to_ascii_lowercase().contains(&q_lower)
                || g.display_name.to_ascii_lowercase().contains(&q_lower)
        })
        .collect();

    candidates.sort_by(|a, b| {
        let rank_stock = |s: &str| match s.to_ascii_uppercase().as_str() {
            "HIGH" => 0,
            "MEDIUM" => 1,
            "LOW" => 2,
            "" | "-" => 3,
            _ => 4,
        };
        let exact_a = a.gpu_type_id.eq_ignore_ascii_case(q_trim);
        let exact_b = b.gpu_type_id.eq_ignore_ascii_case(q_trim);
        exact_b
            .cmp(&exact_a)
            .then_with(|| rank_stock(&a.stock_status).cmp(&rank_stock(&b.stock_status)))
            .then_with(|| b.memory_gb.cmp(&a.memory_gb))
            .then_with(|| {
                let pa = price_of(a).unwrap_or(f64::MAX);
                let pb = price_of(b).unwrap_or(f64::MAX);
                pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    candidates.into_iter().next()
}

pub fn parse_gpu_types_data(data: &Value, cloud: RunPodCloudKind) -> Vec<RunPodGpuQuote> {
    let Some(arr) = data.get("gpuTypes").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let Some(id) = item.get("id").and_then(Value::as_str) else {
            continue;
        };
        let display = item
            .get("displayName")
            .and_then(Value::as_str)
            .unwrap_or(id)
            .to_owned();
        let mem = item.get("memoryInGb").and_then(Value::as_u64).unwrap_or(0);
        let secure_avail = item
            .get("secureCloud")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let comm_avail = item
            .get("communityCloud")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !secure_avail && !comm_avail {
            continue;
        }
        let sec_price = item
            .get("securePrice")
            .and_then(Value::as_f64)
            .filter(|&p| p > 0.0);
        let comm_price = item
            .get("communityPrice")
            .and_then(Value::as_f64)
            .filter(|&p| p > 0.0);
        let sec_spot = item
            .get("secureSpotPrice")
            .and_then(Value::as_f64)
            .filter(|&p| p > 0.0);
        let comm_spot = item
            .get("communitySpotPrice")
            .and_then(Value::as_f64)
            .filter(|&p| p > 0.0);
        let lowest = item.get("lowestPrice");
        let low_unint = lowest
            .and_then(|l| l.get("uninterruptablePrice"))
            .and_then(Value::as_f64)
            .filter(|&p| p > 0.0);
        let low_bid = lowest
            .and_then(|l| l.get("minimumBidPrice"))
            .and_then(Value::as_f64)
            .filter(|&p| p > 0.0);
        let stock = lowest
            .and_then(|l| l.get("stockStatus"))
            .and_then(Value::as_str)
            .unwrap_or("-")
            .to_owned();

        let (on_demand, spot) = match cloud {
            RunPodCloudKind::Secure => (sec_price.or(low_unint), sec_spot.or(low_bid)),
            RunPodCloudKind::Community => (comm_price.or(low_unint), comm_spot.or(low_bid)),
            RunPodCloudKind::All => {
                let od = match (sec_price, comm_price) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b).or(low_unint),
                };
                let sp = match (sec_spot, comm_spot) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b).or(low_bid),
                };
                (od, sp)
            }
        };
        if on_demand.is_none() && spot.is_none() {
            continue;
        }
        let slug = format!("runpod-{}", gpu_model_slug(id));
        out.push(RunPodGpuQuote {
            gpu_type_id: id.to_owned(),
            display_name: display,
            memory_gb: mem,
            executor_slug: slug,
            stock_status: stock,
            on_demand_usd_hr: on_demand,
            spot_usd_hr: spot,
            secure_available: secure_avail,
            community_available: comm_avail,
        });
    }
    out.sort_by(|a, b| {
        b.memory_gb.cmp(&a.memory_gb).then_with(|| {
            a.on_demand_usd_hr
                .unwrap_or(f64::MAX)
                .partial_cmp(&b.on_demand_usd_hr.unwrap_or(f64::MAX))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    out
}

pub fn fetch_quotes(
    api_key: &str,
    gpu_count: u32,
    cloud: RunPodCloudKind,
) -> Result<Vec<RunPodGpuQuote>, String> {
    let http = http_client()?;
    let secure_arg = match cloud {
        RunPodCloudKind::Secure => json!(true),
        RunPodCloudKind::Community => json!(false),
        RunPodCloudKind::All => Value::Null,
    };
    let query = r#"
        query MlExpGpuQuotes($lowestInput: GpuLowestPriceInput) {
            gpuTypes {
                id
                displayName
                memoryInGb
                secureCloud
                communityCloud
                securePrice
                communityPrice
                secureSpotPrice
                communitySpotPrice
                lowestPrice(input: $lowestInput) {
                    minimumBidPrice
                    uninterruptablePrice
                    stockStatus
                }
            }
        }
    "#;
    let data = graphql_call(
        &http,
        RUNPOD_GRAPHQL_URL,
        api_key,
        query,
        json!({
            "lowestInput": {
                "gpuCount": gpu_count.max(1),
                "secureCloud": secure_arg,
            }
        }),
    )?;
    Ok(parse_gpu_types_data(&data, cloud))
}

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
) -> String {
    let server = server_url.trim_end_matches('/');
    let once_flag = if once { " --once" } else { "" };
    format!(
        "set -euo pipefail; \
         mkdir -p '{work_root}' && chmod 700 '{work_root}'; \
         curl -fsSL -H \"Authorization: Bearer $ML_EXP_AGENT_TOKEN\" '{server}/api/agent/v1/worker-binary' -o /tmp/ml-exp-worker-rs; \
         chmod +x /tmp/ml-exp-worker-rs; \
         /tmp/ml-exp-worker-rs agent --server '{server}' --executor '{executor}' --work-root '{work_root}' --ephemeral --idle-shutdown-minutes {idle_shutdown_minutes}{once_flag} --label provisioner=runpod"
    )
}

struct PodGuard {
    api_key: String,
    pod_id: String,
    keep: bool,
}

impl Drop for PodGuard {
    fn drop(&mut self) {
        if !self.keep {
            eprintln!(
                "[ml-exp runpod] terminating RunPod instance '{}' so billing stops immediately...",
                self.pod_id
            );
            let _ = terminate_pod(&self.api_key, &self.pod_id);
        }
    }
}

struct EphemeralTokenGuard<'a> {
    client: &'a Client,
    token_id: Option<String>,
}

impl Drop for EphemeralTokenGuard<'_> {
    fn drop(&mut self) {
        if let Some(tid) = self.token_id.take() {
            let _ = self.client.delete(&format!("/api/agents/tokens/{tid}"));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_or_mint_runpod_token<'a>(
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
                "executor_prefix": "runpod-",
                "work_root": work_root,
                "max_gpus": max_gpus.clamp(1, 8),
                "max_cpus": 128,
                "max_memory_gb": 1024,
                "max_sessions": max_sessions.max(4),
                "ephemeral": true,
                "note": note,
            }),
        )
        .map_err(|e| format!("failed to auto-mint scoped runpod-* agent token: {e}"))?;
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
fn deploy_pod(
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
) -> Result<Value, String> {
    let http = http_client()?;
    let script =
        render_pod_bootstrap_shell(server_url, executor, work_root, idle_shutdown_minutes, once);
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

fn wait_until_pod_exits(api_key: &str, pod_id: &str, stop: &AtomicBool) -> Result<(), String> {
    let http = http_client()?;
    let query = r#"
        query MlExpPodStatus($podId: String!) {
            pod(input: { podId: $podId }) {
                id
                desiredStatus
                lastStatusChange
                runtime {
                    uptimeInSeconds
                }
            }
        }
    "#;
    let started = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_secs(10));
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(data) = graphql_call(
            &http,
            RUNPOD_GRAPHQL_URL,
            api_key,
            query,
            json!({ "podId": pod_id }),
        ) else {
            continue;
        };
        let pod = &data["pod"];
        if pod.is_null() {
            return Ok(());
        }
        let status = pod["desiredStatus"].as_str().unwrap_or("");
        if matches!(status, "EXITED" | "TERMINATED" | "STOPPED")
            && started.elapsed() >= Duration::from_secs(20)
        {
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
    let (agent_token, _tok_guard) = resolve_or_mint_runpod_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        opts.gpus,
        4,
        opts.detach,
        &format!("ml-exp agent runpod up ({resolved_executor})"),
    )?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let pod_name = format!("ml-exp-{resolved_executor}-{ts}");
    eprintln!(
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
    );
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
    eprintln!(
        "[ml-exp runpod] Pod '{}' deployed -> executor '{}' (cost=${:.2}/hr)",
        pod_id,
        resolved_executor,
        pod["costPerHr"].as_f64().unwrap_or(0.0)
    );
    if !opts.detach {
        let stop = AtomicBool::new(false);
        wait_until_pod_exits(&opts.api_key, &pod_id, &stop)?;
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

pub fn autoscale(client: &Client, opts: RunPodAutoscaleOptions) -> Result<(), String> {
    if opts.executors.is_empty() {
        return Err("at least one `runpod-*` executor is required for autoscale".into());
    }
    for ex in &opts.executors {
        ml_exp_core::identity::validate_id(ex)
            .map_err(|_| format!("invalid executor ID '{ex}'"))?;
    }
    let (agent_token, _tok_guard) = resolve_or_mint_runpod_token(
        client,
        opts.token_file.as_ref(),
        &opts.token_env,
        &opts.work_root,
        8,
        opts.max_pods.max(4),
        false,
        "ml-exp agent runpod autoscale",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_runpod_config_and_matches_gpu_quotes() {
        let cfg = "# comment\napiKey = \"rp_test_12345\"\n";
        assert_eq!(
            parse_runpod_config_apikey(cfg).as_deref(),
            Some("rp_test_12345")
        );

        let sample = json!({
            "gpuTypes": [
                {
                    "id": "NVIDIA GeForce RTX 4090",
                    "displayName": "RTX 4090",
                    "memoryInGb": 24,
                    "secureCloud": true,
                    "communityCloud": true,
                    "securePrice": 0.69,
                    "communityPrice": 0.44,
                    "secureSpotPrice": 0.34,
                    "communitySpotPrice": 0.29,
                    "lowestPrice": {
                        "minimumBidPrice": 0.29,
                        "uninterruptablePrice": 0.44,
                        "stockStatus": "High"
                    }
                },
                {
                    "id": "NVIDIA H100 80GB HBM3",
                    "displayName": "H100 SXM",
                    "memoryInGb": 80,
                    "secureCloud": true,
                    "communityCloud": false,
                    "securePrice": 2.69,
                    "communityPrice": null,
                    "secureSpotPrice": 1.49,
                    "communitySpotPrice": null,
                    "lowestPrice": {
                        "minimumBidPrice": 1.49,
                        "uninterruptablePrice": 2.69,
                        "stockStatus": "Medium"
                    }
                }
            ]
        });
        let quotes = parse_gpu_types_data(&sample, RunPodCloudKind::All);
        assert_eq!(quotes.len(), 2);
        let h100 = select_best_gpu_quote(&quotes, "runpod-h100", true, RunPodCloudKind::Secure)
            .expect("match h100");
        assert_eq!(h100.gpu_type_id, "NVIDIA H100 80GB HBM3");
        assert_eq!(h100.spot_usd_hr, Some(1.49));

        let rtx = select_best_gpu_quote(&quotes, "4090", false, RunPodCloudKind::All)
            .expect("match 4090");
        assert_eq!(rtx.executor_slug, "runpod-rtx4090");
        assert_eq!(rtx.on_demand_usd_hr, Some(0.44));

        // Bootstrap shell script never embeds secret tokens in argv/script text.
        let boot = render_pod_bootstrap_shell(
            "https://exp.example.com/",
            "runpod-h100",
            "/workspace/ml-exp",
            10,
            true,
        );
        assert!(boot.contains("$ML_EXP_AGENT_TOKEN"));
        assert!(boot.contains("--once"));
        assert!(boot.contains("provisioner=runpod"));
    }
}

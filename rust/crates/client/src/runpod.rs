//! Native RunPod GPU Cloud provisioner, live marketplace quote client, and queue-driven
//! auto-scaler (`ml-exp agent runpod quote | usage | ls | up | down | autoscale`).
//!
//! Talks directly to RunPod's official GraphQL API (`https://api.runpod.io/graphql`) over
//! pure Rust HTTPS — zero external CLI required — supporting both On-Demand (`dedicated`)
//! and Spot / Interruptible (`--spot`) multi-GPU Pods (`H100`, `H200`, `B200`, `A100`,
//! `L40S`, `L4`, `RTX 5090`, `RTX 4090`, etc.) paired with the `ml-exp` Reverse-Pull Agent
//! protocol and automatic `podTerminate` teardown on completion so zero idle cents leak.
use crate::presentation::fmt_table;
use crate::{
    Client, agent_token,
    rented::{self, Contact, Fleet},
};
use ml_exp_core::cloud::agent::{ProvisionerHeartbeatRequest, gpu_model_slug};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

mod account;
mod autoscale;
mod pods;
use account::{PodGuard, pod_status};
pub use account::{
    RunPodAccountSnapshot, fetch_account, format_pods_view, format_quotes, format_usage,
    list_pods_view, quote_view, render_pod_bootstrap_shell, stop_pods, terminate_pod, usage_view,
};
pub use autoscale::autoscale;
use pods::{CONNECT_LIMIT, deploy_pod, wait_until_pod_exits};
pub use pods::{RunPodAutoscaleOptions, RunPodUpOptions, up};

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

/// Whether `text` holds `query` as whole words: `L4` is no part of `NVIDIA L40S`.
fn has_words(text: &str, query: &str) -> bool {
    let text = text.to_ascii_lowercase();
    let word = |c: char| c.is_ascii_alphanumeric();
    !query.is_empty()
        && text.match_indices(query).any(|(at, found)| {
            !text[..at].ends_with(word) && !text[at + found.len()..].starts_with(word)
        })
}

/// Match a user GPU selector (RunPod `gpuTypeId`, slug like `h100`/`rtx4090`, or words of a
/// name) against available RunPod GPU quotes, preferring in-stock lowest On-Demand/Spot price.
/// Only the quotes that match it best count, so that no other model is rented instead.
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

    let rank = |g: &RunPodGpuQuote| {
        if g.gpu_type_id.eq_ignore_ascii_case(q_trim) || g.display_name.eq_ignore_ascii_case(q_trim)
        {
            return 0;
        }
        let words = has_words(&g.gpu_type_id, &q_lower) || has_words(&g.display_name, &q_lower);
        match (g.executor_slug == format!("runpod-{wanted_slug}"), words) {
            (true, true) => 1,
            (true, false) => 2,
            (false, true) => 3,
            (false, false) => u8::MAX,
        }
    };
    let best = quotes.iter().map(rank).min().filter(|r| *r < u8::MAX)?;
    let mut candidates: Vec<&RunPodGpuQuote> = quotes
        .iter()
        .filter(|g| cloud_ok(g) && price_of(g).is_some_and(|p| p > 0.0))
        .filter(|g| rank(g) == best)
        .collect();

    candidates.sort_by(|a, b| {
        let rank_stock = |s: &str| match s.to_ascii_uppercase().as_str() {
            "HIGH" => 0,
            "MEDIUM" => 1,
            "LOW" => 2,
            "" | "-" => 3,
            _ => 4,
        };
        rank_stock(&a.stock_status)
            .cmp(&rank_stock(&b.stock_status))
            .then_with(|| {
                let pa = price_of(a).unwrap_or(f64::MAX);
                let pb = price_of(b).unwrap_or(f64::MAX);
                pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| b.memory_gb.cmp(&a.memory_gb))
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

#[cfg(test)]
mod tests;

//! Client helpers & formatting for `ml-exp agent` (enrollment tokens, live sessions,
//! draining, and ready-to-paste Google Colab / Linux workstation bootstrap snippets).
use crate::presentation::fmt_table;
use serde_json::Value;

/// Filter only CLI listings. Explicit capacity lookups and API consumers keep
/// access to the full set, including agents with no current session.
pub fn filter_listing(
    value: &mut Value,
    key: &str,
    all: bool,
    include: impl Fn(&str) -> bool,
) -> usize {
    if all {
        return 0;
    }
    let Some(rows) = value.get_mut(key).and_then(Value::as_array_mut) else {
        return 0;
    };
    let before = rows.len();
    rows.retain(|row| {
        row["hidden_by_default"] != true && row["executor_id"].as_str().is_none_or(&include)
    });
    before - rows.len()
}

pub fn format_agent_list(value: &Value) -> String {
    let items = value
        .get("agents")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if items.is_empty() {
        return "No agent executors enrolled yet. Create one with `ml-exp agent token create --executor colab-a100` or `--executor-prefix colab-`.".into();
    }
    let headers = vec![
        "EXECUTOR".to_owned(),
        "STATUS".to_owned(),
        "SESSIONS".to_owned(),
        "GPUS(FREE/TOT)".to_owned(),
        "GPU_MODEL".to_owned(),
        "Q/RUN".to_owned(),
        "DISK_FREE".to_owned(),
        "NOTE".to_owned(),
    ];
    let mut rows = Vec::with_capacity(items.len());
    for a in items {
        let ex = a["executor_id"].as_str().unwrap_or("-").to_owned();
        let online = a["online"].as_bool().unwrap_or(false);
        let draining = a["draining"].as_bool().unwrap_or(false);
        let standby = a["autoscale_ready"].as_bool().unwrap_or(false);
        let status = if !online {
            if standby {
                "STANDBY".to_owned()
            } else {
                "OFFLINE".to_owned()
            }
        } else if draining {
            "DRAINING".to_owned()
        } else {
            "ONLINE".to_owned()
        };
        let sess_cnt = a["session_count"].as_u64().unwrap_or(0);
        let max_sess = a["max_sessions"].as_u64().unwrap_or(1);
        let sess_cell = format!("{sess_cnt}/{max_sess}");
        let gpus_cell = if online {
            let free = a["free_gpus"].as_u64().unwrap_or(0);
            let tot = a["total_gpus"].as_u64().unwrap_or(0);
            let ext = a["external_busy_gpus"].as_u64().unwrap_or(0);
            if ext > 0 {
                format!("{free}/{tot} ({ext} ext)")
            } else {
                format!("{free}/{tot}")
            }
        } else {
            "-".into()
        };
        let models = a["gpu_models"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .filter(|s| !s.is_empty())
            .or_else(|| a["require_gpu_model"].as_str().map(|m| format!("req:{m}")))
            .unwrap_or_else(|| "-".into());
        let q = a["queued_jobs"].as_u64().unwrap_or(0);
        let r = a["running_jobs"].as_u64().unwrap_or(0);
        let qr = format!("{q}/{r}");
        let disk = a["disk_avail_bytes"]
            .as_u64()
            .map(format_gib_short)
            .unwrap_or_else(|| "-".into());
        let mut notes = Vec::new();
        if a["ephemeral"].as_bool().unwrap_or(false) {
            notes.push("ephemeral".to_owned());
        } else {
            notes.push("persistent".to_owned());
        }
        if let Some(secs) = a["min_seconds_until_deadline"].as_u64() {
            notes.push(format!("{} left", format_hm(secs)));
        }
        if let Some(prov) = a["provisioner"].as_object() {
            let mut p_parts = Vec::new();
            if let Some(usd) = prov.get("balance_usd").and_then(Value::as_f64) {
                p_parts.push(format!("${usd:.2}"));
            }
            if let Some(cu) = prov.get("balance_cu").and_then(Value::as_f64) {
                p_parts.push(format!("{cu:.1} CU"));
            }
            if let Some(price) = prov.get("price_per_hr_usd").and_then(Value::as_f64) {
                if price > 0.0 {
                    p_parts.push(format!("${price:.2}/hr"));
                }
            } else if let Some(rate) = prov.get("usage_rate_hr").and_then(Value::as_f64) {
                if rate > 0.0 {
                    if prov.get("balance_usd").is_some_and(|v| !v.is_null()) {
                        p_parts.push(format!("${rate:.2}/hr"));
                    } else {
                        p_parts.push(format!("{rate:.2}/hr"));
                    }
                }
            }
            if let (Some(act), Some(max)) = (
                prov.get("active_vms").and_then(Value::as_u64),
                prov.get("max_vms").and_then(Value::as_u64),
            ) {
                p_parts.push(format!("vms={act}/{max}"));
            }
            if !p_parts.is_empty() {
                notes.push(p_parts.join(" "));
            }
        }
        rows.push(vec![
            ex,
            status,
            sess_cell,
            gpus_cell,
            models,
            qr,
            disk,
            notes.join(", "),
        ]);
    }
    fmt_table(&headers, &rows)
}

pub fn format_token_list(value: &Value) -> String {
    let items = value
        .get("tokens")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if items.is_empty() {
        return "No agent tokens found.".into();
    }
    let headers = vec![
        "TOKEN_ID".to_owned(),
        "SCOPE".to_owned(),
        "STATE".to_owned(),
        "POOL".to_owned(),
        "WORK_ROOT".to_owned(),
        "LAST_USED".to_owned(),
        "NOTE".to_owned(),
    ];
    let mut rows = Vec::with_capacity(items.len());
    for t in items {
        let tid = t["token_id"].as_str().unwrap_or("-").to_owned();
        let scope = if let Some(ex) = t["executor"].as_str() {
            ex.to_owned()
        } else if let Some(pref) = t["executor_prefix"].as_str() {
            format!("{pref}*")
        } else {
            "-".into()
        };
        let state = if t["active"].as_bool().unwrap_or(false) {
            "ACTIVE".to_owned()
        } else {
            "REVOKED".to_owned()
        };
        let pool = format!(
            "{}g / {}sess",
            t["max_gpus"].as_u64().unwrap_or(1),
            t["max_sessions"].as_u64().unwrap_or(1)
        );
        let work_root = t["work_root"].as_str().unwrap_or("-").to_owned();
        let last_used = t["last_used_at"].as_str().unwrap_or("never").to_owned();
        let note = t["note"].as_str().unwrap_or("-").to_owned();
        rows.push(vec![tid, scope, state, pool, work_root, last_used, note]);
    }
    fmt_table(&headers, &rows)
}

pub fn format_token_created(value: &Value, server_url: &str) -> String {
    let tid = value["token_id"].as_str().unwrap_or("-");
    let token = value["token"].as_str().unwrap_or("-");
    let scope = value["executor"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| value["executor_prefix"].as_str().map(|p| format!("{p}*")))
        .unwrap_or_else(|| "auto".into());
    let tpl = &value["template"];
    let ephemeral = tpl["ephemeral"].as_bool().unwrap_or(true);
    let work_root = tpl["work_root"].as_str().unwrap_or("/content/ml-exp");
    let max_sessions = tpl["max_sessions"].as_u64().unwrap_or(1);
    let req_gpu = tpl["require_gpu_model"].as_str();
    let exec_arg = value["executor"].as_str().unwrap_or("auto");

    let mut out = Vec::new();
    out.push(format!("Created scoped agent token: {tid}"));
    out.push(format!(
        "Scope:        {scope} (max_sessions={max_sessions}, work_root={work_root})"
    ));
    out.push("Token (SAVE ONCE — never shown again):".into());
    out.push(format!("  {token}"));
    out.push(String::new());
    if ephemeral {
        out.push("Google Colab Quickstart:".into());
        out.push("  1. Open Colab Secrets (left sidebar key icon) and add `ML_EXP_AGENT_TOKEN` with the token above.".into());
        out.push("  2. Run `ml-exp agent colab-snippet` (or paste the cell below):".into());
        out.push(String::new());
        out.push(colab_bootstrap_snippet(
            server_url, exec_arg, work_root, req_gpu,
        ));
    } else {
        out.push("Linux GPU Workstation Quickstart (behind NAT, zero SSH/frpc):".into());
        out.push("  export ML_EXP_AGENT_TOKEN='<token-from-above>'".into());
        out.push(format!(
            "  ml-exp-worker-rs agent --server {server_url} --executor {exec_arg} --work-root {work_root} --persistent"
        ));
    }
    out.join("\n")
}

pub fn colab_bootstrap_snippet(
    server_url: &str,
    executor: &str,
    work_root: &str,
    require_gpu_model: Option<&str>,
) -> String {
    let req_gpu = require_gpu_model.unwrap_or("");
    format!(
        r#"#@title Connect this Colab GPU/TPU to ml-exp
EXECUTOR = "{executor}"          #@param {{type:"string"}}
REQUIRE_GPU = "{req_gpu}"        #@param ["", "H100", "A100", "G4", "L4", "T4", "TPU v5e1", "TPU v6e1"]
MAX_SESSION_HOURS = 11.0         #@param {{type:"number"}}
IDLE_SHUTDOWN_MINS = 15          #@param {{type:"number"}}
UNASSIGN_ON_EXIT = True          #@param {{type:"boolean"}}
SERVER = "{server_url}"

import os, stat, subprocess, urllib.request
from google.colab import userdata

token = userdata.get("ML_EXP_AGENT_TOKEN").strip()
os.makedirs("{work_root}", mode=0o700, exist_ok=True)
os.chmod("{work_root}", 0o700)

worker = "/tmp/ml-exp-worker-rs"
req = urllib.request.Request(
    f"{{SERVER}}/api/agent/v1/worker-binary",
    headers={{"Authorization": f"Bearer {{token}}"}},
)
with urllib.request.urlopen(req, timeout=60) as r, open(worker, "wb") as f:
    f.write(r.read())
os.chmod(worker, os.stat(worker).st_mode | stat.S_IXUSR)

cmd = [
    worker, "agent",
    "--server", SERVER,
    "--executor", EXECUTOR,
    "--work-root", "{work_root}",
    "--ephemeral",
    "--max-session-hours", str(MAX_SESSION_HOURS),
    "--idle-shutdown-minutes", str(IDLE_SHUTDOWN_MINS),
]
if REQUIRE_GPU:
    cmd += ["--require-gpu-model", REQUIRE_GPU]

env = {{**os.environ, "ML_EXP_AGENT_TOKEN": token}}
try:
    subprocess.run(cmd, env=env, check=False)
finally:
    if UNASSIGN_ON_EXIT:
        from google.colab import runtime
        runtime.unassign()"#
    )
}

fn format_gib_short(bytes: u64) -> String {
    const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if (bytes as f64) >= TIB {
        format!("{:.1} TiB", bytes as f64 / TIB)
    } else {
        format!("{:.0} GiB", bytes as f64 / GIB)
    }
}

fn format_hm(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    if h > 0 {
        format!("{h}h {m:02}m")
    } else {
        format!("{m}m")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn list_filters_compose_and_all_preserves_the_full_inventory() {
        for key in ["agents", "executors"] {
            let full = json!({(key): [
                {"executor_id":"active","hidden_by_default":false},
                {"executor_id":"idle","hidden_by_default":true},
                {"executor_id":"legacy"},
                {"executor_id":"ignored"}
            ]});
            let mut view = full.clone();
            assert_eq!(filter_listing(&mut view, key, true, |_| false), 0);
            assert_eq!(view, full);
            assert_eq!(
                filter_listing(&mut view, key, false, |id| id != "ignored"),
                2
            );
            assert_eq!(view[key], json!([full[key][0], full[key][2]]));
        }
    }

    #[test]
    fn formats_agent_and_token_tables_and_colab_snippet() {
        let agents = json!({
            "agents": [{
                "executor_id": "colab-a100",
                "online": true,
                "draining": false,
                "ephemeral": true,
                "max_sessions": 4,
                "session_count": 2,
                "total_gpus": 2,
                "free_gpus": 1,
                "external_busy_gpus": 0,
                "gpu_models": ["NVIDIA A100-SXM4-40GB"],
                "queued_jobs": 1,
                "running_jobs": 1,
                "disk_avail_bytes": 180u64 * 1024 * 1024 * 1024,
                "min_seconds_until_deadline": 37_200
            }]
        });
        let table = format_agent_list(&agents);
        assert!(table.contains("colab-a100"));
        assert!(table.contains("ONLINE"));
        assert!(table.contains("2/4"));
        assert!(table.contains("1/2"));
        assert!(table.contains("10h 20m left"));

        let tokens = json!({
            "tokens": [{
                "token_id": "0123456789abcdef",
                "executor_prefix": "colab-",
                "active": true,
                "max_gpus": 1,
                "max_sessions": 4,
                "work_root": "/content/ml-exp",
                "last_used_at": "2026-12-08T16:00:00Z",
                "note": "Colab pool"
            }]
        });
        let tok_table = format_token_list(&tokens);
        assert!(tok_table.contains("colab-*"));
        assert!(tok_table.contains("ACTIVE"));
        assert!(tok_table.contains("1g / 4sess"));

        let snippet = colab_bootstrap_snippet(
            "https://ml-exp.adscn.dev",
            "auto",
            "/content/ml-exp",
            Some("A100"),
        );
        assert!(snippet.contains("userdata.get(\"ML_EXP_AGENT_TOKEN\")"));
        assert!(snippet.contains("runtime.unassign()"));
        assert!(snippet.contains("/api/agent/v1/worker-binary"));

        // Verify backend_summary resolves agent status cleanly even without top-level `status`.
        let cap_legacy = json!({
            "executor_id": "colab-cpu",
            "availability": "available",
            "data": {
                "kind": "agent",
                "agent": {
                    "online": true,
                    "draining": false,
                    "session_count": 1,
                    "max_sessions": 4,
                    "free_gpus": 0,
                    "total_gpus": 0,
                    "allocated_gpus": 0,
                    "external_busy_gpus": 0,
                    "queued_jobs": 0,
                    "running_jobs": 0
                }
            }
        });
        let rendered = crate::presentation::backend_summary(&cap_legacy);
        assert!(
            rendered.contains("Backend: colab-cpu (ONLINE)"),
            "got:\n{rendered}"
        );
    }
}

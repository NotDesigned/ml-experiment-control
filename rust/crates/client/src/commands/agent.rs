//! Enroll and run agents.
use super::*;

mod colab;
mod modal;
mod runpod;
mod tokens;

pub(crate) fn handle(ctx: &Context<'_>, command: AgentCmd) -> CommandResult {
    let client = ctx.client;
    Ok(match command {
        AgentCmd::Ls { all } => {
            let mut value = client.get("/api/agents")?;
            let hidden = ml_exp_client::agent::filter_listing(&mut value, "agents", all, |_| true);
            if ctx.json {
                Output::Json(value)
            } else if hidden > 0 && value["agents"].as_array().is_some_and(Vec::is_empty) {
                Output::Text(
                    "No active agents. Use ml-exp agent ls --all to see hidden executors.".into(),
                )
            } else {
                Output::Text(ml_exp_client::agent::format_agent_list(&value))
            }
        }
        AgentCmd::Drain { executor, resume } => {
            ml_exp_core::identity::validate_id(&executor)?;
            let value = client.post(
                &format!("/api/agents/{executor}/drain"),
                &serde_json::json!({ "draining": !resume }),
            )?;
            if ctx.json {
                Output::Json(value)
            } else if resume {
                Output::Text(format!(
                    "Agent executor '{executor}' resumed (draining=false)."
                ))
            } else {
                Output::Text(format!(
                    "Agent executor '{executor}' is now draining (no new jobs will be claimed)."
                ))
            }
        }
        AgentCmd::Upgrade { executors } => {
            let mut results = Vec::new();
            let mut lines = Vec::new();
            for executor in executors {
                ml_exp_core::identity::validate_id(&executor)?;
                let v = client.post(
                    &format!("/api/agents/{executor}/upgrade"),
                    &serde_json::json!({}),
                )?;
                let upgrading = v["upgrading_sessions"].as_array().map_or(0, |a| a.len());
                let legacy = v["legacy_draining_sessions"]
                    .as_array()
                    .map_or(0, |a| a.len());
                let current = v["already_current_sessions"]
                    .as_array()
                    .map_or(0, |a| a.len());
                let active_jobs = v["active_jobs"].as_u64().unwrap_or(0);
                let target_ver = v["server_version"].as_str().unwrap_or("?");
                if upgrading > 0 {
                    lines.push(format!(
                                    "Agent '{executor}': signaled {upgrading} session(s) to upgrade to v{target_ver} ({active_jobs} active job(s) will finish before in-place exec())."
                                ));
                } else if legacy > 0 {
                    lines.push(format!(
                                    "Agent '{executor}': marked {legacy} pre-0.31.0 session(s) DRAINING ({active_jobs} active job(s)); run `ml-exp-worker-rs update --graceful` once on host to enable zero-touch remote upgrades."
                                ));
                } else if current > 0 {
                    lines.push(format!(
                                    "Agent '{executor}': {current} online session(s) already running v{target_ver}."
                                ));
                } else {
                    lines.push(format!("Agent '{executor}': no online sessions connected."));
                }
                results.push(v);
            }
            if ctx.json {
                Output::Json(serde_json::json!({ "upgrades": results }))
            } else {
                Output::Text(lines.join("\n"))
            }
        }
        AgentCmd::Token { command } => tokens::handle(ctx, command)?,
        AgentCmd::ColabSnippet { .. } => unreachable!("handled before network setup"),
        AgentCmd::Colab { command } => colab::handle(ctx, command)?,
        AgentCmd::Runpod { command } => runpod::handle(ctx, command)?,
        AgentCmd::Modal { command } => modal::handle(ctx, command)?,
    })
}

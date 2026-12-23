//! Create, list and revoke agent tokens.
use super::*;

pub(super) fn handle(ctx: &Context<'_>, command: AgentTokenCmd) -> CommandResult {
    let Context { client, .. } = *ctx;
    Ok(match command {
        AgentTokenCmd::Create {
            executor,
            executor_prefix,
            work_root,
            max_gpus,
            max_cpus,
            max_memory_gb,
            walltime,
            ephemeral,
            persistent,
            require_gpu_model,
            max_sessions,
            lease_ttl,
            note,
        } => {
            if executor.is_none() && executor_prefix.is_none() {
                return Err("specify either --executor <ID> or --executor-prefix <PREFIX>".into());
            }
            let _ = ephemeral;
            let is_ephemeral = !persistent;
            let body = ml_exp_core::cloud::agent::CreateAgentTokenRequest {
                executor,
                executor_prefix,
                work_root,
                max_gpus,
                max_cpus,
                max_memory_gb,
                max_walltime_seconds: walltime,
                ephemeral: is_ephemeral,
                require_gpu_model,
                max_sessions,
                lease_ttl_secs: lease_ttl,
                note,
            };
            let value = client.post("/api/agents/tokens", &serde_json::to_value(&body)?)?;
            if ctx.json {
                Output::Json(value)
            } else {
                Output::Text(ml_exp_client::agent::format_token_created(
                    &value,
                    client.base_url(),
                ))
            }
        }
        AgentTokenCmd::Ls => {
            let value = client.get("/api/agents/tokens")?;
            if ctx.json {
                Output::Json(value)
            } else {
                Output::Text(ml_exp_client::agent::format_token_list(&value))
            }
        }
        AgentTokenCmd::Revoke { token_id } => {
            let value = client.delete(&format!("/api/agents/tokens/{token_id}"))?;
            if ctx.json {
                Output::Json(value)
            } else {
                let disc = value["disconnected_sessions"].as_u64().unwrap_or(0);
                Output::Text(format!(
                    "Revoked agent token {token_id} (disconnected {disc} live session(s))."
                ))
            }
        }
    })
}

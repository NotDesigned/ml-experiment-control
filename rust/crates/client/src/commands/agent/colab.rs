//! Colab machines that run an agent.
use super::*;

pub(super) fn handle(ctx: &Context<'_>, command: AgentColabCmd) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
    Ok(match command {
        AgentColabCmd::Usage { .. } | AgentColabCmd::Down { .. } => {
            unreachable!("handled before network setup")
        }
        AgentColabCmd::Ls { colab_bin } => {
            let value = ml_exp_client::colab::list_sessions_view(client, &colab_bin)?;
            if ctx.json {
                Output::Json(value)
            } else {
                Output::Text(ml_exp_client::colab::format_sessions_view(&value))
            }
        }
        AgentColabCmd::Up {
            gpu,
            tpu,
            high_mem,
            count,
            session_prefix,
            executor,
            work_root,
            token_env,
            token_file,
            max_session_hours,
            idle_shutdown_minutes,
            keep,
            server,
            colab_bin,
        } => {
            let hardware =
                ml_exp_client::colab::ColabHardware::from_flags(gpu.as_deref(), tpu.as_deref())?;
            let server_url = server
                .or_else(|| settings.url.clone())
                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
            let value = ml_exp_client::colab::up(
                client,
                ml_exp_client::colab::ColabUpOptions {
                    colab_bin,
                    server_url,
                    hardware,
                    high_mem,
                    count,
                    session_prefix,
                    executor,
                    work_root,
                    token_env,
                    token_file,
                    max_session_hours,
                    idle_shutdown_minutes,
                    keep,
                },
            )?;
            if ctx.json {
                Output::Json(value)
            } else {
                Output::Text(format!(
                    "Colab session(s) finished cleanly ({}).",
                    value["hardware"].as_str().unwrap_or("-")
                ))
            }
        }
        AgentColabCmd::Autoscale {
            executors,
            high_mem,
            max_vms,
            min_balance_cu,
            work_root,
            token_env,
            token_file,
            max_session_hours,
            idle_shutdown_minutes,
            poll_secs,
            server,
            colab_bin,
        } => {
            let server_url = server
                .or_else(|| settings.url.clone())
                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
            ml_exp_client::colab::autoscale(
                client,
                ml_exp_client::colab::ColabAutoscaleOptions {
                    colab_bin,
                    server_url,
                    executors,
                    high_mem,
                    max_vms,
                    min_balance_cu,
                    work_root,
                    token_env,
                    token_file,
                    max_session_hours,
                    idle_shutdown_minutes,
                    poll_secs,
                },
            )?;
            Output::Text("Colab autoscaler stopped.".into())
        }
    })
}

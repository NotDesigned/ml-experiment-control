//! Modal containers that run an agent.
use super::*;

pub(super) fn handle(ctx: &Context<'_>, command: AgentModalCmd) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
    Ok(match command {
        AgentModalCmd::Down { .. } => {
            unreachable!("handled before network setup")
        }
        AgentModalCmd::Ls { modal_bin } => {
            let value = ml_exp_client::modal::list_apps_view(client, &modal_bin)?;
            if ctx.json {
                Output::Json(value)
            } else {
                Output::Text(ml_exp_client::modal::format_apps_view(&value))
            }
        }
        AgentModalCmd::Up {
            gpu,
            gpus,
            cpus,
            memory_gb,
            timeout,
            executor,
            work_root,
            image,
            volume,
            token_env,
            token_file,
            idle_shutdown_minutes,
            once,
            detach,
            server,
            modal_bin,
        } => {
            let server_url = server
                .or_else(|| settings.url.clone())
                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
            let value = ml_exp_client::modal::up(
                client,
                ml_exp_client::modal::ModalUpOptions {
                    modal_bin,
                    server_url,
                    gpu,
                    gpus,
                    cpus,
                    memory_gb,
                    timeout_secs: timeout,
                    executor,
                    work_root,
                    image,
                    volume,
                    token_env,
                    token_file,
                    idle_shutdown_minutes,
                    once,
                    detach,
                },
            )?;
            if ctx.json {
                Output::Json(value)
            } else {
                Output::Text(format!(
                    "Modal serverless container '{}' finished ({}).",
                    value["app_name"].as_str().unwrap_or("-"),
                    value["executor"].as_str().unwrap_or("-"),
                ))
            }
        }
        AgentModalCmd::Autoscale {
            executors,
            max_containers,
            cpus,
            memory_gb,
            timeout,
            work_root,
            image,
            volume,
            token_env,
            token_file,
            idle_shutdown_minutes,
            poll_secs,
            server,
            modal_bin,
        } => {
            let server_url = server
                .or_else(|| settings.url.clone())
                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
            ml_exp_client::modal::autoscale(
                client,
                ml_exp_client::modal::ModalAutoscaleOptions {
                    modal_bin,
                    server_url,
                    executors,
                    max_containers,
                    cpus,
                    memory_gb,
                    timeout_secs: timeout,
                    work_root,
                    image,
                    volume,
                    token_env,
                    token_file,
                    idle_shutdown_minutes,
                    poll_secs,
                },
            )?;
            Output::Text("Modal autoscaler stopped.".into())
        }
    })
}

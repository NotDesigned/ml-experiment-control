//! RunPod Pods that run an agent.
use super::*;

pub(super) fn handle(ctx: &Context<'_>, command: AgentRunpodCmd) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
    Ok(match command {
        AgentRunpodCmd::Quote { .. }
        | AgentRunpodCmd::Usage { .. }
        | AgentRunpodCmd::Down { .. } => {
            unreachable!("handled before network setup")
        }
        AgentRunpodCmd::Ls { api_key } => {
            let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
            let value = ml_exp_client::runpod::list_pods_view(client, &key)?;
            ctx.show(value, ml_exp_client::runpod::format_pods_view)
        }
        AgentRunpodCmd::Up {
            gpu,
            gpus,
            spot,
            max_bid,
            cloud,
            image,
            disk_gb,
            volume_gb,
            executor,
            work_root,
            token_env,
            token_file,
            idle_shutdown_minutes,
            once,
            detach,
            keep,
            server,
            api_key,
        } => {
            let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
            let cloud_kind = ml_exp_client::runpod::RunPodCloudKind::parse(&cloud)?;
            let server_url = server
                .or_else(|| settings.url.clone())
                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
            let value = ml_exp_client::runpod::up(
                client,
                ml_exp_client::runpod::RunPodUpOptions {
                    api_key: key,
                    server_url,
                    gpu,
                    gpus,
                    spot,
                    max_bid,
                    cloud: cloud_kind,
                    image,
                    container_disk_gb: disk_gb,
                    volume_gb,
                    executor,
                    work_root,
                    token_env,
                    token_file,
                    idle_shutdown_minutes,
                    once,
                    detach,
                    keep,
                },
            )?;
            if ctx.json {
                Output::Json(value)
            } else if detach {
                let pod = value["pod_id"].as_str().unwrap_or("-");
                Output::Text(format!(
                    "RunPod instance '{pod}' deployed in background for executor '{}'. {} End it with `ml-exp agent runpod down {pod}`.",
                    value["executor"].as_str().unwrap_or("-"),
                    if keep {
                        "It bills until you end it."
                    } else {
                        "It deletes itself when its agent exits; `ml-exp agent runpod ls` shows whether it did."
                    },
                ))
            } else {
                Output::Text(format!(
                    "RunPod session '{}' finished cleanly ({}).",
                    value["pod_id"].as_str().unwrap_or("-"),
                    value["executor"].as_str().unwrap_or("-"),
                ))
            }
        }
        AgentRunpodCmd::Autoscale {
            executors,
            spot,
            max_bid,
            cloud,
            image,
            disk_gb,
            max_pods,
            min_balance_usd,
            work_root,
            token_env,
            token_file,
            idle_shutdown_minutes,
            poll_secs,
            server,
            api_key,
        } => {
            let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
            let cloud_kind = ml_exp_client::runpod::RunPodCloudKind::parse(&cloud)?;
            let server_url = server
                .or_else(|| settings.url.clone())
                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
            ml_exp_client::runpod::autoscale(
                client,
                ml_exp_client::runpod::RunPodAutoscaleOptions {
                    api_key: key,
                    server_url,
                    executors,
                    spot,
                    max_bid,
                    cloud: cloud_kind,
                    image,
                    container_disk_gb: disk_gb,
                    max_pods,
                    min_balance_usd,
                    work_root,
                    token_env,
                    token_file,
                    idle_shutdown_minutes,
                    poll_secs,
                },
            )?;
            Output::Text("RunPod autoscaler stopped.".into())
        }
    })
}

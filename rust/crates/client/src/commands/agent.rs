//! Enroll and run agents.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: AgentCmd) -> CommandResult {
    let Context {
        client, settings, ..
    } = *ctx;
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
        AgentCmd::Token { command } => match command {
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
                    return Err(
                        "specify either --executor <ID> or --executor-prefix <PREFIX>".into(),
                    );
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
        },
        AgentCmd::ColabSnippet { .. } => unreachable!("handled before network setup"),
        AgentCmd::Colab { command } => match command {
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
                let hardware = ml_exp_client::colab::ColabHardware::from_flags(
                    gpu.as_deref(),
                    tpu.as_deref(),
                )?;
                let server_url = server.or_else(|| settings.url.clone()).ok_or(
                    "missing server URL (configure via `ml-exp config` or pass `--server`)",
                )?;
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
                let server_url = server.or_else(|| settings.url.clone()).ok_or(
                    "missing server URL (configure via `ml-exp config` or pass `--server`)",
                )?;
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
        },
        AgentCmd::Runpod { command } => match command {
            AgentRunpodCmd::Quote { .. }
            | AgentRunpodCmd::Usage { .. }
            | AgentRunpodCmd::Down { .. } => {
                unreachable!("handled before network setup")
            }
            AgentRunpodCmd::Ls { api_key } => {
                let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
                let value = ml_exp_client::runpod::list_pods_view(client, &key)?;
                if ctx.json {
                    Output::Json(value)
                } else {
                    Output::Text(ml_exp_client::runpod::format_pods_view(&value))
                }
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
                let server_url = server.or_else(|| settings.url.clone()).ok_or(
                    "missing server URL (configure via `ml-exp config` or pass `--server`)",
                )?;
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
                    Output::Text(format!(
                        "RunPod instance '{}' deployed in background for executor '{}'.",
                        value["pod_id"].as_str().unwrap_or("-"),
                        value["executor"].as_str().unwrap_or("-"),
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
                let server_url = server.or_else(|| settings.url.clone()).ok_or(
                    "missing server URL (configure via `ml-exp config` or pass `--server`)",
                )?;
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
        },
        AgentCmd::Modal { command } => match command {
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
                let server_url = server.or_else(|| settings.url.clone()).ok_or(
                    "missing server URL (configure via `ml-exp config` or pass `--server`)",
                )?;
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
                let server_url = server.or_else(|| settings.url.clone()).ok_or(
                    "missing server URL (configure via `ml-exp config` or pass `--server`)",
                )?;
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
        },
    })
}

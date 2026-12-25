//! Commands that finish without a server connection.
use super::*;

fn write_value(
    json: bool,
    value: &serde_json::Value,
    text: impl FnOnce(&serde_json::Value) -> String,
) -> Result<(), Box<dyn std::error::Error>> {
    Ok(write_stdout_line(&if json {
        serde_json::to_string_pretty(value)?
    } else {
        text(value)
    })?)
}

fn stopped(names: &serde_json::Value, none: &str, some: &str) -> String {
    let names: Vec<&str> = names
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    if names.is_empty() {
        none.to_owned()
    } else {
        format!("{some}: {}", names.join(", "))
    }
}

/// Print what a `down` command stopped. A machine that it could not stop may still cost
/// money, so that fails the command. `key` names the stopped ones and `id` a failed one.
fn down(
    json: bool,
    value: &serde_json::Value,
    (key, none, some): (&str, &str, &str),
    id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let failed: Vec<String> = value["errors"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|error| {
            format!(
                "\n  {}: {}",
                error[id].as_str().unwrap_or("-"),
                error["error"].as_str().unwrap_or("-")
            )
        })
        .collect();
    let any_stopped = value[key].as_array().is_some_and(|names| !names.is_empty());
    if json || any_stopped || failed.is_empty() {
        write_value(json, value, |value| stopped(&value[key], none, some))?;
    }
    if failed.is_empty() {
        return Ok(());
    }
    let error = format!("not stopped, and maybe still billing:{}", failed.concat());
    Err(Box::new(output::Reported(error.as_str().into())))
}

/// Whether the command was one of these.
pub(crate) fn handle(args: &Args) -> Result<bool, Box<dyn std::error::Error>> {
    if let Command::Agent {
        command:
            AgentCmd::ColabSnippet {
                executor,
                work_root,
                require_gpu_model,
                server,
            },
    } = &args.command
    {
        let resolved_server = server
            .clone()
            .or_else(|| {
                credentials::load_settings(&config_path(args.config.clone()))
                    .ok()
                    .and_then(|s| s.url)
            })
            .unwrap_or_else(|| "https://ml-exp.adscn.dev".into());
        let snippet = ml_exp_client::agent::colab_bootstrap_snippet(
            resolved_server.trim_end_matches('/'),
            executor,
            work_root,
            require_gpu_model.as_deref(),
        );
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(&serde_json::json!({
                "server": resolved_server,
                "executor": executor,
                "work_root": work_root,
                "require_gpu_model": require_gpu_model,
                "snippet": snippet,
            }))?)?;
        } else {
            write_stdout_line(&snippet)?;
        }
        return Ok(true);
    }
    if let Command::Agent {
        command: AgentCmd::Colab { command },
    } = &args.command
    {
        match command {
            AgentColabCmd::Usage { colab_bin } => {
                let value = ml_exp_client::colab::usage_view(colab_bin)?;
                write_value(args.json, &value, ml_exp_client::colab::format_usage)?;
                return Ok(true);
            }
            AgentColabCmd::Down {
                sessions,
                all,
                colab_bin,
            } => {
                if sessions.is_empty() && !*all {
                    return Err("specify session name(s) or pass `--all`".into());
                }
                let value = ml_exp_client::colab::stop_sessions(colab_bin, sessions, *all)?;
                let text = (
                    "stopped",
                    "No matching Colab sessions stopped.",
                    "Stopped Colab session(s)",
                );
                down(args.json, &value, text, "session")?;
                return Ok(true);
            }
            _ => {}
        }
    }
    if let Command::Agent {
        command: AgentCmd::Runpod { command },
    } = &args.command
    {
        match command {
            AgentRunpodCmd::Quote {
                gpu,
                gpus,
                cloud,
                api_key,
            } => {
                let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
                let cloud_kind = ml_exp_client::runpod::RunPodCloudKind::parse(cloud)?;
                let value =
                    ml_exp_client::runpod::quote_view(&key, gpu.as_deref(), *gpus, cloud_kind)?;
                write_value(args.json, &value, ml_exp_client::runpod::format_quotes)?;
                return Ok(true);
            }
            AgentRunpodCmd::Usage { api_key } => {
                let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
                let value = ml_exp_client::runpod::usage_view(&key)?;
                write_value(args.json, &value, ml_exp_client::runpod::format_usage)?;
                return Ok(true);
            }
            AgentRunpodCmd::Down { pods, all, api_key } => {
                if pods.is_empty() && !*all {
                    return Err("specify RunPod Pod ID(s) or pass `--all`".into());
                }
                let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
                let value = ml_exp_client::runpod::stop_pods(&key, pods, *all)?;
                let text = (
                    "terminated",
                    "No matching RunPod instances terminated.",
                    "Terminated RunPod instance(s)",
                );
                down(args.json, &value, text, "pod_id")?;
                return Ok(true);
            }
            _ => {}
        }
    }
    if let Command::Agent {
        command:
            AgentCmd::Modal {
                command:
                    AgentModalCmd::Down {
                        apps,
                        all,
                        modal_bin,
                    },
            },
    } = &args.command
    {
        if apps.is_empty() && !*all {
            return Err("specify Modal App ID(s) or pass `--all`".into());
        }
        let value = ml_exp_client::modal::stop_apps(modal_bin, apps, *all)?;
        let text = (
            "stopped",
            "No matching Modal serverless apps stopped.",
            "Stopped Modal serverless app(s)",
        );
        down(args.json, &value, text, "app_id")?;
        return Ok(true);
    }
    if let Command::Init(InitArgs { dir, .. }) = &args.command {
        write_stdout_line(&serde_json::to_string_pretty(&crate::metric_tools::init(
            dir,
        )?)?)?;
        return Ok(true);
    }
    if let Command::Sdk = &args.command {
        write_stdout_line(ml_exp_core::records::PYTHON_SDK.trim_end())?;
        return Ok(true);
    }
    if let Command::Version = &args.command {
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(&serde_json::json!({
                "version": env!("CARGO_PKG_VERSION")
            }))?)?;
        } else {
            write_stdout_line(&format!("ml-exp {}", env!("CARGO_PKG_VERSION")))?;
        }
        return Ok(true);
    }
    if let Command::Changelog(ChangelogArgs {
        version,
        since,
        limit,
        all,
    }) = &args.command
    {
        let (selected, total) =
            ml_exp_client::changelog::select(version.as_deref(), since.as_deref(), *all, *limit)?;
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(
                &ml_exp_client::changelog::to_json(&selected, total),
            )?)?;
        } else {
            write_stdout_line(&ml_exp_client::changelog::render_text(
                &selected,
                total,
                since.as_deref(),
            ))?;
        }
        return Ok(true);
    }
    if matches!(args.command, Command::SessionStart) {
        let file = config_path(args.config.clone());
        let settings = credentials::load_settings(&file).unwrap_or_default();
        let proxy = args
            .proxy
            .clone()
            .or_else(|| std::env::var("ML_EXPD_PROXY").ok());
        let policy = settings.resolve_proxy(
            proxy.as_deref(),
            std::env::var("ML_EXPD_USE_SYSTEM_PROXY")
                .ok()
                .map(|s| config::parse_bool_env(&s))
                .transpose()?,
        )?;
        let cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))?;
        let enabled = std::env::var("ML_EXPD_AUTO_UPDATE")
            .ok()
            .map(|s| config::parse_bool_env(&s))
            .transpose()?
            .or(cfg.auto_update)
            .unwrap_or(true);
        let dir = file
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        let mut value = ml_exp_client::update::session_start(dir, enabled, &policy)?;
        let notes = value["context"].as_str().unwrap_or("");
        let tip = if cfg.workspace.as_ref().is_some_and(|w| w.auto_create) {
            "Log absolute steps with log_train/log_val/log_eval. Use tables for breakdowns. Compare --group Runs via the workspace link in ml-exp run tracking."
        } else {
            "For training metrics use ml-exp init --template llm-training or ml-exp tracking suggest PROJECT/RUN. Log absolute steps and send evaluation breakdowns with log_eval(tables=...)."
        };
        value["context"] = serde_json::json!(format!("{notes}\n{tip}").trim());
        if args.json {
            write_stdout_line(&value.to_string())?;
        } else if let Some(notes) = value["context"].as_str().filter(|s| !s.is_empty()) {
            write_stdout_line(notes)?;
        }
        return Ok(true);
    }
    if let Command::Update(UpdateArgs {
        version,
        check,
        changelog,
        since,
    }) = &args.command
    {
        if *changelog || since.is_some() {
            let (selected, total) =
                ml_exp_client::changelog::select(version.as_deref(), since.as_deref(), false, 3)?;
            if args.json {
                write_stdout_line(&serde_json::to_string_pretty(
                    &ml_exp_client::changelog::to_json(&selected, total),
                )?)?;
            } else {
                write_stdout_line(&ml_exp_client::changelog::render_text(
                    &selected,
                    total,
                    since.as_deref(),
                ))?;
            }
            return Ok(true);
        }
        let config_file = config_path(args.config.clone());
        let settings = credentials::load_settings(&config_file).unwrap_or_default();
        let cli_or_env_proxy = args
            .proxy
            .clone()
            .or_else(|| std::env::var("ML_EXPD_PROXY").ok());
        let env_use_system_proxy = std::env::var("ML_EXPD_USE_SYSTEM_PROXY")
            .ok()
            .map(|raw| config::parse_bool_env(&raw))
            .transpose()?;
        let proxy_policy =
            settings.resolve_proxy(cli_or_env_proxy.as_deref(), env_use_system_proxy)?;
        let installed_path = std::env::current_exe().ok();
        let value =
            ml_exp_client::update::run_with_proxy(version.as_deref(), *check, &proxy_policy)?;
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
        } else {
            write_stdout_line(&presentation::update_summary(&value))?;
            let old_ver = env!("CARGO_PKG_VERSION");
            let upgraded = value["installed"] == true
                && value["version"].as_str().is_some_and(|v| v != old_ver);
            if upgraded {
                let notes = installed_path
                    .and_then(|exe| {
                        std::process::Command::new(exe)
                            .args(["changelog", "--since", old_ver])
                            .output()
                            .ok()
                    })
                    .filter(|out| out.status.success())
                    .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
                    .filter(|s| !s.is_empty());
                if let Some(notes) = notes {
                    write_stdout_line("")?;
                    write_stdout_line(&notes)?;
                }
            }
        }
        return Ok(true);
    }
    Ok(false)
}

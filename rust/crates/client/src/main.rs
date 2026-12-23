mod cli_args;
mod cli_submit;
mod metric_tools;

use clap::{CommandFactory, FromArgMatches};
use cli_args::*;
use ml_exp_client::{
    Client, artifacts, config, credentials, datasets, observation, presentation, projects, read,
    session, sources, status, submissions, watch,
};
use std::{io::Read, path::PathBuf};

pub(crate) enum Output {
    Json(serde_json::Value),
    Text(String),
}
fn config_path(selected: Option<PathBuf>) -> PathBuf {
    selected.unwrap_or_else(|| {
        let xdg = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from);
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from);
        config::default_config_path(xdg.as_deref(), home.as_deref())
    })
}
pub(crate) fn submissions_directory(config: &std::path::Path) -> PathBuf {
    config
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("submissions")
}
fn default_project_hint(config: &std::path::Path, directory: &std::path::Path) -> Option<String> {
    ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
        .ok()
        .and_then(|c| c.project)
        .or_else(|| {
            credentials::load_settings(config)
                .ok()
                .and_then(|s| s.project)
        })
        .or_else(|| {
            ml_exp_client::submit::latest(directory)
                .ok()
                .map(|l| l.project)
        })
}

fn merge_positional_run(
    target: &mut Target,
    run_pos: Option<String>,
    config: &std::path::Path,
    directory: &std::path::Path,
) -> Result<(), ml_exp_client::Error> {
    if let Some(pos) = run_pos {
        if target.run.is_some() {
            return Err(ml_exp_client::Error::Submit(
                "pass `<RUN>` positionally or `--run <RUN>`, not both".into(),
            ));
        }
        let (inline_proj, run_name) = {
            let (p, r) = ml_exp_client::submit::split_project_run(target.project.as_deref(), &pos)?;
            (p.map(str::to_owned), r.to_owned())
        };
        if let Some(p) = inline_proj {
            target.project = Some(p);
        }
        target.run = Some(run_name);
    } else if let Some(raw_run) = target.run.clone() {
        if raw_run.contains('/') {
            let (inline_proj, run_name) = {
                let (p, r) =
                    ml_exp_client::submit::split_project_run(target.project.as_deref(), &raw_run)?;
                (p.map(str::to_owned), r.to_owned())
            };
            if let Some(p) = inline_proj {
                target.project = Some(p);
            }
            target.run = Some(run_name);
        }
    }
    if target.run.is_some() && target.project.is_none() && target.state.is_none() {
        let run_name = target.run.as_deref().unwrap_or_default();
        let from_local = ml_exp_client::submit::run_directory(directory, None, run_name)
            .ok()
            .and_then(|d| ml_exp_client::submit::latest(&d).ok().map(|l| l.project));
        target.project = from_local.or_else(|| default_project_hint(config, directory));
    }
    Ok(())
}

fn resolve_optional_project_run(
    project: &mut Option<String>,
    run: &mut Option<String>,
    run_pos: Option<String>,
    config: &std::path::Path,
    directory: &std::path::Path,
    usage_cmd: &str,
) -> Result<(), ml_exp_client::Error> {
    let mut target = Target {
        state: None,
        project: project.clone(),
        run: run.clone(),
        attempt: None,
    };
    merge_positional_run(&mut target, run_pos, config, directory)?;
    if target.run.is_none() {
        return Err(ml_exp_client::Error::Submit(format!(
            "specify which Run to inspect: `{usage_cmd} <RUN>`"
        )));
    }
    if target.project.is_none() {
        return Err(ml_exp_client::Error::Submit(
            "pass --project, set `project` in ml-exp.toml, or use `PROJECT/RUN`".into(),
        ));
    }
    *project = target.project;
    *run = target.run;
    Ok(())
}

/// The short commands are the `run` commands, with defaults filled in.
fn expand(command: Command, config: &std::path::Path) -> Result<Command, ml_exp_client::Error> {
    let directory = submissions_directory(config);
    let unnamed = |target: &Target| target.state.is_none() && target.run.is_none();
    Ok(match command {
        Command::Status {
            runs_pos,
            mut target,
            all_projects,
            group,
            all_groups,
            details,
            verbose_json,
            all,
            watch,
            seconds,
            spec,
            checkpoints,
            checkpoint,
            wide,
        } => {
            if all_projects {
                return Ok(Command::Ps {
                    project: target.project,
                    group: if all_groups { None } else { group },
                    executor: None,
                    state: None,
                    all,
                    limit: if all { 100 } else { 50 },
                    wide,
                });
            }
            let is_multi_or_glob = runs_pos.len() > 1
                || runs_pos
                    .first()
                    .is_some_and(|s| s.contains('*') || s.contains('?'));
            if checkpoints {
                if is_multi_or_glob {
                    return Err(ml_exp_client::Error::Submit(
                        "--checkpoints inspects a single Run: `ml-exp status <RUN> --checkpoints`"
                            .into(),
                    ));
                }
                let run_pos = runs_pos.into_iter().next();
                merge_positional_run(&mut target, run_pos, config, &directory)?;
                let mut project = target.project;
                let mut run = target.run;
                resolve_optional_project_run(
                    &mut project,
                    &mut run,
                    None,
                    config,
                    &directory,
                    "ml-exp status --checkpoints",
                )?;
                return Ok(Command::Run {
                    command: Run::Checkpoints {
                        run_pos: None,
                        project,
                        run,
                        attempt: target.attempt,
                        checkpoint,
                        archive_final: false,
                    },
                });
            }
            if is_multi_or_glob {
                return Ok(Command::Status {
                    runs_pos,
                    target,
                    all_projects: false,
                    group,
                    all_groups,
                    details,
                    verbose_json,
                    all,
                    watch,
                    seconds,
                    spec,
                    checkpoints: false,
                    checkpoint: None,
                    wide,
                });
            }
            let run_pos = runs_pos.into_iter().next();
            merge_positional_run(&mut target, run_pos, config, &directory)?;
            if all || (unnamed(&target) && !watch && !details && !spec) {
                return Ok(Command::List {
                    project: target.project,
                    all_projects: false,
                    group,
                    all_groups,
                    executor: None,
                    limit: 50,
                    state: None,
                    active: false,
                    active_first: !all,
                    metric: Vec::new(),
                    all,
                    wide,
                });
            }
            if unnamed(&target) {
                return Err(ml_exp_client::Error::Submit(
                    "specify which Run to inspect: `ml-exp status <RUN>`".into(),
                ));
            }
            Command::Run {
                command: Run::Status {
                    run_pos: None,
                    target,
                    details,
                    watch,
                    seconds,
                    concise: !details,
                    verbose_json: verbose_json || details,
                    spec,
                },
            }
        }
        Command::Show {
            run_pos,
            mut target,
        } => {
            merge_positional_run(&mut target, run_pos, config, &directory)?;
            if unnamed(&target) {
                return Err(ml_exp_client::Error::Submit(
                    "specify which Run to inspect: `ml-exp show <RUN>`".into(),
                ));
            }
            Command::Run {
                command: Run::Status {
                    run_pos: None,
                    target,
                    details: false,
                    watch: false,
                    seconds: 1800.0,
                    concise: true,
                    verbose_json: false,
                    spec: true,
                },
            }
        }
        Command::Logs {
            submission,
            run_pos,
            mut target,
            stream,
            no_stderr,
            lines,
            head,
            summary,
            raw,
            grep,
            all,
        } => {
            merge_positional_run(&mut target, run_pos, config, &directory)?;
            if unnamed(&target) && submission.is_none() {
                return Err(ml_exp_client::Error::Submit(
                    "specify which Run to inspect: `ml-exp logs <RUN>`".into(),
                ));
            }
            let effective_stream = if no_stderr {
                "stdout".to_owned()
            } else {
                stream
            };
            let (effective_lines, is_head) = match head {
                Some(h) if h > 0 => (h, true),
                Some(_) => (lines, true),
                None => (lines, false),
            };
            Command::Run {
                command: Run::Logs {
                    submission,
                    run_pos: None,
                    target,
                    stream: effective_stream,
                    lines: effective_lines,
                    head: is_head,
                    summary,
                    raw,
                    grep,
                    all,
                },
            }
        }
        Command::Checkpoints {
            run_pos,
            mut run,
            mut project,
            attempt,
            checkpoint,
            archive_final,
        } => {
            resolve_optional_project_run(
                &mut project,
                &mut run,
                run_pos,
                config,
                &directory,
                "ml-exp checkpoints",
            )?;
            Command::Run {
                command: Run::Checkpoints {
                    run_pos: None,
                    project,
                    run,
                    attempt,
                    checkpoint,
                    archive_final,
                },
            }
        }
        Command::Run { mut command } => {
            match &mut command {
                Run::Checkpoints {
                    run_pos,
                    project,
                    run,
                    ..
                } => {
                    resolve_optional_project_run(
                        project,
                        run,
                        run_pos.take(),
                        config,
                        &directory,
                        "ml-exp run checkpoints",
                    )?;
                }
                Run::Tracking {
                    run_pos,
                    project,
                    run,
                } => {
                    resolve_optional_project_run(
                        project,
                        run,
                        run_pos.take(),
                        config,
                        &directory,
                        "ml-exp run tracking",
                    )?;
                }
                Run::Preparation {
                    run_pos,
                    project,
                    run,
                } => {
                    resolve_optional_project_run(
                        project,
                        run,
                        run_pos.take(),
                        config,
                        &directory,
                        "ml-exp run preparation",
                    )?;
                }
                Run::PurgeState {
                    run_pos,
                    project,
                    run,
                    ..
                } => {
                    resolve_optional_project_run(
                        project,
                        run,
                        run_pos.take(),
                        config,
                        &directory,
                        "ml-exp run purge-state",
                    )?;
                }
                Run::Status {
                    run_pos, target, ..
                }
                | Run::Logs {
                    run_pos, target, ..
                }
                | Run::Diagnose {
                    run_pos, target, ..
                }
                | Run::AppendDerived {
                    run_pos, target, ..
                }
                | Run::RebuildWandb {
                    run_pos, target, ..
                }
                | Run::Metrics {
                    run_pos, target, ..
                } => {
                    merge_positional_run(target, run_pos.take(), config, &directory)?;
                }
                _ => {}
            }
            Command::Run { command }
        }
        Command::Results {
            ref runs_pos,
            ref run,
            ..
        } if runs_pos.is_empty() && run.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to fetch results from: `ml-exp results <RUN>`".into(),
            ));
        }
        Command::Retry {
            ref run_pos,
            ref run,
            ..
        } if run_pos.is_none() && run.is_none() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to retry: `ml-exp retry <RUN>`".into(),
            ));
        }
        Command::Resume {
            ref run_pos,
            ref run,
            ..
        } if run_pos.is_none() && run.is_none() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to resume: `ml-exp resume <RUN>`".into(),
            ));
        }
        Command::Cancel {
            ref runs_pos,
            ref run,
            ..
        } if runs_pos.is_empty() && run.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "refusing implicit cancel: specify `<RUN>` (`ml-exp cancel <RUN>`)".into(),
            ));
        }
        Command::Metrics {
            ref runs_pos,
            ref runs_flag,
            ..
        } if runs_pos.is_empty() && runs_flag.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "specify one or more Runs: `ml-exp compare <RUNS>`".into(),
            ));
        }
        other => other,
    })
}
fn run(mut args: Args, reporting: &mut Option<Client>) -> Result<(), Box<dyn std::error::Error>> {
    let is_human_layer1 = !args.json
        && matches!(
            args.command,
            Command::Submit(_)
                | Command::Ps { .. }
                | Command::List { .. }
                | Command::Status { .. }
                | Command::Show { .. }
                | Command::Logs { .. }
                | Command::Metrics { .. }
                | Command::Results { .. }
                | Command::Checkpoints { .. }
                | Command::Wait { .. }
                | Command::Cat { .. }
                | Command::Reconcile { .. }
                | Command::Retry { .. }
                | Command::Rescale { .. }
                | Command::Pause { .. }
                | Command::Resume { .. }
                | Command::State { .. }
                | Command::Cancel { .. }
                | Command::Purge { .. }
                | Command::Exec { .. }
                | Command::AttachEval { .. }
                | Command::Storage { .. }
                | Command::Agent { .. }
                | Command::Backend { .. }
                | Command::Data { .. }
                | Command::Environment { .. }
        );
    ml_exp_client::update::set_banner_suppressed(!is_human_layer1);
    args.command = expand(args.command, &config_path(args.config.clone()))?;
    let results = |value: serde_json::Value| Output::Json(value);
    if let Command::Backend { executors, .. } = &args.command {
        for ex in executors {
            ml_exp_core::identity::validate_id(ex)?;
        }
    }
    let batch = match &args.command {
        Command::Run {
            command: Run::Batch { project, file, .. },
        } => Some(ml_exp_client::batch::load(project, file)?),
        _ => None,
    };
    let experiment = match &args.command {
        Command::Run {
            command: Run::Start { project, file, .. },
        } => Some(ml_exp_client::preparations::load(project, file)?),
        _ => None,
    };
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
        return Ok(());
    }
    if let Command::Agent {
        command: AgentCmd::Colab { command },
    } = &args.command
    {
        match command {
            AgentColabCmd::Usage { colab_bin } => {
                let value = ml_exp_client::colab::usage_view(colab_bin)?;
                if args.json {
                    write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
                } else {
                    write_stdout_line(&ml_exp_client::colab::format_usage(&value))?;
                }
                return Ok(());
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
                if args.json {
                    write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
                } else {
                    let stopped: Vec<&str> = value["stopped"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                        .unwrap_or_default();
                    if stopped.is_empty() {
                        write_stdout_line("No matching Colab sessions stopped.")?;
                    } else {
                        write_stdout_line(&format!(
                            "Stopped Colab session(s): {}",
                            stopped.join(", ")
                        ))?;
                    }
                }
                return Ok(());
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
                if args.json {
                    write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
                } else {
                    write_stdout_line(&ml_exp_client::runpod::format_quotes(&value))?;
                }
                return Ok(());
            }
            AgentRunpodCmd::Usage { api_key } => {
                let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
                let value = ml_exp_client::runpod::usage_view(&key)?;
                if args.json {
                    write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
                } else {
                    write_stdout_line(&ml_exp_client::runpod::format_usage(&value))?;
                }
                return Ok(());
            }
            AgentRunpodCmd::Down { pods, all, api_key } => {
                if pods.is_empty() && !*all {
                    return Err("specify RunPod Pod ID(s) or pass `--all`".into());
                }
                let key = ml_exp_client::runpod::resolve_api_key(api_key.as_deref())?;
                let value = ml_exp_client::runpod::stop_pods(&key, pods, *all)?;
                if args.json {
                    write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
                } else {
                    let stopped: Vec<&str> = value["terminated"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                        .unwrap_or_default();
                    if stopped.is_empty() {
                        write_stdout_line("No matching RunPod instances terminated.")?;
                    } else {
                        write_stdout_line(&format!(
                            "Terminated RunPod instance(s): {}",
                            stopped.join(", ")
                        ))?;
                    }
                }
                return Ok(());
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
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(&value)?)?;
        } else {
            let stopped: Vec<&str> = value["stopped"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();
            if stopped.is_empty() {
                write_stdout_line("No matching Modal serverless apps stopped.")?;
            } else {
                write_stdout_line(&format!(
                    "Stopped Modal serverless app(s): {}",
                    stopped.join(", ")
                ))?;
            }
        }
        return Ok(());
    }
    if let Command::Init { dir, .. } = &args.command {
        write_stdout_line(&serde_json::to_string_pretty(&metric_tools::init(dir)?)?)?;
        return Ok(());
    }
    if let Command::Sdk = &args.command {
        write_stdout_line(ml_exp_core::records::PYTHON_SDK.trim_end())?;
        return Ok(());
    }
    if let Command::Version = &args.command {
        if args.json {
            write_stdout_line(&serde_json::to_string_pretty(&serde_json::json!({
                "version": env!("CARGO_PKG_VERSION")
            }))?)?;
        } else {
            write_stdout_line(&format!("ml-exp {}", env!("CARGO_PKG_VERSION")))?;
        }
        return Ok(());
    }
    if let Command::Changelog {
        version,
        since,
        limit,
        all,
    } = &args.command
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
        return Ok(());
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
        return Ok(());
    }
    if let Command::Update {
        version,
        check,
        changelog,
        since,
    } = &args.command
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
            return Ok(());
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
        return Ok(());
    }
    let (ambient_repo_cfg, ambient_settings) = if matches!(
        args.command,
        Command::Feedback { .. }
            | Command::Workspace { .. }
            | Command::Tracking { .. }
            | Command::Environment { .. }
            | Command::Data { .. }
            | Command::Backend { .. }
    ) || is_human_layer1
    {
        let config_file = config_path(args.config.clone());
        let repo_cfg = ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
            .unwrap_or_default();
        let settings = credentials::load_settings(&config_file).ok();
        (repo_cfg, settings)
    } else {
        (Default::default(), None)
    };
    let default_proj_pre = ambient_repo_cfg
        .project
        .as_deref()
        .or_else(|| ambient_settings.as_ref().and_then(|s| s.project.as_deref()));
    let default_exec_pre = ambient_repo_cfg.executor.as_deref().or_else(|| {
        ambient_settings
            .as_ref()
            .and_then(|s| s.executor.as_deref())
    });
    let resolve_data_pe = |p: &Option<String>,
                           e: &Option<String>|
     -> Result<(String, String), Box<dyn std::error::Error>> {
        let proj = p
            .as_deref()
            .or(default_proj_pre)
            .ok_or("pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`")?
            .to_owned();
        let exec = e
            .as_deref()
            .or(default_exec_pre)
            .ok_or("pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`")?
            .to_owned();
        Ok((proj, exec))
    };

    let admin_plan = if let Command::Admin { command } = &args.command {
        Some(command.plan()?)
    } else {
        None
    };
    let debug_plan = if let Command::Debug { command } = &args.command {
        Some(command.plan()?)
    } else {
        None
    };
    let runtime_plan = if let Command::Environment { command } = &args.command {
        if matches!(command, ml_exp_client::runtime::Command::Build { .. }) {
            None
        } else {
            Some(command.plan_with_default(default_proj_pre)?)
        }
    } else {
        None
    };
    if let Command::Data { command } = &args.command {
        match command {
            Data::Diagnose {
                project,
                executor,
                asset,
                request_id,
                ..
            } => {
                datasets::validate(project, executor, Some(asset))?;
                ml_exp_core::submission::validate_submission_token(request_id)?;
            }
            Data::ImportOss {
                project,
                executor,
                object_key,
                sha256,
                archive_bytes,
                alias,
            } => {
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, None)?;
                if let Some(a) = alias {
                    ml_exp_core::identity::validate_id(a)?;
                }
                ml_exp_core::datasets::oss::Import {
                    object_key: object_key.clone(),
                    sha256: sha256.clone(),
                    archive_bytes: *archive_bytes,
                }
                .validate()?;
            }
            Data::Download {
                asset_pos,
                asset,
                project,
                executor,
                ..
            } => {
                if asset_pos.is_some() && asset.is_some() {
                    return Err("pass `<ASSET>` positionally or `--asset`, not both".into());
                }
                let chosen_asset = asset_pos
                    .as_deref()
                    .or(asset.as_deref())
                    .ok_or("specify `<ASSET>` (`asset.<sha256>`)")?;
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, Some(chosen_asset))?;
            }
            Data::Publish {
                project,
                executor,
                asset,
                request_id,
                confirmation,
                runtime,
            } => {
                datasets::validate(project, executor, Some(asset))?;
                ml_exp_core::submission::validate_submission_token(request_id)?;
                if confirmation != &format!("PUBLISH {asset}") {
                    return Err("invalid exact data publication confirmation".into());
                }
                if runtime.as_deref().is_some_and(|id| {
                    !id.strip_prefix("runtime.").is_some_and(|s| {
                        ml_exp_core::slurm::helper::valid_digest(&format!("sha256:{s}"))
                    })
                }) {
                    return Err("invalid data materialization Runtime identity".into());
                }
            }
            Data::List {
                project, executor, ..
            } => {
                for id in [project.as_deref(), executor.as_deref()]
                    .into_iter()
                    .flatten()
                {
                    ml_exp_core::identity::validate_id(id)?;
                }
            }
            Data::Alias {
                alias,
                asset,
                project,
                ..
            } => {
                ml_exp_core::identity::validate_id(alias)?;
                if let Some(p) = project {
                    ml_exp_core::identity::validate_id(p)?;
                }
                if let Some(a) = asset {
                    if !ml_exp_core::datasets::asset_id(a) {
                        return Err("dataset asset must be asset.<64-hex>".into());
                    }
                }
            }
            Data::Aliases { project } => {
                if let Some(p) = project {
                    ml_exp_core::identity::validate_id(p)?;
                }
            }
            Data::Sync {
                from_executor,
                to_executor,
                ..
            } => {
                for id in [from_executor.as_deref(), to_executor.as_deref()]
                    .into_iter()
                    .flatten()
                {
                    ml_exp_core::identity::validate_id(id)?;
                }
            }
            Data::Upload {
                dir_pos,
                directory,
                project,
                executor,
                alias,
                ..
            } => {
                if dir_pos.is_some() && directory.is_some() {
                    return Err("pass `<DIRECTORY>` positionally or `--directory`, not both".into());
                }
                if dir_pos.is_none() && directory.is_none() {
                    return Err("specify directory to upload: `ml-exp data upload <DIR>`".into());
                }
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, None)?;
                if let Some(a) = alias {
                    ml_exp_core::identity::validate_id(a)?;
                }
            }
            Data::Show {
                asset_pos,
                asset,
                project,
                executor,
            } => {
                if asset_pos.is_some() && asset.is_some() {
                    return Err("pass `<ASSET>` positionally or `--asset`, not both".into());
                }
                let chosen_asset = asset_pos
                    .as_deref()
                    .or(asset.as_deref())
                    .ok_or("specify `<ASSET>` (`asset.<sha256>`)")?;
                let (p, e) = resolve_data_pe(project, executor)?;
                datasets::validate(&p, &e, Some(chosen_asset))?;
            }
        }
    }
    // Business parameter validation precedes config or credential file loading.
    if let Command::Run {
        command:
            Run::Collect { submission }
            | Run::Artifacts { submission }
            | Run::Files { submission }
            | Run::File { submission, .. }
            | Run::Download { submission, .. },
    } = &args.command
    {
        ml_exp_core::operations::validate_action_id(submission).map_err(|_| {
            ml_exp_client::Error::Observation("invalid submission identity; no request sent")
        })?;
    }

    let project_plan = match &args.command {
        Command::Project { command } => Some(command.plan()?),
        _ => None,
    };
    let submission_plan = match &args.command {
        Command::Run {
            command: Run::Create { project, file },
        } => {
            ml_exp_core::identity::validate_id(project)?;
            let mut bytes = Vec::new();
            std::fs::File::open(file)?
                .take(ml_exp_core::first_submission::native::creation::MAX_REQUEST_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            let request =
                ml_exp_core::first_submission::native::creation::Request::from_slice(&bytes)?;
            Some(submissions::plan(submissions::Command::Create {
                project,
                request: &request,
            })?)
        }
        Command::Run {
            command:
                Run::Retry {
                    submission,
                    confirmation,
                    run,
                    attempt,
                    checkpoint,
                    from_start,
                    max_gpu_hours,
                    reason,
                },
        } => {
            let request = ml_exp_core::first_submission::native::retry::Request {
                confirmation: confirmation.clone(),
                resume_from: checkpoint.as_ref().map(|checkpoint| {
                    ml_exp_core::checkpoints::Reference {
                        run_id: run.clone(),
                        attempt_id: attempt.clone().unwrap_or_default(),
                        checkpoint_id: checkpoint.clone(),
                    }
                }),
                restart_from: if *from_start {
                    Some(ml_exp_core::first_submission::native::retry::StartFrom {
                        run_id: run.clone(),
                        attempt_id: attempt.clone().unwrap_or_default(),
                    })
                } else {
                    None
                },
                max_gpu_hours: *max_gpu_hours,
                reason: reason.clone(),
            };
            Some(submissions::plan(submissions::Command::Retry {
                submission,
                request: &request,
            })?)
        }
        Command::Run { command } => command.submission_plan()?,
        _ => None,
    };
    if let Command::Source { command } = &args.command {
        command.validate()?;
    }
    let watch_duration = match &args.command {
        Command::Run {
            command:
                Run::Status {
                    watch: true,
                    seconds,
                    ..
                },
        } => Some(
            std::time::Duration::try_from_secs_f64(*seconds).map_err(|_| {
                ml_exp_client::Error::Observation("status --seconds must be finite and nonnegative")
            })?,
        ),
        _ => None,
    };
    let config = config_path(args.config);
    let settings = credentials::load_settings(&config)?;
    let result = match args.command {
        Command::Config {
            command: Config::Show,
        } => Output::Json(settings.public()),
        Command::Config {
            command:
                Config::Set {
                    token_file,
                    project,
                    executor,
                    use_system_proxy,
                },
        } => {
            if token_file.is_none()
                && project.is_none()
                && executor.is_none()
                && args.proxy.is_none()
                && use_system_proxy.is_none()
            {
                return Err(
                    "set --token-file, --project, --executor, --proxy or --use-system-proxy".into(),
                );
            }
            for id in [&project, &executor].into_iter().flatten() {
                ml_exp_core::identity::validate_id(id)?;
            }
            let project = project.or_else(|| settings.project.clone());
            let executor = executor.or_else(|| settings.executor.clone());
            let mut saved_proxy = settings.proxy.clone();
            let mut saved_use_system_proxy = settings.use_system_proxy;
            if let Some(raw_proxy) = args.proxy.as_deref() {
                match config::parse_proxy_override(raw_proxy)? {
                    config::ProxyPolicy::Direct => {
                        saved_proxy = None;
                        saved_use_system_proxy = false;
                    }
                    config::ProxyPolicy::System => {
                        saved_proxy = None;
                        saved_use_system_proxy = true;
                    }
                    config::ProxyPolicy::Explicit(url) => {
                        saved_proxy = Some(url);
                    }
                }
            }
            if let Some(flag) = use_system_proxy {
                saved_use_system_proxy = flag;
            }
            let mut settings = match token_file {
                Some(token_file) => {
                    let url = args
                        .url
                        .as_deref()
                        .or(settings.url.as_deref())
                        .ok_or("set --url")?;
                    credentials::settings_from_token_file(url, token_file)?
                }
                None => settings,
            };
            settings.project = project;
            settings.executor = executor;
            settings.proxy = saved_proxy;
            settings.use_system_proxy = saved_use_system_proxy;
            credentials::save_settings(&settings, &config)?;
            Output::Json(settings.public())
        }
        command => {
            let target = match &command {
                Command::Run { command } => command.target(),
                _ => None,
            };
            let saved = target
                .and_then(|t| t.state.as_deref())
                .map(session::load_saved)
                .transpose()?;
            let env_token = std::env::var("ML_EXPD_API_TOKEN").ok();
            let env_file = std::env::var_os("ML_EXPD_API_TOKEN_FILE").map(PathBuf::from);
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
            let plan = session::connection(
                &settings,
                args.url.as_deref(),
                env_token.as_deref(),
                env_file.as_deref(),
                saved.as_ref(),
                target.map(Target::selection).unwrap_or_default(),
            )?;
            if let Some(target) = target {
                // Reject incomplete or conflicting local identities before even
                // reading the credential or sending the health request.
                observation::begin(&plan.base_url, saved.as_ref(), target.selection())?;
            }
            let token = credentials::load_token(plan.token_source)?;
            let client = Client::new_with_proxy(&plan.base_url, token, &proxy_policy)?;
            if is_human_layer1 {
                let cache_dir = config.parent().unwrap_or(std::path::Path::new("."));
                ml_exp_client::update::set_cache_dir(cache_dir.to_path_buf());
            }
            if !matches!(command, Command::Feedback { .. }) {
                *reporting = Some(client.clone());
            }
            match command {
                Command::Tracking { run, .. } => metric_tools::suggest(
                    &client,
                    &run,
                    ambient_repo_cfg
                        .project
                        .as_deref()
                        .or(settings.project.as_deref()),
                    args.json,
                )?,
                Command::Workspace { project, group, .. } => {
                    let project = project
                        .as_deref()
                        .or(ambient_repo_cfg.project.as_deref())
                        .or(settings.project.as_deref())
                        .ok_or("set --project or a project default")?;
                    Output::Json(metric_tools::sync(&client, project, &group)?)
                }
                Command::Feedback {
                    message,
                    kind,
                    run,
                    executor,
                    list,
                } => {
                    let value = if list {
                        client.get("/api/feedback")?
                    } else {
                        let run = run.map(|name| {
                            if name.contains('/') {
                                name
                            } else {
                                default_proj_pre
                                    .map_or_else(|| name.clone(), |p| format!("{p}/{name}"))
                            }
                        });
                        let executor = executor
                            .or_else(|| run.as_deref().and_then(|r| client.feedback_executor(r)))
                            .or_else(|| default_exec_pre.map(String::from));
                        client.feedback(
                            ml_exp_core::feedback::Report {
                                kind: kind.unwrap_or_else(|| "friction".into()),
                                message: message.unwrap_or_default(),
                                version: env!("CARGO_PKG_VERSION").into(),
                                command: None,
                                executor,
                                run,
                            },
                            false,
                        )?
                    };
                    if args.json {
                        Output::Json(value)
                    } else {
                        let rows = if list {
                            value["feedback"]
                                .as_array()
                                .ok_or(ml_exp_client::Error::Response)?
                                .as_slice()
                        } else {
                            std::slice::from_ref(&value)
                        };
                        Output::Text(
                            rows.iter()
                                .map(|v| {
                                    format!(
                                        "{} ×{} [{}] {}  (latest v{}{}{}{}){}",
                                        v["id"].as_str().unwrap_or("?"),
                                        v["count"],
                                        v["report"]["kind"].as_str().unwrap_or("?"),
                                        v["report"]["message"].as_str().unwrap_or(""),
                                        v["report"]["version"].as_str().unwrap_or("?"),
                                        v["report"]["command"]
                                            .as_str()
                                            .map(|s| format!(" · ml-exp {s}"))
                                            .unwrap_or_default(),
                                        v["report"]["executor"]
                                            .as_str()
                                            .map(|s| format!(" · {s}"))
                                            .unwrap_or_default(),
                                        v["report"]["run"]
                                            .as_str()
                                            .map(|s| format!(" · {s}"))
                                            .unwrap_or_default(),
                                        v["contexts"]
                                            .as_array()
                                            .map(|items| {
                                                use std::fmt::Write;
                                                let mut counts = String::new();
                                                for c in items {
                                                    let _ = write!(
                                                        counts,
                                                        "  v{}/{} ×{}",
                                                        c["version"].as_str().unwrap_or("?"),
                                                        c["executor"].as_str().unwrap_or("?"),
                                                        c["count"]
                                                    );
                                                }
                                                if v["unattributed_count"].as_u64().unwrap_or(0) > 0
                                                {
                                                    let _ = write!(
                                                        counts,
                                                        "  unknown ×{}",
                                                        v["unattributed_count"]
                                                    );
                                                }
                                                counts
                                            })
                                            .unwrap_or_default()
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join("\n"),
                        )
                    }
                }
                Command::Submit(submit_args) => {
                    cli_submit::handle(*submit_args, &client, &settings, &config, args.json)?
                }
                Command::Status {
                    runs_pos,
                    target,
                    details,
                    verbose_json,
                    all,
                    wide,
                    ..
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let state_dir = submissions_directory(&config);
                    let default_proj = target
                        .project
                        .as_deref()
                        .or(repo_cfg.project.as_deref())
                        .or(settings.project.as_deref())
                        .map(str::to_owned)
                        .or_else(|| {
                            ml_exp_client::submit::latest(&state_dir)
                                .ok()
                                .map(|l| l.project)
                        });
                    let health = client.health()?;
                    let mut cached_lists: std::collections::BTreeMap<
                        (String, String),
                        Vec<String>,
                    > = std::collections::BTreeMap::new();
                    let mut resolved: Vec<(String, String)> = Vec::new();
                    for raw in &runs_pos {
                        let (inline_p, r_pat) = if let Some((p, r)) = raw.split_once('/') {
                            (Some(p), r)
                        } else {
                            (None, raw.as_str())
                        };
                        let proj = inline_p
                            .or(default_proj.as_deref())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?
                            .to_owned();
                        ml_exp_core::identity::validate_id(&proj)?;
                        if r_pat.contains('*') || r_pat.contains('?') {
                            let literal_prefix = r_pat
                                .split(['*', '?'])
                                .next()
                                .filter(|p| {
                                    !p.is_empty()
                                        && p.len() <= 128
                                        && p.bytes().all(|b| {
                                            b.is_ascii_alphanumeric()
                                                || matches!(b, b'.' | b'_' | b'-')
                                        })
                                })
                                .unwrap_or("");
                            let cache_key = (proj.clone(), literal_prefix.to_owned());
                            let names = match cached_lists.get(&cache_key) {
                                Some(list) => list.clone(),
                                None => {
                                    let mut path = format!(
                                        "/api/runs/{}?limit=200",
                                        observation::segment(&proj)?
                                    );
                                    if !literal_prefix.is_empty() {
                                        path.push_str("&prefix=");
                                        path.push_str(literal_prefix);
                                    }
                                    let list_val = client.get(&path)?;
                                    let ids: Vec<String> = list_val["runs"]
                                        .as_array()
                                        .map(|arr| {
                                            arr.iter()
                                                .filter(|r| {
                                                    all || r.get("state").and_then(|v| v.as_str())
                                                        != Some("NOT_SUBMITTED")
                                                })
                                                .filter_map(|r| {
                                                    r.get("run_id")
                                                        .and_then(|v| v.as_str())
                                                        .map(str::to_owned)
                                                })
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    cached_lists.insert(cache_key, ids.clone());
                                    ids
                                }
                            };
                            for id in names {
                                if presentation::glob_match(r_pat, &id) {
                                    let pair = (proj.clone(), id);
                                    if !resolved.contains(&pair) {
                                        resolved.push(pair);
                                    }
                                }
                            }
                        } else {
                            ml_exp_core::identity::validate_id(r_pat)?;
                            let pair = (proj, r_pat.to_owned());
                            if !resolved.contains(&pair) {
                                resolved.push(pair);
                            }
                        }
                    }
                    if resolved.is_empty() {
                        if args.json {
                            Output::Json(serde_json::json!([]))
                        } else {
                            Output::Text("No Runs matched.".into())
                        }
                    } else {
                        const MAX_MULTI_STATUS: usize = 30;
                        const MAX_STATUS_CONCURRENCY: usize = 4;
                        if resolved.len() > MAX_MULTI_STATUS {
                            eprintln!(
                                "note: showing first {MAX_MULTI_STATUS} of {} matched Runs",
                                resolved.len()
                            );
                            resolved.truncate(MAX_MULTI_STATUS);
                        }
                        let total = resolved.len();
                        let workers = total.min(MAX_STATUS_CONCURRENCY);
                        let next_idx = std::sync::atomic::AtomicUsize::new(0);
                        let slots: Vec<
                            std::sync::Mutex<
                                Option<Result<serde_json::Value, ml_exp_client::Error>>,
                            >,
                        > = (0..total).map(|_| std::sync::Mutex::new(None)).collect();
                        std::thread::scope(|scope| {
                            for _ in 0..workers {
                                let client_ref = &client;
                                let health_ref = &health;
                                let resolved_ref = &resolved;
                                let next_ref = &next_idx;
                                let slots_ref = &slots;
                                scope.spawn(move || {
                                    loop {
                                        let idx = next_ref
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        if idx >= resolved_ref.len() {
                                            break;
                                        }
                                        let (proj, run_id) = &resolved_ref[idx];
                                        let sel = observation::Selection {
                                            project: Some(proj.as_str()),
                                            run: Some(run_id.as_str()),
                                            attempt: None,
                                        };
                                        let res = status::observe(
                                            client_ref, health_ref, None, sel, details,
                                        );
                                        if let Ok(mut guard) = slots_ref[idx].lock() {
                                            *guard = Some(res);
                                        }
                                    }
                                });
                            }
                        });
                        let mut statuses = Vec::with_capacity(total);
                        for slot in slots {
                            let res = slot
                                .into_inner()
                                .ok()
                                .flatten()
                                .ok_or(ml_exp_client::Error::Response)?;
                            statuses.push(res?);
                        }
                        if args.json {
                            if verbose_json || details {
                                Output::Json(serde_json::Value::Array(statuses))
                            } else {
                                Output::Json(serde_json::Value::Array(
                                    statuses
                                        .iter()
                                        .map(presentation::compact_status_json)
                                        .collect(),
                                ))
                            }
                        } else {
                            Output::Text(presentation::compact_status_table_with_options(
                                &statuses, wide,
                            ))
                        }
                    }
                }
                Command::Metrics {
                    runs_pos,
                    runs_flag,
                    project,
                    keys,
                    steps,
                    rows,
                    max_points,
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = project
                        .as_deref()
                        .or(repo_cfg.project.as_deref())
                        .or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let mut raw_runs = runs_pos;
                    raw_runs.extend(runs_flag);
                    raw_runs.retain(|s| !s.trim().is_empty());
                    if raw_runs.is_empty() {
                        return Err(
                            "specify which Run(s) to compare: `ml-exp metrics <RUN>[,<RUN2>...]`"
                                .into(),
                        );
                    }
                    let wanted_keys = if keys.is_empty() {
                        repo_cfg.metrics
                    } else {
                        keys
                    };
                    let key_mult = (wanted_keys.len().clamp(1, 8)) as i64;
                    let scaled_points = max_points.saturating_mul(key_mult).min(50_000);
                    let effective_max_points = if steps.is_empty() {
                        scaled_points
                    } else {
                        scaled_points.max(20_000)
                    };
                    client.health()?;
                    let mut fetched: Vec<(String, serde_json::Value)> =
                        Vec::with_capacity(raw_runs.len());
                    for raw in &raw_runs {
                        let (inline_p, r_name) =
                            ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
                        let proj = inline_p
                            .or(default_proj)
                            .map(str::to_owned)
                            .or_else(|| {
                                ml_exp_client::submit::latest(&state_dir)
                                    .ok()
                                    .map(|l| l.project)
                            })
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?;
                        let sel = observation::Selection {
                            project: Some(&proj),
                            run: Some(r_name),
                            attempt: None,
                        };
                        let payload = read::observe(
                            &client,
                            None,
                            sel,
                            read::View::Metrics {
                                max_points: effective_max_points,
                                names: (!wanted_keys.is_empty()).then(|| wanted_keys.clone()),
                            },
                        )?;
                        fetched.push((r_name.to_owned(), payload));
                    }
                    if args.json {
                        if !steps.is_empty() {
                            Output::Json(presentation::metrics_compare_at_steps_json(
                                &fetched,
                                &wanted_keys,
                                &steps,
                            ))
                        } else if fetched.len() == 1 {
                            Output::Json(fetched.remove(0).1)
                        } else {
                            let map: serde_json::Map<String, serde_json::Value> =
                                fetched.into_iter().collect();
                            Output::Json(serde_json::Value::Object(map))
                        }
                    } else {
                        Output::Text(presentation::metrics_compare_at_steps(
                            &fetched,
                            &wanted_keys,
                            &steps,
                            rows,
                        ))
                    }
                }
                Command::Results {
                    runs_pos,
                    run,
                    project,
                    output,
                    keep: _,
                    attempt,
                    purge_server,
                    keep_state,
                    collect,
                    globs,
                    list,
                    cat_file,
                    max_bytes,
                    no_limit,
                    timeout,
                    quiet,
                } => {
                    let mut targets = runs_pos;
                    targets.extend(run);
                    targets.retain(|s| !s.trim().is_empty());
                    if targets.is_empty() {
                        return Err(
                            "specify which Run's results to fetch: `ml-exp results <RUN> [<RUN2>...]`"
                                .into(),
                        );
                    }
                    if cat_file.is_some() && targets.len() > 1 {
                        return Err(
                            "--cat inspects a single Run: `ml-exp results <RUN> --cat <PATH>`"
                                .into(),
                        );
                    }
                    let is_tar_output = output
                        .as_ref()
                        .and_then(|p| p.extension())
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("tar"));
                    if targets.len() > 1 && is_tar_output && cat_file.is_none() {
                        return Err(
                            "--output *.tar can only be used with a single Run; pass a directory for multiple Runs"
                                .into(),
                        );
                    }
                    if !globs.is_empty() && is_tar_output {
                        return Err(
                            "--glob selectively extracts matching files; pass an output directory rather than a .tar path"
                                .into(),
                        );
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;
                    let wait_for_collection = |submission: &str, timeout_secs: u64| {
                        artifacts::collect_files(
                            &client,
                            submission,
                            &health,
                            false,
                            Some(timeout_secs),
                            args.json,
                        )?
                        .require_archive()
                    };
                    if let Some(rel_path) = cat_file {
                        let latest = ml_exp_client::submit::result_submission(
                            &client,
                            &state_dir,
                            project.as_deref(),
                            default_proj,
                            &targets[0],
                            attempt.as_deref(),
                        )?;
                        let submission =
                            latest
                                .submission_id
                                .ok_or(ml_exp_client::Error::Observation(
                                    "this Run is still being prepared, so it has no results yet",
                                ))?;
                        if collect {
                            wait_for_collection(&submission, timeout)?;
                        }
                        if keep_state {
                            ml_exp_client::purge_state::set_keep_state_for_submission(
                                &client,
                                &submission,
                                true,
                            )?;
                        }
                        if let Some(dest) = output {
                            let val = artifacts::download_file(
                                &client,
                                &submission,
                                &rel_path,
                                &dest,
                                &health,
                            )?;
                            if args.json {
                                Output::Json(val)
                            } else {
                                Output::Text(format!(
                                    "Pulled {}/{} -> {}",
                                    latest.run_id,
                                    rel_path,
                                    dest.display()
                                ))
                            }
                        } else {
                            let effective_limit = if no_limit { 0 } else { max_bytes };
                            let val = artifacts::cat_file(
                                &client,
                                &submission,
                                &rel_path,
                                effective_limit,
                                &health,
                            )?;
                            if args.json {
                                Output::Json(val)
                            } else {
                                if val["truncated"] == true {
                                    eprintln!(
                                        "warning: truncated {} to {} of {} bytes (pass --no-limit, --max-bytes 0, or -o FILE for the full file)",
                                        rel_path, val["returned_bytes"], val["bytes"]
                                    );
                                }
                                Output::Text(val["content"].as_str().unwrap_or_default().to_owned())
                            }
                        }
                    } else {
                        let multi = targets.len() > 1;
                        let bare_collect = collect && !list && globs.is_empty() && output.is_none();
                        let mut collected: Vec<(String, String, serde_json::Value)> =
                            Vec::with_capacity(targets.len());
                        for raw_target in &targets {
                            let latest = ml_exp_client::submit::result_submission(
                                &client,
                                &state_dir,
                                project.as_deref(),
                                default_proj,
                                raw_target,
                                attempt.as_deref(),
                            )?;
                            let submission = latest.submission_id.ok_or(
                                ml_exp_client::Error::Observation(
                                    "this Run is still being prepared, so it has no results yet",
                                ),
                            )?;
                            let val = if list {
                                let mut listed = if collect {
                                    wait_for_collection(&submission, timeout)?
                                } else {
                                    artifacts::files(&client, &submission, &health)?
                                };
                                if !globs.is_empty() {
                                    if let Some(arr) =
                                        listed.get_mut("files").and_then(|v| v.as_array_mut())
                                    {
                                        arr.retain(|entry| {
                                            let Some(raw_p) =
                                                entry.get("path").and_then(|v| v.as_str())
                                            else {
                                                return false;
                                            };
                                            let rel =
                                                raw_p.strip_prefix("outputs/").unwrap_or(raw_p);
                                            let base = rel.rsplit('/').next().unwrap_or(rel);
                                            globs.iter().any(|pat| {
                                                presentation::glob_match(pat, rel)
                                                    || (!pat.contains('/')
                                                        && presentation::glob_match(pat, base))
                                            })
                                        });
                                    }
                                }
                                listed
                            } else if bare_collect {
                                artifacts::observe(&client, &submission, true, &health)?
                            } else {
                                if collect {
                                    wait_for_collection(&submission, timeout)?;
                                }
                                if keep_state {
                                    ml_exp_client::purge_state::set_keep_state_for_submission(
                                        &client,
                                        &submission,
                                        true,
                                    )?;
                                }
                                let dest = match output.as_ref() {
                                    Some(base) if multi => base.join(&latest.run_id),
                                    Some(base) => base.clone(),
                                    None => PathBuf::from("results").join(&latest.run_id),
                                };
                                let is_tar = dest
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| e.eq_ignore_ascii_case("tar"));
                                let mut downloaded = if is_tar {
                                    artifacts::download(
                                        &client,
                                        &submission,
                                        &dest,
                                        purge_server,
                                        &health,
                                    )?
                                } else if !globs.is_empty() {
                                    artifacts::download_and_extract_filtered(
                                        &client,
                                        &submission,
                                        &dest,
                                        &globs,
                                        &health,
                                    )?
                                } else {
                                    artifacts::download_and_extract(
                                        &client,
                                        &submission,
                                        &dest,
                                        purge_server,
                                        &health,
                                    )?
                                };
                                if keep_state {
                                    if let Some(obj) = downloaded.as_object_mut() {
                                        obj.insert("keep_state".into(), serde_json::json!(true));
                                    }
                                }
                                downloaded
                            };
                            collected.push((latest.project, latest.run_id, val));
                        }
                        if args.json {
                            if collected.len() == 1 {
                                Output::Json(collected.remove(0).2)
                            } else {
                                let arr: Vec<_> =
                                    collected.into_iter().map(|(_, _, v)| v).collect();
                                Output::Json(serde_json::json!({ "results": arr }))
                            }
                        } else if list {
                            let blocks: Vec<String> = collected
                                .iter()
                                .map(|(p, r, v)| presentation::archive_file_list(p, r, v, true))
                                .collect();
                            Output::Text(blocks.join("\n\n"))
                        } else if quiet || multi {
                            let lines: Vec<String> = collected
                                .iter()
                                .map(|(_, r, v)| {
                                    if let Some(dir) =
                                        v.get("extracted_dir").and_then(|x| x.as_str())
                                    {
                                        let count = v
                                            .get("files_extracted")
                                            .and_then(|x| x.as_u64())
                                            .unwrap_or(0);
                                        format!("{r}: {count} files OK -> {dir}")
                                    } else if let Some(arch) =
                                        v.get("local_archive").and_then(|x| x.as_str())
                                    {
                                        format!("{r}: verified -> {arch}")
                                    } else {
                                        let st = v
                                            .get("status")
                                            .and_then(|x| x.as_str())
                                            .unwrap_or("collection requested");
                                        if let Some(summary) = v.get("collector") {
                                            format!(
                                                "{r}: {st} ({})",
                                                artifacts::collector_message(summary)
                                            )
                                        } else {
                                            format!("{r}: {st}")
                                        }
                                    }
                                })
                                .collect();
                            Output::Text(lines.join("\n"))
                        } else {
                            let (p, r, v) = &collected[0];
                            Output::Text(presentation::results(p, r, v))
                        }
                    }
                }
                Command::Wait {
                    runs,
                    project,
                    until,
                    any,
                    timeout,
                    interval,
                    tail,
                } => {
                    let cond = ml_exp_client::wait::WaitUntil::parse(&until)?;
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let health = client.health()?;
                    let mut targets = Vec::with_capacity(runs.len());
                    for raw in runs {
                        let (inline_proj, run_id) =
                            ml_exp_client::submit::split_project_run(project.as_deref(), &raw)?;
                        let proj = inline_proj
                            .or(project.as_deref())
                            .or(default_proj)
                            .ok_or(
                                "specify --project (or set project in ml-exp.toml / ml-exp config)",
                            )?
                            .to_owned();
                        ml_exp_core::identity::validate_id(&proj)?;
                        ml_exp_core::identity::validate_id(run_id)?;
                        targets.push(ml_exp_client::wait::WaitTarget {
                            project: proj,
                            run_id: run_id.to_owned(),
                            attempt: None,
                        });
                    }
                    let opts = ml_exp_client::wait::Options {
                        until: cond,
                        any,
                        timeout: std::time::Duration::from_secs(timeout),
                        interval: std::time::Duration::from_secs(interval),
                        tail_lines: tail,
                    };
                    let res = ml_exp_client::wait::run(&client, &health, &targets, &opts, |msg| {
                        eprintln!("{msg}");
                    })?;
                    if !res.exit_ok {
                        if args.json {
                            write_stdout_line(&serde_json::to_string_pretty(&res.value)?)?;
                        } else {
                            eprintln!("{}", presentation::wait_summary(&res.value));
                        }
                        use ml_exp_client::feedback::WaitExit;
                        return Err(if res.value["status"] == "TIMEOUT" {
                            WaitExit::Timeout
                        } else {
                            WaitExit::Failed
                        }
                        .into());
                    }
                    if args.json {
                        Output::Json(res.value)
                    } else {
                        Output::Text(presentation::wait_summary(&res.value))
                    }
                }
                Command::Cat {
                    run,
                    path,
                    project,
                    max_bytes,
                    no_limit,
                    output,
                    all,
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &run,
                    )?;
                    let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                    let submission =
                        latest
                            .submission_id
                            .ok_or(ml_exp_client::Error::Observation(
                                "this Run is still being prepared, so it has no results yet",
                            ))?;
                    match path {
                        None => {
                            if output.is_some() {
                                return Err("`-o/--output` requires `<PATH>` (`ml-exp cat <RUN> <PATH> -o FILE`)".into());
                            }
                            let listed = artifacts::files(&client, &submission, &health)?;
                            if args.json {
                                Output::Json(listed)
                            } else {
                                Output::Text(presentation::archive_file_list(
                                    &latest.project,
                                    &latest.run_id,
                                    &listed,
                                    all,
                                ))
                            }
                        }
                        Some(rel_path) => {
                            if let Some(dest) = output {
                                let val = artifacts::download_file(
                                    &client,
                                    &submission,
                                    &rel_path,
                                    &dest,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    Output::Text(format!(
                                        "Pulled {}/{} -> {}",
                                        latest.run_id,
                                        rel_path,
                                        dest.display()
                                    ))
                                }
                            } else {
                                let effective_limit = if no_limit { 0 } else { max_bytes };
                                let val = artifacts::cat_file(
                                    &client,
                                    &submission,
                                    &rel_path,
                                    effective_limit,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    if val["truncated"] == true {
                                        eprintln!(
                                            "warning: truncated {} to {} of {} bytes (pass --no-limit, --max-bytes 0, or -o FILE for the full file)",
                                            rel_path, val["returned_bytes"], val["bytes"]
                                        );
                                    }
                                    Output::Text(
                                        val["content"].as_str().unwrap_or_default().to_owned(),
                                    )
                                }
                            }
                        }
                    }
                }
                Command::Reconcile {
                    run_pos,
                    run,
                    project,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to reconcile: `ml-exp reconcile <RUN>`")?;
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                    let submission =
                        latest
                            .submission_id
                            .ok_or(ml_exp_client::Error::Observation(
                                "this Run has no submission to reconcile yet",
                            ))?;
                    let val = submissions::reconcile_run(
                        &client,
                        &submission,
                        &latest.project,
                        &latest.run_id,
                        &health,
                    )?;
                    if args.json {
                        Output::Json(val)
                    } else {
                        let st = val["status"].as_str().unwrap_or("UNKNOWN");
                        let err = val["execution"]["error"]
                            .as_str()
                            .map(|e| format!(" ({e})"))
                            .unwrap_or_default();
                        let sched_state = val
                            .pointer("/cloud_observation/observation/state")
                            .or_else(|| val.pointer("/execution/result/observation/status/state"))
                            .or_else(|| val.pointer("/execution/result/observation/state"))
                            .and_then(serde_json::Value::as_str);
                        let native_state = val
                            .pointer("/cloud_observation/observation/provider_state")
                            .and_then(serde_json::Value::as_str);
                        let sched_suffix = match (sched_state, native_state) {
                            (Some(s), Some(n)) if !n.is_empty() && !s.eq_ignore_ascii_case(n) => {
                                format!(" · {s} ({n})")
                            }
                            (Some(s), _) => format!(" · {s}"),
                            _ => String::new(),
                        };
                        Output::Text(format!(
                            "Reconciled {}/{} ({submission}): {st}{sched_suffix}{err}",
                            latest.project, latest.run_id
                        ))
                    }
                }
                Command::Cancel {
                    runs_pos,
                    run,
                    project,
                    pause,
                    timeout,
                    confirm: ask_confirm,
                    yes: _,
                } => {
                    let mut targets = runs_pos;
                    targets.extend(run);
                    targets.retain(|s| !s.trim().is_empty());
                    if targets.is_empty() {
                        return Err(
                            "specify which Run(s) to cancel: `ml-exp cancel <RUN> [<RUN2>...]`"
                                .into(),
                        );
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let auto_yes = !ask_confirm;
                    if pause {
                        let mut paused_vals = Vec::with_capacity(targets.len());
                        for raw in &targets {
                            let chosen_dir = ml_exp_client::submit::sync_run_directory(
                                &client,
                                &state_dir,
                                project.as_deref(),
                                default_proj,
                                raw,
                            )?;
                            let value = ml_exp_client::submit::pause(
                                &client,
                                &chosen_dir,
                                std::time::Duration::from_secs(timeout),
                                hooks(
                                    &mut |summary| confirm(summary, auto_yes),
                                    &mut printed,
                                    false,
                                ),
                            )?;
                            paused_vals.push(value);
                        }
                        if args.json {
                            if paused_vals.len() == 1 {
                                Output::Json(paused_vals.remove(0))
                            } else {
                                Output::Json(serde_json::json!({ "paused": paused_vals }))
                            }
                        } else {
                            let lines: Vec<String> = paused_vals
                                .iter()
                                .map(|value| {
                                    let proj = value["project"].as_str().unwrap_or("-");
                                    let run_name = value["run_id"].as_str().unwrap_or("-");
                                    let pinned = if value["keep_state_pinned"] == true {
                                        "state/ pinned"
                                    } else {
                                        "state/ retained"
                                    };
                                    format!(
                                        "Paused {proj}/{run_name} ({pinned}; resume anytime with `ml-exp resume {run_name}`)."
                                    )
                                })
                                .collect();
                            Output::Text(lines.join("\n"))
                        }
                    } else {
                        let mut cancelled_vals = Vec::with_capacity(targets.len());
                        let mut cancelled_names = Vec::with_capacity(targets.len());
                        for raw in &targets {
                            let (run_name, value) = ml_exp_client::submit::cancel_named(
                                &client,
                                &state_dir,
                                project.as_deref(),
                                default_proj,
                                raw,
                                hooks(
                                    &mut |summary| confirm(summary, auto_yes),
                                    &mut printed,
                                    false,
                                ),
                            )?;
                            cancelled_names.push(run_name);
                            cancelled_vals.push(value);
                        }
                        if args.json {
                            if cancelled_vals.len() == 1 {
                                Output::Json(cancelled_vals.remove(0))
                            } else {
                                Output::Json(serde_json::json!({ "cancelled": cancelled_vals }))
                            }
                        } else {
                            let mut before_submission = Vec::new();
                            let mut already_finished: Vec<String> = Vec::new();
                            let mut verified: Vec<String> = Vec::new();
                            let mut pending: Vec<String> = Vec::new();
                            let mut uncertain: Vec<String> = Vec::new();
                            for (name, val) in cancelled_names.iter().zip(cancelled_vals.iter()) {
                                if val["status"] == "CANCELLED"
                                    && val["preparation_id"].is_string()
                                    && val["scheduler_submitted"] == false
                                {
                                    before_submission.push(name.clone());
                                    continue;
                                }
                                let is_uncertain = val["delivery_uncertain"] == true;
                                let is_verified = val["cancellation"]["termination_verified"]
                                    == true
                                    || val["cloud_observation"]["termination_verified"] == true;
                                if is_uncertain {
                                    let reason = val["delivery_reason"]
                                        .as_str()
                                        .unwrap_or("backend unreachable or timeout");
                                    uncertain.push(format!("{name} ({reason})"));
                                } else if is_verified
                                    && val["job_state"]
                                        .as_str()
                                        .or_else(|| ml_exp_client::submit::job_state(val))
                                        == Some("SUCCEEDED")
                                {
                                    already_finished.push(name.clone());
                                } else if is_verified {
                                    verified.push(name.clone());
                                } else {
                                    pending.push(name.clone());
                                }
                            }
                            let mut lines = Vec::new();
                            if !before_submission.is_empty() {
                                lines.push(format!(
                                    "Cancelled before submission: {}.",
                                    before_submission.join(", ")
                                ));
                            }
                            if !already_finished.is_empty() {
                                lines.push(format!(
                                    "Already finished successfully, nothing was cancelled: {}.",
                                    already_finished.join(", ")
                                ));
                            }
                            if !verified.is_empty() {
                                lines.push(format!(
                                    "Cancelled (termination verified): {}.",
                                    verified.join(", ")
                                ));
                            }
                            if !pending.is_empty() {
                                lines.push(format!(
                                    "Cancel requested for: {}. `ml-exp status` shows when stopped.",
                                    pending.join(", ")
                                ));
                            }
                            if !uncertain.is_empty() {
                                lines.push(format!(
                                    "WARNING: cancel delivery UNCERTAIN (remote job/container may STILL BE RUNNING): {}. Re-run `ml-exp cancel` once the backend is reachable.",
                                    uncertain.join(", ")
                                ));
                                write_stdout_line(&lines.join("\n"))?;
                                return Err(Box::new(Reported(
                                    "cancel could not be confirmed on remote backend".into(),
                                )));
                            }
                            Output::Text(lines.join("\n"))
                        }
                    }
                }
                Command::Purge {
                    runs,
                    project,
                    all_projects,
                    attempt,
                    usage,
                    all,
                    failed,
                    cancelled,
                    terminal,
                    include_pinned,
                    unpin,
                    older_than,
                    dry_run,
                    unfinished,
                    force,
                } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    client.health()?;
                    let batch_filter =
                        failed || cancelled || terminal || (unpin && runs.is_empty());
                    if usage {
                        let target_project = if all_projects {
                            None
                        } else {
                            project
                                .or_else(|| repo_cfg.project.clone())
                                .or_else(|| settings.project.clone())
                        };
                        let doc = ml_exp_client::purge_state::storage(
                            &client,
                            target_project.as_deref(),
                            !all,
                        )?;
                        if args.json {
                            Output::Json(doc)
                        } else {
                            Output::Text(ml_exp_client::purge_state::render_storage(&doc, all))
                        }
                    } else if batch_filter {
                        let scope_project = if all_projects {
                            None
                        } else {
                            project.as_deref().or(default_proj).map(str::to_owned)
                        };
                        let inv = ml_exp_client::purge_state::storage(
                            &client,
                            scope_project.as_deref(),
                            true,
                        )?;
                        let now_ts = time::OffsetDateTime::now_utc().unix_timestamp();
                        let min_age = older_than.unwrap_or(0) as i64;
                        let has_state_filter = failed || cancelled || terminal;
                        let has_purge_mode = force || unfinished;
                        let unpin_only = unpin && !has_purge_mode && !has_state_filter;
                        let mut matched: Vec<(String, String, String, String, u64, bool)> =
                            Vec::new();
                        let mut skipped_pinned = 0usize;
                        let mut skipped_active_deps = 0usize;
                        let mut skipped_recent = 0usize;
                        for entry in inv["attempts"].as_array().into_iter().flatten() {
                            let storage_st = entry["state_storage"].as_str().unwrap_or("");
                            if !matches!(storage_st, "LIVE" | "PURGE_PENDING") {
                                continue;
                            }
                            let rstate = entry["run_state"].as_str().unwrap_or("");
                            let is_any_terminal = matches!(
                                rstate,
                                "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED" | "SUCCEEDED"
                            );
                            let state_ok = ((unpin_only || terminal) && is_any_terminal)
                                || (failed && rstate == "FAILED")
                                || (cancelled
                                    && matches!(rstate, "CANCELLED" | "TIMEOUT" | "PREEMPTED"));
                            if !state_ok {
                                continue;
                            }
                            let has_active_deps = entry["active_dependents"]
                                .as_array()
                                .is_some_and(|arr| !arr.is_empty());
                            if has_active_deps {
                                skipped_active_deps += 1;
                                continue;
                            }
                            let is_pinned = entry["keep_state"] == true;
                            if unpin_only && !is_pinned {
                                continue;
                            }
                            if is_pinned && !include_pinned && !unpin {
                                skipped_pinned += 1;
                                continue;
                            }
                            if min_age > 0 {
                                let age_ok = entry["ended_at"]
                                    .as_str()
                                    .and_then(|s| {
                                        time::OffsetDateTime::parse(
                                            s,
                                            &time::format_description::well_known::Rfc3339,
                                        )
                                        .ok()
                                    })
                                    .is_some_and(|t| {
                                        now_ts.saturating_sub(t.unix_timestamp()) >= min_age
                                    });
                                if !age_ok {
                                    skipped_recent += 1;
                                    continue;
                                }
                            }
                            let p = entry["project"].as_str().unwrap_or("").to_owned();
                            let r = entry["run_id"].as_str().unwrap_or("").to_owned();
                            let a = entry["attempt_id"].as_str().unwrap_or("").to_owned();
                            let bytes = entry["state_bytes"].as_u64().unwrap_or(0);
                            if !p.is_empty() && !r.is_empty() && !a.is_empty() {
                                matched.push((p, r, a, rstate.to_owned(), bytes, is_pinned));
                            }
                        }
                        let total_bytes: u64 = matched.iter().map(|m| m.4).sum();
                        let total_gib = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                        if dry_run {
                            if args.json {
                                let arr: Vec<_> = matched
                                    .iter()
                                    .map(|(p, r, a, st, b, pinned)| {
                                        serde_json::json!({
                                            "project": p, "run_id": r, "attempt_id": a,
                                            "run_state": st, "state_bytes": b, "keep_state": pinned,
                                        })
                                    })
                                    .collect();
                                Output::Json(serde_json::json!({
                                    "dry_run": true,
                                    "unpin_only": unpin_only,
                                    "matched": arr,
                                    "total_bytes": total_bytes,
                                    "skipped_pinned": skipped_pinned,
                                    "skipped_active_dependents": skipped_active_deps,
                                    "skipped_recent": skipped_recent,
                                }))
                            } else {
                                let action_word = if unpin_only { "unpin" } else { "purge" };
                                let mut out = vec![format!(
                                    "Dry-run: {} run(s) eligible for {action_word} (~{total_gib:.2} GiB); skipped {} keep_state, {} active-mounted, {} newer than --older-than",
                                    matched.len(),
                                    skipped_pinned,
                                    skipped_active_deps,
                                    skipped_recent
                                )];
                                for (p, r, a, st, b, _) in &matched {
                                    out.push(format!(
                                        "  {p}/{r} ({a}) [{st}] {:.2} GiB",
                                        *b as f64 / (1024.0 * 1024.0 * 1024.0)
                                    ));
                                }
                                Output::Text(out.join("\n"))
                            }
                        } else if unpin && !force && !unfinished {
                            let mut unpinned = Vec::with_capacity(matched.len());
                            let mut error_list: Vec<(String, String, String, String)> = Vec::new();
                            for (p, r, a, _, _, _) in &matched {
                                match ml_exp_client::purge_state::set_keep_state(
                                    &client,
                                    p,
                                    r,
                                    Some(a),
                                    false,
                                ) {
                                    Ok(val) => unpinned.push((p.clone(), r.clone(), val)),
                                    Err(err) => error_list.push((
                                        p.clone(),
                                        r.clone(),
                                        a.clone(),
                                        err.to_string(),
                                    )),
                                }
                            }
                            if args.json {
                                let arr: Vec<_> = unpinned.into_iter().map(|(_, _, v)| v).collect();
                                let errs: Vec<_> = error_list
                                    .into_iter()
                                    .map(|(p, r, a, e)| {
                                        serde_json::json!({
                                            "project": p, "run_id": r, "attempt_id": a, "error": e,
                                        })
                                    })
                                    .collect();
                                Output::Json(serde_json::json!({
                                    "unpinned": arr,
                                    "errors": errs,
                                    "total_bytes": total_bytes,
                                    "skipped_active_dependents": skipped_active_deps,
                                    "skipped_recent": skipped_recent,
                                }))
                            } else {
                                Output::Text(format!(
                                    "Unpinned {} run(s) (~{total_gib:.2} GiB eligible for automatic archive-verified purge; skipped {} active-mounted, {} errors).",
                                    unpinned.len(),
                                    skipped_active_deps,
                                    error_list.len()
                                ))
                            }
                        } else {
                            let mut results_list = Vec::with_capacity(matched.len());
                            let mut error_list: Vec<(String, String, String, String)> = Vec::new();
                            for (p, r, a, _, _, is_pinned) in &matched {
                                if *is_pinned && (unpin || include_pinned) {
                                    let _ = ml_exp_client::purge_state::set_keep_state(
                                        &client,
                                        p,
                                        r,
                                        Some(a),
                                        false,
                                    );
                                }
                                match ml_exp_client::purge_state::purge_auto(
                                    &client,
                                    p,
                                    r,
                                    Some(a),
                                    unfinished || !force,
                                    force,
                                ) {
                                    Ok(val) => results_list.push((p.clone(), r.clone(), val)),
                                    Err(err) => error_list.push((
                                        p.clone(),
                                        r.clone(),
                                        a.clone(),
                                        err.to_string(),
                                    )),
                                }
                            }
                            if args.json {
                                let arr: Vec<_> =
                                    results_list.into_iter().map(|(_, _, v)| v).collect();
                                let errs: Vec<_> = error_list
                                    .into_iter()
                                    .map(|(p, r, a, e)| {
                                        serde_json::json!({
                                            "project": p,
                                            "run_id": r,
                                            "attempt_id": a,
                                            "error": e,
                                        })
                                    })
                                    .collect();
                                Output::Json(serde_json::json!({
                                    "purges": arr,
                                    "errors": errs,
                                    "total_bytes": total_bytes,
                                    "skipped_pinned": skipped_pinned,
                                    "skipped_recent": skipped_recent,
                                }))
                            } else if results_list.is_empty() && error_list.is_empty() {
                                Output::Text(format!(
                                    "No eligible runs to purge (skipped {skipped_pinned} keep_state, {skipped_recent} newer than --older-than)."
                                ))
                            } else {
                                let mut requested = 0usize;
                                let mut blocked = 0usize;
                                let mut out_lines = Vec::new();
                                for (p, r, v) in &results_list {
                                    let status = v["status"].as_str().unwrap_or("REQUESTED");
                                    if status == "BLOCKED" {
                                        blocked += 1;
                                        let codes: Vec<&str> = v["blocked_by"]
                                            .as_array()
                                            .map(|b| b.iter().filter_map(|x| x.as_str()).collect())
                                            .unwrap_or_default();
                                        out_lines.push(format!(
                                            "{p}/{r}: BLOCKED ({})",
                                            codes.join(", ")
                                        ));
                                    } else {
                                        requested += 1;
                                    }
                                }
                                for (p, r, a, err_msg) in &error_list {
                                    out_lines.push(format!("{p}/{r} ({a}): SKIPPED ({err_msg})"));
                                }
                                let err_note = if error_list.is_empty() {
                                    String::new()
                                } else {
                                    format!(", {} skipped on error", error_list.len())
                                };
                                out_lines.insert(
                                    0,
                                    format!(
                                        "Batch purge: {requested} requested, {blocked} blocked{err_note} (~{total_gib:.2} GiB matched; skipped {skipped_pinned} keep_state, {skipped_recent} recent)"
                                    ),
                                );
                                if blocked > 0 && !force {
                                    out_lines.push("hint: pass --force to discard unsynced/unarchived state/ immediately".into());
                                }
                                Output::Text(out_lines.join("\n"))
                            }
                        }
                    } else if unpin && !force && !unfinished {
                        let single_target = runs.len() == 1;
                        let mut unpinned = Vec::with_capacity(runs.len());
                        let mut multi_errors: Vec<(String, String)> = Vec::new();
                        for raw in &runs {
                            let (inline_p, r_name) =
                                ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
                            let proj = inline_p
                                .or(default_proj)
                                .map(str::to_owned)
                                .or_else(|| {
                                    ml_exp_client::submit::latest(&state_dir)
                                        .ok()
                                        .map(|l| l.project)
                                })
                                .ok_or("pass --project or set `project` in ml-exp.toml")?;
                            match ml_exp_client::purge_state::set_keep_state(
                                &client,
                                &proj,
                                r_name,
                                attempt.as_deref(),
                                false,
                            ) {
                                Ok(val) => unpinned.push((proj, r_name.to_owned(), val)),
                                Err(err) if single_target => return Err(err.into()),
                                Err(err) => {
                                    multi_errors
                                        .push((format!("{proj}/{r_name}"), err.to_string()));
                                }
                            }
                        }
                        if args.json {
                            if unpinned.len() == 1 && multi_errors.is_empty() {
                                Output::Json(unpinned.remove(0).2)
                            } else {
                                let arr: Vec<_> = unpinned.into_iter().map(|(_, _, v)| v).collect();
                                let errs: Vec<_> = multi_errors
                                    .into_iter()
                                    .map(|(t, e)| serde_json::json!({"target": t, "error": e}))
                                    .collect();
                                Output::Json(serde_json::json!({ "unpinned": arr, "errors": errs }))
                            }
                        } else {
                            let mut lines: Vec<String> = unpinned
                                .iter()
                                .map(|(p, r, _)| format!("{p}/{r}: unpinned (keep_state = false)"))
                                .collect();
                            for (t, e) in &multi_errors {
                                lines.push(format!("{t}: SKIPPED ({e})"));
                            }
                            Output::Text(lines.join("\n"))
                        }
                    } else {
                        let single_target = runs.len() == 1;
                        let mut results_list = Vec::with_capacity(runs.len());
                        let mut multi_errors: Vec<(String, String)> = Vec::new();
                        for raw in &runs {
                            let (inline_p, r_name) =
                                ml_exp_client::submit::split_project_run(project.as_deref(), raw)?;
                            let proj = inline_p
                                .or(default_proj)
                                .map(str::to_owned)
                                .or_else(|| {
                                    ml_exp_client::submit::latest(&state_dir)
                                        .ok()
                                        .map(|l| l.project)
                                })
                                .ok_or("pass --project or set `project` in ml-exp.toml")?;
                            if unpin {
                                let _ = ml_exp_client::purge_state::set_keep_state(
                                    &client,
                                    &proj,
                                    r_name,
                                    attempt.as_deref(),
                                    false,
                                );
                            }
                            match ml_exp_client::purge_state::purge_auto(
                                &client,
                                &proj,
                                r_name,
                                attempt.as_deref(),
                                unfinished,
                                force,
                            ) {
                                Ok(val) => results_list.push((proj, r_name.to_owned(), val)),
                                Err(err) if single_target => return Err(err.into()),
                                Err(err) => {
                                    multi_errors
                                        .push((format!("{proj}/{r_name}"), err.to_string()));
                                }
                            }
                        }
                        if args.json {
                            if results_list.len() == 1 && multi_errors.is_empty() {
                                Output::Json(results_list.remove(0).2)
                            } else {
                                let arr: Vec<_> =
                                    results_list.into_iter().map(|(_, _, v)| v).collect();
                                let errs: Vec<_> = multi_errors
                                    .into_iter()
                                    .map(|(t, e)| serde_json::json!({"target": t, "error": e}))
                                    .collect();
                                Output::Json(serde_json::json!({ "purges": arr, "errors": errs }))
                            }
                        } else {
                            let mut any_force_hint = false;
                            let mut lines: Vec<String> = results_list
                                .iter()
                                .map(|(p, r, v)| {
                                    let status = v["status"].as_str().unwrap_or("REQUESTED");
                                    let codes: Vec<&str> = v["blocked_by"]
                                        .as_array()
                                        .map(|b| b.iter().filter_map(|x| x.as_str()).collect())
                                        .unwrap_or_default();
                                    if !force
                                        && status == "BLOCKED"
                                        && !codes.contains(&"ATTEMPT_NOT_TERMINAL")
                                        && !codes.contains(&"SYNC_IN_PROGRESS")
                                        && !codes.contains(&"MOUNTED_BY_ACTIVE_RUN")
                                        && !codes.is_empty()
                                    {
                                        any_force_hint = true;
                                    }
                                    let dependents: Vec<&str> = v["active_dependents"]
                                        .as_array()
                                        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                                        .unwrap_or_default();
                                    let dep_note = if dependents.is_empty() {
                                        String::new()
                                    } else {
                                        format!("; active dependents: {}", dependents.join(", "))
                                    };
                                    let blocked = if codes.is_empty() {
                                        String::new()
                                    } else {
                                        format!(" (blocked by: {}{dep_note})", codes.join(", "))
                                    };
                                    format!("{p}/{r}: state/ purge {status}{blocked}")
                                })
                                .collect();
                            for (target_name, err_msg) in &multi_errors {
                                lines.push(format!("{target_name}: SKIPPED ({err_msg})"));
                            }
                            let mut text = lines.join("\n");
                            if any_force_hint {
                                text.push_str("\nhint: pass --force (or --discard) to discard unsynced/unarchived state/ and reclaim CPFS quota immediately");
                            }
                            Output::Text(text)
                        }
                    }
                }
                Command::Exec {
                    executor,
                    project,
                    mount_runs,
                    script,
                    with_code,
                    exclude,
                    gpus,
                    cpus,
                    memory,
                    time,
                    image,
                    env,
                    detach,
                    command,
                } => {
                    let inferred_mount_proj = mount_runs.iter().find_map(|raw| {
                        let rhs = raw.split_once('=').map_or(raw.as_str(), |(_, r)| r);
                        rhs.split_once('/').map(|(p, _)| p.to_owned())
                    });
                    let mut resolved_project = project
                        .or_else(|| ambient_repo_cfg.project.clone())
                        .or_else(|| settings.project.clone())
                        .or(inferred_mount_proj);
                    let resolved_executor = executor
                        .or_else(|| ambient_repo_cfg.executor.clone())
                        .or_else(|| settings.executor.clone());
                    let script_text = match script {
                        Some(path) => Some(std::fs::read_to_string(&path).map_err(|e| {
                            ml_exp_client::Error::Submit(format!(
                                "failed to read --script {}: {e}",
                                path.display()
                            ))
                        })?),
                        None => None,
                    };
                    if command.is_empty() && script_text.is_none() {
                        return Err(ml_exp_client::Error::Submit(
                            "specify a command after `--` or pass `--script <file>`".into(),
                        )
                        .into());
                    }
                    let code_source_id = if let Some(code_dir) = with_code {
                        let health = client.health()?;
                        let proj_for_code = resolved_project
                            .clone()
                            .unwrap_or_else(|| "ephemeral".to_owned());
                        projects::ensure_exec_project(&client, &proj_for_code, &health)?;
                        let mut merged_excludes = ambient_repo_cfg.exclude.clone();
                        for p in exclude {
                            if !merged_excludes.contains(&p) {
                                merged_excludes.push(p);
                            }
                        }
                        let (sid, reused, archive) =
                            ml_exp_client::sources::ensure_published_directory(
                                &client,
                                &proj_for_code,
                                &code_dir,
                                &merged_excludes,
                                &health,
                            )?;
                        if !args.json {
                            if let Some(warn) = archive.large_bundle_warning(
                                ml_exp_client::sources::LARGE_BUNDLE_WARN_BYTES,
                            ) {
                                eprintln!("[ml-exp exec] WARNING: {warn}");
                            }
                            if reused {
                                eprintln!(
                                    "[ml-exp exec] Code: reused existing {} (0 B uploaded, {} files)",
                                    &sid[..sid.len().min(20)],
                                    archive.paths.len()
                                );
                            } else {
                                eprintln!(
                                    "[ml-exp exec] Code: uploaded {} ({} files, {:.2} MiB)",
                                    &sid[..sid.len().min(20)],
                                    archive.paths.len(),
                                    archive.bytes as f64 / (1024.0 * 1024.0)
                                );
                            }
                        }
                        resolved_project = Some(proj_for_code);
                        Some(sid)
                    } else {
                        None
                    };
                    let env_map: serde_json::Map<String, serde_json::Value> = env
                        .into_iter()
                        .map(|(k, v)| (k, serde_json::Value::String(v)))
                        .collect();
                    let body = serde_json::json!({
                        "executor": resolved_executor,
                        "project": resolved_project,
                        "mount_runs": mount_runs,
                        "command": command,
                        "script": script_text,
                        "gpus": gpus,
                        "cpus": cpus,
                        "memory_gb": memory,
                        "max_time_seconds": time,
                        "image": image,
                        "env": env_map,
                        "code_source_id": code_source_id,
                    });
                    let mut doc = client.start_exec(&body)?;
                    let exec_id = doc["exec_id"].as_str().unwrap_or("").to_owned();
                    let kind = doc["kind"].as_str().unwrap_or("pai-dlc").to_owned();
                    let mut printed_lines = 0usize;
                    let emit_new_lines =
                        |d: &serde_json::Value, printed: &mut usize, json_mode: bool| {
                            if json_mode {
                                return;
                            }
                            if let Some(arr) = d.get("logs").and_then(|v| v.as_array()) {
                                for line in arr.iter().skip(*printed) {
                                    if let Some(s) = line.as_str() {
                                        println!("{s}");
                                    }
                                }
                                *printed = arr.len();
                            }
                        };
                    if !args.json {
                        let ex_name = doc["executor"].as_str().unwrap_or("?");
                        let jid = doc["job_id"]
                            .as_str()
                            .map(|j| format!(" ({j})"))
                            .unwrap_or_default();
                        eprintln!("[ml-exp exec] {exec_id} on {ex_name}{jid} ({kind})");
                    }
                    emit_new_lines(&doc, &mut printed_lines, args.json);
                    let is_terminal = |s: &str| {
                        matches!(
                            s,
                            "SUCCEEDED" | "FAILED" | "CANCELLED" | "TIMEOUT" | "PREEMPTED"
                        )
                    };
                    if !detach
                        && matches!(kind.as_str(), "pai-dlc" | "agent")
                        && !is_terminal(doc["state"].as_str().unwrap_or(""))
                    {
                        let poll_interval = if kind == "agent" {
                            std::time::Duration::from_millis(500)
                        } else {
                            std::time::Duration::from_secs(2)
                        };
                        let deadline = std::time::Instant::now()
                            + std::time::Duration::from_secs(time.saturating_add(120));
                        while std::time::Instant::now() < deadline {
                            std::thread::sleep(poll_interval);
                            doc = client.get(&format!("/api/exec/{exec_id}?lines=4000"))?;
                            emit_new_lines(&doc, &mut printed_lines, args.json);
                            if is_terminal(doc["state"].as_str().unwrap_or("")) {
                                break;
                            }
                        }
                    }
                    if args.json {
                        Output::Json(doc)
                    } else {
                        let state = doc["state"].as_str().unwrap_or("UNKNOWN");
                        let exit_code = doc["exit_code"].as_i64();
                        if !detach {
                            eprintln!(
                                "[ml-exp exec] finished state={state} exit_code={}",
                                exit_code
                                    .map(|c| c.to_string())
                                    .unwrap_or_else(|| "?".into())
                            );
                        }
                        if let Some(code) = exit_code.filter(|&c| c != 0) {
                            return Err(ml_exp_client::Error::Submit(format!(
                                "ephemeral exec {exec_id} exited with code {code} ({state})"
                            ))
                            .into());
                        }
                        Output::Text(String::new())
                    }
                }
                Command::AttachEval {
                    run_pos,
                    run,
                    project,
                    attempt,
                    executor,
                    gpus,
                    allocation,
                    cpus,
                    memory,
                    time,
                    checkpoint,
                    with_code,
                    no_code,
                    exclude,
                    env,
                    metric_prefix,
                    step,
                    metrics_file,
                    dry_run,
                    command,
                } => {
                    let raw_run = run_pos.or(run).ok_or_else(|| {
                        ml_exp_client::Error::Submit(
                            "specify which Run to evaluate: `ml-exp attach-eval <RUN> -- python ...`"
                                .into(),
                        )
                    })?;
                    let default_proj = ambient_repo_cfg
                        .project
                        .as_deref()
                        .or(settings.project.as_deref());
                    let (inline_p, r_name) =
                        ml_exp_client::submit::split_project_run(project.as_deref(), &raw_run)?;
                    let resolved_proj = inline_p
                        .or(default_proj)
                        .map(str::to_owned)
                        .or_else(|| {
                            ml_exp_client::submit::latest(&submissions_directory(&config))
                                .ok()
                                .map(|l| l.project)
                        })
                        .ok_or(
                            "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                        )?;
                    let mut merged_excludes = ambient_repo_cfg.exclude.clone();
                    for pat in exclude {
                        if !merged_excludes.contains(&pat) {
                            merged_excludes.push(pat);
                        }
                    }
                    let opts = ml_exp_client::attach_eval::AttachEvalOptions {
                        project: resolved_proj,
                        run_id: r_name.to_owned(),
                        attempt_id: attempt,
                        executor,
                        gpus,
                        allocation,
                        cpus,
                        memory_gb: memory,
                        time_seconds: time,
                        checkpoint,
                        with_code,
                        no_code,
                        exclude: merged_excludes,
                        env,
                        metric_prefix,
                        step_override: step,
                        metrics_file,
                        dry_run,
                        json_mode: args.json,
                        command,
                    };
                    let doc = ml_exp_client::attach_eval::execute(&client, opts)?;
                    if args.json {
                        Output::Json(doc)
                    } else if doc.get("dry_run") == Some(&serde_json::json!(true)) {
                        Output::Text(serde_json::to_string_pretty(&doc)?)
                    } else {
                        let proj_s = doc["project"].as_str().unwrap_or("?");
                        let run_s = doc["run_id"].as_str().unwrap_or("?");
                        let att_s = doc["attempt_id"].as_str().unwrap_or("?");
                        let count = doc["attached_count"].as_u64().unwrap_or(0);
                        let step_part = doc["step"]
                            .as_i64()
                            .map(|s| format!(", step {s}"))
                            .unwrap_or_default();
                        let preview = doc["attached_metrics"]
                            .as_object()
                            .map(|m| {
                                m.iter()
                                    .take(8)
                                    .map(|(k, v)| {
                                        format!(
                                            "{k}={}",
                                            v.as_f64()
                                                .map(|f| format!("{f:.4}"))
                                                .unwrap_or_else(|| v.to_string())
                                        )
                                    })
                                    .collect::<Vec<_>>()
                                    .join(" · ")
                            })
                            .unwrap_or_default();
                        Output::Text(format!(
                            "Attached {count} evaluation metric(s) to {proj_s}/{run_s} ({att_s}{step_part}):\n  {preview}"
                        ))
                    }
                }
                Command::Storage {
                    project,
                    all_projects,
                    live: _,
                    all,
                } => {
                    let target_project = if all_projects {
                        None
                    } else {
                        let repo_project = ml_exp_client::repo_config::RepoConfig::discover(
                            std::path::Path::new("."),
                        )
                        .ok()
                        .and_then(|c| c.project);
                        project
                            .or(repo_project)
                            .or_else(|| settings.project.clone())
                    };
                    let doc = ml_exp_client::purge_state::storage(
                        &client,
                        target_project.as_deref(),
                        !all,
                    )?;
                    if args.json {
                        Output::Json(doc)
                    } else {
                        Output::Text(ml_exp_client::purge_state::render_storage(&doc, all))
                    }
                }
                Command::Retry {
                    run_pos,
                    run,
                    project,
                    checkpoint,
                    executor,
                    runtime,
                    gpus,
                    cpus,
                    memory,
                    time,
                    allocation,
                    priority,
                    min_gpus,
                    queue_timeout,
                    retry_on_preempt,
                    max_continuations,
                    drain_grace,
                    stall_timeout,
                    reupload_code,
                    dir,
                    exclude,
                    overrides: param_overrides,
                    env,
                    target_gpus,
                    auto_upscale,
                    new_wandb_run,
                    new_run,
                    wait,
                    confirm: ask_confirm,
                    yes: _,
                    detach: _,
                    command,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let overrides = ml_exp_client::submit::RetryOverrides {
                        new_run_id: new_run,
                        gpus,
                        cpus,
                        memory_gb: memory,
                        walltime_seconds: time,
                        allocation,
                        priority,
                        retry_on_preempt,
                        max_continuations,
                        drain_grace_seconds: drain_grace,
                        stall_timeout_seconds: stall_timeout,
                        min_gpus,
                        fallback_timeout_seconds: queue_timeout,
                        target_gpus,
                        auto_upscale,
                        checkpoint: checkpoint.clone(),
                        reupload_code_dir: reupload_code
                            .then(|| dir.unwrap_or_else(|| PathBuf::from("."))),
                        exclude,
                        executor,
                        runtime_id: runtime,
                        command: (!command.is_empty()).then_some(command),
                        overrides: param_overrides,
                        env: env.into_iter().collect(),
                        new_wandb_run,
                    };
                    let state_dir = submissions_directory(&config);
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to retry: `ml-exp retry <RUN>`")?;
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let auto_yes = !ask_confirm;
                    let value = if overrides.has_shape_changes() {
                        ml_exp_client::submit::continue_with_overrides(
                            &client,
                            &state_dir,
                            &chosen_dir,
                            overrides,
                            hooks(
                                &mut |summary| confirm(summary, auto_yes),
                                &mut printed,
                                wait,
                            ),
                        )?
                    } else {
                        ml_exp_client::submit::retry(
                            &client,
                            &chosen_dir,
                            checkpoint,
                            hooks(
                                &mut |summary| confirm(summary, auto_yes),
                                &mut printed,
                                wait,
                            ),
                        )?
                    };
                    report(value, args.json)?
                }
                Command::Rescale {
                    run_pos,
                    run,
                    project,
                    executor,
                    runtime,
                    gpus,
                    min_gpus,
                    queue_timeout,
                    cpus,
                    memory,
                    time,
                    allocation,
                    priority,
                    retry_on_preempt,
                    max_continuations,
                    drain_grace,
                    stall_timeout,
                    reupload_code,
                    dir,
                    exclude,
                    overrides: param_overrides,
                    env,
                    target_gpus,
                    auto_upscale,
                    new_wandb_run,
                    checkpoint,
                    new_run,
                    timeout,
                    wait,
                    confirm: ask_confirm,
                    yes: _,
                    command,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to rescale: `ml-exp rescale <RUN> --gpus N`")?;
                    let overrides = ml_exp_client::submit::RetryOverrides {
                        new_run_id: new_run,
                        gpus,
                        cpus,
                        memory_gb: memory,
                        walltime_seconds: time,
                        allocation,
                        priority,
                        retry_on_preempt,
                        max_continuations,
                        drain_grace_seconds: drain_grace,
                        stall_timeout_seconds: stall_timeout,
                        min_gpus,
                        fallback_timeout_seconds: queue_timeout,
                        target_gpus,
                        auto_upscale,
                        checkpoint,
                        reupload_code_dir: reupload_code
                            .then(|| dir.unwrap_or_else(|| PathBuf::from("."))),
                        exclude,
                        executor,
                        runtime_id: runtime,
                        command: (!command.is_empty()).then_some(command),
                        overrides: param_overrides,
                        env: env.into_iter().collect(),
                        new_wandb_run,
                    };
                    if !overrides.has_shape_changes() {
                        return Err(
                            "specify at least one override (e.g. `--gpus 4`, `--time 6h`, `--update-code`, `-o train.micro_batch_size=16`, or `--target-gpus 8`)"
                                .into(),
                        );
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let auto_yes = !ask_confirm;
                    let value = ml_exp_client::submit::rescale(
                        &client,
                        &state_dir,
                        &chosen_dir,
                        overrides,
                        std::time::Duration::from_secs(timeout),
                        hooks(
                            &mut |summary| confirm(summary, auto_yes),
                            &mut printed,
                            wait,
                        ),
                    )?;
                    report(value, args.json)?
                }
                Command::Pause {
                    run_pos,
                    run,
                    project,
                    timeout,
                    confirm: ask_confirm,
                    yes: _,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to pause: `ml-exp pause <RUN>`")?;
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let auto_yes = !ask_confirm;
                    let value = ml_exp_client::submit::pause(
                        &client,
                        &chosen_dir,
                        std::time::Duration::from_secs(timeout),
                        hooks(
                            &mut |summary| confirm(summary, auto_yes),
                            &mut printed,
                            false,
                        ),
                    )?;
                    if args.json {
                        Output::Json(value)
                    } else {
                        let proj = value["project"].as_str().unwrap_or("-");
                        let run_name = value["run_id"].as_str().unwrap_or("-");
                        let pinned = if value["keep_state_pinned"] == true {
                            "state/ pinned"
                        } else {
                            "state/ retained"
                        };
                        Output::Text(format!(
                            "Paused {proj}/{run_name} ({pinned}; resume anytime with `ml-exp resume {run_name}`)."
                        ))
                    }
                }
                Command::Resume {
                    run_pos,
                    run,
                    project,
                    checkpoint,
                    executor,
                    runtime,
                    gpus,
                    cpus,
                    memory,
                    time,
                    allocation,
                    priority,
                    min_gpus,
                    queue_timeout,
                    retry_on_preempt,
                    max_continuations,
                    drain_grace,
                    stall_timeout,
                    reupload_code,
                    dir,
                    exclude,
                    overrides: param_overrides,
                    env,
                    target_gpus,
                    auto_upscale,
                    new_wandb_run,
                    new_run,
                    rescale,
                    reconcile,
                    timeout,
                    wait,
                    confirm: ask_confirm,
                    yes: _,
                    detach: _,
                    command,
                } => {
                    if run_pos.is_some() && run.is_some() {
                        return Err("pass `<RUN>` positionally or `--run <RUN>`, not both".into());
                    }
                    let raw_target = run_pos
                        .or(run)
                        .ok_or("specify which Run to resume: `ml-exp resume <RUN>`")?;
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let chosen_dir = ml_exp_client::submit::sync_run_directory(
                        &client,
                        &state_dir,
                        project.as_deref(),
                        default_proj,
                        &raw_target,
                    )?;
                    let overrides = ml_exp_client::submit::RetryOverrides {
                        new_run_id: new_run,
                        gpus,
                        cpus,
                        memory_gb: memory,
                        walltime_seconds: time,
                        allocation,
                        priority,
                        retry_on_preempt,
                        max_continuations,
                        drain_grace_seconds: drain_grace,
                        stall_timeout_seconds: stall_timeout,
                        min_gpus,
                        fallback_timeout_seconds: queue_timeout,
                        target_gpus,
                        auto_upscale,
                        checkpoint: checkpoint.clone(),
                        reupload_code_dir: reupload_code
                            .then(|| dir.unwrap_or_else(|| PathBuf::from("."))),
                        exclude,
                        executor,
                        runtime_id: runtime,
                        command: (!command.is_empty()).then_some(command),
                        overrides: param_overrides,
                        env: env.into_iter().collect(),
                        new_wandb_run,
                    };
                    if reconcile {
                        if overrides.has_shape_changes() || checkpoint.is_some() {
                            return Err(
                                "cannot combine `--reconcile` with resource/checkpoint overrides; reconcile first, then run `ml-exp resume <RUN>`"
                                    .into(),
                            );
                        }
                        let health = client.health()?;
                        let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                        let submission =
                            latest
                                .submission_id
                                .ok_or(ml_exp_client::Error::Observation(
                                    "this Run has no submission to reconcile yet",
                                ))?;
                        let val = submissions::reconcile_run(
                            &client,
                            &submission,
                            &latest.project,
                            &latest.run_id,
                            &health,
                        )?;
                        if args.json {
                            Output::Json(val)
                        } else {
                            let st = val["status"].as_str().unwrap_or("UNKNOWN");
                            let err = val["execution"]["error"]
                                .as_str()
                                .map(|e| format!(" ({e})"))
                                .unwrap_or_default();
                            let sched_state = val
                                .pointer("/cloud_observation/observation/state")
                                .or_else(|| {
                                    val.pointer("/execution/result/observation/status/state")
                                })
                                .or_else(|| val.pointer("/execution/result/observation/state"))
                                .and_then(serde_json::Value::as_str);
                            let native_state = val
                                .pointer("/cloud_observation/observation/provider_state")
                                .and_then(serde_json::Value::as_str);
                            let sched_suffix = match (sched_state, native_state) {
                                (Some(s), Some(n))
                                    if !n.is_empty() && !s.eq_ignore_ascii_case(n) =>
                                {
                                    format!(" · {s} ({n})")
                                }
                                (Some(s), _) => format!(" · {s}"),
                                _ => String::new(),
                            };
                            Output::Text(format!(
                                "Reconciled {}/{} ({submission}): {st}{sched_suffix}{err}",
                                latest.project, latest.run_id
                            ))
                        }
                    } else if rescale {
                        if !overrides.has_shape_changes() {
                            return Err(
                                "specify at least one override with `--rescale` (e.g. `--gpus 4`, `--time 6h`, `--update-code`, `-o train.micro_batch_size=16`, or `--target-gpus 8`)"
                                    .into(),
                            );
                        }
                        let auto_yes = !ask_confirm;
                        let value = ml_exp_client::submit::rescale(
                            &client,
                            &state_dir,
                            &chosen_dir,
                            overrides,
                            std::time::Duration::from_secs(timeout),
                            hooks(
                                &mut |summary| confirm(summary, auto_yes),
                                &mut printed,
                                wait,
                            ),
                        )?;
                        report(value, args.json)?
                    } else {
                        let auto_yes = !ask_confirm;
                        let value = if overrides.has_shape_changes() {
                            ml_exp_client::submit::resume_with_overrides(
                                &client,
                                &state_dir,
                                &chosen_dir,
                                overrides,
                                std::time::Duration::from_secs(timeout),
                                hooks(
                                    &mut |summary| confirm(summary, auto_yes),
                                    &mut printed,
                                    wait,
                                ),
                            )?
                        } else {
                            ml_exp_client::submit::retry(
                                &client,
                                &chosen_dir,
                                checkpoint,
                                hooks(
                                    &mut |summary| confirm(summary, auto_yes),
                                    &mut printed,
                                    wait,
                                ),
                            )?
                        };
                        report(value, args.json)?
                    }
                }
                Command::State { command } => {
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let default_proj = repo_cfg.project.as_deref().or(settings.project.as_deref());
                    let state_dir = submissions_directory(&config);
                    let health = client.health()?;

                    match command {
                        StateCmd::Ls {
                            run,
                            project,
                            collect,
                            no_wait,
                            timeout,
                            all,
                        } => {
                            let chosen_dir = ml_exp_client::submit::sync_run_directory(
                                &client,
                                &state_dir,
                                project.as_deref(),
                                default_proj,
                                &run,
                            )?;
                            let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                            let submission =
                                latest
                                    .submission_id
                                    .ok_or(ml_exp_client::Error::Observation(
                                        "this Run has no submission yet",
                                    ))?;
                            match artifacts::collect_files(
                                &client,
                                &submission,
                                &health,
                                collect,
                                (!no_wait).then_some(timeout),
                                args.json,
                            )? {
                                artifacts::Collection::Published(listed) => {
                                    if args.json {
                                        Output::Json(listed)
                                    } else {
                                        Output::Text(presentation::archive_file_list(
                                            &latest.project,
                                            &latest.run_id,
                                            &listed,
                                            all,
                                        ))
                                    }
                                }
                                artifacts::Collection::Pending(summary) => {
                                    let pending = serde_json::json!({
                                        "project": latest.project,
                                        "run_id": latest.run_id,
                                        "submission_id": submission,
                                        "status": if no_wait { "COLLECTING" } else { "UNPUBLISHED" },
                                        "timed_out": !no_wait,
                                        "collector": summary,
                                    });
                                    if args.json {
                                        Output::Json(pending)
                                    } else {
                                        Output::Text(format!(
                                            "{}/{}: archive unpublished ({}). {}",
                                            latest.project,
                                            latest.run_id,
                                            if no_wait { "no wait" } else { "wait timed out" },
                                            artifacts::collector_message(&summary)
                                        ))
                                    }
                                }
                            }
                        }
                        StateCmd::Pull {
                            run,
                            path,
                            project,
                            output,
                            max_bytes,
                            collect,
                            timeout,
                        } => {
                            let chosen_dir = ml_exp_client::submit::sync_run_directory(
                                &client,
                                &state_dir,
                                project.as_deref(),
                                default_proj,
                                &run,
                            )?;
                            let latest = ml_exp_client::submit::latest(&chosen_dir)?;
                            let submission =
                                latest
                                    .submission_id
                                    .ok_or(ml_exp_client::Error::Observation(
                                        "this Run has no submission yet",
                                    ))?;
                            if collect {
                                artifacts::collect_files(
                                    &client,
                                    &submission,
                                    &health,
                                    true,
                                    Some(timeout),
                                    args.json,
                                )?
                                .require_archive()?;
                            }
                            if let Some(dest) = output {
                                let val = artifacts::download_file(
                                    &client,
                                    &submission,
                                    &path,
                                    &dest,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    Output::Text(format!(
                                        "Pulled {}/{} -> {}",
                                        latest.run_id,
                                        path,
                                        dest.display()
                                    ))
                                }
                            } else {
                                let val = artifacts::cat_file(
                                    &client,
                                    &submission,
                                    &path,
                                    max_bytes,
                                    &health,
                                )?;
                                if args.json {
                                    Output::Json(val)
                                } else {
                                    if val["truncated"] == true {
                                        eprintln!(
                                            "warning: truncated {} to {} of {} bytes (pass -o FILE or --max-bytes 0 for the full file)",
                                            path, val["returned_bytes"], val["bytes"]
                                        );
                                    }
                                    Output::Text(
                                        val["content"].as_str().unwrap_or_default().to_owned(),
                                    )
                                }
                            }
                        }
                    }
                }
                Command::Ps {
                    project,
                    group,
                    executor,
                    state,
                    all,
                    limit,
                    wide,
                } => {
                    if !(1..=500).contains(&limit) {
                        return Err("ps --limit must be 1..500".into());
                    }
                    let health = client.health()?;
                    let value = fetch_active_runs(
                        &client,
                        &health,
                        limit,
                        state.as_deref(),
                        all,
                        all,
                        project.as_deref(),
                        group.as_deref(),
                        executor.as_deref(),
                    )?;
                    if args.json {
                        Output::Json(value)
                    } else {
                        Output::Text(presentation::active_runs_with_options(&value, wide))
                    }
                }
                Command::List {
                    project,
                    all_projects,
                    group,
                    all_groups,
                    executor,
                    limit,
                    state,
                    active,
                    active_first,
                    metric,
                    all,
                    wide,
                } => {
                    let limit = if all && limit == 20 { 100 } else { limit };
                    if !(1..=500).contains(&limit) {
                        return Err("list --limit must be 1..500".into());
                    }
                    let repo_cfg =
                        ml_exp_client::repo_config::RepoConfig::discover(std::path::Path::new("."))
                            .unwrap_or_default();
                    let effective_group = if all_groups {
                        None
                    } else {
                        group.or_else(env_group).or(repo_cfg.group.clone())
                    };
                    if let Some(ref g) = effective_group {
                        ml_exp_core::identity::validate_id(g)?;
                    }
                    if let Some(ref ex) = executor {
                        ml_exp_core::identity::validate_id(ex)?;
                    }
                    if all_projects {
                        let health = client.health()?;
                        let value = fetch_active_runs(
                            &client,
                            &health,
                            limit,
                            state.as_deref(),
                            !active && state.is_none(),
                            all,
                            project.as_deref(),
                            effective_group.as_deref(),
                            executor.as_deref(),
                        )?;
                        if args.json {
                            Output::Json(value)
                        } else {
                            Output::Text(presentation::active_runs_with_options(&value, wide))
                        }
                    } else {
                        let project = project
                            .or(repo_cfg.project)
                            .or_else(|| settings.project.clone())
                            .or_else(|| {
                                ml_exp_client::submit::latest(&submissions_directory(&config))
                                    .ok()
                                    .map(|l| l.project)
                            })
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or save one with `ml-exp config set --project P`",
                            )?;
                        ml_exp_core::identity::validate_id(&project)?;
                        client.health()?;
                        let mut path = format!(
                            "/api/runs/{}?limit={limit}",
                            observation::segment(&project)?
                        );
                        if all {
                            path.push_str("&include_expired=true");
                        } else if active {
                            path.push_str("&include_expired=false");
                        }
                        let effective_state = if active {
                            Some(
                                "running,starting,queued,building,preparing_image,finalizing,submitting,unconfirmed",
                            )
                        } else {
                            state.as_deref()
                        };
                        if let Some(st) = effective_state {
                            let cleaned: Vec<&str> = st
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .collect();
                            if cleaned.is_empty()
                                || cleaned.iter().any(|s| {
                                    !s.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_')
                                })
                            {
                                return Err("invalid --state filter".into());
                            }
                            path.push_str(&format!("&state={}", cleaned.join(",")));
                        }
                        if let Some(ref g) = effective_group {
                            path.push_str(&format!("&group={}", observation::segment(g)?));
                        }
                        if let Some(ref ex) = executor {
                            path.push_str(&format!("&executor={}", observation::segment(ex)?));
                        }
                        if active_first {
                            path.push_str("&active_first=true");
                        }
                        let explicit_cols = !metric.is_empty();
                        let wanted_metrics = if metric.is_empty() {
                            repo_cfg.metrics
                        } else {
                            metric
                        };
                        let mut requested_cols: Vec<String> = Vec::new();
                        for m in &wanted_metrics {
                            let trimmed = m.trim();
                            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("step") {
                                let mapped = match trimmed.to_ascii_lowercase().as_str() {
                                    "tok/s" | "tps" | "tok_s" => "perf/tokens_per_sec",
                                    _ => trimmed,
                                };
                                requested_cols.push(mapped.to_owned());
                                let enc: String =
                                    url::form_urlencoded::byte_serialize(mapped.as_bytes())
                                        .collect();
                                path.push_str(&format!("&metric={enc}"));
                            }
                        }
                        let value = client.get(&path)?;
                        if args.json {
                            Output::Json(value)
                        } else {
                            let hide_unsubmitted = state.is_none() && !active && !all;
                            if explicit_cols && !requested_cols.is_empty() {
                                if let Some(runs) = value["runs"].as_array() {
                                    let empty_cols: Vec<&str> = requested_cols
                                        .iter()
                                        .map(String::as_str)
                                        .filter(|col| {
                                            !runs.iter().any(|r| {
                                                r.get("metrics")
                                                    .and_then(|m| m.get(col))
                                                    .is_some_and(|v| !v.is_null())
                                            })
                                        })
                                        .collect();
                                    if !empty_cols.is_empty() && !runs.is_empty() {
                                        eprintln!(
                                            "note: no values found for column(s) {} (common keys: val/loss, val/bpb, train/loss, perf/tokens_per_sec)",
                                            empty_cols.join(", ")
                                        );
                                    }
                                }
                            }
                            Output::Text(presentation::run_list_with_options(
                                &value,
                                hide_unsubmitted,
                                wide,
                            ))
                        }
                    }
                }
                Command::Agent { command } => match command {
                    AgentCmd::Ls { all } => {
                        let mut value = client.get("/api/agents")?;
                        let hidden =
                            ml_exp_client::agent::filter_listing(&mut value, "agents", all, |_| {
                                true
                            });
                        if args.json {
                            Output::Json(value)
                        } else if hidden > 0
                            && value["agents"].as_array().is_some_and(Vec::is_empty)
                        {
                            Output::Text("No active agents. Use ml-exp agent ls --all to see hidden executors.".into())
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
                        if args.json {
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
                            let upgrading =
                                v["upgrading_sessions"].as_array().map_or(0, |a| a.len());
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
                                lines.push(format!(
                                    "Agent '{executor}': no online sessions connected."
                                ));
                            }
                            results.push(v);
                        }
                        if args.json {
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
                                    "specify either --executor <ID> or --executor-prefix <PREFIX>"
                                        .into(),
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
                            let value =
                                client.post("/api/agents/tokens", &serde_json::to_value(&body)?)?;
                            if args.json {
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
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(ml_exp_client::agent::format_token_list(&value))
                            }
                        }
                        AgentTokenCmd::Revoke { token_id } => {
                            let value = client.delete(&format!("/api/agents/tokens/{token_id}"))?;
                            if args.json {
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
                            let value =
                                ml_exp_client::colab::list_sessions_view(&client, &colab_bin)?;
                            if args.json {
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
                            let server_url = server
                                .or_else(|| settings.url.clone())
                                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
                            let value = ml_exp_client::colab::up(
                                &client,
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
                            if args.json {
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
                                &client,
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
                            let value = ml_exp_client::runpod::list_pods_view(&client, &key)?;
                            if args.json {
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
                            let server_url = server
                                .or_else(|| settings.url.clone())
                                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
                            let value = ml_exp_client::runpod::up(
                                &client,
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
                            if args.json {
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
                            let server_url = server
                                .or_else(|| settings.url.clone())
                                .ok_or("missing server URL (configure via `ml-exp config` or pass `--server`)")?;
                            ml_exp_client::runpod::autoscale(
                                &client,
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
                            let value = ml_exp_client::modal::list_apps_view(&client, &modal_bin)?;
                            if args.json {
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
                                &client,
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
                            if args.json {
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
                                &client,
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
                },
                Command::Backend {
                    executors,
                    refresh,
                    timeout,
                    all,
                } => {
                    let effective_timeout_secs = timeout
                        .or(ambient_repo_cfg.backend_timeout_seconds)
                        .unwrap_or(if refresh { 30 } else { 5 });
                    let req_timeout = std::time::Duration::from_secs(effective_timeout_secs);
                    let get_path = |cli: &Client, p: &str| cli.get_timeout(p, req_timeout);
                    let post_path = |cli: &Client, p: &str, b: &serde_json::Value| {
                        cli.post_timeout(p, b, req_timeout)
                    };
                    client.health()?;
                    let mut targets = executors;
                    if targets.is_empty() && refresh {
                        let explicit_active: Vec<String> = ambient_repo_cfg
                            .active_executors
                            .iter()
                            .filter(|s| !s.contains('*') && !s.contains('?'))
                            .filter(|s| all || ambient_repo_cfg.allows_executor_in_listing(s))
                            .cloned()
                            .collect();
                        if !explicit_active.is_empty() {
                            targets = explicit_active;
                        } else if let Some(ex) = ambient_repo_cfg
                            .executor
                            .clone()
                            .or_else(|| settings.executor.clone())
                        {
                            targets.push(ex);
                        } else {
                            return Err(
                                "specify `<EXECUTOR>...` to refresh, or set `executor` / `active_executors` in ml-exp.toml"
                                    .into(),
                            );
                        }
                    }
                    for ex in &targets {
                        ml_exp_core::identity::validate_id(ex)?;
                    }
                    if targets.is_empty() {
                        let mut value = get_path(&client, "/api/executors")?;
                        let hidden_count = ml_exp_client::agent::filter_listing(
                            &mut value,
                            "executors",
                            all,
                            |id| ambient_repo_cfg.allows_executor_in_listing(id),
                        );
                        if args.json {
                            Output::Json(value)
                        } else {
                            let mut rendered = presentation::backend_summary(&value);
                            if hidden_count > 0 {
                                rendered.push_str(&format!(
                                    "\n({hidden_count} executor(s) hidden. Use --all to include them.)"
                                ));
                            }
                            Output::Text(rendered)
                        }
                    } else if targets.len() == 1 {
                        let executor = &targets[0];
                        let path = format!("/api/backends/{executor}/capacity");
                        let value = if refresh {
                            post_path(&client, &format!("{path}/refresh"), &serde_json::json!({}))?
                        } else {
                            get_path(&client, &path)?
                        };
                        if args.json {
                            Output::Json(value)
                        } else {
                            Output::Text(presentation::backend_summary(&value))
                        }
                    } else {
                        let multi_timeout = req_timeout;
                        let results: Vec<serde_json::Value> = std::thread::scope(|scope| {
                            let handles: Vec<_> = targets
                                .iter()
                                .map(|ex| {
                                    let ex_name = ex.clone();
                                    let cli = &client;
                                    scope.spawn(move || {
                                        let path = format!("/api/backends/{ex_name}/capacity");
                                        let res = if refresh {
                                            cli.post_timeout(
                                                &format!("{path}/refresh"),
                                                &serde_json::json!({}),
                                                multi_timeout,
                                            )
                                        } else {
                                            cli.get_timeout(&path, multi_timeout)
                                        };
                                        match res {
                                            Ok(v) => v,
                                            Err(err) => serde_json::json!({
                                                "executor_id": ex_name,
                                                "status": "OFFLINE",
                                                "diagnostic": format!("TIMEOUT_OR_UNREACHABLE ({err})"),
                                            }),
                                        }
                                    })
                                })
                                .collect();
                            handles
                                .into_iter()
                                .map(|h| {
                                    h.join().unwrap_or_else(|_| {
                                        serde_json::json!({"status": "ERROR", "diagnostic": "worker panicked"})
                                    })
                                })
                                .collect()
                        });
                        if args.json {
                            Output::Json(serde_json::json!({"backends": results}))
                        } else {
                            Output::Text(presentation::backend_multi_table(&results))
                        }
                    }
                }
                Command::Admin { .. } => {
                    let health = client.health()?;
                    Output::Json(ml_exp_client::administration::execute(
                        &client,
                        admin_plan.ok_or("admin plan unavailable")?,
                        &health,
                    )?)
                }
                Command::Debug { .. } => {
                    let health = client.health()?;
                    Output::Json(ml_exp_client::debug::execute(
                        &client,
                        debug_plan.ok_or("debug plan unavailable")?,
                        &health,
                    )?)
                }
                Command::Environment { command } => {
                    let health = client.health()?;
                    let value = if let ml_exp_client::runtime::Command::Build {
                        dir,
                        executor,
                        project,
                        dockerfile,
                        no_wait,
                    } = command
                    {
                        let directory = dir.unwrap_or_else(|| PathBuf::from("."));
                        let raw_cfg = ml_exp_client::repo_config::RepoConfig::discover(&directory)
                            .unwrap_or_default();
                        let exec = executor
                            .or(raw_cfg.executor.clone())
                            .or_else(|| settings.executor.clone())
                            .ok_or(
                                "pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`",
                            )?;
                        let repo_cfg = raw_cfg.for_executor(Some(&exec));
                        let proj = project
                            .or(repo_cfg.project)
                            .or_else(|| settings.project.clone())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`",
                            )?;
                        let df = dockerfile
                            .or(repo_cfg.dockerfile)
                            .unwrap_or_else(|| "Dockerfile".into());
                        let quiet = args.json;
                        ml_exp_client::runtime::build(
                            &client,
                            &health,
                            &directory,
                            &proj,
                            &exec,
                            &df,
                            !no_wait,
                            |msg| {
                                if !quiet {
                                    eprintln!("{msg}");
                                }
                            },
                        )?
                    } else {
                        ml_exp_client::runtime::execute(
                            &client,
                            runtime_plan.ok_or("runtime plan unavailable")?,
                            &health,
                        )?
                    };
                    if args.json {
                        Output::Json(value)
                    } else {
                        Output::Text(presentation::runtime_view(&value))
                    }
                }
                Command::Data { command } => {
                    let health = client.health()?;
                    let default_p = || {
                        ambient_repo_cfg
                            .project
                            .clone()
                            .or_else(|| settings.project.clone())
                            .ok_or(
                                "pass --project, set `project` in ml-exp.toml, or run `ml-exp config set --project P`",
                            )
                    };
                    let default_e = || {
                        ambient_repo_cfg
                            .executor
                            .clone()
                            .or_else(|| settings.executor.clone())
                            .ok_or(
                                "pass --executor, set `executor` in ml-exp.toml, or run `ml-exp config set --executor E`",
                            )
                    };
                    match command {
                        Data::Diagnose { project,executor,asset,request_id,provider:true,lines,.. } => {
                            if !(1..=2000).contains(&lines) {
                                return Err(ml_exp_client::Error::Observation("diagnose requires 1..2000 lines").into());
                            }
                            Output::Json(client.post(&format!("/api/projects/{project}/datasets/{executor}/{asset}/publications/{request_id}/provider-diagnostics/refresh?lines={lines}"),&serde_json::json!({}))?)
                        },
                        Data::Diagnose { project,executor,asset,request_id,status,.. } => {
                            let path=format!("/api/projects/{project}/datasets/{executor}/{asset}/publications/{request_id}/diagnostic");
                            let value=if status { client.get(&path)? } else { client.post(&path,&serde_json::json!({}))? };
                            Output::Json(ml_exp_client::submissions::diagnostic_response(value,&serde_json::json!({"project":project,"executor":executor,"asset_id":asset,"request_id":request_id}))?)
                        },
                        Data::ImportOss { project, executor, object_key, sha256, archive_bytes, alias } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let mut value = datasets::import_oss(
                                &client,
                                &project,
                                &executor,
                                ml_exp_core::datasets::oss::Import { object_key, sha256, archive_bytes },
                                &health,
                            )?;
                            if let Some(alias_name) = alias.as_deref() {
                                if let Some(asset_id) = value["asset_id"].as_str().map(str::to_owned) {
                                    datasets::set_alias(&client, &project, alias_name, Some(&asset_id))?;
                                    if let Some(obj) = value.as_object_mut() {
                                        obj.insert("alias".into(), serde_json::json!(alias_name));
                                    }
                                }
                            }
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_upload(&value))
                            }
                        }
                        Data::List { project, executor, shared } => {
                            if shared {
                                let execs = client.get("/api/executors")?;
                                if let Some(ref ex) = executor {
                                    ml_exp_core::identity::validate_id(ex)?;
                                }
                                if args.json {
                                    let rows: Vec<serde_json::Value> = execs["executors"]
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .filter(|e| {
                                            executor.as_deref().is_none_or(|want| e["executor_id"] == want)
                                        })
                                        .flat_map(|e| {
                                            let eid = e["executor_id"].as_str().unwrap_or("-").to_owned();
                                            e.pointer("/capabilities/shared_datasets")
                                                .and_then(|v| v.as_array())
                                                .into_iter()
                                                .flatten()
                                                .map(move |d| {
                                                    serde_json::json!({
                                                        "executor": eid,
                                                        "name": d["name"],
                                                        "path": d["path"],
                                                        "description": d["description"],
                                                    })
                                                })
                                                .collect::<Vec<_>>()
                                        })
                                        .collect();
                                    Output::Json(serde_json::json!({"shared_datasets": rows}))
                                } else {
                                    Output::Text(presentation::shared_datasets_table(
                                        &execs,
                                        executor.as_deref(),
                                    ))
                                }
                            } else {
                                let project = match project { Some(p) => p, None => default_p()? };
                                let executor = match executor { Some(e) => e, None => default_e()? };
                                datasets::validate(&project, &executor, None)?;
                                let mut list_val = datasets::list(&client, &project, &executor, &health)?;
                                if let Ok(aliases_doc) = datasets::aliases(&client, &project) {
                                    if let Some(obj) = list_val.as_object_mut() {
                                        obj.insert("aliases".into(), aliases_doc["aliases"].clone());
                                    }
                                }
                                if args.json {
                                    Output::Json(list_val)
                                } else {
                                    Output::Text(presentation::dataset_list(&list_val))
                                }
                            }
                        }
                        Data::Alias {
                            alias,
                            asset,
                            delete,
                            project,
                        } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let target = if delete { None } else { asset.as_deref() };
                            let value = datasets::set_alias(&client, &project, &alias, target)?;
                            if args.json {
                                Output::Json(value)
                            } else if delete {
                                Output::Text(format!("Deleted alias @{alias} in project {project}."))
                            } else {
                                Output::Text(format!(
                                    "Bound @{alias} -> {} in project {project}.",
                                    asset.as_deref().unwrap_or("-")
                                ))
                            }
                        }
                        Data::Aliases { project } => {
                            let project = match project { Some(p) => p, None => default_p()? };
                            let value = datasets::aliases(&client, &project)?;
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_aliases(&value))
                            }
                        }
                        Data::Sync {
                            name,
                            from_executor,
                            to_executor,
                            src_path,
                            dst_path,
                            description,
                            status,
                            detach,
                        } => {
                            let mut doc = if let Some(sync_id) = status {
                                client.get(&format!("/api/data/sync/{sync_id}"))?
                            } else {
                                let name = name.ok_or("specify dataset name")?;
                                let from_ex = from_executor.ok_or("specify --from <executor>")?;
                                let to_ex = to_executor.ok_or("specify --to <executor>")?;
                                client.post(
                                    "/api/data/sync",
                                    &serde_json::json!({
                                        "name": name,
                                        "from_executor": from_ex,
                                        "to_executor": to_ex,
                                        "src_path": src_path,
                                        "dst_path": dst_path,
                                        "description": description,
                                    }),
                                )?
                            };
                            let sync_id = doc["sync_id"].as_str().unwrap_or("").to_owned();
                            let mut last_phase = doc["phase"].as_str().unwrap_or("").to_owned();
                            if !args.json {
                                eprintln!(
                                    "[ml-exp data sync] {} ({} -> {}, mode={}, phase={})",
                                    sync_id,
                                    doc["from_executor"].as_str().unwrap_or("?"),
                                    doc["to_executor"].as_str().unwrap_or("?"),
                                    doc["mode"].as_str().unwrap_or("?"),
                                    last_phase,
                                );
                            }
                            if !detach {
                                while !matches!(
                                    doc["state"].as_str().unwrap_or(""),
                                    "SUCCEEDED" | "FAILED"
                                ) {
                                    std::thread::sleep(std::time::Duration::from_secs(3));
                                    doc = client.get(&format!("/api/data/sync/{sync_id}"))?;
                                    let phase = doc["phase"].as_str().unwrap_or("");
                                    if !args.json && phase != last_phase {
                                        last_phase = phase.to_owned();
                                        eprintln!(
                                            "[ml-exp data sync] {} phase={} ({})",
                                            sync_id,
                                            last_phase,
                                            doc["detail"].as_str().unwrap_or(""),
                                        );
                                    }
                                }
                            }
                            if args.json {
                                Output::Json(doc)
                            } else {
                                let st = doc["state"].as_str().unwrap_or("UNKNOWN");
                                let detail = doc["detail"].as_str().unwrap_or("");
                                let dst = doc["dst_path"].as_str().unwrap_or("-");
                                let regs: Vec<&str> = doc["registered_executors"]
                                    .as_array()
                                    .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                                    .unwrap_or_default();
                                if st == "FAILED" {
                                    return Err(ml_exp_client::Error::Submit(format!(
                                        "data sync {sync_id} failed ({detail})"
                                    ))
                                    .into());
                                }
                                let reg_str = if regs.is_empty() {
                                    String::new()
                                } else {
                                    format!(" | registered on: {}", regs.join(", "))
                                };
                                Output::Text(format!(
                                    "Data sync {sync_id}: {st} ({}) -> {dst}{reg_str}",
                                    doc["mode"].as_str().unwrap_or("?")
                                ))
                            }
                        }
                        Data::Download { asset_pos, asset, output, project, executor } => {
                            let asset = asset_pos.or(asset).ok_or("specify `<ASSET>`")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let value = datasets::download(&client, &project, &executor, &asset, &output, &health)?;
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(format!("Downloaded {asset} to {}.", output.display()))
                            }
                        }
                        Data::Publish{project,executor,asset,request_id,confirmation,runtime}=>Output::Json(client.post(&format!("/api/projects/{project}/datasets/{executor}/{asset}/publish"),&serde_json::json!({"request_id":request_id,"confirmation":confirmation,"runtime_id":runtime}))?),
                        Data::Upload {
                            dir_pos,
                            directory,
                            project,
                            executor,
                            via_server,
                            alias,
                        } => {
                            let directory = dir_pos.or(directory).ok_or("specify directory to upload")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            let catalogue = client.get("/api/executors")?;
                            if catalogue["executors"].as_array().is_some_and(|rows| {
                                rows.iter().any(|row| row["executor_id"] == executor
                                    && row["capabilities"]["dataset_upload"] == false)
                            }) {
                                return Err(format!("{executor} does not support dataset upload. Check --executor before packing this directory").into());
                            }
                            let mut value = datasets::upload(
                                &client,
                                &project,
                                &executor,
                                &directory,
                                &health,
                                via_server,
                            )?;
                            if let Some(alias_name) = alias.as_deref() {
                                if let Some(asset_id) = value["asset_id"].as_str().map(str::to_owned) {
                                    datasets::set_alias(&client, &project, alias_name, Some(&asset_id))?;
                                    if let Some(obj) = value.as_object_mut() {
                                        obj.insert("alias".into(), serde_json::json!(alias_name));
                                    }
                                }
                            }
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::dataset_upload(&value))
                            }
                        }
                        Data::Show {
                            asset_pos,
                            asset,
                            project,
                            executor,
                        } => {
                            let asset = asset_pos.or(asset).ok_or("specify `<ASSET>`")?;
                            let project = match project { Some(p) => p, None => default_p()? };
                            let executor = match executor { Some(e) => e, None => default_e()? };
                            Output::Json(datasets::show(&client, &project, &executor, &asset, &health)?)
                        }
                    }
                }
                Command::Check => Output::Json(client.health()?),
                Command::Get { path } => Output::Json(client.get(&path)?),
                Command::Project { .. } => {
                    let health = client.health()?;
                    Output::Json(projects::execute(
                        &client,
                        project_plan.as_ref().expect("validated project plan"),
                        &health,
                    )?)
                }
                Command::Source { command } => {
                    let health = client.health()?;
                    Output::Json(match command {
                        Source::Import { project, directory } => {
                            sources::import_directory(&client, &project, &directory, &health)?
                        }
                        Source::Show { project, source } => {
                            sources::read(&client, &project, &source, &health)?
                        }
                        Source::Lookup { project, sha256 } => {
                            sources::lookup_archive(&client, &project, &sha256, &health)?
                        }
                    })
                }
                Command::Run {
                    command:
                        Run::Attach {
                            project,
                            file,
                            metrics,
                            state,
                            watch,
                            finish,
                        },
                } => {
                    let finish = finish
                        .map(|f| serde_json::from_value(serde_json::json!(f.to_uppercase())))
                        .transpose()?;
                    let mode = if watch {
                        ml_exp_client::local::Mode::Watch
                    } else {
                        finish
                            .map(ml_exp_client::local::Mode::Finish)
                            .unwrap_or(ml_exp_client::local::Mode::Once)
                    };
                    Output::Json(ml_exp_client::local::attach(
                        &client,
                        &project,
                        &file,
                        &metrics,
                        &state,
                        mode,
                        |value| {
                            if watch {
                                let _ = write_stdout_line(&value.to_string());
                            }
                        },
                    )?)
                }
                Command::Run {
                    command: Run::LocalStatus { project, run },
                } => {
                    client.health()?;
                    Output::Json(ml_exp_client::local::status(&client, &project, &run)?)
                }
                Command::Run { command } => {
                    let health = client.health()?;
                    match command {
                        Run::Batch {
                            project, state_dir, ..
                        } => Output::Json(ml_exp_client::batch::prepare(
                            &client,
                            &project,
                            batch.as_ref().ok_or("batch unavailable")?,
                            &state_dir,
                            &health,
                        )?),
                        Run::BatchStatus { state_dir } => {
                            Output::Json(ml_exp_client::batch::status(&client, &state_dir)?)
                        }
                        Run::BatchContinue {
                            state_dir,
                            confirmation,
                        } => Output::Json(ml_exp_client::batch::advance(
                            &client,
                            &state_dir,
                            &confirmation,
                        )?),
                        Run::BatchSubmit {
                            state_dir,
                            max_active,
                            confirmation,
                        } => Output::Json(ml_exp_client::batch::dispatch(
                            &client,
                            &state_dir,
                            max_active,
                            &confirmation,
                            &health,
                        )?),
                        Run::Start { project, state, .. } => {
                            Output::Json(ml_exp_client::preparations::prepare(
                                &client,
                                &project,
                                experiment.as_ref().ok_or("experiment unavailable")?,
                                &state,
                                &health,
                            )?)
                        }
                        Run::Continue {
                            project,
                            preparation,
                            confirmation,
                        } => Output::Json(ml_exp_client::preparations::advance(
                            &client,
                            &project,
                            &preparation,
                            &confirmation,
                        )?),
                        Run::Collect { submission } => {
                            results(artifacts::observe(&client, &submission, true, &health)?)
                        }
                        Run::PurgeState {
                            project,
                            run,
                            attempt,
                            confirmation,
                            ..
                        } => Output::Json(ml_exp_client::purge_state::purge(
                            &client,
                            project.as_deref().ok_or("missing project")?,
                            run.as_deref().ok_or("missing run")?,
                            attempt.as_deref(),
                            &confirmation,
                        )?),
                        Run::Artifacts { submission } => {
                            Output::Json(artifacts::observe(&client, &submission, false, &health)?)
                        }
                        Run::Files { submission } => {
                            Output::Json(artifacts::files(&client, &submission, &health)?)
                        }
                        Run::File {
                            submission,
                            path,
                            output,
                        } => Output::Json(artifacts::download_file(
                            &client,
                            &submission,
                            &path,
                            &output,
                            &health,
                        )?),
                        Run::Download {
                            submission,
                            output,
                            keep,
                            keep_state,
                        } => {
                            if keep_state {
                                ml_exp_client::purge_state::set_keep_state_for_submission(
                                    &client,
                                    &submission,
                                    true,
                                )?;
                            }
                            let mut val =
                                artifacts::download(&client, &submission, &output, !keep, &health)?;
                            if keep_state {
                                if let Some(obj) = val.as_object_mut() {
                                    obj.insert("keep_state".into(), serde_json::json!(true));
                                }
                            }
                            results(val)
                        }
                        Run::Attach { .. } | Run::LocalStatus { .. } => {
                            unreachable!("local commands handled above")
                        }
                        Run::Checkpoints { attempt, .. } if !args.json => {
                            Output::Text(presentation::checkpoints(
                                &submissions::execute(
                                    &client,
                                    submission_plan.as_ref().expect("validated native plan"),
                                    &health,
                                )?,
                                attempt.is_some(),
                            ))
                        }
                        Run::Tracking { .. } if !args.json => {
                            Output::Text(presentation::tracking(&submissions::execute(
                                &client,
                                submission_plan.as_ref().expect("validated native plan"),
                                &health,
                            )?))
                        }
                        Run::Tracking { .. }
                        | Run::Sync { .. }
                        | Run::History { .. }
                        | Run::Retry { .. }
                        | Run::Create { .. }
                        | Run::Prepare { .. }
                        | Run::Preparation { .. }
                        | Run::Submission { .. }
                        | Run::Renew { .. }
                        | Run::Execute { .. }
                        | Run::Cancel { .. }
                        | Run::Reconcile { .. }
                        | Run::Refresh { .. }
                        | Run::Checkpoint { .. }
                        | Run::Checkpoints { .. } => Output::Json(submissions::execute(
                            &client,
                            submission_plan.as_ref().expect("validated native plan"),
                            &health,
                        )?),
                        Run::Status {
                            target,
                            details,
                            concise,
                            verbose_json,
                            spec,
                            ..
                        } => {
                            if spec {
                                let status_val = status::observe(
                                    &client,
                                    &health,
                                    saved.as_ref(),
                                    target.selection(),
                                    false,
                                )?;
                                let proj = status_val["project"].as_str().unwrap_or_default();
                                let rid = status_val["run_id"].as_str().unwrap_or_default();
                                let run_doc = if !proj.is_empty() && !rid.is_empty() {
                                    client
                                        .get(&format!("/api/runs/{proj}/{rid}"))
                                        .unwrap_or_else(|_| serde_json::json!({}))
                                } else {
                                    serde_json::json!({})
                                };
                                let structured =
                                    presentation::run_spec_structured(&status_val, &run_doc);
                                if args.json {
                                    Output::Json(structured)
                                } else {
                                    Output::Text(presentation::format_run_spec(&structured))
                                }
                            } else {
                                let named = target.attempt.is_some();
                                let render = |val: &serde_json::Value| {
                                    if concise && !details {
                                        presentation::concise_status_for(val, named)
                                    } else {
                                        presentation::status_summary_for(val, named)
                                    }
                                };
                                let json_view = |val: &serde_json::Value| {
                                    if !concise || verbose_json || details {
                                        val.clone()
                                    } else {
                                        presentation::compact_status_json(val)
                                    }
                                };
                                let value = if let Some(duration) = watch_duration {
                                    watch::observe(
                                        &client,
                                        &health,
                                        saved.as_ref(),
                                        target.selection(),
                                        details,
                                        duration,
                                        |value| {
                                            let update = if args.json {
                                                serde_json::to_string(&json_view(value))
                                                    .map_err(|_| ml_exp_client::Error::Response)?
                                            } else {
                                                render(value).map_err(|_| {
                                                ml_exp_client::Error::Observation(
                                                    "cannot render malformed experiment evidence",
                                                )
                                            })?
                                            };
                                            eprintln!("{update}");
                                            Ok(())
                                        },
                                    )?
                                } else {
                                    status::observe(
                                        &client,
                                        &health,
                                        saved.as_ref(),
                                        target.selection(),
                                        details,
                                    )?
                                };
                                if args.json {
                                    Output::Json(json_view(&value))
                                } else {
                                    Output::Text(render(&value)?)
                                }
                            }
                        }
                        Run::Logs {
                            mut target,
                            stream,
                            lines,
                            head,
                            summary,
                            raw,
                            grep,
                            all,
                            ..
                        } => {
                            let verified_submission = if let Some(plan) = submission_plan.as_ref() {
                                let value = submissions::execute(&client, plan, &health)?;
                                target.bind_log_submission(&value)?;
                                Some(
                                    value["submission_id"]
                                        .as_str()
                                        .ok_or(ml_exp_client::Error::Response)?
                                        .to_owned(),
                                )
                            } else {
                                None
                            };
                            if summary {
                                let head_logs_val = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Logs {
                                        stream: "stdout".into(),
                                        lines: 25,
                                        head: true,
                                    },
                                )
                                .ok();
                                let logs_val = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Logs {
                                        stream: "both".into(),
                                        lines: 200,
                                        head: false,
                                    },
                                )?;
                                let metrics_val = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Metrics {
                                        max_points: 5000,
                                        names: None,
                                    },
                                )
                                .or_else(|_| {
                                    read::observe(
                                        &client,
                                        saved.as_ref(),
                                        target.selection(),
                                        read::View::Metrics {
                                            max_points: 1000,
                                            names: None,
                                        },
                                    )
                                })
                                .ok();
                                let run_label = target
                                    .run
                                    .as_deref()
                                    .or_else(|| logs_val["run_id"].as_str())
                                    .unwrap_or("run");
                                let structured = presentation::logs_summary_structured(
                                    run_label,
                                    head_logs_val.as_ref(),
                                    &logs_val,
                                    metrics_val.as_ref(),
                                    &ambient_repo_cfg.metrics,
                                );
                                if args.json {
                                    Output::Json(structured)
                                } else {
                                    Output::Text(
                                        structured["summary"]
                                            .as_str()
                                            .unwrap_or_default()
                                            .to_owned(),
                                    )
                                }
                            } else {
                                if !(1..=10000).contains(&lines) {
                                    return Err(ml_exp_client::Error::Observation(
                                        "logs require stdout/stderr/both and 1..10000 lines",
                                    )
                                    .into());
                                }
                                let fetch_lines = if all {
                                    10_000
                                } else if grep.is_some() {
                                    lines.clamp(2000, 10_000)
                                } else {
                                    lines
                                };
                                let mut value = read::observe(
                                    &client,
                                    saved.as_ref(),
                                    target.selection(),
                                    read::View::Logs {
                                        stream: stream.clone(),
                                        lines: fetch_lines,
                                        head: head && !all,
                                    },
                                )?;
                                if value["availability"] != "NO_ATTEMPT"
                                    && (all || (grep.is_some() && !head))
                                {
                                    enrich_full_logs(
                                        &client,
                                        &health,
                                        &config,
                                        saved.as_ref(),
                                        &target,
                                        &stream,
                                        LogScan {
                                            full: all,
                                            verified_submission,
                                        },
                                        &mut value,
                                    );
                                }
                                if let Some(pat) = grep.as_deref() {
                                    let max_keep = if all { 50_000 } else { lines as usize };
                                    presentation::filter_logs(&mut value, pat, max_keep);
                                }
                                if args.json {
                                    Output::Json(value)
                                } else {
                                    let rendered =
                                        presentation::logs_with_options(&value, &stream, !raw);
                                    if rendered.is_empty() {
                                        let hint = presentation::empty_logs_hint(
                                            &value,
                                            &stream,
                                            grep.as_deref(),
                                        );
                                        Output::Text(hint)
                                    } else {
                                        Output::Text(rendered)
                                    }
                                }
                            }
                        }
                        Run::AppendDerived {
                            target,
                            metrics,
                            confirmation,
                            ..
                        } => Output::Json(ml_exp_client::derived::append(
                            &client,
                            saved.as_ref(),
                            target.selection(),
                            &metrics,
                            &confirmation,
                        )?),
                        Run::RebuildWandb {
                            target,
                            exclude_names,
                            confirmation,
                            ..
                        } => Output::Json(ml_exp_client::wandb_rebuild::rebuild(
                            &client,
                            saved.as_ref(),
                            target.selection(),
                            &exclude_names,
                            &confirmation,
                        )?),
                        Run::Diagnose { target, lines, .. } => {
                            let value = read::provider_diagnostics(
                                &client,
                                saved.as_ref(),
                                target.selection(),
                                lines,
                            )?;
                            if args.json {
                                Output::Json(value)
                            } else {
                                Output::Text(presentation::provider_diagnostics(&value))
                            }
                        }
                        Run::Metrics {
                            target,
                            max_points,
                            names,
                            overview,
                            details,
                            final_step,
                            ..
                        } => {
                            let raw = read::observe(
                                &client,
                                saved.as_ref(),
                                target.selection(),
                                read::View::Metrics {
                                    max_points: if overview { 100_000 } else { max_points },
                                    names: (!names.is_empty()).then_some(names),
                                },
                            )?;
                            if !overview {
                                Output::Json(raw)
                            } else {
                                let records =
                                    raw["records"].as_array().ok_or("missing metric records")?;
                                if raw["downsampled"] == true {
                                    return Err("cannot rank downsampled metrics".into());
                                }
                                let rules = raw
                                    .get("display")
                                    .cloned()
                                    .map(serde_json::from_value)
                                    .transpose()?
                                    .unwrap_or_default();
                                let mut view = ml_exp_core::metric_view::overview(
                                    records, &rules, final_step, details,
                                );
                                for key in [
                                    "project",
                                    "run_id",
                                    "attempt_id",
                                    "truncated",
                                    "periodic_eval",
                                ] {
                                    if let Some(v) = raw.get(key) {
                                        view[key] = v.clone();
                                    }
                                }
                                if args.json {
                                    Output::Json(view)
                                } else {
                                    Output::Text(presentation::metrics_overview(&view))
                                }
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    };
    match result {
        Output::Json(value) => write_stdout_line(&serde_json::to_string_pretty(&value)?)?,
        Output::Text(text) => write_stdout_line(&text)?,
    }
    Ok(())
}
fn stitch_log_segments(acc: &mut Vec<String>, next: Vec<String>) {
    if next.is_empty() {
        return;
    }
    if acc.is_empty() {
        *acc = next;
        return;
    }
    if next.starts_with(acc.as_slice())
        || (acc.len() >= 3
            && acc.len() <= next.len()
            && next.windows(acc.len()).any(|w| w == acc.as_slice()))
    {
        *acc = next;
        return;
    }
    let max_k = acc.len().min(next.len()).min(500);
    let mut overlap = 0usize;
    for k in (1..=max_k).rev() {
        if acc[acc.len() - k..] == next[..k] {
            overlap = k;
            break;
        }
    }
    acc.extend_from_slice(&next[overlap..]);
}

struct LogScan {
    full: bool,
    verified_submission: Option<String>,
}

impl LogScan {
    fn archive_submission(&self, lookup: impl FnOnce() -> Option<String>) -> Option<String> {
        self.verified_submission.clone().or_else(lookup)
    }

    fn allows_provider_refresh(&self) -> bool {
        self.full && self.verified_submission.is_none()
    }
}

#[allow(clippy::too_many_arguments)]
fn enrich_full_logs(
    client: &Client,
    health: &serde_json::Value,
    config: &std::path::Path,
    saved: Option<&serde_json::Value>,
    target: &Target,
    stream: &str,
    scan: LogScan,
    value: &mut serde_json::Value,
) {
    let want_streams: &[(&str, &str)] = match stream {
        "stdout" => &[("stdout", "stdout.log")],
        "stderr" => &[("stderr", "stderr.log")],
        _ => &[("stdout", "stdout.log"), ("stderr", "stderr.log")],
    };
    let mut archived_done = [false; 2];

    // A local tail can start at byte zero and still omit lines or lag the final archive.
    for (idx, (name, _)) in want_streams.iter().enumerate() {
        let st = &value["streams"][*name];
        archived_done[idx] = st["mode"] == "local_file"
            && st["truncated"] == false
            && st["offset_bytes"] == 0
            && st["lines"]
                .as_array()
                .is_some_and(|ls| st["available_lines"] == ls.len())
            && st["sampled_bytes"]
                .as_u64()
                .is_some_and(|bytes| st["archive_bytes"] == bytes);
    }
    if scan.full
        && saved.is_none()
        && value["archive_ready"] != false
        && !archived_done.iter().take(want_streams.len()).all(|v| *v)
    {
        let proj = value["project"].as_str().or(target.project.as_deref());
        let run_id = value["run_id"].as_str().or(target.run.as_deref());
        if let (Some(p), Some(r)) = (proj, run_id) {
            let archive = scan.archive_submission(|| {
                let state_dir = submissions_directory(config);
                let attempt = value["attempt_id"].as_str().or(target.attempt.as_deref());
                ml_exp_client::submit::result_submission(
                    client,
                    &state_dir,
                    Some(p),
                    None,
                    r,
                    attempt,
                )
                .ok()?
                .submission_id
            });
            if let Some(sub_id) = archive {
                let names: Vec<_> = want_streams
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !archived_done[*i])
                    .map(|(_, (_, file))| *file)
                    .collect();
                if let Ok(logs) = artifacts::verified_logs(client, &sub_id, &names, health) {
                    for (idx, (sname, fname)) in want_streams.iter().enumerate() {
                        if let Some(bytes) = logs.get(*fname) {
                            let text = String::from_utf8_lossy(bytes);
                            let all_lines: Vec<serde_json::Value> = text
                                .lines()
                                .map(|l| {
                                    serde_json::Value::String(l.trim_end_matches('\r').to_owned())
                                })
                                .collect();
                            let count = all_lines.len();
                            if let Some(st_obj) = value
                                .get_mut("streams")
                                .and_then(|s| s.get_mut(*sname))
                                .and_then(|s| s.as_object_mut())
                            {
                                st_obj.insert("lines".into(), serde_json::Value::Array(all_lines));
                                st_obj.insert("available_lines".into(), serde_json::json!(count));
                                st_obj.insert("truncated".into(), serde_json::json!(false));
                                st_obj.insert(
                                    "mode".into(),
                                    serde_json::json!("verified_result_archive"),
                                );
                                archived_done[idx] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    if archived_done.iter().take(want_streams.len()).all(|&d| d) {
        return;
    }

    // 2. For active or unarchived Runs, stitch byte-0 startup head + optional provider pod logs + live tail.
    let head_doc = read::observe(
        client,
        saved,
        target.selection(),
        read::View::Logs {
            stream: stream.to_owned(),
            lines: 500,
            head: true,
        },
    )
    .ok();

    let need_provider = scan.allows_provider_refresh()
        && want_streams.iter().enumerate().any(|(idx, (sname, _))| {
            !archived_done[idx]
                && (value["streams"][*sname]["truncated"] == true
                    || value["streams"][*sname]["lines"]
                        .as_array()
                        .is_none_or(Vec::is_empty))
        });
    let pod_lines: Vec<String> = if need_provider {
        read::provider_diagnostics(client, saved, target.selection(), 10_000)
            .ok()
            .and_then(|diag| {
                diag["provider"]["pods"]
                    .as_array()
                    .and_then(|pods| pods.first())
                    .and_then(|pod| pod["logs"].as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_owned))
                            .collect::<Vec<_>>()
                    })
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    for (idx, (sname, _)) in want_streams.iter().enumerate() {
        if archived_done[idx] {
            continue;
        }
        let tail_vec: Vec<String> = value["streams"][*sname]["lines"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let head_vec: Vec<String> = head_doc
            .as_ref()
            .and_then(|h| h["streams"][*sname]["lines"].as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        let mut merged = Vec::new();
        stitch_log_segments(&mut merged, head_vec);
        if *sname == "stdout" && !pod_lines.is_empty() {
            stitch_log_segments(&mut merged, pod_lines.clone());
        }
        stitch_log_segments(&mut merged, tail_vec);

        if !merged.is_empty() {
            if let Some(st_obj) = value
                .get_mut("streams")
                .and_then(|s| s.get_mut(*sname))
                .and_then(|s| s.as_object_mut())
            {
                let count = merged.len();
                let json_lines: Vec<serde_json::Value> =
                    merged.into_iter().map(serde_json::Value::String).collect();
                st_obj.insert("lines".into(), serde_json::Value::Array(json_lines));
                let prev_avail = st_obj
                    .get("available_lines")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                st_obj.insert(
                    "available_lines".into(),
                    serde_json::json!(prev_avail.max(count)),
                );
            }
        }
    }
}

/// Read optional default experiment group from `ML_EXP_GROUP` environment variable.
pub(crate) fn env_group() -> Option<String> {
    std::env::var("ML_EXP_GROUP")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Query cross-project active (or filtered) Runs via `/api/active-runs`, falling back
/// to `/api/projects` + per-project `/api/runs/{project}` against older servers.
#[allow(clippy::too_many_arguments)]
fn fetch_active_runs(
    client: &Client,
    health: &serde_json::Value,
    limit: usize,
    state: Option<&str>,
    all_states: bool,
    include_expired: bool,
    project: Option<&str>,
    group: Option<&str>,
    executor: Option<&str>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    if let Some(p) = project {
        ml_exp_core::identity::validate_id(p)?;
    }
    if let Some(g) = group {
        ml_exp_core::identity::validate_id(g)?;
    }
    if let Some(e) = executor {
        ml_exp_core::identity::validate_id(e)?;
    }
    let cleaned_state = if let Some(st) = state {
        let parts: Vec<&str> = st
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty()
            || parts
                .iter()
                .any(|s| !s.bytes().all(|b| b.is_ascii_alphabetic() || b == b'_'))
        {
            return Err("invalid --state filter".into());
        }
        Some(parts.join(","))
    } else {
        None
    };

    let has_native_active = health["capabilities"].as_array().is_some_and(|caps| {
        caps.iter()
            .any(|c| c.as_str() == Some("native-active-runs.v1"))
    });
    if has_native_active {
        let mut path = format!("/api/active-runs?limit={limit}");
        if all_states && cleaned_state.is_none() {
            path.push_str("&state=all");
            if !include_expired {
                path.push_str("&include_expired=false");
            }
        } else if let Some(ref st) = cleaned_state {
            path.push_str(&format!("&state={st}"));
        }
        if include_expired && !all_states && cleaned_state.is_none() {
            path.push_str("&include_expired=true");
        }
        if let Some(p) = project {
            path.push_str(&format!("&project={}", observation::segment(p)?));
        }
        if let Some(g) = group {
            path.push_str(&format!("&group={}", observation::segment(g)?));
        }
        if let Some(e) = executor {
            path.push_str(&format!("&executor={}", observation::segment(e)?));
        }
        return Ok(client.get(&path)?);
    }

    // Fallback for servers before v0.21.0: enumerate projects and query each one.
    let project_list: Vec<String> = if let Some(p) = project {
        vec![p.to_owned()]
    } else {
        client
            .get("/api/projects")?
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| {
                        v.get("project")
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| v.as_str())
                            .map(str::to_owned)
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let effective_state = if all_states && cleaned_state.is_none() {
        None
    } else {
        Some(cleaned_state.as_deref().unwrap_or(
            "running,starting,queued,building,preparing_image,finalizing,submitting,unconfirmed",
        ))
    };
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let projects_scanned = project_list.len();
    for proj in &project_list {
        let mut path = format!("/api/runs/{}?limit={limit}", observation::segment(proj)?);
        if let Some(st) = effective_state {
            path.push_str(&format!("&state={st}"));
        }
        if let Ok(doc) = client.get(&path) {
            if let Some(arr) = doc["runs"].as_array() {
                for r in arr {
                    if let Some(g) = group {
                        if r["group"].as_str() != Some(g) {
                            continue;
                        }
                    }
                    if let Some(e) = executor {
                        if r["executor"].as_str() != Some(e) {
                            continue;
                        }
                    }
                    rows.push(r.clone());
                }
            }
        }
    }
    let total_matched = rows.len();
    let mut by_executor: std::collections::BTreeMap<
        String,
        (u64, u64, std::collections::BTreeMap<String, u64>),
    > = std::collections::BTreeMap::new();
    let mut total_gpus: u64 = 0;
    for r in &rows {
        let exec = r["executor"].as_str().unwrap_or("unknown").to_owned();
        let gpus = if r["state"] == "UNCONFIRMED" {
            0
        } else {
            r["gpus"].as_u64().unwrap_or(0)
        };
        let alloc = r["allocation"].as_str().unwrap_or("default").to_owned();
        total_gpus = total_gpus.saturating_add(gpus);
        let e = by_executor
            .entry(exec)
            .or_insert_with(|| (0, 0, std::collections::BTreeMap::new()));
        e.0 += 1;
        e.1 = e.1.saturating_add(gpus);
        if gpus > 0 {
            *e.2.entry(alloc).or_insert(0) += gpus;
        }
    }
    let by_executor_json: serde_json::Map<String, serde_json::Value> = by_executor
        .into_iter()
        .map(|(k, (runs_n, gpus_n, allocs))| {
            (
                k,
                serde_json::json!({"runs": runs_n, "gpus": gpus_n, "by_allocation": allocs}),
            )
        })
        .collect();
    rows.truncate(limit);
    Ok(serde_json::json!({
        "runs": rows,
        "total_matched": total_matched,
        "projects_scanned": projects_scanned,
        "group": group,
        "executor": executor,
        "project": project,
        "summary": {
            "total_runs": total_matched,
            "total_gpus": total_gpus,
            "by_executor": by_executor_json,
        },
    }))
}

/// Write one line to stdout without panicking when downstream pipes close early (`| head`, `| grep`).
pub(crate) fn write_stdout_line(text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    match out
        .write_all(text.as_bytes())
        .and_then(|_| out.write_all(b"\n"))
    {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err),
    }
}
type Confirm<'a> = &'a mut dyn FnMut(&str) -> Result<bool, ml_exp_client::Error>;
pub(crate) fn hooks<'a>(
    confirm: Confirm<'a>,
    progress: &'a mut dyn FnMut(&str),
    follow: bool,
) -> ml_exp_client::submit::Hooks<'a> {
    ml_exp_client::submit::Hooks {
        confirm,
        progress,
        poll: std::time::Duration::from_secs(5),
        deadline: std::time::Duration::from_secs(6 * 3600),
        silence: std::time::Duration::from_secs(600),
        follow,
        follow_poll: std::time::Duration::from_secs(15),
    }
}
pub(crate) fn printed(line: &str) {
    eprintln!("{line}");
}
/// The output is complete, and the command still fails if the job did not succeed.
pub(crate) fn report(
    value: serde_json::Value,
    json: bool,
) -> Result<Output, Box<dyn std::error::Error>> {
    let failed = ml_exp_client::submit::failure(&value);
    let output = if json {
        Output::Json(value)
    } else {
        Output::Text(ml_exp_client::submit::report_any(&value))
    };
    let Some(reason) = failed else {
        return Ok(output);
    };
    match output {
        Output::Json(value) => write_stdout_line(&serde_json::to_string_pretty(&value)?)?,
        Output::Text(text) => write_stdout_line(&text)?,
    }
    Err(Box::new(Reported(reason)))
}
/// A failure whose complete output is already on stdout, so `--json` adds no second
/// document for it.
#[derive(Debug)]
pub(crate) struct Reported(pub(crate) String);
impl std::fmt::Display for Reported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Reported {}
/// Show what will be spent and ask only when `--confirm` was requested (`!yes`).
pub(crate) fn confirm(summary: &str, yes: bool) -> Result<bool, ml_exp_client::Error> {
    use std::io::{IsTerminal, Write};
    if yes {
        return Ok(true);
    }
    eprintln!("{summary}");
    if !std::io::stdin().is_terminal() {
        return Err(ml_exp_client::Error::Observation(
            "nothing was done: pass --yes to go ahead without a terminal",
        ));
    }
    eprint!("Proceed? [y/N] ");
    std::io::stderr().flush().ok();
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|_| ml_exp_client::Error::Observation("nothing was done: no answer"))?;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes"))
}
const GROUPED_HELP: &str = "\
Submit experiments, inspect progress and retrieve verified results

Usage: ml-exp [OPTIONS] <COMMAND>

Execute & Evaluate:
  submit       Submit an experiment asynchronously (reads defaults from ml-exp.toml)
  attach-eval  Run post-hoc evaluation on an ended Run and attach eval/* metrics [aliases: eval, re-eval]
  exec         Run a zero-GPU ephemeral diagnostic command without creating a Run

Observe & Compare:
  list         List Runs with state, GPUs, north-star metrics and queue notes (-A for all projects) [alias: ls]
  status       Inspect concise status, frozen --spec, --checkpoints, or live --watch (-w) of Run(s)
  logs         Stream plain-text logs of <RUN> (-n tail, --head, --summary, --grep, --all)
  compare      Compare and align structured metric curves across Runs by step (--at-steps) [alias: metrics]
  wait         Wait for training progress, completion or verified results (see wait --help)

Lifecycle & Artifacts:
  resume       Continue or retry an ended/paused Run, or live-rescale (--gpus / --update-code / -o)
  cancel       Cancel one or more Runs (or --pause to pin state/ for later resume)
  results      Verify and unpack results, --list (-l), --glob, or --cat a single file
  purge        Reclaim backend state/ of ended Runs (--failed / --older-than) or inspect --usage

Compute, Data & Setup:
  backend      Inspect cluster/executor GPU capacity, quota and queue health (--refresh)
  agent        Enroll and autoscale elastic & BYO compute (RunPod, Modal, Colab, local GPUs)
  data         Upload, alias, list or cross-cluster sync immutable & shared datasets
  config       Save URL-bound credentials, default project/executor, or proxy settings
  init         Create an llm-training metric template and SDK example
  tracking     Suggest evaluation scores and tables from a Run
  workspace    Sync a W&B group workspace
  session-start  Check for updates and print agent context at session start
  feedback     Report a bug, friction or suggestion, or --list reports
  update       Install a checksum-verified release or view embedded release notes (--changelog)

Options:
      --url <URL>        API server URL [env: ML_EXPD_API_URL=]
      --config <CONFIG>  Client config path [env: ML_EXPD_CLIENT_CONFIG=]
      --proxy <PROXY>    Explicit proxy URL (http://, https://, socks5://, system, direct)
      --json             Return complete JSON rather than the human summary
  -h, --help             Print help (see a subcommand's flags with `ml-exp <COMMAND> --help`)
  -V, --version          Print version

Every command, including recovery and administration: ml-exp --help-all";

fn print_grouped_help() -> std::process::ExitCode {
    match write_stdout_line(GROUPED_HELP) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(_) => std::process::ExitCode::FAILURE,
    }
}

/// The default help lists what most people need. This one hides nothing.
fn help_all() -> std::process::ExitCode {
    let mut command = Args::command();
    let names: Vec<String> = command
        .get_subcommands()
        .map(|sub| sub.get_name().to_owned())
        .collect();
    for name in names {
        command = command.mut_subcommand(name, |sub| sub.hide(false));
    }
    if command.print_help().is_err() {
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
fn client() -> std::process::ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args.get(1).map(String::as_str) == Some("--help-all") {
        return help_all();
    }
    if matches!(
        raw_args.as_slice(),
        [_, flag] if flag == "--help" || flag == "-h" || flag == "help"
    ) {
        return print_grouped_help();
    }
    if let Some(message) = unknown_submit_arguments(&raw_args) {
        eprintln!("{message}");
        return std::process::ExitCode::from(2);
    }
    let matches = Args::command().get_matches();
    let args = Args::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let json = args.json;
    let mut reporting = None;
    let result = run(args, &mut reporting);
    if let (Some(client), Some((name, sub))) = (reporting, matches.subcommand()) {
        let arg = |k: &str| sub.try_get_one::<String>(k).ok().flatten().cloned();
        let run = arg("run").or_else(|| arg("run_pos")).or_else(|| {
            sub.try_get_many::<String>("runs_pos")
                .ok()
                .flatten()
                .filter(|v| v.len() == 1)
                .and_then(|mut v| v.next().cloned())
        });
        client.report_exit(
            name,
            result.as_ref().err().map(|e| e.as_ref()),
            run,
            arg("executor"),
        );
    }
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            // A caller parsing stdout still reads one document; the exit stays non-zero.
            if json && !error.is::<Reported>() {
                let _ = write_stdout_line(&ml_exp_client::error_document(&*error).to_string());
            }
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
/// The command tree is large, and it outgrew the 1 MB main thread of a Windows debug build.
const STACK_BYTES: usize = 8 * 1024 * 1024;
fn main() -> std::process::ExitCode {
    let thread = std::thread::Builder::new()
        .stack_size(STACK_BYTES)
        .spawn(client);
    match thread.map(std::thread::JoinHandle::join) {
        Ok(Ok(code)) => code,
        Ok(Err(_)) => std::process::ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod submission_log_tests {
    use super::LogScan;

    #[test]
    fn full_logs_skip_attempt_lookup_for_a_verified_submission() {
        let rows = ["action-aaaaaaaaaaaaaaaa", "action-bbbbbbbbbbbbbbbb"].map(|id| {
            serde_json::json!({
                "project": "demo", "run_id": "continue-synthetic",
                "attempt_id": "attempt-002", "submission_id": id
            })
        });
        let selected = &rows[1];
        let scan = LogScan {
            full: true,
            verified_submission: selected["submission_id"].as_str().map(str::to_owned),
        };
        let mut looked_up = false;
        let archive = scan.archive_submission(|| {
            looked_up = true;
            rows.iter().find(|row| {
                ["project", "run_id", "attempt_id"]
                    .iter()
                    .all(|&key| row[key] == selected[key])
            })?["submission_id"]
                .as_str()
                .map(str::to_owned)
        });
        assert_eq!(archive.as_deref(), Some("action-bbbbbbbbbbbbbbbb"));
        assert!(!looked_up);
    }

    #[test]
    fn missing_submission_logs_never_authorize_provider_refresh() {
        let mut scan = LogScan {
            full: true,
            verified_submission: Some("action-bbbbbbbbbbbbbbbb".into()),
        };
        assert!(!scan.allows_provider_refresh());
        scan.verified_submission = None;
        assert!(scan.allows_provider_refresh());
        scan.full = false;
        assert!(!scan.allows_provider_refresh());
    }
}

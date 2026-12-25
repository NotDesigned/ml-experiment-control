//! The `ml-exp` command line client.
mod cli_args;
mod cli_submit;
mod commands;
mod metric_tools;

use clap::{CommandFactory, FromArgMatches};
use cli_args::*;
pub(crate) use commands::output::{
    Output, Reported, confirm, hooks, printed, report, write_stdout_line,
};
use commands::{
    RunInputs,
    expand::expand,
    help::{help_all, print_grouped_help},
};
use ml_exp_client::{Client, config, credentials, observation, projects, session, sources};
use std::path::PathBuf;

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

fn run(mut args: Args, reporting: &mut Option<Client>) -> Result<(), Box<dyn std::error::Error>> {
    let is_human_layer1 = !args.json
        && matches!(
            args.command,
            Command::Submit(_)
                | Command::Ps(_)
                | Command::List(_)
                | Command::Status(_)
                | Command::Show(_)
                | Command::Logs(_)
                | Command::Metrics(_)
                | Command::Results(_)
                | Command::Checkpoints(_)
                | Command::Wait(_)
                | Command::Cat(_)
                | Command::Reconcile(_)
                | Command::Retry(_)
                | Command::Rescale(_)
                | Command::Pause(_)
                | Command::Resume(_)
                | Command::State { .. }
                | Command::Cancel(_)
                | Command::Purge(_)
                | Command::Exec(_)
                | Command::AttachEval(_)
                | Command::Storage(_)
                | Command::Agent { .. }
                | Command::Backend(_)
                | Command::Data { .. }
                | Command::Environment { .. }
        );
    ml_exp_client::update::set_banner_suppressed(!is_human_layer1);
    args.command = expand(args.command, &config_path(args.config.clone()))?;
    if let Command::Backend(BackendArgs { executors, .. }) = &args.command {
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
    if commands::offline::handle(&args)? {
        return Ok(());
    }
    let (ambient_repo_cfg, ambient_settings) = if matches!(
        args.command,
        Command::Feedback(_)
            | Command::Workspace(_)
            | Command::Tracking(_)
            | Command::Environment { .. }
            | Command::Data { .. }
            | Command::Backend(_)
            | Command::Exec(_)
            | Command::AttachEval(_)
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
        commands::data_checks::validate(command, default_proj_pre, default_exec_pre)?;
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
        Command::Run { command } => commands::run_plan::plan(command)?,
        _ => None,
    };
    if let Command::Source { command } = &args.command {
        command.validate()?;
    }
    let watch_duration = match &args.command {
        Command::Run {
            command:
                Run::Status(RunStatusArgs {
                    watch: true,
                    seconds,
                    ..
                }),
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
        Command::Config { command } => commands::settings::handle(
            command,
            settings,
            &config,
            args.url.as_deref(),
            args.proxy.as_deref(),
        )?,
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
            if !matches!(command, Command::Feedback(_)) {
                *reporting = Some(client.clone());
            }
            let ctx = commands::Context {
                client: &client,
                config: &config,
                settings: &settings,
                repo: &ambient_repo_cfg,
                default_project: default_proj_pre,
                default_executor: default_exec_pre,
                json: args.json,
            };
            match command {
                Command::Tracking(TrackingArgs { run, .. }) => metric_tools::suggest(
                    &client,
                    &run,
                    ambient_repo_cfg
                        .project
                        .as_deref()
                        .or(settings.project.as_deref()),
                    args.json,
                )?,
                Command::Workspace(WorkspaceArgs { project, group, .. }) => {
                    let project = project
                        .as_deref()
                        .or(ambient_repo_cfg.project.as_deref())
                        .or(settings.project.as_deref())
                        .ok_or("set --project or a project default")?;
                    Output::Json(metric_tools::sync(&client, project, &group)?)
                }
                Command::Feedback(command) => commands::feedback::handle(&ctx, command)?,
                Command::Submit(submit_args) => {
                    cli_submit::handle(*submit_args, &client, &settings, &config, args.json)?
                }
                Command::Status(command) => commands::status::handle(&ctx, command)?,
                Command::Metrics(command) => commands::metrics::handle(&ctx, command)?,
                Command::Results(command) => commands::results::handle(&ctx, command)?,
                Command::Wait(command) => commands::wait::handle(&ctx, command)?,
                Command::Cat(command) => commands::cat::handle(&ctx, command)?,
                Command::Reconcile(command) => commands::reconcile::handle(&ctx, command)?,
                Command::Cancel(command) => commands::cancel::handle(&ctx, command)?,
                Command::Purge(command) => commands::purge::handle(&ctx, command)?,
                Command::Exec(command) => commands::exec::handle(&ctx, command)?,
                Command::AttachEval(command) => commands::attach_eval::handle(&ctx, command)?,
                Command::Storage(command) => commands::storage::handle(&ctx, command)?,
                Command::Retry(command) => commands::retry::handle(&ctx, command)?,
                Command::Rescale(command) => commands::rescale::handle(&ctx, command)?,
                Command::Pause(command) => commands::pause::handle(&ctx, command)?,
                Command::Resume(command) => commands::resume::handle(&ctx, command)?,
                Command::State { command } => commands::state::handle(&ctx, command)?,
                Command::Ps(command) => commands::ps::handle(&ctx, command)?,
                Command::List(command) => commands::list::handle(&ctx, command)?,
                Command::Agent { command } => commands::agent::handle(&ctx, command)?,
                Command::Backend(command) => commands::backend::handle(&ctx, command)?,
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
                    commands::environment::handle(&ctx, command, runtime_plan)?
                }
                Command::Data { command } => commands::data::handle(&ctx, command)?,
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
                Command::Run { command } => commands::run_group::handle(
                    &ctx,
                    command,
                    RunInputs {
                        batch,
                        experiment,
                        saved,
                        submission_plan,
                        watch_duration,
                    },
                )?,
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
    let matches = Args::command().get_matches();
    let args = Args::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let json = args.json;
    let mut reporting = None;
    let result = run(args, &mut reporting);
    // It was asked to stop and has cleaned up, which is no failure to report.
    if ml_exp_client::rented::interrupted() {
        return std::process::ExitCode::from(130);
    }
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

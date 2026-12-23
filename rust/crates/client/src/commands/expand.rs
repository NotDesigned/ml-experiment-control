//! Fill in the defaults of the short commands.
use super::*;

pub(crate) fn default_project_hint(
    config: &std::path::Path,
    directory: &std::path::Path,
) -> Option<String> {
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

pub(crate) fn merge_positional_run(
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

pub(crate) fn resolve_optional_project_run(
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
pub(crate) fn expand(
    command: Command,
    config: &std::path::Path,
) -> Result<Command, ml_exp_client::Error> {
    let directory = submissions_directory(config);
    let unnamed = |target: &Target| target.state.is_none() && target.run.is_none();
    Ok(match command {
        Command::Status(StatusArgs {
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
        }) => {
            if all_projects {
                return Ok(Command::Ps(PsArgs {
                    project: target.project,
                    group: if all_groups { None } else { group },
                    executor: None,
                    state: None,
                    all,
                    limit: if all { 100 } else { 50 },
                    wide,
                }));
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
                return Ok(Command::Status(StatusArgs {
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
                }));
            }
            let run_pos = runs_pos.into_iter().next();
            merge_positional_run(&mut target, run_pos, config, &directory)?;
            if all || (unnamed(&target) && !watch && !details && !spec) {
                return Ok(Command::List(ListArgs {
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
                }));
            }
            if unnamed(&target) {
                return Err(ml_exp_client::Error::Submit(
                    "specify which Run to inspect: `ml-exp status <RUN>`".into(),
                ));
            }
            Command::Run {
                command: Run::Status(RunStatusArgs {
                    run_pos: None,
                    target,
                    details,
                    watch,
                    seconds,
                    concise: !details,
                    verbose_json: verbose_json || details,
                    spec,
                }),
            }
        }
        Command::Show(ShowArgs {
            run_pos,
            mut target,
        }) => {
            merge_positional_run(&mut target, run_pos, config, &directory)?;
            if unnamed(&target) {
                return Err(ml_exp_client::Error::Submit(
                    "specify which Run to inspect: `ml-exp show <RUN>`".into(),
                ));
            }
            Command::Run {
                command: Run::Status(RunStatusArgs {
                    run_pos: None,
                    target,
                    details: false,
                    watch: false,
                    seconds: 1800.0,
                    concise: true,
                    verbose_json: false,
                    spec: true,
                }),
            }
        }
        Command::Logs(LogsArgs {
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
        }) => {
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
                command: Run::Logs(RunLogsArgs {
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
                }),
            }
        }
        Command::Checkpoints(CheckpointsArgs {
            run_pos,
            mut run,
            mut project,
            attempt,
            checkpoint,
            archive_final,
        }) => {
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
                Run::Status(RunStatusArgs {
                    run_pos, target, ..
                })
                | Run::Logs(RunLogsArgs {
                    run_pos, target, ..
                })
                | Run::Diagnose {
                    run_pos, target, ..
                }
                | Run::AppendDerived {
                    run_pos, target, ..
                }
                | Run::RebuildWandb {
                    run_pos, target, ..
                }
                | Run::Metrics(RunMetricsArgs {
                    run_pos, target, ..
                }) => {
                    merge_positional_run(target, run_pos.take(), config, &directory)?;
                }
                _ => {}
            }
            Command::Run { command }
        }
        Command::Results(ResultsArgs {
            ref runs_pos,
            ref run,
            ..
        }) if runs_pos.is_empty() && run.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to fetch results from: `ml-exp results <RUN>`".into(),
            ));
        }
        Command::Retry(RetryArgs {
            ref run_pos,
            ref run,
            ..
        }) if run_pos.is_none() && run.is_none() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to retry: `ml-exp retry <RUN>`".into(),
            ));
        }
        Command::Resume(ResumeArgs {
            ref run_pos,
            ref run,
            ..
        }) if run_pos.is_none() && run.is_none() => {
            return Err(ml_exp_client::Error::Submit(
                "specify which Run to resume: `ml-exp resume <RUN>`".into(),
            ));
        }
        Command::Cancel(CancelArgs {
            ref runs_pos,
            ref run,
            ..
        }) if runs_pos.is_empty() && run.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "refusing implicit cancel: specify `<RUN>` (`ml-exp cancel <RUN>`)".into(),
            ));
        }
        Command::Metrics(MetricsArgs {
            ref runs_pos,
            ref runs_flag,
            ..
        }) if runs_pos.is_empty() && runs_flag.is_empty() => {
            return Err(ml_exp_client::Error::Submit(
                "specify one or more Runs: `ml-exp compare <RUNS>`".into(),
            ));
        }
        other => other,
    })
}

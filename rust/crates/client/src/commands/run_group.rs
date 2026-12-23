//! The detailed `run` commands.
use super::*;

pub(crate) fn handle(ctx: &Context<'_>, command: Run, inputs: RunInputs) -> CommandResult {
    let Context { client, config, .. } = *ctx;
    let RunInputs {
        batch,
        experiment,
        saved,
        submission_plan,
        watch_duration,
    } = inputs;

    let health = client.health()?;
    Ok(match command {
        Run::Batch {
            project, state_dir, ..
        } => Output::Json(ml_exp_client::batch::prepare(
            client,
            &project,
            batch.as_ref().ok_or("batch unavailable")?,
            &state_dir,
            &health,
        )?),
        Run::BatchStatus { state_dir } => {
            Output::Json(ml_exp_client::batch::status(client, &state_dir)?)
        }
        Run::BatchContinue {
            state_dir,
            confirmation,
        } => Output::Json(ml_exp_client::batch::advance(
            client,
            &state_dir,
            &confirmation,
        )?),
        Run::BatchSubmit {
            state_dir,
            max_active,
            confirmation,
        } => Output::Json(ml_exp_client::batch::dispatch(
            client,
            &state_dir,
            max_active,
            &confirmation,
            &health,
        )?),
        Run::Start { project, state, .. } => Output::Json(ml_exp_client::preparations::prepare(
            client,
            &project,
            experiment.as_ref().ok_or("experiment unavailable")?,
            &state,
            &health,
        )?),
        Run::Continue {
            project,
            preparation,
            confirmation,
        } => Output::Json(ml_exp_client::preparations::advance(
            client,
            &project,
            &preparation,
            &confirmation,
        )?),
        Run::Collect { submission } => {
            Output::Json(artifacts::observe(client, &submission, true, &health)?)
        }
        Run::PurgeState {
            project,
            run,
            attempt,
            confirmation,
            ..
        } => Output::Json(ml_exp_client::purge_state::purge(
            client,
            project.as_deref().ok_or("missing project")?,
            run.as_deref().ok_or("missing run")?,
            attempt.as_deref(),
            &confirmation,
        )?),
        Run::Artifacts { submission } => {
            Output::Json(artifacts::observe(client, &submission, false, &health)?)
        }
        Run::Files { submission } => Output::Json(artifacts::files(client, &submission, &health)?),
        Run::File {
            submission,
            path,
            output,
        } => Output::Json(artifacts::download_file(
            client,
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
                    client,
                    &submission,
                    true,
                )?;
            }
            let mut val = artifacts::download(client, &submission, &output, !keep, &health)?;
            if keep_state {
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("keep_state".into(), serde_json::json!(true));
                }
            }
            Output::Json(val)
        }
        Run::Attach { .. } | Run::LocalStatus { .. } => {
            unreachable!("local commands handled above")
        }
        Run::Checkpoints { attempt, .. } if !ctx.json => Output::Text(presentation::checkpoints(
            &submissions::execute(
                client,
                submission_plan.as_ref().expect("validated native plan"),
                &health,
            )?,
            attempt.is_some(),
        )),
        Run::Tracking { .. } if !ctx.json => {
            Output::Text(presentation::tracking(&submissions::execute(
                client,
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
            client,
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
                let status_val = ml_exp_client::status::observe(
                    client,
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
                let structured = presentation::run_spec_structured(&status_val, &run_doc);
                if ctx.json {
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
                        client,
                        &health,
                        saved.as_ref(),
                        target.selection(),
                        details,
                        duration,
                        |value| {
                            let update = if ctx.json {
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
                    ml_exp_client::status::observe(
                        client,
                        &health,
                        saved.as_ref(),
                        target.selection(),
                        details,
                    )?
                };
                if ctx.json {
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
                let value = submissions::execute(client, plan, &health)?;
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
                    client,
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
                    client,
                    saved.as_ref(),
                    target.selection(),
                    read::View::Logs {
                        stream: "both".into(),
                        lines: 200,
                        head: false,
                    },
                )?;
                let metrics_val = read::observe(
                    client,
                    saved.as_ref(),
                    target.selection(),
                    read::View::Metrics {
                        max_points: 5000,
                        names: None,
                    },
                )
                .or_else(|_| {
                    read::observe(
                        client,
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
                    &ctx.repo.metrics,
                );
                if ctx.json {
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
                    client,
                    saved.as_ref(),
                    target.selection(),
                    read::View::Logs {
                        stream: stream.clone(),
                        lines: fetch_lines,
                        head: head && !all,
                    },
                )?;
                if value["availability"] != "NO_ATTEMPT" && (all || (grep.is_some() && !head)) {
                    enrich_full_logs(
                        client,
                        &health,
                        config,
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
                if ctx.json {
                    Output::Json(value)
                } else {
                    let rendered = presentation::logs_with_options(&value, &stream, !raw);
                    if rendered.is_empty() {
                        let hint = presentation::empty_logs_hint(&value, &stream, grep.as_deref());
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
            client,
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
            client,
            saved.as_ref(),
            target.selection(),
            &exclude_names,
            &confirmation,
        )?),
        Run::Diagnose { target, lines, .. } => {
            let value =
                read::provider_diagnostics(client, saved.as_ref(), target.selection(), lines)?;
            if ctx.json {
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
                client,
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
                let records = raw["records"].as_array().ok_or("missing metric records")?;
                if raw["downsampled"] == true {
                    return Err("cannot rank downsampled metrics".into());
                }
                let rules = raw
                    .get("display")
                    .cloned()
                    .map(serde_json::from_value)
                    .transpose()?
                    .unwrap_or_default();
                let mut view =
                    ml_exp_core::metric_view::overview(records, &rules, final_step, details);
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
                if ctx.json {
                    Output::Json(view)
                } else {
                    Output::Text(presentation::metrics_overview(&view))
                }
            }
        }
    })
}

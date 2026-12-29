//! Read, search or summarize the logs of one Attempt.
use super::*;

pub(super) fn handle(
    ctx: &Context<'_>,
    health: &serde_json::Value,
    saved: Option<&serde_json::Value>,
    submission_plan: Option<&submissions::Plan>,
    args: RunLogsArgs,
) -> CommandResult {
    let Context { client, config, .. } = *ctx;
    let RunLogsArgs {
        mut target,
        stream,
        lines,
        head,
        summary,
        raw,
        grep,
        all,
        ..
    } = args;
    let verified_submission = if let Some(plan) = submission_plan {
        let value = submissions::execute(client, plan, health)?;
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
    Ok(if summary {
        let head_logs_val = read::observe(
            client,
            saved,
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
            saved,
            target.selection(),
            read::View::Logs {
                stream: "both".into(),
                lines: 200,
                head: false,
            },
        )?;
        let metrics_val = read::observe(
            client,
            saved,
            target.selection(),
            read::View::Metrics {
                max_points: 5000,
                names: None,
            },
        )
        .or_else(|_| {
            read::observe(
                client,
                saved,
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
        ctx.show(structured, |structured| {
            structured["summary"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
    } else {
        if !all && !(1..=10000).contains(&lines) {
            return Err(ml_exp_client::Error::Submit(
                "--lines and --head take 1 to 10000 lines; --all reads the whole log".into(),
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
            saved,
            target.selection(),
            read::View::Logs {
                stream: stream.clone(),
                lines: fetch_lines,
                head: head && !all,
            },
        )?;
        let bounded = !all && (grep.is_none() || head);
        if value["availability"] != "NO_ATTEMPT"
            && (!bounded || value["archive_ready"].is_boolean())
        {
            enrich_full_logs(
                client,
                health,
                config,
                saved,
                &target,
                &stream,
                LogScan {
                    full: all,
                    window: bounded.then_some((fetch_lines as usize, head)),
                    verified_submission,
                },
                &mut value,
            );
        }
        if !ctx.json && value["possibly_incomplete"] == true {
            eprintln!(
                "warning: logs may be incomplete because archive data is unavailable or redaction stopped early"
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
    })
}

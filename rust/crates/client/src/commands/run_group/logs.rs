//! Read, search or summarize the logs of one Attempt.
use super::*;

fn prepare_logs(
    args: &mut RunLogsArgs,
    lookup: impl FnOnce() -> Result<Option<serde_json::Value>, ml_exp_client::Error>,
) -> Result<Option<String>, ml_exp_client::Error> {
    if !args.summary && !args.all {
        read::validate_log_lines(args.lines)?;
    }
    let Some(value) = lookup()? else {
        return Ok(None);
    };
    args.target.bind_log_submission(&value)?;
    let id = value["submission_id"]
        .as_str()
        .ok_or(ml_exp_client::Error::Response)?;
    Ok(Some(id.to_owned()))
}

pub(super) fn handle(
    ctx: &Context<'_>,
    health: &serde_json::Value,
    saved: Option<&serde_json::Value>,
    submission_plan: Option<&submissions::Plan>,
    mut args: RunLogsArgs,
) -> CommandResult {
    let Context { client, config, .. } = *ctx;
    let verified_submission = prepare_logs(&mut args, || {
        submission_plan
            .map(|plan| submissions::execute(client, plan, health))
            .transpose()
    })?;
    let RunLogsArgs {
        target,
        stream,
        lines,
        head,
        summary,
        raw,
        grep,
        all,
        ..
    } = args;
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
        if value["availability"] != "NO_ATTEMPT" && (all || (grep.is_some() && !head)) {
            enrich_full_logs(
                client,
                health,
                config,
                saved,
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    const ID: &str = "action-0123456789abcdef";

    fn parse(prefix: &[&str], flags: &[&str]) -> RunLogsArgs {
        let argv = prefix
            .iter()
            .copied()
            .chain(["--submission", ID])
            .chain(flags.iter().copied());
        let args = crate::Args::try_parse_from(argv).unwrap();
        let Command::Run { command } =
            crate::expand(args.command, std::path::Path::new("synthetic.toml")).unwrap()
        else {
            panic!("expected expanded run command");
        };
        let plan = command.submission_plan().unwrap().unwrap();
        assert!(!plan.is_mutation());
        let Run::Logs(logs) = command else {
            panic!("expected logs");
        };
        logs
    }

    fn check_counts() {
        let short = &["ml-exp", "logs"][..];
        let detailed = &["ml-exp", "run", "logs"][..];
        for (prefix, flags, head) in [
            (short, &["--head"][..], true),
            (short, &["--lines"][..], false),
            (short, &["--tail"][..], false),
            (short, &["--head", "-n"][..], true),
            (detailed, &["--lines"][..], false),
            (detailed, &["--head", "-n"][..], true),
        ] {
            for count in ["0", "10001"] {
                let mut args = parse(prefix, &[flags, &[count]].concat());
                let err =
                    prepare_logs(&mut args, || panic!("unexpected submission lookup")).unwrap_err();
                assert!(matches!(err, ml_exp_client::Error::Submit(message)
                    if message.contains("1 to 10000")));
            }
            for count in ["1", "10000"] {
                let mut args = parse(prefix, &[flags, &[count]].concat());
                assert_eq!(
                    (args.lines, args.head),
                    (count.parse::<i64>().unwrap(), head)
                );
                let id = prepare_logs(&mut args, || {
                    Ok(Some(serde_json::json!({
                        "submission_id": ID, "status": "VERIFIED", "project": "sample",
                        "run_id": "sample-run", "attempt_id": "attempt-001"
                    })))
                })
                .unwrap();
                assert_eq!(id.as_deref(), Some(ID));
            }
        }
        let bare = parse(short, &["--head"]);
        assert_eq!((bare.lines, bare.head), (80, true));
        let explicit = parse(short, &["--head", "0", "-n", "15"]);
        assert_eq!((explicit.lines, explicit.head), (0, true));
    }

    #[test]
    fn cli_checks_log_counts_before_submission_lookup() {
        std::thread::Builder::new()
            .stack_size(crate::STACK_BYTES)
            .spawn(check_counts)
            .unwrap()
            .join()
            .unwrap();
    }
}

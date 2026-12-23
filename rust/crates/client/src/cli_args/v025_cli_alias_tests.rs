use super::*;
use clap::{CommandFactory, Parser};

mod aliases;
mod consolidated;

#[test]
fn submit_detach_aliases_preserve_async_defaults_and_payload() {
    std::thread::Builder::new()
        .stack_size(crate::STACK_BYTES)
        .spawn(|| {
            for flag in [None, Some("-d"), Some("--detach")] {
                let mut args = vec![
                    "ml-exp",
                    "submit",
                    "sample-run",
                    "--profile",
                    "sample",
                    "--gpus",
                    "1",
                    "--time",
                    "210m",
                ];
                args.extend(flag);
                args.extend(["--", "payload", "-d", "--detach"]);
                let Command::Submit(submit) = Args::try_parse_from(args).unwrap().command else {
                    panic!("expected submit");
                };
                assert_eq!(submit.detach, flag.is_some());
                assert!(!submit.wait);
                assert!(!submit.confirm);
                assert_eq!(submit.target.as_deref(), Some("sample-run"));
                assert_eq!(submit.profile.as_deref(), Some("sample"));
                assert_eq!(submit.gpus, Some(1));
                assert_eq!(submit.command, ["payload", "-d", "--detach"]);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn submit_help_identifies_reserved_sdk_metrics_file() {
    // Building the full clap tree needs the same stack as the CLI in debug builds.
    let help = std::thread::Builder::new()
        .stack_size(crate::STACK_BYTES)
        .spawn(|| {
            let mut cli = Args::command();
            cli.find_subcommand_mut("submit")
                .unwrap()
                .render_long_help()
                .to_string()
        })
        .unwrap()
        .join()
        .unwrap();
    assert!(help.contains("reserve $OUTPUT_DIR/metrics.jsonl"));
    assert!(help.contains("$OUTPUT_DIR/history.jsonl"));
    assert!(help.contains("code directory is read-only"));
}

#[test]
fn data_list_project_and_no_wandb_shorthands_parse() {
    std::thread::Builder::new()
        .stack_size(crate::STACK_BYTES)
        .spawn(|| {
            assert!(Args::try_parse_from(["ml-exp", "data", "list", "-p", "demo"]).is_ok());
            let submit = |extra: &[&str]| {
                let mut args = vec!["ml-exp", "submit", "sample-run", "--no-wandb"];
                args.extend(extra);
                args.extend(["--", "true"]);
                Args::try_parse_from(args)
            };
            let Command::Submit(parsed) = submit(&[]).unwrap().command else {
                panic!("expected submit");
            };
            assert!(parsed.no_wandb);
            assert!(submit(&["--wandb-mirror", "always"]).is_err());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn continuation_logs_reject_another_submission_or_attempt() {
    use ml_exp_client::read::{self, Step};
    use serde_json::json;

    let id = "action-aaaaaaaaaaaaaaaa";
    let plan = submissions::plan(submissions::Command::Show { submission: id }).unwrap();
    assert!(!plan.is_mutation());
    let mut submission = json!({
        "submission_id":id, "project":"demo", "run_id":"continue-synthetic",
        "attempt_id":"attempt-001", "operation":"SUBMIT_RUN",
        "confirmation":format!("EXECUTE {id}"), "status":"VERIFIED",
        "execution":{"status":"VERIFIED","revision":2}
    });
    let other = "action-bbbbbbbbbbbbbbbb";
    let other_plan = submissions::plan(submissions::Command::Show { submission: other }).unwrap();
    assert!(submissions::response(&other_plan, submission.clone()).is_err());
    let mut target = Target {
        project: None,
        run: None,
        attempt: None,
        state: None,
    };
    submission = submissions::response(&plan, submission).unwrap();
    target.bind_log_submission(&submission).unwrap();
    assert_eq!(target.run.as_deref(), Some("continue-synthetic"));
    for (field, wrong) in [
        ("project", "another"),
        ("run_id", "parent"),
        ("attempt_id", "attempt-002"),
    ] {
        let Step::Read(request) = read::begin(
            "",
            None,
            target.selection(),
            read::View::Logs {
                stream: "stderr".into(),
                lines: 12,
                head: false,
            },
        )
        .unwrap() else {
            panic!("expected an exact log read")
        };
        assert!(
            request
                .path()
                .ends_with("demo/continue-synthetic%3A%3Aattempt-001/logs?stream=stderr&lines=12")
        );
        let mut response = json!({
            "project":"demo", "run_id":"continue-synthetic", "attempt_id":"attempt-001",
            "streams":{"stderr":{"lines":["unrelated failure"]}}
        });
        response[field] = json!(wrong);
        assert!(request.accept(Ok(response)).is_err(), "{field}");
    }
}

#[test]
fn failed_continuation_submission_reads_exact_stderr() {
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(check_continuation_logs)
        .unwrap()
        .join()
        .unwrap();
}

fn check_continuation_logs() {
    use ml_exp_client::read::{self, Step};
    use serde_json::json;
    let id = "action-0123456789abcdef";
    let short =
        Args::try_parse_from(["ml-exp", "logs", "--submission", id, "--stream", "stderr"]).unwrap();
    assert!(
        matches!(short.command, Command::Logs(LogsArgs { submission: Some(s), .. }) if s == id)
    );
    assert!(Args::try_parse_from(["ml-exp", "logs", "parent", "--submission", id]).is_err());
    for prefix in [vec!["ml-exp", "logs"], vec!["ml-exp", "run", "logs"]] {
        let args = Args::try_parse_from(prefix.into_iter().chain([
            "--submission",
            id,
            "--all",
            "--stream",
            "stderr",
        ]))
        .unwrap();
        match args.command {
            Command::Logs(LogsArgs {
                submission,
                all,
                stream,
                ..
            })
            | Command::Run {
                command:
                    Run::Logs(RunLogsArgs {
                        submission,
                        all,
                        stream,
                        ..
                    }),
            } => {
                assert_eq!(submission.as_deref(), Some(id));
                assert!(all);
                assert_eq!(stream, "stderr");
            }
            _ => panic!("expected submission logs"),
        }
    }
    let args = Args::try_parse_from([
        "ml-exp",
        "run",
        "logs",
        "--submission",
        id,
        "--stream",
        "stderr",
    ])
    .unwrap();
    let Command::Run { command } = args.command else {
        panic!()
    };
    assert!(command.target().is_none());
    let plan = command.submission_plan().unwrap().unwrap();
    assert!(!plan.is_mutation());
    let Run::Logs(RunLogsArgs {
        mut target,
        stream,
        lines,
        head,
        ..
    }) = command
    else {
        panic!()
    };
    let value = submissions::response(
        &plan,
        json!({
            "submission_id":id, "project":"demo", "run_id":"continue-synthetic",
            "attempt_id":"attempt-002", "operation":"SUBMIT_RUN",
            "confirmation":format!("EXECUTE {id}"), "status":"VERIFIED",
            "execution":{"status":"VERIFIED","revision":3,
                "result":{"observation":{"status":{"state":"FAILED"}}}}
        }),
    )
    .unwrap();
    target.project = Some("other".into());
    assert!(target.bind_log_submission(&value).is_err());
    target.project = None;
    target.attempt = Some("attempt-001".into());
    assert!(target.bind_log_submission(&value).is_err());
    target.attempt = None;
    assert!(target.bind_log_submission(&json!({"status":"PREPARED", "project":"demo", "run_id":"continue-synthetic", "attempt_id":"attempt-002"})).is_err());
    target.bind_log_submission(&value).unwrap();
    assert_eq!(target.project.as_deref(), Some("demo"));
    assert_eq!(target.run.as_deref(), Some("continue-synthetic"));
    assert_eq!(target.attempt.as_deref(), Some("attempt-002"));
    let Step::Read(request) = read::begin(
        "",
        None,
        target.selection(),
        read::View::Logs {
            stream,
            lines,
            head,
        },
    )
    .unwrap() else {
        panic!()
    };
    assert!(
        request
            .path()
            .contains("continue-synthetic%3A%3Aattempt-002/logs?")
    );
    assert!(request.path().contains("stream=stderr"));
    let Step::Complete(logs) = request
        .accept(Ok(json!({
            "project":"demo","run_id":"continue-synthetic","attempt_id":"attempt-002",
            "streams":{"stderr":{"lines":["second stage failed"]}}
        })))
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(logs["streams"]["stderr"]["lines"][0], "second stage failed");
}

//! Aliases and commands of earlier releases.
use super::*;

#[test]
fn high_frequency_aliases_and_new_commands_parse_cleanly() {
    std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                // results --out
                let a =
                    Args::try_parse_from(["ml-exp", "results", "run-a", "--out", "/tmp/out"])
                        .unwrap();
                assert!(matches!(a.command, Command::Results(ResultsArgs { output: Some(p), .. }) if p == PathBuf::from("/tmp/out")));

                // submit --name
                let b = Args::try_parse_from([
                    "ml-exp", "submit", "--name", "my-run", "--", "python", "train.py",
                ])
                .unwrap();
                assert!(
                    matches!(b.command, Command::Submit(s) if s.run.as_deref() == Some("my-run"))
                );

                // logs --head -n 15 AND logs --head 15 AND logs --head
                let c1 =
                    Args::try_parse_from(["ml-exp", "logs", "my-run", "--head", "-n", "15"])
                        .unwrap();
                assert!(matches!(c1.command, Command::Logs(LogsArgs { head: Some(None), lines: 15, .. })));
                let c2 =
                    Args::try_parse_from(["ml-exp", "logs", "my-run", "--head", "15"]).unwrap();
                assert!(matches!(c2.command, Command::Logs(LogsArgs { head: Some(Some(15)), .. })));
                let c3 = Args::try_parse_from(["ml-exp", "logs", "my-run", "--head"]).unwrap();
                assert!(matches!(c3.command, Command::Logs(LogsArgs { head: Some(None), lines: 80, .. })));

                // exec --mount-run
                let d = Args::try_parse_from([
                    "ml-exp",
                    "exec",
                    "--mount-run",
                    "a=run-1",
                    "--mount-run",
                    "run-2",
                    "--",
                    "python3",
                    "-c",
                    "print(1)",
                ])
                .unwrap();
                assert!(
                    matches!(d.command, Command::Exec(ExecArgs { mount_runs, .. }) if mount_runs.len() == 2)
                );

                for option in ["--unpin", "--force", "--unfinished"] {
                    assert!(Args::try_parse_from(["ml-exp", "purge", "demo", option, "--dry-run"]).is_err());
                }
                assert!(Args::try_parse_from(["ml-exp", "purge", "demo", "--dry-run"]).is_err());
                assert!(Args::try_parse_from(["ml-exp", "purge", "--unpin", "--dry-run"]).is_ok());
                // purge --failed --older-than 1d --dry-run
                let e = Args::try_parse_from([
                    "ml-exp",
                    "purge",
                    "--failed",
                    "--older-than",
                    "1d",
                    "--dry-run",
                ])
                .unwrap();
                assert!(matches!(
                    e.command,
                    Command::Purge(PurgeArgs {
                        failed: true,
                        older_than: Some(86400),
                        dry_run: true,
                        ..
                    })
                ));

                // data sync
                let f = Args::try_parse_from([
                    "ml-exp",
                    "data",
                    "sync",
                    "fineweb_edu",
                    "--from",
                    "pai-h200",
                    "--to",
                    "wyd-l40s",
                ])
                .unwrap();
                assert!(matches!(
                    f.command,
                    Command::Data { command: Data::Sync { name: Some(n), .. } } if n == "fineweb_edu"
                ));

                // universal allocation tier aliases (dedicated -> guaranteed, spot -> allow_idle)
                let g1 = Args::try_parse_from([
                    "ml-exp",
                    "submit",
                    "run-ded",
                    "--allocation",
                    "dedicated",
                    "--",
                    "python",
                    "train.py",
                ])
                .unwrap();
                assert!(
                    matches!(g1.command, Command::Submit(s) if s.allocation.as_deref() == Some("guaranteed"))
                );
                let g2 = Args::try_parse_from([
                    "ml-exp",
                    "submit",
                    "run-spot",
                    "--allocation",
                    "spot",
                    "--",
                    "python",
                    "train.py",
                ])
                .unwrap();
                assert!(
                    matches!(g2.command, Command::Submit(s) if s.allocation.as_deref() == Some("allow_idle"))
                );

                // agent runpod & agent modal subcommands
                let rp = Args::try_parse_from([
                    "ml-exp", "agent", "runpod", "up", "--gpu", "H100", "--spot", "--once",
                ])
                .unwrap();
                assert!(matches!(
                    rp.command,
                    Command::Agent {
                        command: AgentCmd::Runpod {
                            command: AgentRunpodCmd::Up {
                                spot: true,
                                once: true,
                                ..
                            }
                        }
                    }
                ));
                let md = Args::try_parse_from([
                    "ml-exp",
                    "agent",
                    "modal",
                    "autoscale",
                    "--executors",
                    "modal-h100,modal-l40s",
                    "--volume",
                    "ml-exp-cache",
                ])
                .unwrap();
                assert!(matches!(
                    md.command,
                    Command::Agent {
                        command: AgentCmd::Modal {
                            command: AgentModalCmd::Autoscale { .. }
                        }
                    }
                ));

                // v0.32.0: compare --at-steps, list --wide / --no-truncate, results --glob,
                // attach-eval <run> -- ..., checkpoints <run> & run checkpoints <run>
                let cmp = Args::try_parse_from([
                    "ml-exp",
                    "compare",
                    "run-a,run-b",
                    "--at-steps",
                    "500,1000,2000",
                    "--metrics",
                    "val/loss",
                ])
                .unwrap();
                assert!(matches!(
                    cmp.command,
                    Command::Metrics(MetricsArgs { steps, keys, .. })
                        if steps == vec![500, 1000, 2000] && keys == vec!["val/loss"]
                ));

                let ls_wide =
                    Args::try_parse_from(["ml-exp", "list", "--no-truncate"]).unwrap();
                assert!(matches!(ls_wide.command, Command::List(ListArgs { wide: true, .. })));

                let res_glob = Args::try_parse_from([
                    "ml-exp",
                    "results",
                    "my-run",
                    "--glob",
                    "*eval_results.json",
                ])
                .unwrap();
                assert!(matches!(
                    res_glob.command,
                    Command::Results(ResultsArgs { globs, .. }) if globs == vec!["*eval_results.json"]
                ));

                let ae = Args::try_parse_from([
                    "ml-exp",
                    "attach-eval",
                    "m8dec-s0",
                    "--gpus",
                    "1",
                    "--with-code",
                    "--",
                    "python",
                    "eval.py",
                ])
                .unwrap();
                assert!(matches!(
                    ae.command,
                    Command::AttachEval(AttachEvalArgs { run_pos: Some(r), gpus: 1, with_code: Some(_), .. })
                        if r == "m8dec-s0"
                ));

                let ck1 = Args::try_parse_from(["ml-exp", "checkpoints", "m8dec-s0"]).unwrap();
                assert!(matches!(
                    ck1.command,
                    Command::Checkpoints(CheckpointsArgs { run_pos: Some(r), .. }) if r == "m8dec-s0"
                ));

                let ck2 =
                    Args::try_parse_from(["ml-exp", "run", "checkpoints", "m8dec-s0"]).unwrap();
                assert!(matches!(
                    ck2.command,
                    Command::Run {
                        command: Run::Checkpoints { run_pos: Some(r), .. }
                    } if r == "m8dec-s0"
                ));

            })
            .unwrap()
            .join()
            .unwrap();
}

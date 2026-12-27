//! Consolidated flags and hidden commands.
use super::*;

#[test]
fn consolidated_and_legacy_commands_parse_cleanly() {
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            // v0.33.0 CLI simplification: clap invariant audit + unified flags & backwards-compatible legacy verbs
            Args::command().debug_assert();

            // 1. status --checkpoints & compare (primary) + metrics (alias) + eval (alias for attach-eval)
            let st_ck = Args::try_parse_from([
                "ml-exp",
                "status",
                "m8dec-s0",
                "--checkpoints",
                "--checkpoint",
                "checkpoint.0123",
            ])
            .unwrap();
            assert!(matches!(
                st_ck.command,
                Command::Status(StatusArgs {
                    checkpoints: true,
                    checkpoint: Some(c),
                    ..
                }) if c == "checkpoint.0123"
            ));

            let met_alias =
                Args::try_parse_from(["ml-exp", "metrics", "run-a,run-b", "-k", "val/loss"])
                    .unwrap();
            assert!(matches!(met_alias.command, Command::Metrics(_)));

            let eval_alias =
                Args::try_parse_from(["ml-exp", "eval", "m8dec-s0", "--", "python", "eval.py"])
                    .unwrap();
            assert!(matches!(
                eval_alias.command,
                Command::AttachEval(AttachEvalArgs { run_pos: Some(r), .. }) if r == "m8dec-s0"
            ));

            // 2. results --cat / --file / -l --collect
            let res_cat = Args::try_parse_from([
                "ml-exp",
                "results",
                "my-run",
                "--cat",
                "eval_results.json",
                "--no-limit",
                "--collect",
            ])
            .unwrap();
            assert!(matches!(
                res_cat.command,
                Command::Results(ResultsArgs {
                    cat_file: Some(f),
                    no_limit: true,
                    collect: true,
                    ..
                }) if f == "eval_results.json"
            ));

            let res_ls =
                Args::try_parse_from(["ml-exp", "results", "my-run", "-l", "--collect"]).unwrap();
            assert!(matches!(
                res_ls.command,
                Command::Results(ResultsArgs {
                    list: true,
                    collect: true,
                    timeout: 720,
                    ..
                })
            ));

            // 3. cancel --pause, purge --usage / --ls, resume --rescale / --reconcile / --checkpoint, update --changelog
            let can_pause =
                Args::try_parse_from(["ml-exp", "cancel", "my-run", "--pause", "--timeout", "3m"])
                    .unwrap();
            assert!(matches!(
                can_pause.command,
                Command::Cancel(CancelArgs {
                    pause: true,
                    timeout: 180,
                    ..
                })
            ));

            let purge_usage =
                Args::try_parse_from(["ml-exp", "purge", "--usage", "-A", "--all"]).unwrap();
            assert!(matches!(
                purge_usage.command,
                Command::Purge(PurgeArgs {
                    usage: true,
                    all_projects: true,
                    all: true,
                    ..
                })
            ));
            assert!(Args::try_parse_from(["ml-exp", "purge"]).is_err());
            let purge_unpin = Args::try_parse_from(["ml-exp", "purge", "--unpin"]).unwrap();
            assert!(matches!(
                purge_unpin.command,
                Command::Purge(PurgeArgs { unpin: true, .. })
            ));
            let purge_inc_pin = Args::try_parse_from([
                "ml-exp",
                "purge",
                "--terminal",
                "--include-pinned",
                "--force",
            ])
            .unwrap();
            assert!(matches!(
                purge_inc_pin.command,
                Command::Purge(PurgeArgs {
                    terminal: true,
                    include_pinned: true,
                    force: true,
                    ..
                })
            ));

            let res_scale = Args::try_parse_from([
                "ml-exp",
                "resume",
                "my-run",
                "--gpus",
                "4",
                "--time",
                "12h",
                "--rescale",
            ])
            .unwrap();
            assert!(matches!(
                res_scale.command,
                Command::Resume(ResumeArgs {
                    changes: ContinuationArgs { gpus: Some(4), .. },
                    rescale: true,
                    ..
                })
            ));

            let res_rec =
                Args::try_parse_from(["ml-exp", "resume", "my-run", "--reconcile"]).unwrap();
            assert!(matches!(
                res_rec.command,
                Command::Resume(ResumeArgs {
                    reconcile: true,
                    ..
                })
            ));

            let upd_cl =
                Args::try_parse_from(["ml-exp", "update", "--changelog", "--since", "0.30.0"])
                    .unwrap();
            assert!(matches!(
                upd_cl.command,
                Command::Update(UpdateArgs {
                    changelog: true,
                    since: Some(s),
                    ..
                }) if s == "0.30.0"
            ));

            // 4. Hidden legacy commands continue parsing 100% compatibly
            assert!(Args::try_parse_from(["ml-exp", "ps"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "active"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "show", "my-run"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "describe", "my-run"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "cat", "my-run", "out.json"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "state", "ls", "my-run"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "pause", "my-run"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "storage", "-A"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "retry", "my-run", "--gpus", "2"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "rescale", "my-run", "--gpus", "4"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "reconcile", "my-run"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "changelog", "-n", "2"]).is_ok());
            assert!(Args::try_parse_from(["ml-exp", "whatsnew"]).is_ok());

            // 5. v0.34.0: continuous W&B flags, tiered --wandb-mirror, hot --update-code & -o overrides,
            // --target-gpus / --auto-upscale, and logs --grep --all
            let res_hot = Args::try_parse_from([
                "ml-exp",
                "resume",
                "350m-15b-s0",
                "--gpus",
                "4",
                "--target-gpus",
                "8",
                "--auto-upscale",
                "--update-code",
                "-o",
                "train.micro_batch_size=16",
                "--env",
                "TORCH_COMPILE=1",
                "--new-wandb-run",
                "--",
                "python",
                "train.py",
            ])
            .unwrap();
            assert!(matches!(
                res_hot.command,
                Command::Resume(ResumeArgs {
                    changes: ContinuationArgs {
                        gpus: Some(4),
                        target_gpus: Some(8),
                        auto_upscale: true,
                        reupload_code: true,
                        new_wandb_run: true,
                        overrides,
                        env,
                        command,
                        ..
                    },
                    ..
                }) if overrides == vec!["train.micro_batch_size=16"]
                    && env.len() == 1
                    && command == vec!["python", "train.py"]
            ));

            let resc_hot = Args::try_parse_from([
                "ml-exp",
                "rescale",
                "350m-15b-s0",
                "--update-code",
                "--override",
                "train.micro_batch_size=16",
            ])
            .unwrap();
            assert!(matches!(
                resc_hot.command,
                Command::Rescale(RescaleArgs {
                    changes: ContinuationArgs {
                        reupload_code: true,
                        overrides,
                        ..
                    },
                    ..
                }) if overrides == vec!["train.micro_batch_size=16"]
            ));

            let sub_v34 = Args::try_parse_from([
                "ml-exp",
                "submit",
                "350m-15b-s0",
                "--gpus",
                "4",
                "--target-gpus",
                "8",
                "--auto-upscale",
                "--wandb-mirror",
                "on-metric",
                "--",
                "python",
                "train.py",
            ])
            .unwrap();
            assert!(matches!(
                sub_v34.command,
                Command::Submit(s)
                    if s.target_gpus == Some(8)
                        && s.auto_upscale
                        && s.wandb_mirror.as_deref() == Some("on_metric")
            ));

            let logs_all = Args::try_parse_from([
                "ml-exp",
                "logs",
                "350m-15b-s0",
                "--grep",
                "val/loss",
                "--all",
            ])
            .unwrap();
            assert!(matches!(
                logs_all.command,
                Command::Logs(LogsArgs {
                    grep: Some(g),
                    all: true,
                    ..
                }) if g == "val/loss"
            ));
        })
        .unwrap()
        .join()
        .unwrap();
}

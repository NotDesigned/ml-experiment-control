//! Lost, foreign and failed replies.
use super::*;

#[test]
fn lost_ssh_response_is_recovered_from_real_native_helper_ledger_without_second_sbatch() {
    let root = tempfile::tempdir().unwrap();
    let config = config(root.path(), "ledger");
    let sbatch = root.path().join("sbatch");
    fs::write(
        &sbatch,
        format!(
            "#!/bin/sh\n[ \"$#\" -eq 3 ] && [ \"$1\" = --parsable ] && [ \"$2\" = --job-name=train--attempt-001 ] && [ \"$3\" = --comment=ml-exp-{} ] || exit 99\ncat >/dev/null\nprintf 'call\\n' >> \"$COUNTER\"\nprintf '24827;test-cluster\\n'\n",
            "a".repeat(32)
        ),
    )
    .unwrap();
    fs::set_permissions(&sbatch, fs::Permissions::from_mode(0o700)).unwrap();
    drop(ml_exp_worker::slurm::Helper::initialize(ledger_config(root.path())).unwrap());
    let prepare = request();
    let cancelled = AtomicBool::new(false);
    let prepared = call(&config, &prepare, &cancelled).unwrap();
    assert!(matches!(
        prepared,
        CallOutcome::Receipt {
            reply: helper::Reply {
                outcome: ReplyOutcome::Prepared,
                ..
            },
            ..
        }
    ));
    let submit = Request::submit(prepare.intent().clone()).unwrap();
    fs::write(root.path().join("mode"), "ledger-lost-response").unwrap();
    let lost = call(&config, &submit, &cancelled).unwrap();
    assert!(!lost.safe_to_retry());
    assert!(matches!(
        lost,
        CallOutcome::Uncertain {
            reason: Uncertainty::SshExit { .. },
            ..
        }
    ));
    assert_eq!(
        fs::read_to_string(root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    fs::write(root.path().join("mode"), "ledger").unwrap();
    for request in [Request::inspect(prepare.intent().clone()).unwrap(), submit] {
        let result = call(&config, &request, &cancelled).unwrap();
        assert!(!result.safe_to_retry());
        let CallOutcome::Receipt { reply, .. } = result else {
            panic!("explicit reconciliation did not recover the remote receipt");
        };
        assert_eq!(reply.identity, request.identity().unwrap());
        assert_eq!(
            reply.outcome,
            ReplyOutcome::Submitted {
                job_id: "24827".into()
            }
        );
    }
    assert_eq!(calls(root.path()), 4);
    assert_eq!(
        fs::read_to_string(root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    let claim = root
        .path()
        .join("remote-helper/demo/runs/train/.submission-attempt-001");
    let (manifest, script) = prepare.prepared_content().unwrap();
    assert_eq!(
        fs::read(claim.join("manifest.json")).unwrap(),
        manifest.as_bytes()
    );
    assert_eq!(
        fs::read(claim.join("job.sbatch")).unwrap(),
        script.as_bytes()
    );
}

#[test]
fn failed_or_foreign_replies_are_uncertain_without_retries_or_raw_output() {
    for mode in [
        "malformed",
        "truncated",
        "trailing",
        "foreign",
        "flood",
        "secret-echo",
        "ssh255",
        "remote-unknown",
    ] {
        let root = tempfile::tempdir().unwrap();
        let config = config(root.path(), mode);
        let request = request();
        let result = call(&config, &request, &AtomicBool::new(false)).unwrap();
        assert!(!result.safe_to_retry());
        assert_eq!(calls(root.path()), 1);
        let text = format!("{result:?}");
        assert!(!text.contains(SECRET));
        assert!(!text.contains(&request.intent().submission_token));
        let CallOutcome::Uncertain { reason, local } = result else {
            panic!("{mode} was accepted");
        };
        assert!(local.spawned);
        match mode {
            "foreign" => assert_eq!(reason, Uncertainty::ForeignReply),
            "flood" => assert_eq!(reason, Uncertainty::ReplyTooLarge),
            "ssh255" => assert_eq!(
                reason,
                Uncertainty::SshExit {
                    diagnostic: SshDiagnostic::HostKeyRejected
                }
            ),
            "remote-unknown" => assert_eq!(
                reason,
                Uncertainty::Remote {
                    reason: helper::UnknownReason::SubmitStarted
                }
            ),
            _ => assert!(matches!(reason, Uncertainty::InvalidReply { .. })),
        }
    }
}

#[test]
fn bounded_stderr_and_remote_rejection_are_not_positive_absence() {
    for mode in ["stderr-flood", "remote-rejected"] {
        let root = tempfile::tempdir().unwrap();
        let result = call(
            &config(root.path(), mode),
            &request(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(!result.safe_to_retry());
        let CallOutcome::Receipt { reply, local } = result else {
            panic!("bound receipt was lost");
        };
        if mode == "stderr-flood" {
            assert!(local.stderr_truncated);
            assert_eq!(local.stderr_bytes, 9000);
        } else {
            assert_eq!(
                reply.outcome,
                ReplyOutcome::Rejected {
                    code: helper::Rejection::Unprepared
                }
            );
        }
    }
}

#[test]
fn timeout_and_cancellation_stop_local_processes_but_never_infer_remote_absence() {
    for cancellation in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut config = config(root.path(), "hang");
        config.budget.timeout = if cancellation {
            Duration::from_secs(5)
        } else {
            Duration::from_millis(250)
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let signal = cancelled.clone();
        let marker = root.path().join("started");
        let controller = std::thread::spawn(move || {
            if cancellation {
                let start = Instant::now();
                while !marker.exists() && start.elapsed() < Duration::from_secs(2) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                signal.store(true, Ordering::Relaxed);
            }
        });
        let start = Instant::now();
        let result = call(&config, &request(), &cancelled).unwrap();
        controller.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(3));
        assert_eq!(calls(root.path()), 1);
        let CallOutcome::Uncertain { reason, .. } = result else {
            panic!("lost remote effect was accepted");
        };
        assert_eq!(
            reason,
            if cancellation {
                Uncertainty::Cancelled
            } else {
                Uncertainty::DeadlineExceeded
            }
        );
    }
}

#[test]
fn invalid_targets_commands_or_budgets_never_spawn_and_local_spawn_failures_stay_uncertain() {
    let root = tempfile::tempdir().unwrap();
    let base = config(root.path(), "normal");
    let request = request();
    for field in [
        "alias",
        "helper",
        "helper_config",
        "config",
        "target",
        "budget",
    ] {
        let mut config = base.clone();
        match field {
            "alias" => config.target_alias = "-oProxyCommand=touch".into(),
            "helper" => config.helper_path = "/bin/helper; touch /tmp/forbidden".into(),
            "helper_config" => config.helper_config_path = "/etc/config$(touch)".into(),
            "config" => config.config_file = "/tmp/config\nProxyCommand=bad".into(),
            "target" => config.target.profile_sha256 = helper::sha256_bytes(b"foreign"),
            "budget" => config.budget.timeout = Duration::ZERO,
            _ => unreachable!(),
        }
        assert!(call(&config, &request, &AtomicBool::new(false)).is_err());
        assert!(!root.path().join("calls").exists());
    }
    let mut missing = base;
    missing.ssh_binary = root.path().join("missing-ssh");
    let result = call(&missing, &request, &AtomicBool::new(false)).unwrap();
    assert!(matches!(
        result,
        CallOutcome::Uncertain {
            reason: Uncertainty::LocalProcess {
                stage: "SPAWN",
                code: "NOT_FOUND"
            },
            ..
        }
    ));
    assert!(!result.safe_to_retry());
}

#[test]
fn lost_cancel_ssh_reply_is_observed_without_second_scheduler_effect() {
    let root = tempfile::tempdir().unwrap();
    let config = config(root.path(), "ledger");
    for (name, body) in [
        ("sbatch", "cat >/dev/null; printf '24827\\n'"),
        ("sacct", "cat \"$EVIDENCE\""),
        ("squeue", "exit 0"),
        (
            "scancel",
            "[ \"$#\" = 1 ] && [ \"$1\" = 24827 ] || exit 99; printf 'call\\n' >> \"$CANCEL_CALLS\"",
        ),
    ] {
        let path = root.path().join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    drop(ml_exp_worker::slurm::Helper::initialize(ledger_config(root.path())).unwrap());
    let prepare = request();
    let cancelled = AtomicBool::new(false);
    for request in [
        &prepare,
        &Request::submit(prepare.intent().clone()).unwrap(),
    ] {
        assert!(matches!(
            call(&config, request, &cancelled).unwrap(),
            CallOutcome::Receipt { .. }
        ));
    }
    let evidence = root.path().join("evidence");
    fs::write(
        &evidence,
        "24827|train--attempt-001|ml-exp-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa|h100|RUNNING|0:01|0:0",
    )
    .unwrap();
    let observe = Request::observe_job(prepare.intent().clone(), "24827".into()).unwrap();
    assert!(matches!(
        call(&config, &observe, &cancelled).unwrap(),
        CallOutcome::Receipt {
            reply: helper::Reply {
                outcome: ReplyOutcome::JobObserved { .. },
                ..
            },
            ..
        }
    ));
    let cancel = Request::cancel_job(prepare.intent().clone(), "24827".into()).unwrap();
    fs::write(root.path().join("mode"), "ledger-lost-response").unwrap();
    let lost = call(&config, &cancel, &cancelled).unwrap();
    assert!(matches!(lost, CallOutcome::Uncertain { .. }));
    assert!(!lost.safe_to_retry());
    fs::write(root.path().join("mode"), "ledger").unwrap();
    assert!(matches!(
        call(&config, &cancel, &cancelled).unwrap(),
        CallOutcome::Receipt {
            reply: helper::Reply {
                outcome: ReplyOutcome::CancelPending { .. },
                ..
            },
            ..
        }
    ));
    fs::write(
        &evidence,
        "24827|train--attempt-001|ml-exp-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa|h100|CANCELLED|0:02|0:15",
    )
    .unwrap();
    assert!(
        matches!(call(&config,&cancel,&cancelled).unwrap(),CallOutcome::Receipt {reply:helper::Reply {outcome:ReplyOutcome::JobObserved {observation},..},..} if observation.status.state==ml_exp_core::state::RunState::Cancelled)
    );
    assert_eq!(
        fs::read_to_string(root.path().join("cancel-calls")).unwrap(),
        "call\n"
    );
}

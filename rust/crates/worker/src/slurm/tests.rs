use super::{Helper, HelperConfig};
use ml_exp_core::slurm::helper::{
    self, FrozenIntent, LedgerPhase, LedgerRecord, ReplyOutcome, Request, Scope, Target,
    UnknownReason,
};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::{self, File},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, Instant},
};
mod staging_tests;

mod effects;
mod terminal;
use effects::{CANCEL, evidence, job_fixture, job_fixture_configured, job_request};

fn target() -> Target {
    Target {
        backend_id: "slurm-test".into(),
        profile_sha256: helper::sha256_bytes(b"profile"),
        storage_scope: helper::sha256_bytes(b"storage"),
    }
}
thread_local! {
    /// Where `config` last placed the shared runs, so `request()` names that root.
    static ROOT: RefCell<PathBuf> = RefCell::new(PathBuf::from("/synthetic"));
}
fn request() -> Request {
    ROOT.with(|root| request_at(&root.borrow()))
}
fn request_at(root: &Path) -> Request {
    let manifest = include_str!("../../../core/tests/fixtures/slurm/attempt.json")
        .trim()
        .replace("@ROOT@", root.to_str().unwrap());
    let script = format!(
        "#!/usr/bin/env bash\n#SBATCH --job-name=train--attempt-001\n#SBATCH --comment=ml-exp-{}\n\nexit 0\n",
        "a".repeat(32)
    );
    Request::prepare(
        FrozenIntent {
            staging: ml_exp_core::slurm::staging::Requirement {
                runs_root: root.join("shared-runs").display().to_string(),
                worker: ml_exp_core::slurm::managed::Runtime {
                    program: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
                    base_environment: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
                    runtime_environment: vec!["CUDA_VISIBLE_DEVICES".into()],
                },
            },
            target: target(),
            scope: Scope {
                project: "demo".into(),
                run_id: "train".into(),
                attempt_id: "attempt-001".into(),
            },
            submission_token: "a".repeat(32),
            scheduler_name: "train--attempt-001".into(),
            manifest_sha256: helper::sha256_bytes(manifest.as_bytes()),
            script_sha256: helper::sha256_bytes(script.as_bytes()),
        },
        manifest,
        script,
    )
    .unwrap()
}
fn config(root: &Path) -> HelperConfig {
    fs::create_dir_all(root.join("shared-runs")).unwrap();
    ROOT.with(|current| *current.borrow_mut() = root.into());
    HelperConfig {
        shared_run_root: Some(root.join("shared-runs")),
        ..unshared_config(root)
    }
}
fn unshared_config(root: &Path) -> HelperConfig {
    HelperConfig {
        root: root.join("helper"),
        shared_run_root: None,
        target: target(),
        sbatch_program: root.join("sbatch"),
        environment: BTreeMap::from([
            ("PATH".into(), "/usr/bin:/bin".into()),
            ("COUNTER".into(), root.join("calls").display().to_string()),
        ]),
        lock_timeout: Duration::from_secs(2),
        execution_timeout: Duration::from_secs(1),
        scheduler: None,
        data_preparer: None,
    }
}
fn fixture(body: &str) -> (tempfile::TempDir, Helper) {
    let root = tempfile::tempdir().unwrap();
    fake_program(root.path(), body);
    let helper = Helper::initialize(config(root.path())).unwrap();
    (root, helper)
}
fn fake_program(root: &Path, body: &str) {
    fs::write(root.join("sbatch"), format!("#!/bin/sh\n[ \"$#\" -eq 3 ] && [ \"$1\" = --parsable ] && [ \"$2\" = --job-name=train--attempt-001 ] && [ \"$3\" = --comment=ml-exp-{} ] || exit 99\ncat >/dev/null\nprintf 'call\\n' >> \"$COUNTER\"\n{body}\n", "a".repeat(32))).unwrap();
    fs::set_permissions(root.join("sbatch"), fs::Permissions::from_mode(0o700)).unwrap();
}
fn claim(root: &Path) -> PathBuf {
    root.join("helper/demo/runs/train/.submission-attempt-001")
}
fn calls(root: &Path) -> usize {
    fs::read_to_string(root.join("calls"))
        .unwrap_or_default()
        .lines()
        .count()
}
fn handle(helper: &Helper, request: &Request) -> helper::Reply {
    helper.handle(request, &AtomicBool::new(false)).unwrap()
}

#[test]
fn prepares_frozen_bytes_once_and_retrieves_a_lost_reply_without_resubmitting() {
    let (root, helper) = fixture("printf '12345;test-cluster\\n'");
    let prepare = request();
    let first = handle(&helper, &prepare);
    assert_eq!(first.outcome, ReplyOutcome::Prepared);
    assert!(!first.safe_to_retry());
    let (_, script) = prepare.prepared_content().unwrap();
    assert_eq!(
        fs::read(claim(root.path()).join("job.sbatch")).unwrap(),
        script.as_bytes()
    );
    assert_eq!(handle(&helper, &prepare).outcome, ReplyOutcome::Prepared);
    let submit = Request::submit(prepare.intent().clone()).unwrap();
    drop(handle(&helper, &submit)); // Simulated lost transport response.
    assert_eq!(calls(root.path()), 1);
    let expected = ReplyOutcome::Submitted {
        job_id: "12345".into(),
    };
    assert_eq!(
        handle(
            &helper,
            &Request::inspect(prepare.intent().clone()).unwrap()
        )
        .outcome,
        expected
    );
    assert_eq!(handle(&helper, &submit).outcome, expected);
    assert_eq!(handle(&helper, &prepare).outcome, expected);
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn scheduler_identity_is_fixed_by_cli_even_if_the_script_contains_a_short_alias() {
    let (root, helper) = fixture("printf '12345;test-cluster\\n'");
    let original = request();
    let (manifest, script) = original.prepared_content().unwrap();
    let script = script.replacen("\n\nexit 0", "\n#SBATCH -J another-job\n\nexit 0", 1);
    let mut intent = original.intent().clone();
    intent.script_sha256 = helper::sha256_bytes(script.as_bytes());
    let prepare = Request::prepare(intent, manifest.into(), script).unwrap();
    assert_eq!(handle(&helper, &prepare).outcome, ReplyOutcome::Prepared);
    // The fake executable validates all three fixed options before incrementing
    // the dispatch count; it cannot accept only a matching script directive.
    assert_eq!(
        handle(&helper, &Request::submit(prepare.intent().clone()).unwrap()).outcome,
        ReplyOutcome::Submitted {
            job_id: "12345".into()
        }
    );
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn a_scheduler_effect_cannot_publish_success_after_authority_or_claim_replacement() {
    for body in [
        "rm registry.json; printf '12345\\n'",
        "printf '{\"version\":1,\"claims\":{}}' > registry.json; printf '12345\\n'",
        "rm root.json; printf '12345\\n'",
        "mv demo/runs/train/.submission-attempt-001 demo/runs/train/retired-claim; cp -R demo/runs/train/retired-claim demo/runs/train/.submission-attempt-001; printf '12345\\n'",
    ] {
        let (root, helper) = fixture(body);
        let prepare = request();
        assert_eq!(handle(&helper, &prepare).outcome, ReplyOutcome::Prepared);
        let submit = Request::submit(prepare.intent().clone()).unwrap();
        assert!(helper.handle(&submit, &AtomicBool::new(false)).is_err());
        assert_eq!(calls(root.path()), 1);
        // A reply was lost after a real scheduler effect. Keep the started
        // evidence and never manufacture success or dispatch it for a retry.
        let state: LedgerRecord =
            serde_json::from_slice(&fs::read(claim(root.path()).join("state.json")).unwrap())
                .unwrap();
        assert_eq!(state.phase, LedgerPhase::SubmitStarted);
        assert!(claim(root.path()).join("submit.started.json").is_file());
        assert!(!claim(root.path()).join("receipt.json").exists());
        let replay = helper.handle(&submit, &AtomicBool::new(false));
        assert!(matches!(
            replay,
            Err(_)
                | Ok(helper::Reply {
                    outcome: ReplyOutcome::Unknown { .. },
                    ..
                })
        ));
        assert_eq!(calls(root.path()), 1);
    }
}

#[test]
fn concurrent_same_token_calls_dispatch_sbatch_exactly_once() {
    let (root, helper) = fixture("sleep 0.05; printf '24680\\n'");
    let prepare = request();
    handle(&helper, &prepare);
    let helper = Arc::new(helper);
    let submit = Request::submit(prepare.intent().clone()).unwrap();
    let mut threads = Vec::new();
    for _ in 0..6 {
        let helper = Arc::clone(&helper);
        let request = submit.clone();
        threads.push(std::thread::spawn(move || {
            handle(&helper, &request).outcome
        }));
    }
    for thread in threads {
        assert_eq!(
            thread.join().unwrap(),
            ReplyOutcome::Submitted {
                job_id: "24680".into()
            }
        );
    }
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn uncertain_process_outcomes_and_corruption_never_replay_started_effects() {
    for (label, body) in [
        ("invalid", "printf 'not-a-job-id\\n'"),
        ("nonzero", "exit 7"),
        ("timeout", "trap '' TERM; sleep 10"),
    ] {
        let (root, helper) = fixture(body);
        let prepare = request();
        handle(&helper, &prepare);
        let submit = Request::submit(prepare.intent().clone()).unwrap();
        let result = handle(&helper, &submit);
        assert_eq!(
            result.outcome,
            ReplyOutcome::Unknown {
                reason: UnknownReason::UncertainProcessResult
            },
            "{label}"
        );
        assert_eq!(calls(root.path()), 1);
        assert_eq!(
            handle(&helper, &submit).outcome,
            ReplyOutcome::Unknown {
                reason: UnknownReason::SubmitStarted
            }
        );
        assert!(
            !handle(
                &helper,
                &Request::inspect(prepare.intent().clone()).unwrap()
            )
            .safe_to_retry()
        );
        assert_eq!(calls(root.path()), 1);
        // Removing the immutable start cannot reset the durable started head.
        fs::remove_file(claim(root.path()).join("submit.started.json")).unwrap();
        assert_eq!(
            handle(&helper, &submit).outcome,
            ReplyOutcome::Unknown {
                reason: UnknownReason::SubmitStarted
            }
        );
        assert_eq!(calls(root.path()), 1);
    }
}

#[test]
fn foreign_targets_tokens_and_frozen_content_are_rejected_without_dispatch() {
    let (root, helper) = fixture("printf '123\\n'");
    let prepare = request();
    handle(&helper, &prepare);
    let mut foreign = prepare.intent().clone();
    foreign.target.profile_sha256 = helper::sha256_bytes(b"foreign");
    assert_eq!(
        handle(&helper, &Request::submit(foreign).unwrap()).outcome,
        ReplyOutcome::Rejected {
            code: helper::Rejection::IdentityConflict
        }
    );
    let mut foreign = prepare.intent().clone();
    foreign.submission_token = "b".repeat(32);
    assert_eq!(
        handle(&helper, &Request::submit(foreign).unwrap()).outcome,
        ReplyOutcome::Rejected {
            code: helper::Rejection::IdentityConflict
        }
    );
    fs::write(claim(root.path()).join("job.sbatch"), b"tamper").unwrap();
    assert_eq!(
        handle(&helper, &Request::submit(prepare.intent().clone()).unwrap()).outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::MalformedLedger
        }
    );
    assert_eq!(calls(root.path()), 0);
}

#[test]
fn missing_heads_or_locks_are_never_recreated_and_incomplete_claims_remain_unknown() {
    let (root, helper) = fixture("printf '123\\n'");
    let prepare = request();
    let path = claim(root.path());
    fs::create_dir_all(&path).unwrap();
    assert_eq!(
        handle(&helper, &prepare).outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::IncompleteClaim
        }
    );
    assert_eq!(fs::read_dir(&path).unwrap().count(), 0);
    fs::remove_dir(&path).unwrap();
    handle(&helper, &prepare);
    fs::remove_file(path.join("state.json")).unwrap();
    assert_eq!(
        handle(&helper, &prepare).outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::MalformedLedger
        }
    );
    assert!(!path.join("state.json").exists());
    fs::remove_file(root.path().join("helper/.slurm-helper.lock")).unwrap();
    assert!(helper.handle(&prepare, &AtomicBool::new(false)).is_err());
    assert!(Helper::open(config(root.path())).is_err());
    assert!(Helper::initialize(config(root.path())).is_err());
    assert!(!root.path().join("helper/.slurm-helper.lock").exists());
    assert_eq!(calls(root.path()), 0);
}

#[test]
fn lost_claim_or_registry_never_becomes_a_fresh_submission() {
    let (root, helper) = fixture("printf '123\\n'");
    let prepare = request();
    handle(&helper, &prepare);
    let submit = Request::submit(prepare.intent().clone()).unwrap();
    handle(&helper, &submit);
    assert_eq!(calls(root.path()), 1);
    fs::remove_dir_all(claim(root.path())).unwrap();
    for request in [&prepare, &submit] {
        assert_eq!(
            handle(&helper, request).outcome,
            ReplyOutcome::Unknown {
                reason: UnknownReason::MissingLedger
            }
        );
    }
    assert!(!claim(root.path()).exists());
    assert_eq!(calls(root.path()), 1);
    fs::remove_file(root.path().join("helper/registry.json")).unwrap();
    assert!(helper.handle(&prepare, &AtomicBool::new(false)).is_err());
    assert!(Helper::open(config(root.path())).is_err());
    assert!(Helper::initialize(config(root.path())).is_err());
    assert!(!root.path().join("helper/registry.json").exists());
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn immutable_start_and_receipt_disagreeing_with_the_head_fail_closed() {
    let (root, helper) = fixture("printf '123\\n'");
    let prepare = request();
    handle(&helper, &prepare);
    fs::write(claim(root.path()).join("submit.started.json"), b"broken").unwrap();
    let submit = Request::submit(prepare.intent().clone()).unwrap();
    assert_eq!(
        handle(&helper, &submit).outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::MalformedLedger
        }
    );
    fs::remove_file(claim(root.path()).join("submit.started.json")).unwrap();
    handle(&helper, &submit);
    fs::write(claim(root.path()).join("receipt.json"), b"broken").unwrap();
    assert_eq!(
        handle(&helper, &submit).outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::MalformedLedger
        }
    );
    assert_eq!(calls(root.path()), 1);
}

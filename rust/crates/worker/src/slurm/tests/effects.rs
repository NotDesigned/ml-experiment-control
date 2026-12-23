//! Crashes, framing and cancellation.
use super::*;

#[test]
fn process_crash_after_started_is_durable_and_never_replays() {
    const CHILD: &str = "ML_EXP_SLURM_CRASH_TEST_ROOT";
    if let Some(root) = std::env::var_os(CHILD) {
        let root = PathBuf::from(root);
        let helper = Helper::open(config(&root)).unwrap();
        let submit = Request::submit(request().intent().clone()).unwrap();
        let _ = handle(&helper, &submit);
        panic!("fixture sbatch should kill only its owning helper subprocess");
    }
    let (root, helper) = fixture("kill -KILL \"$PPID\"; exit 0");
    let prepare = request();
    handle(&helper, &prepare);
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "slurm::tests::effects::process_crash_after_started_is_durable_and_never_replays",
            "--nocapture",
        ])
        .env(CHILD, root.path())
        .status()
        .unwrap();
    assert!(!status.success());
    assert_eq!(calls(root.path()), 1);
    let head: LedgerRecord =
        serde_json::from_slice(&fs::read(claim(root.path()).join("state.json")).unwrap()).unwrap();
    assert_eq!(head.phase, LedgerPhase::SubmitStarted);
    let submit = Request::submit(prepare.intent().clone()).unwrap();
    assert_eq!(
        handle(&helper, &submit).outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::SubmitStarted
        }
    );
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn metadata_stdio_framing_is_exact_bounded_and_cannot_accept_trailing_payload() {
    let request = request();
    let frame = helper::encode_request(&request).unwrap();
    assert!(super::super::read_request(&mut frame.as_slice()).unwrap() == request);
    assert!(super::super::read_request(&mut [frame.clone(), vec![1]].concat().as_slice()).is_err());
    assert!(super::super::read_request(&mut [0, 128, 0, 1].as_slice()).is_err());
    let reply = helper::Reply::for_request(&request, ReplyOutcome::Prepared).unwrap();
    let mut bytes = Vec::new();
    super::super::write_reply(&mut bytes, &reply).unwrap();
    assert_eq!(helper::decode_reply(&bytes, &request).unwrap(), reply);
}

#[test]
fn inspect_is_readonly_and_recovers_a_receipt_before_head_replacement() {
    let (root, helper) = fixture("printf '123\\n'");
    let prepare = request();
    let inspect = Request::inspect(prepare.intent().clone()).unwrap();
    assert_eq!(
        handle(&helper, &inspect).outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::MissingLedger
        }
    );
    assert!(!root.path().join("helper/demo").exists());
    handle(&helper, &prepare);
    let submit = Request::submit(prepare.intent().clone()).unwrap();
    handle(&helper, &submit);
    // Exact durable crash shape: receipt was fsynced, but the final mutable
    // head publication did not complete. Observation must not repair the head.
    let mut head: LedgerRecord =
        serde_json::from_slice(&fs::read(claim(root.path()).join("state.json")).unwrap()).unwrap();
    head.phase = LedgerPhase::SubmitStarted;
    let before = serde_json::to_vec(&head).unwrap();
    fs::write(claim(root.path()).join("state.json"), &before).unwrap();
    assert_eq!(
        handle(&helper, &inspect).outcome,
        ReplyOutcome::Submitted {
            job_id: "123".into()
        }
    );
    assert_eq!(
        fs::read(claim(root.path()).join("state.json")).unwrap(),
        before
    );
    assert_eq!(
        handle(&helper, &submit).outcome,
        ReplyOutcome::Submitted {
            job_id: "123".into()
        }
    );
    assert_eq!(calls(root.path()), 1);
}

#[test]
fn bootstrap_rejects_unknown_content_and_invalid_trusted_environment() {
    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("helper")).unwrap();
    fs::write(root.path().join("helper/unknown"), b"keep").unwrap();
    assert!(Helper::initialize(config(root.path())).is_err());
    assert_eq!(
        fs::read(root.path().join("helper/unknown")).unwrap(),
        b"keep"
    );
    let other = tempfile::tempdir().unwrap();
    let mut invalid = config(other.path());
    invalid
        .environment
        .insert("BAD=KEY".into(), "not-printed".into());
    assert!(Helper::initialize(invalid).is_err());
    assert!(!other.path().join("helper").exists());
    for key in [
        "SBATCH_TIMELIMIT",
        "SBATCH_JOB_NAME",
        "SQUEUE_FORMAT",
        "SACCT_FORMAT",
        "SCANCEL_INTERACTIVE",
        "SLURM_CLUSTERS",
        "SLURM_CONF",
        "SLURM_CONF_SERVER",
    ] {
        let other = tempfile::tempdir().unwrap();
        let mut invalid = config(other.path());
        invalid.environment.insert(key.into(), "not-printed".into());
        assert!(Helper::initialize(invalid).is_err());
        assert!(!other.path().join("helper").exists());
    }
    let bounded = tempfile::tempdir().unwrap();
    let mut limit = config(bounded.path());
    limit.environment = BTreeMap::from([("A".into(), "x".repeat(65533))]);
    limit.validate().unwrap(); // key + value + two separators == 64 KiB.
    limit.environment.get_mut("A").unwrap().push('x');
    assert!(limit.validate().is_err());
    limit.environment = (0..128)
        .map(|i| (format!("VAR{i}"), String::new()))
        .collect();
    limit.validate().unwrap();
    limit.environment.insert("EXTRA".into(), String::new());
    assert!(limit.validate().is_err());
    assert!(!bounded.path().join("helper").exists());
}

#[test]
fn cancelling_before_dispatch_creates_no_attempt_and_lock_wait_is_bounded() {
    use fs2::FileExt;
    let (root, helper) = fixture("printf '123\\n'");
    let result = helper.handle(&request(), &AtomicBool::new(true)).unwrap();
    assert_eq!(
        result.outcome,
        ReplyOutcome::Unknown {
            reason: UnknownReason::Cancelled
        }
    );
    assert!(!claim(root.path()).exists());
    let file = File::open(root.path().join("helper/.slurm-helper.lock")).unwrap();
    FileExt::lock_exclusive(&file).unwrap();
    let started = Instant::now();
    let result = helper.handle(&request(), &AtomicBool::new(false));
    assert!(result.is_err());
    assert!(started.elapsed() < Duration::from_secs(3));
    FileExt::unlock(&file).unwrap();
    assert_eq!(calls(root.path()), 0);
}

pub(super) fn job_fixture(cancel_body: &str) -> (tempfile::TempDir, Helper) {
    job_fixture_configured(cancel_body, |_, _| {})
}

pub(super) fn job_fixture_configured(
    cancel_body: &str,
    configure: impl FnOnce(&Path, &mut HelperConfig),
) -> (tempfile::TempDir, Helper) {
    let root = tempfile::tempdir().unwrap();
    fake_program(root.path(), "printf '12345\\n'");
    for (name, body) in [
        (
            "sacct",
            "[ \"$1\" = -j ] && [ \"$2\" = 12345 ] && [ \"$3\" = -X ] || exit 99; cat \"$EVIDENCE\"",
        ),
        (
            "squeue",
            "[ \"$1\" = -j ] && [ \"$2\" = 12345 ] || exit 99; cat \"$QUEUE\"",
        ),
        ("scancel", cancel_body),
    ] {
        fs::write(root.path().join(name), format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(root.path().join(name), fs::Permissions::from_mode(0o700)).unwrap();
    }
    let mut cfg = config(root.path());
    cfg.scheduler = Some(super::super::SchedulerTools {
        sacct_program: root.path().join("sacct"),
        squeue_program: root.path().join("squeue"),
        scancel_program: root.path().join("scancel"),
        scontrol_program: None,
        partition: "h100".into(),
    });
    for (key, file) in [
        ("EVIDENCE", "evidence"),
        ("QUEUE", "queue"),
        ("CANCEL_CALLS", "cancel-calls"),
    ] {
        cfg.environment
            .insert(key.into(), root.path().join(file).display().to_string());
    }
    configure(root.path(), &mut cfg);
    let helper = Helper::initialize(cfg).unwrap();
    let prepare = request();
    handle(&helper, &prepare);
    handle(&helper, &Request::submit(prepare.intent().clone()).unwrap());
    (root, helper)
}

pub(super) fn evidence(root: &Path, state: &str, marker: &str) {
    fs::write(
        root.join("evidence"),
        format!("12345|train--attempt-001|ml-exp-{marker}|h100|{state}|00:01|0:0\n"),
    )
    .unwrap();
}

pub(super) fn job_request(cancel: bool) -> Request {
    if cancel {
        Request::cancel_job(request().intent().clone(), "12345".into()).unwrap()
    } else {
        Request::observe_job(request().intent().clone(), "12345".into()).unwrap()
    }
}

pub(super) const CANCEL: &str =
    "[ \"$#\" -eq 1 ] && [ \"$1\" = 12345 ] || exit 99; printf 'call\\n' >> \"$CANCEL_CALLS\"";

#[test]
fn owned_job_progress_and_durable_cancel_never_reissue_after_lost_response() {
    let (root, helper) = job_fixture(CANCEL);
    evidence(root.path(), "PENDING", &"a".repeat(32));
    fs::write(
        root.path().join("queue"),
        format!(
            "12345|train--attempt-001|ml-exp-{}|h100|PENDING|0:01|0:0|Resources\n",
            "a".repeat(32)
        ),
    )
    .unwrap();
    let ReplyOutcome::JobObserved { observation } = handle(&helper, &job_request(false)).outcome
    else {
        panic!("missing owned status");
    };
    assert_eq!(observation.status.reason.as_deref(), Some("Resources"));
    assert_eq!(
        observation.status.state,
        ml_exp_core::state::RunState::Queued
    );
    let cancel = job_request(true);
    assert_eq!(
        handle(&helper, &cancel).outcome,
        ReplyOutcome::CancelPending {
            job_id: "12345".into()
        }
    );
    drop(helper);
    // Reopen trusted config without bootstrap: durable REQUESTED prevents replay.
    let mut cfg = config(root.path());
    cfg.scheduler = Some(super::super::SchedulerTools {
        sacct_program: root.path().join("sacct"),
        squeue_program: root.path().join("squeue"),
        scancel_program: root.path().join("scancel"),
        scontrol_program: None,
        partition: "h100".into(),
    });
    for (key, file) in [
        ("EVIDENCE", "evidence"),
        ("QUEUE", "queue"),
        ("CANCEL_CALLS", "cancel-calls"),
    ] {
        cfg.environment
            .insert(key.into(), root.path().join(file).display().to_string());
    }
    let reopened = Helper::open(cfg).unwrap();
    evidence(root.path(), "RUNNING", &"a".repeat(32));
    assert!(matches!(
        handle(&reopened, &cancel).outcome,
        ReplyOutcome::CancelPending { .. }
    ));
    evidence(root.path(), "CANCELLED", &"a".repeat(32));
    let terminal = handle(&reopened, &cancel);
    assert!(
        matches!(&terminal.outcome, ReplyOutcome::JobObserved {observation} if observation.status.state == ml_exp_core::state::RunState::Cancelled)
    );
    fs::write(root.path().join("evidence"), "invalid").unwrap();
    assert_eq!(handle(&reopened, &cancel).outcome, terminal.outcome);
    assert_eq!(
        fs::read_to_string(root.path().join("cancel-calls")).unwrap(),
        "call\n"
    );
    assert!(!terminal.safe_to_retry());
}

#[test]
fn foreign_missing_duplicate_and_failed_evidence_never_cancel() {
    for text in [
        format!(
            "12345|train--attempt-001|ml-exp-{}|h100|RUNNING|0:01|0:0\n",
            "b".repeat(32)
        ),
        "12345|foreign|wrong|h100|RUNNING|0:01|0:0\n".into(),
        "bad\nbad\n".into(),
        String::new(),
    ] {
        let (root, helper) = job_fixture(CANCEL);
        fs::write(root.path().join("evidence"), text).unwrap();
        fs::write(root.path().join("queue"), "").unwrap();
        assert!(matches!(
            handle(&helper, &job_request(true)).outcome,
            ReplyOutcome::Unknown { .. }
        ));
        assert!(!root.path().join("cancel-calls").exists());
        assert!(!claim(root.path()).join("cancel.started.json").exists());
    }
}

#[test]
fn cancel_timeout_leaves_outbox_and_missing_or_corrupt_head_cannot_replay() {
    let (root, helper) = job_fixture(&format!("{CANCEL}; sleep 2"));
    evidence(root.path(), "RUNNING", &"a".repeat(32));
    let cancel = job_request(true);
    assert!(matches!(
        handle(&helper, &cancel).outcome,
        ReplyOutcome::CancelPending { .. }
    ));
    assert!(matches!(
        handle(&helper, &cancel).outcome,
        ReplyOutcome::CancelPending { .. }
    ));
    let head = claim(root.path()).join("cancel-intent.json");
    let original = fs::read(&head).unwrap();
    fs::remove_file(&head).unwrap();
    assert!(helper.handle(&cancel, &AtomicBool::new(false)).is_err());
    fs::write(&head, "{}").unwrap();
    assert!(helper.handle(&cancel, &AtomicBool::new(false)).is_err());
    fs::write(&head, original).unwrap();
    assert!(matches!(
        handle(&helper, &cancel).outcome,
        ReplyOutcome::CancelPending { .. }
    ));
    assert_eq!(
        fs::read_to_string(root.path().join("cancel-calls")).unwrap(),
        "call\n"
    );
}

#[test]
fn unavailable_tools_wrong_receipt_and_known_token_echo_fail_closed() {
    let (root, helper) = fixture("printf '12345\\n'");
    let prepare = request();
    handle(&helper, &prepare);
    handle(&helper, &Request::submit(prepare.intent().clone()).unwrap());
    assert!(matches!(
        handle(&helper, &job_request(false)).outcome,
        ReplyOutcome::Rejected {
            code: helper::Rejection::UnsupportedOperation
        }
    ));
    let wrong = Request::cancel_job(prepare.intent().clone(), "67890".into()).unwrap();
    assert!(matches!(
        handle(&helper, &wrong).outcome,
        ReplyOutcome::Rejected {
            code: helper::Rejection::IdentityConflict
        }
    ));
    assert_eq!(calls(root.path()), 1);
    let (root, helper) = job_fixture(CANCEL);
    evidence(root.path(), "PENDING", &"a".repeat(32));
    fs::write(
        root.path().join("queue"),
        format!(
            "12345|train--attempt-001|ml-exp-{}|h100|PENDING|0:01|0:0|secret {}\n",
            "a".repeat(32),
            "a".repeat(32)
        ),
    )
    .unwrap();
    assert!(
        helper
            .handle(&job_request(true), &AtomicBool::new(false))
            .is_err()
    );
    assert!(!root.path().join("cancel-calls").exists());
}

use super::*;
fn fixture() -> (FrozenIntent, String, String) {
    let manifest = include_str!("../../../tests/fixtures/slurm/attempt.json")
        .trim()
        .replace("@ROOT@", "/synthetic");
    let script = format!(
        "#!/usr/bin/env bash\n#SBATCH --job-name=train--attempt-001\n#SBATCH --comment=ml-exp-{}\n\ntrue\n",
        "a".repeat(32)
    );
    let intent = FrozenIntent {
        staging: super::super::staging::Requirement {
            runs_root: "/synthetic/shared-runs".into(),
            worker: super::super::managed::Runtime {
                program: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
                base_environment: std::collections::BTreeMap::from([(
                    "PATH".into(),
                    "/usr/bin:/bin".into(),
                )]),
                runtime_environment: Vec::new(),
            },
        },
        target: Target {
            backend_id: "slurm-test".into(),
            profile_sha256: sha256_bytes(b"profile"),
            storage_scope: sha256_bytes(b"storage"),
        },
        scope: Scope {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
        },
        submission_token: "a".repeat(32),
        scheduler_name: "train--attempt-001".into(),
        manifest_sha256: sha256_bytes(manifest.as_bytes()),
        script_sha256: sha256_bytes(script.as_bytes()),
    };
    (intent, manifest, script)
}
#[test]
fn inode_telemetry_requires_explicit_read_request() {
    let (intent, _, _) = fixture();
    let legacy = Request::observe_worker(intent, "123".into()).unwrap();
    let wire = serde_json::to_value(&legacy).unwrap();
    assert_eq!(
        wire["operation"],
        serde_json::json!({"type":"observe_worker","job_id":"123"})
    );
    let round_trip = |r: &Request| decode_request(&encode_request(r).unwrap()).unwrap();
    assert!(!round_trip(&legacy).wants_inodes());
    let extended = legacy.clone().with_inodes();
    assert!(round_trip(&extended).wants_inodes());
    assert_ne!(legacy.identity().unwrap(), extended.identity().unwrap());
}

#[test]
fn strict_frames_bind_every_operation_and_frozen_byte() {
    let (intent, manifest, script) = fixture();
    let request = Request::prepare(intent.clone(), manifest, script).unwrap();
    let frame = encode_request(&request).unwrap();
    assert!(decode_request(&frame).unwrap() == request);
    for bad in [
        &frame[..frame.len() - 1],
        &[frame.clone(), vec![0]].concat(),
        &[0, 0, 0, 0],
        &[0, 128, 0, 1],
    ] {
        assert!(decode_request(bad).is_err());
    }
    let reply = Reply::for_request(&request, ReplyOutcome::Prepared).unwrap();
    assert!(!reply.safe_to_retry());
    assert!(
        Reply::for_request(
            &Request::submit(request.intent().clone()).unwrap(),
            ReplyOutcome::Prepared
        )
        .is_err()
    );
    assert_eq!(
        decode_reply(&encode_reply(&reply).unwrap(), &request).unwrap(),
        reply
    );
    assert!(
        decode_reply(
            &encode_reply(&reply).unwrap(),
            &Request::submit(intent).unwrap()
        )
        .is_err()
    );
    let mut json = serde_json::to_value(&request).unwrap();
    json["unknown"] = serde_json::json!(true);
    assert!(decode_request(&encode(&json).unwrap()).is_err());
    json.as_object_mut().unwrap().remove("unknown");
    json["intent"]["scope"]["run_id"] = serde_json::json!("../foreign");
    assert!(decode_request(&encode(&json).unwrap()).is_err());
}
#[test]
fn identities_content_and_submit_gate_fail_closed() {
    let (intent, manifest, script) = fixture();
    let mut foreign = intent.clone();
    foreign.scheduler_name = "foreign".into();
    assert!(Request::submit(foreign).is_err());
    assert!(Request::prepare(intent.clone(), manifest, script + "tampered").is_err());
    let mut record = LedgerRecord::prepared(intent.clone()).unwrap();
    assert_eq!(
        submission_gate(&intent, &record, false).unwrap(),
        SubmitDecision::StartOnce
    );
    assert_eq!(
        submission_gate(&intent, &record, true).unwrap(),
        SubmitDecision::ReconcileRequired
    );
    record.phase = LedgerPhase::SubmitStarted;
    assert_eq!(
        ledger_outcome(&record, true, Some("123")).unwrap(),
        ReplyOutcome::Submitted {
            job_id: "123".into()
        }
    );
    assert!(ledger_outcome(&record, false, Some("123")).is_err());
    assert_eq!(
        submission_gate(&intent, &record, false).unwrap(),
        SubmitDecision::ReconcileRequired
    );
    record.phase = LedgerPhase::Submitted {
        job_id: "123".into(),
    };
    assert!(ledger_outcome(&record, true, Some("456")).is_err());
    assert_eq!(
        ledger_outcome(&record, true, None).unwrap(),
        ReplyOutcome::Unknown {
            reason: UnknownReason::MalformedLedger
        }
    );
    assert_eq!(
        submission_gate(&intent, &record, true).unwrap(),
        SubmitDecision::ReturnExisting {
            job_id: "123".into()
        }
    );
    assert_eq!(
        submission_gate(&intent, &record, false).unwrap(),
        SubmitDecision::ReconcileRequired
    );
    let mut foreign = intent;
    foreign.submission_token = "b".repeat(32);
    assert!(submission_gate(&foreign, &record, true).is_err());
}

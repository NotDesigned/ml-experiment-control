//! What the next Attempt of an ended Run may read, and what an operator's edit leaves open.
use super::*;
use crate::backends::slurm::service::SlurmExecRequest;

/// The environment of the job of a prepared Attempt, as the gateway derives it.
fn environment(prepared: &Prepared) -> BTreeMap<String, String> {
    let (manifest, _) = prepared.request.prepared_content().unwrap();
    ml_exp_core::slurm::staging::admit(prepared.request.intent(), manifest.as_bytes())
        .unwrap()
        .managed
        .manifest
        .environment
}

fn register(d: &Delivering, attempt: &Prepared) -> Value {
    let (manifest, _) = attempt.request.prepared_content().unwrap();
    let context = ml_exp_core::slurm::staging::checkpoint_context(
        attempt.request.intent(),
        manifest.as_bytes(),
    )
    .unwrap();
    let ready = json!({"step":4,"files":[{"path":"checkpoints/step-4/state.bin",
        "bytes":7,"sha256":"d".repeat(64)}]});
    crate::checkpoints::Store::open_existing(&d.f.settings.registry_root)
        .unwrap()
        .register(&context, &ready, NOW)
        .unwrap()
}

fn prepare(d: &Delivering, service: &Service, run: &str, attempt: &str, n: u8) -> Prepared {
    let context = Context {
        transition_id: &format!("{n:032}"),
        ..at("")
    };
    service.prepare("demo", run, approval(), context).unwrap();
    d.attempt_slot(run, attempt)
}

fn action(prepared: &Prepared) -> &str {
    prepared.plan["action_id"].as_str().unwrap()
}

/// Send the Attempt, whose job then ends in this state.
fn send(d: &Delivering, service: &Service, prepared: &Prepared, n: u8, state: &str) {
    d.observed(prepared, &format!("248{n}"));
    let context = Context {
        transition_id: &format!("{:032}", 100 + u32::from(n)),
        ..at("")
    };
    let id = action(prepared);
    let done = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context,
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    let evidence = d.f.root.path().join("evidence");
    let running = fs::read_to_string(&evidence).unwrap();
    fs::write(evidence, running.replace("|RUNNING|0:01|0:0", state)).unwrap();
}

const FAILED: &str = "|FAILED|0:01|1:0";

fn restart(service: &Service, run: &str, parent: &str) {
    let request = serde_json::from_value(json!({"restart_from":{"run_id":run}})).unwrap();
    service
        .retry(parent, request, NOW, &AtomicBool::new(false))
        .unwrap();
}

#[test]
fn an_edit_of_the_ssh_settings_leaves_ended_runs_open_to_later_work() {
    let (d, service, first) = running_diagnostic();
    let root = d.f.root.path().to_owned();
    fail_diagnostic(&d);
    let run = root.join("project/runs/diagnostic");
    let status =
        json!({"project":"demo","run_id":"diagnostic","attempt_id":"attempt-001","state":"FAILED"});
    write(&run.join("status.json"), &status);
    write(&run.join("attempts/attempt-001/status.json"), &status);
    service.seed_lifecycle(
        &d.slot("diagnostic"),
        json!({"phase":"METRICS_DRAINED","state":"FAILED"}),
    );
    fs::write(
        root.join("ssh-config"),
        "Host fake-gateway\n  HostName moved.example\n",
    )
    .unwrap();

    // attach-eval opens the Attempt and stores its scores.
    fs::write(root.join("mode"), "capture-exec").unwrap();
    let evaluation = SlurmExecRequest {
        executor: d.f.profile.target.backend_id.clone(),
        project: Some("demo".into()),
        mount_runs: vec![(String::new(), "demo/diagnostic".into())],
        command: Vec::new(),
        script: Some("pass".into()),
        max_time_seconds: 60,
        env: BTreeMap::from([
            ("ML_EXP_ATTACH_EVAL_RUN".into(), "diagnostic".into()),
            ("ML_EXP_ATTACH_EVAL_ATTEMPT".into(), "attempt-001".into()),
            ("ML_EXP_ATTACH_EVAL_ARGV_JSON".into(), "[]".into()),
        ]),
        code_source_id: None,
    };
    service
        .run_ephemeral_exec(evaluation, &AtomicBool::new(false))
        .unwrap();
    fs::write(root.join("mode"), "ledger").unwrap();
    service
        .derived_journal("demo", "diagnostic", "attempt-001")
        .unwrap();

    let changes = crate::runs::continuation::ContinueRequest {
        new_run_id: Some("resumed".into()),
        ..Default::default()
    };
    let resumed = service
        .continue_run("demo", "diagnostic", changes, NOW)
        .unwrap();
    assert_eq!(resumed["run_id"], "resumed");

    restart(&service, "diagnostic", &first);
    let second = prepare(&d, &service, "diagnostic", "attempt-002", 31);
    send(&d, &service, &second, 31, FAILED);
    assert_eq!(d.sbatch_calls(), 2);
}

#[test]
fn a_retry_reads_the_state_of_the_last_attempt_that_ran() {
    let (d, service, first) = running_diagnostic();
    let state = |run: &str, attempt: &str| {
        format!(
            "{}/demo/{run}/attempts/{attempt}/state",
            d.f.profile.run_root
        )
    };
    assert!(!environment(&d.slot("diagnostic")).contains_key("RESUME_STATE_DIR"));
    register(&d, &d.slot("diagnostic"));
    fail_diagnostic(&d);
    restart(&service, "diagnostic", &first);
    let second = prepare(&d, &service, "diagnostic", "attempt-002", 31);
    assert_eq!(
        environment(&second)["RESUME_STATE_DIR"],
        state("diagnostic", "attempt-001")
    );
    // It is cancelled in the queue, so its own directory stays empty.
    send(&d, &service, &second, 31, "|CANCELLED|0:00|0:0");
    restart(&service, "diagnostic", action(&second));
    let third = prepare(&d, &service, "diagnostic", "attempt-003", 32);
    assert_eq!(
        environment(&third)["RESUME_STATE_DIR"],
        state("diagnostic", "attempt-001")
    );
    send(&d, &service, &third, 32, FAILED);

    // A fork reads the older Run until it has progress of its own.
    let mut fork = creation_request(&d.f);
    fork.run_id = "fork".into();
    fork.resume_state_from = Some(native::creation::StateSource {
        project: None,
        run_id: "diagnostic".into(),
        attempt_id: "attempt-001".into(),
    });
    service.create_run("demo", fork, NOW).unwrap();
    let first = prepare(&d, &service, "fork", "attempt-001", 33);
    send(&d, &service, &first, 33, "|CANCELLED|0:00|0:0");
    restart(&service, "fork", action(&first));
    let second = prepare(&d, &service, "fork", "attempt-002", 34);
    assert_eq!(
        environment(&second)["RESUME_STATE_DIR"],
        state("diagnostic", "attempt-001")
    );
    send(&d, &service, &second, 34, FAILED);
    register(&d, &second);
    restart(&service, "fork", action(&second));
    let third = prepare(&d, &service, "fork", "attempt-003", 35);
    assert_eq!(
        environment(&third)["RESUME_STATE_DIR"],
        state("fork", "attempt-002")
    );
}

/// A Run that starts from a checkpoint of `diagnostic`.
fn resuming(d: &Delivering, checkpoint: &Value) -> native::creation::Request {
    let mut request = creation_request(&d.f);
    request.run_id = "resuming".into();
    request.resume_from = Some(ml_exp_core::checkpoints::Reference {
        run_id: "diagnostic".into(),
        attempt_id: "attempt-001".into(),
        checkpoint_id: checkpoint["checkpoint_id"].as_str().unwrap().into(),
    });
    request
}

#[test]
fn a_retry_from_the_start_keeps_the_checkpoint_the_run_was_created_with() {
    let (d, service, _) = running_diagnostic();
    let checkpoint = register(&d, &d.slot("diagnostic"));
    service
        .create_run("demo", resuming(&d, &checkpoint), NOW)
        .unwrap();
    let first = prepare(&d, &service, "resuming", "attempt-001", 31);
    send(&d, &service, &first, 31, FAILED);
    restart(&service, "resuming", action(&first));
    let second = prepare(&d, &service, "resuming", "attempt-002", 32);
    let (before, after) = (environment(&first), environment(&second));
    assert_eq!(after["RESUME_STEP"], "4");
    for name in ["RESUME_DIR", "RESUME_CHECKPOINT_ID"] {
        assert_eq!(after[name], before[name]);
    }
    send(&d, &service, &second, 32, FAILED);
}

#[test]
fn a_repeated_creation_is_found_after_its_source_checkpoint_was_archived() {
    use ml_exp_core::checkpoints::{self, archive};
    let (d, service, _) = running_diagnostic();
    d.workers.archives.store(true, Ordering::SeqCst);
    let checkpoint = register(&d, &d.slot("diagnostic"));
    let request = resuming(&d, &checkpoint);
    let created = service.create_run("demo", request.clone(), NOW).unwrap();
    let (source, _) = checkpoints::validate_document(&checkpoint, None, None).unwrap();
    let receipt =
        archive::Receipt::new(&checkpoint, NOW, vec![archive::crc64(b"weights")]).unwrap();
    crate::checkpoints::Store::open_existing(&d.f.settings.registry_root)
        .unwrap()
        .record_archive(&source, &receipt)
        .unwrap();
    let repeated = service.create_run("demo", request, NOW).unwrap();
    assert_eq!(repeated["reused"], true);
    assert_eq!(repeated["run_sha256"], created["run_sha256"]);
}

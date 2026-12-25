//! Jobs that read what an ended Attempt left: an evaluation and a collector.
use super::*;

/// The scores of `attach-eval --attempt` go to the Attempt that it names.
#[test]
fn an_evaluation_mounts_the_attempt_that_gets_its_scores() {
    let f = Fixture::new(Kind::Pai);
    let service = f.open();
    let flag = AtomicBool::new(false);
    let (first, execution) = f.ready(&service, "train");
    f.execute(&service, &first).unwrap();
    f.provider.world().terminal = true;
    service
        .retry(&first, retry_request("train"), T_RECONCILE, &flag)
        .unwrap();
    f.prepare(&service, "train");
    let start = |env: Value| {
        let request = json!({"executor":f.executor,"project":"demo","mount_runs":[["", "train"]],
            "script":"#","env":env});
        service.start_ephemeral_exec(serde_json::from_value(request).unwrap(), T_EXECUTE, &flag)
    };
    let evaluate = |attempt: &str| {
        start(
            json!({"ML_EXP_ATTACH_EVAL_ARGV_JSON":"[]","ML_EXP_ATTACH_EVAL_RUN":"train",
            "ML_EXP_ATTACH_EVAL_ATTEMPT":attempt}),
        )
    };
    let state = |started: cloud::Result<Value>| started.unwrap()["mounted_runs"]["train"].clone();
    for attempt in ["attempt-001", "attempt-002"] {
        let mounted = state(evaluate(attempt));
        let end = format!("/demo/train/{attempt}/state");
        assert!(mounted.as_str().unwrap().ends_with(&end), "{mounted}");
    }
    assert_eq!(state(start(json!({}))), state(evaluate("attempt-002")));
    assert_eq!(
        evaluate("attempt-003").unwrap_err().code,
        "CLOUD_SUBMISSION_NOT_FOUND"
    );

    let request = canonical::digest(&json!([
        "native-state-purge.v1",
        "demo",
        "train",
        "attempt-001"
    ]))
    .unwrap();
    let plan = ml_exp_core::maintenance::Plan {
        contract: "native-storage-maintenance.v1".into(),
        config: execution.package().unwrap().config,
        selection: ml_exp_core::maintenance::Selection::State,
        request_id: request[..32].into(),
    };
    let slot = native::attempt_slot("demo", "train", "attempt-001").unwrap();
    private(
        &f.settings
            .registry_root
            .join("cloud-submissions/slots")
            .join(format!("{slot}.json.state-purge.json")),
        &json!({"contract":"native-state-purge.v1","plan":plan,"trigger":"automatic",
            "eligible_at":T_RECONCILE,"submitted_at":T_RECONCILE}),
    );
    assert_eq!(
        evaluate("attempt-001").unwrap_err().code,
        "STATE_SOURCE_PURGED"
    );
}

/// The reply says whether the Run has ended, whether it left an exit receipt, and where the
/// files are. Asking again starts no second collector.
#[test]
fn a_collection_says_how_the_run_ended() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let (action, execution) = c.f.ready(&service, "train");
    c.f.execute(&service, &action).unwrap();
    let CopyFixture { f, provider, .. } = c;
    let g = MetricGap {
        f,
        oss: Arc::default(),
        origin: String::new(),
        service: Arc::into_inner(service).unwrap(),
        action,
        package: execution.package().unwrap(),
        metrics: metric_gap::training_metrics(),
    };
    let collect = || {
        g.service
            .collect_artifacts(&g.action, T_RECONCILE, &AtomicBool::new(false))
            .unwrap()
    };
    g.receive(&g.packet(1, None, (0, PAGE, PAGE + 9000), false));
    // The Run may still write its receipt and publish its results.
    let running = collect();
    assert_eq!(running["status"], "COLLECTING");
    assert_eq!(running["run_ended"], false);
    assert_eq!(running["exit_receipt"], Value::Null);
    assert_eq!(running["executor"], g.f.executor);
    let outputs = running["output_path"].as_str().unwrap();
    assert!(
        outputs.ends_with("/demo/train/attempt-001/outputs"),
        "{outputs}"
    );

    for row in &mut provider.world().rows {
        row["Status"] = json!("Failed");
    }
    g.f.reconcile(&g.service, &g.action);
    let killed = collect();
    assert_eq!(killed["run_ended"], true);
    assert_eq!(killed["exit_receipt"], false);
    assert_eq!(
        killed["synchronization"]["job"]["observation"]["state"],
        "FAILED"
    );
    assert_eq!(provider.creates(), 2);
}

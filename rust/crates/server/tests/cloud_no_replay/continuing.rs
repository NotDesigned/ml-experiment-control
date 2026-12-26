//! What a continuation of an ended Run starts from, and how large it is.
use super::*;
use ml_exp_core::{checkpoints::archive::Receipt, maintenance};

/// A Run with a prepared first Attempt that the provider knows.
fn prepared(f: &Fixture, service: &Service, request: CreateRun) -> String {
    let run = request.run_id.clone();
    service.create_run("demo", request, T_CREATE).unwrap();
    next(f, service, &run, "attempt-001")
}
fn next(f: &Fixture, service: &Service, run: &str, attempt: &str) -> String {
    let view = f.prepare(service, run);
    f.provider.bind(&f.saved(run, attempt).job);
    view["submission_id"].as_str().unwrap().to_owned()
}
/// Send the job and let it fail.
fn ended(f: &Fixture, service: &Service, action: &str) {
    f.provider.world().terminal = false;
    f.execute(service, action).unwrap();
    f.provider.world().terminal = true;
    seen(service, action);
}
fn seen(service: &Service, action: &str) {
    service
        .refresh(action, T_RECONCILE, &AtomicBool::new(false))
        .unwrap();
}

/// A checkpoint of one step, with a verified copy when `copied`.
fn register(f: &Fixture, execution: &Execution, step: u64, copied: bool, at: &str) -> String {
    let context = execution.package().unwrap().checkpoint_context.unwrap();
    let store = ml_exp_server::checkpoints::Store::open(&f.settings.registry_root).unwrap();
    let path = format!("checkpoints/step-{step}/state.pt");
    let ready =
        json!({"step":step,"files":[{"path":path,"bytes":17,"sha256":format!("{step:064}")}]});
    let document = store.register(&context, &ready, at).unwrap();
    if copied {
        let receipt = Receipt::new(&document, at, vec![17]).unwrap();
        store.record_archive(&context, &receipt).unwrap();
    }
    document["checkpoint_id"].as_str().unwrap().to_owned()
}

/// The record of a finished purge of the first Attempt's `state/`.
fn purged(f: &Fixture, execution: &Execution) {
    let run = &execution.binding.run_id;
    let scope = json!(["native-state-purge.v1", "demo", run, "attempt-001"]);
    let plan = maintenance::Plan {
        contract: "native-storage-maintenance.v1".into(),
        config: execution.package().unwrap().config,
        selection: maintenance::Selection::State,
        request_id: canonical::digest(&scope).unwrap()[..32].into(),
    };
    let slot = native::attempt_slot("demo", run, "attempt-001").unwrap();
    private(
        &slots(f).join(format!("{slot}.json.state-purge.json")),
        &json!({"contract":"native-state-purge.v1","plan":plan,"trigger":"automatic",
            "eligible_at":T_RECONCILE,"submitted_at":T_RECONCILE,"completed_at":T_RECONCILE,
            "receipt":plan.receipt().unwrap()}),
    );
}
fn slots(f: &Fixture) -> std::path::PathBuf {
    f.settings.registry_root.join("cloud-submissions/slots")
}

fn app(f: &Fixture, service: &Arc<Service>) -> axum::Router {
    routing_app(f, routing_api(f, None, Some(service.clone())))
}
/// `ml-exp resume`, `rescale` and `retry --gpus`, as the client asks for them.
fn continued(app: &axum::Router, run: &str, body: Value) -> (u16, Value) {
    let path = format!("/api/runs/demo/{run}/continue-run");
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(routed(app, "POST", &path, &body.to_string()))
}
fn request(f: &Fixture, run: &str) -> Value {
    let bytes = fs::read(f.run_directory(run).join("request.json")).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[test]
fn a_purged_run_continues_from_the_copy_of_its_checkpoint() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let app = app(&f, &service);
    let (action, execution) = f.ready(&service, "train");
    let copied = register(&f, &execution, 10, true, T_CREATE);
    let original = register(&f, &execution, 20, false, T_CREATE);
    ended(&f, &service, &action);
    let (status, reply) = continued(&app, "train", json!({"new_run_id":"before"}));
    assert_eq!(status, 200, "{reply}");
    let before = request(&f, "before");
    assert_eq!(before["resume_from"]["checkpoint_id"], original.as_str());
    assert_eq!(before["resume_state_from"]["attempt_id"], "attempt-001");

    purged(&f, &execution);
    let (status, reply) = continued(&app, "train", json!({"new_run_id":"after"}));
    assert_eq!(status, 200, "{reply}");
    let after = request(&f, "after");
    assert_eq!(after["resume_from"]["checkpoint_id"], copied.as_str());
    assert_eq!(after["resume_state_from"], Value::Null);
    // Step 20 went with the purge, so a job could only fail to restore it.
    let lost = json!({"new_run_id":"lost","checkpoint_id":original});
    let (status, reply) = continued(&app, "train", lost);
    assert_eq!(
        (status, &reply["code"]),
        (422, &json!("STATE_SOURCE_PURGED"))
    );
}

#[test]
fn an_attempt_without_a_checkpoint_does_not_hide_the_ones_before_it() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let app = app(&f, &service);
    let (first, execution) = f.ready(&service, "train");
    let id = register(&f, &execution, 7, false, T_CREATE);
    ended(&f, &service, &first);
    let flag = AtomicBool::new(false);
    service
        .retry(&first, retry_request("train"), T_RECONCILE, &flag)
        .unwrap();
    let second = next(&f, &service, "train", "attempt-002");
    ended(&f, &service, &second);
    let source = json!({"run_id":"train","attempt_id":"attempt-001","checkpoint_id":id});
    let (status, reply) = continued(&app, "train", json!({"new_run_id":"next"}));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(request(&f, "next")["resume_from"], source);

    // This one ends before any checkpoint of its own, so it hands on the one it got.
    let mut child = f.run_request("child");
    child.resume_from = Some(serde_json::from_value(source.clone()).unwrap());
    let action = prepared(&f, &service, child);
    ended(&f, &service, &action);
    let (status, reply) = continued(&app, "child", json!({"new_run_id":"later"}));
    assert_eq!(status, 200, "{reply}");
    assert_eq!(request(&f, "later")["resume_from"], source);
}

#[test]
fn a_purged_run_without_checkpoints_hands_on_the_copy_that_it_started_from() {
    let f = Fixture::new(Kind::Pai);
    // Only a server with an object store restores a copy.
    let service = Arc::new(MetricGap::open_with(&f, "http://127.0.0.1:9"));
    let app = app(&f, &service);
    let (_, execution) = f.ready(&service, "train");
    let id = register(&f, &execution, 7, true, T_CREATE);
    let source = json!({"run_id":"train","attempt_id":"attempt-001","checkpoint_id":id});
    let mut child = f.run_request("child");
    child.resume_from = Some(serde_json::from_value(source.clone()).unwrap());
    let action = prepared(&f, &service, child);
    ended(&f, &service, &action);
    purged(&f, &f.saved("child", "attempt-001"));
    let (status, reply) = continued(&app, "child", json!({"new_run_id":"last"}));
    assert_eq!(status, 200, "{reply}");
    let last = request(&f, "last");
    assert_eq!(last["resume_from"], source);
    assert_eq!(last["resume_state_from"], Value::Null);
}

#[test]
fn a_repeated_command_finds_its_run_after_the_state_was_purged() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let app = app(&f, &service);
    let (action, execution) = f.ready(&service, "train");
    register(&f, &execution, 10, true, T_CREATE);
    ended(&f, &service, &action);
    let (status, first) = continued(&app, "train", json!({}));
    assert_eq!(status, 200, "{first}");
    purged(&f, &execution);
    let (status, again) = continued(&app, "train", json!({}));
    assert_eq!(status, 200, "{again}");
    assert_eq!(again["run_id"], first["run_id"]);
    assert_eq!(again["reused"], true);
}

#[test]
fn another_executor_refuses_to_start_trained_work_from_step_zero() {
    let mut g = MetricGap::new();
    let mut config: Value = serde_json::from_slice(&g.f.config).unwrap();
    let mut other = config["backends"][0].clone();
    other["executor"] = json!("pai-other");
    config["backends"].as_array_mut().unwrap().push(other);
    g.f.config = serde_json::to_vec(&config).unwrap();
    let service = Arc::new(g.f.open());
    let app = app(&g.f, &service);
    g.f.provider.world().terminal = true;
    seen(&service, &g.action);
    let moved = |run: &str| {
        let body = json!({"new_run_id":run,"executor":"pai-other"});
        continued(&app, "train", body)
    };
    // Its job never started, so there is nothing to lose.
    let (status, reply) = moved("fresh");
    assert_eq!(status, 200, "{reply}");
    g.receive(&g.packet(1, None, (0, PAGE, PAGE + 9000), false));
    let (status, reply) = moved("lost");
    assert_eq!(
        (status, &reply["code"]),
        (422, &json!("NO_CHECKPOINT_TO_CONTINUE"))
    );
    assert!(!g.f.run_directory("lost").exists());
    // The same executor still reads `state/`.
    let (status, reply) = continued(&app, "train", json!({"new_run_id":"same"}));
    assert_eq!(status, 200, "{reply}");
}

#[test]
fn another_gpu_count_keeps_what_the_run_asked_for_each_gpu() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let app = app(&f, &service);
    let mut asked = f.run_request("train");
    asked.resources.cpus = 48;
    asked.resources.memory_gb = Some(300);
    let action = prepared(&f, &service, asked);
    ended(&f, &service, &action);
    // The executor allows 200 CPUs and 1600 GB.
    for (gpus, cpus, memory) in [(1, 48, 300), (4, 192, 1200), (8, 200, 1600)] {
        let run = format!("with-{gpus}");
        let body = json!({"new_run_id":run,"gpus":gpus});
        let (status, reply) = continued(&app, "train", body);
        assert_eq!(status, 200, "{reply}");
        let resources = &request(&f, &run)["resources"];
        assert_eq!(resources["gpus"], gpus);
        assert_eq!(resources["cpus"], cpus);
        assert_eq!(resources["memory_gb"], memory);
    }
}

#[test]
fn an_override_that_an_inline_script_never_reads_creates_no_run() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let app = app(&f, &service);
    let mut inline = f.run_request("train");
    inline.command = vec!["bash".into(), "-lc".into(), "python train.py lr=1".into()];
    let action = prepared(&f, &service, inline);
    ended(&f, &service, &action);
    let body = json!({"new_run_id":"next","overrides":["lr=2"]});
    let (status, reply) = continued(&app, "train", body);
    assert_eq!((status, &reply["code"]), (422, &json!("OVERRIDE_NOT_READ")));
    assert!(!f.run_directory("next").exists());
}

/// `--target-gpus` stops a healthy job, so a larger one must be able to follow it.
#[test]
fn a_running_job_grows_in_proportion_and_never_past_its_executor() {
    const NOW: &str = "2026-10-29T00:10:00Z";
    for (target, grows) in [(4, true), (16, false)] {
        let c = CopyFixture::new(Kind::Pai, 1);
        let service = c.open();
        let mut asked = c.f.run_request("train");
        asked.target_gpus = Some(target);
        let action = prepared(&c.f, &service, asked);
        c.f.execute(&service, &action).unwrap();
        let execution = c.f.saved("train", "attempt-001");
        register(&c.f, &execution, 7, false, NOW);
        private(
            &slots(&c.f).join(format!("capacity-{}.json", c.f.executor)),
            &json!({"data":{"queue_summary":{"max_single_node_free_gpus":16}}}),
        );
        for _ in 0..2 {
            service
                .maybe_auto_upscale_running_gpus(&action, NOW, &AtomicBool::new(false))
                .unwrap();
        }
        if !grows {
            assert_eq!(c.provider.world().rows[0]["Status"], "Running");
            assert_eq!(c.provider.creates(), 1);
            continue;
        }
        assert_eq!(c.provider.world().rows[0]["Status"], "Stopped");
        assert_eq!(c.provider.creates(), 2);
        let runs = fs::read_dir(c.f.run_directory("train").parent().unwrap()).unwrap();
        let names = runs.map(|run| run.unwrap().file_name().into_string().unwrap());
        let larger = names
            .filter(|run| run.starts_with("train-c"))
            .collect::<Vec<_>>();
        assert_eq!(larger.len(), 1, "{larger:?}");
        let resources = &request(&c.f, &larger[0])["resources"];
        assert_eq!(resources["gpus"], 4);
        assert_eq!(resources["cpus"], 32);
        assert_eq!(resources["memory_gb"], 256);
    }
}

/// A job can wait for a machine longer than the purge of the Attempt before it.
#[test]
fn state_stays_while_the_next_attempt_that_reads_it_has_not_ended() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let (first, execution) = c.f.ready(&service, "train");
    register(&c.f, &execution, 7, false, T_CREATE);
    c.f.execute(&service, &first).unwrap();
    c.provider.set_state("CANCELLED");
    seen(&service, &first);
    let flag = AtomicBool::new(false);
    service
        .retry(&first, retry_request("train"), T_RECONCILE, &flag)
        .unwrap();
    let second = next(&c.f, &service, "train", "attempt-002");
    c.f.execute(&service, &second).unwrap();
    let discard = || {
        let mode = cloud::service::PurgeMode::Discard;
        service
            .purge_state_mode("demo", "train", "attempt-001", mode, T_RECONCILE)
            .unwrap()
    };
    let kept = discard();
    assert_eq!(kept["blocked_by"], json!(["MOUNTED_BY_ACTIVE_RUN"]));
    assert_eq!(kept["active_dependents"], json!(["demo/train/attempt-002"]));
    // `ml-exp purge` offers only what this list leaves free.
    let listed = service.storage_inventory(Some("demo"), true).unwrap();
    let rows = listed["attempts"].as_array().unwrap();
    let earlier = rows.iter().find(|row| row["attempt_id"] == "attempt-001");
    assert_eq!(
        earlier.unwrap()["active_dependents"],
        kept["active_dependents"]
    );
    assert_eq!(c.provider.creates(), 2);
    c.provider.set_state("CANCELLED");
    seen(&service, &second);
    assert_eq!(discard()["status"], "PURGING");
}

#[test]
fn a_request_that_can_never_be_met_is_refused_while_the_job_still_runs() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let app = app(&f, &service);
    f.ready(&service, "train");
    for (size, value) in [
        ("gpus", 4000),
        ("cpus", 4000),
        ("memory_gb", 40_000),
        ("walltime_seconds", 3_000_000),
    ] {
        let mut body = json!({"new_run_id":"next"});
        body[size] = json!(value);
        let too_large = continued(&app, "train", body);
        assert_eq!(too_large.0, 422, "{size}: {}", too_large.1);
    }
    let (status, reply) = continued(&app, "train", json!({"new_run_id":"next"}));
    assert_eq!(
        (status, &reply["code"]),
        (409, &json!("ATTEMPT_NOT_TERMINAL"))
    );
    assert!(!f.run_directory("next").exists());
}

#[test]
fn malformed_capacity_cache_preserves_evidence_failure_semantics() {
    let f = Fixture::new(Kind::Pai);
    let service = f.open();
    let path = slots(&f).join(format!("capacity-{}.json", f.executor));
    let base = json!({
        "executor_id": f.executor,
        "status": "OBSERVED",
        "data": {"resources": {}},
        "observed_at": Some(T_CREATE),
        "checked_at": Some(T_CREATE),
        "diagnostic": Value::Null,
        "admission_guaranteed": false,
    });
    for (label, cache) in [
        ("foreign executor", {
            let mut value = base.clone();
            value["executor_id"] = json!("other-executor");
            value
        }),
        ("unknown field", {
            let mut value = base.clone();
            value["unexpected"] = json!("synthetic");
            value
        }),
        ("damaged field", {
            let mut value = base.clone();
            value["admission_guaranteed"] = json!("yes");
            value
        }),
    ] {
        private(&path, &cache);
        let error = service
            .capacity(f.executor, false, T_RECONCILE)
            .expect_err(label);
        assert_eq!(error.code, "CLOUD_EVIDENCE_INVALID", "{label}");
    }
}

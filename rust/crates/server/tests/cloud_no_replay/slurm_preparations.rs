//! Deleted Runs and Slurm preparations.
use super::*;

/// A Run route that cannot read the manifest stops there. It used to be possible
/// to reach the next backend by treating such a failure as "not mine".
#[tokio::test]
async fn a_run_that_cannot_be_read_or_is_deleted_has_no_owner() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let cloud_service = Arc::new(f.open());
        f.ready(&cloud_service, "cloud-run");
        let (slurm, _, ssh_calls) = slurm_side(&f);
        let api = routing_api(&f, Some(Arc::new(slurm)), Some(cloud_service));
        let app = routing_app(&f, api.clone());
        assert_eq!(
            refusal(api.action_owner("action-1111111111111111")).0,
            404,
            "an unknown Action keeps the reading service's own answer"
        );
        // Nobody created this Run, so Slurm's own admission gets to refuse it.
        assert!(matches!(
            api.run_owner("demo", "absent"),
            Ok(Owner::Slurm(_))
        ));

        let manifest = f.run_directory("cloud-run").join("manifest.json");
        let original = fs::read(&manifest).unwrap();
        fs::write(&manifest, b"{").unwrap();
        let unreadable = (409, "EXPERIMENT_DISCOVERY_UNAVAILABLE");
        assert_eq!(refusal(api.run_owner("demo", "cloud-run")), unreadable);
        let (status, body) = routed(
            &app,
            "POST",
            "/api/runs/demo/cloud-run/submissions",
            r#"{"max_gpu_hours":1}"#,
        )
        .await;
        assert_eq!((status, body["code"].as_str()), (409, Some(unreadable.1)));
        fs::write(&manifest, &original).unwrap();
        assert!(matches!(
            api.run_owner("demo", "cloud-run"),
            Ok(Owner::Cloud(_))
        ));

        let fence = RunFence::new(&f.settings.registry_root);
        for run in ["cloud-run", "train"] {
            fence
                .mark("demo", run, &serde_json::Map::new(), T_EXECUTE)
                .unwrap();
            assert_eq!(
                refusal(api.run_owner("demo", run)),
                (409, "EXPERIMENT_EVIDENCE_UNAVAILABLE")
            );
        }
        assert!(f.provider.calls().is_empty());
        assert!(!ssh_calls.exists());
    }
}

/// The order the docs give: bytes first, then the Run. Retiring removes nothing and
/// says so, and it is the end of the line for new plans.
#[test]
fn a_run_retires_after_its_bytes_and_takes_no_later_plan() {
    let c = CopyFixture::new(Kind::Pai, 1);
    let service = c.open();
    let (action, _) = c.f.ready(&service, "train");
    c.f.execute(&service, &action).unwrap();
    c.provider.world().rows[0]["Status"] = json!("Failed");
    let plan = |request: &str| {
        service.maintenance_plan(
            &action,
            ml_exp_core::maintenance::Selection::Outputs,
            request.into(),
            T_RECONCILE,
        )
    };
    let outputs = plan(REQUEST_A).unwrap();
    service.maintenance_execute(&action, &outputs).unwrap();

    administration::Service::initialize(&c.f.settings).unwrap();
    let admin =
        administration::Service::open(c.f.settings.clone(), None, Some(service.clone())).unwrap();
    assert!(
        admin
            .retire("demo", "train", "RETIRE demo/train", T_RECONCILE)
            .is_err()
    );
    let fence = RunFence::new(&c.f.settings.registry_root);
    assert!(!fence.is_deleted("demo", "train").unwrap());
    let retired = admin
        .retire("demo", "train", "DELETE demo/train", T_RECONCILE)
        .unwrap();
    assert_eq!(retired["status"], "RETIRED");
    assert_eq!(retired["payloads_removed"], false);
    assert!(fence.is_deleted("demo", "train").unwrap());
    assert!(plan(REQUEST_B).is_err());
}

#[test]
fn administration_stops_when_it_cannot_tell_who_owns_an_action() {
    let f = Fixture::new(Kind::Pai);
    let cloud_service = Arc::new(f.open());
    let (slurm, _, ssh_calls) = slurm_side(&f);
    administration::Service::initialize(&f.settings).unwrap();
    let service = administration::Service::open(
        f.settings.clone(),
        Some(Arc::new(slurm)),
        Some(cloud_service),
    )
    .unwrap();
    let error = service
        .prepare(
            "action-1111111111111111",
            administration::Request {
                request_id: REQUEST_A.into(),
                selection: administration::Choice::Outputs,
            },
            T_EXECUTE,
        )
        .unwrap_err();
    assert_eq!(error.code, "ADMINISTRATION_BLOCKED");
    assert!(f.provider.calls().is_empty());
    assert!(!ssh_calls.exists());
}

#[test]
fn a_lost_reply_keeps_one_create_through_the_one_dispatch() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        f.provider.world().lose_create_reply = true;
        let service = Arc::new(f.open());
        let (action, _) = f.ready(&service, "train");
        let apply = |operation| {
            let transition = f.transition();
            runs::apply(
                Owner::Cloud(service.clone()),
                &action,
                operation,
                slurm_service::Context {
                    now: T_EXECUTE,
                    expires: GATE_EXPIRES,
                    transition_id: &transition,
                },
            )
        };
        let execute = || Operation::Execute {
            confirmation: format!("EXECUTE {action}"),
            reason: "owned fixture".into(),
        };
        let view = apply(execute()).unwrap();
        assert_eq!(view["status"], "RECONCILE_REQUIRED");
        assert_eq!(f.provider.creates(), 1);
        assert!(apply(execute()).is_err());
        assert_eq!(
            apply(Operation::Reconcile).unwrap()["status"],
            "RECONCILE_REQUIRED"
        );
        assert_eq!(f.provider.creates(), 1);
        f.provider.world().exists = true;
        assert_eq!(apply(Operation::Reconcile).unwrap()["status"], "VERIFIED");
        assert_eq!(f.provider.creates(), 1);
    }
}

#[test]
fn sync_and_direct_download_stay_unsupported_in_the_slurm_arm() {
    let f = Fixture::new(Kind::Pai);
    let (slurm, action, ssh_calls) = slurm_side(&f);
    let slurm = Arc::new(slurm);
    let transition = f.transition();
    let answer = |operation| {
        let error = runs::apply(
            Owner::Slurm(slurm.clone()),
            &action,
            operation,
            open_gate(&transition),
        )
        .unwrap_err();
        (error.status, error.code)
    };
    assert_eq!(
        answer(Operation::DownloadTicket(0)),
        (422, "DIRECT_DOWNLOAD_UNAVAILABLE")
    );
    assert_eq!(
        answer(Operation::Sync(ml_exp_core::cloud::exchange::Sync {
            request_id: REQUEST_A.into(),
            confirmation: format!("SYNC {action}"),
        })),
        (501, "CLOUD_SYNC_NOT_CONFIGURED")
    );
    assert!(!ssh_calls.exists());
}

/// A preparation for a Slurm Run: the cloud service keeps its state and Slurm
/// creates and prepares the Run. Nothing here may reach SSH or the provider.
pub(super) fn slurm_preparation(runtime_id: &str, request_id: &str, run: &str) -> Value {
    json!({"request_id":request_id,"runtime":null,"approval":{"max_gpu_hours":1.0,"reason":"owned test"},
        "run":{"run_id":run,"runtime_id":runtime_id,"executor":"slurm-test",
            "command":["python","-u","/workspace/train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":16},
            "walltime_seconds":300,"seed":42,"parameters":{"lr":0.001},
            "metrics_schema":{"definitions":{"val_loss":{"unit":"nats/token","required":true}}},
            "evaluation":{"tokenizer":"fixture-v1","variant_id":"v1","D_FT":0}}})
}

pub(super) fn preparation_request(value: Value) -> ml_exp_core::preparation::Request {
    serde_json::from_value(value).unwrap()
}

pub(super) struct SlurmPreparation {
    pub(super) cloud: Arc<Service>,
    pub(super) slurm: Arc<slurm_service::Service>,
    pub(super) runtime_id: String,
    pub(super) ssh_calls: std::path::PathBuf,
}

pub(super) fn slurm_preparation_side(f: &Fixture, creation: bool) -> SlurmPreparation {
    let cloud = Arc::new(f.open());
    let (target, runtime, profile) = slurm_parts(f);
    let runtime_id = runtime.runtime_id.clone();
    let (slurm, ssh_calls) = slurm_open(f, target, runtime, profile);
    SlurmPreparation {
        cloud,
        slurm: Arc::new(slurm.with_run_creation(creation).unwrap()),
        runtime_id,
        ssh_calls,
    }
}

pub(super) const PREPARATIONS: &str = "/api/projects/demo/experiment-preparations";

pub(super) async fn prepared_over_http(
    app: &axum::Router,
    request: &Value,
) -> (String, String, String) {
    let (status, prepared) = routed(app, "POST", PREPARATIONS, &request.to_string()).await;
    assert_eq!(status, 200, "{prepared}");
    assert_eq!(prepared["status"], "PREPARED");
    let id = prepared["preparation_id"].as_str().unwrap().to_owned();
    let path = format!("{PREPARATIONS}/{id}");
    let body = json!({"confirmation":format!("PREPARE {id}")}).to_string();
    (path.clone(), format!("{path}/continue"), body)
}

#[tokio::test]
async fn slurm_status_finds_the_exact_preparation_in_shared_slots_before_run_creation() {
    use ml_exp_client::{
        observation::Selection,
        status::{Step, begin},
    };
    use ml_exp_core::diagnostic::HttpFailure;

    let f = Fixture::new(Kind::Pai);
    let side = slurm_preparation_side(&f, true);
    let app = routing_app(&f, routing_api(&f, Some(side.slurm.clone()), None));
    let run = "pending";
    let request = preparation_request(slurm_preparation(&side.runtime_id, REQUEST_A, run));
    let foreign = request.id("other").unwrap();
    let slot = f
        .settings
        .registry_root
        .join("submissions/slots")
        .join(format!("{foreign}.setup.json"));
    let stored = json!({"project":"other","request":request,"started":true,"submission":null});
    ml_exp_io::write_atomic(&slot, &serde_json::to_vec(&stored).unwrap(), true).unwrap();
    assert!(side.slurm.experiment_status("demo", &foreign).is_err());
    assert!(
        side.slurm
            .experiment_for_run("demo", run)
            .unwrap()
            .is_none()
    );
    let expected = side.slurm.experiment_prepare("demo", request).unwrap();

    let selection = Selection {
        project: Some("demo"),
        run: Some(run),
        attempt: None,
    };
    let health = json!({"capabilities":["native-experiment-preparations.v1"]});
    let Step::Read(first) = begin("", &health, None, selection, true).unwrap() else {
        panic!("expected a Run lookup");
    };
    let (status, body) = routed(&app, "GET", first.path(), "").await;
    assert_eq!(status, 404);
    assert_eq!(body["code"], "EXPERIMENT_NOT_FOUND");
    let failure = HttpFailure::from_response(
        status,
        body["code"].as_str(),
        None,
        body.to_string().as_bytes(),
        "",
        0,
    );
    let Step::Read(discover) = first
        .accept(Err(ml_exp_client::Error::Http(Box::new(failure))))
        .unwrap()
    else {
        panic!("expected preparation discovery");
    };
    let (status, prep) = routed(&app, "GET", discover.path(), "").await;
    assert_eq!(status, 200, "{prep}");
    let Step::Complete(result) = discover.accept(Ok(prep)).unwrap() else {
        panic!("unexpected additional read");
    };
    assert_eq!(result["project"], "demo");
    assert_eq!(result["run_id"], run);
    assert!(result["attempt_id"].is_null());
    assert_eq!(result["preparation"]["status"], "PREPARED");
    assert_eq!(
        result["evidence"]["preparation"]["preparation_id"],
        expected["preparation_id"]
    );
    assert!(!f.run_directory(run).exists());
    assert!(f.provider.calls().is_empty());
    assert!(!side.ssh_calls.exists());
}

#[tokio::test]
async fn cancellation_disarms_exact_preparation_without_creating_a_run() {
    let f = Fixture::new(Kind::Pai);
    let side = slurm_preparation_side(&f, true);
    let app = routing_app(
        &f,
        routing_api(&f, Some(side.slurm.clone()), Some(side.cloud.clone())),
    );
    let request = slurm_preparation(&side.runtime_id, REQUEST_A, "cancel-before-run");
    let id = preparation_request(request.clone()).id("demo").unwrap();
    let (show, advance, body) = prepared_over_http(&app, &request).await;
    let arm = format!("{show}/auto-submit");
    let confirm = json!({"confirmation":format!("AUTO_SUBMIT {id}")}).to_string();
    assert_eq!(routed(&app, "POST", &arm, &confirm).await.0, 200);
    let path = format!("{show}/cancel");
    let wrong = json!({"confirmation":format!("CANCEL {id}"),"run_id":"other"}).to_string();
    assert_eq!(routed(&app, "POST", &path, &wrong).await.0, 422);
    assert_eq!(side.cloud.pending_auto_submit_preparations().len(), 1);
    let exact =
        json!({"confirmation":format!("CANCEL {id}"),"run_id":"cancel-before-run"}).to_string();
    for _ in 0..2 {
        let (status, doc) = routed(&app, "POST", &path, &exact).await;
        assert_eq!(status, 200, "{doc}");
        assert_eq!(doc["status"], "CANCELLED");
    }
    for (path, request) in [(&arm, &confirm), (&advance, &body)] {
        let (status, doc) = routed(&app, "POST", path, request).await;
        assert_eq!(status, 200, "{doc}");
        assert_eq!(doc["cancelled"], true);
        assert!(doc["submission"].is_null());
    }
    assert!(f.open().pending_auto_submit_preparations().is_empty());
    assert!(!f.run_directory("cancel-before-run").exists());
    assert!(f.provider.calls().is_empty());
    assert!(!side.ssh_calls.exists());
}

#[tokio::test]
async fn a_slurm_preparation_submits_through_slurm_and_repeats_from_saved_state() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let side = slurm_preparation_side(&f, true);
        let app = routing_app(
            &f,
            routing_api(&f, Some(side.slurm.clone()), Some(side.cloud.clone())),
        );
        let request = slurm_preparation(&side.runtime_id, REQUEST_A, "prepared");
        let id = preparation_request(request.clone()).id("demo").unwrap();
        let (show, advance, body) = prepared_over_http(&app, &request).await;

        let (status, ready) = routed(&app, "POST", &advance, &body).await;
        assert_eq!(status, 200, "{ready}");
        assert_eq!(ready["status"], "READY");
        assert_eq!(ready["phase"], "SUBMISSION_PREPARED");
        assert_eq!(ready["attempt_id"], "attempt-001");
        assert_eq!(ready["training_authorized"], false);
        assert_eq!(ready["scheduler_submitted"], false);
        assert_eq!(ready["submission"]["status"], "PREPARED");
        assert_eq!(ready["submission"]["reused"], false);
        assert!(f.run_directory("prepared").join("manifest.json").exists());

        let cancel = json!({"confirmation":format!("CANCEL {id}"),"run_id":"prepared"}).to_string();
        assert_eq!(
            routed(&app, "POST", &format!("{show}/cancel"), &cancel)
                .await
                .0,
            409
        );
        // Asking Slurm again would answer `reused: true`, so an identical view
        // means this one came from the saved state alone.
        let (status, repeated) = routed(&app, "POST", &advance, &body).await;
        assert_eq!(status, 200, "{repeated}");
        assert_eq!(repeated, ready);

        // The saved state never moves to a different Action, and saying so changes nothing.
        let refused = side
            .cloud
            .experiment_finish("demo", &id, json!({"submission_id":"another-action"}))
            .unwrap_err();
        assert_eq!(refused.code, "CLOUD_EVIDENCE_INVALID");
        let (status, shown) = routed(&app, "GET", &show, "").await;
        assert_eq!(status, 200, "{shown}");
        assert_eq!(shown, ready);

        assert!(f.provider.calls().is_empty());
        assert!(!side.ssh_calls.exists());
    }
}

#[test]
fn a_slurm_preparation_that_lost_its_finish_reaches_the_same_action() {
    let f = Fixture::new(Kind::Pai);
    let side = slurm_preparation_side(&f, true);
    let request = preparation_request(slurm_preparation(&side.runtime_id, REQUEST_A, "prepared"));
    let id = request.id("demo").unwrap();
    let confirmation = format!("PREPARE {id}");
    side.cloud
        .experiment_prepare("demo", request, Some(&external(&side.slurm)))
        .unwrap();
    let advance = || {
        side.cloud.experiment_continue(
            "demo",
            &id,
            &confirmation,
            Some(&external(&side.slurm)),
            open_gate(&f.transition()),
        )
    };
    let mut actions = Vec::new();
    for reused in [false, true] {
        let Continue::SubmitElsewhere { run, approval } = advance().unwrap() else {
            panic!("a Slurm Run has no submission saved yet, so Slurm is asked again");
        };
        let run_id = run.run_id.clone();
        assert_eq!(
            side.slurm.create_run("demo", *run, T_CREATE).unwrap()["reused"],
            reused
        );
        let prepared = side
            .slurm
            .prepare("demo", &run_id, approval, open_gate(&f.transition()))
            .unwrap();
        assert_eq!(prepared["reused"], reused);
        actions.push(prepared);
    }
    assert_eq!(actions[0]["submission_id"], actions[1]["submission_id"]);
    let finished = side
        .cloud
        .experiment_finish("demo", &id, actions[1].clone())
        .unwrap();
    assert_eq!(finished["status"], "READY");
    let Continue::View(repeated) = advance().unwrap() else {
        panic!("a saved submission is answered from the saved state");
    };
    assert_eq!(repeated, finished);
    assert!(f.provider.calls().is_empty());
    assert!(!side.ssh_calls.exists());
}

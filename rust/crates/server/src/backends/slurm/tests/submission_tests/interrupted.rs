//! Recovery of an interrupted claim.
use super::*;

#[test]
fn storage_lists_a_slurm_preparation_without_contacting_the_gateway() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let api = crate::api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(Arc::new(service))
        .unwrap();

    let all = crate::storage_http::inventory(&api, None, false).unwrap();
    assert_eq!(all["projects"][0]["total_attempts"], 1);
    assert_eq!(all["attempts"].as_array().unwrap().len(), 1);
    let row = &all["attempts"][0];
    assert_eq!(row["project"], "demo");
    assert_eq!(row["run_id"], "train");
    assert_eq!(row["attempt_id"], "attempt-001");
    assert_eq!(row["executor"], f.profile.target.backend_id);
    assert_eq!(row["state_storage"], "ACTIVE");
    assert!(row["state_bytes"].is_null());
    assert!(all.get("archive").is_none());
    let other = crate::storage_http::inventory(&api, Some("other"), false).unwrap();
    assert_eq!(other["attempts"], json!([]));

    // Keep every ID and JSON field identical while changing the raw digest.
    let path = f
        .root
        .path()
        .join("project/runs/train/attempts/attempt-001/attempt.json");
    let mut bytes = fs::read(&path).unwrap();
    bytes.push(b'\n');
    fs::write(path, bytes).unwrap();
    let stale = crate::storage_http::inventory(&api, None, false).unwrap();
    assert_eq!(stale["incomplete"], true);
    assert_eq!(stale["attempts"], json!([]));
    assert_eq!(stale["projects"], json!([]));
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn storage_reads_terminal_submission_before_the_first_scheduler_poll() {
    use ml_exp_core::slurm::{self, JobId, JobScope, StatusObservation, StatusSource, action};

    let f = Fixture::new();
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let p = f.prepared();
    let id = p.plan["action_id"].as_str().unwrap();
    let actions =
        crate::operations::Store::open_existing(f.settings.registry_root.join("actions")).unwrap();
    let intent = p.request.intent();
    actions
        .claim(
            id,
            &format!("EXECUTE {id}"),
            &FrozenFiles {
                execution_campaign_sha256: Some(p.binding.run_sha256.clone()),
                execution_manifest_sha256: Some(intent.manifest_sha256.clone()),
            },
            crate::operations::ClaimContext {
                now: NOW,
                transition_id: context(2).transition_id,
                pid: 123,
                reason: "",
            },
        )
        .unwrap();
    let scope = JobScope {
        ssh_alias: intent.target.backend_id.clone(),
        job_id: JobId::parse("42").unwrap(),
        scheduler_name: intent.scheduler_name.clone(),
        partition: f.profile.partition.clone(),
    };
    let status = slurm::parse_job_status(
        &format!(
            "42|{}|{}|FAILED|0:01|1:0",
            scope.scheduler_name, scope.partition
        ),
        &scope,
        StatusSource::Sacct,
        Some(NOW),
    )
    .unwrap()
    .unwrap();
    let observation = Box::new(StatusObservation {
        status,
        checked_at: Some(NOW.into()),
        diagnostic: None,
        retained_previous: false,
    });
    let job_id = String::from("42");
    let request = helper::Request::observe_job(intent.clone(), job_id.clone()).unwrap();
    let reply =
        helper::Reply::for_request(&request, helper::ReplyOutcome::JobObserved { observation })
            .unwrap();
    let transition = action::finish(
        &actions.observe(id).unwrap(),
        &p.request,
        action::Outcome::Owned { job_id, reply },
        NOW,
    )
    .unwrap();
    actions
        .commit(id, &transition, context(3).transition_id, NOW)
        .unwrap();

    let mut inventory = crate::storage_http::Inventory::default();
    service
        .collect_storage(None, false, &mut inventory)
        .unwrap();
    let doc = inventory.finish();
    assert_eq!(doc["attempts"][0]["backend_kind"], "slurm");
    assert_eq!(doc["attempts"][0]["run_state"], "FAILED");
    assert_eq!(doc["attempts"][0]["state_storage"], "LIVE");
    assert_eq!(doc["projects"][0]["live"], 1);
    assert_eq!(doc["projects"][0]["active"], 0);
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn interrupted_claim_recovery_is_explicit_and_never_submits_before_reconcile() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let p = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = p["submission_id"].as_str().unwrap();
    let private = f.prepared();
    let actions =
        crate::operations::Store::open_existing(f.settings.registry_root.join("actions")).unwrap();
    actions
        .claim(
            id,
            &format!("EXECUTE {id}"),
            &FrozenFiles {
                execution_campaign_sha256: Some(private.binding.run_sha256.clone()),
                execution_manifest_sha256: Some(private.request.intent().manifest_sha256.clone()),
            },
            crate::operations::ClaimContext {
                now: NOW,
                transition_id: "00000000000000000000000000000004",
                pid: 123,
                reason: "",
            },
        )
        .unwrap();
    drop(service);
    let reopened = f.service("ledger", true);
    assert_eq!(reopened.get(id, NOW).unwrap()["status"], "EXECUTING");
    let recovered = reopened
        .recover_interrupted(id, NOW, "00000000000000000000000000000005")
        .unwrap();
    assert_eq!(recovered["status"], "RECONCILE_REQUIRED");
    assert_eq!(recovered["execution"]["safe_to_retry"], false);
    assert!(!f.root.path().join("calls").exists());

    // Unrelated claims exceed the old global limit. Their plans are deliberately
    // absent so opening even one of them would break exact observation.
    actions.database().seed_unrelated_slurm_history().unwrap();
    assert!(
        actions
            .pending_slurm_plan("demo", "ambiguous", "attempt-001")
            .unwrap()
            .is_none()
    );
    assert!(
        actions
            .pending_slurm_plan("demo", "history-4095", "attempt-001")
            .unwrap()
            .is_none()
    );
    assert!(
        actions
            .pending_slurm_plan("absent", "train", "attempt-001")
            .unwrap()
            .is_none()
    );
    assert_eq!(
        actions
            .pending_slurm_plan("demo", "train", "attempt-001")
            .unwrap()
            .unwrap()["action_id"],
        id
    );

    // Lose only the slot. Keep the independently committed claim and request.
    fs::remove_file(f.slot()).unwrap();
    let service = Arc::new(reopened);
    let api = crate::api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service.clone())
        .unwrap();
    let discovery = api.experiment_submissions("demo", "train", None).unwrap();
    assert_eq!(discovery["submissions"], json!([]));
    assert!(
        service
            .run_list_meta("demo", "train", Some("attempt-002"))
            .unwrap()
            .is_none()
    );
    assert!(
        service
            .run_list_meta_filtered("demo", "train", Some("attempt-001"), Some("other"))
            .unwrap()
            .is_none()
    );
    let query =
        crate::api::project_runs_query(Some("state=unconfirmed&active_first=true")).unwrap();
    let start = time::OffsetDateTime::parse(NOW, &time::format_description::well_known::Rfc3339)
        .unwrap()
        .unix_timestamp() as f64;
    for seconds in [60, 960, 86401] {
        let now = start + f64::from(seconds);
        let page = api.project_runs("demo", &query, now).unwrap();
        let row = &page["runs"][0];
        assert_eq!(row["run_id"], "train");
        assert_eq!(row["attempt_id"], "attempt-001");
        assert_eq!(row["state"], "UNCONFIRMED");
        assert_eq!(row["elapsed_seconds"], seconds);
        assert!(
            row["queue_reason"]
                .as_str()
                .unwrap()
                .contains("record missing")
        );
        let detail = api
            .query(
                crate::api::Query {
                    project: "demo".into(),
                    run: "train".into(),
                    view: crate::api::View::Run,
                },
                now,
            )
            .unwrap();
        assert_eq!(detail["timing"]["confirmation_wait_seconds"], seconds);
        assert_eq!(
            detail["timing"]["confirmation_reason"],
            "MISSING_SLURM_PREPARATION"
        );
        assert!(detail["timing"]["queued_seconds"].is_null());
    }
    assert_eq!(
        actions.observe(id).unwrap()["execution"]["status"],
        "RECONCILE_REQUIRED"
    );
    assert!(!f.slot().exists());
    assert!(!f.root.path().join("calls").exists());
}

pub(super) fn http_app(f: &Fixture, enabled: bool) -> axum::Router {
    http_app_with_service(f, Arc::new(f.service("ledger", enabled)))
}

pub(super) fn http_app_with_service(f: &Fixture, service: Arc<Service>) -> axum::Router {
    let api = crate::api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service)
        .unwrap();
    crate::app(
        crate::Auth {
            token: "synthetic-native-submission-http-token-00000000".into(),
        },
        Some(Arc::new(api)),
    )
}

pub(super) async fn http_request(
    app: axum::Router,
    method: &str,
    path: &str,
    body: &str,
) -> (u16, Value) {
    use tower::ServiceExt;
    let response = app
        .oneshot(
            axum::http::Request::builder()
                .method(method)
                .uri(path)
                .header(
                    "authorization",
                    "Bearer synthetic-native-submission-http-token-00000000",
                )
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = axum::body::to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    (status, serde_json::from_slice(&body).unwrap())
}

#[tokio::test]
async fn slurm_derived_metrics_use_the_exact_ended_journal_without_cloud() {
    use sha2::{Digest, Sha256};

    let f = Fixture::new();
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let store = service.tracking_journal("demo", "train").unwrap();
    let app = http_app(&f, true);
    let records = r#"{"name":"eval/accuracy","value":0.75,"unit":"accuracy","step":32}"#;
    let digest = format!("{:x}", Sha256::digest(records.as_bytes()));
    let body = |attempt: &str| {
        json!({
            "confirmation": format!("APPEND demo/train/{attempt}"),
            "records": records, "sha256": digest
        })
        .to_string()
    };
    let path = "/api/runs/demo/train/attempts/attempt-001/derived-metrics";
    let request = body("attempt-001");
    let scope = {
        let guard = store.guard("demo", "train").unwrap();
        store.scope(&guard, "attempt-001").unwrap()
    };
    let (status, denied) = http_request(app.clone(), "POST", path, &request).await;
    assert_eq!(status, 409, "{denied}");
    assert_eq!(denied["code"], "DERIVED_RUN_NOT_ENDED");
    {
        let guard = store.guard("demo", "train").unwrap();
        let terminal = ml_exp_core::records::Event {
            event_id: "terminal".into(),
            payload: json!({"kind":"lifecycle","data":{"phase":"METRICS_DRAINED","state":"SUCCEEDED"}}),
        };
        store.append(&guard, &scope, &[terminal]).unwrap();
    }
    let (status, denied) = http_request(
        app.clone(),
        "POST",
        "/api/runs/demo/train/attempts/attempt-002/derived-metrics",
        &body("attempt-002"),
    )
    .await;
    assert_eq!(status, 404, "{denied}");
    assert_eq!(denied["code"], "SUBMISSION_NOT_FOUND");

    let (status, accepted) = http_request(app.clone(), "POST", path, &request).await;
    assert_eq!(status, 200, "{accepted}");
    assert_eq!(accepted["attempt_id"], "attempt-001");
    assert_eq!(accepted["batch"]["sha256"], digest);
    assert_eq!(accepted["batch"]["records"], 1);
    let (status, repeated) = http_request(app, "POST", path, &request).await;
    assert_eq!(status, 200, "{repeated}");
    assert_eq!(repeated["batch"], accepted["batch"]);
    let guard = store.guard("demo", "train").unwrap();
    let batches = store.derived_batches(&guard, &scope).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].document(), accepted["batch"]);
}

#[tokio::test]
async fn native_http_preparation_restart_execute_and_reconcile_keep_one_submission() {
    let f = Fixture::new();
    let app = http_app(&f, true);
    let (status, health) = http_request(app.clone(), "GET", "/api/health", "").await;
    assert_eq!(status, 200);
    assert_eq!(health["scheduler_mutations"], true);
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("native-submissions.v1"))
    );
    assert_eq!(
        http_request(app.clone(), "GET", "/api/runs/demo/train/submission", "")
            .await
            .0,
        404
    );
    let (status, prepared) = http_request(
        app.clone(),
        "POST",
        "/api/runs/demo/train/submissions",
        r#"{"max_gpu_hours":1,"reason":"owned test"}"#,
    )
    .await;
    assert_eq!(status, 200, "{prepared}");
    let id = prepared["submission_id"].as_str().unwrap();
    let original = fs::read(f.slot()).unwrap();
    f.tools(&f.prepared());
    drop(app);
    let app = http_app(&f, true);
    let (status, recovered) =
        http_request(app.clone(), "GET", "/api/runs/demo/train/submission", "").await;
    assert_eq!(status, 200);
    assert_eq!(recovered["submission_id"], id);
    assert_eq!(fs::read(f.slot()).unwrap(), original);
    let payload = json!({"confirmation":format!("EXECUTE {id}"),"reason":"reviewed"}).to_string();
    assert!(!f.root.path().join("sbatch-calls").exists());
    let (status, done) = http_request(
        app.clone(),
        "POST",
        &format!("/api/submissions/{id}/execute"),
        &payload,
    )
    .await;
    assert_eq!(status, 200, "{done}");
    assert_eq!(done["status"], "VERIFIED");
    assert_eq!(done["execution"]["execution_reason"], "reviewed");
    // Deliberately discard this response and reconstruct the complete service.
    drop(app);
    let app = http_app(&f, true);
    for (method, path, body) in [
        ("GET", format!("/api/submissions/{id}"), "".to_string()),
        (
            "POST",
            format!("/api/submissions/{id}/reconcile"),
            "{}".to_string(),
        ),
        ("POST", format!("/api/submissions/{id}/execute"), payload),
    ] {
        let (status, value) = http_request(app.clone(), method, &path, &body).await;
        assert_eq!(status, 200, "{value}");
        assert_eq!(value["status"], "VERIFIED");
        assert_eq!(value["submission_id"], id);
    }
    let (status, view) = http_request(app.clone(), "GET", "/api/runs/demo/train", "").await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["scheduler_state"], "RUNNING");
    assert_eq!(
        view["evidence"]["scheduler"]["detail"]["backend_job_id"],
        "24827"
    );
    assert_eq!(view["evidence"]["scheduler"]["stale"], true);
    for path in [
        "/api/runs/demo/train/attempts/attempt-001/collection",
        "/api/attempts/demo/train::attempt-001/show",
    ] {
        let (status, exact) = http_request(app.clone(), "GET", path, "").await;
        assert_eq!(status, 200, "{exact}");
        assert_eq!(
            exact["evidence"]["scheduler"]["state"], "RUNNING",
            "{exact}"
        );
        assert_eq!(
            exact["evidence"]["scheduler"]["detail"]["backend_job_id"],
            "24827"
        );
        assert_eq!(exact["evidence"]["scheduler"]["stale"], true);
        if path.ends_with("collection") {
            assert_eq!(exact["training"]["status"], "UNKNOWN");
            assert_eq!(exact["download_available"], false);
        } else {
            assert_eq!(exact["attempt"]["state"], "RUNNING");
        }
    }
    let terminal =
        json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"SUCCEEDED"});
    write(
        &f.root.path().join("project/runs/train/status.json"),
        &terminal,
    );
    write(
        &f.root
            .path()
            .join("project/runs/train/attempts/attempt-001/status.json"),
        &terminal,
    );
    let (status, view) = http_request(app, "GET", "/api/runs/demo/train", "").await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["scheduler_state"], "SUCCEEDED");
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

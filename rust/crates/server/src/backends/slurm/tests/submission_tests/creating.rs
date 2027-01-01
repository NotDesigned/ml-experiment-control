//! Run creation over HTTP.
use super::*;

#[tokio::test]
async fn native_http_rejects_untrusted_bodies_and_execution_disabled_by_operator() {
    let f = Fixture::new();
    let app = http_app(&f, false);
    for body in [
        r#"{"max_gpu_hours":1,"script":"unsafe"}"#,
        r#"{"max_gpu_hours":1,"max_gpu_hours":2}"#,
    ] {
        let (status, value) = http_request(
            app.clone(),
            "POST",
            "/api/runs/demo/train/submissions",
            body,
        )
        .await;
        assert_eq!(status, 422, "{body} {value}");
    }
    assert!(!f.slot().exists());
    let (status, prepared) = http_request(
        app.clone(),
        "POST",
        "/api/runs/demo/train/submissions",
        r#"{"max_gpu_hours":1}"#,
    )
    .await;
    assert_eq!(status, 200, "{prepared}");
    let id = prepared["submission_id"].as_str().unwrap();
    for (operation, body) in [
        ("execute", r#"{"confirmation":"wrong"}"#),
        ("reconcile", r#"{"new_run":true}"#),
        // The request an older client sends: this route is gone, not merely strict.
        ("authorize", r#"{"reason":"reviewed"}"#),
        ("cancel", "{}"),
    ] {
        assert_eq!(
            http_request(
                app.clone(),
                "POST",
                &format!("/api/submissions/{id}/{operation}"),
                body
            )
            .await
            .0,
            422
        );
    }
    let confirmation = format!("EXECUTE {id}");
    for body in [
        json!({"confirmation":confirmation,"reason":"bad\nreason"}),
        json!({"confirmation":confirmation,"reason":"r".repeat(4001)}),
        json!({"confirmation":confirmation,"actor":"admin"}),
    ] {
        assert_eq!(
            http_request(
                app.clone(),
                "POST",
                &format!("/api/submissions/{id}/execute"),
                &body.to_string()
            )
            .await
            .0,
            422
        );
    }
    assert_eq!(
        http_request(
            app.clone(),
            "POST",
            &format!("/api/submissions/{id}/execute"),
            &json!({"confirmation":format!("EXECUTE {id}")}).to_string()
        )
        .await
        .0,
        403
    );
    assert!(!f.root.path().join("calls").exists());
    let (_, readiness) = http_request(app.clone(), "GET", "/api/readiness", "").await;
    assert_eq!(readiness["scheduler_mutations"], false);
    assert_eq!(readiness["providers_configured"], true);
    let (_, schema) = http_request(app, "GET", "/api/v2/openapi.json", "").await;
    assert!(
        schema["paths"]
            .get("/api/submissions/{identity}/execute")
            .is_some()
    );
    assert!(
        schema["paths"]
            .get("/api/submissions/{identity}/authorize")
            .is_none()
    );
}

#[test]
fn api_refuses_submission_service_bound_to_another_source_instance_or_workspace() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true));
    let other = Arc::new(sources::Service::open(&f.settings, None).unwrap());
    let api = crate::api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(other)
        .unwrap();
    assert!(api.with_submissions(service).is_err());
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn explicit_reconcile_recovers_a_dead_claim_without_replaying_submit() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let saved = f.prepared();
    f.tools(&saved);
    let store =
        crate::operations::Store::open_existing(f.settings.registry_root.join("actions")).unwrap();
    store
        .claim(
            id,
            &format!("EXECUTE {id}"),
            &FrozenFiles {
                execution_campaign_sha256: Some(saved.binding.run_sha256.clone()),
                execution_manifest_sha256: Some(saved.request.intent().manifest_sha256.clone()),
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
    let service = f.service("ledger", true);
    let result = service.reconcile(id, NOW, &AtomicBool::new(false)).unwrap();
    assert_eq!(result["status"], "RECONCILE_REQUIRED");
    assert_eq!(result["execution"]["safe_to_retry"], false);
    assert!(!f.root.path().join("sbatch-calls").exists());
}

pub(super) fn creation_request(f: &Fixture) -> native::creation::Request {
    serde_json::from_value(json!({"run_id":"created","runtime_id":f.runtime.runtime_id,"executor":f.profile.target.backend_id,
        "command":["python","-u","/workspace/train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":16},
        "walltime_seconds":300,"seed":42,"parameters":{"lr":0.001},
        "metrics_schema":{"definitions":{"val_loss":{"unit":"nats/token","required":true}}},
        "evaluation":{"tokenizer":"fixture-v1","variant_id":"v1","D_FT":0}})).unwrap()
}

#[test]
fn run_creation_waits_for_admission_before_returning_busy() {
    use ml_exp_io::directory::{Directory, LockOptions};
    use std::{
        ffi::OsStr,
        time::{Duration, Instant},
    };

    let f = Fixture::new();
    crate::administration::Service::initialize(&f.settings).unwrap();
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let request = creation_request(&f);
    let admin = Directory::open(&f.settings.registry_root, false)
        .unwrap()
        .child(OsStr::new("administration"), false)
        .unwrap();
    let scan = admin
        .lock(OsStr::new(".admission.lock"), LockOptions::default())
        .unwrap();
    let budget = Duration::from_millis(20);
    let impatient = f
        .service("ledger", true)
        .with_run_creation(true)
        .unwrap()
        .with_lock_wait(budget);
    let start = Instant::now();
    let blocked = impatient
        .create_run("demo", request.clone(), NOW)
        .unwrap_err();
    assert!(start.elapsed() >= budget);
    let error = crate::submission_http::creation_failure(blocked);
    assert_eq!((error.status, error.code), (503, "RUN_CREATION_BUSY"));
    assert!(!f.root.path().join("project/runs/created").exists());

    // Release the same exclusive lock during one creation request. No HTTP
    // retry is needed to obtain the first immutable receipt.
    let first = std::thread::scope(|scope| {
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let ready = barrier.clone();
        scope.spawn(move || {
            ready.wait();
            std::thread::sleep(budget);
            drop(scan);
        });
        barrier.wait();
        service
            .create_run("demo", request.clone(), NOW)
            .map_err(crate::submission_http::creation_failure)
            .unwrap()
    });
    assert_eq!(first["creation_state"], "CREATED");
    assert_eq!(first["reused"], false);
    assert_eq!(first["scheduler_mutation_performed"], false);
    let repeated = service.create_run("demo", request.clone(), NOW).unwrap();
    assert_eq!(repeated["reused"], true);
    assert_eq!(repeated["run_sha256"], first["run_sha256"]);
    let mut changed = request;
    changed.seed += 1;
    assert!(matches!(
        service.create_run("demo", changed, NOW),
        Err(ServiceError::Conflict)
    ));
    assert!(!f.root.path().join("sbatch-calls").exists());
}

#[test]
fn immutable_run_creation_reuses_exact_metadata_and_admits_first_submission_after_restart() {
    let f = Fixture::new();
    let request = creation_request(&f);
    assert!(matches!(
        f.service("ledger", true)
            .create_run("demo", request.clone(), NOW),
        Err(ServiceError::RunCreationDisabled)
    ));
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let first = service.create_run("demo", request.clone(), NOW).unwrap();
    assert_eq!(first["creation_state"], "CREATED");
    assert_eq!(first["scheduler_mutation_performed"], false);
    assert_eq!(first["reused"], false);
    assert!(!f.root.path().join("sbatch-calls").exists());
    let directory = f.root.path().join("project/runs/created");
    let manifest = fs::read(directory.join("manifest.json")).unwrap();
    let attempt = fs::read(directory.join("attempts/attempt-001/attempt.json")).unwrap();
    assert_eq!(first["run_sha256"], helper::sha256_bytes(&manifest));
    assert_eq!(first["attempt_sha256"], helper::sha256_bytes(&attempt));
    let run: Value = serde_json::from_slice(&manifest).unwrap();
    assert_eq!(run["evaluation"]["protocol"]["evaluation"]["D_FT"], 0);
    assert_eq!(
        run["evaluation"]["metrics_schema"]["definitions"]["val_loss"]["unit"],
        "nats/token"
    );
    assert!(
        fs::read_dir(f.settings.registry_root.join("submissions/slots"))
            .unwrap()
            .next()
            .is_none()
    );
    drop(service);
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let second = service
        .create_run("demo", request.clone(), "2026-10-28T00:01:00Z")
        .unwrap();
    assert_eq!(second["reused"], true);
    assert_eq!(second["created_at"], first["created_at"]);
    assert_eq!(second["run_sha256"], first["run_sha256"]);
    assert_eq!(fs::read(directory.join("manifest.json")).unwrap(), manifest);
    assert_eq!(
        fs::read(directory.join("attempts/attempt-001/attempt.json")).unwrap(),
        attempt
    );
    let prepared = service
        .prepare("demo", "created", approval(), context(1))
        .unwrap();
    assert_eq!(prepared["status"], "PREPARED");
    assert_eq!(prepared["attempt_id"], "attempt-001");
    assert!(!f.root.path().join("sbatch-calls").exists());
    let mut changed = request.clone();
    changed.seed = 43;
    let conflict = service.create_run("demo", changed, NOW).unwrap_err();
    assert!(matches!(&conflict, ServiceError::Conflict));
    let public = crate::submission_http::creation_failure(conflict);
    assert_eq!(public.status, 409);
    assert_eq!(public.code, "RUN_CREATION_CONFLICT");
    assert!(
        public
            .detail
            .contains("immutable Run creation evidence conflicts")
    );
    assert!(public.detail.contains("same Project/Run"));
    assert_eq!(fs::read(directory.join("manifest.json")).unwrap(), manifest);
}

#[test]
fn newly_materialized_image_keeps_its_source_directory_through_the_launch_package() {
    let mut f = Fixture::new();
    let original = serde_json::to_value(&f.runtime).unwrap();
    assert_eq!(
        serde_json::to_value(serde_json::from_value::<Runtime>(original.clone()).unwrap()).unwrap(),
        original
    );
    for field in ["worker", "source_dir"] {
        let mut partial = original.clone();
        partial.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<Runtime>(partial).is_err());
    }
    f.runtime.source_dir = "/ml-expd/source".into();
    let mut request = creation_request(&f);
    request.command = vec!["/usr/local/bin/python".into(), "train.py".into()];
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    service.create_run("demo", request, NOW).unwrap();
    let directory = f.root.path().join("project/runs/created");
    let manifest = fs::read(directory.join("manifest.json")).unwrap();
    let run: Value = serde_json::from_slice(&manifest).unwrap();
    assert_eq!(run["execution"]["workdir"], "/ml-expd/source");
    let prepared = service
        .prepare("demo", "created", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let saved = service.get(id, NOW).unwrap();
    assert_eq!(saved["status"], "PREPARED");
    // The durable helper request must carry the same directory into the
    // managed worker; an image build alone cannot establish launch readiness.
    let path = f
        .settings
        .registry_root
        .join("submissions/slots")
        .join(format!("{}.json", native::slot("demo", "created").unwrap()));
    let value: Prepared = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let request = value.request;
    let (manifest, script) = request.prepared_content().unwrap();
    let package = ml_exp_core::slurm::staging::admit(request.intent(), manifest.as_bytes())
        .unwrap()
        .managed;
    assert_eq!(package.manifest.workdir, "/ml-expd/source");
    assert_eq!(package.config.workdir, Path::new("/ml-expd/source"));
    assert!(script.contains("--pwd /ml-expd/source"));
    assert!(!f.root.path().join("sbatch-calls").exists());
}

#[test]
fn creation_refuses_partial_and_corrupt_authority_without_repair() {
    let f = Fixture::new();
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let mut request = creation_request(&f);
    request.resources.gpus = 99;
    assert!(service.create_run("demo", request, NOW).is_err());
    let directory = f.root.path().join("project/runs/created");
    assert!(!directory.exists());
    fs::create_dir(&directory).unwrap();
    assert!(matches!(
        service.create_run("demo", creation_request(&f), NOW),
        Err(ServiceError::Conflict)
    ));
    assert!(fs::read_dir(&directory).unwrap().next().is_none());
    fs::remove_dir(&directory).unwrap();
    service
        .create_run("demo", creation_request(&f), NOW)
        .unwrap();
    fs::remove_file(directory.join("attempts/attempt-001/attempt.json")).unwrap();
    assert!(
        service
            .create_run("demo", creation_request(&f), NOW)
            .is_err()
    );
    assert!(!directory.join("attempts/attempt-001/attempt.json").exists());
}

#[test]
fn creation_refuses_reformatted_original_files_without_replacing_them() {
    for filename in [
        "manifest.json",
        "request.json",
        "attempts/attempt-001/attempt.json",
    ] {
        let f = Fixture::new();
        let service = f.service("ledger", true).with_run_creation(true).unwrap();
        service
            .create_run("demo", creation_request(&f), NOW)
            .unwrap();
        let path = f.root.path().join("project/runs/created").join(filename);
        let original = fs::read(&path).unwrap();
        let mut changed = original.clone();
        changed.push(b'\n');
        fs::write(&path, &changed).unwrap();
        assert!(
            service
                .create_run("demo", creation_request(&f), NOW)
                .is_err()
        );
        assert_eq!(fs::read(&path).unwrap(), changed);
        assert!(!f.root.path().join("sbatch-calls").exists());
        fs::write(&path, original).unwrap();
        assert_eq!(
            service
                .create_run("demo", creation_request(&f), NOW)
                .unwrap()["reused"],
            true
        );
    }
}

#[tokio::test]
async fn run_creation_http_and_native_status_work_without_authored_run_files() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true).with_run_creation(true).unwrap());
    let api = crate::api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service)
        .unwrap();
    let app = crate::app(
        crate::Auth {
            token: "synthetic-native-submission-http-token-00000000".into(),
        },
        Some(Arc::new(api)),
    );
    let (status, health) = http_request(app.clone(), "GET", "/api/health", "").await;
    assert_eq!(status, 200);
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("native-run-creation.v1"))
    );
    let body = serde_json::to_string(&creation_request(&f)).unwrap();
    let (status, receipt) =
        http_request(app.clone(), "POST", "/api/projects/demo/runs", &body).await;
    assert_eq!(status, 200, "{receipt}");
    assert_eq!(receipt["reused"], false);
    let (status, run) = http_request(app.clone(), "GET", "/api/runs/demo/created", "").await;
    assert_eq!(status, 200, "{run}");
    assert_eq!(run["scheduler_state"], "NOT_SUBMITTED");
    let (status, receipt) =
        http_request(app.clone(), "POST", "/api/projects/demo/runs", &body).await;
    assert_eq!(status, 200);
    assert_eq!(receipt["reused"], true);
    let bad = body.replacen("{", "{\"run_id\":\"foreign\",", 1);
    assert_eq!(
        http_request(app.clone(), "POST", "/api/projects/demo/runs", &bad)
            .await
            .0,
        422
    );
    assert!(!f.root.path().join("project/runs/foreign").exists());
    let (status, prepared) = http_request(
        app,
        "POST",
        "/api/runs/demo/created/submissions",
        r#"{"max_gpu_hours":1}"#,
    )
    .await;
    assert_eq!(status, 200, "{prepared}");
    assert_eq!(prepared["status"], "PREPARED");
    assert!(!f.root.path().join("sbatch-calls").exists());
}

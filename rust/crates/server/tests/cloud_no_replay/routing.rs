//! Diagnostics and backend routing.
use super::*;

#[test]
fn pai_data_diagnostics_read_each_job_through_the_sync_outbox() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    let read = || {
        service
            .data_provider_diagnostics("demo", c.f.executor, &c.asset, REQUEST_A, 50)
            .unwrap()
    };
    c.publish(&service, REQUEST_A).unwrap();
    let copy = read();
    assert_eq!(copy["copy"]["job_id"], "dlc-copy-0");
    assert_eq!(copy["provider_read"], true);
    assert!(copy.get("read_only_diagnostic").is_none());
    c.provider.set_state("FAILED");
    service
        .data_diagnostic("demo", c.f.executor, &c.asset, REQUEST_A, true, T_RECONCILE)
        .unwrap();
    let both = read();
    assert_eq!(both["copy"]["job_id"], "dlc-copy-0");
    assert_eq!(both["read_only_diagnostic"]["job_id"], "dlc-copy-1");
    assert_eq!(c.provider.creates(), 2);
}

#[test]
fn attempt_diagnostics_read_through_the_run_outbox_and_keep_their_keys() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let service = f.open();
        let (action, _) = f.ready(&service, "train");
        let unread = service
            .provider_diagnostics("demo", "train", "attempt-001", 50)
            .unwrap();
        assert_eq!(unread["provider_read"], false);
        assert_eq!(unread["diagnostic"], "NO_PROVIDER_JOB_RECORDED");
        f.execute(&service, &action).unwrap();
        let read = service
            .provider_diagnostics("demo", "train", "attempt-001", 50)
            .unwrap();
        assert_eq!(read["provider_read"], true);
        assert_eq!(read["provider"]["job_id"], PAI_JOB_ID);
        assert_eq!(f.provider.creates(), 1);
    }
}

/// The log lines the diagnostic job prints for a report.
pub(super) fn diagnostic_lines(report: &Value) -> Vec<String> {
    let text = report.to_string();
    let digest = helper::sha256_bytes(text.as_bytes());
    let chunks: Vec<_> = text.as_bytes().chunks(1800).collect();
    chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| {
            format!(
                "ML_EXPD_DIAGNOSTIC_PART={}:{index}:{}:{}",
                &digest[7..],
                chunks.len(),
                std::str::from_utf8(chunk).unwrap()
            )
        })
        .collect()
}

#[test]
fn a_report_split_across_pods_stays_pending_until_it_is_whole_with_one_diagnostic_job() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    c.publish(&service, REQUEST_A).unwrap();
    c.provider.set_state("FAILED");
    let expected = json!({"contract":"data-diagnostic.v1","project":"demo","asset_id":c.asset,
        "request_id":REQUEST_A,"filler":"x".repeat(5000)});
    let lines = diagnostic_lines(&expected);
    assert!(lines.len() > 1);
    let diagnose = || {
        service
            .data_diagnostic("demo", c.f.executor, &c.asset, REQUEST_A, true, T_RECONCILE)
            .unwrap()
    };
    c.provider
        .world()
        .pod_logs
        .insert("pod-a".into(), json!(["starting", lines[1]]));
    let pending = diagnose();
    assert_eq!(pending["report_status"], "AWAITING_OFFLINE_LOGS");
    assert!(pending["report"].is_null());
    assert_eq!(c.provider.creates(), 2);
    c.provider
        .world()
        .pod_logs
        .insert("pod-b".into(), json!([lines.join("\n")]));
    let whole = diagnose();
    assert_eq!(whole["report_status"], "AVAILABLE");
    assert_eq!(whole["report"], expected);
    assert_eq!(c.provider.creates(), 2, "observing never submits again");
}

#[test]
fn a_crash_after_retaining_the_old_job_leaves_its_request_current() {
    let c = CopyFixture::new(Kind::Pai, 3);
    let service = c.open();
    c.publish(&service, REQUEST_A).unwrap();
    c.provider.set_state("FAILED");
    // Compiling the new job fails after the old one is retained and before the switch.
    let absent = format!("runtime.{}", "9".repeat(64));
    assert!(
        service
            .publish_dataset(
                "demo",
                c.f.executor,
                &c.asset,
                REQUEST_B,
                Some(absent.as_str())
            )
            .is_err()
    );
    assert!(c.superseded_copy(REQUEST_A).is_some());
    c.publish(&service, REQUEST_A).unwrap();
    assert_eq!(c.provider.creates(), 1);
    c.publish(&service, REQUEST_B).unwrap();
    assert_eq!(c.provider.creates(), 2);
    let error = c.publish(&service, REQUEST_A).unwrap_err();
    assert_eq!(error.code, "DATA_COPY_REQUEST_SUPERSEDED");
}

pub(super) const ROUTING_TOKEN: &str = "synthetic-routing-http-token-0000000000";

pub(super) fn routing_api(
    f: &Fixture,
    slurm: Option<Arc<slurm_service::Service>>,
    cloud: Option<Arc<Service>>,
) -> Arc<Api> {
    let mut api = Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.sources.clone())
        .unwrap();
    if let Some(slurm) = slurm {
        api = api.with_submissions(slurm).unwrap();
    }
    if let Some(cloud) = cloud {
        api = api.with_cloud(cloud).unwrap();
    }
    Arc::new(api)
}

pub(super) fn routing_app(f: &Fixture, api: Arc<Api>) -> axum::Router {
    let token = f.temp.path().join("routing-token");
    ml_exp_io::write_atomic(&token, ROUTING_TOKEN.as_bytes(), true).unwrap();
    ml_exp_server::app(ml_exp_server::Auth::load(&token).unwrap(), Some(api))
}

pub(super) async fn routed(
    app: &axum::Router,
    method: &str,
    path: &str,
    body: &str,
) -> (u16, Value) {
    use tower::ServiceExt;
    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method(method)
                .uri(path)
                .header("authorization", format!("Bearer {ROUTING_TOKEN}"))
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

/// Cloud authority needs one discovered root, but a Slurm Run can live elsewhere.
/// Only the Run's owner may decide whether its layout matters.
#[tokio::test]
async fn a_configured_cloud_service_can_read_a_slurm_run_in_an_explicit_run_project() {
    for kind in KINDS {
        let mut f = Fixture::new(kind);
        f.settings.projects[0].runs = vec![read_config::Run {
            run_id: "train".into(),
            root_index: 0,
            relative_components: vec!["train".into()],
        }];
        let cloud_service = Arc::new(f.open());
        let (slurm, action, ssh_calls) = slurm_side(&f);
        let app = routing_app(
            &f,
            routing_api(&f, Some(Arc::new(slurm)), Some(cloud_service)),
        );
        for path in [
            "/api/runs/demo/train",
            "/api/runs/demo/train/submission",
            "/api/runs/demo/train/preparation",
            "/api/runs/demo/train/tracking",
            "/api/experiments/demo/train/submissions",
        ] {
            let (status, body) = routed(&app, "GET", path, "").await;
            assert_eq!(status, 200, "{path}: {body}");
        }
        let path = "/api/experiments/demo/train/submissions";
        for query in ["", "?attempt=attempt-001"] {
            let (status, listed) = routed(&app, "GET", &format!("{path}{query}"), "").await;
            assert_eq!(status, 200);
            assert_eq!(
                listed["submissions"],
                json!([{"project":"demo","run_id":"train","attempt_id":"attempt-001","submission_id":action}])
            );
        }
        let (status, missing) =
            routed(&app, "GET", &format!("{path}?attempt=attempt-002"), "").await;
        assert_eq!(status, 200);
        assert_eq!(missing["submissions"], json!([]));
        for query in [
            "?attempt=bad",
            "?attempt=attempt-001&attempt=attempt-001",
            "?extra=1",
        ] {
            assert_eq!(
                routed(&app, "GET", &format!("{path}{query}"), "").await.0,
                422
            );
        }
        let (_, run) = routed(&app, "GET", "/api/runs/demo/train", "").await;
        assert_eq!(run["native_submission"]["submission_id"], action.as_str());
        let (_, submission) = routed(&app, "GET", "/api/runs/demo/train/submission", "").await;
        assert_eq!(submission["submission_id"], action.as_str());
        assert!(f.provider.calls().is_empty());
        assert!(!ssh_calls.exists());
    }
}

pub(super) fn refusal(result: Result<Owner, error::Error>) -> (u16, &'static str) {
    let error = result.err().unwrap();
    (error.status, error.code)
}

#[tokio::test]
async fn a_run_or_action_reaches_its_own_backend_through_the_app() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let cloud_service = Arc::new(f.open());
        let (cloud_action, _) = f.ready(&cloud_service, "cloud-run");
        let (slurm, slurm_action, ssh_calls) = slurm_side(&f);
        let app = routing_app(
            &f,
            routing_api(&f, Some(Arc::new(slurm)), Some(cloud_service)),
        );
        for (run, action) in [("cloud-run", &cloud_action), ("train", &slurm_action)] {
            let (status, body) =
                routed(&app, "GET", &format!("/api/runs/demo/{run}/submission"), "").await;
            assert_eq!(status, 200, "{body}");
            assert_eq!(body["submission_id"], action.as_str());
            let (status, body) =
                routed(&app, "GET", &format!("/api/submissions/{action}"), "").await;
            assert_eq!(status, 200, "{body}");
            assert_eq!(body["submission_id"], action.as_str());
        }
        let (status, listed) = routed(
            &app,
            "GET",
            "/api/experiments/demo/cloud-run/submissions",
            "",
        )
        .await;
        assert_eq!(status, 200, "{listed}");
        assert_eq!(
            listed["submissions"][0]["submission_id"],
            cloud_action.as_str()
        );
        let ticket = |action: &str| format!("/api/submissions/{action}/download-ticket");
        let (status, body) = routed(&app, "POST", &ticket(&slurm_action), r#"{"part":0}"#).await;
        assert_eq!(
            (status, body["code"].as_str()),
            (422, Some("DIRECT_DOWNLOAD_UNAVAILABLE"))
        );
        let (_, body) = routed(&app, "POST", &ticket(&cloud_action), r#"{"part":0}"#).await;
        assert_ne!(body["code"], "DIRECT_DOWNLOAD_UNAVAILABLE");
        assert!(f.provider.calls().is_empty());
        assert!(!ssh_calls.exists());
    }
}

#[test]
fn an_owner_that_is_not_configured_answers_501_and_the_other_backend_is_never_asked() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let cloud_service = Arc::new(f.open());
        let (cloud_action, _) = f.ready(&cloud_service, "cloud-run");
        let (slurm, slurm_action, ssh_calls) = slurm_side(&f);

        let slurm_only = routing_api(&f, Some(Arc::new(slurm)), None);
        let absent = (501, "CLOUD_NOT_CONFIGURED");
        assert_eq!(refusal(slurm_only.action_owner(&cloud_action)), absent);
        assert_eq!(refusal(slurm_only.run_owner("demo", "cloud-run")), absent);
        assert!(matches!(
            slurm_only.action_owner(&slurm_action),
            Ok(Owner::Slurm(_))
        ));
        assert!(matches!(
            slurm_only.run_owner("demo", "train"),
            Ok(Owner::Slurm(_))
        ));

        let cloud_only = routing_api(&f, None, Some(cloud_service));
        let absent = (501, "SUBMISSION_NOT_CONFIGURED");
        assert_eq!(refusal(cloud_only.action_owner(&slurm_action)), absent);
        assert_eq!(refusal(cloud_only.run_owner("demo", "train")), absent);
        assert!(matches!(
            cloud_only.action_owner(&cloud_action),
            Ok(Owner::Cloud(_))
        ));
        assert!(matches!(
            cloud_only.run_owner("demo", "cloud-run"),
            Ok(Owner::Cloud(_))
        ));
        assert!(f.provider.calls().is_empty());
        assert!(!ssh_calls.exists());
    }
}

/// The server may still send a later Attempt, as the next step of a change it began, so
/// only an unsent first one is said to stay unsent.
#[tokio::test]
async fn a_cancelled_job_that_was_never_sent_is_told_so_only_for_the_first_attempt() {
    let f = Fixture::new(Kind::Pai);
    let service = Arc::new(f.open());
    let app = routing_app(&f, routing_api(&f, None, Some(service.clone())));
    let cancel = async |action: &str| {
        let path = format!("/api/submissions/{action}/cancel");
        let body = json!({"confirmation":format!("CANCEL {action}")}).to_string();
        let (status, answer) = routed(&app, "POST", &path, &body).await;
        assert_eq!(status, 409, "{answer}");
        answer["code"].clone()
    };
    let (first, _) = f.ready(&service, "train");
    assert_eq!(cancel(&first).await, "SUBMISSION_NOT_SENT");
    f.execute(&service, &first).unwrap();
    f.provider.world().terminal = true;
    let flag = AtomicBool::new(false);
    service
        .retry(&first, retry_request("train"), T_RECONCILE, &flag)
        .unwrap();
    let second = f.prepare(&service, "train");
    let second = second["submission_id"].as_str().unwrap();
    assert_eq!(cancel(second).await, "CLOUD_EVIDENCE_UNAVAILABLE");
    assert_eq!(f.provider.creates(), 1);
}

/// Routing reads the Run's own manifest. A scan of the Project would stop at the first
/// bad entry and refuse every other Run there, W&B publication included.
#[tokio::test]
async fn a_bad_sibling_cannot_stop_a_healthy_run_in_its_project() {
    for kind in KINDS {
        let f = Fixture::new(kind);
        let cloud_service = Arc::new(f.open());
        let (cloud_action, _) = f.ready(&cloud_service, "cloud-run");
        let (slurm, _, ssh_calls) = slurm_side(&f);
        let api = routing_api(&f, Some(Arc::new(slurm)), Some(cloud_service));
        let app = routing_app(&f, api.clone());
        let sibling = f.run_directory("broken-sibling");
        fs::create_dir_all(&sibling).unwrap();
        private(&sibling.join("manifest.json"), &json!({}));
        fs::write(sibling.join("manifest.json"), b"{").unwrap();

        // Finding a Run that is not directly below the root still needs the scan.
        assert_eq!(
            refusal(api.run_owner("demo", "absent")),
            (409, "EXPERIMENT_DISCOVERY_UNAVAILABLE")
        );
        assert!(matches!(
            api.run_owner("demo", "cloud-run"),
            Ok(Owner::Cloud(_))
        ));
        assert!(matches!(
            api.run_owner("demo", "train"),
            Ok(Owner::Slurm(_))
        ));
        // The Slurm service reads its Runs through discovery itself, so routing is all
        // this can promise for one. The cloud service never scans.
        let (status, body) = routed(&app, "GET", "/api/runs/demo/cloud-run/submission", "").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["submission_id"], cloud_action.as_str());
        let (status, body) = routed(&app, "GET", "/api/runs/demo/cloud-run/preparation", "").await;
        assert_eq!(status, 200, "{body}");
        let (status, body) = routed(&app, "GET", "/api/runs/demo/cloud-run/tracking", "").await;
        assert_eq!(status, 200, "{body}");
        assert!(
            ml_exp_server::tracking::Source::tracking_journal(&*api, "demo", "cloud-run").is_ok()
        );
        assert!(f.provider.calls().is_empty());
        assert!(!ssh_calls.exists());
    }
}

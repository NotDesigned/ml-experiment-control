use super::*;
use axum::body::{Body, to_bytes};
use tower::ServiceExt;
const TOKEN: &str = "native-test-token-000000000000000000000000";
#[tokio::test]
async fn boundary_requires_auth_and_never_claims_training() {
    let make = || {
        app(
            Auth {
                token: TOKEN.into(),
            },
            None,
        )
    };
    let response = make()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let response = make()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .header("authorization", format!("Bearer {TOKEN}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let data: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(data["scheduler_mutations"], false);
    assert!(data["capabilities"].is_array());
    for (path, status) in [("/api/readiness", 200), ("/api/actions/execute", 501)] {
        let response = make()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), status);
    }
}

#[tokio::test]
async fn unknown_api_route_returns_a_classifiable_not_implemented_error() {
    let response = app(
        Auth {
            token: TOKEN.into(),
        },
        None,
    )
    .oneshot(
        Request::builder()
            .uri("/api/synthetic-unknown-endpoint")
            .header("authorization", format!("Bearer {TOKEN}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        response.headers()["x-ml-expd-error-code"],
        "ENDPOINT_NOT_IMPLEMENTED"
    );
    let data: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(data["code"], "ENDPOINT_NOT_IMPLEMENTED");
    assert_eq!(
        data["detail"],
        "this server does not implement the endpoint"
    );
}

/// The derived-metrics route checks its own body before it needs a cloud service.
#[tokio::test]
async fn derived_metrics_route_refuses_a_wrong_request_before_any_state_is_read() {
    let (_temp, state) = http_effect::tests::state();
    let uri = "/api/runs/demo/train/attempts/attempt-001/derived-metrics";
    let records = "{\"name\":\"eval/fid\",\"value\":3.5,\"unit\":\"fid\"}\n";
    let sha256 = {
        use sha2::Digest;
        format!("{:x}", sha2::Sha256::digest(records.as_bytes()))
    };
    let exact = "APPEND demo/train/attempt-001";
    let oversized = "x".repeat(9 * 1024 * 1024);
    for (body, status, code) in [
        (
            json!({"sha256":sha256,"records":records,"confirmation":exact}),
            501,
            "CLOUD_NOT_CONFIGURED",
        ),
        (
            json!({"sha256":sha256,"records":records,"confirmation":"APPEND"}),
            422,
            "INVALID_DERIVED_METRICS_REQUEST",
        ),
        (
            json!({"sha256":"0".repeat(64),"records":records,"confirmation":exact}),
            422,
            "DERIVED_METRICS_DIGEST_MISMATCH",
        ),
        (
            json!({"sha256":sha256,"records":oversized,"confirmation":exact}),
            413,
            "DERIVED_BATCH_TOO_LARGE",
        ),
    ] {
        let request = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header("authorization", format!("Bearer {TOKEN}"))
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app(
            Auth {
                token: TOKEN.into(),
            },
            state.api.clone(),
        )
        .oneshot(request)
        .await
        .unwrap();
        assert_eq!(response.status().as_u16(), status, "{code}");
        assert_eq!(response.headers()["x-ml-expd-error-code"], code);
    }
}
/// The W&B rebuild route checks its own body before it needs a cloud service.
#[tokio::test]
async fn wandb_rebuild_route_refuses_a_wrong_request_before_any_state_is_read() {
    let (_temp, state) = http_effect::tests::state();
    let uri = "/api/runs/demo/train/attempts/attempt-001/wandb-rebuilds";
    let names = "loss/old\n";
    let sha256 = {
        use sha2::Digest;
        format!("{:x}", sha2::Sha256::digest(names.as_bytes()))
    };
    let exact = "REBUILD demo/train/attempt-001";
    let oversized = "x".repeat(3 * 1024 * 1024);
    for (body, status, code) in [
        (
            json!({"sha256":sha256,"names":names,"confirmation":exact}),
            501,
            "CLOUD_NOT_CONFIGURED",
        ),
        (
            json!({"sha256":sha256,"names":names,"confirmation":"REBUILD"}),
            422,
            "INVALID_WANDB_REBUILD_REQUEST",
        ),
        (
            json!({"sha256":"0".repeat(64),"names":names,"confirmation":exact}),
            422,
            "WANDB_REBUILD_DIGEST_MISMATCH",
        ),
        (
            json!({"sha256":sha256,"names":oversized,"confirmation":exact}),
            413,
            "WANDB_REBUILD_LIST_TOO_LARGE",
        ),
    ] {
        let request = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header("authorization", format!("Bearer {TOKEN}"))
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app(
            Auth {
                token: TOKEN.into(),
            },
            state.api.clone(),
        )
        .oneshot(request)
        .await
        .unwrap();
        assert_eq!(response.status().as_u16(), status, "{code}");
        assert_eq!(response.headers()["x-ml-expd-error-code"], code);
    }
}
/// A server with no object store behind an executor says so in the one code a
/// client takes to mean "send through the server", and only to an authorized caller.
#[tokio::test]
async fn direct_upload_routes_are_authorized_and_refuse_an_executor_with_no_object_store() {
    let (_temp, state) = http_effect::tests::state();
    let asset = format!("asset.{}", "a".repeat(64));
    // Without a CRC-64, as an older client asks, the same refusal sends it the
    // other way before it has sent anything.
    for (route, body) in ["upload-ticket", "part-uploaded"]
        .into_iter()
        .flat_map(|route| {
            [
                (route, json!({"part":0,"sha256":"b".repeat(64),"crc64":1})),
                (route, json!({"part":0,"sha256":"b".repeat(64)})),
            ]
        })
    {
        let uri = format!("/api/projects/demo/datasets/slurm/{asset}/{route}");
        let body = body.to_string();
        for (token, status, code) in [
            (None, 401, None),
            (Some("wrong"), 401, None),
            (Some(TOKEN), 422, Some("DATASET_DIRECT_UPLOAD_UNSUPPORTED")),
        ] {
            let mut request = Request::builder().method(Method::POST).uri(&uri);
            if let Some(token) = token {
                request = request.header("authorization", format!("Bearer {token}"));
            }
            let response = app(
                Auth {
                    token: TOKEN.into(),
                },
                state.api.clone(),
            )
            .oneshot(request.body(Body::from(body.clone())).unwrap())
            .await
            .unwrap();
            assert_eq!(response.status().as_u16(), status, "{route} {token:?}");
            if let Some(code) = code {
                assert_eq!(response.headers()["x-ml-expd-error-code"], code);
            }
        }
    }
}
#[tokio::test]
async fn reads_are_authenticated_and_other_methods_are_refused() {
    for (method, authorization, expected) in [
        (Method::GET, false, StatusCode::UNAUTHORIZED),
        (Method::GET, true, StatusCode::OK),
        (Method::POST, true, StatusCode::METHOD_NOT_ALLOWED),
    ] {
        let mut request = Request::builder().method(method).uri("/api/readiness");
        if authorization {
            request = request.header("authorization", format!("Bearer {TOKEN}"));
        }
        let response = app(
            Auth {
                token: TOKEN.into(),
            },
            None,
        )
        .oneshot(request.body(Body::empty()).unwrap())
        .await
        .unwrap();
        assert_eq!(response.status(), expected);
    }
}
#[tokio::test]
async fn duplicate_authorization_headers_are_rejected() {
    let mut request = Request::builder()
        .uri("/api/readiness")
        .header("authorization", format!("Bearer {TOKEN}"))
        .body(Body::empty())
        .unwrap();
    let value = request.headers().get("authorization").unwrap().clone();
    request.headers_mut().append("authorization", value);
    let response = app(
        Auth {
            token: TOKEN.into(),
        },
        None,
    )
    .oneshot(request)
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}
#[test]
fn token_file_validation_is_safe() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("token");
    ml_exp_io::write_atomic(&path, TOKEN.as_bytes(), true).unwrap();
    assert!(Auth::load(&path).is_ok());
    ml_exp_io::write_atomic(&path, b"short", false).unwrap();
    assert!(Auth::load(&path).is_err());
    for token in [
        format!("{}\0", TOKEN),
        format!("{}密码", TOKEN),
        format!("{}\u{7}", TOKEN),
    ] {
        ml_exp_io::write_atomic(&path, token.as_bytes(), false).unwrap();
        assert!(Auth::load(&path).is_err());
    }
}

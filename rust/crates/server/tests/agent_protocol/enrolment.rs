//! A pool executor that an agent creates by joining it.
use super::*;

#[tokio::test]
async fn a_refused_first_registration_leaves_the_executor_usable() {
    let f = setup();
    let (st, token) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/tokens",
        ADMIN_TOKEN,
        Some(json!({"executor_prefix": "lab-", "work_root": "/work", "ephemeral": false})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let token = token["token"].as_str().unwrap();
    let join = |work_root| {
        let request = sample_register("lab-box", "box", "NVIDIA L4", work_root);
        call_json(
            &f.router,
            Method::POST,
            "/api/agent/v1/register",
            token,
            Some(request),
        )
    };
    let (st, _) = join("/elsewhere").await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    let (st, joined) = join("/work").await;
    assert_eq!(st, StatusCode::OK, "{joined}");

    let (st, started) = call_json(
        &f.router,
        Method::POST,
        "/api/exec",
        ADMIN_TOKEN,
        Some(json!({"executor": "lab-box", "command": ["nvidia-smi"]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{started}");
    assert_eq!(started["state"], "QUEUED");
}

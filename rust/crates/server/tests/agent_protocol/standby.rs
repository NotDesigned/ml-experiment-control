//! Provisioner standby.
use super::*;

#[tokio::test]
async fn provisioner_standby_heartbeat_and_tpu_auto_enrollment_work() {
    let f = setup();

    // 1. Create a `colab-` prefix token.
    let (st, tok_resp) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/tokens",
        ADMIN_TOKEN,
        Some(json!({
            "executor_prefix": "colab-",
            "work_root": "/content/ml-exp",
            "max_gpus": 1,
            "max_cpus": 16,
            "max_memory_gb": 128,
            "ephemeral": true,
            "max_sessions": 4
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let agent_token = tok_resp["token"].as_str().unwrap().to_owned();

    // 2. Operator provisioner (`google-colab-cli`) sends STANDBY heartbeat for GPU & TPU executors.
    let (st, hb) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/provisioner/heartbeat",
        ADMIN_TOKEN,
        Some(json!({
            "provider": "google-colab-cli",
            "executors": ["colab-tpu-v5e1", "colab-h100"],
            "balance_cu": 98.5,
            "usage_rate_hr": 5.37,
            "active_vms": 0,
            "max_vms": 2,
            "ttl_secs": 60
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "hb={hb}");
    assert_eq!(hb["ok"], true);
    assert_eq!(
        hb["enrolled_executors"],
        json!(["colab-tpu-v5e1", "colab-h100"])
    );

    // 3. Capacity immediately reports STANDBY + available + live Compute Units telemetry!
    let cap = f
        .cloud
        .capacity("colab-tpu-v5e1", false, "2026-12-08T18:45:00Z")
        .unwrap();
    assert_eq!(cap["status"], "STANDBY");
    check_listing_hint(&f, "colab-tpu-v5e1", false).await;
    assert_eq!(cap["availability"], "available");
    assert_eq!(cap["data"]["agent"]["autoscale_ready"], true);
    assert_eq!(
        cap["data"]["agent"]["provisioner"]["provider"],
        "google-colab-cli"
    );
    assert_eq!(cap["data"]["agent"]["provisioner"]["balance_cu"], 98.5);

    // 4. Agent token CANNOT call operator provisioner heartbeat (strict 401 isolation).
    let (st, _) = call_json(
        &f.router,
        Method::POST,
        "/api/agents/provisioner/heartbeat",
        &agent_token,
        Some(json!({
            "provider": "rogue",
            "executors": ["colab-tpu-v5e1"]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // 5. Register a Colab TPU v6e1 with `executor_id: "auto"` -> auto-enrolls `colab-tpu-v6e1`!
    let (st, reg) = call_json(
        &f.router,
        Method::POST,
        "/api/agent/v1/register",
        &agent_token,
        Some(sample_register(
            "auto",
            "colab-tpu-host",
            "Google TPU v6e1",
            "/content/ml-exp",
        )),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "reg={reg}");
    assert_eq!(reg["executor_id"], "colab-tpu-v6e1");
    let cap_v6 = f
        .cloud
        .capacity("colab-tpu-v6e1", false, "2026-12-08T18:45:00Z")
        .unwrap();
    assert_eq!(cap_v6["status"], "ONLINE");
    assert_eq!(
        cap_v6["data"]["agent"]["gpu_models"],
        json!(["Google TPU v6e1"])
    );
}

//! Datasets shared with an agent.
use super::*;

#[test]
fn agent_shared_datasets_populate_datasets_json_and_keep_host_path_forwarding() {
    let digest = format!("sha256:{}", "e".repeat(64));
    let agent_runtime =
        agent::prebuilt_runtime("local-5090", "rgdn", Some(&digest), false).unwrap();
    let agent_run_root = "/home/u/.local/share/ml-exp-agent/runs";
    let agent_data_root = "/home/u/.local/share/ml-exp-agent/datasets";
    let target = helper::Target {
        backend_id: "local-5090".into(),
        profile_sha256: digest.clone(),
        storage_scope: digest.clone(),
    };
    let request: run::Create = serde_json::from_value(json!({
        "run_id": "train-5090",
        "runtime_id": agent_runtime.runtime_id,
        "executor": "local-5090",
        "command": ["python", "train.py"],
        "resources": {"gpus": 1, "cpus": 8, "memory_gb": 32},
        "walltime_seconds": 3600,
        "seed": 0,
        "code_source_id": format!("source.{}", "1".repeat(64)),
        "shared_data": ["fineweb_500m"],
        "env": {"ML_EXP_PATH_PREPEND": "/opt/venv/bin"}
    }))
    .unwrap();
    let mut docs = run::documents(
        "demo",
        &request,
        &agent_runtime,
        run::Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            profile_sha256: &digest,
            tracking_route: &json!({"enabled": false}),
            target: &target,
            run_root: agent_run_root,
            data_root: agent_data_root,
            datasets: &[],
            checkpoint: None,
            checkpoint_source_scope: None,
        },
        "2026-12-11T01:30:00Z",
    )
    .unwrap();
    let storage = json!({
        "mount": "/home/u/.local/share/ml-exp-agent",
        "runs": agent_run_root,
        "datasets": agent_data_root
    });
    docs.run["native_cloud"]["storage"] = storage.clone();
    docs.attempt["native_cloud"]["storage"] = storage;
    docs.run["native_cloud"]["worker_sha256"] = json!(agent_runtime.worker_sha256);
    docs.attempt["native_cloud"]["worker_sha256"] = json!(agent_runtime.worker_sha256);
    let resolved_shared = json!({"fineweb_500m": "/home/u/work/R-GDN/data/fineweb_500m"});
    docs.run["native_cloud"]["shared_datasets"] = resolved_shared.clone();
    docs.attempt["native_cloud"]["shared_datasets"] = resolved_shared;

    let binding = crate::first_submission::native::Binding {
        project: "demo".into(),
        run_id: "train-5090".into(),
        attempt_id: "attempt-001".into(),
        project_sha256: digest.clone(),
        run_sha256: helper::sha256_bytes(&serde_json::to_vec(&docs.run).unwrap()),
        attempt_sha256: helper::sha256_bytes(&serde_json::to_vec(&docs.attempt).unwrap()),
        source_receipt_sha256: digest.clone(),
        backend_config_sha256: digest,
    };
    let exec = run::execution(
        &docs.run,
        &docs.attempt,
        binding,
        &agent_runtime,
        agent_run_root,
        &"0".repeat(32),
        pai::Allocation::Guaranteed,
        exchange::Channel {
            url: "https://api.example/api/worker-exchange/demo/train-5090/attempt-001".into(),
            token: "f".repeat(64),
        },
    )
    .unwrap();
    let pkg = exec.package().unwrap();
    assert_eq!(
        pkg.manifest
            .environment
            .get("DATASETS_JSON")
            .map(String::as_str),
        Some(r#"{"fineweb_500m":"/home/u/work/R-GDN/data/fineweb_500m"}"#)
    );
    assert_eq!(
        pkg.manifest
            .environment
            .get("SHARED_DATASETS_JSON")
            .map(String::as_str),
        Some(r#"{"fineweb_500m":"/home/u/work/R-GDN/data/fineweb_500m"}"#)
    );
    assert_eq!(
        pkg.manifest
            .environment
            .get("ML_EXP_SHARED_FINEWEB_500M")
            .map(String::as_str),
        Some("/home/u/work/R-GDN/data/fineweb_500m")
    );
    assert!(pkg.config.runtime_environment.iter().any(|k| k == "PATH"));
    assert!(
        pkg.config
            .runtime_environment
            .iter()
            .any(|k| k == "VIRTUAL_ENV")
    );
}

#[test]
fn only_observations_promise_that_a_failed_response_had_no_effect() {
    let schema = super::schema_document();
    let responses = |name: &str| {
        schema["paths"][format!("/api/submissions/{{identity}}/{name}")]["post"]["responses"]
            .clone()
    };
    for name in ["collect", "acknowledge"] {
        let text = responses(name).to_string();
        assert!(text.contains("do not repeat execution"), "{name}");
        assert!(!text.contains("no scheduler effect"), "{name}");
        assert!(!text.contains("no Action or scheduler mutation"), "{name}");
    }
    for name in ["refresh", "checkpoint"] {
        assert_eq!(
            responses(name)["500"]["description"],
            "Observation response failed; no scheduler effect was requested"
        );
    }
}
#[test]
fn native_contract_declares_narrow_lifecycle_posts_and_exact_read_identity() {
    let schema = super::schema_document();
    let paths = schema["paths"].as_object().unwrap();
    for (path, operations) in paths {
        if matches!(
            path.as_str(),
            "/api/projects"
                | "/api/debug"
                | "/api/feedback"
                | "/api/projects/{project}/runtimes"
                | "/api/projects/{project}/datasets/{executor}"
                | "/api/projects/{project}/dataset-aliases"
        ) || path.ends_with("/diagnostic")
        {
            assert_eq!(operations.as_object().unwrap().len(), 2);
            assert!(operations.get("get").is_some());
            assert!(operations.get("post").is_some());
        } else if path.contains("/datasets/") && path.contains("/parts/") {
            assert_eq!(operations.as_object().unwrap().len(), 1);
            assert!(operations.get("put").is_some());
        } else if path.starts_with("/api/project-lifecycle/")
            || path.starts_with("/api/admin/") && !path.ends_with("/maintenance/{identity}")
            || path.starts_with("/api/worker-exchange/")
                && !path.ends_with("/status")
                && !path.ends_with("/package")
                && !path.ends_with("/code")
                && !path.ends_with("/code-content")
                && !path.ends_with("/worker")
            || path.starts_with("/api/dataset-exchange/")
            || path.ends_with("/refresh")
            || path == "/api/debug/{identity}/stop"
            || path == "/api/debug/{identity}/delete"
            || path.ends_with("/experiment-preparations")
            || path.ends_with("/continue")
            || path.ends_with("/auto-submit")
            || path.ends_with("/publish")
            || path.ends_with("/download-ticket")
            || path.ends_with("/upload-ticket")
            || path.ends_with("/part-uploaded")
            || path.ends_with("/import-oss")
            || path.contains("/runtimes/")
                && (path.ends_with("/execute")
                    || path.ends_with("/reconcile")
                    || path.ends_with("/materialize"))
            || path.ends_with("/submissions") && !path.starts_with("/api/experiments/")
            || path.ends_with("/datasets/{executor}/{asset}/complete")
            || path == "/api/projects/{project}/runs"
            || path == "/api/projects/{project}/local-runs"
            || path == "/api/local-runs/{project}/{run}/metrics"
            || path.ends_with("/derived-metrics")
            || path.ends_with("/wandb-rebuilds")
            || path == "/api/runs/{project}/{run}/attempts/{attempt}/archive-final"
            || path.ends_with("/workspace-sync")
            || path.ends_with("/purge-state")
            || path.ends_with("/keep-state")
            || path.ends_with("/continue-run")
            || path.starts_with("/api/submissions/")
                && path != "/api/submissions/{identity}"
                && path != "/api/submissions/{identity}/progress"
                && !path.contains("/artifacts")
                && path != "/api/submissions/{action}/sync/{request}"
        {
            assert_eq!(operations.as_object().unwrap().len(), 1);
            assert!(operations.get("post").is_some());
        } else {
            assert_eq!(operations.as_object().unwrap().len(), 1);
            assert!(operations.get("get").is_some());
        }
        if path.starts_with("/api/worker-exchange/") {
            assert_eq!(
                operations[if path.ends_with("/status")
                    || path.ends_with("/package")
                    || path.ends_with("/code")
                    || path.ends_with("/code-content")
                    || path.ends_with("/worker")
                {
                    "get"
                } else {
                    "post"
                }]["security"],
                serde_json::json!([{"attemptCapability":[]}])
            );
        } else if path.starts_with("/api/dataset-exchange/") {
            assert_eq!(
                operations["post"]["security"],
                serde_json::json!([{"datasetCapability":[]}])
            );
        }
    }
    for path in [
        "/api/executors",
        "/api/backends/{executor}/capacity",
        "/api/projects/{project}/experiment-preparations",
        "/api/projects/{project}/runtimes",
        "/api/debug",
        "/api/admin/maintenance/{identity}",
        "/api/worker-exchange/{project}/{run}/{attempt}",
        "/api/worker-exchange/{project}/{run}/{attempt}/startup-failure",
        "/api/projects/{project}/local-runs",
        "/api/local-runs/{project}/{run}",
        "/api/local-runs/{project}/{run}/metrics",
        "/api/runs/{project}/{run}/attempts/{attempt}/derived-metrics",
        "/api/runs/{project}/{run}/attempts/{attempt}/wandb-rebuilds",
    ] {
        assert!(paths.contains_key(path), "missing native contract: {path}");
    }
    assert!(paths.contains_key("/api/attempts/{project}/{identity}/metrics"));
    assert!(paths.contains_key("/api/runs/{project}/{run}/attempts/{attempt}/collection"));
    // A reference to a removed component would leave the contract unresolvable.
    assert!(!schema.to_string().contains("parameters/protocol"));
    let health = super::health_document(1, "isolated", true, false, None, None);
    assert!(
        !health["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "project-lifecycle.v1")
    );
    // Checkpoint GETs need a submission or cloud service behind them.
    assert!(
        !health["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "checkpoint-record-read.v1")
    );
    let lifecycle = super::health_document(1, "isolated", true, true, None, None);
    assert!(
        lifecycle["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "project-lifecycle.v1")
    );
    assert_eq!(lifecycle["scheduler_mutations"], false);

    // Guard against OpenAPI drift for newly added Run / W&B / storage endpoints.
    assert!(paths.contains_key("/api/storage"));
    let run_props = &paths["/api/projects/{project}/runs"]["post"]["requestBody"]["content"]["application/json"]
        ["schema"]["properties"];
    for key in [
        "keep_state",
        "auto_purge_state_on_success",
        "checkpoint_glob",
        "checkpoint_archive",
        "no_checkpoints",
        "retry_on_preempt",
        "max_continuations",
        "drain_grace_seconds",
        "stall_timeout_seconds",
        "resume_state_from",
    ] {
        assert!(
            run_props.get(key).is_some(),
            "OpenAPI Run schema missing field `{key}`"
        );
    }
    assert!(
        run_props["wandb"]["properties"]
            .get("resume_from")
            .is_some()
    );
}

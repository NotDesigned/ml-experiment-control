//! Compiled jobs, resources and mounts.
use super::*;

pub(super) fn compiled_with_worker(
    code: Option<&str>,
    attempt: &str,
    checkpoint: Option<&Value>,
    worker: Option<&str>,
) -> (Value, action::Execution) {
    let runtime = run::Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id: job().source_id,
        image: job().image,
        source_dir: "/workspace".into(),
        worker_path: "/opt/ml-expd/worker".into(),
        worker_sha256: format!("sha256:{}", "d".repeat(64)),
        prebuilt: false,
        name: None,
        default: false,
    };
    let mut request = json!({"run_id":"train","runtime_id":runtime.runtime_id,"executor":"pai-h200",
        "command":["python","train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},
        "walltime_seconds":3600,"seed":42,"env":{"PYTHONPATH":"src"}});
    if let Some(code) = code {
        request["code_source_id"] = json!(code);
    }
    if let Some(checkpoint) = checkpoint {
        request["resume_from"] = json!({"run_id":"earlier","attempt_id":"attempt-001",
            "checkpoint_id":checkpoint["checkpoint_id"]});
    }
    let request: run::Create = serde_json::from_value(request).unwrap();
    let digest = format!("sha256:{}", "a".repeat(64));
    let root = "/mnt/workspace/ml-expd/runs";
    let mut docs = run::documents(
        "demo",
        &request,
        &runtime,
        run::Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            profile_sha256: &digest,
            tracking_route: &json!({"enabled":false}),
            target: &helper::Target {
                backend_id: "pai-h200".into(),
                profile_sha256: digest.clone(),
                storage_scope: digest.clone(),
            },
            run_root: root,
            data_root: "/mnt/workspace/ml-expd/datasets",
            datasets: &[],
            checkpoint,
            checkpoint_source_scope: None,
        },
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    let storage = json!({"mount":"/mnt/workspace","runs":root,
        "datasets":"/mnt/workspace/ml-expd/datasets"});
    docs.run["native_cloud"]["storage"] = storage.clone();
    docs.attempt["native_cloud"]["storage"] = storage;
    if let Some(worker) = worker {
        docs.run["native_cloud"]["worker_sha256"] = json!(worker);
        docs.attempt["native_cloud"]["worker_sha256"] = json!(worker);
    }
    let mut attempt_document = docs.attempt.clone();
    if attempt != "attempt-001" {
        let first = crate::first_submission::native::Binding {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            project_sha256: digest.clone(),
            run_sha256: helper::sha256_bytes(&serde_json::to_vec(&docs.run).unwrap()),
            attempt_sha256: helper::sha256_bytes(&serde_json::to_vec(&docs.attempt).unwrap()),
            source_receipt_sha256: digest.clone(),
            backend_config_sha256: digest.clone(),
        };
        let request = crate::first_submission::native::retry::Request {
            confirmation: "RETRY action-0123456789abcdef".into(),
            resume_from: None,
            restart_from: Some(crate::first_submission::native::retry::StartFrom {
                run_id: "train".into(),
                attempt_id: "attempt-001".into(),
            }),
            max_gpu_hours: 1.,
            reason: "again".into(),
        };
        attempt_document = retry::plan(
            &docs.run,
            retry::Receipt {
                contract: retry::CONTRACT.into(),
                parent_action: "action-0123456789abcdef".into(),
                parent_binding: first,
                parent_job_sha256: digest.clone(),
                termination: JobObservation {
                    job_id: "dlc-original".into(),
                    provider_state: "Failed".into(),
                    state: crate::state::RunState::Failed,
                    queue: None,
                },
                request_sha256: request.identity("action-0123456789abcdef").unwrap(),
                request,
                reserved_gpu_seconds: 3600,
                created_at: "2026-10-31T00:00:03Z".into(),
                fallback_resources: None,
                fallback_allocation: None,
                resume_state_from: None,
                parent_resume_from: None,
            },
            &Value::Null,
        )
        .unwrap();
    }
    let binding = crate::first_submission::native::Binding {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: attempt.into(),
        project_sha256: digest.clone(),
        run_sha256: helper::sha256_bytes(&serde_json::to_vec(&docs.run).unwrap()),
        attempt_sha256: helper::sha256_bytes(&serde_json::to_vec(&attempt_document).unwrap()),
        source_receipt_sha256: digest.clone(),
        backend_config_sha256: digest.clone(),
    };
    let execution = run::execution(
        &docs.run,
        &attempt_document,
        binding,
        &runtime,
        root,
        &"0".repeat(32),
        pai::Allocation::Guaranteed,
        exchange::Channel {
            url: format!("https://api.example/api/worker-exchange/demo/train/{attempt}"),
            token: "e".repeat(64),
        },
    )
    .map_err(|error| error.0)
    .unwrap();
    (docs.run, execution)
}

#[test]
fn a_retry_of_a_resumed_run_compiles_the_same_restore_and_a_plain_run_starts_from_zero() {
    let state_root = "/mnt/workspace/ml-expd/runs/demo/earlier/attempt-001/state";
    let context = crate::checkpoints::Context {
        project: "demo".into(),
        run_id: "earlier".into(),
        attempt_id: "attempt-001".into(),
        source_id: job().source_id,
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("sha256:{}", "a".repeat(64)),
        state_root: state_root.into(),
    };
    let ready = json!({"step":4,"files":[
        {"path":"checkpoints/step-4/state.bin","bytes":7,"sha256":"a".repeat(64)}
    ]});
    let mut document = crate::checkpoints::document(&context, &ready).unwrap();
    document["status"] = json!("REGISTERED");
    document["verification"] = json!("worker-sha256");
    document["registered_at"] = json!("2026-10-29T00:00:00Z");
    let resume = |attempt: &str| {
        let (_, execution) = compiled_from(None, attempt, Some(&document));
        execution.package().unwrap().manifest.environment
    };
    assert_eq!(resume("attempt-001")["RESUME_STEP"], "4");
    let retried = resume("attempt-002");
    assert_eq!(retried["RESUME_STEP"], "4");
    assert_eq!(retried["RESUME_CHECKPOINT_ID"], document["checkpoint_id"]);
    assert_eq!(
        retried["RESUME_DIR"],
        format!("{state_root}/checkpoints/step-4")
    );
    let (_, plain) = compiled(None, "attempt-002");
    let plain = plain.package().unwrap();
    assert!(plain.config.checkpoint_restore.is_none());
    assert!(!plain.manifest.environment.contains_key("RESUME_STEP"));
}

#[test]
fn delivered_code_moves_only_the_working_directory_and_is_per_attempt() {
    let code = format!("source.{}", "c".repeat(64));
    let (plain_run, plain) = compiled(None, "attempt-001");
    let plain = plain.package().unwrap();
    assert_eq!(plain.manifest.workdir, "/workspace");
    assert!(plain.code_source_id.is_none());
    assert!(!plain.manifest.environment.contains_key("SOURCE_DIR"));
    assert!(plain_run.get("code_source_id").is_none());
    assert!(
        plain_run["evaluation"]["protocol"]
            .get("code_source_id")
            .is_none()
    );
    assert!(
        !serde_json::to_string(&plain)
            .unwrap()
            .contains("code_source_id"),
        "absent means the frozen package keeps its old bytes"
    );

    let (run, first) = compiled(Some(&code), "attempt-001");
    let first = first.package().unwrap();
    let expected = "/mnt/workspace/ml-expd/runs/demo/train/attempt-001/code";
    assert_eq!(first.manifest.workdir, expected);
    assert_eq!(first.config.workdir.to_str().unwrap(), expected);
    assert_eq!(first.manifest.environment["SOURCE_DIR"], expected);
    assert_eq!(first.manifest.environment["PYTHONDONTWRITEBYTECODE"], "1");
    assert_eq!(first.manifest.environment["PYTHONPATH"], "src");
    assert_eq!(first.code_source_id.as_deref(), Some(code.as_str()));
    // The same image: only the source the Run names for its code differs.
    assert_eq!(run["source_id"], plain_run["source_id"]);
    assert_eq!(run["container"], plain_run["container"]);
    assert_eq!(run["code_source_id"], code);
    assert_eq!(run["evaluation"]["protocol"]["code_source_id"], code);
    assert_ne!(
        run["evaluation"]["protocol_id"],
        plain_run["evaluation"]["protocol_id"]
    );

    // A retry keeps the code and gets a directory of its own.
    let (_, second) = compiled(Some(&code), "attempt-002");
    let second = second.package().unwrap();
    assert_eq!(
        second.manifest.workdir,
        "/mnt/workspace/ml-expd/runs/demo/train/attempt-002/code"
    );
    assert_eq!(second.code_source_id.as_deref(), Some(code.as_str()));

    // A package altered after compiling cannot pass as one that was compiled.
    let mut moved = first.clone();
    moved.manifest.workdir = "/workspace".into();
    assert!(moved.validate().is_err());
    let mut unset = first.clone();
    unset.manifest.environment.remove("PYTHONDONTWRITEBYTECODE");
    assert!(unset.validate().is_err());
}

#[test]
fn dlc_resources_idle_permission_personal_mounts_and_frozen_ownership_are_explicit() {
    let p = pai();
    let job = job();
    for allocation in [
        pai::Allocation::Guaranteed,
        pai::Allocation::AllowIdle,
        pai::Allocation::IdleOnly,
    ] {
        let request = p.create_request(&job, allocation).unwrap();
        request.validate().unwrap();
        let body = request.body.unwrap();
        assert_eq!(body["JobMaxRunningTimeMinutes"], 1440);
        assert_eq!(body["Priority"], 5);
        assert_eq!(
            body["Settings"]["EnableTideResource"],
            allocation != pai::Allocation::Guaranteed
        );
        assert_eq!(body["Settings"]["OversoldType"], allocation.oversold());
        assert_eq!(body["JobSpecs"][0]["OversoldType"], allocation.oversold());
        assert_eq!(body["JobSpecs"][0]["RestartPolicy"], "Never");
        assert_eq!(body["JobSpecs"][0]["UseSpotInstance"], false);
        assert!(
            body["JobSpecs"][0]["ResourceConfig"]
                .get("GPUType")
                .is_none()
        );
        assert_eq!(body["DataSources"].as_array().unwrap().len(), 3);
        assert_eq!(body["DataSources"][0]["MountPath"], "/mnt/workspace");
        // A job may publish a model or a dataset for all users.
        for (index, path) in [(1, "/mnt/models"), (2, "/mnt/datasets")] {
            assert_eq!(body["DataSources"][index]["MountPath"], path);
            assert_eq!(body["DataSources"][index]["MountAccess"], "RW");
        }
    }
    // Find asks for the exact name, not the default fuzzy match, and all of history.
    let list = p.list(&job, 1).unwrap();
    assert_eq!(list.query["DisplayName"], job.name().unwrap());
    assert_eq!(list.query["DisplayNameSearchMode"], "term");
    assert_eq!(list.query["StartTime"], "2020-01-01T00:00:00Z");
    let row = json!({"JobId":"dlc1","WorkspaceId":253,"ResourceId":p.quota_id,"DisplayName":job.name().unwrap(),"Settings":{"Tags":job.tags(&p.scope().unwrap()).unwrap()},"Status":"Queuing"});
    p.validate_job(&row, &job, Some("dlc1")).unwrap();
    let mut preempted_row = row.clone();
    preempted_row["Status"] = json!("Failed");
    preempted_row["ReasonCode"] = json!("OversoldResourcePreempted");
    assert_eq!(
        p.validate_job(&preempted_row, &job, Some("dlc1"))
            .unwrap()
            .state,
        crate::state::RunState::Preempted
    );
    let mut code_failed = row.clone();
    code_failed["Status"] = json!("Failed");
    code_failed["ReasonCode"] = json!("ContainerExitCodeNonZero");
    assert_eq!(
        p.validate_job(&code_failed, &job, Some("dlc1"))
            .unwrap()
            .state,
        crate::state::RunState::Failed
    );
    let mut stopping = row.clone();
    stopping["Status"] = json!("Stopping");
    let stopping_obs = p.validate_job(&stopping, &job, Some("dlc1")).unwrap();
    assert_eq!(stopping_obs.state, crate::state::RunState::Running);
    assert_eq!(stopping_obs.provider_state, "Stopping");
    for stopped_status in ["Stopped", "StoppedReserving", "Terminated"] {
        let mut stopped = row.clone();
        stopped["Status"] = json!(stopped_status);
        assert_eq!(
            p.validate_job(&stopped, &job, Some("dlc1")).unwrap().state,
            crate::state::RunState::Cancelled,
            "{stopped_status}"
        );
    }
    let mut bad = row.clone();
    bad["Settings"]["Tags"]["ml-expd.attempt"] = json!("attempt-002");
    assert!(p.validate_job(&bad, &job, Some("dlc1")).is_err());
    let mut bad = p.clone();
    bad.storage.as_mut().unwrap().role_arn = "acs:ram::12345:role/pai-data-someone-else".into();
    assert!(
        bad.create_request(&job, pai::Allocation::Guaranteed)
            .is_err()
    );
    let mut bad = job.clone();
    bad.max_time_seconds = 86401;
    assert!(p.create_request(&bad, pai::Allocation::Guaranteed).is_err());
    let queue = json!({"TotalCount":1,"Workloads":[{"WorkloadId":"dlc1","WorkspaceId":"253","QuotaId":"quota1","WorkloadType":"dlc","Position":3,"Reason":"{\"CodeType\":\"ConfigRule\",\"Code\":\"roleMaximumResource\",\"Reason\":\"GPU: 8 limited by role\"}"}]});
    let detail = p.validate_queue(&queue, "dlc1").unwrap().unwrap();
    assert_eq!(detail.code.as_deref(), Some("roleMaximumResource"));
    assert_eq!(detail.position, Some(3));
    assert!(p.validate_queue(&queue, "dlc-foreign").is_err());
}

#[test]
fn a_job_that_pai_stopped_at_its_time_limit_says_so() {
    let (p, job) = (pai(), job());
    let seen = |status: &str, finished: &str| {
        let row = json!({"JobId":"dlc1","WorkspaceId":253,"ResourceId":p.quota_id,
            "DisplayName":job.name().unwrap(),"Settings":{"Tags":job.tags(&p.scope().unwrap()).unwrap()},
            "Status":status,"GmtRunningTime":"2026-12-24T08:00:00Z","GmtFinishTime":finished});
        let seen = p.validate_job(&row, &job, Some("dlc1")).unwrap();
        (seen.provider_state, seen.state)
    };
    // The job may run for a day.
    for (finished, provider_state) in [
        ("2026-12-25T08:00:20Z", pai::TIME_LIMIT),
        ("2026-12-25T07:59:30Z", pai::TIME_LIMIT),
        ("2026-12-25T07:30:00Z", "Stopped"),
        ("", "Stopped"),
    ] {
        let expected = (provider_state.to_owned(), crate::state::RunState::Cancelled);
        assert_eq!(seen("Stopped", finished), expected, "{finished}");
    }
    assert_eq!(
        seen("Succeeded", "2026-12-25T08:00:20Z"),
        ("Succeeded".to_owned(), crate::state::RunState::Succeeded)
    );
}

#[test]
fn readonly_diagnostic_mounts_do_not_change_plain_job_serialization() {
    let original = job();
    let plain = json!({
        "project":"demo", "run_id":"train", "attempt_id":"attempt-001",
        "submission_token":"a".repeat(32), "source_id":format!("source.{}", "b".repeat(64)),
        "image":format!("registry.example/team/image@sha256:{}", "c".repeat(64)),
        "command":["python", "train.py", "a'b\n$(do-not-run)"],
        "gpus":1, "cpus":8, "memory_gb":64, "max_time_seconds":86400, "priority":5
    });
    let value = serde_json::to_value(&original).unwrap();
    assert_eq!(value, plain);
    assert_eq!(
        canonical::protocol_identity(&value),
        canonical::protocol_identity(&plain)
    );
    let restored: Job = serde_json::from_value(plain).unwrap();
    assert!(!restored.read_only_storage);
    assert!(
        serde_json::to_value(&restored)
            .unwrap()
            .get("read_only_storage")
            .is_none()
    );

    let mut diagnostic = original;
    diagnostic.gpus = 0;
    diagnostic.cpus = 2;
    diagnostic.memory_gb = 4;
    diagnostic.max_time_seconds = 300;
    let mut readonly = diagnostic.clone();
    readonly.read_only_storage = true;
    assert_ne!(
        canonical::protocol_identity(&json!(readonly)),
        canonical::protocol_identity(&json!(diagnostic))
    );
    let profile = pai();
    let regular = profile
        .create_request(&diagnostic, pai::Allocation::Guaranteed)
        .unwrap()
        .body
        .unwrap();
    let protected = profile
        .create_request(&readonly, pai::Allocation::Guaranteed)
        .unwrap()
        .body
        .unwrap();
    assert_eq!(regular["DataSources"][0]["MountAccess"], "RW");
    assert!(
        protected["DataSources"]
            .as_array()
            .unwrap()
            .iter()
            .all(|mount| mount["MountAccess"] == "RO")
    );
    assert_eq!(
        protected["JobSpecs"][0]["ResourceConfig"],
        regular["JobSpecs"][0]["ResourceConfig"]
    );
    assert_eq!(protected["JobMaxRunningTimeMinutes"], 5);
    let mut no_storage = profile;
    no_storage.storage = None;
    assert!(
        no_storage
            .create_request(&readonly, pai::Allocation::Guaranteed)
            .is_err()
    );
}

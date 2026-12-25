use super::*;

mod compilation;
mod contracts;
mod oss_mounts;
mod quota;
mod shared_data;
use compilation::compiled_with_worker;

fn job() -> Job {
    Job {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        submission_token: "a".repeat(32),
        source_id: format!("source.{}", "b".repeat(64)),
        image: format!("registry.example/team/image@sha256:{}", "c".repeat(64)),
        command: vec![
            "python".into(),
            "train.py".into(),
            "a'b\n$(do-not-run)".into(),
        ],
        gpus: 1,
        cpus: 8,
        memory_gb: 64,
        max_time_seconds: 86400,
        priority: 5,
        read_only_storage: false,
        oss_mounts: BTreeMap::new(),
    }
}
fn pai() -> pai::Profile {
    pai::Profile {
        region: "us-southeast-1".into(),
        workspace_id: "253".into(),
        quota_id: "quota1".into(),
        max_gpus: 8,
        max_cpus: 200,
        max_memory_gb: 1600,
        gpu_type: None,
        storage: Some(pai::Storage {
            cpfs_uri: "bmcpfs://cpfs-example.us-southeast-1.cpfs.aliyuncs.com/".into(),
            workspace_user: "researcher".into(),
            role_arn: "acs:ram::12345:role/pai-data-researcher".into(),
        }),
        vpc: None,
    }
}
#[test]
fn sync_child_and_retry_tokens_are_deterministic_and_pinned() {
    let action = "action-0123456789abcdef";
    let request_id = "0123456789abcdef0123456789abcdef";
    let sync = exchange::Sync {
        request_id: request_id.into(),
        confirmation: format!("SYNC {action}"),
    };
    let child = sync.job(&job()).unwrap();
    assert_eq!(
        child.submission_token,
        sync.job(&job()).unwrap().submission_token
    );
    assert_eq!(child.submission_token, "d2f7b62b1d29c703c19418947d77d91f");
    let retry = exchange::SyncRetry {
        expected_failed_job_id: "dlc-failed-1".into(),
        confirmation: format!("RETRY SYNC {action} {request_id} dlc-failed-1"),
    };
    let again = retry.job(action, request_id, &job()).unwrap();
    assert_eq!(
        again.submission_token,
        retry
            .job(action, request_id, &job())
            .unwrap()
            .submission_token
    );
    assert_eq!(again.submission_token, "73fc8327354413352ef45f6c7bae564c");
    // A request id is 32 hex at the entry points. These pin the same two identity
    // inputs with non-ASCII text, which the encoder must also keep stable.
    let parent = "a".repeat(32);
    assert_eq!(
        canonical::digest(&json!(["native-cloud-sync.v1", parent, "模型😀"])).unwrap()[..32],
        *"d9db8ef910d65d7fc7d6fed308204c58"
    );
    assert_eq!(
        canonical::digest(&json!([
            "native-cloud-sync-retry.v1",
            action,
            "模型😀",
            "dlc-failed-1",
            parent
        ]))
        .unwrap()[..32],
        *"f2ed566dcc42a106065ca7985994c1e1"
    );
}
#[test]
fn cloud_run_authorship_launch_and_approval_preserve_science_and_exact_attempt() {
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
    let request:run::Create=serde_json::from_value(json!({"run_id":"train","runtime_id":runtime.runtime_id,"executor":"pai-h200","command":["python","train.py","'$(not-a-shell)'","中文"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},"walltime_seconds":3600,"seed":42})).unwrap();
    let p = format!("sha256:{}", "a".repeat(64));
    let s = format!("sha256:{}", "b".repeat(64));
    let profile = pai().scope().unwrap();
    let mut docs = run::documents(
        "demo",
        &request,
        &runtime,
        run::Authority {
            project_sha256: &p,
            source_receipt_sha256: &s,
            profile_sha256: &profile,
            tracking_route: &json!({"enabled":false}),
            target: &helper::Target {
                backend_id: "pai-h200".into(),
                profile_sha256: profile.clone(),
                storage_scope: format!(
                    "sha256:{}",
                    canonical::digest(
                        &json!({"profile":profile,"run_root":"/mnt/workspace/ml-expd/runs"})
                    )
                    .unwrap()
                ),
            },
            run_root: "/mnt/workspace/ml-expd/runs",
            data_root: "/mnt/workspace/ml-expd/datasets",
            datasets: &[],
            checkpoint: None,
            checkpoint_source_scope: None,
        },
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    let storage = json!({"mount":"/mnt/workspace","runs":"/mnt/workspace/ml-expd/runs",
        "datasets":"/mnt/workspace/ml-expd/datasets"});
    docs.run["native_cloud"]["storage"] = storage.clone();
    docs.attempt["native_cloud"]["storage"] = storage;
    let bound = |run: &Value, attempt: &Value| crate::first_submission::native::Binding {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        project_sha256: p.clone(),
        run_sha256: helper::sha256_bytes(&serde_json::to_vec(run).unwrap()),
        attempt_sha256: helper::sha256_bytes(&serde_json::to_vec(attempt).unwrap()),
        source_receipt_sha256: s.clone(),
        backend_config_sha256: profile.clone(),
    };
    let binding = bound(&docs.run, &docs.attempt);
    let channel = exchange::Channel {
        url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
        token: "e".repeat(64),
    };
    let compile = |run: &Value, attempt: &Value, binding, channel| {
        run::execution(
            run,
            attempt,
            binding,
            &runtime,
            "/mnt/workspace/ml-expd/runs",
            &"0".repeat(32),
            pai::Allocation::AllowIdle,
            channel,
        )
    };
    let execution = compile(&docs.run, &docs.attempt, binding.clone(), channel.clone()).unwrap();
    // The same logical request always compiles to the same Action identity.
    assert_eq!(
        compile(&docs.run, &docs.attempt, binding.clone(), channel.clone())
            .unwrap()
            .digest()
            .unwrap(),
        execution.digest().unwrap()
    );
    assert_eq!(
        &execution.job.command[..3],
        ["/opt/ml-expd/worker", "cloud-launch", "--package-url"]
    );
    let package = execution.package().unwrap();
    assert!(package.channel == channel);
    assert_eq!(
        package.storage.mount,
        std::path::Path::new("/mnt/workspace")
    );
    assert_eq!(package.manifest.argv, request.command);
    assert_eq!(package.manifest.identity.attempt_id, "attempt-001");
    assert!(
        package
            .config
            .attempt_root
            .ends_with("demo/train/attempt-001")
    );
    let approval = crate::first_submission::native::Approval {
        max_gpu_hours: 1.,
        reason: String::new(),
    };
    let plan = action::prepare(
        &execution,
        &approval,
        "2026-10-29T00:00:00Z",
        "2026-10-29T01:00:00Z",
    )
    .unwrap();
    assert!(!plan.to_string().contains(&"0".repeat(32)));
    action::validate(&plan, &execution).unwrap();
    // A provider job may be named after its token, so a recorded result may hold it.
    let mut settled = plan.clone();
    settled["execution"] = json!({"status":"VERIFIED","result":{"submission":{
        "backend":"pai-h200","backend_job_id":format!("ml-exp-{}", "0".repeat(32))}}});
    action::validate(&settled, &execution).unwrap();
    let mut mixed = docs.attempt.clone();
    mixed["seed"] = json!(43);
    assert!(compile(&docs.run, &mixed, binding.clone(), channel.clone()).is_err());
    // A channel for another Attempt never seals into this package.
    let foreign = exchange::Channel {
        url: "https://api.example/api/worker-exchange/demo/other/attempt-001".into(),
        token: "e".repeat(64),
    };
    assert!(compile(&docs.run, &docs.attempt, binding, foreign).is_err());
    // A Run authored without a storage plan has no package at all.
    let mut bare = docs.run.clone();
    bare["native_cloud"]
        .as_object_mut()
        .unwrap()
        .remove("storage");
    let mut bare_attempt = bare.clone();
    bare_attempt["attempt_id"] = json!("attempt-001");
    assert_eq!(
        compile(
            &bare,
            &bare_attempt,
            bound(&bare, &bare_attempt),
            channel.clone()
        )
        .err(),
        Some(Error("frozen cloud storage"))
    );
    // The storage plan stays bound to the Run root it was frozen with.
    let mut moved = docs.run.clone();
    moved["native_cloud"]["storage"]["runs"] = json!("/mnt/workspace/elsewhere/runs");
    let mut moved_attempt = moved.clone();
    moved_attempt["attempt_id"] = json!("attempt-001");
    assert_eq!(
        compile(
            &moved,
            &moved_attempt,
            bound(&moved, &moved_attempt),
            channel
        )
        .err(),
        Some(Error("cloud storage binding"))
    );
}
#[test]
fn cloud_authorship_refuses_dataset_manifests_over_their_budget() {
    let digest = format!("sha256:{}", "a".repeat(64));
    let target = helper::Target {
        backend_id: "pai-h200".into(),
        profile_sha256: digest.clone(),
        storage_scope: digest.clone(),
    };
    let data_root = "/mnt/workspace/ml-expd/datasets";
    let receipt = crate::datasets::oversized_receipt("demo", &target, data_root);
    let runtime = run::Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id: job().source_id,
        image: job().image,
        source_dir: "/workspace".into(),
        worker_path: "/opt/ml-expd/worker".into(),
        worker_sha256: digest.clone(),
        prebuilt: false,
        name: None,
        default: false,
    };
    let request: run::Create = serde_json::from_value(json!({"run_id":"train",
        "runtime_id":runtime.runtime_id,"executor":"pai-h200","command":["python","train.py"],
        "resources":{"gpus":1,"cpus":8,"memory_gb":64},"walltime_seconds":3600,"seed":42,
        "data":[{"name":"train","asset_id":receipt.asset_id}]}))
    .unwrap();
    let refused = run::documents(
        "demo",
        &request,
        &runtime,
        run::Authority {
            project_sha256: &digest,
            source_receipt_sha256: &digest,
            profile_sha256: &digest,
            tracking_route: &json!({"enabled":false}),
            target: &target,
            run_root: "/mnt/workspace/ml-expd/runs",
            data_root,
            datasets: std::slice::from_ref(&receipt),
            checkpoint: None,
            checkpoint_source_scope: None,
        },
        "2026-10-29T00:00:00Z",
    )
    .err()
    .unwrap();
    assert_eq!(refused.0, crate::datasets::ManifestsTooLarge::CAUSE);
}

/// One Run authored and compiled through the real functions.
fn compiled(code: Option<&str>, attempt: &str) -> (Value, action::Execution) {
    compiled_from(code, attempt, None)
}
fn compiled_from(
    code: Option<&str>,
    attempt: &str,
    checkpoint: Option<&Value>,
) -> (Value, action::Execution) {
    compiled_with_worker(code, attempt, checkpoint, None)
}

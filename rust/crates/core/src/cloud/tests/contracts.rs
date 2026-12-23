//! Stored identities and provider diagnostics.
use super::*;

#[test]
fn provider_diagnostics_select_reason_and_bound_tails_without_private_fields() {
    let view = pai::diagnostic_job(&json!({"Status":"Failed","ReasonCode":"JobFailed",
        "ReasonMessage":"pod exited","Settings":{"token":"private"},"UserCommand":"secret","Envs":{"KEY":"secret"}}));
    assert_eq!(view["provider_state"], "Failed");
    assert_eq!(view["reason_code"], "JobFailed");
    assert_eq!(view["reason_message"], "pod exited");
    assert!(view["sub_status"].is_null());
    assert!(!view.to_string().contains("secret"));
    assert!(!view.to_string().contains("private"));
    let pod = pai::diagnostic_pod(
        &json!({"PodId":"p1","Type":"Worker","Status":"Failed","Ip":"10.0.0.1"}),
    );
    assert_eq!(pod["pod_id"], "p1");
    assert!(!pod.to_string().contains("10.0.0.1"));
    assert_eq!(
        pai::diagnostic_tail(&json!(["a", "b", "c"]), 2),
        vec!["b".to_owned(), "c".to_owned()]
    );
    assert_eq!(pai::diagnostic_tail(&json!("a\nb"), 5).len(), 2);
    assert!(pai::diagnostic_tail(&Value::Null, 5).is_empty());
    let long = "x".repeat(10_000);
    let many = vec![long; 200];
    let tail = pai::diagnostic_tail(&json!(many), 200);
    assert!(tail.iter().all(|line| line.len() <= 4096));
    assert!(tail.iter().map(|line| line.len() + 1).sum::<usize>() <= 256 * 1024);
}

pub(super) fn recipe() -> build::Definition {
    build::Definition {
        source_id: format!("source.{}", "2".repeat(64)),
        executor: "dlc".into(),
        base_image: format!("registry.example/base@sha256:{}", "3".repeat(64)),
        dockerfile: "Dockerfile".into(),
    }
}

#[test]
fn a_stored_runtime_keeps_its_identity_and_a_new_one_no_longer_names_a_worker() {
    // Written out, because a Runtime already stored and built has exactly this ID.
    let worker = format!("sha256:{}", "d".repeat(64));
    assert_eq!(
        recipe().id("demo", &worker).unwrap(),
        "runtime.67501929549274141554354c79703bc0c4a6721ed5aca203e8ef6a6775b0b95c"
    );
    assert_eq!(
        recipe().id("demo", build::BOOTSTRAP).unwrap(),
        "runtime.cedceae7140394af7a554cc33f1e5c9320d090eadcdd8a3f1629113c53f83e4f"
    );
    assert!(recipe().id("demo", "anything else").is_err());
    assert!(recipe().id("demo", "worker-bootstrap.v2").is_err());
}

#[test]
fn a_run_on_a_bootstrapping_runtime_freezes_its_worker_and_any_other_is_unchanged() {
    let (run, execution) = compiled(None, "attempt-001");
    assert!(run["native_cloud"].get("worker_sha256").is_none());
    let image = format!("sha256:{}", "d".repeat(64));
    assert_eq!(execution.launch_package.worker_sha256, image);
    assert!(
        !serde_json::to_string(&*execution.launch_package)
            .unwrap()
            .contains("bootstrap")
    );
    assert_eq!(execution.job.command[0], "/opt/ml-expd/worker");
    // Frozen, it is what the package requires, on a retry as well: the command that
    // starts the job still names the worker in the image.
    let frozen = format!("sha256:{}", "e".repeat(64));
    for attempt in ["attempt-001", "attempt-002"] {
        let (run, execution) = compiled_with_worker(None, attempt, None, Some(&frozen));
        assert_eq!(run["native_cloud"]["worker_sha256"], frozen.as_str());
        assert_eq!(execution.launch_package.worker_sha256, frozen);
        assert_eq!(execution.job.command[0], "/opt/ml-expd/worker");
    }
}

#[test]
fn a_client_can_ask_after_a_bootstrap_version_it_does_not_know() {
    let later = recipe().offered_id("demo", "worker-bootstrap.v2").unwrap();
    assert_ne!(later, recipe().id("demo", build::BOOTSTRAP).unwrap());
    assert_eq!(
        recipe().offered_id("demo", build::BOOTSTRAP).unwrap(),
        recipe().id("demo", build::BOOTSTRAP).unwrap()
    );
    assert!(recipe().offered_id("demo", "something else").is_err());
}

/// What a worker in an already published image is asked to read. If this has to change, the
/// images out there cannot do it: raise `build::BOOTSTRAP`, which rebuilds them, and keep
/// recognising the old value. Adding a field fails to compile here, by design.
#[test]
fn the_bootstrap_contract_is_pinned() {
    use crate::{
        artifacts::FileReceipt,
        data_preparation,
        datasets::{self, import},
    };
    assert_eq!(build::BOOTSTRAP, "worker-bootstrap.v1");
    let digest = format!("sha256:{}", "a".repeat(64));
    let target = helper::Target {
        backend_id: "pai".into(),
        profile_sha256: digest.clone(),
        storage_scope: digest.clone(),
    };
    let file = FileReceipt {
        path: "f".into(),
        bytes: 1,
        sha256: digest.clone(),
    };
    let definition = datasets::Definition {
        sha256: digest.clone(),
        archive_bytes: 2,
        files: vec![file],
    };
    let data_channel = import::DataChannel {
        url: "https://x/d".into(),
        token: "t".into(),
    };
    let channel = exchange::Channel {
        url: "https://x/e".into(),
        token: "u".into(),
    };
    let config = import::Config {
        root: "/r".into(),
        target,
        project: "demo".into(),
        definition,
        source: import::Source::File { path: "/p".into() },
        timeout_seconds: 3,
    };
    let storage = launch::StorageLayout {
        mount: "/m".into(),
        runs: "/m/r".into(),
        datasets: "/m/d".into(),
    };
    let plan = data_preparation::Plan {
        contract: data_preparation::CONTRACT.into(),
        request: data_preparation::Request {
            script: "s".into(),
            interpreter: "python3".into(),
            arguments: vec!["a".into()],
            timeout_seconds: 4,
            expected_content_sha256: Some(digest.clone()),
        },
        source_id: "source".into(),
        image: "image".into(),
        cache_root: "/c".into(),
        mounted_root: "/m".into(),
        workdir: "/w".into(),
        env: BTreeMap::from([("K".to_owned(), "V".to_owned())]),
        require_cached: true,
    };
    assert_eq!(
        serde_json::to_value(&config).unwrap(),
        json!({"root":"/r","project":"demo","timeout_seconds":3,"source":{"kind":"file","path":"/p"},
            "target":{"backend_id":"pai","profile_sha256":digest,"storage_scope":digest},
            "definition":{"sha256":digest,"archive_bytes":2,
                "files":[{"path":"f","bytes":1,"sha256":digest}]}})
    );
    assert_eq!(
        serde_json::to_value(&data_channel).unwrap(),
        json!({"url":"https://x/d","token":"t"})
    );
    assert_eq!(
        serde_json::to_value(&channel).unwrap(),
        json!({"url":"https://x/e","token":"u"})
    );
    assert_eq!(
        serde_json::to_value(&storage).unwrap(),
        json!({"mount":"/m","runs":"/m/r","datasets":"/m/d"})
    );
    assert_eq!(
        serde_json::to_value(&plan).unwrap(),
        json!({"contract":data_preparation::CONTRACT,"source_id":"source","image":"image",
            "cache_root":"/c","mounted_root":"/m","workdir":"/w","env":{"K":"V"},
            "require_cached":true,"request":{"script":"s","interpreter":"python3",
                "arguments":["a"],"timeout_seconds":4,"expected_content_sha256":digest}})
    );
    // Written out with no `..`, so that a new field stops this compiling.
    let import::Config {
        root: _,
        target: _,
        project: _,
        definition: _,
        source,
        timeout_seconds: _,
    } = config;
    match source {
        import::Source::DatasetParts { channel: _ }
        | import::Source::ExchangeParts { channel: _ }
        | import::Source::File { path: _ }
        | import::Source::Https {
            url: _,
            allowed_hosts: _,
        } => {}
    }
    let import::DataChannel { url: _, token: _ } = data_channel;
    let exchange::Channel { url: _, token: _ } = channel;
    let launch::StorageLayout {
        mount: _,
        runs: _,
        datasets: _,
    } = storage;
    let data_preparation::Plan {
        contract: _,
        request,
        source_id: _,
        image: _,
        cache_root: _,
        mounted_root: _,
        workdir: _,
        env: _,
        require_cached: _,
    } = plan;
    let data_preparation::Request {
        script: _,
        interpreter: _,
        arguments: _,
        timeout_seconds: _,
        expected_content_sha256: _,
    } = request;
    // How the job's own launcher calls the image's worker, and how a job starts.
    let launcher = include_str!("../materialize.py");
    assert!(
        launcher
            .contains(r#"[worker, "data-import", "--config", path, "--bundle-output", archive]"#)
    );
    assert!(launcher.contains(
        r#"[worker, "data-copy", "--config", path, "--channel-json", channel, "--storage-json", storage]"#
    ));
    let (_, execution) = compiled(None, "attempt-001");
    assert_eq!(execution.job.command[1], "cloud-launch");
    assert_eq!(
        execution.job.command[2..]
            .iter()
            .step_by(2)
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["--package-url", "--package-token", "--package-sha256"]
    );
}

/// Stored Runs have no `scheduling` and ran guaranteed. Reading one must not change a
/// byte of it or what it asks for, and these hashes are bound into its Actions.
#[test]
fn a_stored_run_without_scheduling_keeps_its_hash_and_stays_guaranteed() {
    let (docs, request, compile) = stored_run(None);
    assert!(docs.run["native_cloud"].get("scheduling").is_none());
    assert_eq!(
        [
            request.identity("demo").unwrap(),
            helper::sha256_bytes(&serde_json::to_vec(&docs.run).unwrap()),
            helper::sha256_bytes(&serde_json::to_vec(&docs.attempt).unwrap()),
        ],
        [
            "sha256:db9d37e274e10ac9bb938ff02f228a08bb1b79e7d920e33203e6e87d6f7a9bc3",
            "sha256:c01ddeac059e774761ba32311d9426b92ab901c87aa7f4594501075d60ffd932",
            "sha256:b5f870cec9c3b88a3289680c207c6d8f4817c5676c72c16523543d6248738ce2",
        ]
    );
    assert_eq!(
        compile(pai::Allocation::default()).allocation,
        pai::Allocation::Guaranteed
    );
    // What reads a stored document keeps meaning guaranteed.
    assert_eq!(pai::Allocation::default(), pai::Allocation::Guaranteed);
    let partial: crate::first_submission::native::creation::Scheduling =
        serde_json::from_value(json!({"priority":3})).unwrap();
    assert_eq!(partial.allocation, pai::Allocation::Guaranteed);
}

#[test]
fn a_new_run_freezes_its_allocation_and_the_backend_setting_cannot_change_it() {
    assert_eq!(pai::Allocation::for_new_run(1), pai::Allocation::AllowIdle);
    assert_eq!(pai::Allocation::for_new_run(0), pai::Allocation::Guaranteed);
    let (docs, _, compile) = stored_run(Some(json!({"allocation":"allow_idle"})));
    assert_eq!(
        docs.run["native_cloud"]["scheduling"],
        json!({"allocation":"allow_idle","priority":5})
    );
    assert_eq!(
        docs.attempt["native_cloud"]["scheduling"],
        docs.run["native_cloud"]["scheduling"]
    );
    assert_eq!(
        compile(pai::Allocation::Guaranteed).allocation,
        pai::Allocation::AllowIdle
    );
    // The choice is part of the request's identity, so it makes a new Run.
    let (_, none, _) = stored_run(None);
    let (_, idle, _) = stored_run(Some(json!({"allocation":"allow_idle"})));
    let (_, guaranteed, _) = stored_run(Some(json!({"allocation":"guaranteed"})));
    let identity = |r: &run::Create| r.identity("demo").unwrap();
    assert_ne!(identity(&none), identity(&idle));
    assert_ne!(identity(&none), identity(&guaranteed));
    assert_ne!(identity(&idle), identity(&guaranteed));
}

#[allow(clippy::type_complexity)]
pub(super) fn stored_run(
    scheduling: Option<Value>,
) -> (
    crate::first_submission::native::creation::Documents,
    run::Create,
    impl Fn(pai::Allocation) -> action::Execution,
) {
    let runtime = run::Runtime {
        runtime_id: format!("runtime.{}", "1".repeat(64)),
        source_id: format!("source.{}", "2".repeat(64)),
        image: format!("registry.example/team/image@sha256:{}", "c".repeat(64)),
        source_dir: "/workspace".into(),
        worker_path: "/opt/ml-expd/worker".into(),
        worker_sha256: format!("sha256:{}", "d".repeat(64)),
        prebuilt: false,
        name: None,
        default: false,
    };
    let mut body = json!({"run_id":"train","runtime_id":runtime.runtime_id,"executor":"pai-h200",
        "command":["python","train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},
        "walltime_seconds":3600,"seed":42});
    if let Some(scheduling) = scheduling {
        body["scheduling"] = scheduling;
    }
    let request: run::Create = serde_json::from_value(body).unwrap();
    let project_sha = format!("sha256:{}", "a".repeat(64));
    let source_sha = format!("sha256:{}", "b".repeat(64));
    let profile = format!("sha256:{}", "5".repeat(64));
    let root = "/mnt/workspace/ml-expd/runs";
    let mut docs = run::documents(
        "demo",
        &request,
        &runtime,
        run::Authority {
            project_sha256: &project_sha,
            source_receipt_sha256: &source_sha,
            profile_sha256: &profile,
            tracking_route: &json!({"enabled":false}),
            target: &helper::Target {
                backend_id: "pai-h200".into(),
                profile_sha256: profile.clone(),
                storage_scope: format!("sha256:{}", "6".repeat(64)),
            },
            run_root: root,
            data_root: "/mnt/workspace/ml-expd/datasets",
            datasets: &[],
            checkpoint: None,
            checkpoint_source_scope: None,
        },
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    let storage = json!({"mount":"/mnt/workspace","runs":root,
        "datasets":"/mnt/workspace/ml-expd/datasets"});
    docs.run["native_cloud"]["storage"] = storage.clone();
    docs.attempt["native_cloud"]["storage"] = storage;
    let (run_doc, attempt_doc) = (docs.run.clone(), docs.attempt.clone());
    let compile = move |allocation| {
        let binding = crate::first_submission::native::Binding {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            project_sha256: project_sha.clone(),
            run_sha256: helper::sha256_bytes(&serde_json::to_vec(&run_doc).unwrap()),
            attempt_sha256: helper::sha256_bytes(&serde_json::to_vec(&attempt_doc).unwrap()),
            source_receipt_sha256: source_sha.clone(),
            backend_config_sha256: profile.clone(),
        };
        run::execution(
            &run_doc,
            &attempt_doc,
            binding,
            &runtime,
            root,
            &"0".repeat(32),
            allocation,
            exchange::Channel {
                url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
                token: "e".repeat(64),
            },
        )
        .unwrap()
    };
    (docs, request, compile)
}

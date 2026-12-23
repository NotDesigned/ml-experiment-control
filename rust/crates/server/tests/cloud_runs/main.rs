//! Public cloud authorship is exercised with real native stores and HTTP
//! routing. Credentials and images are synthetic; no provider call is made.
use ml_exp_core::{
    cloud::{pai, run::Runtime},
    first_submission::native::{Approval, creation::Request},
    sources::Policy,
};
use ml_exp_server::{
    backends::cloud::{
        adapter::{Adapter, Profile, Transport},
        outbox::Outbox,
        service::{Service, Settings},
    },
    read_config, sources,
};
use serde_json::{Value, json};
use std::{fs, io::Cursor, os::unix::fs::PermissionsExt, path::PathBuf, sync::Arc};

mod builder;
mod inventories;
mod preparations;
mod served;
use builder::check_builder_dispatch_evidence;
use inventories::Inventory;

mod edited_project;
use edited_project::check_running_attempt_after_project_edit;

fn private(path: &std::path::Path, value: &Value) {
    ml_exp_io::write_atomic(path, &serde_json::to_vec(value).unwrap(), true).unwrap();
}
fn archive() -> Vec<u8> {
    let encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let mut tar = tar::Builder::new(encoder);
    let mut header = tar::Header::new_gnu();
    let body = b"print('cloud fixture')\n";
    header.set_size(body.len() as u64);
    header.set_mode(0o500);
    header.set_cksum();
    tar.append_data(&mut header, "train.py", &body[..]).unwrap();
    tar.into_inner().unwrap().finish().unwrap()
}
/// Real stores and a synthetic provider profile. No provider is ever called.
struct Fixture {
    temp: tempfile::TempDir,
    registry: PathBuf,
    runs: PathBuf,
    settings: read_config::Settings,
    sources: Arc<sources::Service>,
    runtime: Runtime,
    profile: pai::Profile,
    config: Value,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let registry = temp.path().join("registry");
        read_config::initialize(&registry).unwrap();
        let project = temp.path().join("project.json");
        let runs = temp.path().join("runs");
        fs::create_dir(&runs).unwrap();
        private(
            &project,
            &json!({"schema_version":1,"project":"demo","title":"Native cloud fixture","run_roots":["runs"]}),
        );
        let settings = read_config::Settings {
            schema_version: 1,
            registry_root: registry.clone(),
            projects_root: None,
            projects: vec![read_config::Project {
                project: "demo".into(),
                project_file: project,
                run_roots: vec![runs.clone()],
                runs: Vec::new(),
                discover_runs: None,
            }],
            source_policy: Some(Policy::default()),
        };
        sources::Service::initialize(&settings).unwrap();
        let sources = Arc::new(sources::Service::open(&settings, None).unwrap());
        let bytes = archive();
        let source = sources
            .publish(
                "demo",
                &mut Cursor::new(&bytes),
                &ml_exp_core::slurm::helper::sha256_bytes(&bytes)[7..],
                "2026-10-29T00:00:00Z",
            )
            .unwrap();
        let runtime = Runtime {
            runtime_id: format!("runtime.{}", "1".repeat(64)),
            source_id: source["source_id"].as_str().unwrap().into(),
            image: format!("registry.example/team/code@sha256:{}", "2".repeat(64)),
            source_dir: "/workspace".into(),
            worker_path: "/opt/ml-expd/worker".into(),
            worker_sha256: format!("sha256:{}", "3".repeat(64)),
            prebuilt: false,
            name: None,
            default: false,
        };
        let credentials = temp.path().join("credentials.json");
        private(
            &credentials,
            &json!({"provider":"pai","access_key_id":"synthetic","access_key_secret":"never-sent"}),
        );
        let profile = pai::Profile {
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
        };
        let signing_key = temp.path().join("worker-signing-key");
        ml_exp_io::write_atomic(
            &signing_key,
            b"synthetic-exchange-key-0000000000000000000000",
            true,
        )
        .unwrap();
        let config = json!({"schema_version":1,"enabled":false,"allow_run_creation":true,"exchange":{"public_url":"https://api.example/ml-expd","signing_key_file":signing_key},"backends":[{"executor":"pai-h200","profile":{"provider":"pai","region":profile.region,"workspace_id":profile.workspace_id,"quota_id":profile.quota_id,"max_gpus":8,"max_cpus":200,"max_memory_gb":1600,"storage":profile.storage},"run_root":"/mnt/workspace/ml-expd/runs","credentials_file":credentials,"registry_auth_file":null,"runtimes":{runtime.runtime_id.clone():runtime}}]});
        Service::initialize(&settings).unwrap();
        assert!(Service::initialize(&settings).is_err());
        Self {
            temp,
            registry,
            runs,
            settings,
            sources,
            runtime,
            profile,
            config,
        }
    }

    fn open(&self) -> Service {
        Service::open(
            self.settings.clone(),
            Settings::from_slice(&serde_json::to_vec(&self.config).unwrap()).unwrap(),
            self.sources.clone(),
            None,
            Default::default(),
        )
        .unwrap()
    }
}

#[test]
fn create_reuse_restart_and_frozen_guard_without_provider_effects() {
    let fixture = Fixture::new();
    let Fixture {
        temp,
        registry,
        runs,
        settings,
        sources,
        runtime,
        profile,
        config,
    } = &fixture;
    let service = fixture.open();
    let request:Request=serde_json::from_value(json!({"run_id":"train","runtime_id":runtime.runtime_id,"executor":"pai-h200","command":["python","train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":64},"walltime_seconds":300,"seed":42})).unwrap();
    let discovered = preparations::one_slot_owns_a_request(&fixture, &service);
    let inventory = inventories::a_full_inventory_reaches_the_package(&fixture, &service, &request);
    let first = service
        .create_run("demo", request.clone(), "2026-10-29T00:00:00Z")
        .unwrap();
    assert_eq!(first["scheduler_mutation_performed"], false);
    assert_eq!(
        service
            .create_run("demo", request.clone(), "2026-10-29T00:01:00Z")
            .unwrap()["reused"],
        true
    );
    let prepared = service
        .prepare(
            "demo",
            "train",
            Approval {
                max_gpu_hours: 1.,
                reason: String::new(),
            },
            "2026-10-29T00:01:00Z",
            "2026-10-29T01:01:00Z",
            &"1".repeat(32),
        )
        .unwrap();
    let action = prepared["submission_id"].as_str().unwrap();
    assert_eq!(prepared["status"], "PREPARED");
    assert!(service.handles_action(action).unwrap());
    let original_run = fs::read(runs.join("train/manifest.json")).unwrap();
    let mut relocated = config.clone();
    relocated["exchange"]["public_url"] = json!("https://new-api.example");
    let relocated_service = Service::open(
        settings.clone(),
        Settings::from_slice(&serde_json::to_vec(&relocated).unwrap()).unwrap(),
        sources.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(
        relocated_service
            .for_run("demo", "train", "2026-10-29T00:02:00Z")
            .unwrap()["submission_id"],
        action
    );
    assert_eq!(
        fs::read(runs.join("train/manifest.json")).unwrap(),
        original_run
    );
    drop(relocated_service);
    assert!(
        service
            .execute(
                action,
                &format!("EXECUTE {action}"),
                "owned fixture",
                "2026-10-29T00:03:00Z",
                &"3".repeat(32),
                &std::sync::atomic::AtomicBool::new(false)
            )
            .is_err()
    );
    drop(service);
    let service = fixture.open();
    assert_eq!(
        service
            .for_run("demo", "train", "2026-10-29T00:04:00Z")
            .unwrap()["submission_id"],
        action
    );
    let (execution, packet) = served::a_worker_reports_through_the_server(
        &fixture,
        &request,
        action,
        &original_run,
        &discovered,
        &inventory,
    );
    let token = execution.package().unwrap().channel.token;
    let mut renew_run = request.clone();
    renew_run.run_id = "renew-only".into();
    service
        .create_run("demo", renew_run, "2026-10-29T00:00:00Z")
        .unwrap();
    let prior = service
        .prepare(
            "demo",
            "renew-only",
            Approval {
                max_gpu_hours: 1.,
                reason: String::new(),
            },
            "2026-10-29T00:00:00Z",
            "2026-10-29T00:30:00Z",
            &"7".repeat(32),
        )
        .unwrap();
    let old = prior["submission_id"].as_str().unwrap();
    let renewal = ml_exp_core::renewal::Request {
        request_id: "c".repeat(32),
        confirmation: format!("RENEW {old}"),
    };
    let context = || ml_exp_server::backends::slurm::service::Context {
        now: "2026-10-29T01:00:00Z",
        expires: "2026-10-29T01:30:00Z",
        transition_id: "99999999999999999999999999999999",
    };
    let next = service.renew(old, renewal.clone(), context()).unwrap();
    assert_ne!(next["submission_id"], old);
    assert_eq!(next["status"], "PREPARED");
    assert_eq!(next["attempt_id"], "attempt-001");
    assert_eq!(
        service.renew(old, renewal, context()).unwrap()["submission_id"],
        next["submission_id"]
    );
    assert_eq!(
        service.get(old, context().now).unwrap()["status"],
        "PREPARED"
    );
    assert_eq!(
        service
            .for_run("demo", "renew-only", context().now)
            .unwrap()["submission_id"],
        next["submission_id"]
    );
    check_builder_dispatch_evidence(settings, config, sources.clone(), runtime, temp.path());
    let mut enabled_config = config.clone();
    enabled_config["enabled"] = json!(true);
    let enabled = Service::open(
        settings.clone(),
        Settings::from_slice(&serde_json::to_vec(&enabled_config).unwrap()).unwrap(),
        sources.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    // The original of a renewal stays refused past its gate, on a service that could
    // otherwise execute it, and the refusal changes nothing.
    assert_eq!(
        enabled
            .execute(
                old,
                &format!("EXECUTE {old}"),
                "expired",
                context().now,
                &"0".repeat(32),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap_err()
            .code,
        "CLOUD_ACTION_UNAVAILABLE"
    );
    assert_eq!(
        service.get(old, context().now).unwrap()["status"],
        "PREPARED"
    );
    // An Attempt that has not started, stopped at its first-spend gate.
    let unspent = |run: &str, transition: &str| {
        let mut unspent_run = request.clone();
        unspent_run.run_id = run.into();
        service
            .create_run("demo", unspent_run, "2026-10-29T01:00:00Z")
            .unwrap();
        service
            .prepare(
                "demo",
                run,
                Approval {
                    max_gpu_hours: 1.,
                    reason: String::new(),
                },
                "2026-10-29T01:00:00Z",
                "2026-10-29T01:30:00Z",
                transition,
            )
            .unwrap()["submission_id"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let reused = unspent("unspent-prepared", &"a".repeat(32));
    let original_project = fs::read(temp.path().join("project.json")).unwrap();
    // Editing the project file is ordinary work while an Attempt is running.
    ml_exp_io::write_atomic(
        &temp.path().join("project.json"),
        &serde_json::to_vec(
            &json!({"schema_version":1,"project":"demo","title":"Edited after submission","run_roots":["runs"]}),
        )
        .unwrap(),
        false,
    )
    .unwrap();
    let now = "2026-10-29T01:02:00Z";
    let refused = "CLOUD_EVIDENCE_INVALID";
    assert_eq!(
        service
            .prepare(
                "demo",
                "unspent-prepared",
                Approval {
                    max_gpu_hours: 1.,
                    reason: String::new(),
                },
                now,
                "2026-10-29T01:30:00Z",
                &"d".repeat(32),
            )
            .unwrap_err()
            .code,
        refused
    );
    // Cancellation is set, so a missing gate would fail differently and in no
    // case reach a provider.
    assert_eq!(
        enabled
            .execute(
                &reused,
                &format!("EXECUTE {reused}"),
                "owned fixture",
                now,
                &"f".repeat(32),
                &std::sync::atomic::AtomicBool::new(true),
            )
            .unwrap_err()
            .code,
        refused
    );
    let unstarted = service.get(&reused, now).unwrap();
    assert_eq!(unstarted["status"], "PREPARED");
    assert!(unstarted.get("cloud_observation").is_none());
    check_running_attempt_after_project_edit(
        &service,
        &enabled,
        registry,
        config,
        profile,
        action,
        &execution,
        &token,
        &packet,
        temp.path(),
        &original_project,
    );
    let mut changed = request;
    changed.seed = 43;
    assert!(
        service
            .create_run("demo", changed, "2026-10-29T00:05:00Z")
            .is_err()
    );
    // Reads keep serving the frozen Attempt; only a first spend looks at the Run.
    let path = runs.join("train/manifest.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["seed"] = json!(123);
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert_eq!(service.get(action, now).unwrap()["status"], "VERIFIED");
    // Deleting the Run is the one change that stops a running Attempt's service.
    ml_exp_server::deletion::RunFence::new(registry)
        .mark("demo", "train", &serde_json::Map::new(), now)
        .unwrap();
    assert_eq!(service.get(action, now).unwrap_err().code, refused);
    assert_eq!(
        service
            .worker_package("demo", "train", "attempt-001", &token)
            .unwrap_err()
            .code,
        refused
    );
    assert_eq!(
        service
            .receive("demo", "train", "attempt-001", &token, &packet, now)
            .unwrap_err()
            .code,
        refused
    );
    assert_eq!(
        service
            .refresh(action, now, &std::sync::atomic::AtomicBool::new(true))
            .unwrap_err()
            .code,
        refused
    );
}

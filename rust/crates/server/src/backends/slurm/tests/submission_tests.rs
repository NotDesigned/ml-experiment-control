//! Real immutable sources, canonical Run/Attempt reads, SQLite Actions and
//! native helper processes. Scheduler binaries and SSH are owned fixtures.
use super::*;
use crate::{
    backends::slurm::service::{Backend, Context, Error as ServiceError, Service},
    read_config, sources,
};
use ml_exp_core::{
    first_submission::native::{self, Approval, Prepared, Profile, Runtime},
    operations::FrozenFiles,
    slurm::{ExecutionConfig, JobSpec, Resources, SlurmConfig, Storage},
};
use serde_json::{Value, json};

mod claims;
mod completion;
mod composition;
mod continuing;
mod creating;
mod cut_off;
mod delivering;
mod dispatching;
mod frozen;
mod interrupted;
mod queueing;
mod retrying;
mod sharing;
mod step_down;
mod worker_reports;
use composition::managed_fixture;
use continuing::{at, fail_diagnostic, running_diagnostic};
use creating::creation_request;
pub(crate) use delivering::ModelAttempt;
use frozen::edit_project_file;
use interrupted::{http_app, http_app_with_service, http_request};
use sharing::slow_gateway;
use worker_reports::{CODE_CHILD, Delivering, Workers};

const NOW: &str = "2026-10-28T00:00:00Z";
fn context(n: u8) -> Context<'static> {
    Context {
        now: NOW,
        expires: "2026-10-28T01:00:00Z",
        transition_id: match n {
            1 => "00000000000000000000000000000001",
            2 => "00000000000000000000000000000002",
            _ => "00000000000000000000000000000003",
        },
    }
}
fn write(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}
struct Fixture {
    root: tempfile::TempDir,
    settings: read_config::Settings,
    source: Arc<sources::Service>,
    runtime: Runtime,
    profile: Profile,
}
impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("project");
        fs::create_dir_all(project.join("runs/train/attempts/attempt-001")).unwrap();
        write(
            &project.join("project.json"),
            &json!({"schema_version":1,"project":"demo","title":"Native submission fixture","run_roots":["runs"]}),
        );
        let registry = root.path().join("registry");
        read_config::initialize(&registry).unwrap();
        let settings=read_config::Settings::from_json(&serde_json::to_vec(&json!({"schema_version":1,"registry_root":registry,
            "projects":[{"project":"demo","project_file":project.join("project.json"),"run_roots":[project.join("runs")]}]})).unwrap()).unwrap();
        sources::Service::initialize(&settings).unwrap();
        let source = Arc::new(sources::Service::open(&settings, None).unwrap());
        let tree = root.path().join("code");
        fs::create_dir(&tree).unwrap();
        fs::write(
            tree.join("train.py"),
            "raise RuntimeError('source must not execute during admission')\n",
        )
        .unwrap();
        let mut archive = ml_exp_client::sources::pack_directory(&tree).unwrap();
        let receipt = source
            .publish("demo", &mut archive.file, &archive.sha256, NOW)
            .unwrap();
        let source_id = receipt["source_id"].as_str().unwrap().to_owned();
        let image = format!("sha256:{}", "1".repeat(64));
        let mount_path = root.path().join("shared");
        fs::create_dir_all(mount_path.join("runs")).unwrap();
        let mount = mount_path.to_str().unwrap();
        fs::write(
            root.path().join("native-shared-root"),
            format!("{mount}/runs"),
        )
        .unwrap();
        let runtime = Runtime {
            worker: ml_exp_core::slurm::managed::Runtime {
                program: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
                base_environment: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
                runtime_environment: Vec::new(),
            },
            source_dir: "/workspace".into(),
            runtime_id: format!("runtime.{}", "2".repeat(64)),
            source_id: source_id.clone(),
            image_id: image.clone(),
            sif_path: format!("{mount}/images/train.sif"),
            sif_sha256: helper::sha256_bytes(b"synthetic materialized SIF"),
            oci_image: format!("registry.invalid/demo@{image}"),
            prebuilt: false,
            name: None,
        };
        let profile = Profile {
            kind: ml_exp_core::first_submission::native::BackendKind::Slurm,
            target: target(),
            ssh_alias: "fake-gateway".into(),
            partition: "h100".into(),
            account: "science".into(),
            qos: "normal".into(),
            launcher: Default::default(),
            gpu_request: Default::default(),
            gpu_type: "h100".into(),
            mount_root: mount.into(),
            run_root: format!("{mount}/runs"),
            data_root: format!("{mount}/data"),
            max_gpus: 8,
            max_cpus: 64,
            max_memory_gb: 512,
            max_walltime_seconds: 86400,
        };
        let spec = JobSpec {
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            image_id: image.clone(),
            backend: SlurmConfig {
                launcher: Default::default(),
                gpu_request: Default::default(),
                kind: "slurm".into(),
                ssh_alias: profile.ssh_alias.clone(),
                partition: profile.partition.clone(),
                account: profile.account.clone(),
                qos: profile.qos.clone(),
                gres: "gpu:h100:1".into(),
                time: "00:05:00".into(),
                source_dir: format!("{mount}/sources/{source_id}"),
                sif_path: runtime.sif_path.clone(),
                mount_root: mount.into(),
                oci_image: Some(runtime.oci_image.clone()),
                apptainer_cache_dir: None,
                apptainer_tmp_dir: None,
                apptainer_unsquash: false,
                image_stage_timeout_seconds: 1080,
            },
            storage: Storage {
                run_dir: format!("{mount}/runs/demo/train"),
                project_data_root: format!("{mount}/data/demo"),
            },
            resources: Resources {
                gpus: 1,
                cpus: 8,
                nodes: 1,
                memory_gb: Some(16),
            },
            execution: ExecutionConfig {
                source_mount: "/workspace".into(),
                workdir: "/workspace".into(),
                managed_io: true,
                env: Default::default(),
            },
            command: vec!["python".into(), "-u".into(), "/workspace/train.py".into()],
        };
        let manifest = json!({"schema_version":1,"project":"demo","run_id":"train","source_id":source_id,"image_id":image,"config_path":"config.json","seed":42,"campaign":"fixture",
            "backend":spec.backend,"storage":spec.storage,"resources":spec.resources,"execution":spec.execution,"command":spec.command,"container":{"runtime_id":runtime.runtime_id},"evaluation":{"protocol_id":"fixture"},"parameters":{},"inputs":[],"native_creation":{"format":"native-run-creation.v1"}});
        write(&project.join("runs/train/manifest.json"), &manifest);
        let mut attempt = manifest;
        attempt["attempt_id"] = json!("attempt-001");
        write(
            &project.join("runs/train/attempts/attempt-001/attempt.json"),
            &attempt,
        );
        let status = json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"NOT_SUBMITTED"});
        write(&project.join("runs/train/status.json"), &status);
        write(
            &project.join("runs/train/attempts/attempt-001/status.json"),
            &status,
        );
        Service::initialize(&settings).unwrap();
        Self {
            root,
            settings,
            source,
            runtime,
            profile,
        }
    }
    fn service(&self, mode: &str, enabled: bool) -> Service {
        let ssh = config(self.root.path(), mode);
        for name in ["ssh-config", "known-hosts"] {
            fs::set_permissions(
                self.root.path().join(name),
                fs::Permissions::from_mode(0o600),
            )
            .unwrap();
        }
        Service::open(
            self.settings.clone(),
            self.source.clone(),
            None,
            vec![Backend {
                profile: self.profile.clone(),
                ssh,
                runtimes: BTreeMap::from([(self.runtime.runtime_id.clone(), self.runtime.clone())]),
                data_helper_config: None,
                script_preparation: false,
                delivery: None,
                worker_binary: None,
                worker_sha256: None,
                platform: None,
                accelerator: None,
                device_model: None,
                default_runtime: None,
                shared_datasets: Vec::new(),
            }],
            enabled,
        )
        .unwrap()
    }
    fn prepared(&self) -> Prepared {
        serde_json::from_slice(
            &fs::read(
                self.settings
                    .registry_root
                    .join("submissions/slots")
                    .join(format!("{}.json", native::slot("demo", "train").unwrap())),
            )
            .unwrap(),
        )
        .unwrap()
    }
    fn slot(&self) -> PathBuf {
        self.settings
            .registry_root
            .join("submissions/slots")
            .join(format!("{}.json", native::slot("demo", "train").unwrap()))
    }
    fn tools(&self, prepared: &Prepared) {
        for (name, body) in [
            (
                "sbatch",
                "cat >/dev/null; printf 'call\\n' >> \"$COUNTER\"; printf '24827\\n'",
            ),
            ("sacct", "cat \"$EVIDENCE\""),
            ("squeue", "exit 0"),
            ("scancel", "exit 99"),
        ] {
            let path = self.root.path().join(name);
            fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        }
        fs::write(
            self.root.path().join("evidence"),
            format!(
                "24827|train--attempt-001|{}|h100|RUNNING|0:01|0:0",
                ml_exp_core::identity::submission_marker(
                    &prepared.request.intent().submission_token
                )
                .unwrap()
            ),
        )
        .unwrap();
        ml_exp_worker::slurm::Helper::initialize(ledger_config(self.root.path())).unwrap();
    }
}
fn approval() -> Approval {
    Approval {
        max_gpu_hours: 1.0,
        reason: "owned test".into(),
    }
}

#[test]
fn concurrent_capacity_refresh_only_reads_the_matching_snapshot() {
    use ml_exp_core::capacity;
    use ml_exp_io::directory::{Directory, LockOptions};
    use std::ffi::OsStr;

    let fixture = Fixture::new();
    let service = fixture.service("ledger", true);
    let executor = service.executors().into_keys().next().unwrap();
    let slots = Directory::open(fixture.slot().parent().unwrap(), false).unwrap();
    let name = format!("capacity-{executor}.json");
    let name = OsStr::new(&name);
    let _owner = slots
        .lock(
            OsStr::new(&format!("capacity-{executor}.lock")),
            LockOptions {
                create: true,
                ..Default::default()
            },
        )
        .unwrap();

    let empty = service.capacity(&executor, true, NOW).unwrap();
    assert_eq!(empty["status"], "UNKNOWN");
    assert_eq!(empty["diagnostic"], "CAPACITY_REFRESH_IN_PROGRESS");
    assert!(empty["checked_at"].is_null());
    assert!(!slots.entry_exists(name).unwrap());

    let observed = capacity::refresh(
        capacity::unknown(&executor).unwrap(),
        Ok(json!({"gpus": 2})),
        NOW,
    )
    .unwrap();
    let bytes = serde_json::to_vec(&observed).unwrap();
    slots.replace_regular(name, &bytes).unwrap();
    let later = "2026-10-28T00:00:05Z";
    let cached = service.capacity(&executor, true, later).unwrap();
    assert_eq!(cached["status"], "STALE");
    assert_eq!(cached["diagnostic"], "CAPACITY_REFRESH_IN_PROGRESS");
    assert_eq!(cached["data"]["gpus"], 2);
    assert_eq!(cached["observed_at"], NOW);
    assert_eq!(cached["checked_at"], NOW);
    assert_eq!(cached["admission_guaranteed"], false);
    assert_eq!(slots.read_whole(name).unwrap(), bytes);
    assert_eq!(
        service.capacity(&executor, false, later).unwrap()["status"],
        "OBSERVED"
    );

    let other = capacity::unknown("other-executor").unwrap();
    slots
        .replace_regular(name, &serde_json::to_vec(&other).unwrap())
        .unwrap();
    assert!(matches!(
        service.capacity(&executor, true, later),
        Err(ServiceError::Authority)
    ));
}

#[test]
fn an_unreadable_queue_leaves_the_gateway_online() {
    let fixture = Fixture::new();
    let service = fixture.service("ledger", true);
    let executor = service.executors().into_keys().next().unwrap();
    let [answer, code] =
        ["capacity-answer", "capacity-exit"].map(|name| fixture.root.path().join(name));
    fs::write(
        fixture.root.path().join("fake-ssh"),
        format!(
            "#!/bin/sh\ncat {}\nexit \"$(cat {})\"\n",
            quote(&answer),
            quote(&code)
        ),
    )
    .unwrap();
    let capacity = |queue: &str, exit: &str| {
        fs::write(&code, exit).unwrap();
        fs::write(
            &answer,
            format!(
                "NodeName=n1 Partitions=h100 CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n\nML_EXPD_QUEUE\n{queue}\n"
            ),
        )
        .unwrap();
        service.capacity(&executor, true, NOW).unwrap()
    };
    let read = capacity("123+0\n124_[1,3,5,...]", "0");
    assert_eq!(read["status"], "OBSERVED", "{read}");
    assert_eq!(read["data"]["queue_summary"]["queued_workloads"], 2);

    let unreadable = capacity("another format", "0");
    assert_eq!(unreadable["status"], "STALE", "{unreadable}");
    assert_eq!(unreadable["diagnostic"], "SCHEDULER_OUTPUT_UNREADABLE");
    assert_eq!(unreadable["gateway_health"]["status"], "ONLINE");
    assert_eq!(unreadable["data"], read["data"]);

    let failed = capacity("", "1");
    assert_eq!(failed["status"], "OFFLINE", "{failed}");
    assert_eq!(failed["diagnostic"], "BACKEND_OFFLINE");
}

#[test]
fn slurm_derived_metrics_wait_for_drain_and_reuse_the_accepted_batch() {
    use sha2::{Digest, Sha256};

    let f = Fixture::new();
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let prepared = f.prepared();
    let scope = ml_exp_core::records::Scope::new("demo", "train", "attempt-001")
        .encoded()
        .unwrap();
    let snapshot = || {
        let store = crate::records::Store::read_only(&f.settings.registry_root);
        let guard = store.guard("demo", "train").unwrap();
        (
            store.scope_status(&guard, &scope).unwrap().unwrap(),
            store.derived_batches(&guard, &scope).unwrap().len(),
        )
    };
    let bytes = br#"{"name":"eval/accuracy","value":0.75,"unit":"accuracy","step":1}"#;
    let digest = format!("{:x}", Sha256::digest(bytes));
    let service = Arc::new(service);
    let api = crate::api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service.clone())
        .unwrap();
    let append =
        |now: &str| api.append_derived("demo", "train", "attempt-001", &digest, bytes, now);
    service.seed_lifecycle(&prepared, json!({"phase":"TRAINING","state":"RUNNING"}));
    let initial = snapshot();
    assert_eq!(initial.1, 0);
    let run = f.root.path().join("project/runs/train");
    for state in ["RUNNING", "SUCCEEDED"] {
        let status =
            json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":state});
        write(&run.join("status.json"), &status);
        write(&run.join("attempts/attempt-001/status.json"), &status);
        let refusal = append(NOW).unwrap_err();
        assert_eq!(
            (refusal.status, refusal.code),
            (409, "DERIVED_RUN_NOT_ENDED")
        );
        assert_eq!(snapshot(), initial);
    }

    service.seed_lifecycle(
        &prepared,
        json!({"phase":"METRICS_DRAINED","state":"SUCCEEDED"}),
    );
    let first = append(NOW).unwrap();
    let accepted = snapshot();
    assert_eq!(accepted.1, 1);
    let repeated = append("2026-10-28T00:01:00Z").unwrap();
    assert_eq!(repeated["batch"], first["batch"]);
    assert_eq!(snapshot(), accepted);

    edit_project_file(&f);
    let conflict = append(NOW).unwrap_err();
    assert_eq!(
        (conflict.status, conflict.code),
        (409, "WORKER_OBSERVATION_CONFLICT")
    );
    assert_eq!(snapshot(), accepted);
}

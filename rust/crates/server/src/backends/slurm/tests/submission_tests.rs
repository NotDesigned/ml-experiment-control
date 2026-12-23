//! Real immutable sources, canonical Run/Attempt reads, SQLite Actions and
//! native helper processes. Scheduler binaries and SSH are owned fixtures.
use super::*;
use crate::{
    read_config, sources,
    submissions::{Backend, Context, Error as ServiceError, Service},
};
use ml_exp_core::{
    first_submission::native::{self, Approval, Prepared, Profile, Runtime},
    operations::FrozenFiles,
    slurm::{ExecutionConfig, JobSpec, Resources, SlurmConfig, Storage},
};
use serde_json::{Value, json};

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
    let api = crate::read_api::Api::open(f.settings.clone())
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

#[test]
fn first_preparation_reuses_original_private_intent_across_service_restart() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    assert_eq!(prepared["status"], "PREPARED");
    assert_eq!(prepared["attempt_id"], "attempt-001");
    let private = f.prepared();
    for attempt in [None, Some("attempt-001")] {
        let rows = service
            .submissions_for_attempt("demo", "train", attempt)
            .unwrap();
        assert_eq!(rows[0]["submission_id"], private.plan["action_id"]);
        assert_eq!(rows[0]["attempt_id"], "attempt-001");
    }
    assert!(
        service
            .submissions_for_attempt("demo", "train", Some("attempt-002"))
            .unwrap()
            .is_empty()
    );
    let (_, script) = private.request.prepared_content().unwrap();
    assert!(script.contains("sha256sum --check --status"));
    assert!(script.contains(&f.runtime.sif_sha256[7..]));
    let bytes = fs::read(f.slot()).unwrap();
    assert!(
        !prepared
            .to_string()
            .contains(&private.request.intent().submission_token)
    );
    assert_eq!(
        fs::metadata(f.slot()).unwrap().permissions().mode() & 0o777,
        0o600
    );
    drop(service);
    let reopened = f.service("ledger", true);
    assert_eq!(
        reopened
            .prepare("demo", "train", approval(), context(2))
            .unwrap()["submission_id"],
        prepared["submission_id"]
    );
    assert_eq!(fs::read(f.slot()).unwrap(), bytes);
    assert!(
        reopened
            .prepare(
                "demo",
                "train",
                Approval {
                    max_gpu_hours: 2.,
                    ..approval()
                },
                context(3)
            )
            .is_err()
    );
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn service_claims_only_reviewed_frozen_run_and_native_helper_submits_once() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let p = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = p["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    assert!(
        service
            .execute(id, "wrong", "", context(3), &AtomicBool::new(false))
            .is_err()
    );
    let done = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "reviewed",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    assert_eq!(done["execution"]["execution_reason"], "reviewed");
    service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    assert_eq!(
        service
            .prepare("demo", "train", approval(), context(3))
            .unwrap()["status"],
        "VERIFIED"
    );
}

#[test]
fn lost_response_reopens_same_slot_and_reconciles_without_second_sbatch() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger-lost-submit", true));
    let p = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = p["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    let result = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(result["status"], "RECONCILE_REQUIRED");
    assert_eq!(result["execution"]["safe_to_retry"], false);
    let api = crate::read_api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service.clone())
        .unwrap();
    let exact = api.experiment_submissions("demo", "train", None).unwrap();
    assert_eq!(exact["submissions"][0]["submission_id"], id);
    assert_eq!(exact["submissions"][0]["attempt_id"], "attempt-001");
    let query =
        crate::read_api::project_runs_query(Some("state=unconfirmed&active_first=true")).unwrap();
    let start = time::OffsetDateTime::parse(NOW, &time::format_description::well_known::Rfc3339)
        .unwrap()
        .unix_timestamp() as f64;
    for seconds in [60, 960, 86401] {
        let page = api
            .project_runs("demo", &query, start + f64::from(seconds))
            .unwrap();
        let row = &page["runs"][0];
        assert_eq!(row["run_id"], "train");
        assert_eq!(row["attempt_id"], "attempt-001");
        assert_eq!(row["state"], "UNCONFIRMED");
        assert_eq!(row["elapsed_seconds"], seconds);
    }
    for raw in [
        None,
        Some("active_first=true"),
        Some("state=running,unconfirmed&include_expired=false"),
    ] {
        let view = crate::read_api::project_runs_query(raw).unwrap();
        let recent = api.project_runs("demo", &view, start + 86_399.0).unwrap();
        assert_eq!(recent["runs"][0]["state"], "UNCONFIRMED");
        let expired = api.project_runs("demo", &view, start + 86_400.0).unwrap();
        assert_eq!(expired["total_matched"], 0);
        assert_eq!(expired["runs"], json!([]));
    }
    for raw in ["state=unconfirmed", "include_expired=true"] {
        let view = crate::read_api::project_runs_query(Some(raw)).unwrap();
        let page = api.project_runs("demo", &view, start + 86_400.0).unwrap();
        assert_eq!(page["runs"][0]["unconfirmed_expired"], true);
    }
    for (raw, count) in [
        (None, 0),
        (Some("state=unconfirmed"), 1),
        (Some("state=all"), 1),
        (Some("state=all&include_expired=false"), 0),
    ] {
        let view = crate::read_api::active_runs_query(raw).unwrap();
        let page = api.active_runs(&view, start + 86_400.0).unwrap();
        assert_eq!(page["total_matched"], count, "{raw:?}");
        assert_eq!(page["summary"]["total_gpus"], 0);
    }
    drop(api);
    let frozen_slot = fs::read(f.slot()).unwrap();
    let original_argv = fs::read_to_string(f.root.path().join("argv")).unwrap();
    assert!(original_argv.contains("/opt/ml-expd/bin/ml-exp-worker-rs"));
    drop(service);
    let reopened = f.service("ledger", true);
    assert_eq!(
        reopened
            .prepare("demo", "train", approval(), context(3))
            .unwrap()["submission_id"],
        id
    );
    let done = reopened
        .reconcile(id, NOW, &AtomicBool::new(false))
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    let meta = reopened
        .run_list_meta("demo", "train", Some("attempt-001"))
        .unwrap()
        .unwrap();
    assert_eq!(meta["run_state"], "RUNNING");
    assert_eq!(fs::read(f.slot()).unwrap(), frozen_slot);
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

#[test]
fn missing_slot_after_an_action_exists_never_generates_a_replacement_intent() {
    for remove_action_directory in [false, true] {
        let f = Fixture::new();
        let service = f.service("ledger", true);
        let prepared = service
            .prepare("demo", "train", approval(), context(1))
            .unwrap();
        fs::remove_file(f.slot()).unwrap();
        if remove_action_directory {
            fs::remove_dir_all(
                f.settings
                    .registry_root
                    .join("actions")
                    .join(prepared["submission_id"].as_str().unwrap()),
            )
            .unwrap();
        }
        drop(service);
        let reopened = f.service("ledger", true);
        assert!(
            reopened
                .prepare("demo", "train", approval(), context(2))
                .is_err()
        );
        assert!(!f.slot().exists());
        assert!(!f.root.path().join("calls").exists());
    }
}

#[test]
fn unapproved_resources_runtime_inputs_and_attempt_mismatches_fail_before_preparation() {
    for change in [
        "nan",
        "cpus",
        "gpus",
        "memory",
        "walltime",
        "account",
        "runtime",
        "image",
        "source",
        "input",
        "resume",
        "run_directory",
        "cache_directory",
        "attempt_resources",
        "attempt_running",
        "authored",
        "foreign_format",
    ] {
        let f = Fixture::new();
        let service = f.service("ledger", true);
        let mut request = approval();
        if change == "budget" {
            request.max_gpu_hours = 0.001;
        }
        if change == "nan" {
            request.max_gpu_hours = f64::NAN;
        }
        for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
            let path = f.root.path().join("project/runs/train").join(filename);
            let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            match change {
                "cpus" => value["resources"]["cpus"] = json!(65),
                "gpus" => {
                    value["resources"]["gpus"] = json!(9);
                    value["backend"]["gres"] = json!("gpu:h100:9");
                }
                "memory" => value["resources"]["memory_gb"] = json!(513),
                "walltime" => value["backend"]["time"] = json!("25:00:00"),
                "account" => value["backend"]["account"] = json!("other-account"),
                "runtime" => {
                    value["container"]["runtime_id"] = json!(format!("runtime.{}", "3".repeat(64)))
                }
                "image" => value["image_id"] = json!(format!("sha256:{}", "4".repeat(64))),
                "source" => value["source_id"] = json!(format!("source.{}", "5".repeat(64))),
                "input" => value["inputs"] = json!([{"asset_id":"unmaterialized"}]),
                "resume" => value["resume_from"] = json!({"checkpoint_id":"unverified"}),
                "run_directory" => {
                    value["storage"]["run_dir"] =
                        json!("/datapool/ml-expd-synthetic/runs/demo/another-run")
                }
                "cache_directory" => {
                    value["backend"]["apptainer_cache_dir"] = json!("/tmp/foreign-cache")
                }
                "attempt_resources" if filename.starts_with("attempts/") => {
                    value["resources"]["cpus"] = json!(16)
                }
                "authored" => {
                    value.as_object_mut().unwrap().remove("native_creation");
                }
                "foreign_format" => {
                    value["native_creation"]["format"] = json!("native-cloud-run.v1")
                }
                _ => {}
            }
            write(&path, &value);
        }
        if change == "attempt_running" {
            write(
                &f.root
                    .path()
                    .join("project/runs/train/attempts/attempt-001/status.json"),
                &json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"RUNNING"}),
            );
        }
        assert!(
            service
                .prepare("demo", "train", request, context(1))
                .is_err(),
            "{change}"
        );
        assert!(!f.slot().exists(), "{change}");
        assert!(!f.root.path().join("calls").exists(), "{change}");
    }
}

#[test]
fn concurrent_preparation_keeps_a_single_slot_and_submission_identity() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true));
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let service = service.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                service.prepare("demo", "train", approval(), context(1))
            })
        })
        .collect();
    let mut ids = std::collections::BTreeSet::new();
    for thread in threads {
        match thread.join().unwrap() {
            Ok(view) => {
                ids.insert(view["submission_id"].as_str().unwrap().to_owned());
            }
            Err(crate::submissions::Error::Busy) => {}
            Err(error) => panic!("unexpected prepare failure: {error}"),
        }
    }
    assert_eq!(ids.len(), 1);
    let repeated = service
        .prepare("demo", "train", approval(), context(2))
        .unwrap();
    assert_eq!(repeated["reused"], true);
    assert!(ids.contains(repeated["submission_id"].as_str().unwrap()));
    assert_eq!(
        fs::read_dir(f.settings.registry_root.join("submissions/slots"))
            .unwrap()
            .count(),
        1
    );
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn generated_native_script_checks_actual_sif_bytes_before_starting_payload() {
    let mut f = Fixture::new();
    let mount = f.root.path().join("job-storage");
    fs::create_dir(&mount).unwrap();
    let mount = mount.to_str().unwrap().to_owned();
    f.profile.mount_root = mount.clone();
    f.profile.run_root = format!("{mount}/runs");
    f.profile.data_root = format!("{mount}/data");
    f.runtime.sif_path = format!("{mount}/image.sif");
    let sif = PathBuf::from(&f.runtime.sif_path);
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["backend"]["mount_root"] = json!(mount);
        value["backend"]["source_dir"] = json!(format!("{mount}/source"));
        value["backend"]["sif_path"] = json!(f.runtime.sif_path);
        value["storage"]["run_dir"] = json!(format!("{mount}/runs/demo/train"));
        value["storage"]["project_data_root"] = json!(format!("{mount}/data/demo"));
        write(&path, &value);
    }
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let prepared = f.prepared();
    let (manifest, script) = prepared.request.prepared_content().unwrap();
    let attempt_directory = PathBuf::from(format!("{mount}/runs/demo/train/attempts/attempt-001"));
    fs::create_dir_all(&attempt_directory).unwrap();
    fs::write(attempt_directory.join("attempt.json"), manifest).unwrap();
    let script_path = f.root.path().join("job.sh");
    fs::write(&script_path, script).unwrap();
    let bin = f.root.path().join("bin");
    fs::create_dir(&bin).unwrap();
    fs::write(
        bin.join("srun"),
        "#!/bin/sh\nprintf invoked > \"$SYNTHETIC_PAYLOAD_MARKER\"\n",
    )
    .unwrap();
    fs::set_permissions(bin.join("srun"), fs::Permissions::from_mode(0o700)).unwrap();
    let marker = f.root.path().join("payload-started");
    for valid in [false, true] {
        fs::write(
            &sif,
            if valid {
                b"synthetic materialized SIF".as_slice()
            } else {
                b"corrupt".as_slice()
            },
        )
        .unwrap();
        let output = std::process::Command::new("/bin/bash")
            .arg(&script_path)
            .env_clear()
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .env("SLURM_JOB_ID", "24827")
            .env("SYNTHETIC_PAYLOAD_MARKER", &marker)
            .output()
            .unwrap();
        if valid {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(marker.exists());
            assert!(String::from_utf8_lossy(&output.stdout).contains("ML_EXPD_RUNTIME=VERIFIED"));
        } else {
            assert_eq!(output.status.code(), Some(78));
            assert!(!marker.exists());
            assert!(String::from_utf8_lossy(&output.stderr).contains("SIF_VERIFICATION_FAILED"));
            assert!(!String::from_utf8_lossy(&output.stdout).contains("ML_EXPD_RUNTIME=VERIFIED"));
        }
    }
    fs::remove_file(&marker).unwrap();
    fs::write(attempt_directory.join("attempt.json"), b"changed").unwrap();
    let output = std::process::Command::new("/bin/bash")
        .arg(&script_path)
        .env_clear()
        .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
        .env("SLURM_JOB_ID", "24827")
        .env("SYNTHETIC_PAYLOAD_MARKER", &marker)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(78));
    assert!(!marker.exists());
    assert!(String::from_utf8_lossy(&output.stderr).contains("ATTEMPT_VERIFICATION_FAILED"));
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn storage_corruption_and_frozen_authority_changes_prevent_dispatch() {
    for change in [
        "run",
        "attempt",
        "project",
        "source",
        "ssh",
        "permissions",
        "symlink",
        "corrupt",
        "deleted",
        "disabled",
        "scheduler",
    ] {
        let f = Fixture::new();
        let service = f.service("ledger", change != "disabled");
        let p = service
            .prepare("demo", "train", approval(), context(1))
            .unwrap();
        let id = p["submission_id"].as_str().unwrap();
        let root = f.root.path();
        match change {
            "run" => {
                let path = root.join("project/runs/train/manifest.json");
                let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                v["command"] = json!(["altered"]);
                write(&path, &v);
            }
            "attempt" => {
                let path = root.join("project/runs/train/attempts/attempt-001/attempt.json");
                let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                v["parameters"]["changed"] = json!(true);
                write(&path, &v);
            }
            "project" => {
                let path = root.join("project/project.json");
                let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                v["title"] = json!("changed");
                write(&path, &v);
            }
            "source" => {
                let path = f
                    .settings
                    .registry_root
                    .join("source-revisions/sources/demo")
                    .join(&f.runtime.source_id)
                    .join("tree/train.py");
                fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
                fs::write(path, "modified source").unwrap();
            }
            "ssh" => fs::write(root.join("ssh-config"), "Host forged\n").unwrap(),
            "permissions" => {
                fs::set_permissions(f.slot(), fs::Permissions::from_mode(0o644)).unwrap()
            }
            "symlink" => {
                let saved = root.join("saved-slot");
                fs::rename(f.slot(), &saved).unwrap();
                std::os::unix::fs::symlink(saved, f.slot()).unwrap();
            }
            "corrupt" => fs::write(f.slot(), b"{").unwrap(),
            "deleted" => {
                crate::deletion::RunFence::new(&f.settings.registry_root)
                    .mark("demo", "train", &serde_json::Map::new(), NOW)
                    .unwrap();
            }
            "disabled" => {}
            "scheduler" => write(
                &root.join("project/runs/train/status.json"),
                &json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"RUNNING"}),
            ),
            _ => unreachable!(),
        }
        assert!(
            service
                .execute(
                    id,
                    &format!("EXECUTE {id}"),
                    "",
                    context(3),
                    &AtomicBool::new(false)
                )
                .is_err(),
            "{change}"
        );
        assert!(!root.join("calls").exists(), "{change}");
    }
}

fn edit_project_file(f: &Fixture) {
    let path = f.root.path().join("project/project.json");
    let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    value["title"] = json!("Edited after submission");
    write(&path, &value);
}

#[test]
fn prepared_submission_is_not_reused_or_executed_after_a_project_edit() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    edit_project_file(&f);
    assert!(matches!(
        service.prepare("demo", "train", approval(), context(2)),
        Err(ServiceError::Conflict)
    ));
    assert!(matches!(
        service.execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(2),
            &AtomicBool::new(false)
        ),
        Err(ServiceError::Authority)
    ));
    assert_eq!(service.get(id, NOW).unwrap()["status"], "PREPARED");
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn project_edit_leaves_a_running_attempt_observable_and_cancellable() {
    let mut f = Fixture::new();
    let workdir = f.root.path().join("code");
    f.runtime.source_dir = workdir.to_str().unwrap().into();
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["execution"]["workdir"] = json!(workdir);
        value["command"] = json!(["/bin/sh", "-c", "printf 'training started\\n'"]);
        write(&path, &value);
    }
    let service = f.service("ledger", true);
    let initial = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = initial["submission_id"].as_str().unwrap();
    let prepared = f.prepared();
    f.tools(&prepared);
    let scancel = f.root.path().join("scancel");
    fs::write(
        &scancel,
        "#!/bin/sh\n[ \"$#\" = 1 ] && [ \"$1\" = 24827 ] || exit 99; printf 'call\\n' >> \"$CANCEL_CALLS\"\n",
    )
    .unwrap();
    fs::set_permissions(&scancel, fs::Permissions::from_mode(0o700)).unwrap();
    let submit = format!("EXECUTE {id}");
    service
        .execute(id, &submit, "", context(3), &AtomicBool::new(false))
        .unwrap();
    let plan = ml_exp_core::slurm::staging::plan(
        prepared.request.intent(),
        prepared.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap()
    .unwrap();
    let config = plan.managed.unwrap().config;
    ml_exp_worker::managed::initialize(&config).unwrap();
    ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();

    edit_project_file(&f);
    let flag = AtomicBool::new(false);
    assert_eq!(service.get(id, NOW).unwrap()["status"], "VERIFIED");
    assert_eq!(
        service.for_run("demo", "train", NOW).unwrap()["submission_id"],
        id
    );
    let observed = service.refresh(id, NOW, &flag).unwrap();
    assert_eq!(observed["worker_observation"]["status"], "OBSERVED");
    let scheduled = service.refresh_scheduler(id, NOW, &flag).unwrap();
    assert_eq!(
        scheduled["scheduler_observation"]["status"]["job_id"],
        "24827"
    );
    assert_eq!(
        service.reconcile(id, NOW, &flag).unwrap()["status"],
        "VERIFIED"
    );
    let cancelling = service
        .cancel(id, &format!("CANCEL {id}"), NOW, &flag)
        .unwrap();
    assert_eq!(cancelling["cancellation"]["job_id"], "24827");
    let cancels = f.root.path().join("cancel-calls");
    assert_eq!(fs::read_to_string(&cancels).unwrap(), "call\n");
    let repeated = service
        .cancel(id, &format!("CANCEL {id}"), NOW, &flag)
        .unwrap();
    assert_eq!(repeated["cancellation"]["job_id"], "24827");
    assert_eq!(fs::read_to_string(&cancels).unwrap(), "call\n");

    // A repeated submit is refused by the first-spend gate. Nothing is replayed.
    assert!(matches!(
        service.execute(id, &submit, "", context(3), &flag),
        Err(ServiceError::Conflict)
    ));
    let submissions = f.root.path().join("sbatch-calls");
    assert_eq!(fs::read_to_string(&submissions).unwrap(), "call\n");

    // Deleting the Run still stops service to a running Attempt.
    crate::deletion::RunFence::new(&f.settings.registry_root)
        .mark("demo", "train", &serde_json::Map::new(), NOW)
        .unwrap();
    assert!(service.get(id, NOW).is_err());
    assert!(service.refresh(id, NOW, &flag).is_err());
    assert!(
        service
            .cancel(id, &format!("CANCEL {id}"), NOW, &flag)
            .is_err()
    );
    assert!(
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .is_err()
    );
    assert_eq!(fs::read_to_string(&cancels).unwrap(), "call\n");
}

#[test]
fn interrupted_claim_recovery_is_explicit_and_never_submits_before_reconcile() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let p = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = p["submission_id"].as_str().unwrap();
    let private = f.prepared();
    let actions =
        crate::operations::Store::open_existing(f.settings.registry_root.join("actions")).unwrap();
    actions
        .claim(
            id,
            &format!("EXECUTE {id}"),
            &FrozenFiles {
                execution_campaign_sha256: Some(private.binding.run_sha256.clone()),
                execution_manifest_sha256: Some(private.request.intent().manifest_sha256.clone()),
            },
            crate::operations::ClaimContext {
                now: NOW,
                transition_id: "00000000000000000000000000000004",
                pid: 123,
                reason: "",
            },
        )
        .unwrap();
    drop(service);
    let reopened = f.service("ledger", true);
    assert_eq!(reopened.get(id, NOW).unwrap()["status"], "EXECUTING");
    let recovered = reopened
        .recover_interrupted(id, NOW, "00000000000000000000000000000005")
        .unwrap();
    assert_eq!(recovered["status"], "RECONCILE_REQUIRED");
    assert_eq!(recovered["execution"]["safe_to_retry"], false);
    assert!(!f.root.path().join("calls").exists());

    // Unrelated claims exceed the old global limit. Their plans are deliberately
    // absent so opening even one of them would break exact observation.
    actions.database().seed_unrelated_slurm_history().unwrap();
    assert!(
        actions
            .pending_slurm_plan("demo", "ambiguous", "attempt-001")
            .unwrap()
            .is_none()
    );
    assert!(
        actions
            .pending_slurm_plan("demo", "history-4095", "attempt-001")
            .unwrap()
            .is_none()
    );
    assert!(
        actions
            .pending_slurm_plan("absent", "train", "attempt-001")
            .unwrap()
            .is_none()
    );
    assert_eq!(
        actions
            .pending_slurm_plan("demo", "train", "attempt-001")
            .unwrap()
            .unwrap()["action_id"],
        id
    );

    // Lose only the slot. Keep the independently committed claim and request.
    fs::remove_file(f.slot()).unwrap();
    let service = Arc::new(reopened);
    let api = crate::read_api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service.clone())
        .unwrap();
    let discovery = api.experiment_submissions("demo", "train", None).unwrap();
    assert_eq!(discovery["submissions"], json!([]));
    assert!(
        service
            .run_list_meta("demo", "train", Some("attempt-002"))
            .unwrap()
            .is_none()
    );
    assert!(
        service
            .run_list_meta_filtered("demo", "train", Some("attempt-001"), Some("other"))
            .unwrap()
            .is_none()
    );
    let query =
        crate::read_api::project_runs_query(Some("state=unconfirmed&active_first=true")).unwrap();
    let start = time::OffsetDateTime::parse(NOW, &time::format_description::well_known::Rfc3339)
        .unwrap()
        .unix_timestamp() as f64;
    for seconds in [60, 960, 86401] {
        let now = start + f64::from(seconds);
        let page = api.project_runs("demo", &query, now).unwrap();
        let row = &page["runs"][0];
        assert_eq!(row["run_id"], "train");
        assert_eq!(row["attempt_id"], "attempt-001");
        assert_eq!(row["state"], "UNCONFIRMED");
        assert_eq!(row["elapsed_seconds"], seconds);
        assert!(
            row["queue_reason"]
                .as_str()
                .unwrap()
                .contains("record missing")
        );
        let detail = api
            .query(
                crate::read_api::Query {
                    project: "demo".into(),
                    run: "train".into(),
                    view: crate::read_api::View::Run,
                },
                now,
            )
            .unwrap();
        assert_eq!(detail["timing"]["confirmation_wait_seconds"], seconds);
        assert_eq!(
            detail["timing"]["confirmation_reason"],
            "MISSING_SLURM_PREPARATION"
        );
        assert!(detail["timing"]["queued_seconds"].is_null());
    }
    assert_eq!(
        actions.observe(id).unwrap()["execution"]["status"],
        "RECONCILE_REQUIRED"
    );
    assert!(!f.slot().exists());
    assert!(!f.root.path().join("calls").exists());
}

fn http_app(f: &Fixture, enabled: bool) -> axum::Router {
    http_app_with_service(f, Arc::new(f.service("ledger", enabled)))
}

fn http_app_with_service(f: &Fixture, service: Arc<Service>) -> axum::Router {
    let api = crate::read_api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service)
        .unwrap();
    crate::app(
        crate::Auth {
            token: "synthetic-native-submission-http-token-00000000".into(),
        },
        Some(Arc::new(api)),
    )
}
async fn http_request(app: axum::Router, method: &str, path: &str, body: &str) -> (u16, Value) {
    use tower::ServiceExt;
    let response = app
        .oneshot(
            axum::http::Request::builder()
                .method(method)
                .uri(path)
                .header(
                    "authorization",
                    "Bearer synthetic-native-submission-http-token-00000000",
                )
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = axum::body::to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    (status, serde_json::from_slice(&body).unwrap())
}
#[tokio::test]
async fn slurm_derived_metrics_use_the_exact_ended_journal_without_cloud() {
    use sha2::{Digest, Sha256};

    let f = Fixture::new();
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let store = service.tracking_journal("demo", "train").unwrap();
    let app = http_app(&f, true);
    let records = r#"{"name":"eval/accuracy","value":0.75,"unit":"accuracy","step":32}"#;
    let digest = format!("{:x}", Sha256::digest(records.as_bytes()));
    let body = |attempt: &str| {
        json!({
            "confirmation": format!("APPEND demo/train/{attempt}"),
            "records": records, "sha256": digest
        })
        .to_string()
    };
    let path = "/api/runs/demo/train/attempts/attempt-001/derived-metrics";
    let request = body("attempt-001");
    let scope = {
        let guard = store.guard("demo", "train").unwrap();
        store.scope(&guard, "attempt-001").unwrap()
    };
    let (status, denied) = http_request(app.clone(), "POST", path, &request).await;
    assert_eq!(status, 409, "{denied}");
    assert_eq!(denied["code"], "DERIVED_RUN_NOT_ENDED");
    {
        let guard = store.guard("demo", "train").unwrap();
        let terminal = ml_exp_core::records::Event {
            event_id: "terminal".into(),
            payload: json!({"kind":"lifecycle","data":{"phase":"METRICS_DRAINED","state":"SUCCEEDED"}}),
        };
        store.append(&guard, &scope, &[terminal]).unwrap();
    }
    let (status, denied) = http_request(
        app.clone(),
        "POST",
        "/api/runs/demo/train/attempts/attempt-002/derived-metrics",
        &body("attempt-002"),
    )
    .await;
    assert_eq!(status, 404, "{denied}");
    assert_eq!(denied["code"], "SUBMISSION_NOT_FOUND");

    let (status, accepted) = http_request(app.clone(), "POST", path, &request).await;
    assert_eq!(status, 200, "{accepted}");
    assert_eq!(accepted["attempt_id"], "attempt-001");
    assert_eq!(accepted["batch"]["sha256"], digest);
    assert_eq!(accepted["batch"]["records"], 1);
    let (status, repeated) = http_request(app, "POST", path, &request).await;
    assert_eq!(status, 200, "{repeated}");
    assert_eq!(repeated["batch"], accepted["batch"]);
    let guard = store.guard("demo", "train").unwrap();
    let batches = store.derived_batches(&guard, &scope).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].document(), accepted["batch"]);
}

#[tokio::test]
async fn native_http_preparation_restart_execute_and_reconcile_keep_one_submission() {
    let f = Fixture::new();
    let app = http_app(&f, true);
    let (status, health) = http_request(app.clone(), "GET", "/api/health", "").await;
    assert_eq!(status, 200);
    assert_eq!(health["scheduler_mutations"], true);
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("native-submissions.v1"))
    );
    assert_eq!(
        http_request(app.clone(), "GET", "/api/runs/demo/train/submission", "")
            .await
            .0,
        404
    );
    let (status, prepared) = http_request(
        app.clone(),
        "POST",
        "/api/runs/demo/train/submissions",
        r#"{"max_gpu_hours":1,"reason":"owned test"}"#,
    )
    .await;
    assert_eq!(status, 200, "{prepared}");
    let id = prepared["submission_id"].as_str().unwrap();
    let original = fs::read(f.slot()).unwrap();
    f.tools(&f.prepared());
    drop(app);
    let app = http_app(&f, true);
    let (status, recovered) =
        http_request(app.clone(), "GET", "/api/runs/demo/train/submission", "").await;
    assert_eq!(status, 200);
    assert_eq!(recovered["submission_id"], id);
    assert_eq!(fs::read(f.slot()).unwrap(), original);
    let payload = json!({"confirmation":format!("EXECUTE {id}"),"reason":"reviewed"}).to_string();
    assert!(!f.root.path().join("sbatch-calls").exists());
    let (status, done) = http_request(
        app.clone(),
        "POST",
        &format!("/api/submissions/{id}/execute"),
        &payload,
    )
    .await;
    assert_eq!(status, 200, "{done}");
    assert_eq!(done["status"], "VERIFIED");
    assert_eq!(done["execution"]["execution_reason"], "reviewed");
    // Deliberately discard this response and reconstruct the complete service.
    drop(app);
    let app = http_app(&f, true);
    for (method, path, body) in [
        ("GET", format!("/api/submissions/{id}"), "".to_string()),
        (
            "POST",
            format!("/api/submissions/{id}/reconcile"),
            "{}".to_string(),
        ),
        ("POST", format!("/api/submissions/{id}/execute"), payload),
    ] {
        let (status, value) = http_request(app.clone(), method, &path, &body).await;
        assert_eq!(status, 200, "{value}");
        assert_eq!(value["status"], "VERIFIED");
        assert_eq!(value["submission_id"], id);
    }
    let (status, view) = http_request(app.clone(), "GET", "/api/runs/demo/train", "").await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["scheduler_state"], "RUNNING");
    assert_eq!(
        view["evidence"]["scheduler"]["detail"]["backend_job_id"],
        "24827"
    );
    assert_eq!(view["evidence"]["scheduler"]["stale"], true);
    for path in [
        "/api/runs/demo/train/attempts/attempt-001/collection",
        "/api/attempts/demo/train::attempt-001/show",
    ] {
        let (status, exact) = http_request(app.clone(), "GET", path, "").await;
        assert_eq!(status, 200, "{exact}");
        assert_eq!(
            exact["evidence"]["scheduler"]["state"], "RUNNING",
            "{exact}"
        );
        assert_eq!(
            exact["evidence"]["scheduler"]["detail"]["backend_job_id"],
            "24827"
        );
        assert_eq!(exact["evidence"]["scheduler"]["stale"], true);
        if path.ends_with("collection") {
            assert_eq!(exact["training"]["status"], "UNKNOWN");
            assert_eq!(exact["download_available"], false);
        } else {
            assert_eq!(exact["attempt"]["state"], "RUNNING");
        }
    }
    let terminal =
        json!({"project":"demo","run_id":"train","attempt_id":"attempt-001","state":"SUCCEEDED"});
    write(
        &f.root.path().join("project/runs/train/status.json"),
        &terminal,
    );
    write(
        &f.root
            .path()
            .join("project/runs/train/attempts/attempt-001/status.json"),
        &terminal,
    );
    let (status, view) = http_request(app, "GET", "/api/runs/demo/train", "").await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["scheduler_state"], "SUCCEEDED");
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}
#[tokio::test]
async fn native_http_rejects_untrusted_bodies_and_execution_disabled_by_operator() {
    let f = Fixture::new();
    let app = http_app(&f, false);
    for body in [
        r#"{"max_gpu_hours":1,"script":"unsafe"}"#,
        r#"{"max_gpu_hours":1,"max_gpu_hours":2}"#,
    ] {
        let (status, value) = http_request(
            app.clone(),
            "POST",
            "/api/runs/demo/train/submissions",
            body,
        )
        .await;
        assert_eq!(status, 422, "{body} {value}");
    }
    assert!(!f.slot().exists());
    let (status, prepared) = http_request(
        app.clone(),
        "POST",
        "/api/runs/demo/train/submissions",
        r#"{"max_gpu_hours":1}"#,
    )
    .await;
    assert_eq!(status, 200, "{prepared}");
    let id = prepared["submission_id"].as_str().unwrap();
    for (operation, body) in [
        ("execute", r#"{"confirmation":"wrong"}"#),
        ("reconcile", r#"{"new_run":true}"#),
        // The request an older client sends: this route is gone, not merely strict.
        ("authorize", r#"{"reason":"reviewed"}"#),
        ("cancel", "{}"),
    ] {
        assert_eq!(
            http_request(
                app.clone(),
                "POST",
                &format!("/api/submissions/{id}/{operation}"),
                body
            )
            .await
            .0,
            422
        );
    }
    let confirmation = format!("EXECUTE {id}");
    for body in [
        json!({"confirmation":confirmation,"reason":"bad\nreason"}),
        json!({"confirmation":confirmation,"reason":"r".repeat(4001)}),
        json!({"confirmation":confirmation,"actor":"admin"}),
    ] {
        assert_eq!(
            http_request(
                app.clone(),
                "POST",
                &format!("/api/submissions/{id}/execute"),
                &body.to_string()
            )
            .await
            .0,
            422
        );
    }
    assert_eq!(
        http_request(
            app.clone(),
            "POST",
            &format!("/api/submissions/{id}/execute"),
            &json!({"confirmation":format!("EXECUTE {id}")}).to_string()
        )
        .await
        .0,
        403
    );
    assert!(!f.root.path().join("calls").exists());
    let (_, readiness) = http_request(app.clone(), "GET", "/api/readiness", "").await;
    assert_eq!(readiness["scheduler_mutations"], false);
    assert_eq!(readiness["providers_configured"], true);
    let (_, schema) = http_request(app, "GET", "/api/v2/openapi.json", "").await;
    assert!(
        schema["paths"]
            .get("/api/submissions/{identity}/execute")
            .is_some()
    );
    assert!(
        schema["paths"]
            .get("/api/submissions/{identity}/authorize")
            .is_none()
    );
}
#[test]
fn api_refuses_submission_service_bound_to_another_source_instance_or_workspace() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true));
    let other = Arc::new(sources::Service::open(&f.settings, None).unwrap());
    let api = crate::read_api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(other)
        .unwrap();
    assert!(api.with_submissions(service).is_err());
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn explicit_reconcile_recovers_a_dead_claim_without_replaying_submit() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let saved = f.prepared();
    f.tools(&saved);
    let store =
        crate::operations::Store::open_existing(f.settings.registry_root.join("actions")).unwrap();
    store
        .claim(
            id,
            &format!("EXECUTE {id}"),
            &FrozenFiles {
                execution_campaign_sha256: Some(saved.binding.run_sha256.clone()),
                execution_manifest_sha256: Some(saved.request.intent().manifest_sha256.clone()),
            },
            crate::operations::ClaimContext {
                now: NOW,
                transition_id: "00000000000000000000000000000004",
                pid: 123,
                reason: "",
            },
        )
        .unwrap();
    drop(service);
    let service = f.service("ledger", true);
    let result = service.reconcile(id, NOW, &AtomicBool::new(false)).unwrap();
    assert_eq!(result["status"], "RECONCILE_REQUIRED");
    assert_eq!(result["execution"]["safe_to_retry"], false);
    assert!(!f.root.path().join("sbatch-calls").exists());
}

fn creation_request(f: &Fixture) -> native::creation::Request {
    serde_json::from_value(json!({"run_id":"created","runtime_id":f.runtime.runtime_id,"executor":f.profile.target.backend_id,
        "command":["python","-u","/workspace/train.py"],"resources":{"gpus":1,"cpus":8,"memory_gb":16},
        "walltime_seconds":300,"seed":42,"parameters":{"lr":0.001},
        "metrics_schema":{"definitions":{"val_loss":{"unit":"nats/token","required":true}}},
        "evaluation":{"tokenizer":"fixture-v1","variant_id":"v1","D_FT":0}})).unwrap()
}
#[test]
fn immutable_run_creation_reuses_exact_metadata_and_admits_first_submission_after_restart() {
    let f = Fixture::new();
    let request = creation_request(&f);
    assert!(matches!(
        f.service("ledger", true)
            .create_run("demo", request.clone(), NOW),
        Err(ServiceError::RunCreationDisabled)
    ));
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let first = service.create_run("demo", request.clone(), NOW).unwrap();
    assert_eq!(first["creation_state"], "CREATED");
    assert_eq!(first["scheduler_mutation_performed"], false);
    assert_eq!(first["reused"], false);
    assert!(!f.root.path().join("sbatch-calls").exists());
    let directory = f.root.path().join("project/runs/created");
    let manifest = fs::read(directory.join("manifest.json")).unwrap();
    let attempt = fs::read(directory.join("attempts/attempt-001/attempt.json")).unwrap();
    assert_eq!(first["run_sha256"], helper::sha256_bytes(&manifest));
    assert_eq!(first["attempt_sha256"], helper::sha256_bytes(&attempt));
    let run: Value = serde_json::from_slice(&manifest).unwrap();
    assert_eq!(run["evaluation"]["protocol"]["evaluation"]["D_FT"], 0);
    assert_eq!(
        run["evaluation"]["metrics_schema"]["definitions"]["val_loss"]["unit"],
        "nats/token"
    );
    assert!(
        fs::read_dir(f.settings.registry_root.join("submissions/slots"))
            .unwrap()
            .next()
            .is_none()
    );
    drop(service);
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let second = service
        .create_run("demo", request.clone(), "2026-10-28T00:01:00Z")
        .unwrap();
    assert_eq!(second["reused"], true);
    assert_eq!(second["created_at"], first["created_at"]);
    assert_eq!(second["run_sha256"], first["run_sha256"]);
    assert_eq!(fs::read(directory.join("manifest.json")).unwrap(), manifest);
    assert_eq!(
        fs::read(directory.join("attempts/attempt-001/attempt.json")).unwrap(),
        attempt
    );
    let prepared = service
        .prepare("demo", "created", approval(), context(1))
        .unwrap();
    assert_eq!(prepared["status"], "PREPARED");
    assert_eq!(prepared["attempt_id"], "attempt-001");
    assert!(!f.root.path().join("sbatch-calls").exists());
    let mut changed = request.clone();
    changed.seed = 43;
    let conflict = service.create_run("demo", changed, NOW).unwrap_err();
    assert!(matches!(&conflict, ServiceError::Conflict));
    let public = crate::submission_http::creation_failure(conflict);
    assert_eq!(public.status, 409);
    assert_eq!(public.code, "RUN_CREATION_CONFLICT");
    assert!(
        public
            .detail
            .contains("immutable Run creation evidence conflicts")
    );
    assert!(public.detail.contains("same Project/Run"));
    assert_eq!(fs::read(directory.join("manifest.json")).unwrap(), manifest);
}
#[test]
fn newly_materialized_image_keeps_its_source_directory_through_the_launch_package() {
    let mut f = Fixture::new();
    let original = serde_json::to_value(&f.runtime).unwrap();
    assert_eq!(
        serde_json::to_value(serde_json::from_value::<Runtime>(original.clone()).unwrap()).unwrap(),
        original
    );
    for field in ["worker", "source_dir"] {
        let mut partial = original.clone();
        partial.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<Runtime>(partial).is_err());
    }
    f.runtime.source_dir = "/ml-expd/source".into();
    let mut request = creation_request(&f);
    request.command = vec!["/usr/local/bin/python".into(), "train.py".into()];
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    service.create_run("demo", request, NOW).unwrap();
    let directory = f.root.path().join("project/runs/created");
    let manifest = fs::read(directory.join("manifest.json")).unwrap();
    let run: Value = serde_json::from_slice(&manifest).unwrap();
    assert_eq!(run["execution"]["workdir"], "/ml-expd/source");
    let prepared = service
        .prepare("demo", "created", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let saved = service.get(id, NOW).unwrap();
    assert_eq!(saved["status"], "PREPARED");
    // The durable helper request must carry the same directory into the
    // managed worker; an image build alone cannot establish launch readiness.
    let path = f
        .settings
        .registry_root
        .join("submissions/slots")
        .join(format!("{}.json", native::slot("demo", "created").unwrap()));
    let value: Prepared = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let request = value.request;
    let (manifest, script) = request.prepared_content().unwrap();
    let package = ml_exp_core::slurm::staging::plan(request.intent(), manifest.as_bytes())
        .unwrap()
        .unwrap()
        .managed
        .unwrap();
    assert_eq!(package.manifest.workdir, "/ml-expd/source");
    assert_eq!(package.config.workdir, Path::new("/ml-expd/source"));
    assert!(script.contains("--pwd /ml-expd/source"));
    assert!(!f.root.path().join("sbatch-calls").exists());
}
#[test]
fn creation_refuses_partial_and_corrupt_authority_without_repair() {
    let f = Fixture::new();
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let mut request = creation_request(&f);
    request.resources.gpus = 99;
    assert!(service.create_run("demo", request, NOW).is_err());
    let directory = f.root.path().join("project/runs/created");
    assert!(!directory.exists());
    fs::create_dir(&directory).unwrap();
    assert!(matches!(
        service.create_run("demo", creation_request(&f), NOW),
        Err(ServiceError::Conflict)
    ));
    assert!(fs::read_dir(&directory).unwrap().next().is_none());
    fs::remove_dir(&directory).unwrap();
    service
        .create_run("demo", creation_request(&f), NOW)
        .unwrap();
    fs::remove_file(directory.join("attempts/attempt-001/attempt.json")).unwrap();
    assert!(
        service
            .create_run("demo", creation_request(&f), NOW)
            .is_err()
    );
    assert!(!directory.join("attempts/attempt-001/attempt.json").exists());
}
#[test]
fn creation_refuses_reformatted_original_files_without_replacing_them() {
    for filename in [
        "manifest.json",
        "request.json",
        "attempts/attempt-001/attempt.json",
    ] {
        let f = Fixture::new();
        let service = f.service("ledger", true).with_run_creation(true).unwrap();
        service
            .create_run("demo", creation_request(&f), NOW)
            .unwrap();
        let path = f.root.path().join("project/runs/created").join(filename);
        let original = fs::read(&path).unwrap();
        let mut changed = original.clone();
        changed.push(b'\n');
        fs::write(&path, &changed).unwrap();
        assert!(
            service
                .create_run("demo", creation_request(&f), NOW)
                .is_err()
        );
        assert_eq!(fs::read(&path).unwrap(), changed);
        assert!(!f.root.path().join("sbatch-calls").exists());
        fs::write(&path, original).unwrap();
        assert_eq!(
            service
                .create_run("demo", creation_request(&f), NOW)
                .unwrap()["reused"],
            true
        );
    }
}

#[tokio::test]
async fn run_creation_http_and_native_status_work_without_authored_run_files() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true).with_run_creation(true).unwrap());
    let api = crate::read_api::Api::open(f.settings.clone())
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap()
        .with_submissions(service)
        .unwrap();
    let app = crate::app(
        crate::Auth {
            token: "synthetic-native-submission-http-token-00000000".into(),
        },
        Some(Arc::new(api)),
    );
    let (status, health) = http_request(app.clone(), "GET", "/api/health", "").await;
    assert_eq!(status, 200);
    assert!(
        health["capabilities"]
            .as_array()
            .unwrap()
            .contains(&json!("native-run-creation.v1"))
    );
    let body = serde_json::to_string(&creation_request(&f)).unwrap();
    let (status, receipt) =
        http_request(app.clone(), "POST", "/api/projects/demo/runs", &body).await;
    assert_eq!(status, 200, "{receipt}");
    assert_eq!(receipt["reused"], false);
    let (status, run) = http_request(app.clone(), "GET", "/api/runs/demo/created", "").await;
    assert_eq!(status, 200, "{run}");
    assert_eq!(run["scheduler_state"], "NOT_SUBMITTED");
    let (status, receipt) =
        http_request(app.clone(), "POST", "/api/projects/demo/runs", &body).await;
    assert_eq!(status, 200);
    assert_eq!(receipt["reused"], true);
    let bad = body.replacen("{", "{\"run_id\":\"foreign\",", 1);
    assert_eq!(
        http_request(app.clone(), "POST", "/api/projects/demo/runs", &bad)
            .await
            .0,
        422
    );
    assert!(!f.root.path().join("project/runs/foreign").exists());
    let (status, prepared) = http_request(
        app,
        "POST",
        "/api/runs/demo/created/submissions",
        r#"{"max_gpu_hours":1}"#,
    )
    .await;
    assert_eq!(status, 200, "{prepared}");
    assert_eq!(prepared["status"], "PREPARED");
    assert!(!f.root.path().join("sbatch-calls").exists());
}

#[test]
fn submission_composition_requires_the_same_complete_read_scope() {
    let f = Fixture::new();
    let service = Arc::new(f.service("ledger", true).with_run_creation(true).unwrap());
    let mut changed = f.settings.clone();
    changed.projects[0].discover_runs = Some(false);
    let api = crate::read_api::Api::open(changed)
        .unwrap()
        .with_sources(f.source.clone())
        .unwrap();
    assert!(api.with_submissions(service).is_err());
}

#[test]
fn competing_run_creators_and_deletion_fence_cannot_replace_an_identity() {
    let f = Fixture::new();
    let a = f.service("ledger", true).with_run_creation(true).unwrap();
    let b = f.service("ledger", true).with_run_creation(true).unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let jobs = [a, b]
        .into_iter()
        .enumerate()
        .map(|(i, service)| {
            let barrier = barrier.clone();
            let mut request = creation_request(&f);
            request.seed = 42 + i as i64;
            std::thread::spawn(move || {
                barrier.wait();
                service.create_run("demo", request, NOW)
            })
        })
        .collect::<Vec<_>>();
    let results = jobs
        .into_iter()
        .map(|job| job.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert!(
        results
            .iter()
            .any(|r| matches!(r, Err(ServiceError::Busy | ServiceError::Conflict)))
    );
    let directory = f.root.path().join("project/runs/created");
    let original = fs::read(directory.join("manifest.json")).unwrap();
    let fence = crate::deletion::RunFence::new(&f.settings.registry_root);
    let guard = fence.exclusive_existing(false).unwrap();
    guard
        .mark("demo", "created", &serde_json::Map::new(), NOW)
        .unwrap();
    drop(guard);
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    assert!(matches!(
        service.create_run("demo", creation_request(&f), NOW),
        Err(ServiceError::Authority)
    ));
    assert_eq!(fs::read(directory.join("manifest.json")).unwrap(), original);
    assert!(
        fs::read_dir(f.settings.registry_root.join("submissions/slots"))
            .unwrap()
            .next()
            .is_none()
    );
}

#[test]
fn trusted_image_worker_changes_only_launch_entry_and_keeps_scientific_command_frozen() {
    let mut f = Fixture::new();
    f.runtime.worker = ml_exp_core::slurm::managed::Runtime {
        program: "/opt/ml-expd/bin/ml-exp-worker-rs".into(),
        base_environment: BTreeMap::from([("PATH".into(), "/opt/venv/bin:/usr/bin:/bin".into())]),
        runtime_environment: vec!["CUDA_VISIBLE_DEVICES".into()],
    };
    let service = f.service("ledger", true);
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let prepared = f.prepared();
    let (manifest, script) = prepared.request.prepared_content().unwrap();
    let original: Value = serde_json::from_str(manifest).unwrap();
    assert_eq!(
        original["command"],
        json!(["python", "-u", "/workspace/train.py"])
    );
    let package = ml_exp_core::slurm::staging::plan(prepared.request.intent(), manifest.as_bytes())
        .unwrap()
        .unwrap()
        .managed
        .unwrap();
    assert_eq!(
        package.manifest.argv,
        vec!["python", "-u", "/workspace/train.py"]
    );
    assert!(script.contains("/opt/ml-expd/bin/ml-exp-worker-rs managed-launch --config"));
    assert!(script.contains("--initialize-and-run"));
    assert!(script.contains(&helper::sha256_bytes(&package.config_bytes().unwrap())[7..]));
    assert!(package.config.endpoint.is_empty());
    assert_eq!(
        package.config.local_binding.unwrap().identity.attempt_id,
        "attempt-001"
    );
    assert!(!f.root.path().join("sbatch-calls").exists());
}

#[test]
fn backend_checkpoint_registration_and_explicit_new_run_restore_are_scoped_and_immutable() {
    let mut f = Fixture::new();
    let workdir = f.root.path().join("code");
    f.runtime.source_dir = workdir.to_str().unwrap().into();
    let ready = json!({"step":4,"files":[{"path":"checkpoints/step-4/state.bin","bytes":7,"sha256":"9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c"}]});
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["execution"]["workdir"] = json!(workdir);
        value["command"] = json!([
            "/bin/sh",
            "-c",
            format!(
                "mkdir -p \"$STATE_DIR/checkpoints/step-4\"; printf weights > \"$STATE_DIR/checkpoints/step-4/state.bin\"; printf %s {} > \"$STATE_DIR/checkpoint.ready.json\"",
                ml_exp_core::slurm::shell_quote(&ready.to_string()).unwrap()
            )
        ]);
        write(&path, &value);
    }
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    let prepared = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let frozen = f.prepared();
    f.tools(&frozen);
    assert!(
        service
            .refresh_checkpoint(id, NOW, &AtomicBool::new(false))
            .is_err()
    );
    service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .unwrap()["checkpoints"],
        json!([])
    );
    let plan = ml_exp_core::slurm::staging::plan(
        frozen.request.intent(),
        frozen.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap()
    .unwrap();
    let config = plan.managed.unwrap().config;
    ml_exp_worker::managed::initialize(&config).unwrap();
    ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();
    let registered = service
        .refresh_checkpoint(id, NOW, &AtomicBool::new(false))
        .unwrap();
    let document = registered["checkpoint"].clone();
    let checkpoint_id = document["checkpoint_id"].as_str().unwrap();
    assert_eq!(document["step"], 4);
    assert_eq!(registered["scheduler_mutation_performed"], false);
    assert_eq!(
        service
            .refresh_checkpoint(id, NOW, &AtomicBool::new(false))
            .unwrap(),
        registered
    );
    assert_eq!(
        service
            .checkpoints("demo", "train", "attempt-001", Some(checkpoint_id))
            .unwrap(),
        document
    );
    assert!(
        service
            .checkpoints("demo", "train", "attempt-002", Some(checkpoint_id))
            .is_err()
    );
    let original = fs::read(
        f.root
            .path()
            .join("project/runs/train/attempts/attempt-001/attempt.json"),
    )
    .unwrap();
    let mut request = creation_request(&f);
    request.command=vec!["/bin/sh".into(),"-c".into(),"test \"$(cat \"$RESUME_DIR/state.bin\")\" = weights; test \"$RESUME_STEP\" = 4; printf restored".into()];
    request.resume_from = Some(ml_exp_core::checkpoints::Reference {
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        checkpoint_id: checkpoint_id.into(),
    });
    let created = service.create_run("demo", request.clone(), NOW).unwrap();
    assert!(!created["reused"].as_bool().unwrap());
    assert_eq!(
        service.create_run("demo", request.clone(), NOW).unwrap()["reused"],
        true
    );
    // Named by the Run alone, the checkpoint resolves to the same frozen reference,
    // so the same Run is found with the same request identity.
    let mut run_only = request.clone();
    run_only.resume_from.as_mut().unwrap().attempt_id = String::new();
    let again = service.create_run("demo", run_only, NOW).unwrap();
    assert_eq!(again["reused"], true);
    assert_eq!(again["request_sha256"], created["request_sha256"]);
    assert_eq!(again["run_sha256"], created["run_sha256"]);
    assert_eq!(again["resume_from"], json!(request.resume_from));
    // A named Attempt that did not register the checkpoint is refused.
    let mut wrong = request.clone();
    wrong.run_id = "created-wrong".into();
    wrong.resume_from.as_mut().unwrap().attempt_id = "attempt-002".into();
    assert!(service.create_run("demo", wrong, NOW).is_err());
    assert_eq!(
        service
            .run_checkpoints("demo", "train", Some(checkpoint_id))
            .unwrap(),
        document
    );
    assert_eq!(
        service.run_checkpoints("demo", "train", None).unwrap(),
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .unwrap()
    );
    let value: Value = serde_json::from_slice(
        &fs::read(f.root.path().join("project/runs/created/manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(value["native_checkpoint"], document);
    let spec = native::job(
        &value,
        &native::Binding {
            project: "demo".into(),
            run_id: "created".into(),
            attempt_id: "attempt-001".into(),
            project_sha256: "".into(),
            run_sha256: "".into(),
            attempt_sha256: "".into(),
            source_receipt_sha256: "".into(),
            backend_config_sha256: "".into(),
        },
    )
    .unwrap();
    let mut package = ml_exp_core::slurm::managed::plan_restoring(
        &helper::Scope {
            project: "demo".into(),
            run_id: "created".into(),
            attempt_id: "attempt-001".into(),
        },
        &spec,
        &f.runtime.worker,
        Some(&document),
    )
    .unwrap();
    let encoded = ml_exp_core::canonical::bytes(&document).unwrap();
    let reordered: Value = serde_json::from_slice(&encoded).unwrap();
    let other = ml_exp_core::slurm::managed::plan_restoring(
        &helper::Scope {
            project: "demo".into(),
            run_id: "created".into(),
            attempt_id: "attempt-001".into(),
        },
        &spec,
        &f.runtime.worker,
        Some(&reordered),
    )
    .unwrap();
    assert_eq!(
        package.config_bytes().unwrap(),
        other.config_bytes().unwrap()
    );
    // Local effect shell exercises the actual restore check without a second scheduler job.
    package.config.workdir = workdir.clone();
    package.manifest.workdir = workdir.to_str().unwrap().into();
    let restore = f.root.path().join("restore-local");
    fs::create_dir(&restore).unwrap();
    package.config.attempt_root = restore.join("worker");
    package.config.output_directory = Some(restore.join("outputs"));
    package.manifest.environment.insert(
        "OUTPUT_DIR".into(),
        restore.join("outputs").to_str().unwrap().into(),
    );
    package.config.manifest_path = restore.join("manifest.json");
    let bytes = package.manifest.encode().unwrap();
    fs::write(&package.config.manifest_path, &bytes).unwrap();
    fs::set_permissions(
        &package.config.manifest_path,
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    package.config.local_binding = Some(ml_exp_core::launch::Binding {
        identity: package.manifest.identity.clone(),
        sha256: helper::sha256_bytes(&bytes)[7..].into(),
    });
    ml_exp_worker::managed::initialize(&package.config).unwrap();
    let finished = ml_exp_worker::managed::run(&package.config, &AtomicBool::new(false)).unwrap();
    assert_eq!(
        finished.receipt.unwrap().training,
        ml_exp_worker::managed::Training::Completed
    );
    let checkpoint_file = std::path::Path::new(document["state_root"].as_str().unwrap())
        .join("checkpoints/step-4/state.bin");
    fs::set_permissions(&checkpoint_file, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&checkpoint_file, b"changed").unwrap();
    package.config.attempt_root = restore.join("rejected-worker");
    package.config.output_directory = Some(restore.join("rejected-outputs"));
    package.manifest.environment.insert(
        "OUTPUT_DIR".into(),
        restore.join("rejected-outputs").to_str().unwrap().into(),
    );
    let bytes = package.manifest.encode().unwrap();
    fs::write(&package.config.manifest_path, &bytes).unwrap();
    package.config.local_binding.as_mut().unwrap().sha256 =
        helper::sha256_bytes(&bytes)[7..].into();
    ml_exp_worker::managed::initialize(&package.config).unwrap();
    assert!(matches!(
        ml_exp_worker::managed::run(&package.config, &AtomicBool::new(false)),
        Err(ml_exp_worker::managed::Error::Binding)
    ));
    assert!(!restore.join("rejected-outputs").exists());
    assert!(matches!(
        service.refresh_checkpoint(id, NOW, &AtomicBool::new(false)),
        Err(ServiceError::CheckpointUnavailable)
    ));
    assert_eq!(
        service
            .checkpoints("demo", "train", "attempt-001", Some(checkpoint_id))
            .unwrap(),
        document
    );
    let listing = || {
        service
            .checkpoints("demo", "train", "attempt-001", None)
            .unwrap()
    };
    let registered_only = listing();
    assert_eq!(registered_only["archives"], json!({}));
    assert_eq!(registered_only["checkpoints"][0], document);

    use ml_exp_core::checkpoints::{self, archive};
    let (source, _) = checkpoints::validate_document(&document, None, Some(checkpoint_id)).unwrap();
    let receipt = archive::Receipt::new(&document, NOW, vec![archive::crc64(b"weights")]).unwrap();
    crate::checkpoints::Store::open_existing(&f.settings.registry_root)
        .unwrap()
        .record_archive(&source, &receipt)
        .unwrap();
    let archived = listing();
    assert_eq!(archived["checkpoints"], registered_only["checkpoints"]);
    assert_eq!(archived["archives"][checkpoint_id], json!(receipt));
    assert!(serde_json::from_value::<archive::Receipt>(json!(true)).is_err());
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    assert_eq!(
        fs::read(
            f.root
                .path()
                .join("project/runs/train/attempts/attempt-001/attempt.json")
        )
        .unwrap(),
        original
    );
}

fn managed_fixture(command: &str) -> Fixture {
    let mut f = Fixture::new();
    let workdir = f.root.path().join("code");
    f.runtime.source_dir = workdir.to_str().unwrap().into();
    for filename in ["manifest.json", "attempts/attempt-001/attempt.json"] {
        let path = f.root.path().join("project/runs/train").join(filename);
        let mut value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        value["execution"]["workdir"] = json!(workdir);
        value["command"] = json!(["/bin/sh", "-c", command]);
        write(&path, &value);
    }
    f
}

#[test]
fn exact_worker_refresh_survives_restart_and_never_changes_submission_or_retrains() {
    let f = managed_fixture(
        "printf 'training started\\n'; printf '{\"step\":1,\"name\":\"custom/loss\",\"value\":2,\"unit\":\"nats/token\",\"variant_id\":\"a\"}\\n' > \"$OUTPUT_DIR/metrics.jsonl\"",
    );
    let service = f.service("ledger", true);
    let initial = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let id = initial["submission_id"].as_str().unwrap();
    assert!(service.refresh(id, NOW, &AtomicBool::new(false)).is_err());
    let prepared = f.prepared();
    f.tools(&prepared);
    let submitted = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    let bytes = fs::read(
        f.root
            .path()
            .join("project/runs/train/attempts/attempt-001/attempt.json"),
    )
    .unwrap();
    let plan = ml_exp_core::slurm::staging::plan(
        prepared.request.intent(),
        prepared.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap()
    .unwrap();
    let config = plan.managed.unwrap().config;
    ml_exp_worker::managed::initialize(&config).unwrap();
    ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();
    // The job has finished on the cluster. Only sacct has been sampled.
    let file = f.root.path().join("evidence");
    let job = fs::read_to_string(&file)
        .unwrap()
        .replace("|RUNNING|0:01|", "|COMPLETED|00:00:54|");
    fs::write(file, job).unwrap();
    service
        .refresh_scheduler(id, NOW, &AtomicBool::new(false))
        .unwrap();
    let meta = service
        .run_list_meta("demo", "train", Some("attempt-001"))
        .unwrap()
        .unwrap();
    assert_eq!(meta["state"], "SUCCEEDED");
    assert_eq!(meta["run_state"], "FINALIZING");
    let filtered = |executor| {
        service
            .run_list_meta_filtered("demo", "train", Some("attempt-001"), Some(executor))
            .unwrap()
    };
    assert!(filtered("other-executor").is_none());
    assert_eq!(
        filtered(meta["backend_id"].as_str().unwrap()).unwrap(),
        meta
    );
    assert_eq!(meta["elapsed_seconds"], 54);
    assert_eq!(service.get(id, NOW).unwrap()["run_state"], "FINALIZING");
    let refreshed = service.refresh(id, NOW, &AtomicBool::new(false)).unwrap();
    let meta = service
        .run_list_meta("demo", "train", Some("attempt-001"))
        .unwrap()
        .unwrap();
    assert_eq!(meta["run_state"], "SUCCEEDED");
    assert_eq!(meta["elapsed_seconds"], 54);
    assert_eq!(service.get(id, NOW).unwrap()["run_state"], "SUCCEEDED");
    assert_eq!(refreshed["execution"], submitted["execution"]);
    assert_eq!(refreshed["worker_observation"]["phase"], "FINISHED");
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
    let evidence = crate::experiments::Store::open(
        f.settings.bindings(),
        crate::deletion::RunFence::new(&f.settings.registry_root),
    )
    .unwrap();
    let reference = evidence
        .discover("demo")
        .unwrap()
        .runs
        .into_iter()
        .find(|r| r.reference.run_id == "train")
        .unwrap()
        .reference;
    let mut snapshot = evidence.snapshot(&reference).unwrap();
    service.apply_observation(&mut snapshot).unwrap();
    let collection =
        crate::read_model::attempt_collection(&snapshot, "attempt-001", 1793145600.).unwrap();
    assert_eq!(collection["training"]["status"], "COMPLETED");
    assert_eq!(collection["training"]["exit_code"], 0);
    assert_eq!(collection["download_available"], false);
    let logs = crate::read_model::attempt_logs(
        &snapshot,
        "attempt-001",
        &crate::read_model::LogQuery::default(),
    )
    .unwrap();
    assert_eq!(logs["streams"]["stdout"]["lines"][0], "training started");
    assert_eq!(snapshot.attempts[0].metrics.records[0]["variant_id"], "a");
    assert!(!snapshot.attempts[0].metrics.truncated);
    drop(service);
    let service = f.service("ledger", false);
    service.refresh(id, NOW, &AtomicBool::new(false)).unwrap(); // reads work with submissions disabled
    let mut after = evidence.snapshot(&reference).unwrap();
    service.apply_observation(&mut after).unwrap();
    assert_eq!(
        after.attempts[0].metrics.records,
        snapshot.attempts[0].metrics.records
    );
    // Temporarily missing worker state preserves the last accepted sample.
    let state = config.attempt_root.join(".managed-launch.lock");
    fs::rename(&state, state.with_extension("saved")).unwrap();
    assert!(matches!(
        service.refresh(id, NOW, &AtomicBool::new(false)),
        Err(ServiceError::ObservationUnavailable)
    ));
    let mut retained = evidence.snapshot(&reference).unwrap();
    service.apply_observation(&mut retained).unwrap();
    assert_eq!(
        retained.attempts[0].metrics.records,
        snapshot.attempts[0].metrics.records
    );
    assert_eq!(
        fs::read(
            f.root
                .path()
                .join("project/runs/train/attempts/attempt-001/attempt.json")
        )
        .unwrap(),
        bytes
    );
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

#[test]
fn expired_unsubmitted_gate_renewal_preserves_identity_and_survives_response_loss() {
    let f = Fixture::new();
    let service = f.service("ledger", false);
    let first = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let original = first["submission_id"].as_str().unwrap();
    let request = ml_exp_core::renewal::Request {
        request_id: "a".repeat(32),
        confirmation: format!("RENEW {original}"),
    };
    assert!(
        service
            .renew(original, request.clone(), context(3))
            .is_err()
    );
    let later = || Context {
        now: "2026-10-28T02:00:00Z",
        expires: "2026-10-28T02:30:00Z",
        transition_id: "00000000000000000000000000000004",
    };
    let before = f.prepared();
    let renewed = service.renew(original, request.clone(), later()).unwrap();
    let id = renewed["submission_id"].as_str().unwrap().to_owned();
    assert_ne!(id, original);
    assert_eq!(renewed["status"], "PREPARED");
    assert_eq!(renewed["scheduler_mutation_performed"], false);
    let after = f.prepared();
    assert!(before.binding == after.binding);
    assert!(before.request == after.request);
    assert_eq!(before.definition_sha256, after.definition_sha256);
    let old = service.get(original, later().now).unwrap();
    assert_eq!(old["status"], "PREPARED");
    assert_eq!(old["replacement_submission_id"], id);
    assert_eq!(
        service.get(&id, later().now).unwrap()["renewed_from"],
        original
    );
    drop(service);
    // The original stays refused past its gate, on a service that could execute it.
    let enabled = f.service("ledger", true);
    assert!(matches!(
        enabled.execute(
            original,
            &format!("EXECUTE {original}"),
            "expired",
            later(),
            &AtomicBool::new(false)
        ),
        Err(ServiceError::Runner(
            crate::backends::slurm::action::Error::Action(crate::operations::Error::Decision(
                ml_exp_core::operations::Error::Expired
            ))
        ))
    ));
    drop(enabled);
    let service = f.service("ledger", false);
    assert_eq!(
        service.renew(original, request.clone(), later()).unwrap()["submission_id"],
        id
    );
    assert_eq!(
        service.for_run("demo", "train", later().now).unwrap()["submission_id"],
        id
    );
    let mut another = request;
    another.request_id = "b".repeat(32);
    assert!(service.renew(original, another, later()).is_err());
    assert!(!f.root.path().join("calls").exists());
}

#[test]
fn an_expired_execute_makes_no_provider_call_and_renew_still_works() {
    let f = Fixture::new();
    let service = f.service("ledger", true);
    let first = service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let original = first["submission_id"].as_str().unwrap();
    f.tools(&f.prepared());
    let later = |transition_id: &'static str| Context {
        now: "2026-10-28T02:00:00Z",
        expires: "2026-10-28T02:30:00Z",
        transition_id,
    };
    assert!(matches!(
        service.execute(
            original,
            &format!("EXECUTE {original}"),
            "too late",
            later("00000000000000000000000000000004"),
            &AtomicBool::new(false)
        ),
        Err(ServiceError::Runner(
            crate::backends::slurm::action::Error::Action(crate::operations::Error::Decision(
                ml_exp_core::operations::Error::Expired
            ))
        ))
    ));
    let unchanged = service.get(original, later("").now).unwrap();
    assert_eq!(unchanged["status"], "PREPARED");
    assert_eq!(unchanged["next_action"], "REPREPARE");
    assert!(unchanged["execution"]["started_at"].is_null());
    assert!(!f.root.path().join("calls").exists());
    assert!(!f.root.path().join("sbatch-calls").exists());
    let renewed = service
        .renew(
            original,
            ml_exp_core::renewal::Request {
                request_id: "a".repeat(32),
                confirmation: format!("RENEW {original}"),
            },
            later("00000000000000000000000000000005"),
        )
        .unwrap();
    assert_eq!(renewed["status"], "PREPARED");
    assert_eq!(renewed["next_action"], "EXECUTE");
    // The replacement is one job, sent once.
    let id = renewed["submission_id"].as_str().unwrap();
    let done = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "renewed",
            later("00000000000000000000000000000006"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    assert_eq!(
        fs::read_to_string(f.root.path().join("sbatch-calls")).unwrap(),
        "call\n"
    );
}

const CODE_CHILD: &str = "ML_EXPD_SYNTHETIC_CODE_CHILD";
/// The gateway's `code-receive` in a delivery test: the real receiver, run in this test
/// binary by the worker script below. Its answer goes through files, because the test
/// harness writes to its own standard output.
#[test]
fn code_receive_child() {
    use ml_exp_core::slurm::delivery::{CODE_ABSENT, CODE_READY, CODE_REFUSED, CODE_REUSED};
    let Some(root) = std::env::var_os(CODE_CHILD) else {
        return;
    };
    let root = PathBuf::from(root);
    let args: Vec<String> = fs::read_to_string(root.join("code-args"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(args[..2], ["code-receive".to_owned(), "--root".into()]);
    let parent = PathBuf::from(&args[2]);
    let source = &args[4];
    let answer = if args.iter().any(|arg| arg == "--check") {
        ml_exp_worker::cloud_code::check_shared(&parent, source)
            .map(|ready| if ready { CODE_READY } else { CODE_ABSENT })
    } else {
        ml_exp_worker::cloud_code::receive_shared(&parent, source, &mut std::io::stdin().lock())
            .map(|reused| if reused { CODE_REUSED } else { CODE_READY })
    };
    let (line, exit) = match answer {
        Ok(line) => (line, 0),
        Err(error) => {
            fs::write(root.join("code-refusal"), error.to_string()).unwrap();
            (CODE_REFUSED, 1)
        }
    };
    // The gateway prints a login notice before both checks and transfers.
    fs::write(
        root.join("code-answer"),
        format!("Synthetic gateway notice\r\n{line}\n"),
    )
    .unwrap();
    fs::write(root.join("code-exit"), exit.to_string()).unwrap();
}
/// The server's store of every release's worker, counting what it sends.
struct Workers {
    store: PathBuf,
    current: String,
    sent: std::sync::atomic::AtomicUsize,
}
impl crate::submissions::RuntimeBuilder for Workers {
    fn slurm_runtime(&self, _: &str, _: &str, _: &str) -> Result<Runtime, ServiceError> {
        Err(ServiceError::Authority)
    }
    fn current_worker(&self) -> Option<String> {
        Some(self.current.clone())
    }
    fn worker_file(&self, sha256: &str) -> Result<(u64, fs::File), ServiceError> {
        self.sent.fetch_add(1, Ordering::SeqCst);
        let file = fs::File::open(self.store.join(&sha256[7..]))
            .map_err(|_| ServiceError::WorkerUnavailable)?;
        Ok((file.metadata().unwrap().len(), file))
    }
}
/// A backend with a delivery root, and a worker store whose worker is a script.
struct Delivering {
    f: Fixture,
    workers: Arc<Workers>,
    bytes: Vec<u8>,
    root: String,
    helper: PathBuf,
}
impl Delivering {
    fn new() -> Self {
        let f = Fixture::new();
        let base = f.root.path().to_owned();
        let bytes = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > {args}\n{CODE_CHILD}={root} {exe} --exact backends::slurm::tests::submission_tests::code_receive_child --nocapture > {log} 2>&1\ncat {answer}\nexit \"$(cat {exit})\"\n",
            args = quote(&base.join("code-args")),
            root = quote(&base),
            exe = quote(&std::env::current_exe().unwrap()),
            log = quote(&base.join("code-harness.log")),
            answer = quote(&base.join("code-answer")),
            exit = quote(&base.join("code-exit")),
        )
        .into_bytes();
        let current = helper::sha256_bytes(&bytes);
        let store = base.join("worker-store");
        fs::create_dir(&store).unwrap();
        fs::write(store.join(&current[7..]), &bytes).unwrap();
        fs::create_dir(base.join("gateway-bin")).unwrap();
        let root = format!("{}/ml-exp", f.profile.mount_root);
        Self {
            workers: Arc::new(Workers {
                store,
                current,
                sent: Default::default(),
            }),
            bytes,
            root,
            helper: base.join("gateway-bin/ml-exp-worker-rs"),
            f,
        }
    }
    fn service(&self) -> Service {
        let mut ssh = config(self.f.root.path(), "ledger");
        ssh.helper_path = self.helper.to_str().unwrap().into();
        for name in ["ssh-config", "known-hosts"] {
            fs::set_permissions(
                self.f.root.path().join(name),
                fs::Permissions::from_mode(0o600),
            )
            .unwrap();
        }
        let builder: Arc<dyn crate::submissions::RuntimeBuilder> = self.workers.clone();
        Service::open(
            self.f.settings.clone(),
            self.f.source.clone(),
            None,
            vec![Backend {
                profile: self.f.profile.clone(),
                ssh,
                runtimes: BTreeMap::from([(
                    self.f.runtime.runtime_id.clone(),
                    self.f.runtime.clone(),
                )]),
                data_helper_config: None,
                script_preparation: false,
                delivery: Some(ml_exp_core::slurm::delivery::Settings {
                    root: self.root.clone(),
                }),
                worker_binary: None,
                worker_sha256: None,
                platform: None,
                accelerator: None,
                device_model: None,
                default_runtime: None,
                shared_datasets: Vec::new(),
            }],
            true,
        )
        .unwrap()
        .with_runtime_builder(Some(builder))
        .with_run_creation(true)
        .unwrap()
    }
    fn worker_path(&self) -> String {
        format!("{}/bin/workers/{}", self.root, &self.workers.current[7..])
    }
    fn sent(&self) -> usize {
        self.workers.sent.load(Ordering::SeqCst)
    }
    /// The delivery commands the gateway ran, in order.
    fn deliveries(&self) -> Vec<String> {
        fs::read_to_string(self.f.root.path().join("deliveries"))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }
    fn sbatch_calls(&self) -> usize {
        fs::read_to_string(self.f.root.path().join("sbatch-calls"))
            .unwrap_or_default()
            .lines()
            .count()
    }
    fn slot(&self, run: &str) -> Prepared {
        self.attempt_slot(run, "attempt-001")
    }
    fn attempt_slot(&self, run: &str, attempt: &str) -> Prepared {
        serde_json::from_slice(
            &fs::read(
                self.f
                    .settings
                    .registry_root
                    .join("submissions/slots")
                    .join(format!(
                        "{}.json",
                        native::attempt_slot("demo", run, attempt).unwrap()
                    )),
            )
            .unwrap(),
        )
        .unwrap()
    }
    /// sbatch answers with this job, and sacct shows it running under the Attempt's name.
    fn observed(&self, prepared: &Prepared, job: &str) {
        let sbatch = self.f.root.path().join("sbatch");
        fs::write(
            &sbatch,
            format!(
                "#!/bin/sh\ncat >/dev/null; printf 'call\\n' >> \"$COUNTER\"; printf '{job}\\n'\n"
            ),
        )
        .unwrap();
        fs::set_permissions(&sbatch, fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(
            self.f.root.path().join("evidence"),
            format!(
                "{job}|{}|{}|h100|RUNNING|0:01|0:0",
                scheduler_job_name(&prepared.binding.run_id, &prepared.binding.attempt_id).unwrap(),
                ml_exp_core::identity::submission_marker(
                    &prepared.request.intent().submission_token
                )
                .unwrap()
            ),
        )
        .unwrap();
    }
}
fn at(transition_id: &'static str) -> Context<'static> {
    Context {
        now: NOW,
        expires: "2026-10-28T01:00:00Z",
        transition_id,
    }
}

fn running_diagnostic() -> (Delivering, Arc<Service>, String) {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let mut parent = creation_request(&d.f);
    parent.run_id = "diagnostic".into();
    parent.command.push("eval.checkpoint=old".into());
    service.create_run("demo", parent, NOW).unwrap();
    let prepared = service
        .prepare(
            "demo",
            "diagnostic",
            approval(),
            at("00000000000000000000000000000021"),
        )
        .unwrap();
    let id = prepared["submission_id"].as_str().unwrap();
    let slot = d.slot("diagnostic");
    d.f.tools(&slot);
    d.observed(&slot, "24829");
    let result = service
        .execute(
            id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000022"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(result["status"], "VERIFIED");
    (d, service, id.to_owned())
}

fn fail_diagnostic(d: &Delivering) {
    let evidence = d.f.root.path().join("evidence");
    let running = fs::read_to_string(&evidence).unwrap();
    fs::write(
        evidence,
        running.replace("|RUNNING|0:01|0:0", "|FAILED|0:01|1:0"),
    )
    .unwrap();
}

#[tokio::test]
async fn native_continue_checks_the_job_and_freezes_updated_code_and_overrides_once() {
    let (d, service, id) = running_diagnostic();
    let app = http_app_with_service(&d.f, service.clone());
    let path = "/api/runs/demo/diagnostic/continue-run";
    let tree = d.f.root.path().join("updated-code");
    fs::create_dir(&tree).unwrap();
    fs::write(tree.join("train.py"), "# corrected diagnostic\n").unwrap();
    let mut archive = ml_exp_client::sources::pack_directory(&tree).unwrap();
    let receipt =
        d.f.source
            .publish("demo", &mut archive.file, &archive.sha256, NOW)
            .unwrap();
    let updated = receipt["source_id"].as_str().unwrap();
    assert_ne!(updated, d.f.runtime.source_id.as_str());
    let body = json!({"parent_submission_id":id, "code_source_id":updated,
        "overrides":["eval.checkpoint=corrected"]})
    .to_string();
    let (active, _) = http_request(app.clone(), "POST", path, &body).await;
    assert_ne!(active, 200);
    fail_diagnostic(&d);
    let mut stale: Value = serde_json::from_str(&body).unwrap();
    stale["parent_submission_id"] = json!("another-submission");
    let (status, _) = http_request(app.clone(), "POST", path, &stale.to_string()).await;
    assert_ne!(status, 200);
    let (status, created) = http_request(app.clone(), "POST", path, &body).await;
    assert_eq!(status, 200, "{created}");
    assert_eq!(created["reused"], false);
    assert_eq!(created["scheduler_mutation_performed"], false);
    assert_eq!(created["max_gpu_hours"], 0.09);
    let child = created["run_id"].as_str().unwrap();
    assert_ne!(child, "diagnostic");
    let request: Value = serde_json::from_slice(
        &fs::read(
            d.f.root
                .path()
                .join("project/runs")
                .join(child)
                .join("request.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        request["resume_state_from"],
        json!({"run_id":"diagnostic","attempt_id":"attempt-001"})
    );
    assert_eq!(request["code_source_id"], updated);
    let manifest: Value = serde_json::from_slice(
        &fs::read(
            d.f.root
                .path()
                .join("project/runs")
                .join(child)
                .join("manifest.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["code_source_id"], updated);
    assert_eq!(
        manifest["execution"]["workdir"],
        format!("{}/code/{updated}/code", d.root)
    );
    assert_eq!(request["parameters"]["eval.checkpoint"], "corrected");
    assert_eq!(request["command"][3], "eval.checkpoint=corrected");
    let (status, again) = http_request(app, "POST", path, &body).await;
    assert_eq!(status, 200, "{again}");
    assert_eq!(again["run_id"], child);
    assert_eq!(again["reused"], true);
    assert!(
        service
            .submissions_for_attempt("demo", child, None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn native_continue_refuses_an_unregistered_checkpoint_before_publication() {
    let (d, service, id) = running_diagnostic();
    fail_diagnostic(&d);
    let changes = crate::runs::continuation::ContinueRequest {
        parent_submission_id: Some(id),
        new_run_id: Some("missing-checkpoint".into()),
        checkpoint_id: Some(format!("checkpoint.{}", "a".repeat(64))),
        ..Default::default()
    };
    assert!(matches!(
        service.continue_run("demo", "diagnostic", changes, NOW),
        Err(ServiceError::CheckpointMissing)
    ));
    assert!(
        !d.f.root
            .path()
            .join("project/runs/missing-checkpoint")
            .exists()
    );
}

#[test]
fn native_continue_freezes_an_earlier_checkpoint_and_the_current_parent_separately() {
    let (d, service, first) = running_diagnostic();
    let slot = d.slot("diagnostic");
    let context = ml_exp_core::slurm::staging::checkpoint_context(
        slot.request.intent(),
        slot.request.prepared_content().unwrap().0.as_bytes(),
    )
    .unwrap();
    let ready = json!({"step":4,"files":[{"path":"checkpoints/step-4/state.bin",
        "bytes":7,"sha256":"d".repeat(64)}]});
    let document = crate::checkpoints::Store::open_existing(&d.f.settings.registry_root)
        .unwrap()
        .register(&context, &ready, NOW)
        .unwrap();
    let checkpoint = document["checkpoint_id"].as_str().unwrap();
    fail_diagnostic(&d);
    let restart = serde_json::from_value(json!({"restart_from":{"run_id":"diagnostic"}})).unwrap();
    let cancelled = AtomicBool::new(false);
    service.retry(&first, restart, NOW, &cancelled).unwrap();
    let next = service
        .prepare(
            "demo",
            "diagnostic",
            approval(),
            at("00000000000000000000000000000023"),
        )
        .unwrap();
    let second = next["submission_id"].as_str().unwrap();
    d.observed(&d.attempt_slot("diagnostic", "attempt-002"), "24830");
    let result = service
        .execute(
            second,
            &format!("EXECUTE {second}"),
            "",
            at("00000000000000000000000000000024"),
            &cancelled,
        )
        .unwrap();
    assert_eq!(result["status"], "VERIFIED");
    fail_diagnostic(&d);
    let mut changes = crate::runs::continuation::ContinueRequest {
        checkpoint_id: Some(checkpoint.into()),
        parent_submission_id: Some(first),
        ..Default::default()
    };
    assert!(matches!(
        service.continue_run("demo", "diagnostic", changes.clone(), NOW),
        Err(ServiceError::Conflict)
    ));
    changes.parent_submission_id = Some(second.into());
    let created = service
        .continue_run("demo", "diagnostic", changes.clone(), NOW)
        .unwrap();
    let child = created["run_id"].as_str().unwrap();
    let mut frozen: native::creation::Request = serde_json::from_slice(
        &fs::read(
            d.f.root
                .path()
                .join("project/runs")
                .join(child)
                .join("request.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        json!(frozen.resume_from),
        json!({"run_id":"diagnostic",
        "attempt_id":"attempt-001","checkpoint_id":checkpoint})
    );
    assert_eq!(
        json!(frozen.resume_state_from),
        json!({"run_id":"diagnostic","attempt_id":"attempt-002"})
    );
    frozen.run_id = "diagnostic".into();
    let digest =
        ml_exp_core::canonical::digest(&json!(["native-continuation.v1", "demo", frozen])).unwrap();
    assert_eq!(child, format!("diagnostic-c{}", &digest[..6]));
    let repeated = service
        .continue_run("demo", "diagnostic", changes.clone(), NOW)
        .unwrap();
    assert_eq!(repeated["run_id"], child);
    assert_eq!(repeated["reused"], true);

    // A continuation created under the earlier naming is found, not duplicated.
    let earlier = format!("continue-{digest}");
    let mut named = changes.clone();
    named.new_run_id = Some(earlier.clone());
    service
        .continue_run("demo", "diagnostic", named, NOW)
        .unwrap();
    let repeated = service
        .continue_run("demo", "diagnostic", changes, NOW)
        .unwrap();
    assert_eq!(repeated["run_id"], earlier);
    assert_eq!(repeated["reused"], true);
}

#[test]
fn retry_accepts_a_project_found_under_the_projects_root() {
    let (mut d, service, first) = running_diagnostic();
    fail_diagnostic(&d);
    drop(service);
    let projects = d.f.root.path().join("projects");
    ml_exp_io::create_private_dir(&projects).unwrap();
    fs::rename(d.f.root.path().join("project"), projects.join("demo")).unwrap();
    d.f.settings.projects.clear();
    d.f.settings.projects_root = Some(projects.clone());
    d.f.source = Arc::new(sources::Service::open(&d.f.settings, None).unwrap());
    let restart = serde_json::from_value(json!({"restart_from":{"run_id":"diagnostic"}})).unwrap();
    d.service()
        .retry(&first, restart, NOW, &AtomicBool::new(false))
        .unwrap();
    assert!(
        projects
            .join("demo/runs/diagnostic/attempts/attempt-002/attempt.json")
            .is_file()
    );
}

fn foreign_eval_source(f: &Fixture) -> Value {
    // Same registry, different approved project and distinct source contents.
    let project = f.root.path().join("other");
    fs::create_dir_all(project.join("runs")).unwrap();
    write(
        &project.join("project.json"),
        &json!({
            "schema_version":1,"project":"other","title":"Other","run_roots":["runs"]
        }),
    );
    let settings = read_config::Settings::from_json(
        &serde_json::to_vec(&json!({
            "schema_version":1,"registry_root":f.settings.registry_root,
            "projects":[{"project":"other","project_file":project.join("project.json"),
                         "run_roots":[project.join("runs")]}]
        }))
        .unwrap(),
    )
    .unwrap();
    let sources = sources::Service::open(&settings, None).unwrap();
    let tree = project.join("snapshot");
    fs::create_dir(&tree).unwrap();
    fs::write(tree.join("other.py"), "# Other snapshot").unwrap();
    let mut archive = ml_exp_client::sources::pack_directory(&tree).unwrap();
    let receipt = sources
        .publish("other", &mut archive.file, &archive.sha256, NOW)
        .unwrap();
    receipt["source_id"].clone()
}

#[tokio::test]
async fn attach_eval_exec_delivers_only_owned_code_and_mounts_the_requested_attempt() {
    let d = Delivering::new();
    let f = &d.f;
    let root = f.root.path();
    let service = d.service();
    let mut creation = creation_request(f);
    creation.code_source_id = Some(f.runtime.source_id.clone());
    service.create_run("demo", creation, NOW).unwrap();
    service
        .prepare("demo", "created", approval(), context(1))
        .unwrap();
    let run = root.join("project/runs/created");
    let manifest: Value =
        serde_json::from_slice(&fs::read(run.join("manifest.json")).unwrap()).unwrap();
    let status =
        json!({"project":"demo","run_id":"created","attempt_id":"attempt-001","state":"SUCCEEDED"});
    write(&run.join("status.json"), &status);
    write(&run.join("attempts/attempt-001/status.json"), &status);
    service.seed_lifecycle(
        &d.slot("created"),
        json!({"phase":"METRICS_DRAINED","state":"SUCCEEDED"}),
    );
    let app = http_app_with_service(f, Arc::new(service));
    fs::write(root.join("mode"), "capture-exec").unwrap();
    let script = ml_exp_client::attach_eval::build_attach_eval_python_wrapper();
    let mut body = json!({
        "executor":f.profile.target.backend_id, "project":"demo",
        "mount_runs":["demo/created"], "command":[], "script":script,
        "env":{"ML_EXP_ATTACH_EVAL_RUN":"created","ML_EXP_ATTACH_EVAL_ATTEMPT":"attempt-001",
               "ML_EXP_ATTACH_EVAL_ARGV_JSON":"[\"$SOURCE_DIR\"]","PYTHONPATH":"existing"},
        "code_source_id":manifest["code_source_id"]
    });
    let capture =
        || -> Value { serde_json::from_slice(&fs::read(root.join("exec.json")).unwrap()).unwrap() };
    let work = format!("{}/code/{}/code", d.root, f.runtime.source_id);
    body["gpus"] = json!(1);
    let (status, reply) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 422, "{reply}");
    assert!(
        reply.to_string().contains("EXEC_GPUS_UNSUPPORTED"),
        "{reply}"
    );
    assert!(!root.join("exec.json").exists());
    body["gpus"] = json!(0);
    assert!(!Path::new(&work).exists());
    let (status, reply) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 200, "{reply}");
    let payload = capture();
    let state = format!(
        "{}/demo/created/attempts/attempt-001/state",
        f.profile.run_root
    );
    assert_eq!(payload["mounted_runs"], json!({"created":state}));
    assert_eq!(payload["eval_root"], f.profile.run_root);
    assert_eq!(payload["script"], script);
    assert_eq!(payload["env"]["SOURCE_DIR"], work);
    assert_eq!(payload["env"]["ML_EXP_SLURM_EVAL_SOURCE"], "1");
    // The wrapper prepends the snapshot only for the evaluation child.
    assert_eq!(payload["env"]["PYTHONPATH"], "existing");
    assert_eq!(
        fs::read(Path::new(&work).join("train.py")).unwrap(),
        fs::read(root.join("code/train.py")).unwrap()
    );
    let delivered = d.deliveries();
    assert!(!delivered.is_empty());

    body["code_source_id"] = Value::Null;
    let (status, reply) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 200, "{reply}");
    let bare = capture();
    assert_eq!(bare["mounted_runs"], payload["mounted_runs"]);
    assert_eq!(bare["env"], body["env"]);
    assert_eq!(calls(root), 2);

    body["env"]["MOUNTED_RUNS_JSON"] = json!("{}");
    let (status, _) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 409);
    body["env"]
        .as_object_mut()
        .unwrap()
        .remove("MOUNTED_RUNS_JSON");
    body["code_source_id"] = foreign_eval_source(f);
    let (status, _) = http_request(app.clone(), "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 409);
    body["code_source_id"] = manifest["code_source_id"].clone();
    body["env"]["ML_EXP_ATTACH_EVAL_ATTEMPT"] = json!("attempt-002");
    let (status, _) = http_request(app, "POST", "/api/exec", &body.to_string()).await;
    assert_eq!(status, 409);
    assert_eq!(calls(root), 2);
    assert_eq!(d.deliveries(), delivered);
    assert_eq!(d.sbatch_calls(), 0);
}

#[test]
fn slow_slurm_delivery_is_accepted_once_before_sbatch() {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let (now, transition_id) = crate::projects::transition_context().unwrap();
    let expires = crate::renewal::expiry(&now).unwrap();
    let clock = || Context {
        now: &now,
        expires: &expires,
        transition_id: &transition_id,
    };
    let mut request = creation_request(&d.f);
    request.run_id = "queued".into();
    request.code_source_id = Some(d.f.runtime.source_id.clone());
    service.create_run("demo", request, &now).unwrap();
    let value = service
        .prepare("demo", "queued", approval(), clock())
        .unwrap();
    let id = value["submission_id"].as_str().unwrap();
    let prepared = d.slot("queued");
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");
    // Hold the synthetic SSH process until the HTTP path has returned twice.
    let hold = d.f.root.path().join("hold");
    fs::write(&hold, "").unwrap();
    let script = d.f.root.path().join("fake-ssh");
    let original = fs::read_to_string(&script).unwrap();
    fs::write(
        &script,
        original.replacen(
            "#!/bin/sh\n",
            &format!(
                "#!/bin/sh\nwhile test -f {}; do sleep 0.02; done\n",
                quote(&hold)
            ),
            1,
        ),
    )
    .unwrap();
    service.start_dispatchers().unwrap();
    let send = || {
        service
            .dispatch(
                id,
                &format!("EXECUTE {id}"),
                "",
                clock(),
                &AtomicBool::new(false),
            )
            .unwrap()
    };
    for _ in 0..2 {
        let view = send();
        assert_eq!(view["status"], "PREPARED");
        assert_eq!(view["next_action"], "WAIT");
        assert_eq!(view["ready"], false);
        assert!(view["dispatch_phase"].is_string());
        let row = service
            .run_list_meta("demo", "queued", None)
            .unwrap()
            .unwrap();
        assert_eq!(row["run_state"], "SUBMITTING");
        assert!(row["queue_reason"].is_string());
        assert_eq!(d.sbatch_calls(), 0);
    }
    let queue =
        d.f.settings
            .registry_root
            .join("submissions/slots")
            .join(format!(
                "dispatch-{}.json",
                prepared.request.intent().target.backend_id
            ));
    let entries: Value = serde_json::from_slice(&fs::read(&queue).unwrap()).unwrap();
    assert_eq!(entries.as_array().unwrap().len(), 1);
    assert_eq!(entries[0]["action"], id);
    fs::remove_file(hold).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(
            std::time::Instant::now() < deadline,
            "delivery did not finish"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(send()["status"], "VERIFIED");
    assert_eq!(d.sbatch_calls(), 1);
    assert_eq!(d.sent(), 1);

    // A crash after the scheduler receipt but before removing the queue
    // entry must not cause a second sbatch when the service reopens.
    while Arc::strong_count(&service) > 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "dispatch thread did not go idle"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    drop(service);
    fs::write(&queue, serde_json::to_vec(&entries).unwrap()).unwrap();
    let reopened = Arc::new(d.service());
    reopened.start_dispatchers().unwrap();
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(
            std::time::Instant::now() < deadline,
            "saved queue was not drained"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(reopened.get(id, &now).unwrap()["status"], "VERIFIED");
    assert_eq!(d.sbatch_calls(), 1);
}

#[test]
fn cancel_waits_for_real_dispatch_phase_then_reuses_cancel_record() {
    let d = Delivering::new();
    let service = Arc::new(d.service());
    let (now, transition_id) = crate::projects::transition_context().unwrap();
    let expires = crate::renewal::expiry(&now).unwrap();
    let clock = || Context {
        now: &now,
        expires: &expires,
        transition_id: &transition_id,
    };
    let mut request = creation_request(&d.f);
    request.run_id = "cancel-dispatch".into();
    request.code_source_id = Some(d.f.runtime.source_id.clone());
    service.create_run("demo", request, &now).unwrap();
    let value = service
        .prepare("demo", "cancel-dispatch", approval(), clock())
        .unwrap();
    let id = value["submission_id"].as_str().unwrap();
    let prepared = d.slot("cancel-dispatch");
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");

    let hold = d.f.root.path().join("cancel-hold");
    fs::write(&hold, "").unwrap();
    let script = d.f.root.path().join("fake-ssh");
    let original = fs::read_to_string(&script).unwrap();
    fs::write(
        &script,
        original.replacen(
            "#!/bin/sh\n",
            &format!(
                "#!/bin/sh\nwhile test -f {}; do sleep 0.02; done\n",
                quote(&hold)
            ),
            1,
        ),
    )
    .unwrap();
    service.start_dispatchers().unwrap();
    let send = || {
        service
            .dispatch(
                id,
                &format!("EXECUTE {id}"),
                "",
                clock(),
                &AtomicBool::new(false),
            )
            .unwrap()
    };
    let view = send();
    assert_eq!(view["status"], "PREPARED");
    assert!(view["dispatch_phase"].is_string());

    let flag = AtomicBool::new(false);
    assert!(matches!(
        service.cancel(id, &format!("CANCEL {id}"), &now, &flag),
        Err(ServiceError::Busy)
    ));
    let busy = crate::error::Error::from(ServiceError::Busy);
    assert_eq!(busy.status, 503);
    assert_eq!(busy.code, "SUBMISSION_BUSY");
    assert!(!d.f.root.path().join("cancel-calls").exists());

    fs::remove_file(hold).unwrap();
    let queue =
        d.f.settings
            .registry_root
            .join("submissions/slots")
            .join(format!(
                "dispatch-{}.json",
                prepared.request.intent().target.backend_id
            ));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while fs::read(&queue).unwrap() != b"[]" {
        assert!(
            std::time::Instant::now() < deadline,
            "delivery did not finish"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(send()["status"], "VERIFIED");

    let scancel = d.f.root.path().join("scancel");
    fs::write(
        &scancel,
        "#!/bin/sh\n[ \"$#\" = 1 ] && [ \"$1\" = 24827 ] || exit 99\nprintf 'call\\n' >> \"$CANCEL_CALLS\"\n",
    )
    .unwrap();
    fs::set_permissions(&scancel, fs::Permissions::from_mode(0o700)).unwrap();
    let cancelled = service
        .cancel(id, &format!("CANCEL {id}"), &now, &flag)
        .unwrap();
    assert_eq!(cancelled["cancellation"]["job_id"], "24827");
    let calls = d.f.root.path().join("cancel-calls");
    assert_eq!(fs::read_to_string(&calls).unwrap(), "call\n");

    service
        .cancel(id, &format!("CANCEL {id}"), &now, &flag)
        .unwrap();
    assert_eq!(fs::read_to_string(&calls).unwrap(), "call\n");
}

#[test]
fn delivered_worker_and_code_go_once_by_content_and_every_later_run_reuses_them() {
    let d = Delivering::new();
    let service = d.service();
    // What a client needs to name the Runtime before it uploads anything.
    assert_eq!(
        service.catalogue()[0]["capabilities"]["code_delivery"]["worker_sha256"],
        d.workers.current.as_str()
    );
    let code = d.f.runtime.source_id.clone();
    let run = |id: &str| {
        let mut request = creation_request(&d.f);
        request.run_id = id.into();
        request.code_source_id = Some(code.clone());
        request
    };
    let created = service.create_run("demo", run("first"), NOW).unwrap();
    assert_eq!(created["creation_state"], "CREATED");
    let manifest: Value = serde_json::from_slice(
        &fs::read(d.f.root.path().join("project/runs/first/manifest.json")).unwrap(),
    )
    .unwrap();
    let workdir = format!("{}/code/{code}/code", d.root);
    assert_eq!(manifest["execution"]["workdir"], workdir.as_str());
    assert_eq!(manifest["code_source_id"], code.as_str());
    assert_eq!(
        manifest["native_slurm_delivery"]["worker_sha256"],
        d.workers.current.as_str()
    );
    // Created and prepared, nothing has reached the gateway yet.
    let id = service
        .prepare(
            "demo",
            "first",
            approval(),
            at("00000000000000000000000000000011"),
        )
        .unwrap()["submission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let prepared = d.slot("first");
    let (_, script) = prepared.request.prepared_content().unwrap();
    let worker = d.worker_path();
    assert!(
        script.contains(&format!("{worker} managed-launch")),
        "{script}"
    );
    assert!(script.contains("ML_EXPD_WORKER=VERIFIED"));
    assert!(!script.contains("/opt/ml-expd/bin/ml-exp-worker-rs"));
    assert!(d.deliveries().is_empty());
    d.f.tools(&prepared);
    d.observed(&prepared, "24827");
    // The synthetic gateway must append its delivery log before it can reply.
    // Block that write for one request, then retry the same prepared Action.
    let log = d.f.root.path().join("deliveries");
    fs::create_dir(&log).unwrap();
    assert!(matches!(
        service.execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000010"),
            &AtomicBool::new(false),
        ),
        Err(ServiceError::DeliveryUnavailable)
    ));
    let failed = service.get(&id, NOW).unwrap();
    assert_eq!(failed["status"], "PREPARED");
    assert_eq!(failed["delivery_failure"], "UNCONFIRMED");
    assert!(!failed.to_string().contains(log.to_str().unwrap()));
    let run_view = || {
        let submission = service.for_run("demo", "first", NOW).unwrap();
        native::project_run(
            json!({"project":"demo","run_id":"first","current_attempt_id":"attempt-001",
                "evidence":{"scheduler":{"state":"NOT_SUBMITTED"}}}),
            &submission,
        )
        .unwrap()
    };
    let pending = run_view();
    assert_eq!(pending["native_submission"]["submission_id"], id);
    assert_eq!(pending["native_submission"]["status"], "PREPARED");
    assert_eq!(
        pending["native_submission"]["delivery_failure"],
        "UNCONFIRMED"
    );
    assert_eq!(pending["evidence"]["scheduler"]["state"], "NOT_SUBMITTED");
    assert_eq!(d.sbatch_calls(), 0);
    fs::remove_dir(&log).unwrap();

    let done = service
        .execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000012"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    let recovered = service.get(&id, NOW).unwrap();
    assert_eq!(recovered["status"], "VERIFIED");
    assert!(recovered.get("delivery_failure").is_none());
    let running = run_view();
    assert_eq!(running["native_submission"]["status"], "VERIFIED");
    assert!(
        running["native_submission"]
            .get("delivery_failure")
            .is_none()
    );
    assert_eq!(running["evidence"]["scheduler"]["state"], "RUNNING");
    // The worker went once, under its hash, and the gateway's helper is now that worker:
    // nothing is uploaded by hand.
    assert_eq!(fs::read(&worker).unwrap(), d.bytes);
    assert_eq!(
        fs::metadata(&worker).unwrap().permissions().mode() & 0o777,
        0o555
    );
    assert_eq!(fs::read(&d.helper).unwrap(), d.bytes);
    assert_eq!(d.sent(), 1);
    // The code is the frozen tree, sealed, beside its listing.
    let train = Path::new(&workdir).join("train.py");
    assert_eq!(
        fs::read(&train).unwrap(),
        b"raise RuntimeError('source must not execute during admission')\n"
    );
    assert_eq!(
        fs::metadata(&train).unwrap().permissions().mode() & 0o777,
        0o400
    );
    assert!(
        Path::new(&workdir)
            .parent()
            .unwrap()
            .join(".code-manifest.json")
            .exists()
    );
    // Checked, placed, proven with the helper; code checked, then received.
    assert_eq!(d.deliveries().len(), 5, "{:?}", d.deliveries());
    assert_eq!(d.sbatch_calls(), 1);

    // Another Run of the same code reuses both copies: two checks, and nothing is sent.
    service.create_run("demo", run("second"), NOW).unwrap();
    let id = service
        .prepare(
            "demo",
            "second",
            approval(),
            at("00000000000000000000000000000013"),
        )
        .unwrap()["submission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    d.observed(&d.slot("second"), "24828");
    let done = service
        .execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000014"),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    let deliveries = d.deliveries();
    assert_eq!(deliveries.len(), 7, "{deliveries:?}");
    assert!(deliveries[6].ends_with("--check"), "{deliveries:?}");
    assert_eq!(d.sent(), 1);
    assert_eq!(d.sbatch_calls(), 2);

    // A delivered file changed afterwards, even keeping its size, stops the next
    // submission before the scheduler, and is never overwritten.
    fs::set_permissions(&train, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(
        &train,
        b"Raise RuntimeError('source must not execute during admission')\n",
    )
    .unwrap();
    fs::set_permissions(&train, fs::Permissions::from_mode(0o400)).unwrap();
    service.create_run("demo", run("third"), NOW).unwrap();
    let id = service
        .prepare(
            "demo",
            "third",
            approval(),
            at("00000000000000000000000000000015"),
        )
        .unwrap()["submission_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(matches!(
        service.execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            at("00000000000000000000000000000016"),
            &AtomicBool::new(false),
        ),
        Err(ServiceError::DeliveryRefused)
    ));
    let refusal = fs::read_to_string(d.f.root.path().join("code-refusal")).unwrap();
    assert!(refusal.contains("code file train.py"), "{refusal}");
    assert_eq!(service.get(&id, NOW).unwrap()["status"], "PREPARED");
    assert_eq!(d.sbatch_calls(), 2);
    assert!(fs::read(&train).unwrap().starts_with(b"Raise"));
}

#[test]
fn a_run_frozen_before_delivery_keeps_its_image_worker_while_the_helper_is_kept_current() {
    let d = Delivering::new();
    let service = d.service();
    // `train` was written without a delivery, as every Run before this change was.
    service
        .prepare("demo", "train", approval(), context(1))
        .unwrap();
    let prepared = d.f.prepared();
    let (_, script) = prepared.request.prepared_content().unwrap();
    assert!(script.contains("/opt/ml-expd/bin/ml-exp-worker-rs managed-launch"));
    assert!(!script.contains("bin/workers"));
    assert!(!script.contains("ML_EXPD_WORKER=VERIFIED"));
    assert_eq!(
        prepared.request.intent().staging.worker.program,
        "/opt/ml-expd/bin/ml-exp-worker-rs"
    );
    d.f.tools(&prepared);
    let id = prepared.plan["action_id"].as_str().unwrap().to_owned();
    let done = service
        .execute(
            &id,
            &format!("EXECUTE {id}"),
            "",
            context(3),
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(done["status"], "VERIFIED");
    // Only the helper: checked, placed and proven. No code goes for this Run.
    let deliveries = d.deliveries();
    assert_eq!(deliveries.len(), 3, "{deliveries:?}");
    assert!(deliveries.iter().all(|line| !line.contains("code-receive")));
    assert_eq!(fs::read(&d.helper).unwrap(), d.bytes);
}

#[test]
fn without_a_delivery_root_or_a_worker_store_code_stays_in_the_image() {
    let f = Fixture::new();
    let service = f.service("ledger", true).with_run_creation(true).unwrap();
    assert!(
        service.catalogue()[0]["capabilities"]
            .get("code_delivery")
            .is_none()
    );
    let mut request = creation_request(&f);
    request.code_source_id = Some(f.runtime.source_id.clone());
    match service.create_run("demo", request, NOW) {
        Err(ServiceError::Admission(cause)) => {
            assert_eq!(cause.0, native::creation::CODE_DELIVERY_UNSUPPORTED)
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    // A root alone is not enough: the server must keep the workers it would send.
    let d = Delivering::new();
    let mut ssh = config(d.f.root.path(), "ledger");
    ssh.helper_path = d.helper.to_str().unwrap().into();
    for name in ["ssh-config", "known-hosts"] {
        fs::set_permissions(
            d.f.root.path().join(name),
            fs::Permissions::from_mode(0o600),
        )
        .unwrap();
    }
    let storeless = Service::open(
        d.f.settings.clone(),
        d.f.source.clone(),
        None,
        vec![Backend {
            profile: d.f.profile.clone(),
            ssh,
            runtimes: BTreeMap::new(),
            data_helper_config: None,
            script_preparation: false,
            delivery: Some(ml_exp_core::slurm::delivery::Settings {
                root: d.root.clone(),
            }),
            worker_binary: None,
            worker_sha256: None,
            platform: None,
            accelerator: None,
            device_model: None,
            default_runtime: None,
            shared_datasets: Vec::new(),
        }],
        true,
    )
    .unwrap();
    assert!(!storeless.delivers_code("slurm-test"));
    assert!(
        storeless.catalogue()[0]["capabilities"]
            .get("code_delivery")
            .is_none()
    );
}

/// Real persisted attempt and worker. Only SSH and the scheduler are local doubles.
pub(crate) struct ModelAttempt {
    fixture: Fixture,
    pub(crate) prepared: Prepared,
}

impl ModelAttempt {
    pub(crate) fn new(command: &str) -> Self {
        let fixture = managed_fixture(command);
        let service = fixture.service("ledger", true);
        let initial = service
            .prepare("demo", "train", approval(), context(1))
            .unwrap();
        let id = initial["submission_id"].as_str().unwrap();
        let prepared = fixture.prepared();
        fixture.tools(&prepared);
        service
            .execute(
                id,
                &format!("EXECUTE {id}"),
                "",
                context(3),
                &AtomicBool::new(false),
            )
            .unwrap();
        service
            .refresh_scheduler(id, NOW, &AtomicBool::new(false))
            .unwrap();
        Self { fixture, prepared }
    }

    pub(crate) fn action(&self) -> &str {
        self.prepared.plan["action_id"].as_str().unwrap()
    }

    pub(crate) fn reopen(&self) -> Service {
        self.fixture.service("ledger", true)
    }

    pub(crate) fn complete_job(&self, service: &Service) {
        let file = self.fixture.root.path().join("evidence");
        let job = fs::read_to_string(&file)
            .unwrap()
            .replace("|RUNNING|0:01|", "|COMPLETED|00:00:54|");
        fs::write(file, job).unwrap();
        service
            .refresh_scheduler(self.action(), NOW, &AtomicBool::new(false))
            .unwrap();
    }

    pub(crate) fn receive(&self, service: &Service) {
        let request = &self.prepared.request;
        let plan = ml_exp_core::slurm::staging::plan(
            request.intent(),
            request.prepared_content().unwrap().0.as_bytes(),
        )
        .unwrap()
        .unwrap();
        let config = plan.managed.unwrap().config;
        ml_exp_worker::managed::initialize(&config).unwrap();
        ml_exp_worker::managed::run(&config, &AtomicBool::new(false)).unwrap();
        service
            .refresh(self.action(), NOW, &AtomicBool::new(false))
            .unwrap();
    }

    pub(crate) fn assert_display(&self, service: &Service, case: &crate::model::Case) {
        let meta = service
            .run_list_meta("demo", "train", Some("attempt-001"))
            .unwrap()
            .unwrap();
        assert_eq!(meta["run_state"], case.state["display"], "{case:?}");
        if case.state["schedulerOK"] == true {
            assert_eq!(
                service.get(self.action(), NOW).unwrap()["run_state"],
                case.state["display"],
                "{case:?}"
            );
        }
        assert_eq!(
            fs::read_to_string(self.fixture.root.path().join("sbatch-calls")).unwrap(),
            "call\n"
        );
    }

    pub(crate) fn initial(graph: &[crate::model::Case]) -> &crate::model::Case {
        graph
            .iter()
            .find(|c| c.state["schedulerOK"] == false && c.state["worker"] == "Missing")
            .unwrap()
    }

    pub(crate) fn receipt<'a>(
        graph: &'a [crate::model::Case],
        from: &crate::model::Case,
        worker: &str,
    ) -> &'a crate::model::Case {
        let mut targets = from.next["Receive"]
            .iter()
            .map(|&id| &graph[id])
            .filter(|c| c.state["worker"] == worker);
        let target = targets
            .next()
            .unwrap_or_else(|| panic!("no {worker} receipt from {from:?}"));
        assert!(targets.next().is_none());
        eprintln!("{} --Receive--> {}", from.state, target.state);
        target
    }
}

#[test]
fn model_completion_receipt_order() {
    let graph = crate::model::graph("Completion");
    for (command, worker) in [("exit 0", "Clean"), ("exit 7", "Failed")] {
        for worker_first in [true, false] {
            let attempt = ModelAttempt::new(command);
            let service = attempt.reopen();
            let mut case = ModelAttempt::initial(&graph);
            attempt.assert_display(&service, case);
            for receive in [worker_first, !worker_first] {
                if receive {
                    attempt.receive(&service);
                    case = ModelAttempt::receipt(&graph, case, worker);
                } else {
                    attempt.complete_job(&service);
                    case = case.step(&graph, "JobCompleted");
                }
                attempt.assert_display(&service, case);
            }
            drop(service);
            attempt.assert_display(&attempt.reopen(), case);
        }
    }
}

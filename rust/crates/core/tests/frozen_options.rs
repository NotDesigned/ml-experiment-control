//! What a Run with every option freezes, and what its worker then sees. The server and the
//! Slurm gateway may run different releases, so each digest here must survive a refactor.
use ml_exp_core::{
    canonical,
    cloud::{exchange, pai, run},
    datasets,
    first_submission::native::{self, creation},
    slurm::{self, helper, managed as slurm_managed},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const NOW: &str = "2026-10-29T00:00:00Z";

fn sha(digit: &str) -> String {
    format!("sha256:{}", digit.repeat(64))
}
fn digest(value: &Value) -> String {
    canonical::protocol_identity(value).unwrap()
}
fn request(executor: &str) -> creation::Request {
    serde_json::from_value(json!({
        "run_id":"train","runtime_id":format!("runtime.{}", "1".repeat(64)),"executor":executor,
        "command":["train.py","--lr","1"],"resources":{"gpus":2,"cpus":8,"memory_gb":64},
        "walltime_seconds":3600,"seed":42,"env":{"PYTHONPATH":"src"},"group":"ablation",
        "torchrun":true,"drain_grace_seconds":120,"stall_timeout_seconds":600,
        "min_gpus":1,"fallback_timeout_seconds":300,"target_gpus":4,
        "wandb":{"project":"curves"},"mlflow":{"enabled":false},"artifacts":{"required_files":["eval.json"]},
        "resume_state_from":{"project":"other","run_id":"earlier","attempt_id":"attempt-002"},
        "mount_runs":[{"name":"base","run_id":"teacher","attempt_id":"attempt-001"},
            {"name":"far","project":"other","run_id":"student","attempt_id":"attempt-003"}],
        "shared_data":["corpus"]
    }))
    .unwrap()
}
/// The environment that options add, apart from what every worker has.
fn options(environment: &BTreeMap<String, String>) -> Vec<String> {
    environment
        .iter()
        .filter(|(name, _)| {
            name.starts_with("ML_EXP_")
                || [
                    "RESUME_STATE_DIR",
                    "MOUNTED_RUNS_JSON",
                    "PYTHONUNBUFFERED",
                    "DATASETS_JSON",
                    "SHARED_DATASETS_JSON",
                ]
                .contains(&name.as_str())
        })
        .map(|(name, value)| format!("{name}={value}"))
        .collect()
}

#[test]
fn every_option_of_a_slurm_run_keeps_its_documents_and_its_worker_config() {
    let digest_a = sha("a");
    let profile: native::Profile = serde_json::from_value(json!({
        "target":{"backend_id":"slurm-test","profile_sha256":digest_a,"storage_scope":digest_a},
        "ssh_alias":"cluster","partition":"gpu","account":"team","qos":"normal","gpu_type":"h200",
        "mount_root":"/shared","run_root":"/shared/runs","data_root":"/shared/datasets",
        "max_gpus":8,"max_cpus":64,"max_memory_gb":512,"max_walltime_seconds":86400}))
    .unwrap();
    let runtime: native::Runtime = serde_json::from_value(json!({
        "runtime_id":format!("runtime.{}", "1".repeat(64)),"source_id":format!("source.{}", "2".repeat(64)),
        "image_id":digest_a,"sif_path":"/shared/images/code.sif","sif_sha256":digest_a,
        "oci_image":format!("registry.example/team/code@{digest_a}"),"source_dir":"/workspace",
        "worker":{"program":"/opt/ml-expd/worker","base_environment":{"PATH":"/usr/bin:/bin"},"runtime_environment":[]}}))
    .unwrap();
    let mut documents = creation::plan(
        "demo",
        &request("slurm-test"),
        &profile,
        &runtime,
        creation::Authority {
            project_sha256: &digest_a,
            source_receipt_sha256: &digest_a,
            backend_config_sha256: &digest_a,
            checkpoint: None,
            datasets: &[],
            tracking_route: None,
            delivery: None,
        },
        NOW,
    )
    .map_err(|error| error.0)
    .unwrap();
    documents.run["native_creation"]["shared_datasets"] = json!({"corpus":"/shared/corpus"});
    documents.run["native_creation"]["project_cache"] = json!(true);
    let cases: Value = serde_json::from_str(include_str!("fixtures/slurm/cases.json")).unwrap();
    let mut spec: slurm::JobSpec =
        serde_json::from_value(cases["render_cases"][0]["spec"].clone()).unwrap();
    spec.storage.run_dir = format!("/shared/project/runs/demo/{}", spec.run_id);
    let scope = helper::Scope {
        project: "demo".into(),
        run_id: spec.run_id.clone(),
        attempt_id: spec.attempt_id.clone(),
    };
    let worker = slurm_managed::Runtime {
        program: "/opt/ml-expd/worker".into(),
        base_environment: BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
        runtime_environment: vec![],
    };
    let package =
        slurm_managed::plan_for_document(&scope, &spec, &worker, &documents.run, &[]).unwrap();
    let mut seen = options(&package.manifest.environment);
    seen.extend([
        documents.run["evaluation"]["protocol_id"]
            .as_str()
            .unwrap()
            .to_owned(),
        digest(&documents.run),
        package.config.digest().unwrap(),
    ]);
    assert_eq!(
        seen,
        [
            "DATASETS_JSON={\"corpus\":\"/shared/corpus\"}",
            "ML_EXP_DRAIN_GRACE_SECONDS=120",
            "ML_EXP_HEARTBEAT_PATH=/shared/project/runs/demo/native-reference/attempts/attempt-001/state/.heartbeat",
            "ML_EXP_MOUNT_BASE=/shared/project/runs/demo/teacher/attempts/attempt-001/state",
            "ML_EXP_MOUNT_FAR=/shared/project/runs/other/student/attempts/attempt-003/state",
            "ML_EXP_SHARED_CORPUS=/shared/corpus",
            "ML_EXP_STALL_TIMEOUT_SECONDS=600",
            "ML_EXP_WALLTIME_SECONDS=600",
            "MOUNTED_RUNS_JSON={\"base\":\"/shared/project/runs/demo/teacher/attempts/attempt-001/state\",\"far\":\"/shared/project/runs/other/student/attempts/attempt-003/state\"}",
            "PYTHONUNBUFFERED=1",
            "RESUME_STATE_DIR=/shared/project/runs/other/earlier/attempts/attempt-002/state",
            "SHARED_DATASETS_JSON={\"corpus\":\"/shared/corpus\"}",
            "sha256:fe99cc259fa6349015b155dc642d225631f4c4582ea6445782bb1b13a3ae8009",
            "sha256:66731935912ff49f2c50e71e81262af09093a811f6b878efee0ebeb3c03b8773",
            "2f9f218bea68540a295c55720a9881a0e94f4ea00ee37bbd7e47ee1384c3fb4f",
        ]
    );
}

#[test]
fn every_option_of_a_cloud_run_keeps_its_documents_and_its_worker_config() {
    let digest_a = sha("a");
    let root = "/mnt/workspace/ml-expd/runs";
    let data_root = "/mnt/workspace/ml-expd/datasets";
    let runtime: run::Runtime = serde_json::from_value(json!({
        "runtime_id":format!("runtime.{}", "1".repeat(64)),"source_id":format!("source.{}", "2".repeat(64)),
        "image":format!("registry.example/team/code@{digest_a}"),"source_dir":"/workspace",
        "worker_path":"/opt/ml-expd/worker","worker_sha256":sha("d")}))
    .unwrap();
    let target = helper::Target {
        backend_id: "pai-h200".into(),
        profile_sha256: digest_a.clone(),
        storage_scope: digest_a.clone(),
    };
    let mut documents = run::documents(
        "demo",
        &request("pai-h200"),
        &runtime,
        run::Authority {
            project_sha256: &digest_a,
            source_receipt_sha256: &digest_a,
            profile_sha256: &digest_a,
            tracking_route: &json!({"enabled":false}),
            target: &target,
            run_root: root,
            data_root,
            datasets: &[] as &[datasets::Receipt],
            checkpoint: None,
            checkpoint_source_scope: None,
        },
        NOW,
    )
    .map_err(|error| error.0)
    .unwrap();
    let authored = digest(&documents.run);
    for document in [&mut documents.run, &mut documents.attempt] {
        document["native_cloud"]["storage"] =
            json!({"mount":"/mnt/workspace","runs":root,"datasets":data_root});
        document["native_cloud"]["shared_datasets"] = json!({"corpus":"/mnt/workspace/corpus"});
        document["native_cloud"]["project_cache"] = json!(true);
    }
    let bytes = |value: &Value| helper::sha256_bytes(&serde_json::to_vec(value).unwrap());
    let execution = run::execution(
        &documents.run,
        &documents.attempt,
        native::Binding {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            project_sha256: digest_a.clone(),
            run_sha256: bytes(&documents.run),
            attempt_sha256: bytes(&documents.attempt),
            source_receipt_sha256: digest_a.clone(),
            backend_config_sha256: digest_a.clone(),
        },
        &runtime,
        root,
        &"0".repeat(32),
        pai::Allocation::Guaranteed,
        exchange::Channel {
            url: "https://api.example/api/worker-exchange/demo/train/attempt-001".into(),
            token: "e".repeat(64),
        },
    )
    .map_err(|error| error.0)
    .unwrap();
    let package = execution.package().map_err(|error| error.0).unwrap();
    let mut seen = options(&package.manifest.environment);
    seen.extend([
        documents.run["evaluation"]["protocol_id"]
            .as_str()
            .unwrap()
            .to_owned(),
        authored,
        package.config.digest().unwrap(),
    ]);
    assert_eq!(
        seen,
        [
            "DATASETS_JSON={\"corpus\":\"/mnt/workspace/corpus\"}",
            "ML_EXP_DRAIN_GRACE_SECONDS=120",
            "ML_EXP_HEARTBEAT_PATH=/mnt/workspace/ml-expd/runs/demo/train/attempt-001/state/.heartbeat",
            "ML_EXP_MOUNT_BASE=/mnt/workspace/ml-expd/runs/demo/teacher/attempt-001/state",
            "ML_EXP_MOUNT_FAR=/mnt/workspace/ml-expd/runs/other/student/attempt-003/state",
            "ML_EXP_SHARED_CORPUS=/mnt/workspace/corpus",
            "ML_EXP_STALL_TIMEOUT_SECONDS=600",
            "ML_EXP_WALLTIME_SECONDS=3600",
            "MOUNTED_RUNS_JSON={\"base\":\"/mnt/workspace/ml-expd/runs/demo/teacher/attempt-001/state\",\"far\":\"/mnt/workspace/ml-expd/runs/other/student/attempt-003/state\"}",
            "PYTHONUNBUFFERED=1",
            "RESUME_STATE_DIR=/mnt/workspace/ml-expd/runs/other/earlier/attempt-002/state",
            "SHARED_DATASETS_JSON={\"corpus\":\"/mnt/workspace/corpus\"}",
            "sha256:8923ff83f65ffd51232affa6b91e13b472dea52c8e6ff14ba19c9cc435959223",
            "sha256:76fb9d485fc9e94213aa46aa26bafda7955ff4ae758061200f4126b443ee2200",
            "98582d57fad268197ca2bf67b17409ec659c0bb3410bb5036f9bc3f84749c54f",
        ]
    );
}

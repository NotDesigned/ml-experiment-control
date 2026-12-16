//! End-to-end integration test for the bare-metal Docker + Huawei Ascend NPU backend:
//! config & catalogue -> live `npu-smi` capacity -> Run creation with prebuilt runtime
//! + delivered code -> Prepare (`baremetal::LaunchPlan`) -> Execute (worker+code delivery
//! + NPU lease + fake `docker run`) -> Observe (`RUNNING`) -> Cancel (`CANCELLED` + lease release).
#![cfg(unix)]

use flate2::{Compression, write::GzEncoder};
use ml_exp_core::{
    baremetal::{DEFAULT_ASCEND_RUNTIME_ENV, LAUNCH_FORMAT, LaunchPlan},
    first_submission::native::{self, Approval, BackendKind, Profile, Runtime, creation},
    slurm::{self, helper},
};
use ml_exp_server::{
    backends::slurm::{
        Budget, SshConfig,
        service::{Backend, Context, Service},
    },
    read_config::{Project, Settings},
    sources,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

fn write_exec(path: &Path, body: &str) {
    fs::write(path, body).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn worker_bin() -> PathBuf {
    let server_bin = std::env::current_exe().unwrap();
    let deps_dir = server_bin.parent().unwrap();
    let target_dir = deps_dir.parent().unwrap();
    let candidate = target_dir.join("ml-exp-worker-rs");
    if candidate.is_file() {
        return candidate;
    }
    // Fallback: locate in deps or workspace target
    panic!(
        "ml-exp-worker-rs binary not found at {}; build ml-exp-worker before running this test",
        candidate.display()
    );
}

#[test]
fn baremetal_ascend_end_to_end_capacity_submit_observe_and_cancel() {
    let worker = worker_bin();
    let worker_bytes = fs::read(&worker).unwrap();
    let worker_sha = helper::sha256_bytes(&worker_bytes);

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::set_permissions(root, fs::Permissions::from_mode(0o700)).unwrap();

    // 1. Initialize server registry, project, sources, and slurm/baremetal submission store.
    let registry = root.join("registry");
    ml_exp_server::read_config::initialize(&registry).unwrap();
    let project_file = root.join("project.json");
    fs::write(
        &project_file,
        serde_json::to_vec(&json!({
            "schema_version": 1,
            "project": "demo",
            "title": "Ascend baremetal demo",
            "run_roots": ["local-runs"]
        }))
        .unwrap(),
    )
    .unwrap();
    let local_runs = root.join("local-runs");
    fs::create_dir(&local_runs).unwrap();
    let settings = Settings {
        schema_version: 1,
        registry_root: registry.clone(),
        projects_root: None,
        projects: vec![Project {
            project: "demo".into(),
            project_file,
            run_roots: vec![local_runs],
            runs: Vec::new(),
            discover_runs: Some(true),
        }],
        source_policy: None,
    };
    sources::Service::initialize(&settings).unwrap();
    Service::initialize(&settings).unwrap();
    let source_svc = Arc::new(sources::Service::open(&settings, None).unwrap());

    // Upload a tiny user code archive (no Dockerfile at all!).
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    {
        let mut tar = tar::Builder::new(&mut gz);
        let script = b"print('hello ascend')\n";
        let mut hdr = tar::Header::new_gnu();
        hdr.set_size(script.len() as u64);
        hdr.set_mode(0o644);
        hdr.set_cksum();
        tar.append_data(&mut hdr, "train.py", &script[..]).unwrap();
        tar.finish().unwrap();
    }
    let tar_buf = gz.finish().unwrap();
    let archive_sha = helper::sha256_bytes(&tar_buf);
    let mut cursor = std::io::Cursor::new(&tar_buf);
    let imported = source_svc
        .publish(
            "demo",
            &mut cursor,
            archive_sha.strip_prefix("sha256:").unwrap(),
            "2026-12-02T00:00:00Z",
        )
        .unwrap();
    let code_source_id = imported["source_id"].as_str().unwrap().to_owned();

    // 2. Set up bare-metal host directories & fake docker + fake npu-smi (real hidevlab layout).
    let mount_root = root.join("mnt-share-ml-exp");
    let run_root = mount_root.join("runs");
    let data_root = mount_root.join("datasets");
    let delivered_root = mount_root.join("delivered");
    let helper_root = mount_root.join("helper-state");
    let bm_state_root = mount_root.join("baremetal-state");
    let bin_dir = mount_root.join("bin");
    for d in [
        &mount_root,
        &run_root,
        &data_root,
        &delivered_root,
        &bin_dir,
    ] {
        fs::create_dir_all(d).unwrap();
    }
    let remote_helper_bin = bin_dir.join("ml-exp-worker-rs");
    fs::copy(&worker, &remote_helper_bin).unwrap();
    fs::set_permissions(&remote_helper_bin, fs::Permissions::from_mode(0o755)).unwrap();

    let image_sha = format!("sha256:{}", "e".repeat(64));
    let image_ref = "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-mm:v26.2.0";
    let docker_db = root.join("docker-db");
    fs::create_dir(&docker_db).unwrap();
    let fake_docker = root.join("fake-docker");
    write_exec(
        &fake_docker,
        &format!(
            r#"#!/bin/sh
set -eu
db="{db}"
cmd="$1"
shift
case "$cmd" in
  image)
    echo "{img}|"
    ;;
  run)
    name=""
    labels=""
    npu_env=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --name) name="$2"; shift 2 ;;
        --label) labels="$labels|$2"; shift 2 ;;
        -e)
          case "$2" in
            ASCEND_RT_VISIBLE_DEVICES=*) npu_env="$2" ;;
          esac
          shift 2 ;;
        *) shift ;;
      esac
    done
    echo "running|0|false|2026-12-02T00:00:00Z|0001-01-01T00:00:00Z$labels" > "$db/$name.state"
    echo "$npu_env" > "$db/$name.env"
    echo "cid-$name"
    ;;
  inspect)
    for arg in "$@"; do last="$arg"; done
    if [ ! -f "$db/$last.state" ]; then exit 1; fi
    raw="$(cat "$db/$last.state")"
    status="$(echo "$raw" | cut -d'|' -f1)"
    code="$(echo "$raw" | cut -d'|' -f2)"
    oom="$(echo "$raw" | cut -d'|' -f3)"
    start="$(echo "$raw" | cut -d'|' -f4)"
    fin="$(echo "$raw" | cut -d'|' -f5)"
    jid="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.job_id=//p')"
    jname="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.job_name=//p')"
    comm="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.comment=//p')"
    part="$(echo "$raw" | tr '|' '\n' | sed -n 's/^org.ml-expd.partition=//p')"
    printf '%s|%s|%s|%s|%s|%s|%s|%s|%s\n' "$status" "$code" "$oom" "$start" "$fin" "$jid" "$jname" "$comm" "$part"
    ;;
  stop)
    for arg in "$@"; do last="$arg"; done
    if [ -f "$db/$last.state" ]; then
      sed -i 's/^running|0|/exited|143|/' "$db/$last.state"
    fi
    ;;
esac
"#,
            db = docker_db.display(),
            img = image_sha
        ),
    );
    let fake_npu_smi = root.join("fake-npu-smi");
    write_exec(
        &fake_npu_smi,
        r#"#!/bin/sh
cat <<'EOF'
+------------------------------------------------------------------------------------------------------------------+
| npu-smi 25.1.rc3                                 Version: 25.1.rc3                                               |
+--------+------------------+---------------+----------------------------------------------------------------------+
| NPU ID | Name             | Health        | Power(W)              Temp(C)                  Hugepages-Usage(page) |
|        |                  | Bus-Id        | NPU Util(%)           Memory-Usage(MB)         HBM-Usage(MB)         |
+========+==================+===============+======================================================================+
| 0      | Ascend950DT      | OK            | 390.6                 51                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4818  / 98304         |
+===========================+===============+======================================================================+
| 1      | Ascend950DT      | OK            | 392.5                 50                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4817  / 98304         |
+===========================+===============+======================================================================+
| 2      | Ascend950DT      | OK            | 391.0                 51                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4819  / 98304         |
+===========================+===============+======================================================================+
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU ID                    | Process id    | Process name       | Process memory(MB)    | Process id in container |
+===========================+===============+======================================================================+
| No running processes found in NPU 0                                                                              |
+===========================+===============+======================================================================+
| 1                         | 77777         | python3            | 65536                 | 42                      |
+===========================+===============+======================================================================+
| No running processes found in NPU 2                                                                              |
+===========================+===============+======================================================================+
EOF
"#,
    );

    let target = helper::Target {
        backend_id: "ascend-950dt".into(),
        profile_sha256: helper::sha256_bytes(b"ascend-profile"),
        storage_scope: helper::sha256_bytes(b"ascend-storage"),
    };
    let helper_cfg_path = mount_root.join("helper.json");
    let helper_cfg = json!({
        "root": helper_root,
        "shared_run_root": run_root,
        "target": target,
        "sbatch_program": remote_helper_bin,
        "environment": { "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" },
        "lock_timeout_seconds": 15,
        "execution_timeout_seconds": 60,
        "stdio_timeout_seconds": 20,
        "scheduler": {
            "sacct_program": remote_helper_bin,
            "squeue_program": remote_helper_bin,
            "scancel_program": remote_helper_bin,
            "partition": "ascend950dt"
        },
        "baremetal": {
            "state_root": bm_state_root,
            "node_name": "hidevlab-bj",
            "partition": "ascend950dt",
            "docker_program": fake_docker,
            "npu_smi_program": fake_npu_smi,
            "allowed_npu_ids": [0, 1, 2],
            "hbm_busy_threshold_mb": 16384,
            "privileged": true,
            "network_mode": "host",
            "ipc_mode": "host",
            "host_binds": ["/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro"],
            "extra_env": {"HCCL_WHITELIST_DISABLE": "1"}
        }
    });
    fs::write(&helper_cfg_path, serde_json::to_vec(&helper_cfg).unwrap()).unwrap();
    fs::set_permissions(&helper_cfg_path, fs::Permissions::from_mode(0o600)).unwrap();

    // Initialize remote helper state once.
    let init = std::process::Command::new(&remote_helper_bin)
        .args([
            "slurm-helper",
            "--config",
            helper_cfg_path.to_str().unwrap(),
            "--initialize",
        ])
        .status()
        .unwrap();
    assert!(init.success(), "baremetal helper --initialize failed");

    // Local fake `ssh` binary that strips ssh flags up to `-- <alias>` and execs the remote command locally.
    let fake_ssh = root.join("fake-ssh");
    write_exec(
        &fake_ssh,
        r#"#!/bin/sh
set -eu
while [ "$1" != "--" ]; do shift; done
shift # --
shift # alias
if [ "$1" = "sh" ] && [ "$2" = "-c" ]; then
  # Unwrap single-quoted shell script argument produced by delivery.rs
  script="$3"
  eval "exec sh -c $script"
fi
exec "$@"
"#,
    );
    let ssh_config = root.join("ssh-config");
    let known_hosts = root.join("known-hosts");
    fs::write(&ssh_config, "Host hidevlab-bj\n  HostName 127.0.0.1\n").unwrap();
    fs::set_permissions(&ssh_config, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&known_hosts, "127.0.0.1 ssh-ed25519 AAAA\n").unwrap();
    fs::set_permissions(&known_hosts, fs::Permissions::from_mode(0o600)).unwrap();

    let runtime_id = format!("runtime.{}", "e".repeat(64));
    let runtime = Runtime {
        runtime_id: runtime_id.clone(),
        source_id: String::new(),
        image_id: image_sha.clone(),
        sif_path: String::new(),
        sif_sha256: String::new(),
        oci_image: image_ref.into(),
        worker: slurm::managed::Runtime {
            program: remote_helper_bin.to_str().unwrap().into(),
            base_environment: BTreeMap::new(),
            runtime_environment: DEFAULT_ASCEND_RUNTIME_ENV
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        },
        source_dir: "/workspace".into(),
        prebuilt: true,
        name: Some("mindspeed-mm".into()),
    };
    let profile = Profile {
        kind: BackendKind::Baremetal,
        target: target.clone(),
        ssh_alias: "hidevlab-bj".into(),
        partition: "ascend950dt".into(),
        account: "baremetal".into(),
        qos: "normal".into(),
        launcher: Default::default(),
        gpu_request: Default::default(),
        gpu_type: "Ascend950DT".into(),
        mount_root: mount_root.to_str().unwrap().into(),
        run_root: run_root.to_str().unwrap().into(),
        data_root: data_root.to_str().unwrap().into(),
        max_gpus: 3,
        max_cpus: 192,
        max_memory_gb: 2048,
        max_walltime_seconds: 86400,
    };

    let service = Service::open(
        settings,
        source_svc,
        None,
        vec![Backend {
            profile,
            ssh: SshConfig {
                target,
                ssh_binary: fake_ssh,
                config_file: ssh_config,
                known_hosts_file: known_hosts,
                target_alias: "hidevlab-bj".into(),
                helper_path: remote_helper_bin.to_str().unwrap().into(),
                helper_config_path: helper_cfg_path.to_str().unwrap().into(),
                local_cwd: root.to_path_buf(),
                agent_socket: None,
                budget: Budget {
                    timeout: Duration::from_secs(20),
                    connect_timeout_seconds: 5,
                    termination_grace: Duration::from_secs(2),
                    drain_grace: Duration::from_secs(2),
                },
            },
            runtimes: BTreeMap::from([(runtime_id.clone(), runtime)]),
            data_helper_config: None,
            script_preparation: false,
            delivery: Some(slurm::delivery::Settings {
                root: delivered_root.to_str().unwrap().into(),
            }),
            worker_binary: Some(worker),
            worker_sha256: Some(worker_sha.clone()),
            platform: Some("linux/arm64".into()),
            accelerator: Some("npu".into()),
            device_model: Some("Ascend950DT".into()),
            default_runtime: Some(runtime_id.clone()),
            shared_datasets: Vec::new(),
        }],
        true,
    )
    .unwrap()
    .with_run_creation(true)
    .unwrap();

    // 3. Verify catalogue advertises baremetal, Ascend950DT, prebuilt runtime, and code delivery.
    let cat = service.catalogue();
    assert_eq!(cat.len(), 1);
    assert_eq!(cat[0]["executor_id"], "ascend-950dt");
    assert_eq!(cat[0]["kind"], "baremetal");
    assert_eq!(cat[0]["accelerator"], "npu");
    assert_eq!(cat[0]["device_model"], "Ascend950DT");
    assert_eq!(cat[0]["capabilities"]["oci_to_sif"], false);
    assert_eq!(
        cat[0]["capabilities"]["code_delivery"]["worker_sha256"],
        worker_sha
    );
    assert_eq!(
        cat[0]["capabilities"]["prebuilt_runtimes"][0]["name"],
        "mindspeed-mm"
    );

    // 4. Refresh live capacity over SSH -> npu-smi info reports 3 total, 2 free (0, 2; NPU 1 is external).
    let cap = service
        .capacity("ascend-950dt", true, "2026-12-02T08:00:00Z")
        .unwrap();
    assert_eq!(cap["status"], "OBSERVED");
    assert_eq!(cap["data"]["source"], "baremetal");
    assert_eq!(cap["data"]["resources"]["gpus"]["total"], 3);
    assert_eq!(cap["data"]["resources"]["gpus"]["unallocated"], 2);
    assert_eq!(cap["data"]["ascend"]["free_npu_ids"], json!([0, 2]));

    // 5. Create Run using prebuilt runtime + code_source_id (zero build!).
    let create_req: creation::Request = serde_json::from_value(json!({
        "run_id": "ascend-smoke",
        "runtime_id": runtime_id,
        "executor": "ascend-950dt",
        "command": ["python3", "train.py"],
        "resources": {"gpus": 1, "cpus": 8, "memory_gb": 32},
        "walltime_seconds": 600,
        "seed": 42,
        "code_source_id": code_source_id
    }))
    .unwrap();
    let created = service
        .create_run("demo", create_req, "2026-12-02T08:00:01Z")
        .unwrap();
    assert_eq!(created["run_id"], "ascend-smoke");

    // 6. Prepare submission -> frozen script must be a valid baremetal LaunchPlan JSON.
    let prepared = service
        .prepare(
            "demo",
            "ascend-smoke",
            Approval {
                max_gpu_hours: 1.0,
                reason: "ascend smoke test".into(),
            },
            Context {
                now: "2026-12-02T08:00:02Z",
                expires: "2026-12-02T09:00:02Z",
                transition_id: "00000000000000000000000000000001",
            },
        )
        .unwrap();
    let action_id = prepared["submission_id"].as_str().unwrap().to_owned();
    let slot_file = registry.join("submissions/slots").join(format!(
        "{}.json",
        native::slot("demo", "ascend-smoke").unwrap()
    ));
    let saved_slot: Value = serde_json::from_slice(&fs::read(slot_file).unwrap()).unwrap();
    let script_str = saved_slot["request"]["operation"]["script"]
        .as_str()
        .unwrap();
    let plan = LaunchPlan::decode(script_str.as_bytes()).unwrap();
    assert_eq!(plan.format, LAUNCH_FORMAT);
    assert_eq!(plan.npus, 1);
    assert_eq!(plan.image, image_ref);

    // 7. Execute submission -> delivers worker + code, allocates NPU 0, starts fake docker container.
    let cancelled = AtomicBool::new(false);
    let executed = service
        .execute(
            &action_id,
            &format!("EXECUTE {action_id}"),
            "ascend smoke",
            Context {
                now: "2026-12-02T08:00:03Z",
                expires: "2026-12-02T09:00:03Z",
                transition_id: "00000000000000000000000000000002",
            },
            &cancelled,
        )
        .unwrap();
    assert_eq!(executed["status"], "VERIFIED");
    let job_id = executed["execution"]["result"]["submission"]["backend_job_id"]
        .as_str()
        .unwrap();
    assert_eq!(job_id, "100001");
    assert_eq!(
        executed["execution"]["result"]["observation"]["status"]["state"],
        "RUNNING"
    );
    let env_file = docker_db.join("ml-expd-job-100001.env");
    assert_eq!(
        fs::read_to_string(env_file).unwrap().trim(),
        "ASCEND_RT_VISIBLE_DEVICES=0"
    );

    // Capacity now reflects NPU 0 leased by ml-exp, NPU 1 external, only NPU 2 free!
    let cap_running = service
        .capacity("ascend-950dt", true, "2026-12-02T08:00:35Z")
        .unwrap();
    assert_eq!(cap_running["data"]["resources"]["gpus"]["unallocated"], 1);
    assert_eq!(cap_running["data"]["ascend"]["free_npu_ids"], json!([2]));

    // 8. Cancel job -> stops container, verifies CANCELLED, and releases NPU 0!
    let cancel_res = service
        .cancel(
            &action_id,
            &format!("CANCEL {action_id}"),
            "2026-12-02T08:01:00Z",
            &cancelled,
        )
        .unwrap();
    assert_eq!(cancel_res["cancellation"]["termination_verified"], true);
    assert_eq!(
        cancel_res["cancellation"]["observation"]["status"]["state"],
        "CANCELLED"
    );

    let cap_after = service
        .capacity("ascend-950dt", true, "2026-12-02T08:01:35Z")
        .unwrap();
    assert_eq!(cap_after["data"]["resources"]["gpus"]["unallocated"], 2);
    assert_eq!(cap_after["data"]["ascend"]["free_npu_ids"], json!([0, 2]));
}

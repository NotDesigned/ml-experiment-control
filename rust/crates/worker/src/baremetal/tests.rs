use super::*;
use std::os::unix::fs::PermissionsExt;

mod containers;

fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, body).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
    path
}

fn fake_npu_smi_body(busy_npu1: bool) -> String {
    let proc1 = if busy_npu1 {
        "| 1                         | 9999          | python3            | 60000                 | 12                      |"
    } else {
        "| No running processes found in NPU 1                                                                              |"
    };
    format!(
        "#!/bin/sh\ncat <<'EOF'\n\
+------------------------------------------------------------------------------------------------------------------+\n\
| npu-smi 25.1.rc3                                 Version: 25.1.rc3                                               |\n\
+--------+------------------+---------------+----------------------------------------------------------------------+\n\
| NPU ID | Name             | Health        | Power(W)              Temp(C)                  Hugepages-Usage(page) |\n\
|        |                  | Bus-Id        | NPU Util(%)           Memory-Usage(MB)         HBM-Usage(MB)         |\n\
+========+==================+===============+======================================================================+\n\
| 0      | Ascend950DT      | OK            | 390.6                 51                       0     / 0             |\n\
|        |                  | NA            | 0                     0     / 0                4818  / 98304         |\n\
+===========================+===============+======================================================================+\n\
| 1      | Ascend950DT      | OK            | 392.5                 50                       0     / 0             |\n\
|        |                  | NA            | 0                     0     / 0                4817  / 98304         |\n\
+===========================+===============+======================================================================+\n\
+---------------------------+---------------+----------------------------------------------------------------------+\n\
| NPU ID                    | Process id    | Process name       | Process memory(MB)    | Process id in container |\n\
+===========================+===============+======================================================================+\n\
| No running processes found in NPU 0                                                                              |\n\
+===========================+===============+======================================================================+\n\
{proc1}\n\
+===========================+===============+======================================================================+\n\
EOF\n"
    )
}

#[test]
fn baremetal_docker_lifecycle_allocates_npus_observes_and_cancels() {
    let tmp = tempfile::tempdir().unwrap();
    let state_root = tmp.path().join("bm-state");
    let docker_db = tmp.path().join("docker-db");
    std::fs::create_dir_all(&docker_db).unwrap();
    let image_sha = format!("sha256:{}", "a".repeat(64));
    let docker = write_script(
        tmp.path(),
        "fake-docker",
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
    # last arg is container name
    for arg in "$@"; do last="$arg"; done
    if [ ! -f "$db/$last.state" ]; then echo "Error: No such container: $last" >&2; exit 1; fi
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
    // NPU 1 is externally busy, NPU 0 is free.
    let npu_smi = write_script(tmp.path(), "fake-npu-smi", &fake_npu_smi_body(true));
    let cfg = DriverConfig {
        state_root: state_root.clone(),
        node_name: "hidevlab-bj".into(),
        partition: "ascend950dt".into(),
        docker_program: docker,
        npu_smi_program: npu_smi,
        allowed_npu_ids: Some(vec![0, 1]),
        hbm_busy_threshold_mb: 16_384,
        privileged: true,
        network_mode: "host".into(),
        ipc_mode: "host".into(),
        shm_size: None,
        enforce_resource_limits: false,
        host_binds: vec!["/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro".into()],
        extra_env: BTreeMap::from([("HCCL_WHITELIST_DISABLE".into(), "1".into())]),
    };
    initialize(&cfg).unwrap();
    let cancel_flag = AtomicBool::new(false);

    let plan = LaunchPlan {
        format: ml_exp_core::baremetal::LAUNCH_FORMAT.into(),
        job_name: "r1--attempt-001".into(),
        submission_marker: "ml-exp-sub-00000000000000000000000000000001".into(),
        image: "mindspeed-mm:v26.2.0".into(),
        image_id: image_sha.clone(),
        npus: 1,
        cpus: 8,
        memory_gb: Some(32),
        walltime_seconds: 600,
        mount_root: "/mnt/share/ml-exp".into(),
        run_dir: "/mnt/share/ml-exp/runs/demo/r1".into(),
        attempt_dir: "/mnt/share/ml-exp/runs/demo/r1/attempts/attempt-001".into(),
        attempt_sha256: image_sha.clone(),
        worker_path: "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
        worker_sha256: Some(image_sha),
        workdir: "/mnt/share/ml-exp/delivered/code/source.0/code".into(),
        dataset_roots: vec![],
        command: vec![
            "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
            "managed-launch".into(),
        ],
    };
    let encoded = plan.encode().unwrap();

    // Requesting 1 NPU succeeds and picks NPU 0 (since NPU 1 is externally busy).
    let job_id = submit(
        &cfg,
        "r1--attempt-001",
        "ml-exp-sub-00000000000000000000000000000001",
        encoded.as_bytes(),
        &cancel_flag,
    )
    .unwrap();
    assert_eq!(job_id, "100001");
    let env_written = std::fs::read_to_string(docker_db.join("ml-expd-job-100001.env")).unwrap();
    assert_eq!(env_written.trim(), "ASCEND_RT_VISIBLE_DEVICES=0");

    // Second 1-NPU job fails because NPU 0 is leased and NPU 1 is externally busy.
    assert!(
        submit(
            &cfg,
            "r2--attempt-001",
            "ml-exp-sub-00000000000000000000000000000002",
            encoded.as_bytes(),
            &cancel_flag,
        )
        .is_err()
    );

    // Observe running state via sacct & squeue formats.
    let sacct = observe_sacct(&cfg, &job_id, &cancel_flag).unwrap();
    assert!(sacct.contains("|RUNNING|"));
    let squeue = observe_squeue(&cfg, &job_id, &cancel_flag).unwrap();
    assert!(squeue.contains("|RUNNING|"));

    // Capacity reports 2 total, 2 allocated (0=ml-exp, 1=external), 0 free.
    let cap = capacity(&cfg, &cancel_flag).unwrap();
    assert_eq!(cap["resources"]["gpus"]["total"], 2);
    assert_eq!(cap["resources"]["gpus"]["unallocated"], 0);
    assert_eq!(cap["ascend"]["devices"][0]["owner"], "ml-exp");
    assert_eq!(cap["ascend"]["devices"][1]["owner"], "external");

    // Cancel stops container, reports CANCELLED, and releases NPU 0!
    cancel(&cfg, &job_id, &cancel_flag).unwrap();
    let sacct_after = observe_sacct(&cfg, &job_id, &cancel_flag).unwrap();
    assert!(sacct_after.contains("|CANCELLED|"));
    assert!(
        observe_squeue(&cfg, &job_id, &cancel_flag)
            .unwrap()
            .is_empty()
    );

    let cap_after = capacity(&cfg, &cancel_flag).unwrap();
    assert_eq!(cap_after["resources"]["gpus"]["unallocated"], 1);
    assert_eq!(cap_after["ascend"]["free_npu_ids"], serde_json::json!([0]));
}

#[test]
fn cancel_falls_back_to_docker_kill_when_stop_fails_to_exit() {
    let tmp = tempfile::tempdir().unwrap();
    let state_root = tmp.path().join("state");
    let docker_db = tmp.path().join("docker_db");
    std::fs::create_dir_all(&docker_db).unwrap();
    let image_sha = format!("sha256:{}", "b".repeat(64));

    // Fake docker where `stop` fails (exit 1) and leaves container running,
    // while `kill` terminates it (exit code 137).
    let docker = write_script(
        tmp.path(),
        "fake-docker-stubborn",
        &format!(
            r#"#!/bin/sh
db="{db}"
cmd="$1"
shift
case "$cmd" in
  image)
    printf '%s|\n' "{img}"
    ;;
  run)
    name=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --name) name="$2"; shift 2 ;;
        --label)
          kv="$2"
          k="${{kv%%=*}}"
          v="${{kv#*=}}"
          case "$k" in
            org.ml-expd.job_id) jid="$v" ;;
            org.ml-expd.job_name) jname="$v" ;;
            org.ml-expd.comment) jcomment="$v" ;;
            org.ml-expd.partition) jpart="$v" ;;
          esac
          shift 2 ;;
        *) shift ;;
      esac
    done
    printf 'running|0|false|2026-04-17T00:00:00Z|0001-01-01T00:00:00Z|%s|%s|%s|%s\n' "$jid" "$jname" "$jcomment" "$jpart" > "$db/$name.state"
    printf 'cid-%s\n' "$name"
    ;;
  inspect)
    for arg in "$@"; do last="$arg"; done
    if [ -f "$db/$last.state" ]; then
      cat "$db/$last.state"
    else
      echo "Error response from daemon: No such container: $last" >&2
      exit 1
    fi
    ;;
  stop)
    # Simulate stubborn container that ignores SIGTERM / stop failure.
    exit 1
    ;;
  kill)
    for arg in "$@"; do last="$arg"; done
    printf 'killed\n' > "$db/$last.killed"
    if [ -f "$db/$last.state" ]; then
      sed -i 's/^running|0|/exited|137|/' "$db/$last.state"
    fi
    ;;
esac
"#,
            db = docker_db.display(),
            img = image_sha
        ),
    );
    let npu_smi = write_script(tmp.path(), "fake-npu-smi", &fake_npu_smi_body(false));
    let cfg = DriverConfig {
        state_root,
        node_name: "hidevlab-bj".into(),
        partition: "ascend950dt".into(),
        docker_program: docker,
        npu_smi_program: npu_smi,
        allowed_npu_ids: Some(vec![0]),
        hbm_busy_threshold_mb: 16_384,
        privileged: true,
        network_mode: "host".into(),
        ipc_mode: "host".into(),
        shm_size: None,
        enforce_resource_limits: false,
        host_binds: vec![],
        extra_env: BTreeMap::new(),
    };
    initialize(&cfg).unwrap();
    let cancel_flag = AtomicBool::new(false);
    let plan = LaunchPlan {
        format: ml_exp_core::baremetal::LAUNCH_FORMAT.into(),
        job_name: "r2--attempt-001".into(),
        submission_marker: "ml-exp-sub-00000000000000000000000000000009".into(),
        image: "mindspeed-mm:v26.2.0".into(),
        image_id: image_sha.clone(),
        npus: 1,
        cpus: 8,
        memory_gb: Some(32),
        walltime_seconds: 600,
        mount_root: "/mnt/share/ml-exp".into(),
        run_dir: "/mnt/share/ml-exp/runs/demo/r2".into(),
        attempt_dir: "/mnt/share/ml-exp/runs/demo/r2/attempts/attempt-001".into(),
        attempt_sha256: image_sha.clone(),
        worker_path: "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
        worker_sha256: Some(image_sha),
        workdir: "/mnt/share/ml-exp/delivered/code/source.0/code".into(),
        dataset_roots: vec![],
        command: vec!["/bin/true".into()],
    };
    let encoded = plan.encode().unwrap();
    let job_id = submit(
        &cfg,
        "r2--attempt-001",
        "ml-exp-sub-00000000000000000000000000000009",
        encoded.as_bytes(),
        &cancel_flag,
    )
    .unwrap();
    cancel(&cfg, &job_id, &cancel_flag).unwrap();
    assert!(docker_db.join("ml-expd-job-100001.killed").exists());
    let sacct_after = observe_sacct(&cfg, &job_id, &cancel_flag).unwrap();
    assert!(sacct_after.contains("|CANCELLED|"), "{sacct_after}");
    let cap_after = capacity(&cfg, &cancel_flag).unwrap();
    assert_eq!(cap_after["resources"]["gpus"]["unallocated"], 1);
}

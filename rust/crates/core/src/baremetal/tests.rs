use super::*;

const HIDEVLAB_950DT_IDLE: &str = "\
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
| 3      | Ascend950DT      | WARN          | 387.7                 48                       0     / 0             |
|        |                  | NA            | 0                     0     / 0                4815  / 98304         |
+===========================+===============+======================================================================+
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU ID                    | Process id    | Process name       | Process memory(MB)    | Process id in container |
+===========================+===============+======================================================================+
| No running processes found in NPU 0                                                                              |
+===========================+===============+======================================================================+
| 1                         | 42424         | python3            | 65536                 | 101                     |
+===========================+===============+======================================================================+
| No running processes found in NPU 2                                                                              |
+===========================+===============+======================================================================+
| No running processes found in NPU 3                                                                              |
+===========================+===============+======================================================================+
";

#[test]
fn parses_real_hidevlab_ascend950dt_output_and_selects_only_free_healthy_npus() {
    let inv = parse_npu_smi(HIDEVLAB_950DT_IDLE).unwrap();
    assert_eq!(inv.devices.len(), 4);
    assert_eq!(inv.devices[0].name, "Ascend950DT");
    assert_eq!(inv.devices[0].hbm_used_mb, 4818);
    assert_eq!(inv.devices[0].hbm_total_mb, 98304);
    assert_eq!(inv.devices[0].temp_c, Some(51));
    assert_eq!(inv.devices[0].power_w_tenths, Some(3906));
    assert!(inv.devices[0].processes.is_empty());
    assert_eq!(inv.devices[1].processes.len(), 1);
    assert_eq!(inv.devices[1].processes[0].pid, 42424);
    assert_eq!(inv.devices[1].processes[0].memory_mb, 65536);

    // NPU 1 has an external process, NPU 3 has WARN health -> only 0 and 2 are free.
    let leased = BTreeSet::new();
    let picked = select_free_npus(&inv, None, &leased, 2, 16384).unwrap();
    assert_eq!(picked, vec![0, 2]);

    // If NPU 0 is leased by ml-exp, requesting 2 fails with Unavailable, requesting 1 picks 2.
    let leased = BTreeSet::from([0]);
    assert_eq!(
        select_free_npus(&inv, None, &leased, 2, 16384),
        Err(Error::Unavailable)
    );
    assert_eq!(
        select_free_npus(&inv, None, &leased, 1, 16384).unwrap(),
        vec![2]
    );
}

#[test]
fn capacity_document_exposes_standard_slots_and_ascend_details() {
    let inv = parse_npu_smi(HIDEVLAB_950DT_IDLE).unwrap();
    let host = HostResources {
        node_name: "hidevlab-bj".into(),
        total_cpus: 192,
        allocated_cpus: 16,
        total_memory_bytes: 2 * 1024 * 1024 * 1024 * 1024,
        allocated_memory_bytes: 64 * 1024 * 1024 * 1024,
    };
    let leased = BTreeMap::from([(0, "100001".to_owned())]);
    let doc = build_capacity_document(&host, &inv, None, &leased, 16384).unwrap();
    assert_eq!(doc["source"], "baremetal");
    assert_eq!(doc["accelerator"], "npu");
    assert_eq!(doc["device_model"], "Ascend950DT");
    assert_eq!(doc["resources"]["gpus"]["total"], 4);
    assert_eq!(doc["resources"]["gpus"]["allocated"], 3); // 0=ml-exp, 1=external, 3=unhealthy
    assert_eq!(doc["resources"]["gpus"]["unallocated"], 1);
    assert_eq!(doc["queue_summary"]["usable_gpus_free"], 1);
    assert_eq!(doc["ascend"]["free_npu_ids"], json!([2]));
    assert_eq!(doc["ascend"]["devices"][0]["owner"], "ml-exp");
    assert_eq!(doc["ascend"]["devices"][1]["owner"], "external");
    assert_eq!(doc["ascend"]["devices"][2]["owner"], "free");
    assert_eq!(doc["ascend"]["devices"][3]["owner"], "unhealthy");
}

#[test]
fn launch_plan_roundtrips_and_rejects_bad_paths() {
    let sha = format!("sha256:{}", "a".repeat(64));
    let plan = LaunchPlan {
        format: LAUNCH_FORMAT.into(),
        job_name: "r1--attempt-001".into(),
        submission_marker: "ml-expd-sub-00000000000000000000000000000001".into(),
        image: "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-mm:v26.2.0".into(),
        image_id: sha.clone(),
        npus: 2,
        cpus: 16,
        memory_gb: Some(64),
        walltime_seconds: 3600,
        mount_root: "/mnt/share/ml-exp".into(),
        run_dir: "/mnt/share/ml-exp/runs/demo/r1".into(),
        attempt_dir: "/mnt/share/ml-exp/runs/demo/r1/attempts/attempt-001".into(),
        attempt_sha256: sha.clone(),
        worker_path: "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
        worker_sha256: Some(sha),
        workdir: "/mnt/share/ml-exp/delivered/code/source.0/code".into(),
        dataset_roots: vec!["/mnt/share/ml-exp/datasets/demo/asset".into()],
        command: vec![
            "/mnt/share/ml-exp/delivered/bin/workers/aaa".into(),
            "managed-launch".into(),
        ],
    };
    let encoded = plan.encode().unwrap();
    assert_eq!(LaunchPlan::decode(encoded.as_bytes()).unwrap(), plan);

    let mut bad = plan;
    bad.run_dir = "/etc/evil".into();
    assert!(bad.validate().is_err());
}

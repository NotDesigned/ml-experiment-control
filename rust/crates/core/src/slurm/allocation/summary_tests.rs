use super::*;

#[test]
fn qos_is_optional_and_never_increases_available_slots() {
    let raw = "NodeName=n1 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=64,gres/gpu=8 CPUTot=64 CPUAlloc=64 RealMemory=512000 AllocMem=256000 State=ALLOCATED\nML_EXPD_QUEUE\n1001\n";
    let primary = parse_capacity(raw, "gpu").unwrap();
    let with_qos =
        |extra: &str| parse_capacity(&format!("{raw}\nML_EXPD_QOS\n{extra}\n"), "gpu").unwrap();
    for invalid in [
        "",
        "4 5 0 32",
        "4 4 ? 32",
        "4 4 0 32 extra",
        "18446744073709551615 1 0 32",
    ] {
        assert_eq!(with_qos(invalid), primary);
    }
    let doc = with_qos("4 4 12 32");
    let mut enabled = with_qos("ML_EXPD_BACKFILL 15\n4 4 12 32");
    let reported = enabled["queue_summary"]
        .as_object_mut()
        .unwrap()
        .remove("backfill")
        .unwrap();
    assert_eq!(reported["scheduler_type"], "sched/backfill");
    assert_eq!(reported["interval_seconds"], 15);
    assert_eq!(enabled, doc);
    let no_qos = with_qos("ML_EXPD_BACKFILL -");
    assert_eq!(
        no_qos["queue_summary"]["backfill"]["scheduler_type"],
        "sched/backfill"
    );
    assert!(no_qos["queue_summary"]["slurm_qos"].is_null());
    assert_eq!(with_qos("ML_EXPD_BACKFILL invalid"), primary);
    let summary = &doc["queue_summary"];
    assert_eq!(summary["slurm_qos"]["personal_gpus_used"], 12);
    assert_eq!(summary["slurm_qos"]["personal_gpu_limit"], 32);
    assert_eq!(summary["slurm_qos"]["preemptible_gpus_allocated"], 4);
    assert_eq!(summary["queued_workloads"], 1);
    assert_eq!(summary["usable_gpus_free"], 0);
    assert_eq!(summary["slots_by_gpus"]["1"], 0);
    assert!(with_qos("8 0 1 -")["queue_summary"]["slurm_qos"]["personal_gpu_limit"].is_null());
}

#[test]
fn partial_reservations_require_positive_cpu_only_evidence() {
    for (state, rows, free) in [
        ("IDLE+RESERVED", "n1 cpu=88", 8),
        ("IDLE+RESERVED", "n1 cpu=88\nn1 cpu=104", 0),
        ("IDLE+RESERVED", "n1 cpu=88,gres/gpu=1", 0),
        ("IDLE+RESERVED", "n1 cpu=88\nn[1-3] cpu=1", 0),
        ("IDLE+RESERVED", "", 0),
        ("IDLE+RESERVED+DRAIN", "n1 cpu=88", 0),
    ] {
        let raw = format!(
            "NodeName=n1 Partitions=gpu CfgTRES=cpu=192,gres/gpu=8 AllocTRES= CPUTot=192 CPUAlloc=0 RealMemory=512000 AllocMem=0 State={state}\nML_EXPD_RESERVATIONS\n{rows}\nML_EXPD_QUEUE\n123\n"
        );
        let snap = parse_allocation(&raw, "gpu").unwrap();
        let sum = summarize_allocation(&snap);
        assert_eq!(sum["usable_gpus_free"], free);
        assert_eq!(sum["usable_cpus_free"], if free == 8 { 104 } else { 0 });
        assert_eq!(sum["queued_workloads"], 1);
    }
}

#[test]
fn summarize_allocation_detects_fragmentation_and_excludes_drained_nodes() {
    let raw = concat!(
        "NodeName=n1 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
        "NodeName=n2 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES=cpu=32,gres/gpu=4 CPUTot=64 CPUAlloc=32 RealMemory=512000 AllocMem=256000 State=MIXED\n",
        "NodeName=n3 Partitions=gpu CfgTRES=cpu=64,gres/gpu=8 AllocTRES= CPUTot=64 CPUAlloc=0 RealMemory=512000 AllocMem=0 State=IDLE+DRAIN\n",
        "\nML_EXPD_QUEUE\n1001\n1002\n"
    );
    let snap = parse_allocation(raw, "gpu").unwrap();
    assert_eq!(snap.resources.gpus.unallocated, 16);
    let sum = summarize_allocation(&snap);
    assert_eq!(sum["usable_gpus_free"], 8);
    assert_eq!(sum["unavailable_gpus_free"], 8);
    assert_eq!(sum["usable_nodes"], 2);
    assert_eq!(sum["unavailable_nodes"], 1);
    assert_eq!(sum["max_single_node_free_gpus"], 4);
    assert_eq!(sum["min_fragment_blocked_gpus"], 8);
    assert_eq!(sum["slots_by_gpus"]["8"], 0);
    assert_eq!(sum["slots_by_gpus"]["4"], 2);
    assert_eq!(sum["slots_by_gpus"]["2"], 4);
    assert_eq!(sum["queued_workloads"], 2);
    assert!(
        sum["dispatch_hint"]
            .as_str()
            .unwrap()
            .contains("8-GPU contiguous: 0 (fragmented")
    );
}

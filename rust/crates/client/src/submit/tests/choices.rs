//! Prebuilt runtimes, capacity warnings and resume checks.
use super::*;

#[test]
fn a_family_choice_or_a_changed_limit_is_still_the_same_job() {
    let mut family = spec();
    family.executor = "sc".into();
    let at = |row: Value| {
        plan(
            &family,
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            &row,
            "source",
        )
        .unwrap()
    };
    let small = at(shape("sc-1gpu-a", 1, 14, 198));
    let large = at(shape("sc-2gpu-a", 2, 28, 396));
    assert_eq!(small.request_id, large.request_id);
    assert_eq!(small.run_id, large.run_id);
    assert_ne!(small.executor, large.executor);
}

#[test]
fn the_directory_name_is_part_of_the_job_and_of_its_name() {
    let named = |name: &str| {
        plan(
            &spec(),
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            &json!({"executor_id":"pai-h200","limits":{}}),
            name,
        )
        .unwrap()
    };
    assert_ne!(named("exp").request_id, named("exp2").request_id);
    assert!(named("exp").run_id.starts_with("exp-"));
}

#[test]
fn prebuilt_only_is_independent_of_scheduler_kind() {
    let mut executor = json!({"kind":"slurm","capabilities":{"prebuilt_only":true,
            "prebuilt_runtimes":[{"name":"host","runtime_id":"rt1","image":"host"}]}});
    assert_eq!(
        select_prebuilt_runtime(&spec(), &executor)
            .unwrap()
            .unwrap()
            .0,
        "rt1"
    );
    executor["capabilities"]["prebuilt_only"] = json!(false);
    assert!(
        select_prebuilt_runtime(&spec(), &executor)
            .unwrap()
            .is_none()
    );
}

#[test]
fn baremetal_executor_selects_prebuilt_runtime_without_dockerfile() {
    let rt_id = format!("runtime.{}", "e".repeat(64));
    let executor = json!({
        "executor_id": "ascend-950dt",
        "kind": "baremetal",
        "limits": {"gpus": 8, "cpus": 192, "memory_gb": 2048, "walltime_seconds": 86400},
        "capabilities": {
            "prebuilt_runtimes": [{
                "runtime_id": rt_id,
                "name": "mindspeed-mm",
                "image": "swr.cn-south-1.myhuaweicloud.com/ascendhub/mindspeed-mm:v26.2.0",
                "default": true
            }]
        }
    });
    let mut s = spec();
    s.executor = "ascend-950dt".into();
    let (picked_id, picked_img) = select_prebuilt_runtime(&s, &executor)
        .unwrap()
        .expect("default prebuilt runtime");
    assert_eq!(picked_id, rt_id);
    assert!(picked_img.contains("mindspeed-mm"));

    // Explicit --runtime alias match works too.
    s.runtime = Some("mindspeed-mm".into());
    assert_eq!(
        select_prebuilt_runtime(&s, &executor).unwrap().unwrap().0,
        rt_id
    );

    // Unknown --runtime alias fails with available runtimes hint.
    s.runtime = Some("nonexistent".into());
    let err = select_prebuilt_runtime(&s, &executor)
        .unwrap_err()
        .to_string();
    assert!(err.contains("mindspeed-mm"), "{err}");

    // Preparation request sets runtime=null and run.runtime_id + code_source_id.
    s.runtime = Some("mindspeed-mm".into());
    let id = identify_prebuilt(&s, &"a".repeat(64), &picked_id, &picked_img, "demo").unwrap();
    let plan = resolve(&s, id, &executor).unwrap();
    let code_src = format!("source.{}", "b".repeat(64));
    let req = request(&s, &plan, &code_src, Some(&code_src)).unwrap();
    assert!(req.runtime.is_none());
    assert_eq!(req.run["runtime_id"], rt_id);
    assert_eq!(req.run["code_source_id"], code_src);
}

#[test]
fn agent_executor_auto_selects_host_prebuilt_runtime_and_allows_zero_gpus() {
    let rt_id = format!("runtime.{}", "f".repeat(64));
    let executor = json!({
        "executor_id": "colab-a100",
        "kind": "agent",
        "online": true,
        "limits": {"gpus": 1, "cpus": 16, "memory_gb": 128, "walltime_seconds": 86400},
        "capabilities": {
            "oci_images": false,
            "prebuilt_runtimes": [{
                "runtime_id": rt_id,
                "name": "host",
                "image": format!("agent/host@sha256:{}", "1".repeat(64)),
                "default": true
            }]
        }
    });
    let mut s = spec();
    s.executor = "colab-a100".into();
    s.gpus = 0;
    s.extra
        .insert("scheduling".into(), json!({"allocation": "auto"}));
    let (picked_id, picked_img) = select_prebuilt_runtime(&s, &executor)
        .unwrap()
        .expect("agent host prebuilt runtime");
    assert_eq!(picked_id, rt_id);
    let id = identify_prebuilt(&s, &"a".repeat(64), &picked_id, &picked_img, "demo").unwrap();
    let plan = resolve(&s, id, &executor).unwrap();
    assert_eq!(plan.gpus, 0);
    assert!(plan.allocation.is_none());
}

#[test]
fn preflight_capacity_warnings_checks_self_quota_and_slots_by_gpus() {
    let cap = json!({
        "executor_id": "pai-h200",
        "status": "FRESH",
        "data": {
            "queue_summary": {
                "self_quota": {
                    "guaranteed_cap_gpus": 4,
                    "guaranteed_running_gpus": 4,
                    "free_gpus": 0,
                    "self_quota_blocked": true
                },
                "slots_by_gpus": { "1": 4, "2": 2, "4": 1, "8": 0 }
            }
        }
    });
    let w8 = preflight_capacity_warnings("pai-h200", Some("guaranteed"), 8, &cap);
    assert!(
        w8.iter()
            .any(|w| w.contains("exceeds your personal guaranteed cap (4 GPUs)")),
        "{w8:?}"
    );
    assert!(
        w8.iter()
            .any(|w| w.contains("0 immediate 8-GPU slot(s) free")),
        "{w8:?}"
    );
    let w2 = preflight_capacity_warnings("pai-h200", Some("guaranteed"), 2, &cap);
    assert!(
        w2.iter()
            .any(|w| w.contains("only 0/4 personal guaranteed GPU(s) free")),
        "{w2:?}"
    );
    let w_idle = preflight_capacity_warnings("pai-h200", Some("allow_idle"), 2, &cap);
    assert!(w_idle.is_empty(), "{w_idle:?}");

    // Gate 2 warning: personal guaranteed has 3/8 free, but shared 64g pool only has 1/64 free.
    let shared_pool_tight = json!({
        "executor_id": "pai-h200",
        "status": "FRESH",
        "data": {
            "queue_summary": {
                "workspace_guaranteed_gpus": 63,
                "workspace_guaranteed_total_gpus": 64,
                "workspace_guaranteed_free_gpus": 1,
                "self_quota": {
                    "guaranteed_cap_gpus": 8,
                    "guaranteed_running_gpus": 5,
                    "free_gpus": 3,
                    "self_quota_blocked": true,
                    "personal_gpu_quota_blocked": false,
                    "subquota_guaranteed_blocked": true
                },
                "slots_by_gpus": { "1": 4, "2": 2, "4": 1, "8": 0 }
            }
        }
    });
    let w_pool = preflight_capacity_warnings("pai-h200", Some("guaranteed"), 2, &shared_pool_tight);
    assert!(
        w_pool
            .iter()
            .any(|w| w.contains("shared sub-quota pool only has 1/64 guaranteed")),
        "{w_pool:?}"
    );
    assert!(
        w_pool
            .iter()
            .any(|w| w.contains("even with auto or allow_idle"))
    );
    assert!(
        !w_pool
            .iter()
            .any(|w| w.contains("personal guaranteed GPU(s) free")),
        "{w_pool:?}"
    );
}

#[test]
fn preflight_resume_validates_cross_executor_oss_archive_requirements() {
    let cid = format!("checkpoint.{}", "a".repeat(64));
    let agent_exec = json!({
        "executor_id": "local-5090",
        "kind": "agent",
        "capabilities": {"result_objects": true}
    });
    let agent_no_oss = json!({
        "executor_id": "local-5090",
        "kind": "agent",
        "capabilities": {"result_objects": false}
    });
    let slurm_exec = json!({
        "executor_id": "wyd-h200",
        "kind": "slurm",
        "capabilities": {"result_objects": false}
    });
    let archived_ckpts = json!({
        "checkpoints": [{
            "checkpoint_id": cid,
            "step": 9537,
            "project": "demo",
            "run_id": "src-run",
            "attempt_id": "attempt-001"
        }],
        "archives": {cid.clone(): {"bytes": 1024}},
        "state_purge": {"status": "LIVE"}
    });
    let unarchived_ckpts = json!({
        "checkpoints": [{
            "checkpoint_id": cid,
            "step": 9537,
            "project": "demo",
            "run_id": "src-run",
            "attempt_id": "attempt-001"
        }],
        "archives": {},
        "state_purge": {"status": "LIVE"}
    });

    // 1. Cross-executor pai-h200 -> local-5090 with OSS archive succeeds.
    let mut warnings = Vec::new();
    let ok = evaluate_preflight_resume(
        "demo",
        "src-run",
        "attempt-001",
        &cid,
        Some("pai-h200"),
        "local-5090",
        &agent_exec,
        &archived_ckpts,
        &mut warnings,
    )
    .unwrap();
    assert_eq!(ok["cross_executor"], true);
    assert_eq!(ok["oss_archived"], true);
    assert_eq!(ok["delivery"], "oss_archive");
    assert!(warnings.is_empty());

    // 2. Cross-executor without OSS archive fails fast in preflight.
    let err_unarchived = evaluate_preflight_resume(
        "demo",
        "src-run",
        "attempt-001",
        &cid,
        Some("pai-h200"),
        "local-5090",
        &agent_exec,
        &unarchived_ckpts,
        &mut warnings,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        err_unarchived.contains("CROSS_EXECUTOR_CHECKPOINT_NOT_ARCHIVED"),
        "{err_unarchived}"
    );

    // 3. Cross-executor when server has no OSS artifacts fails fast.
    let err_no_oss = evaluate_preflight_resume(
        "demo",
        "src-run",
        "attempt-001",
        &cid,
        Some("pai-h200"),
        "local-5090",
        &agent_no_oss,
        &archived_ckpts,
        &mut warnings,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(err_no_oss.contains("OSS artifacts"), "{err_no_oss}");

    // Slurm must explicitly advertise the restore channel.
    let err_slurm = evaluate_preflight_resume(
        "demo",
        "src-run",
        "attempt-001",
        &cid,
        Some("pai-h200"),
        "wyd-h200",
        &slurm_exec,
        &archived_ckpts,
        &mut warnings,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        err_slurm.contains("not supported on `slurm`"),
        "{err_slurm}"
    );
    let mut enabled = slurm_exec;
    enabled["capabilities"]["oss_checkpoint_restore"] = json!(true);
    for (doc, ok) in [(&archived_ckpts, true), (&unarchived_ckpts, false)] {
        let result = evaluate_preflight_resume(
            "demo",
            "src-run",
            "attempt-001",
            &cid,
            Some("pai-h200"),
            "wyd-h200",
            &enabled,
            doc,
            &mut warnings,
        );
        assert_eq!(result.is_ok(), ok);
        if ok {
            assert_eq!(result.unwrap()["delivery"], "oss_archive");
        }
    }
}

#[test]
fn preflight_resume_rejects_checkpoint_from_another_attempt() {
    let cid = format!("checkpoint.{}", "b".repeat(64));
    let checkpoints = json!({
        "checkpoints": [{
            "checkpoint_id": cid,
            "step": 7,
            "project": "demo",
            "run_id": "src-run",
            "attempt_id": "attempt-002"
        }],
        "archives": {},
        "state_purge": {"status": "LIVE"}
    });
    let mut warnings = Vec::new();
    let error = evaluate_preflight_resume(
        "demo",
        "src-run",
        "attempt-001",
        &cid,
        Some("pai-h200"),
        "pai-h200",
        &json!({"kind": "cloud", "capabilities": {"result_objects": true}}),
        &checkpoints,
        &mut warnings,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("inconsistent source ownership"), "{error}");
}

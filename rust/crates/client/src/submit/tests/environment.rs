//! Upload progress, PATH handling and shared datasets.
use super::*;

#[test]
fn upload_progress_separates_code_archive_from_dockerfile_context_and_agent_disk_threshold() {
    let code_msg = format_archive_publish_progress(
        "Code",
        "source.9a4f1c8e2b70d111222333",
        148,
        319_898,
        false,
    );
    assert_eq!(
        code_msg,
        "Code: uploaded new source.9a4f1c8e2b70d (148 files, 312.4 KiB uploaded)"
    );
    let env_msg = format_archive_publish_progress(
        "Dockerfile context",
        "source.2ecf8df35ba8a999888777",
        2,
        1024,
        true,
    );
    assert_eq!(
        env_msg,
        "Dockerfile context: reused existing source.2ecf8df35ba8a (2 files unchanged, 0 B uploaded)"
    );

    // Agent host with 88 GiB free on a 1.8 TiB SSD (< 10% free, > 20 GiB) must NOT trigger CPFS 200 GiB warning.
    let agent_88g = json!({
        "executor_id": "local-5090",
        "status": "ONLINE",
        "data": {
            "kind": "agent",
            "agent": {"session_count": 1},
            "storage": {
                "fs_avail_bytes": 88_u64 * 1024 * 1024 * 1024,
                "fs_total_bytes": 1800_u64 * 1024 * 1024 * 1024
            }
        }
    });
    let w_ok = preflight_capacity_warnings("local-5090", None, 1, &agent_88g);
    assert!(w_ok.is_empty(), "{w_ok:?}");

    let agent_12g = json!({
        "executor_id": "local-5090",
        "status": "ONLINE",
        "data": {
            "kind": "agent",
            "agent": {"session_count": 1},
            "storage": {
                "fs_avail_bytes": 12_u64 * 1024 * 1024 * 1024,
                "fs_total_bytes": 1800_u64 * 1024 * 1024 * 1024
            }
        }
    });
    let w_low = preflight_capacity_warnings("local-5090", None, 1, &agent_12g);
    assert!(w_low.iter().any(|w| w.contains("storage low")), "{w_low:?}");
}

#[test]
fn preparation_timeout_never_rules_out_a_server_submission() {
    for armed in [false, true] {
        let error = delivery::preparation_timeout("sample", "trial", armed);
        let Error::Submit(message) = error else {
            panic!("expected a preparation timeout");
        };
        assert!(message.contains("Submission unconfirmed"));
        assert!(message.contains("ml-exp status sample/trial"));
        assert!(message.contains("before resubmitting"));
        assert_eq!(message.contains("Auto-submit was armed"), armed);
        assert!(!message.contains("no training job was submitted"));
        assert!(!message.contains("Run this command again"));
    }
}

#[test]
fn apply_path_prepend_preserves_host_path_for_prebuilt_agent_runtimes() {
    let mut s = spec();
    s.path_prepend = vec!["/opt/venv/bin".into()];

    let container = apply_path_prepend(&s, false);
    assert_eq!(
        container.env.get("PATH").map(String::as_str),
        Some("/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    );
    assert!(!container.env.contains_key(PATH_PREPEND_ENV));

    let agent = apply_path_prepend(&s, true);
    assert!(!agent.env.contains_key("PATH"));
    assert_eq!(
        agent.env.get(PATH_PREPEND_ENV).map(String::as_str),
        Some("/opt/venv/bin")
    );
}

#[test]
fn login_shell_is_flagged_only_when_the_run_sets_a_path() {
    let mut s = spec();
    s.path_prepend = vec!["/opt/venv/bin".into()];
    for (command, expected) in [
        (vec!["bash", "-lc", "python train.py"], true),
        (vec!["/bin/bash", "--login", "-c", "python train.py"], true),
        (vec!["bash", "-c", "ls -l"], false),
        (vec!["python", "-l"], false),
    ] {
        s.command = command.into_iter().map(str::to_owned).collect();
        assert!(!login_shell_resets_path(&s));
        for prebuilt in [false, true] {
            let applied = apply_path_prepend(&s, prebuilt);
            assert_eq!(login_shell_resets_path(&applied), expected);
        }
    }
}

#[test]
fn shared_datasets_populate_request_shared_data_and_check_agent_version() {
    let mut s = spec();
    let baseline_plan = planned(&s);
    let baseline_req = request(
        &s,
        &baseline_plan,
        "source.1111111111111111111111111111111111111111111111111111111111111111",
        None,
    )
    .unwrap();
    assert!(baseline_req.run.get("shared_data").is_none());

    s.shared_datasets = vec!["fineweb_500m".into()];
    let sd_plan = planned(&s);
    assert_ne!(sd_plan.request_id, baseline_plan.request_id);
    let sd_req = request(
        &s,
        &sd_plan,
        "source.1111111111111111111111111111111111111111111111111111111111111111",
        None,
    )
    .unwrap();
    assert_eq!(
        sd_req.run.get("shared_data"),
        Some(&json!(["fineweb_500m"]))
    );
}

/// A Run with such a name was created and then never accepted, so its name was lost.
#[test]
fn a_cloud_job_cannot_name_its_own_gpus() {
    let mut s = spec();
    for kind in ["pai-dlc", "agent"] {
        let executor = json!({"kind": kind});
        for key in ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"] {
            s.env.insert(key.into(), "private-value".into());
            let error = validate_executor_inputs(&s, "pool", &executor)
                .unwrap_err()
                .to_string();
            assert!(error.contains(key) && !error.contains("private-value"));
            s.env.clear();
        }
        s.env.insert("LD_LIBRARY_PATH".into(), "/opt/lib".into());
        validate_executor_inputs(&s, "pool", &executor).unwrap();
        s.env.clear();
    }
}

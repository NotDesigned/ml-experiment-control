use super::*;

#[test]
fn parses_modal_gpu_specs_and_renders_secret_free_runner() {
    let h100 = ModalGpuSpec::parse("modal-h100").unwrap();
    assert_eq!(h100.modal_gpu, "H100");
    assert_eq!(h100.executor_slug, "modal-h100");
    assert_eq!(h100.modal_gpu_arg(1), "H100");
    assert_eq!(h100.modal_gpu_arg(4), "H100:4");

    let a100_80 = ModalGpuSpec::parse("A100-80GB").unwrap();
    assert_eq!(a100_80.executor_slug, "modal-a100-80gb");

    let py = render_modal_runner_python(
        "ml-exp-modal-h100-1",
        "https://exp.example.com/",
        "modal-h100",
        "/tmp/ml-exp",
        "H100:2",
        16.0,
        65536,
        7200,
        2,
        true,
        None,
        Some("ml-exp-cache"),
    );
    assert!(py.contains("gpu=\"H100:2\""));
    assert!(py.contains("modal.Volume.from_name(\"ml-exp-cache\""));
    assert!(py.contains("provisioner=modal-serverless"));
    assert!(!py.contains("ml_exp_agt_"));
    assert!(py.contains("\"machine=ml-exp-modal-h100-1\""));
    // Modal ends the container after 2 hours, so the agent drains its job two minutes earlier.
    assert!(py.contains("timeout=7200"));
    assert!(py.contains("\"--max-session-hours\", \"1.9667\""));

    let apps = parse_modal_apps_json(
        r#"[
                {"App ID": "ap-111", "Description": "ml-exp-modal-h100-1", "State": "ephemeral"},
                {"App ID": "ap-222", "Description": "other-app", "State": "deployed"},
                {"App ID": "ap-333", "Description": "ml-exp-modal-l4-2", "State": "stopped"}
            ]"#,
    );
    assert_eq!(apps.len(), 1);
    assert_eq!(apps[0]["App ID"], "ap-111");
}

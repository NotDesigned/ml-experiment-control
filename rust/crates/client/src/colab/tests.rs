use super::*;

#[test]
fn maps_executors_and_flags_for_gpus_and_tpus() {
    assert_eq!(
        ColabHardware::from_executor_id("colab-a100").unwrap(),
        ColabHardware::Gpu("A100".into())
    );
    assert_eq!(
        ColabHardware::from_executor_id("colab-h100").unwrap(),
        ColabHardware::Gpu("H100".into())
    );
    assert_eq!(
        ColabHardware::from_executor_id("colab-tpu-v5e1").unwrap(),
        ColabHardware::Tpu("v5e1".into())
    );
    assert_eq!(
        ColabHardware::from_executor_id("colab-tpu-v6e1").unwrap(),
        ColabHardware::Tpu("v6e1".into())
    );
    assert_eq!(
        ColabHardware::from_flags(None, Some("v5e1"))
            .unwrap()
            .colab_new_args(false),
        vec!["--tpu", "v5e1"]
    );
    assert_eq!(
        ColabHardware::from_flags(Some("A100"), None)
            .unwrap()
            .colab_new_args(true),
        vec!["--gpu", "A100", "--high-mem"]
    );
    assert!(ColabHardware::from_flags(Some("A100"), Some("v5e1")).is_err());
}

#[test]
fn parses_official_colab_usage_and_sessions() {
    let usage = parse_usage_output(
        "Current balance: 98.50 compute units\nUsage rate: 5.37/hr\nActive assignments: 2\n",
    );
    assert_eq!(usage.balance_cu, Some(98.5));
    assert_eq!(usage.usage_rate_hr, Some(5.37));
    assert_eq!(usage.active_assignments, Some(2));

    let rows = parse_sessions_output(
        "[ml-exp-tpu-v5e1-1] m-s-abc123 | Hardware: V5E1 | Shape: Standard | Variant: TPU | Status: ACTIVE\n",
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, "ml-exp-tpu-v5e1-1");
    assert_eq!(rows[0].hardware, "V5E1");
    assert_eq!(rows[0].variant, "TPU");
    assert_eq!(rows[0].status.as_deref(), Some("ACTIVE"));
}

#[test]
fn headless_bootstrap_never_embeds_secret_token() {
    let py = render_headless_bootstrap_python(
        "https://ml-exp.adscn.dev",
        "colab-tpu-v5e1",
        "/content/ml-exp",
        11.0,
        15,
        Some("v5e1"),
        "ml-exp-tpu-v5e1-1",
    );
    assert!(py.contains("\"machine=ml-exp-tpu-v5e1-1\""));
    assert!(py.contains("os.environ.get(\"ML_EXP_AGENT_TOKEN\""));
    assert!(py.contains("--tpu-model"));
    assert!(py.contains("v5e1"));
    assert!(!py.contains("ml_exp_agt_"));
}

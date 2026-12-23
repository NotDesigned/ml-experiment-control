use super::*;

#[test]
fn parses_runpod_config_and_matches_gpu_quotes() {
    let cfg = "# comment\napiKey = \"rp_test_12345\"\n";
    assert_eq!(
        parse_runpod_config_apikey(cfg).as_deref(),
        Some("rp_test_12345")
    );

    let sample = json!({
        "gpuTypes": [
            {
                "id": "NVIDIA GeForce RTX 4090",
                "displayName": "RTX 4090",
                "memoryInGb": 24,
                "secureCloud": true,
                "communityCloud": true,
                "securePrice": 0.69,
                "communityPrice": 0.44,
                "secureSpotPrice": 0.34,
                "communitySpotPrice": 0.29,
                "lowestPrice": {
                    "minimumBidPrice": 0.29,
                    "uninterruptablePrice": 0.44,
                    "stockStatus": "High"
                }
            },
            {
                "id": "NVIDIA H100 80GB HBM3",
                "displayName": "H100 SXM",
                "memoryInGb": 80,
                "secureCloud": true,
                "communityCloud": false,
                "securePrice": 2.69,
                "communityPrice": null,
                "secureSpotPrice": 1.49,
                "communitySpotPrice": null,
                "lowestPrice": {
                    "minimumBidPrice": 1.49,
                    "uninterruptablePrice": 2.69,
                    "stockStatus": "Medium"
                }
            }
        ]
    });
    let quotes = parse_gpu_types_data(&sample, RunPodCloudKind::All);
    assert_eq!(quotes.len(), 2);
    let h100 = select_best_gpu_quote(&quotes, "runpod-h100", true, RunPodCloudKind::Secure)
        .expect("match h100");
    assert_eq!(h100.gpu_type_id, "NVIDIA H100 80GB HBM3");
    assert_eq!(h100.spot_usd_hr, Some(1.49));

    let rtx =
        select_best_gpu_quote(&quotes, "4090", false, RunPodCloudKind::All).expect("match 4090");
    assert_eq!(rtx.executor_slug, "runpod-rtx4090");
    assert_eq!(rtx.on_demand_usd_hr, Some(0.44));

    // Bootstrap shell script never embeds secret tokens in argv/script text.
    let boot = render_pod_bootstrap_shell(
        "https://exp.example.com/",
        "runpod-h100",
        "/workspace/ml-exp",
        10,
        true,
    );
    assert!(boot.contains("$ML_EXP_AGENT_TOKEN"));
    assert!(boot.contains("--once"));
    assert!(boot.contains("provisioner=runpod"));
}

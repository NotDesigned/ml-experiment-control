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
        "ml-exp-runpod-h100-1",
        false,
    );
    assert!(boot.contains("$ML_EXP_AGENT_TOKEN"));
    assert!(boot.contains("--once"));
    assert!(boot.contains("provisioner=runpod"));
    assert!(boot.contains("--label machine=ml-exp-runpod-h100-1"));
}

fn quote(id: &str, memory_gb: u64, stock: &str, price: f64) -> RunPodGpuQuote {
    RunPodGpuQuote {
        gpu_type_id: id.into(),
        display_name: id.trim_start_matches("NVIDIA ").into(),
        memory_gb,
        executor_slug: format!("runpod-{}", gpu_model_slug(id)),
        stock_status: stock.into(),
        on_demand_usd_hr: Some(price),
        spot_usd_hr: None,
        secure_available: true,
        community_available: false,
    }
}

#[test]
fn a_gpu_name_rents_no_other_model() {
    let mut quotes = vec![
        quote("NVIDIA L40S", 48, "High", 0.86),
        quote("NVIDIA L40", 48, "High", 0.99),
        quote("NVIDIA L4", 24, "Low", 0.43),
        quote("NVIDIA H100 NVL", 94, "Low", 2.79),
        quote("NVIDIA H100 PCIe", 80, "Low", 2.39),
    ];
    let pick = |quotes: &[RunPodGpuQuote], query: &str| {
        select_best_gpu_quote(quotes, query, false, RunPodCloudKind::Secure)
            .map(|q| q.gpu_type_id.clone())
    };
    assert_eq!(pick(&quotes, "L4").as_deref(), Some("NVIDIA L4"));
    assert_eq!(pick(&quotes, "runpod-l4").as_deref(), Some("NVIDIA L4"));
    assert_eq!(pick(&quotes, "L40").as_deref(), Some("NVIDIA L40"));
    assert_eq!(
        pick(&quotes, "H100 NVL").as_deref(),
        Some("NVIDIA H100 NVL")
    );
    // The cheaper card wins at equal stock.
    assert_eq!(pick(&quotes, "H100").as_deref(), Some("NVIDIA H100 PCIe"));
    quotes.remove(2);
    assert_eq!(pick(&quotes, "L4"), None);
}

/// Run the bootstrap with a download that fails, which ends it like an agent that exits.
#[cfg(unix)]
fn end_of_bootstrap(keep: bool) -> String {
    let work = tempfile::tempdir().unwrap();
    let work_root = work.path().join("ml-exp");
    let boot = render_pod_bootstrap_shell(
        "https://exp.example.com",
        "runpod-h100",
        work_root.to_str().unwrap(),
        10,
        false,
        "pod-name",
        keep,
    );
    let fakes = "curl() { return 22; }; sleep() { echo \"sleep $*\"; }; \
        runpodctl() { echo \"runpodctl $*\"; test \"$1\" = remove; };";
    let output = std::process::Command::new("bash")
        .args(["-c", &format!("{fakes} {boot}")])
        .env("RUNPOD_POD_ID", "abc123")
        .output()
        .unwrap();
    assert!(!output.status.success());
    String::from_utf8(output.stdout).unwrap()
}

#[cfg(unix)]
#[test]
fn a_pod_deletes_itself_when_its_agent_ends_unless_it_is_kept() {
    assert_eq!(
        end_of_bootstrap(false),
        "runpodctl pod delete abc123\nrunpodctl remove pod abc123\nsleep infinity\n"
    );
    assert_eq!(end_of_bootstrap(true), "");
}

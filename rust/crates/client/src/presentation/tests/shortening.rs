//! Shortened names and nearest-step comparison.
use super::*;

#[test]
fn concise_status_and_empty_logs_surface_spawn_not_found_diagnostic() {
    let doc = json!({
        "project": "pc-rgdn-clean",
        "run_id": "probe-local-5090-py",
        "attempt_id": "attempt-001",
        "scheduler": {
            "state": "FAILED",
            "backend": "local-5090",
            "job_id": "agent-f4391ed",
            "native_state": "Failed"
        },
        "training": {
            "status": "FAILED",
            "exit_code": null,
            "launch_error": {"stage": "SPAWN", "code": "NOT_FOUND"},
            "launch_command": "python"
        },
        "publication": {
            "status": "AVAILABLE",
            "download_available": true
        },
        "verification": {
            "status": "SHA256_VERIFIED"
        }
    });
    let summary = concise_status_for(&doc, false).unwrap();
    assert!(
        summary.contains("Reason: SPAWN: NOT_FOUND (executable 'python' not found in PATH)"),
        "{summary}"
    );
    assert!(summary.contains("Results: ready"), "{summary}");

    let logs_doc = json!({
        "streams": {
            "stdout": {"mode": "collected_tail", "lines": [], "available_lines": 0},
            "stderr": {"mode": "collected_tail", "lines": [], "available_lines": 0}
        },
        "launch_error": {"stage": "SPAWN", "code": "NOT_FOUND"},
        "launch_command": "python"
    });
    let hint = empty_logs_hint(&logs_doc, "both", None);
    assert!(
        hint.contains("SPAWN: NOT_FOUND (executable 'python' not found in PATH)"),
        "{hint}"
    );
}

#[test]
fn smart_truncate_ids_disambiguates_long_shared_prefix_runs_and_supports_wide() {
    let r_sharp = "recon-v2-vec-m16-ptd-resgate-dec-sharp-125m-2p5b-s2".to_owned();
    let r_sharew = "recon-v2-vec-m16-ptd-resgate-dec-sharew-125m-2p5b-s0".to_owned();
    let r_nogram = "recon-v2-vec-m16-ptd-resgate-dec-nogramcut-125m-2p5b-s0".to_owned();
    let r_tokenw = "recon-v2-vec-m16-ptd-resgate-tokenwdec-sharp-125m-2p5b-s1".to_owned();

    let ids = vec![
        r_sharp.clone(),
        r_sharew.clone(),
        r_nogram.clone(),
        r_tokenw.clone(),
    ];
    for max_w in [36usize, 38usize] {
        let truncated = smart_truncate_ids(&ids, max_w);
        assert_eq!(truncated.len(), 4);
        for s in &truncated {
            assert!(
                s.chars().count() <= max_w,
                "exceeded {max_w} chars ({}): {s}",
                s.chars().count()
            );
        }
        // Every row must remain visually distinct and preserve variant + seed!
        let unique: std::collections::BTreeSet<_> = truncated.iter().collect();
        assert_eq!(unique.len(), 4, "colliding rows: {truncated:?}");
        assert!(
            truncated[0].contains("sharp") && truncated[0].ends_with("s2"),
            "{}",
            truncated[0]
        );
        assert!(
            truncated[1].contains("sharew") && truncated[1].ends_with("s0"),
            "{}",
            truncated[1]
        );
        assert!(
            truncated[2].contains("nogram") && truncated[2].ends_with("s0"),
            "{}",
            truncated[2]
        );
        assert!(
            truncated[3].contains("tokenw") && truncated[3].ends_with("s1"),
            "{}",
            truncated[3]
        );
    }

    // Verify `run_list_with_options(..., wide = true)` keeps full untruncated IDs.
    let payload = json!({
        "project": "pc-rgdn-clean",
        "total_matched": 2,
        "runs": [
            {"run_id": r_sharp, "state": "RUNNING", "gpus": 2, "allocation": "dedicated"},
            {"run_id": r_sharew, "state": "RUNNING", "gpus": 2, "allocation": "dedicated"}
        ]
    });
    let compact_tbl = run_list_with_options(&payload, false, false);
    assert!(
        compact_tbl.contains("sharp") && compact_tbl.contains("sharew"),
        "{compact_tbl}"
    );
    let wide_tbl = run_list_with_options(&payload, false, true);
    assert!(
        wide_tbl.contains("recon-v2-vec-m16-ptd-resgate-dec-sharp-125m-2p5b-s2")
            && wide_tbl.contains("recon-v2-vec-m16-ptd-resgate-dec-sharew-125m-2p5b-s0"),
        "{wide_tbl}"
    );
}

#[test]
fn compare_at_steps_supports_nearest_step_fallback_and_structured_json() {
    let runs = vec![
        (
            "run-exact".into(),
            json!({
                "records": [
                    {"step": 500, "name": "val/loss", "value": 4.2488},
                    {"step": 1000, "name": "val/loss", "value": 3.7152}
                ]
            }),
        ),
        (
            "run-offset".into(),
            json!({
                "records": [
                    {"step": 512, "name": "val/loss", "value": 4.2100},
                    {"step": 1000, "name": "val/loss", "value": 3.6900}
                ]
            }),
        ),
    ];
    let md = metrics_compare_at_steps(&runs, &["val/loss".into()], &[500, 1000, 2000], 20);
    assert!(md.contains("4.2488"), "{md}");
    assert!(md.contains("4.2100 (@512)"), "{md}");
    assert!(md.contains("| 2000 | - | - |"), "{md}");

    let mat = metrics_compare_at_steps_json(&runs, &["val/loss".into()], &[500, 1000]);
    assert_eq!(mat["rows"][0]["step"], 500);
    assert_eq!(mat["rows"][0]["values"]["run-exact"]["val/loss"], 4.2488);
    assert_eq!(
        mat["rows"][0]["observed_steps"]["run-offset"]["val/loss"],
        512
    );
}

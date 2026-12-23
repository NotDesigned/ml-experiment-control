use super::*;
fn bundle() -> Bundle {
    Bundle {
        contract: CONTRACT.into(),
        intent_sha256: format!("sha256:{}", "1".repeat(64)),
        config_sha256: format!("sha256:{}", "2".repeat(64)),
        archive: ArchiveReceipt {
            project: "demo".into(),
            run_id: "train".into(),
            attempt_id: "attempt-001".into(),
            sha256: "3".repeat(64),
            bytes: 2048,
            files: vec![FileReceipt {
                path: "weights.bin".into(),
                bytes: 4,
                sha256: "4".repeat(64),
            }],
            object_key: format!("demo/train/attempt-001/{}.tar", "3".repeat(64)),
        },
        skipped: Skipped::default(),
    }
}
fn proof(state: &State) -> DownloadProof {
    DownloadProof {
        archive_sha256: state.bundle.archive.sha256.clone(),
        archive_bytes: state.bundle.archive.bytes,
        files: state
            .bundle
            .archive
            .files
            .iter()
            .map(|f| (format!("outputs/{}", f.path), f.clone()))
            .collect(),
    }
}
#[test]
fn verified_ack_is_monotonic_and_released_bundles_never_resurrect() {
    let state = State::new(bundle()).unwrap();
    assert!(state.available().unwrap());
    let keep = state
        .acknowledge(proof(&state), "2026-10-29T00:00:00Z", false)
        .unwrap();
    assert!(keep.available().unwrap());
    let mut release = keep
        .acknowledge(proof(&state), "2026-10-29T00:01:00Z", true)
        .unwrap();
    assert!(!release.available().unwrap());
    release.retention = begin_release(&release.bundle.archive, &release.retention).unwrap();
    release.retention = finish_release(
        &release.bundle.archive,
        &release.retention,
        "2026-10-29T00:02:00Z",
    )
    .unwrap();
    assert_eq!(
        release
            .acknowledge(proof(&state), "2026-10-29T00:03:00Z", false)
            .unwrap(),
        release
    );
    assert!(!release.available().unwrap());
    let mut bad = proof(&state);
    bad.files.clear();
    assert!(
        release
            .acknowledge(bad, "2026-10-29T00:04:00Z", true)
            .is_err()
    );
    let mut bad = release.clone();
    bad.acknowledgement = None;
    assert!(bad.validate().is_err());
}
#[test]
fn stale_remote_keep_cannot_undo_a_saved_release_intent() {
    let state = State::new(bundle()).unwrap();
    let keep = state
        .acknowledge(proof(&state), "2026-10-29T00:00:00Z", false)
        .unwrap();
    let release = keep
        .acknowledge(proof(&state), "2026-10-29T00:01:00Z", true)
        .unwrap();
    assert!(keep.validate_successor(&state).is_err());
    assert!(release.validate_successor(&keep).is_err());
    assert!(state.validate_successor(&release).is_ok());
    let mut releasing = release.clone();
    releasing.retention = begin_release(&release.bundle.archive, &release.retention).unwrap();
    assert!(releasing.validate_successor(&release).is_err());
    let mut completed = releasing.clone();
    completed.retention = finish_release(
        &release.bundle.archive,
        &releasing.retention,
        "2026-10-29T00:02:00Z",
    )
    .unwrap();
    assert!(release.validate_successor(&completed).is_ok());
    assert!(completed.validate_successor(&completed).is_ok());
    assert!(completed.validate_successor(&releasing).is_err());
}
#[test]
fn scientific_output_requirements_can_explicitly_include_checkpoints() {
    let mut policy = Policy {
        required_files: vec!["weights.bin".into()],
    };
    assert!(policy.check(&bundle().archive.files).is_ok());
    policy.required_files.push("validation.json".into());
    assert!(policy.check(&bundle().archive.files).is_err());
    for path in ["../other", "/weights", "data\nfile"] {
        assert!(!export_path(path));
    }
    let mut invalid = bundle();
    invalid.archive.files[0].path = "checkpoints/state.pt".into();
    assert!(invalid.validate().is_ok());
}
#[test]
fn a_required_path_may_be_hidden_but_is_never_written_from_above_output_dir() {
    for path in [".hydra/config.yaml", "models/outputs/final.pt"] {
        let policy = Policy {
            required_files: vec![path.into()],
        };
        assert!(policy.validate().is_ok(), "{path}");
    }
    for path in ["outputs", "outputs/final.pt", ".", "../final.pt"] {
        let policy = Policy {
            required_files: vec![path.into()],
        };
        assert!(policy.validate().is_err(), "{path}");
    }
    // What the walk archives is wider: such a file still leaves and can be named.
    assert!(export_path("outputs/final.pt"));
    let mut hidden = bundle();
    hidden.archive.files[0].path = "outputs/.hydra/config.yaml".into();
    assert!(hidden.validate().is_ok());
}
#[test]
fn the_skip_list_is_bounded_readable_and_counts_what_it_cannot_list() {
    let mut skipped = Skipped::default();
    skipped.add("run\nlog\u{7}", SkipReason::UnsupportedPath);
    assert_eq!(skipped.paths[0].path, "run\\nlog\\u{7}");
    skipped.add(&"long/".repeat(1000), SkipReason::SymbolicLink);
    assert!(skipped.paths[1].path.len() <= MAX_SKIPPED_PATH + 3);
    for _ in 2..MAX_SKIPPED_ROWS + 5 {
        skipped.add("link", SkipReason::SymbolicLink);
    }
    assert_eq!(skipped.paths.len(), MAX_SKIPPED_ROWS);
    assert_eq!(skipped.unlisted, 5);
    let mut bundle = bundle();
    bundle.skipped = skipped;
    assert!(bundle.validate().is_ok());
    let encoded = serde_json::to_string(&bundle.skipped.paths[0]).unwrap();
    assert!(
        encoded.contains(r#""reason":"unsupported_path""#),
        "{encoded}"
    );
    bundle.skipped.paths[0].path = "raw\ncontrol".into();
    assert!(bundle.validate().is_err());
    bundle.skipped.paths[0].path = String::new();
    assert!(bundle.validate().is_err());
}

use super::*;

#[test]
fn success_follows_the_job_not_whether_metrics_drained() {
    let done = |phase: &str, state: &str| json!({"phase":phase,"state":state});
    // A successful job whose stream did not drain (the 60 s drain ran out).
    assert!(succeeded(&done("TRAINING_COMPLETED", "SUCCEEDED"), None));
    assert!(succeeded(
        &done("METRICS_DRAINED", "SUCCEEDED"),
        Some("FAILED")
    ));
    assert!(!succeeded(
        &done("TRAINING_COMPLETED", "FAILED"),
        Some("SUCCEEDED")
    ));
    assert!(!succeeded(&done("METRICS_DRAINED", "TIMEOUT"), None));
    // No terminal lifecycle yet: the provider's end decides.
    assert!(succeeded(&done("TRAINING", "RUNNING"), Some("SUCCEEDED")));
    assert!(!succeeded(&done("TRAINING", "RUNNING"), Some("FAILED")));
    assert!(!succeeded(&json!({}), None));
}

fn run(creation: Value) -> Map<String, Value> {
    json!({"native_creation":creation})
        .as_object()
        .unwrap()
        .clone()
}
#[test]
fn a_run_has_the_kind_its_format_names_and_anything_else_is_authored() {
    for (format, kind) in [
        ("native-run-creation.v1", RunKind::Slurm),
        ("native-cloud-run.v1", RunKind::Cloud),
        ("native-local-run.v1", RunKind::Local),
        ("native-run-creation.v2", RunKind::Authored),
        ("", RunKind::Authored),
    ] {
        assert_eq!(
            RunKind::of(&run(json!({"format":format}))),
            kind,
            "{format}"
        );
    }
    for creation in [
        json!(null),
        json!("native-cloud-run.v1"),
        json!({}),
        json!({"format":1}),
    ] {
        assert_eq!(RunKind::of(&run(creation)), RunKind::Authored);
    }
    assert_eq!(RunKind::of(&Map::new()), RunKind::Authored);
}
#[test]
fn an_action_has_one_kind_and_a_plan_naming_neither_or_both_has_none() {
    let slurm = json!({"format":"native-slurm-action.v1"});
    let cloud = json!({"format":"native-cloud-action.v1"});
    for (snapshot, kind) in [
        (json!({"native_slurm":slurm}), ActionKind::Slurm),
        (json!({"native_cloud":cloud}), ActionKind::Cloud),
        (
            json!({"native_slurm":slurm,"native_cloud":cloud}),
            ActionKind::Other,
        ),
        (json!({"native_slurm":cloud}), ActionKind::Other),
        (json!({"native_cloud":slurm}), ActionKind::Other),
        (json!({"operation":"SUBMIT_RUN"}), ActionKind::Other),
        (json!(null), ActionKind::Other),
    ] {
        assert_eq!(ActionKind::of(&snapshot), kind, "{snapshot}");
    }
}
/// The creators keep these strings private, and two of those files are sealed.
#[test]
fn each_format_is_the_one_its_creator_writes() {
    for (source, written) in [
        (
            include_str!("../slurm/action.rs"),
            r#"const FORMAT: &str = "native-slurm-action.v1";"#,
        ),
        (
            include_str!("../cloud/action.rs"),
            r#"const FORMAT: &str = "native-cloud-action.v1";"#,
        ),
        (
            include_str!("../cloud/run.rs"),
            r#""native_creation":{"format":"native-cloud-run.v1""#,
        ),
        (
            include_str!("../first_submission/native/creation/planning.rs"),
            r#""native_creation":{"format":"native-run-creation.v1""#,
        ),
    ] {
        assert!(source.contains(written), "{written}");
    }
}
#[test]
fn a_derived_file_is_all_explicit_records_or_refused() {
    let config = json!({});
    let line = r#"{"name":"eval/fid","value":3.5,"unit":"fid","step":100}"#;
    let text = format!("{line}\n\n{line}\n");
    let observations = derived_observations(text.as_bytes(), &config).unwrap();
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[0]["name"], "eval/fid");
    assert_eq!(observations[0]["step"], 100);
    assert_eq!(observations[0]["status"], "VALID");
    assert_eq!(observations[0]["source"], "derived-post-hoc");
    for bad in [
        "",
        "\n",
        "not json\n",
        r#"{"name":"x","value":1}"#,
        r#"{"name":"","value":1,"unit":"fid"}"#,
    ] {
        assert_eq!(
            derived_observations(bad.as_bytes(), &config),
            Err(DerivedRefusal::Invalid),
            "{bad}"
        );
    }
    let many = format!("{line}\n").repeat(DERIVED_MAX_RECORDS + 1);
    assert_eq!(
        derived_observations(many.as_bytes(), &config),
        Err(DerivedRefusal::TooLarge)
    );
    let exact = format!("{line}\n").repeat(DERIVED_MAX_RECORDS);
    assert_eq!(
        derived_observations(exact.as_bytes(), &config)
            .unwrap()
            .len(),
        DERIVED_MAX_RECORDS
    );
    let wide = vec![b' '; DERIVED_MAX_BYTES + 1];
    assert_eq!(
        derived_observations(&wide, &config),
        Err(DerivedRefusal::TooLarge)
    );
}
#[test]
fn an_exclusion_list_is_exact_names_one_per_line() {
    let names = rebuild_names(b"loss/old\n\n  eval/* \r\nloss/old\n").unwrap();
    assert_eq!(
        names.into_iter().collect::<Vec<_>>(),
        vec!["eval/*".to_owned(), "loss/old".to_owned()]
    );
    let bad: [&[u8]; 4] = [b"", b"\n \n", b"a\x01b\n", b"\xff\n"];
    for bad in bad {
        assert_eq!(rebuild_names(bad), Err(RebuildRefusal::Invalid));
    }
    let many = (0..=REBUILD_MAX_NAMES)
        .map(|i| format!("m{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        rebuild_names(many.as_bytes()),
        Err(RebuildRefusal::TooLarge)
    );
    let wide = vec![b'a'; REBUILD_MAX_BYTES + 1];
    assert_eq!(rebuild_names(&wide), Err(RebuildRefusal::TooLarge));

    let excluded = rebuild_names(b"loss/old\n").unwrap();
    let mut payload = json!({"kind":"metrics","observations":[{"name":"loss/old","value":1},{"name":"loss","value":2}]});
    assert_eq!(exclude_observations(&mut payload, &excluded), 1);
    assert_eq!(payload["observations"], json!([{"name":"loss","value":2}]));
    let mut lifecycle = json!({"kind":"lifecycle","data":{"name":"loss/old"}});
    assert_eq!(exclude_observations(&mut lifecycle, &excluded), 0);
    let a = rebuild_wandb_id("w", "s", "old", &"a".repeat(64)).unwrap();
    assert_eq!(a.len(), 32);
    assert_eq!(
        a,
        rebuild_wandb_id("w", "s", "old", &"a".repeat(64)).unwrap()
    );
    assert_ne!(a, rebuild_wandb_id("w", "s", &a, &"a".repeat(64)).unwrap());
    assert_ne!(
        a,
        rebuild_wandb_id("w", "s", "old", &"b".repeat(64)).unwrap()
    );
}
#[test]
fn only_a_drained_terminal_lifecycle_has_ended() {
    let lifecycle = |phase: &str, state: &str| json!({"phase":phase,"state":state});
    assert!(ended(&lifecycle("METRICS_DRAINED", "SUCCEEDED")));
    assert!(ended(&lifecycle("METRICS_DRAINED", "FAILED")));
    assert!(!ended(&lifecycle("TRAINING", "RUNNING")));
    assert!(!ended(&lifecycle("METRICS_DRAINED", "UNKNOWN")));
    assert!(!ended(&json!({})));
}

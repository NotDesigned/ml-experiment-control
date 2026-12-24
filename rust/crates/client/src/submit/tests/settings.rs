//! Saved settings, checkpoint options and required values.
use super::*;

pub(super) fn complete() -> Options {
    Options {
        gpus: Some(1),
        walltime_seconds: Some(60),
        command: vec!["run".into()],
        ..Options::default()
    }
}

#[test]
fn explicit_checkpoint_opt_out_does_not_send_inherited_scan_settings() {
    let file = br#"{"run":{"checkpoint_glob":"weights/step-*.pt","checkpoint_archive":"final"}}"#;
    let merged = spec_of(
        Options {
            checkpoints: CheckpointSettings {
                disabled: Some(true),
                ..Default::default()
            },
            ..complete()
        },
        Some(file),
    )
    .unwrap();
    assert_eq!(merged.extra["no_checkpoints"], true);
    assert!(!merged.extra.contains_key("checkpoint_glob"));
    assert!(!merged.extra.contains_key("checkpoint_archive"));
}

#[test]
fn disabling_scans_clears_inherited_settings_but_preserves_validation_and_pins() {
    let submit = |pin, glob, archive| {
        spec_of(
            Options {
                checkpoint_defaults: CheckpointSettings {
                    glob: Some("steps/*.pt".into()),
                    archive: Some("all".into()),
                    ..Default::default()
                },
                checkpoints: CheckpointSettings {
                    disabled: Some(true),
                    glob,
                    archive,
                },
                keep_state: pin,
                ..complete()
            },
            None,
        )
    };
    let eval = submit(false, None, None).unwrap();
    assert_eq!(eval.extra["no_checkpoints"], true);
    assert!(!eval.extra.contains_key("checkpoint_glob"));
    assert!(!eval.extra.contains_key("checkpoint_archive"));
    assert!(submit(true, None, None).is_err());
    assert!(submit(false, Some("steps/*.pt".into()), None).is_err());
    assert!(submit(false, None, Some("all".into())).is_err());
    assert!(submit(false, None, Some("off".into())).is_ok());
}

#[test]
fn saved_settings_fill_what_is_left_and_defaults_are_stated() {
    let merged = spec_of(complete(), None).unwrap();
    assert_eq!(merged.project, "saved-project");
    assert_eq!(merged.executor, "saved-executor");
    assert_eq!(merged.dockerfile, "Dockerfile");
    assert_eq!(merged.seed, 0);
}

#[test]
fn whatever_is_missing_is_named() {
    let cases: [(Options, &str); 3] = [
        (
            Options {
                gpus: None,
                ..complete()
            },
            "--gpus",
        ),
        (
            Options {
                walltime_seconds: None,
                ..complete()
            },
            "--time",
        ),
        (
            Options {
                command: vec![],
                ..complete()
            },
            "--",
        ),
    ];
    for (options, word) in cases {
        let text = spec_of(options, None).err().unwrap().to_string();
        assert!(text.contains(word), "{text}");
    }
    let text = super::super::spec(complete(), None, None, Some("e"))
        .err()
        .unwrap()
        .to_string();
    assert!(text.contains("--project"), "{text}");
    let text = super::super::spec(complete(), None, Some("p"), None)
        .err()
        .unwrap()
        .to_string();
    assert!(text.contains("--executor"), "{text}");
}

#[test]
fn a_file_cannot_fix_what_submit_derives() {
    for file in [
        &br#"{"runtime":{"source_id":"source.x"}}"#[..],
        br#"{"runtime":{"base_image":"x"}}"#,
        br#"{"run":{"runtime_id":"runtime.x"}}"#,
        br#"{"run":{"resources":{"nodes":2}}}"#,
        br#"{"unknown":true}"#,
        br#"{"request_id":"11111111111111111111111111111111"}"#,
        b"[]",
    ] {
        assert!(spec_of(complete(), Some(file)).is_err());
    }
}

#[test]
fn extra_fields_and_environment_change_the_job_and_reach_the_request() {
    let base = planned(&spec());
    let mut with_env = spec();
    with_env.env.insert("KEY".into(), "value".into());
    assert_ne!(planned(&with_env).request_id, base.request_id);
    let mut with_extra = spec();
    with_extra
        .extra
        .insert("metrics_schema".into(), json!({"definitions":{}}));
    assert_ne!(planned(&with_extra).request_id, base.request_id);
    let request = request(
        &with_env,
        &planned(&with_env),
        &format!("source.{}", "2".repeat(64)),
        None,
    )
    .unwrap();
    assert!(!request.run.contains_key("code_source_id"));
    assert_eq!(request.run["env"]["KEY"], "value");
    let mut reserved = spec();
    reserved.env.insert("OUTPUT_DIR".into(), "x".into());
    assert!(
        plan(
            &reserved,
            &"a".repeat(64),
            &format!("FROM {PINNED}\n"),
            &json!({"executor_id":"pai-h200","limits":{}}),
            "source"
        )
        .is_err()
    );
}

#[test]
fn host_torchrun_checks_the_executable_and_reserved_environment_before_upload() {
    let mut s = spec();
    s.gpus = 8;
    s.command = vec!["src/train.py".into()];
    let ex = json!({"kind":"slurm","capabilities":{"launcher":"ht-run"}});
    assert!(validate_executor_inputs(&s, "test", &ex).is_err());
    s.extra.insert("torchrun".into(), json!(true));
    validate_executor_inputs(&s, "test", &ex).unwrap();
    for key in ["TMPDIR", "TMP", "TEMP", "CUDA_VISIBLE_DEVICES", "PATH"] {
        s.env.insert(key.into(), "private-value".into());
        let error = validate_executor_inputs(&s, "test", &ex)
            .unwrap_err()
            .to_string();
        assert!(error.contains(key) && !error.contains("private-value"));
        s.env.clear();
    }
}

#[test]
fn feedback_groups_have_named_preflight_guards_before_submission() {
    let mut reserved = spec();
    reserved
        .env
        .insert("DATASETS_JSON".into(), "synthetic-secret".into());
    let reserved_error = validate_executor_inputs(
        &reserved,
        "polaris-slurm-h200",
        &json!({"kind":"slurm","capabilities":{"launcher":"sbatch"}}),
    )
    .unwrap_err()
    .to_string();
    assert!(reserved_error.contains("DATASETS_JSON"));
    assert!(!reserved_error.contains("synthetic-secret"));

    let mut shared = spec();
    shared.shared_datasets.push("fineweb_edu".into());
    let sbatch = json!({
        "kind": "slurm",
        "capabilities": {
            "launcher": "sbatch",
            "shared_datasets": [{"name":"fineweb_edu"}]
        }
    });
    let shared_error = validate_executor_inputs(&shared, "polaris-slurm-h200", &sbatch)
        .unwrap_err()
        .to_string();
    assert!(shared_error.contains("polaris-slurm-h200"));
    assert!(shared_error.contains("--shared-data"));
    assert!(shared_error.contains("read-only"));

    let apptainer = json!({
        "kind": "slurm",
        "capabilities": {
            "launcher": "apptainer",
            "shared_datasets": [{"name":"fineweb_edu"}]
        }
    });
    validate_executor_inputs(&shared, "polaris-slurm-h200", &apptainer).unwrap();
}

#[test]
fn saved_executor_inputs_recheck_current_capabilities() {
    let mut s = spec();
    s.shared_datasets.push("synthetic-data".into());
    let rows = [json!({
        "executor_id": "synthetic-slurm",
        "kind": "slurm",
        "capabilities": {
            "launcher": "sbatch",
            "shared_datasets": [{"name": "synthetic-data"}]
        }
    })];
    let err = validate_saved_executor_inputs(&s, "synthetic-slurm", Some(&rows))
        .unwrap_err()
        .to_string();
    assert!(err.contains("--shared-data") && err.contains("read-only"));

    let mut apptainer = rows[0].clone();
    apptainer["capabilities"]["launcher"] = json!("apptainer");
    let rows = [apptainer];
    validate_saved_executor_inputs(&s, "synthetic-slurm", Some(&rows)).unwrap();
}

#[test]
fn checkpoint_glob_requires_scanning_even_without_shared_datasets() {
    let mut s = spec();
    let slurm = row("compute", "slurm");
    assert!(s.shared_datasets.is_empty());
    validate_executor_inputs(&s, "compute", &slurm).unwrap();

    let glob = "work/model/checkpoints/step_*.pt";
    ml_exp_core::checkpoints::validate_glob(glob).unwrap();
    s.extra.insert("checkpoint_glob".into(), json!(glob));
    validate_executor_inputs(&s, "compute", &row("compute", "pai-dlc")).unwrap();
    let err = validate_executor_inputs(&s, "compute", &slurm)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Slurm") && err.contains("--checkpoint-glob"));
    let mut supported = slurm.clone();
    supported["capabilities"] = json!({"checkpoint_glob":true,"oss_checkpoint_archive":true});
    validate_executor_inputs(&s, "compute", &supported).unwrap();
    supported["capabilities"]["oss_checkpoint_archive"] = json!(false);
    assert!(validate_executor_inputs(&s, "compute", &supported).is_err());
    s.extra.insert("checkpoint_archive".into(), json!("off"));
    validate_executor_inputs(&s, "compute", &supported).unwrap();
    assert!(!err.contains(glob));
}

#[test]
fn saved_glob_uses_only_the_frozen_executor_in_the_existing_catalog() {
    let mut s = spec();
    validate_saved_glob(&s, "missing", None).unwrap();
    s.extra.insert("checkpoint_glob".into(), json!("step_*.pt"));
    let rows = [row("pool-small", "pai-dlc"), row("pool-large", "slurm")];
    validate_saved_glob(&s, "pool-small", Some(&rows)).unwrap();
    assert!(validate_saved_glob(&s, "pool-large", Some(&rows)).is_err());
    assert!(validate_saved_glob(&s, "pool", Some(&rows)).is_err());
    assert!(validate_saved_glob(&s, "pool-small", None).is_err());
}

#[test]
fn reject_only_known_cross_family_mounts_before_upload() {
    let catalog = [
        json!({"executor_id":"shared","kind":"slurm"}),
        json!({"executor_id":"pai","kind":"cloud"}),
        json!({"executor_id":"other","kind":"slurm"}),
    ];
    assert!(check_mount_backend("shared", "pai", &catalog).is_err());
    assert!(check_mount_backend("pai", "shared", &catalog).is_err());
    assert!(check_mount_backend("shared", "other", &catalog).is_ok());
    assert!(check_mount_backend("missing", "pai", &catalog).is_ok());
}

#[test]
fn preflight_and_submit_input_guards() {
    let mut s = spec();
    s.env.insert("DATASETS_JSON".into(), "secret-value".into());
    let err = validate_executor_inputs(&s, "a", &json!({}))
        .unwrap_err()
        .to_string();
    assert!(err.contains("DATASETS_JSON") && !err.contains("secret-value"));
    s.env.clear();
    assert!(
        validate_executor_inputs(
            &s,
            "a",
            &json!({"capabilities":{"agent":{"sdk_ready":false}}})
        )
        .is_err()
    );
    s.shared_datasets.push("ds".into());
    let mut ex = json!({"capabilities":{"launcher":"ht-run","shared_datasets":[{"name":"ds"}]}});
    assert!(
        validate_executor_inputs(&s, "a", &ex)
            .unwrap_err()
            .to_string()
            .contains("read-only")
    );
    ex["capabilities"]["dataset_access"] = json!("sealed-files");
    assert!(validate_executor_inputs(&s, "a", &ex).is_err());
    s.shared_datasets.clear();
    s.data.push(("train".into(), "asset.abc".into()));
    validate_executor_inputs(&s, "a", &ex).unwrap();
    ex["capabilities"]["dataset_access"] = Value::Null;
    assert!(validate_executor_inputs(&s, "a", &ex).is_err());
    s.shared_datasets.push("ds".into());
    ex["capabilities"]["launcher"] = json!("apptainer");
    validate_executor_inputs(&s, "a", &ex).unwrap();

    let slurm = json!({
        "kind": "slurm",
        "capabilities": {
            "launcher": "sbatch",
            "shared_datasets": [{"name": "ds"}]
        }
    });
    let err = validate_executor_inputs(&s, "slurm-test", &slurm)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--shared-data") && err.contains("read-only"));
    let apptainer = json!({
        "kind": "slurm",
        "capabilities": {
            "launcher": "apptainer",
            "shared_datasets": [{"name": "ds"}]
        }
    });
    validate_executor_inputs(&s, "slurm-test", &apptainer).unwrap();
}

#[test]
fn environment_reads_key_equals_value() {
    assert_eq!(parse_env("A=b=c"), Ok(("A".to_owned(), "b=c".to_owned())));
    assert!(parse_env("A").is_err());
    assert!(parse_env("=b").is_err());
}

#[test]
fn oversized_inline_command_fails_fast_with_clear_length_message() {
    let huge = "x".repeat(35_000);
    let err = match spec_of(
        Options {
            command: vec!["bash".into(), "-c".into(), huge],
            ..complete()
        },
        None,
    ) {
        Ok(_) => panic!("expected command length error"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("35000 bytes"), "{err}");
    assert!(err.contains("8192 bytes"), "{err}");
}

#[test]
fn data_names_an_uploaded_asset() {
    assert_eq!(
        parse_data("train=asset.abc"),
        Ok(("train".to_owned(), "asset.abc".to_owned()))
    );
    for text in ["train", "=asset.abc", "train=./data"] {
        assert!(parse_data(text).is_err(), "{text}");
    }
}

#[test]
fn an_experiment_file_cannot_fix_the_code_source() {
    let file = br#"{"run":{"executor":"pai","command":["train"],"code_source_id":"source.x"}}"#;
    let refused = spec_of(
        Options {
            project: Some("p".into()),
            gpus: Some(1),
            walltime_seconds: Some(60),
            ..Options::default()
        },
        Some(file),
    )
    .err()
    .unwrap();
    assert!(refused.to_string().contains("code_source_id"), "{refused}");
}

#[test]
fn the_base_image_is_the_last_external_from() {
    let other = PINNED.replace("python", "ubuntu");
    for (text, expected) in [
        (format!("FROM {PINNED}\nRUN true\n"), PINNED),
        (format!("from {PINNED} as build\nFROM build\n"), PINNED),
        (format!("FROM --platform=linux/amd64 {PINNED}\n"), PINNED),
        (
            format!("FROM {PINNED} AS a\nFROM {other}\n"),
            other.as_str(),
        ),
        (
            format!("FROM {other} AS a\nFROM {PINNED}\nFROM a\n"),
            PINNED,
        ),
        (format!("FROM \\\n  {PINNED}\n"), PINNED),
        (format!("# FROM {other}\nFROM {PINNED}\n"), PINNED),
        (format!("FROM {PINNED} AS a\nFROM scratch\n"), PINNED),
    ] {
        assert_eq!(base_image(&text).unwrap(), expected, "{text}");
    }
    for text in [
        "",
        "FROM\n",
        "FROM python:3.12\n",
        "FROM scratch\n",
        "RUN true\n",
    ] {
        assert!(base_image(text).is_err(), "{text}");
    }
}

#[test]
fn the_same_inputs_are_the_same_job_and_anything_that_changes_the_job_is_not() {
    let base = planned(&spec());
    assert_eq!(base, planned(&spec()));
    assert!(base.run_id.starts_with("source-"));
    let changes: [fn(&mut Spec); 8] = [
        |s| s.seed = 1,
        |s| s.gpus = 2,
        |s| s.walltime_seconds = 601,
        |s| s.command.push("--flag".into()),
        |s| s.executor = "other".into(),
        |s| s.project = "other".into(),
        |s| s.run_id = Some("named".into()),
        |s| s.data.push(("train".into(), "asset.abc".into())),
    ];
    for change in changes {
        let mut changed = spec();
        change(&mut changed);
        assert_ne!(planned(&changed).request_id, base.request_id);
    }
    let other_source = plan(
        &spec(),
        &"b".repeat(64),
        &format!("FROM {PINNED}\n"),
        &json!({"executor_id":"pai-h200","limits":{}}),
        "source",
    )
    .unwrap();
    assert_ne!(other_source.request_id, base.request_id);
    assert_ne!(other_source.run_id, base.run_id);
}

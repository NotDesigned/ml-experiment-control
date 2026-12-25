use super::*;

fn context_value() -> Value {
    json!({
        "project":"demo",
        "run_id":"trial",
        "attempt_id":"attempt-001",
        "source_id":format!("source.{}", "a".repeat(64)),
        "image_id":format!("sha256:{}", "b".repeat(64)),
        "storage_scope":format!("storage.{}", "c".repeat(64)),
        "state_root":"/data/demo/trial/attempt-001/state"
    })
}

fn ready() -> Value {
    json!({
        "step":42,
        "files":[
            {"path":"checkpoints/step-0042/model.pt","bytes":7,"sha256":"9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c"},
            {"path":"checkpoints/step-0042/optimizer.bin","bytes":3,"sha256":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}
        ]
    })
}

#[test]
fn a_reference_without_its_attempt_is_received_but_never_valid_to_use() {
    let id = format!("checkpoint.{}", "e".repeat(64));
    let received: Reference =
        serde_json::from_value(json!({"run_id":"trial","checkpoint_id":id})).unwrap();
    assert!(received.unresolved());
    received.validate_received().unwrap();
    assert!(received.validate().is_err());
    assert_eq!(
        serde_json::to_value(&received).unwrap(),
        json!({"run_id":"trial","checkpoint_id":id})
    );
    let resolved = Reference {
        attempt_id: "attempt-001".into(),
        ..received
    };
    resolved.validate().unwrap();
    assert_eq!(
        serde_json::to_value(&resolved).unwrap(),
        json!({"run_id":"trial","attempt_id":"attempt-001","checkpoint_id":id})
    );
    let bad = Reference {
        attempt_id: "attempt-1".into(),
        ..resolved
    };
    assert!(bad.validate_received().is_err());
}

#[test]
fn checkpoint_identity_and_sorted_manifest_are_exact() {
    let context = context(&context_value()).unwrap();
    let value = document(&context, &ready()).unwrap();
    assert_eq!(
        value["checkpoint_id"],
        "checkpoint.8eba860d7883dfe578d7e998cf184ef752493fe0b041b6c9c3ebfb3acfac67fd"
    );
    let (_, manifest) = validate_document(&value, Some(&context), None).unwrap();
    assert_eq!(manifest.files[0].path, "checkpoints/step-0042/model.pt");
}

#[test]
fn mixed_generations_paths_and_identity_changes_fail_closed() {
    let context = context(&context_value()).unwrap();
    let value = document(&context, &ready()).unwrap();
    let mut mixed = ready();
    mixed["files"]
        .as_array_mut()
        .unwrap()
        .push(json!({"path":"checkpoints/other/state.bin","bytes":1,"sha256":"a".repeat(64)}));
    assert_eq!(manifest(&mixed), Err(Error::Manifest));
    let mut changed = value.clone();
    changed["step"] = 43.into();
    assert_eq!(
        validate_document(&changed, None, None),
        Err(Error::Document)
    );
    assert_eq!(
        restore_plan(&value, Some("storage.bad")),
        Err(Error::StorageScope)
    );
}

#[test]
fn registration_and_generation_conflicts_are_explicit() {
    let context = context(&context_value()).unwrap();
    let value = document(&context, &ready()).unwrap();
    let registered = register(&value, "2026-10-28T00:00:00Z").unwrap();
    assert_eq!(registered["status"], "REGISTERED");
    assert!(ensure_generation_compatible(&[registered], &value).is_ok());
    let mut different = ready();
    different["files"][0]["bytes"] = 8.into();
    let different = document(&context, &different).unwrap();
    assert_eq!(
        ensure_generation_compatible(&[value], &different),
        Err(Error::GenerationConflict)
    );
}

#[test]
fn only_the_text_beside_a_flexible_checkpoint_may_differ() {
    let context = context(&context_value()).unwrap();
    let document = |weights: &str, metrics: &str, directory: &str| {
        let ready = json!({"step":7,"files":[
            {"path":format!("{directory}/step-7.pt"),"bytes":7,"sha256":weights.repeat(64)},
            {"path":format!("{directory}/metrics.jsonl"),"bytes":3,"sha256":metrics.repeat(64)}]});
        document(&context, &ready).unwrap()
    };
    let first = document("a", "1", "work");
    assert!(same_weights(&first, &document("a", "2", "work")).unwrap());
    assert!(!same_weights(&first, &document("b", "1", "work")).unwrap());
    let unit = document("a", "1", "checkpoints/step-7");
    assert!(!same_weights(&unit, &document("a", "2", "checkpoints/step-7")).unwrap());
    assert!(is_companion("work/Config.YAML") && !is_companion("work/json"));
}

#[test]
fn explicit_restore_refuses_foreign_projects_storage_paths_and_unregistered_choices() {
    let root = "/shared/runs";
    let mut context = context(&context_value()).unwrap();
    context.state_root = format!("{root}/demo/trial/attempts/attempt-001/state");
    let doc = register(
        &document(&context, &ready()).unwrap(),
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    let reference = Reference {
        run_id: "trial".into(),
        attempt_id: "attempt-001".into(),
        checkpoint_id: doc["checkpoint_id"].as_str().unwrap().into(),
    };
    assert_eq!(
        selected(&reference, &doc, "demo", &context.storage_scope, root)
            .unwrap()
            .step,
        42
    );
    for (project, scope, path) in [
        ("other", context.storage_scope.as_str(), root),
        ("demo", "other", root),
        ("demo", context.storage_scope.as_str(), "/other"),
    ] {
        assert!(selected(&reference, &doc, project, scope, path).is_err());
    }
    let mut outputs = context.clone();
    outputs.state_root = format!("{root}/demo/trial/attempts/attempt-001/outputs");
    let outside_state = register(
        &document(&outputs, &ready()).unwrap(),
        "2026-10-29T00:00:00Z",
    )
    .unwrap();
    let reference_outside = Reference {
        checkpoint_id: outside_state["checkpoint_id"].as_str().unwrap().into(),
        ..reference.clone()
    };
    assert!(
        selected(
            &reference_outside,
            &outside_state,
            "demo",
            &context.storage_scope,
            root
        )
        .is_err()
    );
    let mut absent = doc.clone();
    absent.as_object_mut().unwrap().remove("status");
    assert!(selected(&reference, &absent, "demo", &context.storage_scope, root).is_err());
    let mut other = reference.clone();
    other.attempt_id = "attempt-002".into();
    assert!(selected(&other, &doc, "demo", &context.storage_scope, root).is_err());
    let mut other = reference.clone();
    other.run_id = "../foreign".into();
    assert!(other.validate().is_err());
    assert!(serde_json::from_value::<Reference>(json!({"run_id":"trial","attempt_id":"attempt-001","checkpoint_id":reference.checkpoint_id,"path":"/other"})).is_err());
}

#[test]
fn flexible_state_dir_paths_and_glob_validation() {
    let context = context(&context_value()).unwrap();
    let flex = json!({
        "step": 10000,
        "files": [
            {"path": "work/train/checkpoints/step_0010000.pt", "bytes": 128, "sha256": "a".repeat(64)},
            {"path": "work/train/checkpoints/latest.txt", "bytes": 16, "sha256": "b".repeat(64)},
            {"path": "work/train/config.yaml", "bytes": 42, "sha256": "c".repeat(64)},
            {"path": "work/train/metrics.jsonl", "bytes": 64, "sha256": "d".repeat(64)}
        ]
    });
    let m = manifest(&flex).unwrap();
    assert!(!m.is_legacy());
    assert_eq!(m.generation, "step-10000");
    assert_eq!(m.files.len(), 4);
    let doc = document(&context, &flex).unwrap();
    let plan = restore_plan(&doc, None).unwrap();
    assert!(!plan.is_legacy());
    assert_eq!(plan.resume_dir("/r/.restore/abc"), "/r/.restore/abc");

    // Unsafe paths and mixing legacy checkpoints/<gen> with flexible paths fail closed.
    for bad_path in [
        "/abs/step.pt",
        "../escape.pt",
        "work/.hidden/step.pt",
        "checkpoint.ready.json",
        "work//step.pt",
    ] {
        let bad =
            json!({"step": 1, "files": [{"path": bad_path, "bytes": 1, "sha256": "a".repeat(64)}]});
        assert_eq!(manifest(&bad), Err(Error::Manifest), "{bad_path}");
    }
    let mixed = json!({
        "step": 1,
        "files": [
            {"path": "checkpoints/s1/m.pt", "bytes": 1, "sha256": "a".repeat(64)},
            {"path": "work/config.yaml", "bytes": 1, "sha256": "b".repeat(64)}
        ]
    });
    assert_eq!(manifest(&mixed), Err(Error::Manifest));

    validate_glob("work/train/checkpoints/step_*.pt").unwrap();
    validate_glob("**/step_*.pt").unwrap();
    for bad_glob in [
        "",
        "/abs/*.pt",
        "../x/*.pt",
        ".restore/*.pt",
        "a//b.pt",
        "checkpoint.ready.json",
    ] {
        assert!(validate_glob(bad_glob).is_err(), "{bad_glob}");
    }
    for (glob, loose) in [
        ("checkpoints/step_*.pt", true),
        ("checkpoints/*", false),
        ("checkpoints/step-1.5*", false),
        ("checkpoints/*/model.pt", false),
        ("work/checkpoints/step_*.pt", false),
    ] {
        assert_eq!(glob_names_loose_files(glob), loose, "{glob}");
    }
}

#[test]
fn a_continuation_takes_the_latest_step_that_is_sure_to_restore() {
    let row = |step: u64, paths: &[&str]| {
        let files: Vec<_> = paths.iter().map(|path| json!({"path":path})).collect();
        json!({"checkpoint_id":format!("c{step}"),"step":step,"files":files})
    };
    let weights = ["work/a.pt"];
    let mixed = ["work/a.pt", "work/metrics.jsonl"];
    let sealed = ["checkpoints/step-3/a.pt", "checkpoints/step-3/state.json"];
    for (rows, archives, same_storage, expected) in [
        // The hash decides the order of the files, never the choice.
        (
            vec![row(1000, &weights), row(9537, &weights), row(20, &weights)],
            json!({}),
            true,
            9537,
        ),
        // Its metrics file may have grown since, and no copy exists yet.
        (
            vec![row(2, &mixed), row(3, &mixed)],
            json!({"c2":{}}),
            true,
            2,
        ),
        (
            vec![row(2, &mixed), row(3, &sealed)],
            json!({"c2":{}}),
            true,
            3,
        ),
        // Another executor cannot read the originals.
        (
            vec![row(2, &weights), row(3, &weights)],
            json!({"c2":{}}),
            false,
            2,
        ),
        // Nothing is sure, so the job tries the latest and reports why it fails.
        (vec![row(3, &mixed), row(2, &mixed)], json!({}), true, 3),
    ] {
        let listing = json!({"checkpoints":rows,"archives":archives});
        assert_eq!(latest(&listing, same_storage).unwrap()["step"], expected);
    }
    assert!(latest(&json!({"checkpoints":[]}), true).is_none());
    assert!(latest(&json!({}), true).is_none());
    // A purge removed the originals, so only the copy is left to start from.
    let mut listing = json!({"checkpoints":[row(2, &weights), row(3, &weights)],
        "archives":{"c2":{}},"state_purge":{"status":"PURGED"}});
    assert_eq!(latest(&listing, true).unwrap()["step"], 2);
    listing["archives"] = json!({});
    assert!(latest(&listing, true).is_none());
}

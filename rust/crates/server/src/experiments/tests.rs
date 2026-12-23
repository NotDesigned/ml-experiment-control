use super::*;
use crate::deletion::RunFence;
use ml_exp_io::directory::Directory;
use serde_json::{Map, Value, json};
use std::{ffi::OsStr, fs, os::unix::fs::symlink, path::Path};

mod snapshots;

const PROJECT: &[u8] = br#"{"schema_version":1,"project":"demo","title":"Synthetic readonly reader","run_roots":["runs"]}"#;
fn native_run() -> Value {
    json!({"schema_version":1,"project":"demo","run_id":"train",
        "created_at":"2026-10-27T01:02:03Z","config_path":"train.json",
        "source_id":format!("source.{}","1".repeat(64)),"campaign":"baseline",
        "image_id":format!("sha256:{}","2".repeat(64)),"seed":42,
        "backend":{"kind":"slurm"},"resources":{"gpus":1},"storage":{"run_dir":"/synthetic/run"},
        "command":["python","train.py"],"execution":{},"assets":[],"evaluation":{},
        "future_metadata":{"arbitrary_field":[1,true,null,"on"]}})
}
fn native_attempt() -> Value {
    let mut attempt = native_run();
    attempt["created_at"] = json!("2026-10-27T02:03:04Z");
    attempt["attempt_id"] = json!("attempt-001");
    attempt["resume_from"] = json!("checkpoint.example");
    attempt
}
fn bytes(value: &Value) -> Vec<u8> {
    serde_json::to_vec(value).unwrap()
}
fn publish(directory: &Directory, filename: &str, bytes: &[u8]) {
    directory.publish_new(OsStr::new(filename), bytes).unwrap();
}
struct Fixture {
    root: tempfile::TempDir,
    store: Store,
    fence: RunFence,
    reference: RunRef,
}
fn fixture() -> Fixture {
    let root = tempfile::tempdir().unwrap();
    let project = Directory::open(&root.path().join("project"), true).unwrap();
    publish(&project, "project.json", PROJECT);
    let runs = project.child(OsStr::new("runs"), true).unwrap();
    let run = runs.child(OsStr::new("train"), true).unwrap();
    publish(&run, "manifest.json", &bytes(&native_run()));
    let attempt = run
        .child(OsStr::new("attempts"), true)
        .unwrap()
        .child(OsStr::new("attempt-001"), true)
        .unwrap();
    publish(&attempt, "attempt.json", &bytes(&native_attempt()));
    let fence = RunFence::new(root.path().join("registry"));
    drop(fence.shared().unwrap()); // Explicit synthetic operator initialization.
    let store = Store::open(
        vec![ProjectBinding {
            project: "demo".into(),
            project_file: root.path().join("project/project.json"),
            run_roots: vec![root.path().join("project/runs")],
        }],
        fence.clone(),
    )
    .unwrap();
    Fixture {
        root,
        store,
        fence,
        reference: RunRef {
            project: "demo".into(),
            run_id: "train".into(),
            root_index: 0,
            relative_components: vec!["train".into()],
        },
    }
}
fn run_path(root: &Path) -> std::path::PathBuf {
    root.join("project/runs/train")
}

#[test]
fn documents_require_strict_json_within_the_edge_budget() {
    for invalid in [
        "{x: 1}",
        "{\"x\": 1,}",
        "#comment\n{\"x\": 1}",
        "{\"x\": ~}",
        "{\"x\": 'a'}",
        "{\"x\":1,\"x\":2}",
        "x: 1\n",
        "[]",
    ] {
        assert!(
            ml_exp_core::json::mapping(invalid.as_bytes()).is_err(),
            "accepted {invalid:?}"
        );
    }
    let map = ml_exp_core::json::mapping(
        br#"{"large":123456789012345678901234567890,"float":1e+20,"text":"yes"}"#,
    )
    .unwrap();
    assert_eq!(map["large"].to_string(), "123456789012345678901234567890");
    let map =
        ml_exp_core::json::mapping(br#"{"emoji":"\uD83D\uDE00","nul":"\u0000","nel":"\u0085"}"#)
            .unwrap();
    assert_eq!(map["emoji"], "😀");
    assert_eq!(map["nul"], "\0");
    assert_eq!(map["nel"], "\u{85}");
    assert!(ml_exp_core::json::mapping(br#"{"number":1e999}"#).is_err());
    let deep = format!("{{\"x\":{}0{}}}", "[".repeat(80), "]".repeat(80));
    assert!(matches!(
        Document::decode(deep.as_bytes(), ManifestSource::RunJson),
        Err(DocumentError::Complexity)
    ));
}

#[test]
fn exact_run_attempt_and_byte_expectations_are_read_without_mutation_or_index() {
    let f = fixture();
    let before = fs::read(run_path(f.root.path()).join("manifest.json")).unwrap();
    let project = f.store.project("demo", None).unwrap();
    assert_eq!(project.metadata["title"], "Synthetic readonly reader");
    let run = f.store.run(&f.reference, None).unwrap();
    assert!(run.metadata.get("future_metadata").is_some());
    let first = f
        .store
        .attempt(&f.reference, "attempt-001", &ExpectedHashes::default())
        .unwrap();
    assert!(first.provenance.compared_fields_complete);
    assert_eq!(first.provenance.compared_fields.len(), 5);
    assert_ne!(
        first.run.metadata["created_at"],
        first.attempt.metadata["created_at"]
    );
    let expected = ExpectedHashes {
        run: Some(run.raw_sha256),
        attempt: Some(first.attempt.raw_sha256),
    };
    assert!(
        f.store
            .attempt(&f.reference, "attempt-001", &expected)
            .is_ok()
    );
    assert!(matches!(
        f.store
            .run(&f.reference, Some(&format!("sha256:{}", "0".repeat(64)))),
        Err(Error::BytesChanged)
    ));
    assert_eq!(
        fs::read(run_path(f.root.path()).join("manifest.json")).unwrap(),
        before
    );
    assert!(!f.root.path().join("index.sqlite").exists());
    assert!(
        f.store
            .attempt(&f.reference, "attempt-002", &ExpectedHashes::default())
            .is_err()
    );
    assert!(
        !run_path(f.root.path())
            .join("attempts/attempt-002")
            .exists()
    );
}

#[test]
fn retired_names_corrupt_files_and_collected_copies_are_not_a_fallback() {
    let f = fixture();
    let path = run_path(f.root.path());
    fs::rename(
        path.join("manifest.json"),
        path.join("control_manifest.json"),
    )
    .unwrap();
    assert!(matches!(
        f.store.run(&f.reference, None),
        Err(Error::Missing)
    ));
    // A document under an earlier name is left on disk and never read.
    fs::write(path.join("manifest.yaml"), bytes(&native_run())).unwrap();
    assert!(matches!(
        f.store.run(&f.reference, None),
        Err(Error::Missing)
    ));
    fs::remove_file(path.join("manifest.yaml")).unwrap();
    fs::write(path.join("manifest.json"), b"broken: [").unwrap();
    assert!(f.store.run(&f.reference, None).is_err());
    fs::remove_file(path.join("manifest.json")).unwrap();
    fs::remove_file(path.join("control_manifest.json")).unwrap();
    fs::create_dir(path.join("collected_run")).unwrap();
    fs::write(
        path.join("collected_run/manifest.json"),
        bytes(&native_run()),
    )
    .unwrap();
    assert!(matches!(
        f.store.run(&f.reference, None),
        Err(Error::Missing)
    ));
}

#[test]
fn identity_conflicts_paths_and_cross_attempt_evidence_fail_closed() {
    let f = fixture();
    let path = run_path(f.root.path());
    for (filename, field, value) in [
        ("manifest.json", "project", json!("foreign")),
        ("manifest.json", "run_id", json!("other")),
        ("manifest.json", "schema_version", json!(2)),
        (
            "attempts/attempt-001/attempt.json",
            "attempt_id",
            json!("attempt-002"),
        ),
        (
            "attempts/attempt-001/attempt.json",
            "source_id",
            json!("source.foreign"),
        ),
        ("attempts/attempt-001/attempt.json", "seed", json!(99)),
        ("attempts/attempt-001/attempt.json", "project", json!(null)),
    ] {
        let file = path.join(filename);
        let before = fs::read(&file).unwrap();
        let mut map = ml_exp_core::json::mapping(&before).unwrap();
        map.insert(field.into(), value);
        fs::write(&file, serde_json::to_vec(&map).unwrap()).unwrap();
        assert!(
            f.store
                .attempt(&f.reference, "attempt-001", &ExpectedHashes::default())
                .is_err(),
            "accepted conflict {field}"
        );
        fs::write(file, before).unwrap();
    }
    let mut bad = f.reference.clone();
    bad.relative_components = vec!["..".into()];
    assert!(f.store.run(&bad, None).is_err());
    bad = f.reference.clone();
    bad.run_id = "../train".into();
    assert!(f.store.run(&bad, None).is_err());
    bad = f.reference.clone();
    bad.root_index = 99;
    assert!(f.store.run(&bad, None).is_err());
    assert!(
        f.store
            .attempt(&f.reference, "../attempt-001", &ExpectedHashes::default())
            .is_err()
    );
}

#[test]
fn existing_fence_is_mandatory_deleted_runs_are_unreadable_and_no_missing_lock_is_repaired() {
    let empty = tempfile::tempdir().unwrap();
    assert!(Store::open(vec![], RunFence::new(empty.path().join("missing"))).is_err());
    assert!(!empty.path().join("missing").exists());
    let f = fixture();
    f.fence
        .mark("demo", "train", &Map::new(), "synthetic")
        .unwrap();
    assert!(matches!(
        f.store.run(&f.reference, None),
        Err(Error::Fence(crate::deletion::Error::Deleted))
    ));
    assert!(matches!(
        f.store
            .attempt(&f.reference, "attempt-001", &ExpectedHashes::default()),
        Err(Error::Fence(crate::deletion::Error::Deleted))
    ));
    fs::remove_file(f.root.path().join("registry/.run-deletion.lock")).unwrap();
    assert!(f.store.project("demo", None).is_err());
    assert!(!f.root.path().join("registry/.run-deletion.lock").exists());
}

#[test]
fn symlinks_and_nonregular_manifests_are_not_followed() {
    let f = fixture();
    let path = run_path(f.root.path());
    fs::remove_file(path.join("manifest.json")).unwrap();
    symlink(
        path.join("attempts/attempt-001/attempt.json"),
        path.join("manifest.json"),
    )
    .unwrap();
    assert!(f.store.run(&f.reference, None).is_err());
    fs::remove_file(path.join("manifest.json")).unwrap();
    fs::create_dir(path.join("manifest.json")).unwrap();
    assert!(f.store.run(&f.reference, None).is_err());
    fs::remove_dir(path.join("manifest.json")).unwrap();
}

fn evidence_file(root: &Path, file: &str, value: Value) {
    fs::write(
        run_path(root).join(file),
        serde_json::to_vec(&value).unwrap(),
    )
    .unwrap();
}
fn extra_attempt(root: &Path, attempt: &str) {
    let directory = run_path(root).join("attempts").join(attempt);
    fs::create_dir(&directory).unwrap();
    let mut manifest = native_attempt();
    manifest["attempt_id"] = json!(attempt);
    fs::write(directory.join("attempt.json"), bytes(&manifest)).unwrap();
}
fn set_current(root: &Path, attempt: &str) {
    evidence_file(
        root,
        "status.json",
        json!({"project":"demo","run_id":"train","attempt_id":attempt,"state":"RUNNING","updated_at":"2026-10-27T03:04:05Z"}),
    );
}

#[test]
fn metadata_snapshots_keep_current_identity_but_never_open_current_payload_tails() {
    let f = fixture();
    set_current(f.root.path(), "attempt-001");
    let path = run_path(f.root.path()).join("attempts/attempt-001");
    symlink("/never-open-status-list-payload", path.join("stdout.log")).unwrap();
    symlink(
        "/never-open-status-list-payload",
        path.join("train_metrics.jsonl"),
    )
    .unwrap();
    let snapshot = f.store.snapshot_metadata(&f.reference).unwrap();
    assert_eq!(snapshot.current_attempt_id.as_deref(), Some("attempt-001"));
    let attempt = &snapshot.attempts[0];
    assert_eq!(attempt.attempt_id, "attempt-001");
    assert!(attempt.stdout.source.is_none());
    assert!(attempt.stderr.source.is_none());
    assert!(attempt.metrics.source.is_none());
    assert!(
        attempt
            .stdout
            .diagnostics
            .iter()
            .any(|d| d.code == EvidenceProblem::NotLoaded)
    );
    assert!(
        attempt
            .stderr
            .diagnostics
            .iter()
            .any(|d| d.code == EvidenceProblem::NotLoaded)
    );
    assert!(
        attempt
            .metrics
            .diagnostics
            .iter()
            .any(|d| d.code == EvidenceProblem::NotLoaded)
    );
    let full = f.store.snapshot(&f.reference).unwrap();
    assert!(
        full.attempts[0]
            .stdout
            .diagnostics
            .iter()
            .any(|d| d.code == EvidenceProblem::Io)
    );
    assert!(
        full.attempts[0]
            .metrics
            .diagnostics
            .iter()
            .any(|d| d.code == EvidenceProblem::Io)
    );
}

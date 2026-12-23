fn code_manifest() -> CodeManifest {
    CodeManifest {
        source_id: format!("source.{}", "a".repeat(64)),
        directories: vec!["src".into()],
        files: vec![
            CodeFile {
                path: "src/train.py".into(),
                bytes: 2,
                sha256: "b".repeat(64),
                executable: false,
            },
            CodeFile {
                path: "uv.lock".into(),
                bytes: 1,
                sha256: "c".repeat(64),
                executable: false,
            },
        ],
    }
}
#[test]
fn a_code_manifest_must_name_this_source_and_hold_a_safe_ordered_tree() {
    let good = code_manifest();
    let source = good.source_id.clone();
    assert!(good.validate(&source).is_ok());
    assert_eq!(good.total_bytes(), 3);
    assert!(
        good.validate(&format!("source.{}", "d".repeat(64)))
            .is_err()
    );
    let refused = |change: fn(&mut CodeManifest)| {
        let mut manifest = code_manifest();
        change(&mut manifest);
        manifest.validate(&source).is_err()
    };
    assert!(refused(|m| m.files[0].path = "../escape".into()));
    assert!(refused(|m| m.files[0].path = "/absolute".into()));
    assert!(refused(|m| m.files[0].path = "src/./train.py".into()));
    assert!(refused(|m| m.files[1].path = "src/train.py".into()));
    assert!(refused(|m| m.files.swap(0, 1)));
    assert!(refused(|m| m.files.clear()));
    assert!(refused(|m| m.directories.clear()));
    assert!(refused(|m| m.files[0].sha256 = "short".into()));
    assert!(refused(|m| m.files[0].bytes = MAX_CODE_BYTES));
}
#[test]
fn a_listing_too_long_for_a_response_is_seen_from_its_paths_alone() {
    let listing = |length: usize| CodeManifest {
        source_id: format!("source.{}", "a".repeat(64)),
        directories: Vec::new(),
        files: (0..20_000)
            .map(|i| CodeFile {
                path: format!("{i:05}{}", "x".repeat(length)),
                bytes: 1,
                sha256: "0".repeat(64),
                executable: false,
            })
            .collect(),
    };
    assert!(listing(100).listing_fits());
    assert!(!listing(400).listing_fits());
}
#[test]
fn a_tree_read_through_frames_has_the_identity_the_store_computes() {
    let mut manifest = code_manifest();
    manifest.files[0].bytes = (CHUNK_BYTES + 1) as u64;
    let plan = manifest.plan().unwrap();
    let by_frames = tree_source_id(plan, |_, _, len| Ok(vec![7; len])).unwrap();
    let plan = manifest.plan().unwrap();
    let mut digest = TreeDigest::new(plan);
    while let Some(request) = digest.next_chunk() {
        let bytes = vec![7; request.len];
        digest = digest.consume(&bytes).unwrap();
    }
    assert_eq!(by_frames, source_id(&digest.finish().unwrap()).unwrap());
    // A frame of the wrong size is a failure and never an identity.
    let plan = manifest.plan().unwrap();
    assert!(tree_source_id(plan, |_, _, _| Ok(vec![7])).is_err());
}

use super::*;
use serde_json::json;

#[test]
fn archive_paths_reject_traversal_and_links_without_filename_guesses() {
    let policy = Policy::default();
    assert_eq!(
        archive_path(".", MemberKind::Directory, &policy).unwrap(),
        None
    );
    assert!(archive_path("../escape", MemberKind::File, &policy).is_err());
    assert!(archive_path(".env.local", MemberKind::File, &policy).is_ok());
    assert!(archive_path("keys/model.bin", MemberKind::File, &policy).is_ok());
    assert!(archive_path("link", MemberKind::Symlink, &policy).is_err());
    assert_eq!(
        archive_path("src/main.py", MemberKind::File, &policy).unwrap(),
        Some("src/main.py".into())
    );
}

#[test]
fn streaming_tree_digest_matches_its_length_framed_identity() {
    let policy = Policy::default();
    let plan = TreePlan::new(
        vec![
            TreeEntry {
                path: "a.txt".into(),
                kind: TreeKind::File {
                    size: 3,
                    executable: false,
                },
            },
            TreeEntry {
                path: "dir".into(),
                kind: TreeKind::Directory,
            },
            TreeEntry {
                path: "dir/b.sh".into(),
                kind: TreeKind::File {
                    size: 1,
                    executable: true,
                },
            },
        ],
        &policy,
    )
    .unwrap();
    assert_eq!(
        plan.entries()
            .iter()
            .map(|entry| entry.path.as_str())
            .collect::<Vec<_>>(),
        vec!["a.txt", "dir", "dir/b.sh"]
    );
    let mut digest = TreeDigest::new(plan);
    while let Some(chunk) = digest.next_chunk() {
        let bytes = match chunk.path {
            "dir/b.sh" => b"x".as_slice(),
            "a.txt" => b"abc".as_slice(),
            _ => unreachable!(),
        };
        digest = digest.consume(bytes).unwrap();
    }
    assert_eq!(
        digest.finish().unwrap(),
        "sha256:8cd50fc85e242683b983058d966f957a2cbc96b341665ba079d3634c793073ee"
    );
}

#[test]
fn metadata_and_response_keep_transport_sha_separate_from_tree_identity() {
    let policy = Policy::default();
    let observation = json!({"kind":"archive","sha256":"a".repeat(64)});
    let metadata = Metadata::new(
        "demo",
        "sha256:8cd50fc85e242683b983058d966f957a2cbc96b341665ba079d3634c793073ee",
        "2026-10-28T00:00:00Z",
        &observation,
        &policy,
    )
    .unwrap();
    let response = response(&metadata, &observation, json!({"existing":true}), &policy).unwrap();
    assert_eq!(
        response["source_id"],
        "source.8cd50fc85e242683b983058d966f957a2cbc96b341665ba079d3634c793073ee"
    );
    assert_eq!(response["observation"]["sha256"], "a".repeat(64));
    assert!(Metadata::from_value(&response, "demo", metadata.source_id(), &policy).is_err());
}

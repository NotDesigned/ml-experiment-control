use super::*;
use serde_json::json;

fn record(path: &str, bytes: u64) -> FileRecord {
    FileRecord {
        path: path.into(),
        bytes,
        sha256: "a".repeat(64),
    }
}

#[test]
fn only_a_worker_that_declares_it_can_copy() {
    let mut build = b"\x7fELF...".to_vec();
    assert!(!declares_capability(&build));
    build.extend_from_slice(WORKER_CAPABILITY.as_bytes());
    build.extend_from_slice(b"...");
    assert!(declares_capability(&build));
    assert!(!declares_capability(
        b"ml-expd-worker-capability:checkpoint-archive.v"
    ));
}

#[test]
fn crc64_is_the_one_oss_reports() {
    // CRC-64/XZ check values: OSS's x-oss-hash-crc64ecma.
    assert_eq!(crc64(b""), 0);
    assert_eq!(crc64(b"123456789"), 0x995D_C9BB_DF19_39FA);
    let mut split = Crc64::default();
    split.update(b"1234");
    split.update(b"56789");
    assert_eq!(split.finish(), 0x995D_C9BB_DF19_39FA);
    assert_ne!(crc64(b"123456780"), 0x995D_C9BB_DF19_39FA);
}

#[test]
fn parts_cover_every_byte_once_and_skip_empty_files() {
    let files = [
        record("checkpoints/g/a", PART_BYTES * 2 + 5),
        record("checkpoints/g/b", 0),
        record("checkpoints/g/c", 3),
    ];
    let parts = parts(&files).unwrap();
    assert_eq!(parts.len() as u64, part_count(&files).unwrap());
    assert_eq!(parts.len(), 4);
    assert_eq!(parts[2].bytes, 5);
    assert_eq!(parts[2].offset, PART_BYTES * 2);
    assert_eq!((parts[3].file, parts[3].part, parts[3].bytes), (2, 0, 3));
    assert!(parts.iter().enumerate().all(|(i, p)| p.index == i as u64));
    assert_eq!(total_bytes(&files).unwrap(), PART_BYTES * 2 + 8);
}

#[test]
fn keys_and_restore_paths_name_only_validated_components() {
    let id = format!("checkpoint.{}", "b".repeat(64));
    let file = record("checkpoints/g/a", 1);
    assert_eq!(
        object_suffix("demo", "train", "attempt-002", &id, &file, 3).unwrap(),
        format!(
            "checkpoints/demo/train/attempt-002/{}/{}/00003",
            "b".repeat(64),
            "a".repeat(64)
        )
    );
    assert!(object_suffix("../x", "train", "attempt-002", &id, &file, 0).is_err());
    assert!(object_suffix("demo", "train", "attempt-002", "checkpoint.x", &file, 0).is_err());
    assert_eq!(
        restore_root(Path::new("/r/demo/train/attempt-002"), &id).unwrap(),
        PathBuf::from(format!(
            "/r/demo/train/attempt-002/state/.restore/{}",
            "b".repeat(64)
        ))
    );
}

#[test]
fn resume_dir_names_only_the_original_or_the_attempts_own_copy() {
    let plan = super::super::RestorePlan {
        checkpoint_id: format!("checkpoint.{}", "e".repeat(64)),
        step: 1,
        generation: "s1".into(),
        state_root: "/r/demo/train/attempt-001/state".into(),
        files: Vec::new(),
    };
    let attempt = Path::new("/r/demo/train/attempt-002");
    let own = format!(
        "/r/demo/train/attempt-002/state/.restore/{}",
        "e".repeat(64)
    );
    assert_eq!(
        resume_state_root(
            &plan,
            attempt,
            "/r/demo/train/attempt-001/state/checkpoints/s1"
        )
        .unwrap(),
        plan.state_root
    );
    assert_eq!(
        resume_state_root(&plan, attempt, &format!("{own}/checkpoints/s1")).unwrap(),
        own
    );
    for other in [
        "/r/demo/train/attempt-001/state/checkpoints/s2",
        "/tmp/checkpoints/s1",
        "/r/demo/train/attempt-002/state/checkpoints/s1",
    ] {
        assert!(resume_state_root(&plan, attempt, other).is_err(), "{other}");
    }
}

#[test]
fn a_receipt_binds_the_exact_document() {
    let context = super::super::Context {
        project: "demo".into(),
        run_id: "trial".into(),
        attempt_id: "attempt-001".into(),
        source_id: format!("source.{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        storage_scope: format!("storage.{}", "c".repeat(64)),
        state_root: "/data/demo/trial/attempt-001/state".into(),
    };
    let ready = json!({"step":1,"files":[{"path":"checkpoints/s1/m.pt","bytes":7,"sha256":"d".repeat(64)}]});
    let document = super::super::document(&context, &ready).unwrap();
    let receipt = Receipt::new(&document, "2026-11-08T00:00:00Z", vec![42]).unwrap();
    assert_eq!((receipt.parts, receipt.bytes), (1, 7));
    assert_eq!(receipt.verification, "oss-crc64+worker-sha256");
    assert!(Receipt::new(&document, "2026-11-08T00:00:00Z", vec![]).is_err());
    assert!(receipt.validate(&document).is_ok());
    let mut other = receipt.clone();
    other.parts = 2;
    assert!(other.validate(&document).is_err());
    assert!(Receipt::new(&document, "yesterday", vec![42]).is_err());
    let request: Request = serde_json::from_value(
        json!({"package_sha256":"x","operation":{"kind":"upload","checkpoint_id":"c","start":0}}),
    )
    .unwrap();
    assert_eq!(request.operation.checkpoint_id(), Some("c"));
    assert!(
        serde_json::from_value::<Request>(
            json!({"package_sha256":"x","operation":{"kind":"delete","checkpoint_id":"c"}})
        )
        .is_err()
    );
}

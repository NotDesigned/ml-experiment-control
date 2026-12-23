use super::*;
use std::os::unix::fs::symlink;
#[test]
fn a_fifo_in_a_packed_tree_is_refused_rather_than_read_as_empty() {
    let root = tempfile::tempdir().unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    std::fs::create_dir(root.path().join("nested")).unwrap();
    std::fs::write(root.path().join("nested/train.bin"), b"training bytes").unwrap();
    assert!(
        std::process::Command::new("mkfifo")
            .arg(root.path().join("nested/pipe"))
            .status()
            .unwrap()
            .success()
    );
    assert!(pack_data(&directory, &mut tempfile::tempfile().unwrap()).is_err());
}
#[test]
fn dataset_trees_stay_all_or_nothing_for_every_path_results_would_skip() {
    for odd_name in [true, false] {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("kept"), b"x").unwrap();
        if odd_name {
            std::fs::write(root.path().join("line\nbreak"), b"x").unwrap();
        } else {
            symlink("kept", root.path().join("link")).unwrap();
        }
        let directory = Directory::open(root.path(), false).unwrap();
        assert!(pack_data(&directory, &mut tempfile::tempfile().unwrap()).is_err());
    }
    let empty = tempfile::tempdir().unwrap();
    let directory = Directory::open(empty.path(), false).unwrap();
    assert!(pack_data(&directory, &mut tempfile::tempfile().unwrap()).is_err());
}
#[test]
fn imported_data_discovers_files_and_rejects_wrong_or_truncated_bytes() {
    let root = tempfile::tempdir().unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    std::fs::create_dir(root.path().join("nested")).unwrap();
    std::fs::write(root.path().join("nested/train.bin"), b"training bytes").unwrap();
    std::fs::write(root.path().join("empty"), []).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha, bytes, files) = pack_data(&directory, &mut file).unwrap();
    file.rewind().unwrap();
    let definition = inspect_data_stream(&mut file, &sha, bytes).unwrap();
    assert_eq!(definition.files, files);
    file.rewind().unwrap();
    verify_data_stream(&mut file, &definition).unwrap();
    file.rewind().unwrap();
    assert!(inspect_data_stream(&mut file, &"0".repeat(64), bytes).is_err());
    file.rewind().unwrap();
    assert!(inspect_data_stream(&mut file, &sha, bytes - 1).is_err());
    file.rewind().unwrap();
    assert!(inspect_data_stream(&mut file, &sha, bytes + 1).is_err());
}
fn receipt(sha256: String, bytes: u64, files: Vec<FileReceipt>) -> artifacts::ArchiveReceipt {
    artifacts::ArchiveReceipt {
        project: "demo".into(),
        run_id: "train".into(),
        attempt_id: "attempt-001".into(),
        object_key: format!("demo/train/attempt-001/{sha256}.tar"),
        sha256,
        bytes,
        files,
    }
}
#[test]
fn streaming_roundtrip_verifies_every_file() {
    let root = tempfile::tempdir().unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    std::fs::create_dir(root.path().join("nested")).unwrap();
    std::fs::write(root.path().join("nested/weights.bin"), [0, 1, 2, 255]).unwrap();
    std::fs::write(root.path().join("empty.log"), []).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha, bytes, files, skipped) = pack(
        &directory,
        &mut file,
        &Policy {
            required_files: vec!["nested/weights.bin".into()],
        },
    )
    .unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(skipped, Skipped::default());
    let receipt = receipt(sha, bytes, files);
    let proof = verify(&mut file, &receipt).unwrap();
    artifacts::proof_matches(&receipt, &proof).unwrap();
    file.seek(SeekFrom::Start(600)).unwrap();
    file.write_all(&[42]).unwrap();
    assert!(verify(&mut file, &receipt).is_err());
}
/// The receipt alone places every member `pack` wrote, including after names that
/// need a GNU long-name entry and at the exact 100-byte boundary of the header.
#[test]
fn a_member_is_found_from_its_receipt_where_pack_wrote_it() {
    let root = tempfile::tempdir().unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    let fits = "a".repeat(92);
    let over = "b".repeat(93);
    let deep = format!("c/{}/{}", "d".repeat(150), "e".repeat(200));
    std::fs::write(root.path().join(&fits), [1u8; 700]).unwrap();
    std::fs::write(root.path().join(&over), [2u8; 512]).unwrap();
    std::fs::create_dir_all(root.path().join(&deep).parent().unwrap()).unwrap();
    std::fs::write(root.path().join(&deep), b"deep").unwrap();
    std::fs::write(root.path().join("empty.log"), []).unwrap();
    let metrics = b"{\"step\":1,\"loss\":2.5}\n{\"step\":2,\"loss\":2.25}\n";
    std::fs::write(root.path().join("metrics.jsonl"), metrics).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (_, bytes, files, _) = pack(&directory, &mut file, &Policy::default()).unwrap();
    let mut tar = Vec::new();
    file.rewind().unwrap();
    file.read_to_end(&mut tar).unwrap();
    assert_eq!(tar.len() as u64, bytes);
    for record in &files {
        let mut offset = result_member_offset(&files, &record.path).unwrap() as usize;
        let name = format!("outputs/{}", record.path);
        if name.len() > 100 {
            assert_eq!(tar[offset + 156], b'L', "{name}");
            offset += 512 + (name.len() + 1).div_ceil(512) * 512;
        } else {
            assert_eq!(
                tar[offset..offset + 512],
                result_member_header(&record.path, record.bytes).unwrap()
            );
        }
        let header = tar::Header::from_byte_slice(&tar[offset..offset + 512]);
        assert_eq!(header.size().unwrap(), record.bytes, "{name}");
        let content = &tar[offset + 512..offset + 512 + record.bytes as usize];
        assert_eq!(format!("{:x}", Sha256::digest(content)), record.sha256);
    }
    let at = result_member_offset(&files, "metrics.jsonl").unwrap() as usize + 512;
    assert_eq!(&tar[at..at + metrics.len()], metrics);
    assert!(result_member_offset(&files, "absent.jsonl").is_none());
    assert!(result_member_header(&over, 512).is_err());
}
#[test]
fn a_checkpoints_directory_in_outputs_is_an_ordinary_result() {
    let root = tempfile::tempdir().unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    std::fs::create_dir(root.path().join("checkpoints")).unwrap();
    std::fs::write(root.path().join("checkpoints/state.pt"), b"kept").unwrap();
    std::fs::write(root.path().join("checkpoint.ready.json"), b"{}").unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha, bytes, files, _) = pack(&directory, &mut file, &Policy::default()).unwrap();
    let paths: Vec<_> = files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["checkpoint.ready.json", "checkpoints/state.pt"]);
    let receipt = receipt(sha, bytes, files);
    verify(&mut file, &receipt).unwrap();
    // Naming a path adds nothing: it only requires what the walk already found.
    let named = Policy {
        required_files: vec!["checkpoints/state.pt".into()],
    };
    assert_eq!(
        estimate(&directory, &named).unwrap(),
        estimate(&directory, &Policy::default()).unwrap()
    );
    let absent = Policy {
        required_files: vec!["checkpoints/absent.pt".into()],
    };
    assert!(pack(&directory, &mut tempfile::tempfile().unwrap(), &absent).is_err());
}
fn rows(skipped: &Skipped) -> Vec<(&str, SkipReason)> {
    skipped
        .paths
        .iter()
        .map(|row| (row.path.as_str(), row.reason))
        .collect()
}
#[test]
fn both_logs_are_verified_in_one_pass() {
    let root = tempfile::tempdir().unwrap();
    let names = ["stdout.log", "stderr.log"];
    for name in names {
        std::fs::write(root.path().join(name), name).unwrap();
    }
    let dir = Directory::open(root.path(), false).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha, bytes, files, _) = pack(&dir, &mut file, &Policy::default()).unwrap();
    let receipt = receipt(sha, bytes, files);
    file.rewind().unwrap();
    let logs = verified_logs(&mut file, &receipt, &names).unwrap();
    for name in names {
        assert_eq!(logs[name], name.as_bytes());
    }
    file.set_len(bytes - 1).unwrap();
    file.rewind().unwrap();
    assert!(verified_logs(&mut file, &receipt, &names).is_err());
}
#[test]
fn hidden_names_and_an_outputs_entry_leave_with_the_rest_and_verify() {
    let root = tempfile::tempdir().unwrap();
    for dir in [".hydra", "outputs/nested"] {
        std::fs::create_dir_all(root.path().join(dir)).unwrap();
    }
    for file in [
        ".hydra/config.yaml",
        ".env",
        "outputs/nested/final.pt",
        "metrics.jsonl",
    ] {
        std::fs::write(root.path().join(file), file.as_bytes()).unwrap();
    }
    let directory = Directory::open(root.path(), false).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha, bytes, files, skipped) = pack(
        &directory,
        &mut file,
        &Policy {
            required_files: vec![".hydra/config.yaml".into()],
        },
    )
    .unwrap();
    assert_eq!(skipped, Skipped::default());
    let paths: Vec<_> = files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            ".env",
            ".hydra/config.yaml",
            "metrics.jsonl",
            "outputs/nested/final.pt"
        ]
    );
    let receipt = receipt(sha, bytes, files);
    let proof = verify(&mut file, &receipt).unwrap();
    assert!(proof.files.contains_key("outputs/outputs/nested/final.pt"));
    file.rewind().unwrap();
    let mut copied = Vec::new();
    copy_result_file(&mut file, &receipt, "outputs/nested/final.pt", &mut copied).unwrap();
    assert_eq!(copied, b"outputs/nested/final.pt");
}
#[test]
fn links_special_files_and_unsupported_names_are_recorded_and_never_followed() {
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(outside.path().join("secret"), b"never archived").unwrap();
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("data")).unwrap();
    std::fs::write(root.path().join("data/kept.bin"), b"kept").unwrap();
    symlink(outside.path(), root.path().join("data/to-directory")).unwrap();
    symlink(outside.path().join("secret"), root.path().join("to-file")).unwrap();
    symlink("/absent", root.path().join("dangling")).unwrap();
    assert!(
        std::process::Command::new("mkfifo")
            .arg(root.path().join("pipe"))
            .status()
            .unwrap()
            .success()
    );
    std::fs::write(root.path().join("line\nbreak"), b"x").unwrap();
    std::fs::write(root.path().join("back\\slash"), b"x").unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha, size, files, skipped) = pack(&directory, &mut file, &Policy::default()).unwrap();
    let paths: Vec<_> = files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["data/kept.bin"]);
    assert_eq!(
        rows(&skipped),
        [
            ("back\\slash", SkipReason::UnsupportedPath),
            ("dangling", SkipReason::SymbolicLink),
            ("data/to-directory", SkipReason::SymbolicLink),
            ("line\\nbreak", SkipReason::UnsupportedPath),
            ("pipe", SkipReason::SpecialFile),
            ("to-file", SkipReason::SymbolicLink),
        ]
    );
    assert_eq!(skipped.unlisted, 0);
    verify(&mut file, &receipt(sha, size, files)).unwrap();
    // The size check covers only what is actually packed.
    assert_eq!(
        estimate(&directory, &Policy::default()).unwrap(),
        16 * 1024 * 1024 + 4 + 8192
    );
    // The same tree yields the same archive and the same list.
    let again = pack(
        &directory,
        &mut tempfile::tempfile().unwrap(),
        &Policy::default(),
    )
    .unwrap();
    assert_eq!(again.3, skipped);
}
#[test]
fn a_name_that_is_not_utf8_is_recorded_when_the_filesystem_holds_one() {
    use std::os::unix::ffi::OsStrExt;
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("kept"), b"x").unwrap();
    // Some filesystems refuse this name; then there is nothing to walk past.
    if std::fs::write(root.path().join(OsStr::from_bytes(b"odd-\xff")), b"x").is_err() {
        return;
    }
    let directory = Directory::open(root.path(), false).unwrap();
    let (_, _, files, skipped) = pack(
        &directory,
        &mut tempfile::tempfile().unwrap(),
        &Policy::default(),
    )
    .unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(
        rows(&skipped),
        [("odd-\u{fffd}", SkipReason::UnsupportedPath)]
    );
}
#[test]
fn a_required_link_or_special_file_is_a_missing_file_and_fails() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("real"), b"x").unwrap();
    symlink("real", root.path().join("weights.bin")).unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    let policy = Policy {
        required_files: vec!["weights.bin".into()],
    };
    assert!(pack(&directory, &mut tempfile::tempfile().unwrap(), &policy).is_err());
    assert!(estimate(&directory, &Policy::default()).is_ok());
}
#[test]
fn an_output_directory_with_nothing_to_archive_still_leaves_its_skip_list() {
    let root = tempfile::tempdir().unwrap();
    symlink("/absent", root.path().join("link")).unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    let (sha, bytes, files, skipped) = pack(&directory, &mut file, &Policy::default()).unwrap();
    assert!(files.is_empty());
    assert_eq!(rows(&skipped), [("link", SkipReason::SymbolicLink)]);
    let receipt = receipt(sha, bytes, files);
    let proof = verify(&mut file, &receipt).unwrap();
    artifacts::proof_matches(&receipt, &proof).unwrap();
    file.rewind().unwrap();
    verify_stream(&mut file, &receipt).unwrap();
}
#[test]
fn a_failed_read_fails_the_archive_instead_of_losing_the_directory_silently() {
    use std::os::unix::fs::PermissionsExt;
    if crate::directory::effective_uid() == 0 {
        // Root opens a mode 000 directory, so there is no failed read to observe.
        return;
    }
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("kept"), b"x").unwrap();
    let locked = root.path().join("locked");
    std::fs::create_dir(&locked).unwrap();
    std::fs::write(locked.join("weights.bin"), b"x").unwrap();
    let mode = |bits| std::fs::Permissions::from_mode(bits);
    std::fs::set_permissions(&locked, mode(0o000)).unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    let error = pack(
        &directory,
        &mut tempfile::tempfile().unwrap(),
        &Policy::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    assert!(estimate(&directory, &Policy::default()).is_err());
    std::fs::set_permissions(&locked, mode(0o700)).unwrap();
}
#[test]
fn past_the_file_limit_the_skip_list_names_what_is_missing_and_a_required_file_still_leaves() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("a")).unwrap();
    for n in 0..artifacts::MAX_FILES {
        std::fs::write(root.path().join(format!("a/{n:05}")), []).unwrap();
    }
    std::fs::write(root.path().join("b-not-required"), b"x").unwrap();
    std::fs::create_dir(root.path().join("c")).unwrap();
    std::fs::write(root.path().join("c/under-a-skipped-directory"), b"x").unwrap();
    std::fs::write(root.path().join("weights.bin"), b"weights").unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    let policy = Policy {
        required_files: vec!["weights.bin".into(), "c/under-a-skipped-directory".into()],
    };
    let (sha, bytes, files, skipped) =
        pack(&directory, &mut tempfile::tempfile().unwrap(), &policy).unwrap();
    // The directory `a` itself takes one of the entries the two required files left.
    assert_eq!(files.len(), artifacts::MAX_FILES - 1);
    for path in ["weights.bin", "c/under-a-skipped-directory"] {
        assert!(files.iter().any(|f| f.path == path), "{path}");
    }
    assert!(!files.iter().any(|f| f.path == "b-not-required"));
    assert_eq!(
        rows(&skipped),
        [
            ("a/19997", SkipReason::FileLimit),
            ("a/19998", SkipReason::FileLimit),
            ("a/19999", SkipReason::FileLimit),
            ("b-not-required", SkipReason::FileLimit),
            ("c", SkipReason::FileLimit),
        ]
    );
    artifacts::validate_receipt(&receipt(sha, bytes, files)).unwrap();
}
#[test]
fn one_directory_past_the_limit_is_read_in_sort_order_and_counted() {
    let root = tempfile::tempdir().unwrap();
    for n in 0..artifacts::MAX_FILES + 3 {
        std::fs::write(root.path().join(format!("{n:05}")), []).unwrap();
    }
    let directory = Directory::open(root.path(), false).unwrap();
    let (files, skipped) = selected_results(&directory, &Policy::default()).unwrap();
    assert_eq!(files.len(), artifacts::MAX_FILES);
    assert_eq!(files.last().unwrap(), "19999");
    assert_eq!(rows(&skipped), [(".", SkipReason::FileLimit)]);
    assert_eq!(skipped.unlisted, 3);
}
#[test]
fn long_paths_stop_at_what_a_saved_state_can_hold() {
    let root = tempfile::tempdir().unwrap();
    let name = "n".repeat(240);
    let count = 8000;
    for n in 0..count {
        std::fs::write(root.path().join(format!("{name}{n:05}")), []).unwrap();
    }
    let directory = Directory::open(root.path(), false).unwrap();
    let (files, skipped) = selected_results(&directory, &Policy::default()).unwrap();
    assert!(files.len() < count && !skipped.paths.is_empty());
    assert_eq!(
        files.len() + skipped.paths.len() + skipped.unlisted as usize,
        count
    );
    // A receipt and a proof of these files fit the 8 MiB read limit on a saved State.
    let rows: Vec<_> = files
        .into_iter()
        .map(|path| FileReceipt {
            path,
            bytes: u64::MAX,
            sha256: "0".repeat(64),
        })
        .collect();
    let saved = serde_json::to_vec(&serde_json::json!({
        "receipt": rows,
        "proof": rows.iter().map(|f| (format!("outputs/{}", f.path), f)).collect::<Vec<_>>(),
        "skipped": skipped,
    }))
    .unwrap();
    assert!(saved.len() < 8 * 1024 * 1024, "{}", saved.len());
}
#[test]
fn missing_required_files_and_changed_hashes_fail() {
    let root = tempfile::tempdir().unwrap();
    let directory = Directory::open(root.path(), false).unwrap();
    std::fs::write(root.path().join("metrics.jsonl"), b"{}\n").unwrap();
    let mut file = tempfile::tempfile().unwrap();
    assert!(
        pack(
            &directory,
            &mut file,
            &Policy {
                required_files: vec!["weights.bin".into()]
            }
        )
        .is_err()
    );
    let mut file = tempfile::tempfile().unwrap();
    let (sha, bytes, files, _) = pack(&directory, &mut file, &Policy::default()).unwrap();
    let mut wrong = receipt(sha, bytes, files);
    wrong.files[0].sha256 = "0".repeat(64);
    assert!(verify(&mut file, &wrong).is_err());
}

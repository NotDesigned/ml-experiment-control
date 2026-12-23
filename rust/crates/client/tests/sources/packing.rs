//! Which files a source archive holds.
use super::*;

#[cfg(unix)]
#[test]
fn packs_deterministic_regular_files_and_preserves_only_executable_intent() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    std::fs::create_dir(temp.path().join("nested")).unwrap();
    std::fs::create_dir(temp.path().join("empty")).unwrap();
    std::fs::write(
        temp.path().join("nested/train.py"),
        "print('not executed')\n",
    )
    .unwrap();
    std::fs::write(temp.path().join("run.sh"), "#!/bin/sh\nexit 99\n").unwrap();
    std::fs::set_permissions(
        temp.path().join("run.sh"),
        std::fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    for skip in [".git", ".venv", "__pycache__"] {
        std::fs::create_dir(temp.path().join(skip)).unwrap();
        std::fs::write(temp.path().join(skip).join(".env"), "not uploaded").unwrap();
    }
    let archive = sources::pack_directory(temp.path()).unwrap();
    let repeated = sources::pack_directory(temp.path()).unwrap();
    assert_eq!(archive.sha256, repeated.sha256);
    assert_eq!(archive.bytes, repeated.bytes);
    let decoder = flate2::read::GzDecoder::new(archive.file);
    let mut archive = tar::Archive::new(decoder);
    let mut entries = Vec::new();
    for entry in archive.entries().unwrap() {
        let mut entry = entry.unwrap();
        let path = entry.path().unwrap().to_string_lossy().into_owned();
        assert!(entry.header().entry_type().is_file());
        assert_eq!(entry.header().uid().unwrap(), 0);
        assert_eq!(entry.header().gid().unwrap(), 0);
        assert_eq!(entry.header().mtime().unwrap(), 0);
        assert_eq!(
            entry.header().mode().unwrap(),
            if path == "run.sh" { 0o500 } else { 0o400 }
        );
        let mut text = String::new();
        entry.read_to_string(&mut text).unwrap();
        entries.push((path, text));
    }
    assert_eq!(
        entries,
        vec![
            ("nested/train.py".into(), "print('not executed')\n".into()),
            ("run.sh".into(), "#!/bin/sh\nexit 99\n".into())
        ]
    );
    assert!(!temp.path().join("executed").exists());
}

#[cfg(unix)]
#[test]
fn source_filename_choices_are_allowed_but_aliases_and_size_limits_remain() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    for case in [
        "secret",
        "symlink",
        "hardlink",
        "fifo",
        "writable",
        "nested-secret",
        "empty",
        "expanded",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("private"), "DO_NOT_LEAK_VALUE").unwrap();
        match case {
            "secret" => {
                std::fs::write(temp.path().join(".env.testing"), "DO_NOT_LEAK_VALUE").unwrap()
            }
            "symlink" => symlink(
                outside.path().join("private"),
                temp.path().join("linked.py"),
            )
            .unwrap(),
            "hardlink" => std::fs::hard_link(
                outside.path().join("private"),
                temp.path().join("linked.py"),
            )
            .unwrap(),
            "fifo" => {
                assert!(
                    std::process::Command::new("mkfifo")
                        .arg(temp.path().join("fifo"))
                        .status()
                        .unwrap()
                        .success()
                );
            }
            "writable" => {
                std::fs::write(temp.path().join("train.py"), "data").unwrap();
                std::fs::set_permissions(
                    temp.path().join("train.py"),
                    std::fs::Permissions::from_mode(0o666),
                )
                .unwrap();
            }
            "nested-secret" => {
                std::fs::create_dir(temp.path().join("nested")).unwrap();
                std::fs::write(
                    temp.path().join("nested/credentials.json"),
                    "DO_NOT_LEAK_VALUE",
                )
                .unwrap();
            }
            "empty" => {}
            "expanded" => {
                File::create(temp.path().join("large.bin"))
                    .unwrap()
                    .set_len(ml_exp_core::sources::Policy::default().max_source_bytes + 1)
                    .unwrap();
            }
            _ => unreachable!(),
        }
        // A hard link or a group-writable file in the user's own tree packs as
        // ordinary hashed content, with its mode normalized in the archive.
        if matches!(case, "secret" | "nested-secret" | "hardlink" | "writable") {
            assert!(sources::pack_directory(temp.path()).is_ok(), "{case}");
            continue;
        }
        let error = sources::pack_directory(temp.path()).err().expect(case);
        assert!(!error.to_string().contains("DO_NOT_LEAK_VALUE"));
    }
    let temp = tempfile::tempdir().unwrap();
    let real = temp.path().join("real");
    std::fs::create_dir(&real).unwrap();
    std::fs::write(real.join("train.py"), "data").unwrap();
    symlink(&real, temp.path().join("alias")).unwrap();
    assert!(sources::pack_directory(&temp.path().join("alias")).is_err());
    let huge = tempfile::tempfile().unwrap();
    huge.set_len(ml_exp_core::sources::Policy::default().max_archive_bytes + 1)
        .unwrap();
    assert!(sources::inspect_archive(huge).is_err());
}

#[test]
fn prepared_archive_hashes_from_zero_and_restores_stream_position() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"abcdef").unwrap();
    file.seek(SeekFrom::Start(3)).unwrap();
    let mut prepared = sources::inspect_archive(file).unwrap();
    assert_eq!(prepared.bytes, 6);
    assert_eq!(prepared.sha256, format!("{:x}", Sha256::digest(b"abcdef")));
    assert_eq!(prepared.file.stream_position().unwrap(), 0);
    assert!(sources::inspect_archive(tempfile::tempfile().unwrap()).is_err());
}

pub(super) fn git(directory: &std::path::Path, arguments: &[&str]) {
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(directory)
        .args(arguments)
        .status()
        .unwrap();
    assert!(status.success());
}

pub(super) fn members(archive: sources::PreparedArchive) -> Vec<String> {
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(archive.file));
    let mut names: Vec<String> = archive
        .entries()
        .unwrap()
        .map(|entry| entry.unwrap().path().unwrap().display().to_string())
        .collect();
    names.sort();
    names
}

#[test]
fn a_git_repository_packs_what_git_would_keep() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    git(root, &["init", "-q"]);
    std::fs::write(root.join(".gitignore"), "data/\n*.log\n").unwrap();
    std::fs::write(root.join("train.py"), "tracked").unwrap();
    std::fs::write(root.join("notes.txt"), "untracked").unwrap();
    std::fs::create_dir_all(root.join("sub")).unwrap();
    std::fs::write(root.join("sub/keep.py"), "kept").unwrap();
    std::fs::write(root.join("sub/skip.log"), "ignored").unwrap();
    std::fs::create_dir_all(root.join("data")).unwrap();
    File::create(root.join("data/large.bin"))
        .unwrap()
        .set_len(ml_exp_core::sources::Policy::default().max_source_bytes + 1)
        .unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("nowhere", root.join("data/link")).unwrap();
    git(root, &["add", "train.py"]);
    let first = sources::pack_directory(root).unwrap();
    let sha256 = first.sha256.clone();
    assert_eq!(
        members(first),
        [".gitignore", "notes.txt", "sub/keep.py", "train.py"]
    );
    std::fs::write(root.join("sub/skip.log"), "ignored and changed").unwrap();
    assert_eq!(sources::pack_directory(root).unwrap().sha256, sha256);
    std::fs::write(root.join("notes.txt"), "changed").unwrap();
    assert_ne!(sources::pack_directory(root).unwrap().sha256, sha256);
}

#[test]
fn a_subdirectory_of_a_repository_packs_only_itself() {
    let temp = tempfile::tempdir().unwrap();
    git(temp.path(), &["init", "-q"]);
    std::fs::write(temp.path().join("outside.py"), "other").unwrap();
    let inner = temp.path().join("project");
    std::fs::create_dir(&inner).unwrap();
    std::fs::write(inner.join("train.py"), "inside").unwrap();
    assert_eq!(
        members(sources::pack_directory(&inner).unwrap()),
        ["train.py"]
    );
}

#[test]
fn a_refusal_names_the_file_and_how_to_leave_it_out() {
    let temp = tempfile::tempdir().unwrap();
    File::create(temp.path().join("large.bin"))
        .unwrap()
        .set_len(ml_exp_core::sources::Policy::default().max_source_bytes + 1)
        .unwrap();
    let text = sources::pack_directory(temp.path())
        .err()
        .unwrap()
        .to_string();
    assert!(
        text.contains("large.bin") && text.contains(".gitignore"),
        "{text}"
    );
}

#[cfg(unix)]
#[test]
fn a_kept_symlink_is_named_rather_than_failing_the_whole_directory_silently() {
    let temp = tempfile::tempdir().unwrap();
    git(temp.path(), &["init", "-q"]);
    std::fs::write(temp.path().join("train.py"), "code").unwrap();
    std::os::unix::fs::symlink("train.py", temp.path().join("latest")).unwrap();
    let text = sources::pack_directory(temp.path())
        .err()
        .unwrap()
        .to_string();
    assert!(
        text.contains("latest") && text.contains("symlink"),
        "{text}"
    );
}

#[test]
fn a_nested_repository_is_kept_by_its_own_rules() {
    let temp = tempfile::tempdir().unwrap();
    git(temp.path(), &["init", "-q"]);
    std::fs::write(temp.path().join("train.py"), "code").unwrap();
    let nested = temp.path().join("vendor");
    std::fs::create_dir(&nested).unwrap();
    git(&nested, &["init", "-q"]);
    std::fs::write(nested.join("lib.py"), "dependency").unwrap();
    std::fs::write(nested.join(".gitignore"), "secret.env\n").unwrap();
    std::fs::write(nested.join("secret.env"), "SECRET").unwrap();
    assert_eq!(
        members(sources::pack_directory(temp.path()).unwrap()),
        ["train.py", "vendor/.gitignore", "vendor/lib.py"]
    );
}

#[test]
fn a_repository_git_cannot_read_uploads_nothing() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join(".git"), "not a repository").unwrap();
    std::fs::write(temp.path().join(".env"), "SECRET").unwrap();
    std::fs::write(temp.path().join("train.py"), "code").unwrap();
    let text = sources::pack_directory(temp.path())
        .err()
        .unwrap()
        .to_string();
    assert!(text.contains("git could not list"), "{text}");
}

#[test]
fn the_content_digest_ignores_how_the_archive_is_compressed_but_not_what_is_in_it() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("train.py"), "code").unwrap();
    let first = sources::pack_directory(temp.path()).unwrap();
    assert_ne!(first.content_sha256, first.sha256);
    assert_eq!(
        sources::pack_directory(temp.path()).unwrap().content_sha256,
        first.content_sha256
    );
    std::fs::write(temp.path().join("train.py"), "changed").unwrap();
    assert_ne!(
        sources::pack_directory(temp.path()).unwrap().content_sha256,
        first.content_sha256
    );
}

#[test]
fn a_download_of_results_is_not_part_of_the_source() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("train.py"), "code").unwrap();
    let first = sources::pack_directory(temp.path()).unwrap();
    assert_eq!(first.paths, ["train.py"]);
    let sha256 = first.sha256.clone();
    std::fs::write(
        temp.path()
            .join(format!("run-1{}", sources::RESULTS_SUFFIX)),
        "results",
    )
    .unwrap();
    assert_eq!(sources::pack_directory(temp.path()).unwrap().sha256, sha256);
}

#[cfg(unix)]
#[test]
fn a_symlink_back_into_the_repository_is_refused_rather_than_walked() {
    let temp = tempfile::tempdir().unwrap();
    git(temp.path(), &["init", "-q"]);
    std::fs::write(temp.path().join("train.py"), "code").unwrap();
    std::os::unix::fs::symlink(".", temp.path().join("up")).unwrap();
    let text = sources::pack_directory(temp.path())
        .err()
        .unwrap()
        .to_string();
    assert!(text.contains("up") && text.contains("symlink"), "{text}");
}

#[test]
fn an_ignored_directory_is_refused_for_what_it_is() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    git(root, &["init", "-q"]);
    std::fs::write(root.join(".gitignore"), "outputs/\n").unwrap();
    let inside = root.join("outputs/job");
    std::fs::create_dir_all(&inside).unwrap();
    std::fs::write(inside.join("train.py"), "print(1)\n").unwrap();
    let text = sources::pack_directory(&inside).err().unwrap().to_string();
    assert!(text.contains(".gitignore"), "{text}");
    assert!(!text.contains("stable regular directory"), "{text}");
}

#[test]
fn downloaded_training_trees_do_not_change_source_identity() {
    use std::fs;
    let root = tempfile::tempdir().unwrap();
    let src = root.path();
    fs::create_dir(src.join("scratch")).unwrap();
    fs::write(src.join("scratch/train.py"), "pass").unwrap();
    fs::write(src.join("figure.png"), "ref").unwrap();
    let first = sources::pack_directory(src).unwrap();
    for name in [
        "scratch/trial",
        "research/r-gdn/artifacts/model/attempt/outputs",
    ] {
        let path = src.join(name);
        fs::create_dir_all(path.join("training")).unwrap();
        for file in [
            "metrics.jsonl",
            "training/metrics.jsonl",
            "stdout.log",
            "stderr.log",
            "summary.json",
            "chart.png",
        ] {
            fs::write(path.join(file), "training").unwrap();
        }
    }
    fs::write(src.join("metrics.jsonl"), "stream").unwrap();
    let second = sources::pack_directory(src).unwrap();
    assert_eq!(first.sha256, second.sha256);
    assert_eq!(second.paths, ["figure.png", "scratch/train.py"]);
    fs::write(src.join(".mlexpignore"), "!metrics.jsonl\n").unwrap();
    assert!(
        sources::pack_directory(src)
            .unwrap()
            .paths
            .contains(&"metrics.jsonl".into())
    );
}

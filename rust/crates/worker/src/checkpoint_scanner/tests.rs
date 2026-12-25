use super::*;
use crate::cloud_exchange::Marker;
use std::os::unix::fs::PermissionsExt;

#[test]
fn glob_matches_wildcards_and_double_star() {
    assert!(glob_matches(
        "work/train/checkpoints/step_*.pt",
        "work/train/checkpoints/step_0010000.pt"
    ));
    assert!(!glob_matches(
        "work/train/checkpoints/step_*.pt",
        "work/train/checkpoints/latest.txt"
    ));
    assert!(glob_matches("**/step_*.pt", "a/b/c/step_100.pt"));
    assert!(glob_matches("**/step_*.pt", "step_100.pt"));
    assert!(glob_matches("ckpt_?.bin", "ckpt_1.bin"));
    assert!(!glob_matches("ckpt_?.bin", "ckpt_12.bin"));
}

#[test]
fn infers_step_from_common_checkpoint_names() {
    for (glob, path, step) in [
        (
            "work/train/checkpoints/step_*.pt",
            "work/train/checkpoints/step_0010000.pt",
            Some(10000),
        ),
        ("work/*", "work/ckpt_step-500.safetensors", Some(500)),
        ("work/*.pt", "work/model_0008000.pt", Some(8000)),
        ("work/*.pt", "work/final.pt", None),
        // The directory names it, when the glob finds one file in each.
        (
            "checkpoints/*/model.pt",
            "checkpoints/step-42/model.pt",
            Some(42),
        ),
        (
            "work/checkpoint-*/model.safetensors",
            "work/checkpoint-500/model.safetensors",
            Some(500),
        ),
        (
            "work/iter_*/rank_00/model.pt",
            "work/iter_0001000/rank_00/model.pt",
            Some(1000),
        ),
        (
            "work/*/model_*.pt",
            "work/step-42/model_0008000.pt",
            Some(8000),
        ),
        ("work/step_*/*.pt", "work/step_100/optim.pt", None),
        (
            "work/*/step_*/model.pt",
            "work/fold/step_100/model.pt",
            None,
        ),
        ("**/model.pt", "work/step_100/model.pt", None),
        ("work/step_5/*/model.pt", "work/step_5/a/model.pt", None),
        // A number that does not say what it counts is not a step.
        ("work/*/last.pt", "work/seed42/last.pt", None),
        ("work/*/last.pt", "work/0/last.pt", None),
    ] {
        assert!(glob_matches(glob, path), "{glob} {path}");
        assert_eq!(step_of(glob, path), step, "{glob} {path}");
    }
}

#[test]
fn sidecar_discovers_checkpoint_stages_companions_and_survives_companion_mutation() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let ckpt_dir = temp.path().join("work/train/checkpoints");
    fs::create_dir_all(&ckpt_dir).unwrap();
    fs::write(ckpt_dir.join("step_0001000.pt"), b"weights-1000").unwrap();
    fs::write(ckpt_dir.join("step_0002000.pt.tmp"), b"in-progress").unwrap();
    fs::write(ckpt_dir.join("latest.txt"), b"step_0001000.pt\n").unwrap();
    fs::write(temp.path().join("work/train/config.yaml"), b"lr: 3e-4\n").unwrap();
    fs::write(
        temp.path().join("work/train/metrics.jsonl"),
        b"{\"step\":1000,\"loss\":2.9}\n",
    )
    .unwrap();

    let mut scanner = Scanner::new(Duration::ZERO);
    assert!(scanner.poll(temp.path(), Some("work/train/checkpoints/step_*.pt"), false));
    let ready_bytes = fs::read(temp.path().join("checkpoint.ready.json")).unwrap();
    let ready: serde_json::Value = serde_json::from_slice(&ready_bytes).unwrap();
    let manifest = checkpoints::manifest(&ready).unwrap();
    assert_eq!(manifest.step, 1000);
    assert!(!manifest.is_legacy());
    let paths: Vec<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "work/train/checkpoints/latest.txt",
            "work/train/checkpoints/step_0001000.pt",
            "work/train/config.yaml",
            "work/train/metrics.jsonl",
        ]
    );

    // Training continues appending metrics.jsonl and overwriting latest.txt!
    // Staged snapshots ensure `ml_exp_io::checkpoints::verify` STILL passes!
    fs::write(ckpt_dir.join("latest.txt"), b"step_0002000.pt\n").unwrap();
    fs::write(
        temp.path().join("work/train/metrics.jsonl"),
        b"{\"step\":1000,\"loss\":2.9}\n{\"step\":1010,\"loss\":2.8}\n",
    )
    .unwrap();
    let state_root = Directory::open(temp.path(), false).unwrap();
    ml_exp_io::checkpoints::verify(&state_root, &manifest, true).unwrap();

    // Training files remain writable (never chmod 0400/0500 in place).
    assert_ne!(
        fs::metadata(&ckpt_dir).unwrap().permissions().mode() & 0o200,
        0
    );
    // Polling again with no new file does not republish.
    assert!(!scanner.poll(temp.path(), Some("work/train/checkpoints/step_*.pt"), false));
}

/// The last scan starts without memory. It must name the registered step as it was, and
/// leave the snapshot that the upload still needs.
#[test]
fn a_new_scan_after_the_metrics_grew_finds_the_same_checkpoint() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let work = temp.path().join("work");
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join("step_7.pt"), b"weights").unwrap();
    fs::write(work.join("metrics.jsonl"), b"{}\n").unwrap();
    let scan = || {
        assert!(Scanner::new(Duration::ZERO).poll(temp.path(), Some("work/step_*.pt"), true));
        fs::read(temp.path().join("checkpoint.ready.json")).unwrap()
    };
    let first = scan();
    fs::write(work.join("metrics.jsonl"), b"{}\n{}\n{}\n").unwrap();
    assert_eq!(scan(), first);
    fs::write(work.join("step_7.pt"), b"other weights").unwrap();
    assert_ne!(scan(), first);
}

#[test]
fn async_queue_registers_checkpoint_off_thread() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let ckpt_dir = temp.path().join("work/train/checkpoints");
    fs::create_dir_all(&ckpt_dir).unwrap();
    fs::write(ckpt_dir.join("step_0005000.pt"), b"weights-5000").unwrap();
    fs::write(ckpt_dir.join("latest.txt"), b"step_0005000.pt\n").unwrap();

    enqueue_async(
        temp.path(),
        &RegisterRequest {
            step: 5000,
            paths: vec!["work/train/checkpoints/step_0005000.pt".into()],
            include_companions: true,
        },
    )
    .unwrap();

    let mut scanner = Scanner::new(Duration::ZERO);
    assert!(scanner.poll(temp.path(), None, false));
    let ready: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.path().join("checkpoint.ready.json")).unwrap())
            .unwrap();
    let manifest = checkpoints::manifest(&ready).unwrap();
    assert_eq!(manifest.step, 5000);
    assert_eq!(manifest.files.len(), 2);
}

fn marked_step(state_dir: &Path) -> u64 {
    let ready = fs::read(state_dir.join("checkpoint.ready.json")).unwrap();
    let ready: serde_json::Value = serde_json::from_slice(&ready).unwrap();
    checkpoints::manifest(&ready).unwrap().step
}

#[test]
fn every_queued_request_gets_the_marker_after_the_last_one_was_sent() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir(temp.path().join("work")).unwrap();
    for step in [1, 2] {
        let path = format!("work/step_{step}.pt");
        fs::write(temp.path().join(&path), b"weights").unwrap();
        let request = RegisterRequest {
            step,
            paths: vec![path],
            include_companions: false,
        };
        enqueue_async(temp.path(), &request).unwrap();
    }
    let mut scanner = Scanner::new(Duration::ZERO);
    assert!(scanner.poll(temp.path(), None, false));
    assert_eq!(marked_step(temp.path()), 1);
    assert!(!scanner.free(|| Marker::Unsent));
    assert!(scanner.free(|| Marker::Sent));
    assert!(scanner.poll(temp.path(), None, false));
    assert_eq!(marked_step(temp.path()), 2);
    assert!(scanner.free(|| Marker::Sent));
    assert!(!scanner.poll(temp.path(), None, false));
}

#[test]
fn names_without_a_step_are_numbered_from_the_oldest_file() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir(temp.path().join("work")).unwrap();
    for (name, age) in [("b.pt", 60), ("a.pt", 0)] {
        let file = File::create(temp.path().join("work").join(name)).unwrap();
        (&file).write_all(name.as_bytes()).unwrap();
        file.set_modified(SystemTime::now() - Duration::from_secs(age))
            .unwrap();
    }
    let mut scanner = Scanner::new(Duration::ZERO);
    for (step, name) in [(1, "b.pt"), (2, "a.pt")] {
        assert!(scanner.poll(temp.path(), Some("work/*.pt"), true));
        assert_eq!(marked_step(temp.path()), step);
        let ready = fs::read_to_string(temp.path().join("checkpoint.ready.json")).unwrap();
        assert!(ready.contains(name), "{ready}");
        assert!(scanner.free(|| Marker::Sent));
    }
    assert!(!scanner.poll(temp.path(), Some("work/*.pt"), true));
}

/// Both used to be copied. With the step of their directory only one of them could be.
#[test]
fn two_files_of_one_step_directory_are_two_checkpoints() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir_all(temp.path().join("work/step_100")).unwrap();
    for name in ["model.pt", "optim.pt"] {
        fs::write(temp.path().join("work/step_100").join(name), name).unwrap();
    }
    let mut scanner = Scanner::new(Duration::ZERO);
    for step in [1, 2] {
        assert!(scanner.poll(temp.path(), Some("work/step_*/*.pt"), true));
        assert_eq!(marked_step(temp.path()), step);
        assert!(scanner.free(|| Marker::Sent));
    }
    assert!(!scanner.poll(temp.path(), Some("work/step_*/*.pt"), true));
}

/// Without its index such a checkpoint looks whole and cannot be loaded.
#[test]
fn a_directory_with_a_hidden_file_is_left_out_and_named() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    for step in [1, 2] {
        let directory = temp.path().join(format!("work/step_{step}"));
        fs::create_dir_all(&directory).unwrap();
        fs::write(directory.join("__0_0.distcp"), b"weights").unwrap();
    }
    let hidden = temp.path().join("work/step_2/.metadata");
    fs::write(&hidden, b"index").unwrap();
    let note = temp.path().join(UNREGISTERED);
    let mut scanner = Scanner::new(Duration::ZERO);
    assert!(scanner.poll(temp.path(), Some("work/step_*"), false));
    assert_eq!(marked_step(temp.path()), 1);
    let text = fs::read_to_string(&note).unwrap();
    assert!(text.contains("work/step_2/.metadata"), "{text}");
    // An unfinished file is no part of the checkpoint.
    fs::rename(&hidden, hidden.with_file_name(".metadata.tmp")).unwrap();
    assert!(scanner.free(|| Marker::Sent));
    assert!(scanner.poll(temp.path(), Some("work/step_*"), false));
    assert_eq!(marked_step(temp.path()), 2);
    assert!(!note.exists());
}

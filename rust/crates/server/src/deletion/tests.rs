use super::*;
use ml_exp_io::create_private_dir;
use std::fs;

#[test]
fn deletion_is_permanent_idempotent_and_cannot_upgrade_shared_guard() {
    let temp = tempfile::tempdir().unwrap();
    let fence = RunFence::new(temp.path());
    let read = fence.guard("p", "r").unwrap();
    assert!(matches!(
        fence.mark("p", "r", &Map::new(), "first"),
        Err(Error::Busy)
    ));
    assert!(matches!(
        read.mark("p", "r", &Map::new(), "first"),
        Err(Error::ExclusiveRequired)
    ));
    drop(read);
    let value = fence.mark("p", "r", &Map::new(), "first").unwrap();
    assert_eq!(
        value,
        json!({"project":"p","run_id":"r","status":"DELETED","deleted_at":"first"})
    );
    assert_eq!(value, fence.mark("p", "r", &Map::new(), "second").unwrap());
    assert!(matches!(fence.guard("p", "r"), Err(Error::Deleted)));
    assert!(fence.guard("p", "other").is_ok());
}

#[test]
fn unsafe_ids_do_not_construct_paths_and_companion_ids_are_fenced() {
    let temp = tempfile::tempdir().unwrap();
    let fence = RunFence::new(temp.path());
    for id in ["../x", "x/y", "", ".dot", "a\n", "模型"] {
        assert!(fence.path("p", id).is_err());
        assert!(!fence.is_deleted("p", id).unwrap());
        assert!(fence.observation_guard("p", id).is_ok());
    }
    let companion = format!("{}--preparation", "x".repeat(128));
    assert!(fence.path("p", &companion).is_ok());
    fence.mark("p", &companion, &Map::new(), "now").unwrap();
    assert!(fence.is_deleted("p", &companion).unwrap());
}

#[test]
fn damaged_tombstone_remains_fenced_without_being_rewritten() {
    let temp = tempfile::tempdir().unwrap();
    let fence = RunFence::new(temp.path());
    let path = fence.path("p", "r").unwrap();
    create_private_dir(path.parent().unwrap()).unwrap();
    fs::write(&path, b"bad JSON").unwrap();
    assert!(matches!(fence.guard("p", "r"), Err(Error::Deleted)));
    assert_eq!(fence.mark("p", "r", &Map::new(), "now").unwrap(), json!({}));
    assert_eq!(fs::read(path).unwrap(), b"bad JSON");
}

#[cfg(unix)]
#[test]
fn symlink_and_fifo_cannot_be_followed_or_block_the_lock() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let fence = RunFence::new(temp.path());
    let path = fence.path("p", "r").unwrap();
    create_private_dir(path.parent().unwrap()).unwrap();
    symlink(temp.path().join("absent"), &path).unwrap();
    assert!(fence.is_deleted("p", "r").unwrap());
    assert_eq!(fence.mark("p", "r", &Map::new(), "now").unwrap(), json!({}));
    let lock = temp.path().join(".run-deletion.lock");
    fs::remove_file(&lock).unwrap();
    let status = std::process::Command::new("mkfifo")
        .arg(&lock)
        .status()
        .unwrap();
    assert!(status.success());
    assert!(fence.shared().is_err());
}

#[test]
fn cross_process_guards_use_the_same_exclusive_lock() {
    const CHILD_ROOT: &str = "ML_EXPD_SYNTHETIC_FENCE_CHILD_ROOT";
    const CHILD_BUSY: &str = "ML_EXPD_SYNTHETIC_FENCE_EXPECT_BUSY";
    if let Some(root) = std::env::var_os(CHILD_ROOT) {
        let fence = RunFence::new(root);
        if std::env::var_os(CHILD_BUSY).is_some() {
            assert!(matches!(fence.exclusive(false), Err(Error::Busy)));
        } else {
            assert!(fence.exclusive(false).is_ok());
        }
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let fence = RunFence::new(temp.path());
    let guard = fence.shared().unwrap();
    let run = |busy| {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "deletion::tests::cross_process_guards_use_the_same_exclusive_lock",
                "--test-threads=1",
            ])
            .env(CHILD_ROOT, temp.path());
        if busy {
            command.env(CHILD_BUSY, "1");
        } else {
            command.env_remove(CHILD_BUSY);
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    run(true);
    drop(guard);
    run(false);
}

#[test]
fn intermediate_symlinks_never_receive_tombstones_or_lock_files() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let outside = temp.path().join("outside");
    fs::create_dir(&outside).unwrap();
    for suffix in ["root-link", "metadata-link", "project-link"] {
        let root = temp.path().join(suffix);
        if suffix == "root-link" {
            symlink(&outside, &root).unwrap();
        } else {
            fs::create_dir(&root).unwrap();
            if suffix == "metadata-link" {
                symlink(&outside, root.join("deleted-runs")).unwrap();
            } else {
                fs::create_dir(root.join("deleted-runs")).unwrap();
                symlink(&outside, root.join("deleted-runs/p")).unwrap();
            }
        }
        let fence = RunFence::new(root);
        assert!(fence.mark("p", "r", &Map::new(), "now").is_err());
        assert!(fence.is_deleted("p", "r").is_err());
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    }
}

#[test]
fn existing_guards_never_create_missing_roots_locks_or_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let absent = temp.path().join("missing-root");
    let fence = RunFence::new(&absent);
    assert!(fence.shared_existing().is_err());
    assert!(fence.existing_observation_guard("p", "r").is_err());
    assert!(!absent.exists());
    let fence = RunFence::new(temp.path());
    assert!(fence.shared_existing().is_err());
    assert!(fence.existing_observation_guard("p", "r").is_err());
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);

    // A workspace can have a lock but no tombstone directory.
    // Reading it must not manufacture an empty deleted-runs hierarchy.
    fs::write(temp.path().join(LOCK), b"unchanged-lock").unwrap();
    let before = fs::metadata(temp.path().join(LOCK))
        .unwrap()
        .modified()
        .unwrap();
    let guard = fence.existing_observation_guard("p", "r").unwrap();
    assert!(!guard.is_deleted("p", "r").unwrap());
    drop(guard);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 1);
    assert!(!temp.path().join("deleted-runs").exists());
    assert_eq!(fs::read(temp.path().join(LOCK)).unwrap(), b"unchanged-lock");
    assert_eq!(
        fs::metadata(temp.path().join(LOCK))
            .unwrap()
            .modified()
            .unwrap(),
        before
    );
}

#[test]
fn existing_exclusive_never_repairs_missing_locks_and_obeys_shared_ownership() {
    let temp = tempfile::tempdir().unwrap();
    let absent = temp.path().join("missing-root");
    assert!(RunFence::new(&absent).exclusive_existing(false).is_err());
    assert!(!absent.exists());
    let fence = RunFence::new(temp.path());
    assert!(fence.exclusive_existing(false).is_err());
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    fs::write(temp.path().join(LOCK), b"unchanged").unwrap();
    let shared = fence.shared_existing().unwrap();
    assert!(matches!(fence.exclusive_existing(false), Err(Error::Busy)));
    drop(shared);
    let exclusive = fence.exclusive_existing(true).unwrap();
    assert!(!temp.path().join("deleted-runs").exists());
    assert_eq!(fs::read(temp.path().join(LOCK)).unwrap(), b"unchanged");
    drop(exclusive);
    fs::remove_file(temp.path().join(LOCK)).unwrap();
    assert!(fence.exclusive_existing(false).is_err());
    assert!(!temp.path().join(LOCK).exists());
    assert!(!temp.path().join("deleted-runs").exists());
}

#[test]
fn existing_guards_reject_symlink_and_fifo_without_repair() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("workspace");
    fs::create_dir(&root).unwrap();
    let target = temp.path().join("outside-lock");
    fs::write(&target, b"private-original").unwrap();
    symlink(&target, root.join(LOCK)).unwrap();
    let fence = RunFence::new(&root);
    assert!(fence.shared_existing().is_err());
    assert_eq!(fs::read(&target).unwrap(), b"private-original");
    assert!(!root.join("deleted-runs").exists());
    fs::remove_file(root.join(LOCK)).unwrap();
    assert!(
        std::process::Command::new("mkfifo")
            .arg(root.join(LOCK))
            .status()
            .unwrap()
            .success()
    );
    assert!(fence.existing_observation_guard("p", "r").is_err());
    assert!(!root.join("deleted-runs").exists());
}

#[test]
fn existing_observers_respect_permanent_tombstones_without_writing() {
    let temp = tempfile::tempdir().unwrap();
    let writer = RunFence::new(temp.path());
    writer.mark("p", "r", &Map::new(), "first").unwrap();
    let path = writer.path("p", "r").unwrap();
    let original = fs::read(&path).unwrap();
    let before = fs::metadata(&path).unwrap().modified().unwrap();
    let reader = RunFence::new(temp.path());
    assert!(matches!(
        reader.existing_observation_guard("p", "r"),
        Err(Error::Deleted)
    ));
    assert!(reader.existing_observation_guard("p", "other").is_ok());
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), before);
}

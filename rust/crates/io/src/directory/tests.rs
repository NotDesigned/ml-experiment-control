use super::*;
#[test]
fn private_move_reserves_a_fresh_slot_and_preserves_the_tree() {
    let temp = tempfile::tempdir().unwrap();
    let root = Directory::open(temp.path(), false).unwrap();
    let staged = root.create_new_child(OsStr::new("incoming")).unwrap();
    let sealed = staged.create_new_child(OsStr::new("sealed")).unwrap();
    sealed.source_mode(true).unwrap();
    let state = root.create_new_child(OsStr::new("state")).unwrap();
    let taken = OsStr::new("taken");
    let prior = state.create_new_child(taken).unwrap();
    assert_eq!(
        staged
            .move_into_fresh_tree(&state, taken)
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert!(prior.still_at_staged_name().unwrap());
    assert!(staged.still_at_staged_name().unwrap());
    let name = OsStr::new(".restore");
    staged.move_into_fresh_tree(&state, name).unwrap();
    assert!(!staged.still_at_staged_name().unwrap());
    let moved = state
        .child(name, false)
        .unwrap()
        .child(OsStr::new("sealed"), false)
        .unwrap();
    assert_eq!(moved.identity().unwrap(), sealed.identity().unwrap());
    assert_eq!(moved.mode().unwrap() & 0o222, 0);
}

#[test]
fn unsupported_inode_pool_differs_from_known_exhaustion_and_keeps_byte_guard() {
    // The real shared CephFS reports f_files=f_favail=0 with ample bytes.
    let unknown = Capacity::reported(32, 0, 0);
    assert_eq!(unknown.available_inodes, None);
    assert!(!unknown.insufficient(16, 1024));
    assert!(unknown.insufficient(33, 1));
    // A filesystem that reports an inode pool can genuinely be exhausted.
    let exhausted = Capacity::reported(32, 100, 0);
    assert_eq!(exhausted.available_inodes, Some(0));
    assert!(exhausted.insufficient(16, 1));
    let known = Capacity::reported(32, 100, 2);
    assert!(!known.insufficient(32, 2));
    assert!(known.insufficient(32, 3));
    assert!(known.insufficient(33, 1));
}
use std::{
    fs,
    os::unix::fs::{PermissionsExt, symlink},
};

mod locks;

#[test]
fn hard_link_publication_is_no_clobber_and_removes_the_source_name() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let mut first = directory.create_new_regular(OsStr::new("first")).unwrap();
    first.write_all(b"original").unwrap();
    first.sync_all().unwrap();
    link_regular_new(
        &directory.inner.file,
        OsStr::new("first"),
        OsStr::new("target"),
    )
    .unwrap();
    assert!(!directory.entry_exists(OsStr::new("first")).unwrap());
    let mut second = directory.create_new_regular(OsStr::new("second")).unwrap();
    second.write_all(b"different").unwrap();
    assert_eq!(
        link_regular_new(
            &directory.inner.file,
            OsStr::new("second"),
            OsStr::new("target")
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(
        directory.read_regular(OsStr::new("target"), 100).unwrap(),
        b"original"
    );
    assert!(directory.entry_exists(OsStr::new("second")).unwrap());
    symlink("target", temp.path().join("alias")).unwrap();
    assert!(
        link_regular_new(
            &directory.inner.file,
            OsStr::new("alias"),
            OsStr::new("unsafe")
        )
        .is_err()
    );
    assert!(!directory.entry_exists(OsStr::new("unsafe")).unwrap());
}

#[test]
fn bounded_names_and_read_handle_do_not_create_or_follow_entries() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    directory
        .publish_new(OsStr::new("a.log"), b"one\ntwo\n")
        .unwrap();
    directory
        .publish_new(OsStr::new("b.log"), b"three\n")
        .unwrap();
    assert!(directory.entry_names_limited(1).is_err());
    assert_eq!(directory.entry_names_limited(2).unwrap().len(), 2);
    let mut file = directory.open_regular_read(OsStr::new("a.log")).unwrap();
    let mut content = String::new();
    file.read_to_string(&mut content).unwrap();
    assert_eq!(content, "one\ntwo\n");
    assert!(directory.open_regular_read(OsStr::new("missing")).is_err());
    assert!(!temp.path().join("missing").exists());
    symlink("a.log", temp.path().join("alias")).unwrap();
    assert!(directory.open_regular_read(OsStr::new("alias")).is_err());
}

#[test]
fn failed_publication_leaves_no_temporary_and_keeps_the_existing_name() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    directory.publish_new(OsStr::new("once"), b"first").unwrap();
    assert!(
        directory
            .publish_new(OsStr::new("once"), b"second")
            .is_err()
    );
    assert!(
        directory
            .replace_regular(OsStr::new("once"), b"third")
            .is_ok()
    );
    fs::create_dir(temp.path().join("folder")).unwrap();
    assert!(
        directory
            .replace_regular(OsStr::new("folder"), b"bad")
            .is_err()
    );
    let names = directory.entry_names().unwrap();
    assert_eq!(names, ["folder", "once"].map(OsString::from));
    assert_eq!(fs::read(temp.path().join("once")).unwrap(), b"third");
}

#[test]
fn sealing_is_read_only_and_a_writable_file_is_not_sealed() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let file = directory.create_new_regular(OsStr::new("data")).unwrap();
    assert!(require_sealed(&file).is_err());
    seal_regular(&file, false).unwrap();
    require_sealed(&file).unwrap();
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .unwrap();
    assert!(require_sealed(&file).is_err());
    seal_regular(&file, true).unwrap();
    assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o500);
}

#[test]
fn explicit_new_child_never_accepts_an_existing_empty_namespace() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let child = directory.create_new_child(OsStr::new("fresh")).unwrap();
    assert!(child.entry_names().unwrap().is_empty());
    let error = directory.create_new_child(OsStr::new("fresh")).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert!(child.entry_names().unwrap().is_empty());
    assert_eq!(
        fs::metadata(temp.path().join("fresh"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
}

#[test]
fn ownership_policy_accepts_only_service_or_root_and_refuses_writable_files() {
    assert!(trusted_storage_owner(0, 995));
    assert!(trusted_storage_owner(995, 995));
    assert!(!trusted_storage_owner(1000, 995));
    let identity = RegularIdentity {
        device: 1,
        inode: 2,
        mode: 0o100640,
        owner: 995,
    };
    assert!(identity.is_private_for(995));
    assert!(
        !RegularIdentity {
            owner: 1000,
            ..identity
        }
        .is_private_for(995)
    );
    assert!(
        !RegularIdentity {
            mode: 0o100660,
            ..identity
        }
        .is_private_for(995)
    );
}

#[test]
fn stat_enumeration_and_mutable_metadata_use_the_retained_directory() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("storage");
    let directory = Directory::open(&path, true).unwrap();
    directory
        .publish_new(OsStr::new("record.json"), b"old")
        .unwrap();
    let identity = directory
        .regular_identity(OsStr::new("record.json"))
        .unwrap()
        .unwrap();
    assert_eq!(identity.mode & 0o777, 0o600);
    let names = vec![OsString::from("record.json")];
    assert_eq!(directory.entry_names().unwrap(), names);
    assert_eq!(directory.entry_names().unwrap(), names);
    directory
        .replace_regular(OsStr::new("record.json"), b"new")
        .unwrap();
    assert_eq!(
        directory
            .read_regular(OsStr::new("record.json"), 10)
            .unwrap(),
        b"new"
    );
    assert_ne!(
        directory
            .regular_identity(OsStr::new("record.json"))
            .unwrap()
            .unwrap()
            .inode,
        identity.inode
    );
    symlink("record.json", path.join("link")).unwrap();
    assert!(directory.regular_identity(OsStr::new("link")).is_err());
    assert!(
        directory
            .replace_regular(OsStr::new("link"), b"bad")
            .is_err()
    );
}

#[test]
fn a_settled_version_lasts_until_the_file_is_written_or_replaced() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let name = OsStr::new("record.json");
    let settled = || {
        std::thread::sleep(std::time::Duration::from_millis(150));
        let version = directory.regular_version(name).unwrap().unwrap();
        assert!(version.is_settled());
        version
    };
    assert_eq!(directory.regular_version(name).unwrap(), None);
    directory.publish_new(name, b"one").unwrap();
    let first = settled();
    assert_eq!(settled(), first);
    // The same length and the same inode.
    fs::write(temp.path().join(name), b"two").unwrap();
    let second = settled();
    assert_ne!(second, first);
    directory.replace_regular(name, b"two").unwrap();
    assert_ne!(settled(), second);
}

#[test]
fn capabilities_publish_once_and_never_follow_intermediate_or_leaf_links() {
    let temp = tempfile::tempdir().unwrap();
    let root = Directory::open(&temp.path().join("a/b"), true).unwrap();
    root.publish_new(OsStr::new("receipt"), b"first").unwrap();
    assert_eq!(
        root.publish_new(OsStr::new("receipt"), b"second")
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(
        root.read_regular(OsStr::new("receipt"), 5).unwrap(),
        b"first"
    );
    assert!(root.read_regular(OsStr::new("receipt"), 4).is_err());
    symlink(temp.path().join("outside"), temp.path().join("a/link")).unwrap();
    assert!(Directory::open(&temp.path().join("a/link/child"), true).is_err());
    symlink(temp.path().join("absent"), temp.path().join("a/b/broken")).unwrap();
    assert!(root.entry_exists(OsStr::new("broken")).unwrap());
    assert!(root.read_regular(OsStr::new("broken"), 10).is_err());
    assert_eq!(
        root.publish_new(OsStr::new("broken"), b"bad")
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert!(root.publish_new(OsStr::new("../escape"), b"bad").is_err());
    assert!(!temp.path().join("outside").exists());
}

#[test]
fn a_published_stage_is_no_longer_at_its_staged_name() {
    let temp = tempfile::tempdir().unwrap();
    let slots = Directory::open(&temp.path().join("slots"), true).unwrap();
    let runs = Directory::open(&temp.path().join("runs"), true).unwrap();
    let stage = slots.create_new_child(OsStr::new("stage")).unwrap();
    assert!(stage.still_at_staged_name().unwrap());
    // A refused rename leaves the stage in place for its owner to clean up.
    runs.create_new_child(OsStr::new("taken")).unwrap();
    assert!(stage.publish_directory(&runs, OsStr::new("taken")).is_err());
    assert!(stage.still_at_staged_name().unwrap());
    // Whatever follows the rename, cleanup must not touch the published tree.
    stage
        .publish_directory(&runs, OsStr::new("published"))
        .unwrap();
    assert!(!stage.still_at_staged_name().unwrap());
    slots.create_new_child(OsStr::new("stage")).unwrap();
    assert!(!stage.still_at_staged_name().unwrap());
    assert!(
        !Directory::open(Path::new("/"), false)
            .unwrap()
            .still_at_staged_name()
            .unwrap()
    );
}

#[test]
fn fifo_and_directory_leaf_never_block_or_become_regular_files() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let path = temp.path().join("fifo");
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .unwrap()
            .success()
    );
    let create = LockOptions {
        create: true,
        ..Default::default()
    };
    assert!(directory.lock(OsStr::new("fifo"), create).is_err());
    assert!(directory.create_lock_file(OsStr::new("fifo")).is_err());
    assert!(directory.read_regular(OsStr::new("fifo"), 10).is_err());
    assert!(directory.open_regular_read(OsStr::new("fifo")).is_err());
    fs::create_dir(temp.path().join("folder")).unwrap();
    assert!(directory.lock(OsStr::new("folder"), create).is_err());
    assert!(directory.read_regular(OsStr::new("folder"), 10).is_err());
    assert!(directory.open_regular_read(OsStr::new("folder")).is_err());
    assert!(directory.entry_exists(OsStr::new("fifo")).unwrap());
}

#[test]
fn concurrent_publications_have_one_winner_and_keep_the_original_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let threads: Vec<_> = (0..4)
        .map(|number| {
            let directory = directory.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                let bytes = format!("receipt-{number}").into_bytes();
                barrier.wait();
                let result = directory.publish_new(OsStr::new("receipt"), &bytes);
                match result {
                    Ok(()) => Some(bytes),
                    Err(error) => {
                        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
                        None
                    }
                }
            })
        })
        .collect();
    let winners: Vec<_> = threads
        .into_iter()
        .filter_map(|thread| thread.join().unwrap())
        .collect();
    assert_eq!(winners.len(), 1);
    assert_eq!(
        directory.read_regular(OsStr::new("receipt"), 1024).unwrap(),
        winners[0]
    );
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 1);
}

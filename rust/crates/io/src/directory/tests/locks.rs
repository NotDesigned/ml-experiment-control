//! Locks and their waits.
use super::*;

#[test]
fn locking_without_create_never_creates_or_repairs_a_leaf() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let options = LockOptions::default();
    assert_eq!(
        directory
            .lock(OsStr::new("missing"), options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    fs::write(temp.path().join("lock"), b"original").unwrap();
    let file = directory.lock(OsStr::new("lock"), options).unwrap();
    assert_eq!(file.metadata().unwrap().len(), 8);
    assert_eq!(fs::read(temp.path().join("lock")).unwrap(), b"original");
    symlink(temp.path().join("lock"), temp.path().join("alias")).unwrap();
    assert!(directory.lock(OsStr::new("alias"), options).is_err());
    assert!(
        std::process::Command::new("mkfifo")
            .arg(temp.path().join("fifo"))
            .status()
            .unwrap()
            .success()
    );
    assert!(directory.lock(OsStr::new("fifo"), options).is_err());
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 3);
}

#[test]
fn mutable_lock_and_append_preserve_inode_and_bound_writes() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let name = OsStr::new("ledger");
    let options = LockOptions {
        write: true,
        ..Default::default()
    };
    assert!(directory.lock(name, options).is_err());
    assert!(directory.append_regular(name, b"x").is_err());
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    directory.publish_new(name, b"old").unwrap();
    let before = directory.regular_identity(name).unwrap();
    let mut lock = directory.lock(name, options).unwrap();
    lock.write_all(b"new").unwrap();
    lock.sync_all().unwrap();
    directory.append_regular(name, b"\n").unwrap();
    assert_eq!(fs::read(temp.path().join(name)).unwrap(), b"new\n");
    assert_eq!(directory.regular_identity(name).unwrap(), before);
    assert_eq!(directory.read_whole(name).unwrap(), b"new\n");
    symlink("ledger", temp.path().join("symbolic")).unwrap();
    for alias in ["symbolic", "missing"] {
        assert!(directory.lock(OsStr::new(alias), options).is_err());
        assert!(directory.append_regular(OsStr::new(alias), b"x").is_err());
    }
    assert!(
        std::process::Command::new("mkfifo")
            .arg(temp.path().join("fifo"))
            .status()
            .unwrap()
            .success()
    );
    assert!(directory.lock(OsStr::new("fifo"), options).is_err());
    assert!(directory.append_regular(OsStr::new("fifo"), b"x").is_err());
    assert!(directory.read_whole(OsStr::new("fifo")).is_err());
}

#[test]
fn two_locks_in_one_process_exclude_each_other() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let name = OsStr::new("lock");
    let exclusive = LockOptions {
        create: true,
        ..Default::default()
    };
    let shared = LockOptions {
        shared: true,
        ..Default::default()
    };
    let first = directory.lock(name, exclusive).unwrap();
    for options in [exclusive, shared] {
        assert_eq!(
            directory.lock(name, options).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
    }
    drop(first);
    let reader = directory.lock(name, shared).unwrap();
    let other = directory.lock(name, shared).unwrap();
    assert_eq!(
        directory.lock(name, exclusive).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    drop(reader);
    drop(other);
    assert!(directory.lock(name, exclusive).is_ok());
}

#[test]
fn dropping_a_lock_releases_it_while_an_inherited_description_remains_open() {
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let name = OsStr::new("lock");
    let options = LockOptions {
        create: true,
        ..Default::default()
    };
    let lock = directory.lock(name, options).unwrap();
    // try_clone shares the kernel open file description, as fork does.
    let inherited = lock.try_clone().unwrap();
    drop(lock);
    assert!(directory.lock(name, options).is_ok());
    drop(inherited);
}

#[test]
fn waits_end_at_the_deadline_or_on_cancellation_and_succeed_after_release() {
    use std::{
        sync::atomic::AtomicBool,
        time::{Duration, Instant},
    };
    let temp = tempfile::tempdir().unwrap();
    let directory = Directory::open(temp.path(), false).unwrap();
    let name = OsStr::new("lock");
    let first = directory
        .lock(
            name,
            LockOptions {
                create: true,
                ..Default::default()
            },
        )
        .unwrap();
    let until = |deadline, cancelled| LockOptions {
        wait: Wait::Until {
            deadline,
            cancelled,
        },
        ..Default::default()
    };
    let start = Instant::now();
    let wait = Duration::from_millis(30);
    assert_eq!(
        directory
            .lock(name, until(start + wait, None))
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    assert!(start.elapsed() >= wait);
    let cancelled = AtomicBool::new(true);
    let far = Instant::now() + Duration::from_secs(60);
    assert_eq!(
        directory
            .lock(name, until(far, Some(&cancelled)))
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    assert!(start.elapsed() < Duration::from_secs(30));
    std::thread::scope(|scope| {
        let blocked = scope.spawn(|| {
            directory
                .lock(
                    name,
                    LockOptions {
                        wait: Wait::Block,
                        ..Default::default()
                    },
                )
                .is_ok()
        });
        let polling = scope.spawn(|| {
            directory
                .lock(name, until(Instant::now() + Duration::from_secs(30), None))
                .is_ok()
        });
        std::thread::sleep(Duration::from_millis(20));
        drop(first);
        assert!(blocked.join().unwrap());
        assert!(polling.join().unwrap());
    });
}

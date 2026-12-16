//! Filesystem acceptance for the native immutable source store.
use flate2::{Compression, write::GzEncoder};
use ml_exp_core::sources::Policy;
use ml_exp_server::sources::{Error, Store};
use sha2::{Digest, Sha256};
use std::{fs, io::Cursor, os::unix::fs::PermissionsExt, path::Path, sync::Barrier, thread};
use tar::{Builder, Header};

fn archive(include_secret: bool) -> (Vec<u8>, String) {
    let mut compressed = GzEncoder::new(Vec::new(), Compression::default());
    {
        let mut builder = Builder::new(&mut compressed);
        let mut add = |path: &str, body: &[u8], mode: u32| {
            let mut header = Header::new_gnu();
            header.set_path(path).unwrap();
            header.set_size(body.len() as u64);
            header.set_mode(mode);
            header.set_cksum();
            builder.append(&header, body).unwrap();
        };
        add("train.py", b"print('native')\n", 0o500);
        if include_secret {
            add(".env", b"secret", 0o400);
        }
        builder.finish().unwrap();
    }
    let bytes = compressed.finish().unwrap();
    let digest = format!("{:x}", Sha256::digest(&bytes));
    (bytes, digest)
}

#[test]
fn publish_read_reuse_and_archive_receipt_are_durable() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    Store::initialize(temp.path(), Policy::default()).unwrap();
    let store = Store::open(temp.path(), Policy::default()).unwrap();
    let (bytes, digest) = archive(false);
    let mut first = Cursor::new(bytes.clone());
    let metadata = store
        .import_archive("demo", &mut first, &digest, "2026-10-28T00:00:00Z")
        .unwrap();
    assert!(metadata.source_id().starts_with("source."));
    assert_eq!(
        store
            .find_archive("demo", &digest)
            .unwrap()
            .unwrap()
            .source_id(),
        metadata.source_id()
    );
    let mut second = Cursor::new(bytes);
    let reused = store
        .import_archive("demo", &mut second, &digest, "2026-10-28T00:01:00Z")
        .unwrap();
    assert_eq!(reused.to_value(), metadata.to_value());
    assert!(
        fs::read_dir(temp.path().join("source-revisions/staging"))
            .unwrap()
            .next()
            .is_none()
    );
    assert!(
        !temp
            .path()
            .join(format!(
                "source-revisions/sources/demo/{}/archive.bin",
                metadata.source_id()
            ))
            .exists()
    );
    let source_path = temp.path().join(format!(
        "source-revisions/sources/demo/{}",
        metadata.source_id()
    ));
    let names: Vec<_> = fs::read_dir(&source_path)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(
        names
            .iter()
            .any(|name| name == Path::new("tree").as_os_str())
    );
    assert!(
        names
            .iter()
            .any(|name| name == Path::new("source.json").as_os_str())
    );
    assert_eq!(
        fs::metadata(source_path.join("source.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o400
    );
    let mut other_project = Cursor::new(archive(false).0);
    let other = store
        .import_archive("other", &mut other_project, &digest, "2026-10-28T00:02:00Z")
        .unwrap();
    assert_eq!(other.source_id(), metadata.source_id());
    assert!(store.read("other", other.source_id()).is_ok());
    let reopened = Store::open(temp.path(), Policy::default()).unwrap();
    assert_eq!(
        reopened
            .read("demo", metadata.source_id())
            .unwrap()
            .to_value(),
        metadata.to_value()
    );
}

#[test]
fn concurrent_imports_of_one_archive_publish_once_and_leave_no_stage() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    Store::initialize(temp.path(), Policy::default()).unwrap();
    let store = Store::open(temp.path(), Policy::default()).unwrap();
    let (bytes, digest) = archive(false);
    let start = Barrier::new(8);
    let identities: Vec<String> = thread::scope(|scope| {
        let workers: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    let mut stream = Cursor::new(bytes.clone());
                    start.wait();
                    store
                        .import_archive("demo", &mut stream, &digest, "2026-10-28T00:00:00Z")
                        .unwrap()
                        .source_id()
                        .to_owned()
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    assert!(identities.iter().all(|identity| identity == &identities[0]));
    let published = fs::read_dir(temp.path().join("source-revisions/sources/demo")).unwrap();
    assert_eq!(published.count(), 1);
    let staged = fs::read_dir(temp.path().join("source-revisions/staging")).unwrap();
    assert_eq!(staged.count(), 0);
    let found = store.find_archive("demo", &digest).unwrap().unwrap();
    assert_eq!(found.source_id(), identities[0]);
}

#[test]
fn only_receipts_and_publication_wait_for_the_source_lock() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    Store::initialize(temp.path(), Policy::default()).unwrap();
    let store = Store::open(temp.path(), Policy::default()).unwrap();
    let (bytes, digest) = archive(false);
    let source_id = store
        .import_archive(
            "demo",
            &mut Cursor::new(bytes),
            &digest,
            "2026-10-28T00:00:00Z",
        )
        .unwrap()
        .source_id()
        .to_owned();
    let held = fs::File::open(temp.path().join("source-revisions/.sources.lock")).unwrap();
    fs2::FileExt::lock_exclusive(&held).unwrap();
    assert!(store.read("demo", &source_id).is_ok());
    assert!(matches!(
        store.find_archive("demo", &digest),
        Err(Error::Busy)
    ));
    fs2::FileExt::unlock(&held).unwrap();
    assert!(store.find_archive("demo", &digest).unwrap().is_some());
}

#[test]
fn explicit_filename_choice_is_published_without_secret_heuristics() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    Store::initialize(temp.path(), Policy::default()).unwrap();
    let store = Store::open(temp.path(), Policy::default()).unwrap();
    let (bytes, digest) = archive(true);
    let mut input = Cursor::new(bytes);
    assert!(
        store
            .import_archive("demo", &mut input, &digest, "2026-10-28T00:00:00Z")
            .is_ok()
    );
    assert!(store.find_archive("demo", &digest).unwrap().is_some());
}

#[test]
fn writable_or_mismatched_receipts_are_not_accepted() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    Store::initialize(temp.path(), Policy::default()).unwrap();
    let store = Store::open(temp.path(), Policy::default()).unwrap();
    let (bytes, digest) = archive(false);
    let mut input = Cursor::new(bytes);
    let metadata = store
        .import_archive("demo", &mut input, &digest, "2026-10-28T00:00:00Z")
        .unwrap();
    let receipt_path = temp
        .path()
        .join(format!("source-revisions/imports/demo/{digest}"));
    fs::set_permissions(&receipt_path, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(store.find_archive("demo", &digest).is_err());
    fs::set_permissions(&receipt_path, fs::Permissions::from_mode(0o400)).unwrap();
    let mut receipt =
        serde_json::from_slice::<serde_json::Value>(&fs::read(&receipt_path).unwrap()).unwrap();
    receipt["tree_digest"] = serde_json::Value::String("sha256:00".into());
    fs::set_permissions(&receipt_path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&receipt_path, serde_json::to_vec(&receipt).unwrap()).unwrap();
    fs::set_permissions(&receipt_path, fs::Permissions::from_mode(0o400)).unwrap();
    assert!(store.find_archive("demo", &digest).is_err());
    assert!(store.read("demo", metadata.source_id()).is_ok());
}

#[test]
fn raw_archives_cannot_reimport_downloaded_training_trees() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    Store::initialize(temp.path(), Policy::default()).unwrap();
    let store = Store::open(temp.path(), Policy::default()).unwrap();
    let mut tar = Builder::new(Vec::new());
    for name in ["stdout.log", "stderr.log", "metrics.jsonl"] {
        let mut h = Header::new_gnu();
        h.set_size(1);
        h.set_mode(0o400);
        h.set_cksum();
        tar.append_data(&mut h, format!("scratch/test/{name}"), &b"x"[..])
            .unwrap();
    }
    let bytes = tar.into_inner().unwrap();
    let sha = format!("{:x}", Sha256::digest(&bytes));
    assert!(matches!(
        store.import_archive(
            "demo",
            &mut Cursor::new(bytes),
            &sha,
            "2026-12-16T00:00:00Z"
        ),
        Err(Error::TrainingOutputs)
    ));
    assert!(store.find_archive("demo", &sha).unwrap().is_none());
}

#[cfg(target_os = "linux")]
mod cas {
    use super::*;
    use ml_exp_server::sources::Migration;
    use std::os::unix::fs::{MetadataExt, symlink};

    fn fixture() -> (tempfile::TempDir, Store) {
        let temp = tempfile::tempdir().unwrap();
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
        Store::initialize(temp.path(), Policy::default()).unwrap();
        let store = Store::open(temp.path(), Policy::default()).unwrap();
        (temp, store)
    }
    fn submit(store: &Store, tag: u8) -> Result<(String, String), Error> {
        let mut tar = Builder::new(Vec::new());
        for (name, data, mode) in [
            ("src/model.py", &b"hello"[..], 0o644),
            ("bin/start", &b"hello"[..], 0o755),
            ("version", &[tag][..], 0o644),
            ("empty", &b""[..], 0o644),
        ] {
            let mut h = Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(mode);
            h.set_cksum();
            tar.append_data(&mut h, name, data).unwrap();
        }
        let bytes = tar.into_inner().unwrap();
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let meta = store.import_archive(
            "demo",
            &mut Cursor::new(bytes),
            &digest,
            "2026-12-16T00:00:00Z",
        )?;
        Ok((meta.source_id().to_owned(), digest))
    }
    fn inode(p: impl AsRef<Path>) -> u64 {
        fs::metadata(p).unwrap().ino()
    }

    #[test]
    fn identical_files_share_inodes_across_revisions_but_never_share_execute_bits() {
        let (temp, store) = fixture();
        let (a, _) = submit(&store, 1).unwrap();
        let (b, _) = submit(&store, 2).unwrap();
        assert_ne!(a, b);
        let root = temp.path().join("source-revisions/sources/demo");
        let one = root.join(&a).join("tree");
        let two = root.join(&b).join("tree");
        for name in ["src/model.py", "bin/start", "empty"] {
            assert_eq!(inode(one.join(name)), inode(two.join(name)));
        }
        assert_ne!(
            inode(one.join("bin/start")),
            inode(one.join("src/model.py"))
        );
        assert_ne!(inode(one.join("version")), inode(two.join("version")));
        let report = Store::migrate_sources(temp.path(), Migration::Audit).unwrap();
        assert_eq!(
            (
                report.revisions,
                report.files,
                report.distinct_objects,
                report.legacy
            ),
            (2, 8, 5, 0)
        );
        let audit = store.code_manifest("demo", &a).unwrap();
        assert_eq!(
            serde_json::to_vec(&audit).unwrap(),
            fs::read(root.join(&a).join("objects.json")).unwrap()
        );
        let mut data = vec![];
        store
            .code_content("demo", &a)
            .unwrap()
            .each_chunk(|chunk| {
                data.extend(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(data, b"hellohello\x01");
    }

    #[test]
    fn corrupt_blob_or_symlink_cannot_publish_a_revision() {
        let (temp, store) = fixture();
        let (a, _) = submit(&store, 1).unwrap();
        let ns = temp.path().join("source-revisions");
        let hash = format!("{:x}", Sha256::digest(b"hello"));
        let blob = ns
            .join("objects-v1")
            .join(&hash[..2])
            .join(format!("{hash}.r.0"));
        fs::set_permissions(&blob, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&blob, b"other").unwrap();
        fs::set_permissions(&blob, fs::Permissions::from_mode(0o400)).unwrap();
        assert!(store.read("demo", &a).is_err());
        assert!(submit(&store, 2).is_err());
        fs::remove_file(&blob).unwrap();
        symlink(
            ns.join("sources/demo").join(a).join("tree/src/model.py"),
            &blob,
        )
        .unwrap();
        assert!(submit(&store, 3).is_err());
        assert_eq!(fs::read_dir(ns.join("sources/demo")).unwrap().count(), 1);
        assert_eq!(fs::read_dir(ns.join("staging")).unwrap().count(), 0);
    }

    #[test]
    fn migration_preserves_identity_receipts_and_open_readers_and_can_resume() {
        let (temp, store) = fixture();
        let (a, digest) = submit(&store, 1).unwrap();
        let ns = temp.path().join("source-revisions");
        let path = Path::new("demo").join(&a);
        let live = ns.join("sources").join(&path);
        let old = ns.join("sources/demo").join(format!(".retired-v1-{a}"));
        let index = live.join("objects.json");
        let expected = fs::read(&index).unwrap();
        // Reproduce a pre-CAS registry using exactly its on-disk layout.
        fs::set_permissions(&live, fs::Permissions::from_mode(0o700)).unwrap();
        fs::remove_file(&index).unwrap();
        fs::set_permissions(&live, fs::Permissions::from_mode(0o500)).unwrap();
        fs::remove_dir_all(ns.join("objects-v1")).unwrap();
        let prior = inode(&live);
        let audit = Store::migrate_sources(temp.path(), Migration::Audit).unwrap();
        assert_eq!(audit.legacy, 1);
        assert!(
            !index.exists()
                && !ns.join("objects-v1").exists()
                && !ns.join(".migration.lock").exists()
        );
        let reader = store.code_content("demo", &a).unwrap();
        fs::create_dir_all(old.join("tree")).unwrap();
        fs::write(old.join("tree/interrupted"), b"unfinished").unwrap();
        let first = Store::migrate_sources(temp.path(), Migration::Apply).unwrap();
        assert_eq!((first.migrated, first.retained), (1, 1));
        assert_eq!(prior, inode(&old));
        assert_ne!(prior, inode(&live));
        assert_eq!(fs::read(&index).unwrap(), expected);
        assert_eq!(
            store
                .find_archive("demo", &digest)
                .unwrap()
                .unwrap()
                .source_id(),
            a
        );
        reader.each_chunk(|_| Ok(())).unwrap();
        let again = Store::migrate_sources(temp.path(), Migration::Apply).unwrap();
        assert_eq!((again.migrated, again.retained), (0, 1));
        fs::set_permissions(&index, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(Store::migrate_sources(temp.path(), Migration::PruneRetired).is_err());
        assert!(old.is_dir());
        fs::set_permissions(&index, fs::Permissions::from_mode(0o400)).unwrap();
        assert_eq!(
            Store::migrate_sources(temp.path(), Migration::PruneRetired)
                .unwrap()
                .pruned,
            1
        );
        assert!(!old.exists());
        assert!(store.code_manifest("demo", &a).is_ok());
        assert_eq!(
            Store::migrate_sources(temp.path(), Migration::PruneRetired)
                .unwrap()
                .pruned,
            0
        );
    }
}

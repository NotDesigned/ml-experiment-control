//! Content-addressed files with a native directory view. The tree digest is
//! still authoritative. The sidecar is derived data, never a source of paths.
use super::*;
use std::collections::BTreeSet;

const OBJECTS: &str = "objects-v1";
const INDEX: &str = "objects.json";
const RETIRED: &str = "retired-v1";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Migration {
    Audit,
    Apply,
    PruneRetired,
}

#[derive(Default, serde::Serialize)]
pub struct MigrationReport {
    pub revisions: u64,
    pub files: u64,
    pub logical_bytes: u64,
    pub distinct_objects: usize,
    pub distinct_bytes: u64,
    pub legacy: u64,
    pub migrated: u64,
    pub retained: u64,
    pub pruned: u64,
}

fn index(source_id: &str, tree: &Directory) -> Result<(CodeManifest, Files)> {
    let (entries, files) = topology(tree, "")?;
    let mut index = listing_of(source_id, &entries);
    index.directories.sort();
    index.files.sort_by(|a, b| a.path.cmp(&b.path));
    for entry in &mut index.files {
        let (parent, name) = files.get(&entry.path).ok_or(Error::Archive)?;
        let mut file = parent.open_regular_read(name)?;
        let (sha, size) = ml_exp_io::artifacts::hash(&mut file)?;
        if size != entry.bytes || file.metadata()?.mode() & 0o7777 != mode(entry) {
            return Err(Error::Archive);
        }
        entry.sha256 = sha;
    }
    Ok((index, files))
}

fn mode(file: &CodeFile) -> u32 {
    if file.executable { 0o500 } else { 0o400 }
}

fn object_name(file: &CodeFile, replica: u32) -> OsString {
    // POSIX execute permissions belong to the inode. A different mode needs
    // its own object. Very popular files can exhaust the filesystem link limit.
    let kind = if file.executable { "x" } else { "r" };
    format!("{}.{kind}.{replica}", file.sha256).into()
}

fn link_object(
    objects: &Directory,
    file: &CodeFile,
    from: &Directory,
    name: &OsStr,
    to: &Directory,
) -> Result<()> {
    let bucket = objects.child(OsStr::new(&file.sha256[..2]), true)?;
    for replica in 0..=u32::MAX {
        let key = object_name(file, replica);
        // linkat after sealing is a create-if-absent operation. Concurrent
        // uploads share the winner. Never write through an existing link.
        if !bucket.entry_exists(&key)? {
            match bucket.link_regular_from(from, name, &key) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.into()),
            }
        }
        let object = bucket.open_regular_read(&key)?;
        let stat = object.metadata()?;
        if stat.len() != file.bytes || stat.mode() & 0o7777 != mode(file) {
            return Err(Error::Archive);
        }
        // The caller rehashes the linked tree before it is made visible.
        match to.link_staged_regular(&bucket, &key, name) {
            Ok(()) => return Ok(()),
            Err(e) if e.raw_os_error() == Some(libc::EMLINK) => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(Error::Limit)
}

fn split(path: &str) -> (&str, &OsStr) {
    let (parent, name) = path.rsplit_once('/').unwrap_or(("", path));
    (parent, OsStr::new(name))
}

impl Store {
    pub(super) fn intern(
        &self,
        stage: &Directory,
        source_id: &str,
        tree: &Directory,
    ) -> Result<()> {
        let (manifest, files) = index(source_id, tree)?;
        self.materialize(stage, &manifest, &files)
    }
    fn materialize(&self, stage: &Directory, manifest: &CodeManifest, files: &Files) -> Result<()> {
        let objects = self.namespace.child(OsStr::new(OBJECTS), true)?;
        let dest = stage.create_new_child(OsStr::new("tree"))?;
        let mut dirs = BTreeMap::from([("", dest.clone())]);
        for path in &manifest.directories {
            let (parent, name) = split(path);
            let child = dirs
                .get(parent)
                .ok_or(Error::Archive)?
                .create_new_child(name)?;
            dirs.insert(path, child);
        }
        for file in &manifest.files {
            let (from, name) = files.get(&file.path).ok_or(Error::Archive)?;
            let (parent, _) = split(&file.path);
            link_object(
                &objects,
                file,
                from,
                name,
                dirs.get(parent).ok_or(Error::Archive)?,
            )?;
        }
        seal_tree(&dest)?;
        stage.publish_new(
            OsStr::new(INDEX),
            &serde_json::to_vec(manifest).map_err(why!(Error::Archive))?,
        )?;
        ml_exp_io::directory::seal_regular(&stage.open_regular_read(OsStr::new(INDEX))?, false)?;
        Ok(())
    }

    // Derive the expected bytes from verified files, rather than allocating
    // or opening any path supplied by an on-disk manifest.
    fn check_index(&self, source: &Directory, manifest: &CodeManifest) -> Result<()> {
        let file = source.open_regular_read(OsStr::new(INDEX))?;
        ml_exp_io::directory::require_sealed(&file)?;
        let expected = serde_json::to_vec(manifest).map_err(why!(Error::Archive))?;
        let mut actual = Vec::new();
        file.take(expected.len() as u64 + 1)
            .read_to_end(&mut actual)?;
        if actual != expected {
            return Err(Error::Archive);
        }
        let objects = self.namespace.child(OsStr::new(OBJECTS), false)?;
        let (_, files) = topology(&source.child(OsStr::new("tree"), false)?, "")?;
        for entry in &manifest.files {
            let bucket = objects.child(OsStr::new(&entry.sha256[..2]), false)?;
            let (parent, name) = files.get(&entry.path).ok_or(Error::Archive)?;
            let id = parent.regular_identity(name)?.ok_or(Error::Archive)?;
            if id.mode & 0o7777 != mode(entry) {
                return Err(Error::Archive);
            }
            let mut replica = 0u32;
            while bucket
                .regular_identity(&object_name(entry, replica))?
                .ok_or(Error::Archive)?
                != id
            {
                replica = replica.checked_add(1).ok_or(Error::Limit)?;
            }
        }
        Ok(())
    }

    pub fn migrate_sources(registry: &Path, mode: Migration) -> Result<MigrationReport> {
        let ns = Directory::open(registry, false)?.child(OsStr::new(NAMESPACE), false)?;
        let policy = serde_json::from_slice(
            &ns.read_regular(OsStr::new(POLICY), sources::MAX_METADATA_BYTES as u64)?,
        )
        .map_err(why!(Error::Identity))?;
        let store = Store::open(registry, policy)?;
        // Serialise operators, not traffic. An audit must not even bootstrap a lock.
        let lock = OsStr::new(".migration.lock");
        let _migration = if mode != Migration::Audit || ns.entry_exists(lock)? {
            Some(ns.lock(
                lock,
                LockOptions {
                    create: mode != Migration::Audit,
                    ..Default::default()
                },
            )?)
        } else {
            None
        };
        let retired = if mode == Migration::Apply || ns.entry_exists(OsStr::new(RETIRED))? {
            Some(ns.child(OsStr::new(RETIRED), mode == Migration::Apply)?)
        } else {
            None
        };
        let mut report = MigrationReport::default();
        let mut distinct = BTreeSet::new();
        for project in store.sources.entry_names()? {
            let p = project.to_str().ok_or(Error::Identity)?;
            ml_exp_core::identity::validate_id(p).map_err(why!(Error::Identity))?;
            let live = store.sources.child(&project, false)?;
            let backup = match &retired {
                Some(dir) if mode == Migration::Apply || dir.entry_exists(&project)? => {
                    Some(dir.child(&project, mode == Migration::Apply)?)
                }
                _ => None,
            };
            for name in live.entry_names()? {
                let id = name.to_str().ok_or(Error::Identity)?;
                sources::validate_source_id(id).map_err(why!(Error::Identity))?;
                let source = live.child(&name, false)?;
                store.verify_tree(p, id, &source)?;
                let (manifest, files) = index(id, &source.child(OsStr::new("tree"), false)?)?;
                report.revisions += 1;
                for file in &manifest.files {
                    report.files += 1;
                    report.logical_bytes += file.bytes;
                    if distinct.insert((file.sha256.clone(), file.executable)) {
                        report.distinct_bytes += file.bytes;
                    }
                }
                if source.entry_exists(OsStr::new(INDEX))? {
                    store.check_index(&source, &manifest)?;
                } else if mode == Migration::Apply {
                    let old = backup.as_ref().ok_or(Error::Identity)?;
                    // Only an interrupted preparation can exist beside a verified
                    // legacy tree. A completed exchange leaves INDEX on the live side.
                    if old.entry_exists(&name)? {
                        cleanup_stage(old, &old.child(&name, false)?)?;
                    }
                    let stage = old.create_new_child(&name)?;
                    stage.link_regular_from(&source, OsStr::new(METADATA), OsStr::new(METADATA))?;
                    store.materialize(&stage, &manifest, &files)?;
                    stage.source_mode(true)?;
                    store.verify_tree(p, id, &stage)?;
                    store.check_index(&stage, &manifest)?;
                    let _guard = store.lock()?;
                    if !source.still_at_staged_name()? || !stage.still_at_staged_name()? {
                        return Err(Error::Identity);
                    }
                    live.exchange_children(old, &name)
                        .map_err(|e| Error::EffectUncertain(format!("source exchange: {e}")))?;
                    report.migrated += 1;
                } else {
                    report.legacy += 1;
                }
                if let Some(old) = &backup {
                    if old.entry_exists(&name)? {
                        if mode == Migration::PruneRetired
                            && source.entry_exists(OsStr::new(INDEX))?
                        {
                            // Only this dedicated, never-served namespace is
                            // removable. A partially completed prune can resume.
                            if !source.still_at_staged_name()? {
                                return Err(Error::Identity);
                            }
                            let retired = old.child(&name, false)?;
                            let meta = OsStr::new(METADATA);
                            if retired.entry_exists(meta)?
                                && retired.regular_identity(meta)?
                                    != source.regular_identity(meta)?
                            {
                                return Err(Error::Identity);
                            }
                            cleanup_stage(old, &retired)?;
                            report.pruned += 1;
                        } else {
                            report.retained += 1;
                        }
                    }
                }
            }
        }
        report.distinct_objects = distinct.len();
        Ok(report)
    }
}

//! Import archives and send code content.
use super::*;

impl Store {
    pub fn import_archive<R: Read + Seek>(
        &self,
        project: &str,
        stream: &mut R,
        expected_sha: &str,
        created_at: &str,
    ) -> Result<Metadata> {
        ml_exp_core::identity::validate_id(project).map_err(why!(Error::Identity))?;
        sources::validate_archive_digest(expected_sha).map_err(why!(Error::Identity))?;
        if let Some(metadata) = self.find_archive(project, expected_sha)? {
            return Ok(metadata);
        }
        // Stream and stage without the lock: a slow upload must not turn other
        // requests into Busy, and each import owns a randomly named stage.
        stream.seek(SeekFrom::Start(0))?;
        let mut archive_sha = Sha256::new();
        let mut size = 0u64;
        let mut random = [0u8; 8];
        getrandom::fill(&mut random).map_err(why!(Error::Identity))?;
        let staging_name = format!(
            "import-{}-{:016x}",
            &expected_sha[..16],
            u64::from_be_bytes(random)
        );
        let stage = self.staging.create_new_child(OsStr::new(&staging_name))?;
        let mut published = false;
        let result = (|| {
            let archive_file = stage.create_new_regular(OsStr::new("archive.bin"))?;
            let mut archive_file = archive_file;
            let mut buffer = [0u8; 64 * 1024];
            loop {
                let n = stream.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                size = size.checked_add(n as u64).ok_or(Error::Archive)?;
                if size > self.policy.max_archive_bytes {
                    return Err(Error::Archive);
                }
                archive_sha.update(&buffer[..n]);
                archive_file.write_all(&buffer[..n])?;
            }
            archive_file.sync_all()?;
            if format!("{:x}", archive_sha.finalize()) != expected_sha {
                return Err(Error::Archive);
            }
            archive_file.seek(SeekFrom::Start(0))?;
            let tree = stage.create_new_child(OsStr::new("unpacked"))?;
            archive::extract(&mut archive_file, &tree, &self.policy)?;
            drop(archive_file);
            stage.remove_staged_regular(OsStr::new("archive.bin"))?;
            let (plan, files) = topology(&tree, "")?;
            let mut digest =
                TreeDigest::new(TreePlan::new(plan, &self.policy).map_err(why!(Error::Archive))?);
            while let Some(request) = digest.next_chunk() {
                let (parent, name) = files.get(request.path).ok_or(Error::Archive)?;
                let mut file = parent.open_regular_read(name)?;
                file.seek(SeekFrom::Start(request.offset))?;
                let mut bytes = vec![0u8; request.len];
                file.read_exact(&mut bytes)?;
                digest = digest.consume(&bytes).map_err(why!(Error::Archive))?;
            }
            let tree_digest = digest.finish().map_err(why!(Error::Archive))?;
            let observation = json!({"kind":"archive","sha256":expected_sha});
            let metadata = Metadata::new(
                project,
                &tree_digest,
                created_at,
                &observation,
                &self.policy,
            )
            .map_err(why!(Error::Archive))?;
            stage.publish_new(OsStr::new(METADATA), &encode(&metadata.to_value())?)?;
            let metadata_file = stage.open_regular_read(OsStr::new(METADATA))?;
            ml_exp_io::directory::seal_regular(&metadata_file, false)?;
            let source_id = metadata.source_id().to_owned();
            // The original digest was computed before any object sharing.
            // Recheck the linked version against it before publishing.
            self.intern(&stage, &source_id, &tree)?;
            cleanup_stage(&stage, &tree)?;
            self.verify_tree(project, &source_id, &stage)?;
            let _guard = self.lock()?;
            // An import that lost the race discards its stage below.
            if let Some((_, existing)) = self.receipt(project, expected_sha)? {
                return Ok(existing);
            }
            let project_sources = self.sources.child(OsStr::new(project), true)?;
            if project_sources.entry_exists(OsStr::new(&source_id))? {
                let existing = project_sources.child(OsStr::new(&source_id), false)?;
                let verified = self.verify_tree(project, &source_id, &existing)?;
                let imports_project = self.imports.child(OsStr::new(project), true)?;
                let receipt = json!({"schema_version":1,"project":project,"archive_sha256":expected_sha,"source_id":source_id,"tree_digest":verified.tree_digest()});
                imports_project.publish_new(OsStr::new(expected_sha), &encode(&receipt)?)?;
                let receipt_file = imports_project.open_regular_read(OsStr::new(expected_sha))?;
                ml_exp_io::directory::seal_regular(&receipt_file, false)?;
                return Ok(verified);
            }
            let published_directory =
                match stage.publish_directory(&project_sources, OsStr::new(&source_id)) {
                    Ok(directory) => directory,
                    Err(error) => {
                        // The atomic rename may already have happened when
                        // this API reports an error. Never delete the stage.
                        published = true;
                        return Err(Error::EffectUncertain(format!(
                            "publish_directory:{:?}",
                            error.kind()
                        )));
                    }
                };
            published = true;
            if published_directory.source_mode(true).is_err() {
                return Err(Error::EffectUncertain("source_root_seal".into()));
            }
            let verified = self.verify_tree(project, &source_id, &published_directory)?;
            let imports_project = self.imports.child(OsStr::new(project), true)?;
            let receipt = json!({"schema_version":1,"project":project,"archive_sha256":expected_sha,"source_id":source_id,"tree_digest":verified.tree_digest()});
            imports_project.publish_new(OsStr::new(expected_sha), &encode(&receipt)?)?;
            let receipt_file = imports_project.open_regular_read(OsStr::new(expected_sha))?;
            ml_exp_io::directory::seal_regular(&receipt_file, false)?;
            Ok(verified)
        })();
        if published {
            return result;
        }
        // The staged tree is unpublished and is never used as an authority.
        // Cleanup is part of the bounded operation: a successful receipt with
        // a leaked staging tree is still safe to query, but must be reported
        // as uncertain so an operator can inspect the exact archive receipt.
        match (result, cleanup_stage(&self.staging, &stage)) {
            (Ok(metadata), Ok(())) => Ok(metadata),
            (Ok(_), Err(_)) | (Err(_), Err(_)) => {
                Err(Error::EffectUncertain("staging_cleanup".into()))
            }
            (Err(error), Ok(())) => Err(error),
        }
    }
}

/// The listing's shape with placeholder hashes, which have the real ones' length.
pub(super) fn listing_of(source_id: &str, entries: &[TreeEntry]) -> CodeManifest {
    let mut manifest = CodeManifest {
        source_id: source_id.to_owned(),
        directories: Vec::new(),
        files: Vec::new(),
    };
    for entry in entries {
        match entry.kind {
            TreeKind::Directory => manifest.directories.push(entry.path.clone()),
            TreeKind::File { size, executable } => manifest.files.push(CodeFile {
                path: entry.path.clone(),
                bytes: size,
                sha256: "0".repeat(64),
                executable,
            }),
        }
    }
    manifest
}

/// The files of a code source one after another, in the order of their manifest. The
/// manifest has the sizes, so this needs no framing and has no paths for a worker to trust.
pub struct CodeContent {
    pub bytes: u64,
    pub(super) files: Vec<(Directory, OsString, u64)>,
}

impl CodeContent {
    pub fn each_chunk(self, mut send: impl FnMut(Vec<u8>) -> std::io::Result<()>) -> Result<()> {
        for (parent, name, size) in self.files {
            let mut file = parent.open_regular_read(&name)?.take(size);
            let mut sent = 0;
            loop {
                let mut chunk = vec![0; 256 * 1024];
                let count = file.read(&mut chunk)?;
                if count == 0 {
                    break;
                }
                chunk.truncate(count);
                send(chunk)?;
                sent += count as u64;
            }
            if sent != size {
                return Err(Error::Archive);
            }
        }
        Ok(())
    }
}

pub(super) type Files = BTreeMap<String, (Directory, OsString)>;

pub(super) fn topology(directory: &Directory, prefix: &str) -> Result<(Vec<TreeEntry>, Files)> {
    let mut entries = Vec::new();
    let mut files = BTreeMap::new();
    let names = directory.entry_names_limited(sources::MAX_TOPOLOGY_ENTRIES)?;
    for name in names {
        let name_str = name.to_str().ok_or(Error::Archive)?;
        let path = if prefix.is_empty() {
            name_str.to_owned()
        } else {
            format!("{prefix}/{name_str}")
        };
        if let Ok(child) = directory.child(&name, false) {
            entries.push(TreeEntry {
                path: path.clone(),
                kind: TreeKind::Directory,
            });
            let (mut nested, nested_files) = topology(&child, &path)?;
            entries.append(&mut nested);
            files.extend(nested_files);
        } else {
            let file = directory.open_regular_read(&name)?;
            let metadata = file.metadata()?;
            entries.push(TreeEntry {
                path: path.clone(),
                kind: TreeKind::File {
                    size: metadata.len(),
                    executable: metadata.mode() & 0o111 != 0,
                },
            });
            files.insert(path, (directory.clone(), name));
        }
    }
    Ok((entries, files))
}

pub(super) fn seal_tree(directory: &Directory) -> Result<()> {
    for name in directory.entry_names_limited(sources::MAX_TOPOLOGY_ENTRIES)? {
        if let Ok(child) = directory.child(&name, false) {
            seal_tree(&child)?;
            child.source_mode(true)?;
        }
    }
    directory.source_mode(true)?;
    Ok(())
}

pub(super) fn seal_check(directory: &Directory) -> Result<()> {
    if directory.mode()? & 0o222 != 0 {
        return Err(Error::Archive);
    }
    for name in directory.entry_names_limited(sources::MAX_TOPOLOGY_ENTRIES)? {
        if let Ok(child) = directory.child(&name, false) {
            seal_check(&child)?;
        } else {
            let file = directory.open_regular_read(&name)?;
            ml_exp_io::directory::require_sealed(&file)?;
        }
    }
    Ok(())
}

pub(super) fn cleanup_stage(parent: &Directory, stage: &Directory) -> Result<()> {
    stage.source_mode(false)?;
    for name in stage.entry_names_limited(sources::MAX_TOPOLOGY_ENTRIES)? {
        if let Ok(child) = stage.child(&name, false) {
            cleanup_stage(stage, &child)?;
        } else {
            stage.unlink_staged_regular(&name)?;
        }
    }
    stage.sync()?;
    parent.remove_staged_empty_child(stage)?;
    Ok(())
}

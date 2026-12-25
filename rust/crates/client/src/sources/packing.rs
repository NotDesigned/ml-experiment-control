//! Apply exclusions and write the archive.
use super::*;

impl ExcludeMatcher {
    /// An ignore file that cannot be used is an error, because without it the upload would
    /// hold what the user excluded.
    pub(super) fn from_root_and_extra(root_dir: &Path, extra: &[String]) -> Result<Self, Error> {
        let mut lines: Vec<String> = [
            "metrics.jsonl",
            "train_metrics.jsonl",
            "stdout.log",
            "stderr.log",
            "wandb/",
            "mlruns/",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let ignore_path = root_dir.join(".mlexpignore");
        let unusable = |reason: &str| {
            Error::Submit(format!(
                "cannot use {}: {reason}. Nothing was uploaded",
                ignore_path.display()
            ))
        };
        match std::fs::symlink_metadata(&ignore_path) {
            Ok(meta) if !meta.is_file() => {
                return Err(unusable(
                    "it must be a regular file, not a link or directory",
                ));
            }
            Ok(meta) if meta.len() > 256 * 1024 => {
                return Err(unusable("it is larger than 256 KiB"));
            }
            Ok(_) => {
                let content = std::fs::read_to_string(&ignore_path).map_err(|error| {
                    if error.kind() == std::io::ErrorKind::InvalidData {
                        unusable("it is not UTF-8 text; save it as UTF-8")
                    } else {
                        unusable("it cannot be read")
                    }
                })?;
                // Some editors put a byte order mark before the first rule.
                let rules = content.strip_prefix('\u{feff}').unwrap_or(&content);
                lines.extend(rules.lines().map(str::to_owned));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return Err(unusable("it cannot be read")),
        }
        for pat in extra {
            lines.push(pat.clone());
        }
        Ok(Self::from_lines(&lines))
    }

    pub(super) fn from_lines(lines: &[String]) -> Self {
        let mut rules = Vec::new();
        for raw in lines {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (negated, rest) = match trimmed.strip_prefix('!') {
                Some(r) => (true, r.trim()),
                None => (false, trimmed),
            };
            if rest.is_empty() {
                continue;
            }
            let dir_only = rest.ends_with('/');
            let stripped_end = rest.trim_end_matches('/');
            let (anchored, clean) = match stripped_end.strip_prefix('/') {
                Some(c) => (true, c),
                None => {
                    let clean = stripped_end.strip_prefix("./").unwrap_or(stripped_end);
                    (clean.contains('/'), clean)
                }
            };
            if clean.is_empty() {
                continue;
            }
            rules.push(ExcludeRule {
                negated,
                dir_only,
                anchored,
                pattern: clean.to_owned(),
            });
        }
        Self { rules }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub(super) fn is_excluded(&self, rel_path: &str, is_dir: bool) -> bool {
        if self.rules.is_empty() {
            return false;
        }
        let mut excluded = false;
        let basename = rel_path.rsplit_once('/').map_or(rel_path, |(_, b)| b);
        for rule in &self.rules {
            let matched = if rule.dir_only && !is_dir {
                // Also match files inside an excluded directory prefix if tested directly.
                rel_path
                    .strip_prefix(&rule.pattern)
                    .is_some_and(|rest| rest.starts_with('/'))
            } else if rule.anchored {
                glob_match_bytes(rule.pattern.as_bytes(), rel_path.as_bytes())
                    || rel_path
                        .strip_prefix(&rule.pattern)
                        .is_some_and(|rest| rest.starts_with('/'))
            } else {
                glob_match_bytes(rule.pattern.as_bytes(), basename.as_bytes())
                    || glob_match_bytes(rule.pattern.as_bytes(), rel_path.as_bytes())
            };
            if matched {
                excluded = !rule.negated;
            }
        }
        excluded
    }
}

/// Pack regular files only, with stable order, gzip mtime zero and normalized
/// tar ownership/timestamps. Executable intent is retained; repository code is
/// never run. The initial names and file metadata are rechecked before success,
/// so an edit during packing fails rather than producing a torn archive.
pub fn pack_directory(path: &Path) -> Result<PreparedArchive, Error> {
    pack_directory_with_excludes(path, &[])
}

pub fn pack_directory_with_excludes(
    path: &Path,
    extra_excludes: &[String],
) -> Result<PreparedArchive, Error> {
    use ml_exp_io::directory::Directory;
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    use std::{ffi::OsString, path::Component};
    struct Entry {
        parent: Directory,
        name: OsString,
        path: String,
        metadata: std::fs::Metadata,
    }
    struct Names {
        parent: Directory,
        relative: String,
        names: Vec<OsString>,
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_err(|_| packing())?.join(path)
    };
    let mut normalized = std::path::PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::RootDir | Component::Normal(_) => normalized.push(component.as_os_str()),
            #[cfg(windows)]
            Component::Prefix(_) => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            _ => return Err(packing()),
        }
    }
    let root = Directory::open(&normalized, false).map_err(|_| packing())?;
    let limits = policy();
    let exclude_matcher = ExcludeMatcher::from_root_and_extra(&normalized, extra_excludes)?;
    let nested = std::cell::RefCell::new(std::collections::BTreeSet::new());
    let selection = git_selection(&normalized)?;
    if selection.as_ref().is_some_and(|s| s.files.is_empty()) {
        return Err(Error::Submit(format!(
            "git lists no files in {}: it is empty or .gitignore covers all of it. Stop \
             ignoring it, or move it outside the repository",
            normalized.display()
        )));
    }
    // Ignored names are not part of the source, so they neither count nor must stay still.
    let visible = |dir: &Directory, relative: &str, names: Vec<OsString>| -> Vec<OsString> {
        // A complete result bundle also contains generated JSON, images and
        // nested work/training trees. Prune it before hashing or walking children.
        if source_contract::result_directory(relative)
            && ["metrics.jsonl", "stdout.log", "stderr.log"]
                .iter()
                .all(|marker| names.iter().any(|n| n == *marker))
        {
            return Vec::new();
        }
        let git_filtered: Vec<OsString> = match &selection {
            None => names,
            Some(selection) => names
                .into_iter()
                .filter(|name| {
                    name.to_str()
                        .is_some_and(|name| selection.includes(&member(relative, name)))
                })
                .collect(),
        };
        if exclude_matcher.is_empty() {
            return git_filtered;
        }
        git_filtered
            .into_iter()
            .filter(|name| {
                let Some(name_str) = name.to_str() else {
                    return true;
                };
                let rel = member(relative, name_str);
                let is_dir = dir.child(name, false).is_ok();
                let excluded = exclude_matcher.is_excluded(&rel, is_dir);
                // The same name exists at the top level, so only that one may have been meant.
                if excluded
                    && rel != name_str
                    && extra_excludes
                        .iter()
                        .any(|pattern| pattern.trim_end_matches('/') == name_str)
                    && normalized.join(name_str).exists()
                {
                    nested.borrow_mut().insert(rel);
                }
                !excluded
            })
            .collect()
    };
    let read_limit = |remaining: usize| {
        if selection.is_some() || !exclude_matcher.is_empty() {
            usize::MAX
        } else {
            remaining
        }
    };
    let too_many = || {
        Error::Submit(format!(
            "cannot pack the source: it holds more than {} files. Ignore data and outputs in \
             .gitignore, and upload data separately with `ml-exp data upload`",
            limits.max_source_files
        ))
    };
    let mut stack = vec![(root, String::new())];
    let mut entries = Vec::new();
    let mut observed = Vec::new();
    let mut expanded = 0_u64;
    let mut nodes = 0_usize;
    let mut path_bytes = 0_usize;
    while let Some((directory, relative)) = stack.pop() {
        let names = directory
            .entry_names_limited(read_limit(limits.max_source_files.saturating_sub(nodes)))
            .map_err(|_| too_many())?;
        let names = visible(&directory, &relative, names);
        nodes += names.len();
        if nodes > limits.max_source_files {
            return Err(too_many());
        }
        for name in &names {
            let name_str = name.to_str().ok_or_else(packing)?;
            let path = member(&relative, name_str);
            match path_policy(&path) {
                PathPolicy::Skip => continue,
                PathPolicy::Reject => {
                    return Err(refused(&path, "its name is not allowed in an upload"));
                }
                PathPolicy::Include => {}
            }
            path_bytes = path_bytes.checked_add(path.len()).ok_or_else(packing)?;
            if path_bytes > source_contract::MAX_TOPOLOGY_BYTES {
                return Err(packing());
            }
            if let Ok(child) = directory.child(name, false) {
                stack.push((child, path));
            } else {
                let file = directory.open_regular_read(name).map_err(|_| {
                    refused(
                        &path,
                        "only regular files upload, and this is a symlink or special file",
                    )
                })?;
                let metadata = file.metadata().map_err(|_| packing())?;
                expanded = expanded.checked_add(metadata.len()).ok_or_else(packing)?;
                if expanded > limits.max_source_bytes {
                    return Err(refused(
                        &path,
                        &format!(
                            "with it the source exceeds {} MiB",
                            limits.max_source_bytes / (1024 * 1024)
                        ),
                    ));
                }
                entries.push(Entry {
                    parent: directory.clone(),
                    name: name.clone(),
                    path,
                    metadata,
                });
            }
        }
        observed.push(Names {
            parent: directory,
            relative,
            names,
        });
    }
    if entries.is_empty() {
        return Err(packing());
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let writer = BoundedWriter {
        file: tempfile::tempfile().map_err(|_| packing())?,
        bytes: 0,
    };
    let compressed = flate2::GzBuilder::new()
        .mtime(0)
        .write(writer, flate2::Compression::default());
    let mut archive = tar::Builder::new(compressed);
    let mut content = Sha256::new();
    for entry in &entries {
        let mut file = entry
            .parent
            .open_regular_read(&entry.name)
            .map_err(|_| packing())?;
        if !same_metadata(&entry.metadata, &file.metadata().map_err(|_| packing())?) {
            return Err(packing());
        }
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Regular);
        header.set_uid(0);
        header.set_gid(0);
        header.set_mtime(0);
        #[cfg(unix)]
        let executable = entry.metadata.mode() & 0o111 != 0;
        #[cfg(not(unix))]
        let executable = false;
        header.set_mode(if executable { 0o500 } else { 0o400 });
        header.set_size(entry.metadata.len());
        header.set_cksum();
        content.update(entry.path.as_bytes());
        content.update([0, u8::from(executable)]);
        content.update(entry.metadata.len().to_le_bytes());
        let mut body = Hashing {
            inner: (&mut file).take(entry.metadata.len()),
            digest: &mut content,
        };
        archive
            .append_data(&mut header, &entry.path, &mut body)
            .map_err(|_| {
                refused(
                    &entry.path,
                    &format!(
                        "with it the compressed source exceeds {} MiB, or it changed while packing",
                        limits.max_archive_bytes / (1024 * 1024)
                    ),
                )
            })?;
        if body.inner.limit() != 0
            || !same_metadata(&entry.metadata, &file.metadata().map_err(|_| packing())?)
        {
            return Err(packing());
        }
    }
    let writer = archive
        .into_inner()
        .and_then(flate2::write::GzEncoder::finish)
        .map_err(|_| packing())?;
    writer.file.sync_all().map_err(|_| packing())?;
    for entry in &entries {
        let file = entry
            .parent
            .open_regular_read(&entry.name)
            .map_err(|_| packing())?;
        if !same_metadata(&entry.metadata, &file.metadata().map_err(|_| packing())?) {
            return Err(packing());
        }
    }
    for proof in observed {
        let names = proof
            .parent
            .entry_names_limited(read_limit(limits.max_source_files))
            .map_err(|_| packing())?;
        if visible(&proof.parent, &proof.relative, names) != proof.names {
            return Err(packing());
        }
    }
    let mut dir_totals: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for entry in &entries {
        let key = match entry.path.split_once('/') {
            Some((top, _)) => format!("{top}/"),
            None => "(root)".to_owned(),
        };
        *dir_totals.entry(key).or_insert(0) += entry.metadata.len();
    }
    let mut top_dirs: Vec<(String, u64)> = dir_totals.into_iter().collect();
    top_dirs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_dirs.truncate(5);
    let mut prepared = inspect_archive(writer.file)?;
    prepared.paths = entries.into_iter().map(|entry| entry.path).collect();
    prepared.content_sha256 = format!("{:x}", content.finalize());
    prepared.expanded_bytes = expanded;
    prepared.top_dirs = top_dirs;
    prepared.nested_excludes = nested.take().into_iter().take(3).collect();
    Ok(prepared)
}

//! Discovery of authoritative Run directories below operator-approved
//! roots. No disposable index, caller locator or observed metric selects a Run.
use super::{Document, DocumentError, ManifestSource, RunRef, domain};
use crate::deletion::RunFence;
use ml_exp_core::identity;
use ml_exp_io::directory::{Directory, RegularVersion, effective_uid};
use std::{
    collections::{BTreeSet, HashMap},
    ffi::OsStr,
    io::{self, Read},
};

/// Matches the deepest reference `Store` will open for a located Run.
pub(super) const MAX_DEPTH: usize = 32;

#[derive(Debug, thiserror::Error)]
pub enum DiscoveryError {
    #[error("Project is not configured for authoritative Run discovery")]
    UnknownProject,
    #[error("Run discovery exceeds its depth")]
    Depth,
    #[error("approved Run roots overlap or repeat")]
    OverlappingRoots,
    #[error("more than one authoritative directory names the same Run")]
    DuplicateRun,
    #[error("Run discovery encountered an unsafe or unsupported directory entry")]
    UnsafeEntry,
    #[error("science-only or payload layout cannot establish an authoritative Run")]
    UnsupportedLayout,
    #[error("Run discovery namespace or frozen metadata changed during observation")]
    Changed,
    #[error(transparent)]
    Document(#[from] DocumentError),
    #[error(transparent)]
    Fence(#[from] crate::deletion::Error),
    #[error("Run discovery filesystem evidence is unavailable")]
    Io(#[from] io::Error),
}

/// A scanner-selected location, not execution authorization or a scientific
/// digest. A subsequent read must retain ordinary Run/deletion checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocatedRun {
    pub reference: RunRef,
    pub raw_sha256: String,
    /// Reuse the decoded manifest for list sorting before loading any attempts.
    pub created_at: Option<String>,
    pub kind: ml_exp_core::records::RunKind,
}
pub struct Discovery {
    pub runs: Vec<LocatedRun>,
    /// Existing deletion evidence is kept explicit and never re-admitted live.
    pub deleted: Vec<LocatedRun>,
}

/// The Runs an earlier scan located, by the manifest it read each from. A scan still walks
/// every directory and looks at every manifest; it reads only those that changed.
pub(super) type Known = HashMap<RegularVersion, LocatedRun>;

fn manifest_version(directory: &Directory) -> Result<Option<RegularVersion>, DiscoveryError> {
    let version = directory.regular_version(OsStr::new(ManifestSource::RunJson.filename()))?;
    // Discovery reads trees this service did not create, so a manifest that
    // another group or user could rewrite is refused.
    if version.is_some_and(|file| !file.identity.is_private_for(effective_uid())) {
        return Err(DiscoveryError::UnsafeEntry);
    }
    Ok(version)
}
fn read_manifest(directory: &Directory) -> Result<Document, DiscoveryError> {
    let source = ManifestSource::RunJson;
    let mut file = directory.open_regular_read(OsStr::new(source.filename()))?;
    let length = file.metadata()?.len();
    let mut bytes = Vec::new();
    (&mut file).take(length + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != length {
        return Err(DiscoveryError::Changed);
    }
    Ok(Document::decode(&bytes, source)?)
}
fn located(
    project: &str,
    root_index: usize,
    components: Vec<String>,
    manifest: &Document,
) -> Result<LocatedRun, DiscoveryError> {
    let run_id = manifest
        .metadata
        .get("run_id")
        .and_then(serde_json::Value::as_str)
        .ok_or(DocumentError::Identity)?;
    domain::validate_run(&manifest.metadata, project, run_id)?;
    Ok(LocatedRun {
        reference: RunRef {
            project: project.into(),
            run_id: run_id.into(),
            root_index,
            relative_components: components,
        },
        raw_sha256: manifest.raw_sha256.clone(),
        kind: ml_exp_core::records::RunKind::of(&manifest.metadata),
        created_at: manifest
            .metadata
            .get("created_at")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
    })
}

/// The Run in the directory named `run` directly below one root, read without
/// walking anything else, so a bad sibling cannot make it unreadable. `None` leaves the
/// answer to `scan`: nothing is there, it names another Run, a root is itself a Run
/// (which would make this directory part of it), or two roots hold one.
pub(super) fn locate_direct(
    project: &str,
    run: &str,
    roots: &[Directory],
) -> Result<Option<RunRef>, DiscoveryError> {
    if identity::validate_observation_id(run).is_err() {
        return Ok(None);
    }
    let mut found = None;
    for (root_index, root) in roots.iter().enumerate() {
        if root.entry_exists(OsStr::new(ManifestSource::RunJson.filename()))? {
            return Ok(None);
        }
        let directory = match root.child(OsStr::new(run), false) {
            Ok(directory) => directory,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        if manifest_version(&directory)?.is_none() {
            continue;
        }
        let manifest = read_manifest(&directory)?;
        if manifest
            .metadata
            .get("run_id")
            .and_then(serde_json::Value::as_str)
            != Some(run)
        {
            return Ok(None);
        }
        domain::validate_run(&manifest.metadata, project, run)?;
        if found.is_some() {
            return Ok(None);
        }
        found = Some(RunRef {
            project: project.into(),
            run_id: run.into(),
            root_index,
            relative_components: vec![run.into()],
        });
    }
    Ok(found)
}

pub(super) fn scan(
    project: &str,
    parent: &Directory,
    project_filename: &OsStr,
    roots: &[Directory],
    fence: &RunFence,
    known: &Known,
) -> Result<(Discovery, Known), DiscoveryError> {
    identity::validate_id(project).map_err(why!(DiscoveryError::UnsafeEntry))?;
    let guard = fence.shared_existing()?;
    let project_bytes = parent.read_whole(project_filename)?;
    let project_document = Document::decode(&project_bytes, ManifestSource::ProjectJson)?;
    domain::validate_project(&project_document.metadata, project)?;
    for (index, root) in roots.iter().enumerate() {
        if roots[..index].iter().any(|previous| {
            root.path().starts_with(previous.path()) || previous.path().starts_with(root.path())
        }) {
            return Err(DiscoveryError::OverlappingRoots);
        }
    }
    let mut seen = BTreeSet::new();
    let mut runs = Vec::new();
    let mut deleted = Vec::new();
    let mut read = Known::with_capacity(known.len());
    let mut pending: Vec<_> = roots
        .iter()
        .enumerate()
        .rev()
        .map(|(index, root)| (index, root.clone(), Vec::<String>::new()))
        .collect();
    while let Some((root_index, directory, components)) = pending.pop() {
        if let Some(version) = manifest_version(&directory)? {
            // Asked before the read: a later answer would cover a change during it.
            let is_settled = version.is_settled();
            let unchanged = known.get(&version).filter(|run| {
                run.reference.root_index == root_index
                    && run.reference.relative_components == components
            });
            let located = match unchanged {
                Some(run) => run.clone(),
                None => located(project, root_index, components, &read_manifest(&directory)?)?,
            };
            let run_id = &located.reference.run_id;
            if !seen.insert(run_id.clone()) {
                return Err(DiscoveryError::DuplicateRun);
            }
            if is_settled {
                read.insert(version, located.clone());
            }
            if guard.is_deleted(project, run_id)? {
                deleted.push(located);
            } else {
                runs.push(located);
            }
            // The Run owns all nested artifacts, attempts and collected mirrors.
            // They can never become a second authoritative Run.
            continue;
        }
        let entries = directory.entry_names()?;
        for name in entries.iter().rev() {
            match directory.child(name, false) {
                Ok(child) => {
                    let text = name.to_str().ok_or(DiscoveryError::UnsafeEntry)?;
                    identity::validate_observation_id(text)
                        .map_err(why!(DiscoveryError::UnsafeEntry))?;
                    if text == "attempts" {
                        return Err(DiscoveryError::UnsupportedLayout);
                    }
                    if components.len() >= MAX_DEPTH {
                        return Err(DiscoveryError::Depth);
                    }
                    let mut child_components = components.clone();
                    child_components.push(text.into());
                    pending.push((root_index, child, child_components));
                }
                // Only a directory can hold a Run. Files and links beside it are
                // never opened or followed.
                Err(error) if error.kind() == io::ErrorKind::NotADirectory => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    // IDs are unique; order is only stable output, never current selection.
    runs.sort_by(|left, right| left.reference.run_id.cmp(&right.reference.run_id));
    deleted.sort_by(|left, right| left.reference.run_id.cmp(&right.reference.run_id));
    Ok((Discovery { runs, deleted }, read))
}

#[cfg(test)]
mod tests;

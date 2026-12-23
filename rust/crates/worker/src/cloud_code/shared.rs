//! Code shared by every Attempt.
use super::*;

/// One code source on a Slurm cluster's shared storage: `PARENT/SOURCE` holds the sealed
/// tree `code` and, once that is proven, its listing. The gateway writes it once for any
/// number of Runs and Attempts, and every job proves it again before starting.
pub(super) fn shared_directory(
    parent: &Path,
    source: &str,
    create: bool,
) -> Result<Option<Directory>> {
    sources::validate_source_id(source).map_err(|_| Error::Configuration)?;
    let parent = match Directory::open(parent, create) {
        Ok(directory) => directory,
        Err(error) if !create && error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(error) => {
            return Err(refused!(
                "the shared code directory cannot be opened: {error}; {NOT_STARTED}"
            ));
        }
    };
    let name = OsStr::new(source);
    if !create
        && !parent
            .entry_exists(name)
            .map_err(crate::managed::storage_failure!())?
    {
        return Ok(None);
    }
    parent
        .child(name, create)
        .map(Some)
        .map_err(crate::managed::storage_failure!())
}

/// Every file against the listing and the tree against the source, as for an Attempt.
pub(super) fn verify_listed(directory: &Directory, source: &str) -> Result<CodeManifest> {
    let bytes = directory
        .read_regular(OsStr::new(MANIFEST), MANIFEST_BYTES)
        .map_err(|error| refused!("the code {source} has no listing: {error}; {NOT_STARTED}"))?;
    let manifest = parse(&bytes, source)?;
    let tree = directory
        .child(OsStr::new(CODE), false)
        .map_err(|error| refused!("the code of {source} is gone: {error}; {NOT_STARTED}"))?;
    verify(&tree, &manifest, source)?;
    Ok(manifest)
}

/// Whether the source is on shared storage and proven. A tree without a listing was
/// never finished, and counts as absent: receiving it again starts over.
pub fn check_shared(parent: &Path, source: &str) -> Result<bool> {
    let Some(directory) = shared_directory(parent, source, false)? else {
        return Ok(false);
    };
    if !directory
        .entry_exists(OsStr::new(MANIFEST))
        .map_err(crate::managed::storage_failure!())?
    {
        return Ok(false);
    }
    verify_listed(&directory, source).map(|_| true)
}

/// Receive one code source: a four-byte big-endian length, its listing, then the content
/// of its files in the listing's order. True when it was there and proven already. A
/// proven tree is never written again; one that differs is refused, and stays for an
/// operator to look at.
pub fn receive_shared(parent: &Path, source: &str, input: &mut impl Read) -> Result<bool> {
    let directory = shared_directory(parent, source, true)?.ok_or(Error::Configuration)?;
    let name = OsStr::new(MANIFEST);
    let code = OsStr::new(CODE);
    if directory
        .entry_exists(name)
        .map_err(crate::managed::storage_failure!())?
    {
        verify_listed(&directory, source)?;
        // Read to the end, so that the sender's write completes.
        std::io::copy(input, &mut std::io::sink()).map_err(crate::managed::storage_failure!())?;
        return Ok(true);
    }
    if directory
        .entry_exists(code)
        .map_err(crate::managed::storage_failure!())?
    {
        // Unproven, so no job has used it: an earlier receipt stopped part of the way.
        let unfinished = directory
            .child(code, false)
            .map_err(crate::managed::storage_failure!())?;
        ml_exp_io::datasets::remove_staging(&directory, &unfinished)
            .map_err(crate::managed::storage_failure!())?;
    }
    let mut header = [0u8; 4];
    input
        .read_exact(&mut header)
        .map_err(|error| refused!("the code listing did not arrive: {error}; {NOT_STARTED}"))?;
    let size = u64::from(u32::from_be_bytes(header));
    if size == 0 || size > MANIFEST_BYTES {
        return Err(refused!("the code listing is too large; {NOT_STARTED}"));
    }
    let mut bytes = vec![0; size as usize];
    input
        .read_exact(&mut bytes)
        .map_err(|error| refused!("the code listing did not arrive: {error}; {NOT_STARTED}"))?;
    let manifest = parse(&bytes, source)?;
    let tree = directory
        .create_new_child(code)
        .map_err(crate::managed::storage_failure!())?;
    if let Err(failure) = fill_from(input, &tree, &manifest) {
        ml_exp_io::datasets::remove_staging(&directory, &tree)
            .map_err(crate::managed::storage_failure!())?;
        return Err(match failure {
            Failure::Final(error) => error,
            Failure::Again(why) => refused!("the code content: {why}; {NOT_STARTED}"),
        });
    }
    verify(&tree, &manifest, source)?;
    directory
        .publish_new(name, &bytes)
        .map_err(crate::managed::storage_failure!())?;
    Ok(false)
}

/// The delivered code a Slurm job works in, `PARENT/SOURCE/code`. With `content`, every
/// file is hashed, as a job does before it starts; without, names and sizes only, as the
/// gateway checks before it asks the scheduler for anything.
pub fn require_shared(workdir: &Path, source: &str, content: bool) -> Result<()> {
    let directory = workdir
        .parent()
        .filter(|parent| {
            workdir.file_name() == Some(OsStr::new(CODE))
                && parent.file_name() == Some(OsStr::new(source))
        })
        .ok_or(Error::Configuration)?;
    let directory = Directory::open(directory, false).map_err(|error| {
        refused!("the delivered code {source} is not on shared storage: {error}; {NOT_STARTED}")
    })?;
    if content {
        let manifest = verify_listed(&directory, source)?;
        eprintln!(
            "ML_EXPD_CODE=VERIFIED files={} bytes={}",
            manifest.files.len(),
            manifest.total_bytes()
        );
    } else if published_sizes(&directory)? != source {
        return Err(refused!(
            "the delivered code is not {source}; {NOT_STARTED}"
        ));
    }
    Ok(())
}

/// Before training, and before `managed::run` opens the working directory. The launch
/// lock is held throughout, because this may remove an unfinished tree.
pub fn deliver(package: &Package, cancelled: &AtomicBool) -> Result<()> {
    let Some(source) = &package.code_source_id else {
        return Ok(());
    };
    let _held = crate::managed::hold_unstarted(&package.config)?;
    deliver_from(
        &package.channel.url,
        &package.channel.token,
        &package.config.attempt_root,
        source,
        cancelled,
    )
}
